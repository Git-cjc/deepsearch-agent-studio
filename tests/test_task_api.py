import asyncio
import os
from datetime import timedelta

os.environ.setdefault("SYSTEM_DATABASE_URL", "sqlite:////tmp/deepsearch_agents_test.db")
os.environ.setdefault("CELERY_TASK_ALWAYS_EAGER", "true")

import pytest
from fastapi.testclient import TestClient

from app.api import server as server_module
from app.api.server import app
from app.db.base import Base
from app.db.models import utcnow
from app.db.session import SessionLocal, engine
from app.repositories import task_repository


@pytest.fixture(autouse=True)
def reset_database(monkeypatch):
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    monkeypatch.setattr("app.api.server._enqueue_task", lambda _task_id: "celery-1")
    monkeypatch.setattr("app.api.server.request_cancel", lambda _task_id: None)
    monkeypatch.setattr("app.services.redis_service.request_cancel", lambda _task_id: None)
    yield


def test_create_task_api_returns_task_id_and_thread_id():
    client = TestClient(app)

    response = client.post("/api/tasks", json={"query": "测试任务"})

    assert response.status_code == 200
    payload = response.json()
    assert payload["task_id"]
    assert payload["thread_id"]
    assert payload["task_id"] != payload["thread_id"]
    assert payload["status"] == "pending"


def test_same_thread_multi_turn_preserves_history():
    client = TestClient(app)

    first = client.post(
        "/api/tasks", json={"query": "第一轮问题", "thread_id": "thread-multi"}
    )
    assert first.status_code == 200
    first_task_id = first.json()["task_id"]

    with SessionLocal() as session:
        task_repository.add_event(
            session, first_task_id, event_type="task_started", message="第一轮开始"
        )
        task_repository.mark_task_success(session, first_task_id, "第一轮结果")

    second = client.post(
        "/api/tasks", json={"query": "第二轮追问", "thread_id": "thread-multi"}
    )
    assert second.status_code == 200
    second_task_id = second.json()["task_id"]
    assert second_task_id != first_task_id
    assert second.json()["thread_id"] == "thread-multi"

    detail = client.get("/api/threads/thread-multi")
    assert detail.status_code == 200
    body = detail.json()
    assert body["thread_id"] == "thread-multi"
    assert len(body["turns"]) == 2
    assert body["turns"][0]["task"]["task_id"] == first_task_id
    assert body["turns"][0]["task"]["query"] == "第一轮问题"
    assert body["turns"][0]["task"]["result"] == "第一轮结果"
    assert [e["event"] for e in body["turns"][0]["events"]] == ["task_started"]
    assert body["turns"][0]["events"][0]["task_id"] == first_task_id
    assert body["turns"][1]["task"]["task_id"] == second_task_id
    assert body["turns"][1]["task"]["query"] == "第二轮追问"


def test_concurrent_submit_on_same_thread_returns_409():
    client = TestClient(app)

    first = client.post(
        "/api/tasks", json={"query": "第一轮", "thread_id": "thread-busy"}
    )
    assert first.status_code == 200
    first_task_id = first.json()["task_id"]

    conflict = client.post(
        "/api/tasks", json={"query": "并发第二轮", "thread_id": "thread-busy"}
    )
    assert conflict.status_code == 409
    assert "已有正在执行的任务" in conflict.json()["detail"]

    with SessionLocal() as session:
        task_repository.mark_task_running(session, first_task_id, "celery-1")
    assert (
        client.post(
            "/api/tasks", json={"query": "运行中冲突", "thread_id": "thread-busy"}
        ).status_code
        == 409
    )

    with SessionLocal() as session:
        task_repository.mark_task_cancelling(session, first_task_id)
    assert (
        client.post(
            "/api/tasks", json={"query": "取消中冲突", "thread_id": "thread-busy"}
        ).status_code
        == 409
    )

    with SessionLocal() as session:
        task_repository.mark_task_cancelled(session, first_task_id)
    resumed = client.post(
        "/api/tasks", json={"query": "取消后重新提交", "thread_id": "thread-busy"}
    )
    assert resumed.status_code == 200
    assert resumed.json()["task_id"] != first_task_id


def test_invalid_thread_id_returns_400():
    client = TestClient(app)

    assert (
        client.post(
            "/api/tasks", json={"query": "越界测试", "thread_id": "../escape"}
        ).status_code
        == 400
    )
    assert client.get("/api/threads/bad%20thread").status_code == 400


def test_list_threads_and_missing_thread_detail():
    client = TestClient(app)
    base_time = utcnow()

    with SessionLocal() as session:
        t1 = task_repository.create_task(session, "task-a1", "thread-a", "A首轮问题")
        t1.created_at = base_time - timedelta(minutes=10)
        t1.updated_at = base_time - timedelta(minutes=9)
        t1.status = "success"

        t2 = task_repository.create_task(session, "task-b1", "thread-b", "B首轮问题")
        t2.created_at = base_time - timedelta(minutes=5)
        t2.updated_at = base_time - timedelta(minutes=5)
        t2.status = "failed"

        t3 = task_repository.create_task(session, "task-a2", "thread-a", "A第二轮追问")
        t3.created_at = base_time - timedelta(minutes=2)
        t3.updated_at = base_time - timedelta(minutes=1)
        t3.status = "running"
        session.commit()

    resp = client.get("/api/threads")
    assert resp.status_code == 200
    threads = resp.json()["threads"]
    assert [item["thread_id"] for item in threads] == ["thread-a", "thread-b"]

    thread_a = threads[0]
    assert thread_a["title"] == "A首轮问题"
    assert thread_a["turn_count"] == 2
    assert thread_a["latest_task_id"] == "task-a2"
    assert thread_a["latest_status"] == "running"

    thread_b = threads[1]
    assert thread_b["title"] == "B首轮问题"
    assert thread_b["turn_count"] == 1
    assert thread_b["latest_task_id"] == "task-b1"
    assert thread_b["latest_status"] == "failed"

    missing = client.get("/api/threads/thread-not-found")
    assert missing.status_code == 404


def test_get_missing_task_returns_404():
    client = TestClient(app)

    response = client.get("/api/tasks/missing")

    assert response.status_code == 404


def test_task_events_api_returns_monitor_shape():
    client = TestClient(app)
    created = client.post("/api/tasks", json={"query": "测试任务", "thread_id": "thread-1"})
    task_id = created.json()["task_id"]

    with SessionLocal() as session:
        task_repository.add_event(
            session, task_id, event_type="tool_start", message="执行工具"
        )

    response = client.get(f"/api/tasks/{task_id}/events")

    assert response.status_code == 200
    events = response.json()["events"]
    assert len(events) == 1
    assert events[0]["task_id"] == task_id
    assert events[0]["event"] == "tool_start"
    assert events[0]["type"] == "monitor_event"


def test_dispatch_worker_event_routes_and_deduplicates(monkeypatch):
    sent: list[tuple[str, dict]] = []

    async def fake_send_to_thread(message, target):
        sent.append((target, message))

    monkeypatch.setattr(server_module.manager, "send_to_thread", fake_send_to_thread)

    asyncio.run(
        server_module._dispatch_worker_event(
            {
                "thread_id": "thread-1",
                "task_id": "task-1",
                "message": {"event": "tool_start", "task_id": "task-1"},
            }
        )
    )
    assert [target for target, _ in sent] == ["thread-1", "task-1"]

    sent.clear()
    asyncio.run(
        server_module._dispatch_worker_event(
            {
                "thread_id": "same-id",
                "task_id": "same-id",
                "message": {"event": "tool_start", "task_id": "same-id"},
            }
        )
    )
    assert [target for target, _ in sent] == ["same-id"]


def test_upload_valid_file_and_sanitizes_path(monkeypatch, tmp_path):
    monkeypatch.setattr(server_module, "updated_dir", tmp_path)
    client = TestClient(app)

    resp = client.post(
        "/api/upload",
        data={"thread_id": "thread_ok-1"},
        files=[("files", ("nested/dir/notes.md", b"# hello", "text/markdown"))],
    )
    assert resp.status_code == 200
    assert resp.json() == {"status": "uploaded", "files": ["notes.md"]}
    saved = tmp_path / "session_thread_ok-1" / "notes.md"
    assert saved.exists()
    assert saved.read_bytes() == b"# hello"


@pytest.mark.parametrize(
    "bad_thread_id",
    ["../escape", "a/b", "thread with space", "a" * 65, "   "],
)
def test_upload_rejects_invalid_thread_id(monkeypatch, tmp_path, bad_thread_id):
    monkeypatch.setattr(server_module, "updated_dir", tmp_path)
    client = TestClient(app)

    resp = client.post(
        "/api/upload",
        data={"thread_id": bad_thread_id},
        files=[("files", ("doc.txt", b"ok", "text/plain"))],
    )
    assert resp.status_code == 400


@pytest.mark.parametrize(
    "bad_filename",
    ["script.py", "malware.exe", "shell.sh", "noext", "..", "a\\b.txt"],
)
def test_upload_rejects_disallowed_extension_or_filename(
    monkeypatch, tmp_path, bad_filename
):
    monkeypatch.setattr(server_module, "updated_dir", tmp_path)
    client = TestClient(app)

    resp = client.post(
        "/api/upload",
        data={"thread_id": "thread-safe"},
        files=[("files", (bad_filename, b"data", "application/octet-stream"))],
    )
    assert resp.status_code == 400


@pytest.mark.parametrize(
    "bad_name",
    ["", ".", "..", "dir/..", "bad\x00.txt", "bad\n.txt", "bad\r.txt", "a\\b.txt", "a.txt/"],
)
def test_sanitize_upload_filename_rejects_control_chars_and_bad_names(bad_name):
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc_info:
        server_module._sanitize_upload_filename(bad_name)
    assert exc_info.value.status_code == 400


def test_upload_rejects_too_many_files(monkeypatch, tmp_path):
    monkeypatch.setattr(server_module, "updated_dir", tmp_path)
    client = TestClient(app)

    too_many = [
        ("files", (f"file_{i}.txt", b"hello", "text/plain")) for i in range(11)
    ]
    resp = client.post(
        "/api/upload",
        data={"thread_id": "thread-many"},
        files=too_many,
    )
    assert resp.status_code == 400
    assert "最多上传" in resp.json()["detail"]


def test_upload_rejects_file_over_20mb_and_cleans_partial(monkeypatch, tmp_path):
    monkeypatch.setattr(server_module, "updated_dir", tmp_path)
    client = TestClient(app)

    oversized = b"a" * (server_module.MAX_UPLOAD_FILE_BYTES + 1)
    resp = client.post(
        "/api/upload",
        data={"thread_id": "thread-big"},
        files=[("files", ("huge.txt", oversized, "text/plain"))],
    )
    assert resp.status_code == 413
    target_file = tmp_path / "session_thread-big" / "huge.txt"
    assert not target_file.exists()
