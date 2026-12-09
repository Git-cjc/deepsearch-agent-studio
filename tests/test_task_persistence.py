import os
from pathlib import Path

os.environ.setdefault("SYSTEM_DATABASE_URL", "sqlite:////tmp/deepsearch_agents_test.db")
os.environ.setdefault("CELERY_TASK_ALWAYS_EAGER", "true")

import pytest
from alembic.config import Config
from sqlalchemy import create_engine, inspect, text

from alembic import command
from app.api.context import (
    reset_session_context,
    set_session_context,
    set_task_context,
    set_thread_context,
)
from app.api.monitor import monitor
from app.db.base import Base
from app.db.session import SessionLocal, engine
from app.repositories import task_repository
from app.services.cancellation import TaskCancelledError
from app.services.research_service import research_service


@pytest.fixture(autouse=True)
def reset_database(monkeypatch):
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    monkeypatch.setattr("app.services.task_events.publish_task_event", lambda _message: None)
    monkeypatch.setattr("app.services.redis_service.clear_cancel", lambda _task_id: None)
    monkeypatch.setattr("app.services.research_service.clear_cancel", lambda _task_id: None)
    monkeypatch.setattr("app.api.monitor.is_cancel_requested", lambda _task_id: False)
    yield


def test_create_task_and_list_events_in_order():
    with SessionLocal() as session:
        task = task_repository.create_task(session, "task-1", "thread-1", "测试任务")
        task_repository.add_event(
            session, task.id, event_type="task_started", message="任务开始执行"
        )
        task_repository.add_event(
            session, task.id, event_type="tool_start", message="开始执行工具"
        )

        events = task_repository.list_events(session, task.id)

    assert task.thread_id == "thread-1"
    assert task.status == "pending"
    assert [event.event_type for event in events] == ["task_started", "tool_start"]


def test_mark_task_cancelling():
    with SessionLocal() as session:
        task_repository.create_task(session, "task-1", "thread-1", "测试任务")
        task = task_repository.mark_task_cancelling(session, "task-1")

    assert task.status == "cancelling"
    assert task.current_step == "正在取消任务"


def test_worker_service_success_writes_single_terminal_event(monkeypatch, tmp_path):
    published: list[dict] = []
    monkeypatch.setattr("app.services.task_events.publish_task_event", published.append)

    async def fake_run_agent(_query, thread_id, task_id):
        assert thread_id == "thread-1"
        assert task_id == "task-1"
        s_tok = set_session_context(str(tmp_path))
        th_tok = set_thread_context(thread_id)
        ta_tok = set_task_context(task_id)
        try:
            monitor.report_session_dir(str(tmp_path))
            monitor.report_assistant("network_search_agent", {"description": "search"})
            monitor.report_tool("search_web", {"q": "test"})
            result_file = tmp_path / "result.md"
            result_file.write_text("mock result", encoding="utf-8")
            monitor.report_file_generated(str(result_file))
            return "mock result"
        finally:
            reset_session_context(s_tok, th_tok, ta_tok)

    monkeypatch.setattr("app.services.research_service._run_agent", fake_run_agent)

    with SessionLocal() as session:
        task_repository.create_task(session, "task-1", "thread-1", "测试任务")
        research_service.run("task-1", celery_task_id="celery-1", session=session)
        task = task_repository.get_task(session, "task-1")
        events = task_repository.list_events(session, "task-1")

    assert task.status == "success"
    assert task.progress == 100
    assert task.result == "mock result"
    assert task.output_dir == str(tmp_path)
    assert task.celery_task_id == "celery-1"

    event_types = [e.event_type for e in events]
    assert event_types == [
        "task_started",
        "session_created",
        "assistant_call",
        "tool_start",
        "file_generated",
        "task_result",
    ]
    assert event_types.count("task_result") == 1
    assert all(
        item["task_id"] == "task-1"
        and item["thread_id"] == "thread-1"
        and item["message"]["task_id"] == "task-1"
        for item in published
    )


def test_worker_service_cancelled_via_exception_writes_single_event(monkeypatch):
    async def fake_run_agent(_query, _thread_id, _task_id):
        raise TaskCancelledError("task-1")

    monkeypatch.setattr("app.services.research_service._run_agent", fake_run_agent)

    with SessionLocal() as session:
        task_repository.create_task(session, "task-1", "thread-1", "测试任务")
        research_service.run("task-1", celery_task_id="celery-1", session=session)
        task = task_repository.get_task(session, "task-1")
        events = task_repository.list_events(session, "task-1")

    assert task.status == "cancelled"
    event_types = [e.event_type for e in events]
    assert event_types.count("task_cancelled") == 1
    assert event_types.count("task_result") == 0
    assert event_types.count("error") == 0


def test_worker_service_cancelling_status_before_finish_writes_single_event(monkeypatch):
    async def fake_run_agent(_query, _thread_id, task_id):
        # Simulate external API process setting task to cancelling mid-run
        with SessionLocal() as other_session:
            task_repository.mark_task_cancelling(other_session, task_id)
        return "late answer"

    monkeypatch.setattr("app.services.research_service._run_agent", fake_run_agent)

    with SessionLocal() as session:
        task_repository.create_task(session, "task-1", "thread-1", "测试任务")
        research_service.run("task-1", celery_task_id="celery-1", session=session)
        task = task_repository.get_task(session, "task-1")
        events = task_repository.list_events(session, "task-1")

    assert task.status == "cancelled"
    event_types = [e.event_type for e in events]
    assert event_types.count("task_cancelled") == 1
    assert event_types.count("task_result") == 0


def test_worker_service_marks_failed_with_single_error_event(monkeypatch):
    async def fake_run_agent(_query, _thread_id, _task_id):
        raise RuntimeError("mock failure")

    monkeypatch.setattr("app.services.research_service._run_agent", fake_run_agent)

    with SessionLocal() as session:
        task_repository.create_task(session, "task-1", "thread-1", "测试任务")
        with pytest.raises(RuntimeError):
            research_service.run("task-1", celery_task_id="celery-1", session=session)
        task = task_repository.get_task(session, "task-1")
        events = task_repository.list_events(session, "task-1")

    assert task.status == "failed"
    assert "mock failure" in (task.error_message or "")
    event_types = [e.event_type for e in events]
    assert event_types.count("error") == 1
    assert event_types.count("task_result") == 0
    assert event_types.count("task_cancelled") == 0


def test_monitor_only_persists_process_events_and_checks_task_id(monkeypatch):
    checked_ids: list[str] = []

    def fake_is_cancel(task_id: str) -> bool:
        checked_ids.append(task_id)
        return False

    monkeypatch.setattr("app.api.monitor.is_cancel_requested", fake_is_cancel)

    with SessionLocal() as session:
        task_repository.create_task(session, "task-proc", "thread-proc", "过程事件测试")
        task_repository.mark_task_running(session, "task-proc", "celery-1")

    s_tok = set_session_context("/tmp/out")
    th_tok = set_thread_context("thread-proc")
    ta_tok = set_task_context("task-proc")
    try:
        monitor.report_session_dir("/tmp/out")
        monitor.report_assistant("database_query_agent", {})
        monitor.report_tool("execute_sql_query", {})
        monitor.report_file_generated("/tmp/out/result.md")
        # Non-process events must NOT write terminal events or mutate task status
        monitor._emit("task_cancelled", "should not persist")
        monitor._emit("error", "should not persist")
        monitor._emit("task_result", "should not persist", {"result": "x"})
    finally:
        reset_session_context(s_tok, th_tok, ta_tok)

    with SessionLocal() as session:
        task = task_repository.get_task(session, "task-proc")
        events = task_repository.list_events(session, "task-proc")

    assert task.status == "running"
    assert task.progress == 90
    assert [e.event_type for e in events] == [
        "session_created",
        "assistant_call",
        "tool_start",
        "file_generated",
    ]
    assert checked_ids
    assert all(cid == "task-proc" for cid in checked_ids)


def test_alembic_migration_add_thread_id_upgrade_and_downgrade(monkeypatch, tmp_path):
    db_file = tmp_path / "alembic_test.db"
    db_url = f"sqlite:///{db_file}"

    import app.core.config as config_module

    monkeypatch.setattr(
        config_module,
        "settings",
        type("S", (), {"system_database_url": db_url})(),
    )
    repo_root = Path(__file__).resolve().parents[1]
    alembic_cfg = Config(str(repo_root / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(repo_root / "alembic"))

    command.upgrade(alembic_cfg, "20260728_0001")

    test_engine = create_engine(db_url)
    with test_engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO research_tasks "
                "(id, query, status, progress, retry_count, created_at, updated_at) "
                "VALUES ('legacy-1', '旧任务', 'success', 100, 0, '2026-07-28 00:00:00', '2026-07-28 00:00:00')"
            )
        )

    command.upgrade(alembic_cfg, "20261130_0002")

    inspector = inspect(test_engine)
    columns = {col["name"]: col for col in inspector.get_columns("research_tasks")}
    assert "thread_id" in columns
    assert columns["thread_id"]["nullable"] is False
    index_names = {idx["name"] for idx in inspector.get_indexes("research_tasks")}
    assert "idx_research_tasks_thread_created" in index_names

    with test_engine.connect() as conn:
        row = conn.execute(
            text("SELECT id, thread_id FROM research_tasks WHERE id = 'legacy-1'")
        ).one()
        assert row.thread_id == "legacy-1"

    command.downgrade(alembic_cfg, "20260728_0001")
    inspector_after = inspect(test_engine)
    cols_after = {col["name"] for col in inspector_after.get_columns("research_tasks")}
    assert "thread_id" not in cols_after
    indexes_after = {
        idx["name"] for idx in inspector_after.get_indexes("research_tasks")
    }
    assert "idx_research_tasks_thread_created" not in indexes_after
    test_engine.dispose()
