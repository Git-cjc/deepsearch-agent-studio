import asyncio
import importlib
import os
from types import SimpleNamespace

import pytest

os.environ.setdefault("SYSTEM_DATABASE_URL", "sqlite:////tmp/deepsearch_agents_test.db")
os.environ.setdefault("OPENAI_API_KEY", "test-api-key")
os.environ.setdefault("OPENAI_BASE_URL", "https://example.com/v1")
os.environ.setdefault("TAVILY_API_KEY", "test-tavily-key")
os.environ.setdefault("MYSQL_USER", "root")
os.environ.setdefault("MYSQL_PASSWORD", "root")
os.environ.setdefault(
    "POSTGRES_CHECKPOINT_DATABASE_URL",
    "postgresql://postgres:postgres@localhost:5432/deepsearch_checkpoints_test",
)


def test_run_deep_agent_uses_postgres_checkpointer(monkeypatch, tmp_path):
    main_agent_module = importlib.import_module("app.agent.main_agent")
    calls = []

    class FakeCheckpointer:
        async def setup(self):
            calls.append(("setup",))

    class FakeCheckpointerContext:
        async def __aenter__(self):
            calls.append(("enter",))
            return FakeCheckpointer()

        async def __aexit__(self, exc_type, exc, tb):
            calls.append(("exit",))

    class FakeAsyncPostgresSaver:
        @classmethod
        def from_conn_string(cls, conn_string):
            calls.append(("from_conn_string", conn_string))
            return FakeCheckpointerContext()

    class FakeAgent:
        async def astream(self, _input, *, config):
            calls.append(("astream", config))
            if False:
                yield {}

    def fake_create_main_agent(checkpointer):
        calls.append(("create_main_agent", isinstance(checkpointer, FakeCheckpointer)))
        return FakeAgent()

    monkeypatch.setattr(
        main_agent_module, "AsyncPostgresSaver", FakeAsyncPostgresSaver
    )
    monkeypatch.setattr(main_agent_module, "create_main_agent", fake_create_main_agent)
    monkeypatch.setattr(main_agent_module, "project_root_path", tmp_path)
    monkeypatch.setattr(main_agent_module, "is_cancel_requested", lambda _task_id: False)
    monkeypatch.setattr(main_agent_module.monitor, "report_session_dir", lambda _path: None)
    monkeypatch.setattr(
        main_agent_module,
        "settings",
        SimpleNamespace(
            postgres_checkpoint_database_url="postgresql://checkpoint/test"
        ),
    )

    result = asyncio.run(
        main_agent_module.run_deep_agent(
            "测试任务", "thread-1", task_id="task-99999999-abcd"
        )
    )

    assert result is None
    assert calls == [
        ("from_conn_string", "postgresql://checkpoint/test"),
        ("enter",),
        ("setup",),
        ("create_main_agent", True),
        ("astream", {"configurable": {"thread_id": "thread-1"}}),
        ("exit",),
    ]


def test_run_deep_agent_separates_thread_and_task_and_saves_result_md(
    monkeypatch, tmp_path
):
    main_agent_module = importlib.import_module("app.agent.main_agent")
    cancel_checks: list[str] = []
    session_dirs: list[str] = []
    generated_files: list[str] = []

    upload_dir = tmp_path / "updated" / "session_thread-42"
    upload_dir.mkdir(parents=True)
    (upload_dir / "ref.txt").write_text("reference content", encoding="utf-8")

    class FakeCheckpointer:
        async def setup(self):
            pass

    class FakeCheckpointerContext:
        async def __aenter__(self):
            return FakeCheckpointer()

        async def __aexit__(self, exc_type, exc, tb):
            pass

    class FakeAsyncPostgresSaver:
        @classmethod
        def from_conn_string(cls, _conn_string):
            return FakeCheckpointerContext()

    class FakeAgent:
        async def astream(self, _input, *, config):
            assert config == {"configurable": {"thread_id": "thread-42"}}
            yield {
                "model": {
                    "messages": [
                        SimpleNamespace(tool_calls=None, content="中间草稿回复")
                    ]
                }
            }
            yield {
                "model": {
                    "messages": [
                        SimpleNamespace(tool_calls=None, content="最终完整研报结论")
                    ]
                }
            }

    monkeypatch.setattr(
        main_agent_module, "AsyncPostgresSaver", FakeAsyncPostgresSaver
    )
    monkeypatch.setattr(main_agent_module, "create_main_agent", lambda _cp: FakeAgent())
    monkeypatch.setattr(main_agent_module, "project_root_path", tmp_path)
    monkeypatch.setattr(
        main_agent_module,
        "is_cancel_requested",
        lambda tid: (cancel_checks.append(tid) or False),
    )
    monkeypatch.setattr(
        main_agent_module.monitor, "report_session_dir", session_dirs.append
    )
    monkeypatch.setattr(
        main_agent_module.monitor, "report_file_generated", generated_files.append
    )
    monkeypatch.setattr(
        main_agent_module,
        "settings",
        SimpleNamespace(
            postgres_checkpoint_database_url="postgresql://checkpoint/test"
        ),
    )

    answer = asyncio.run(
        main_agent_module.run_deep_agent(
            "分析上传文件", "thread-42", task_id="12345678-aaaa-bbbb"
        )
    )

    assert answer == "最终完整研报结论"
    assert cancel_checks and all(cid == "12345678-aaaa-bbbb" for cid in cancel_checks)
    assert len(session_dirs) == 1
    out_dir = tmp_path / "output"
    created_dirs = list(out_dir.iterdir())
    assert len(created_dirs) == 1
    assert created_dirs[0].name.startswith("session_thread-42_12345678_")
    assert (created_dirs[0] / "ref.txt").read_text(encoding="utf-8") == "reference content"
    assert (created_dirs[0] / "result.md").read_text(encoding="utf-8") == "最终完整研报结论"
    assert len(generated_files) == 1
    assert generated_files[0].endswith("/result.md")


def test_run_deep_agent_rethrows_error_and_resets_context(monkeypatch, tmp_path):
    main_agent_module = importlib.import_module("app.agent.main_agent")
    context_module = importlib.import_module("app.api.context")
    monitor_emits: list[str] = []

    class FakeCheckpointer:
        async def setup(self):
            pass

    class FakeCheckpointerContext:
        async def __aenter__(self):
            return FakeCheckpointer()

        async def __aexit__(self, exc_type, exc, tb):
            pass

    class FakeAsyncPostgresSaver:
        @classmethod
        def from_conn_string(cls, _conn_string):
            return FakeCheckpointerContext()

    class FailingAgent:
        async def astream(self, _input, *, config):
            raise RuntimeError("boom")
            yield {}  # pragma: no cover

    monkeypatch.setattr(
        main_agent_module, "AsyncPostgresSaver", FakeAsyncPostgresSaver
    )
    monkeypatch.setattr(
        main_agent_module, "create_main_agent", lambda _cp: FailingAgent()
    )
    monkeypatch.setattr(main_agent_module, "project_root_path", tmp_path)
    monkeypatch.setattr(main_agent_module, "is_cancel_requested", lambda _tid: False)
    monkeypatch.setattr(main_agent_module.monitor, "report_session_dir", lambda _p: None)
    monkeypatch.setattr(
        main_agent_module.monitor,
        "_emit",
        lambda event_type, *_args, **_kwargs: monitor_emits.append(event_type),
    )
    monkeypatch.setattr(
        main_agent_module,
        "settings",
        SimpleNamespace(
            postgres_checkpoint_database_url="postgresql://checkpoint/test"
        ),
    )

    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(
            main_agent_module.run_deep_agent("失败测试", "thread-err", task_id="task-err")
        )

    assert "error" not in monitor_emits
    assert "task_cancelled" not in monitor_emits
    assert context_module.get_session_context() is None
    assert context_module.get_thread_context() is None
    assert context_module.get_task_context() is None
