import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("SYSTEM_DATABASE_URL", "sqlite:////tmp/deepsearch_agents_test.db")
os.environ.setdefault("CELERY_TASK_ALWAYS_EAGER", "true")

import pytest
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect

from alembic import command
from app.agent.cost_monitor import (
    TokenCostLogger,
    build_optional_langfuse_callbacks,
    finish_task_metrics,
    reset_task_metrics,
    start_task_metrics,
)
from app.api.context import (
    reset_session_context,
    set_session_context,
    set_task_context,
    set_thread_context,
)
from app.api.monitor import monitor
from app.api.server import app
from app.db.base import Base
from app.db.session import SessionLocal, engine
from app.repositories import task_repository
from app.services.research_service import research_service


@pytest.fixture(autouse=True)
def reset_database(monkeypatch):
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    monkeypatch.setattr("app.services.task_events.publish_task_event", lambda _m: None)
    monkeypatch.setattr("app.services.redis_service.clear_cancel", lambda _id: None)
    monkeypatch.setattr("app.services.research_service.clear_cancel", lambda _id: None)
    monkeypatch.setattr("app.api.monitor.is_cancel_requested", lambda _id: False)
    monkeypatch.setattr("app.api.server._enqueue_task", lambda _id: "celery-1")
    yield


def _fake_llm_result(prompt: int, cached: int, completion: int, text: str = "ok"):
    return SimpleNamespace(
        llm_output={
            "token_usage": {
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "prompt_tokens_details": {"cached_tokens": cached},
            }
        },
        generations=[[SimpleNamespace(text=text, message=None)]],
    )


def test_concurrent_tasks_metrics_are_strictly_isolated_and_write_trace(tmp_path):
    async def run_one(task_id: str, model_name: str, prompt: int, cached: int, out: int):
        out_dir = tmp_path / task_id
        collector, token = start_task_metrics(task_id, session_dir=out_dir)
        s_tok = set_session_context(str(out_dir))
        t_tok = set_task_context(task_id)
        logger = TokenCostLogger(model_name, role="main")
        try:
            await logger.on_llm_start({}, [f"query for {task_id}"], run_id=f"r-{task_id}")
            await asyncio.sleep(0.01)
            await logger.on_llm_end(
                _fake_llm_result(prompt, cached, out, text=f"answer-{task_id}"),
                run_id=f"r-{task_id}",
            )
            collector.record_subagent_call("数据库查询助手", {"description": "查表"})
            collector.record_tool_start("execute_sql_query", {"query": "SELECT 1"})
            collector.record_tool_result("execute_sql_query", output_summary="1")
            return finish_task_metrics(task_id, status="success")
        finally:
            reset_task_metrics(token)
            reset_session_context(s_tok, None, t_tok)

    async def main():
        return await asyncio.gather(
            run_one("task-alpha-1111", "qwen-plus", 2000, 1000, 500),
            run_one("task-beta-2222", "qwen-turbo", 1000, 200, 300),
        )

    snap_a, snap_b = asyncio.run(main())

    assert snap_a["prompt_tokens"] == 2000
    assert snap_a["cached_tokens"] == 1000
    assert snap_a["completion_tokens"] == 500
    assert snap_a["cache_hit_rate"] == 0.5
    assert "qwen-plus" in snap_a["model_breakdown"]
    assert "qwen-turbo" not in snap_a["model_breakdown"]
    assert snap_a["estimated_cost"] > 0

    assert snap_b["prompt_tokens"] == 1000
    assert snap_b["cached_tokens"] == 200
    assert snap_b["completion_tokens"] == 300
    assert "qwen-turbo" in snap_b["model_breakdown"]
    assert "qwen-plus" not in snap_b["model_breakdown"]

    trace_a = Path(snap_a["trace_file"])
    assert trace_a.exists()
    rows = [json.loads(line) for line in trace_a.read_text(encoding="utf-8").splitlines()]
    event_types = [r["event_type"] for r in rows]
    assert "llm_end" in event_types
    assert "assistant_call" in event_types
    assert "tool_start" in event_types
    assert "tool_end" in event_types
    assert "task_finished" in event_types
    assert all(r["task_id"] == "task-alpha-1111" for r in rows)


def test_langfuse_hook_disabled_by_default(monkeypatch):
    monkeypatch.delenv("LANGFUSE_ENABLED", raising=False)
    assert build_optional_langfuse_callbacks() == []

    monkeypatch.setenv("LANGFUSE_ENABLED", "true")
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    assert build_optional_langfuse_callbacks() == []


def test_research_service_persists_task_metrics_and_api_returns_them(monkeypatch, tmp_path):
    async def fake_run_agent(_query, thread_id, task_id):
        out_dir = tmp_path / task_id
        collector, m_tok = start_task_metrics(task_id, session_dir=out_dir)
        s_tok = set_session_context(str(out_dir))
        th_tok = set_thread_context(thread_id)
        ta_tok = set_task_context(task_id)
        try:
            monitor.report_session_dir(str(out_dir))
            collector.record_llm_call(
                model_name="qwen-plus",
                role="main",
                prompt_tokens=3000,
                cached_tokens=1500,
                completion_tokens=400,
                latency_ms=420,
            )
            collector.record_llm_call(
                model_name="qwen-turbo",
                role="subagent",
                prompt_tokens=1200,
                cached_tokens=600,
                completion_tokens=200,
                latency_ms=180,
            )
            monitor.report_assistant("数据库查询助手", {"description": "统计"})
            monitor.report_tool("execute_sql_query", {"query": "SELECT COUNT(*) FROM notes"})
            monitor.report_tool_result("execute_sql_query", output_summary="27")
            finish_task_metrics(task_id, status="success")
            return "共 27 篇笔记"
        finally:
            reset_task_metrics(m_tok)
            reset_session_context(s_tok, th_tok, ta_tok)

    monkeypatch.setattr("app.services.research_service._run_agent", fake_run_agent)

    with SessionLocal() as session:
        task_repository.create_task(session, "task-obs-1", "thread-obs-1", "统计笔记数")
        research_service.run("task-obs-1", celery_task_id="c-1", session=session)
        stored_metric = task_repository.get_task_metric(session, "task-obs-1")

    assert stored_metric is not None
    assert stored_metric.llm_calls == 2
    assert stored_metric.prompt_tokens == 4200
    assert stored_metric.cached_tokens == 2100
    assert stored_metric.completion_tokens == 600
    assert "qwen-plus" in stored_metric.model_breakdown
    assert "qwen-turbo" in stored_metric.model_breakdown

    client = TestClient(app)

    r_task = client.get("/api/tasks/task-obs-1")
    assert r_task.status_code == 200
    body = r_task.json()
    assert body["metrics"]["llm_calls"] == 2
    assert body["metrics"]["total_tokens"] == 4800
    assert body["metrics"]["cache_hit_rate"] == 0.5
    assert body["metrics"]["estimated_cost"] > 0

    r_metric = client.get("/api/tasks/task-obs-1/metrics")
    assert r_metric.status_code == 200
    assert r_metric.json()["task_id"] == "task-obs-1"

    r_thread = client.get("/api/threads/thread-obs-1")
    assert r_thread.status_code == 200
    assert r_thread.json()["turns"][0]["task"]["metrics"]["llm_calls"] == 2


def test_alembic_migration_create_task_metrics_upgrade_and_downgrade(monkeypatch, tmp_path):
    db_file = tmp_path / "alembic_metrics.db"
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

    command.upgrade(alembic_cfg, "20261130_0003")

    test_engine = create_engine(db_url)
    inspector = inspect(test_engine)
    assert "task_metrics" in inspector.get_table_names()
    cols = {col["name"] for col in inspector.get_columns("task_metrics")}
    assert {
        "task_id",
        "llm_calls",
        "prompt_tokens",
        "cached_tokens",
        "completion_tokens",
        "estimated_cost",
        "latency_ms",
        "subagent_calls",
        "tool_calls",
        "tool_errors",
        "model_breakdown",
        "trace_file",
    }.issubset(cols)

    command.downgrade(alembic_cfg, "20261130_0002")
    inspector_after = inspect(test_engine)
    assert "task_metrics" not in inspector_after.get_table_names()
    test_engine.dispose()


def test_trace_preserves_long_tool_output_and_pdf_error_reporting(monkeypatch, tmp_path):
    from app.tools import pdf_tools

    out_dir = tmp_path / "task-long"
    collector, m_tok = start_task_metrics("task-long", session_dir=out_dir)
    s_tok = set_session_context(str(out_dir))
    t_tok = set_task_context("task-long")
    try:
        long_text = "A" * 2500
        collector.record_tool_start("search_knowledge_base", {"query": "RAG"})
        collector.record_tool_result("search_knowledge_base", output_summary=long_text)

        md_file = out_dir / "bad.md"
        md_file.write_text("# hi", encoding="utf-8")
        monkeypatch.setattr(
            pdf_tools, "convert_md_to_pdf_via_word", lambda *_a, **_kw: "转换失败: mock err"
        )
        res = pdf_tools.convert_md_to_pdf.invoke({"md_filename": "bad.md"})
        assert "转换失败" in res

        snap = finish_task_metrics("task-long", status="success")
    finally:
        reset_task_metrics(m_tok)
        reset_session_context(s_tok, None, t_tok)

    assert snap["tool_errors"].get("Markdown转PDF工具") == 1
    rows = [json.loads(line) for line in Path(snap["trace_file"]).read_text(encoding="utf-8").splitlines()]
    kb_end = [r for r in rows if r["event_type"] == "tool_end" and r["tool"] == "search_knowledge_base"][0]
    assert len(kb_end["output_summary"]) == 2500
    pdf_start = [r for r in rows if r["event_type"] == "tool_start" and r["tool"] == "Markdown转PDF工具"][0]
    assert pdf_start["args"]["md_filename"] == "bad.md"
    pdf_err = [r for r in rows if r["event_type"] == "tool_error" and r["tool"] == "Markdown转PDF工具"][0]
    assert "mock err" in pdf_err["error"]


def test_research_service_emits_metrics_in_error_event_payload(monkeypatch, tmp_path):
    async def failing_agent(_query, thread_id, task_id):
        out_dir = tmp_path / task_id
        collector, m_tok = start_task_metrics(task_id, session_dir=out_dir)
        s_tok = set_session_context(str(out_dir))
        th_tok = set_thread_context(thread_id)
        ta_tok = set_task_context(task_id)
        try:
            collector.record_llm_call(
                model_name="qwen-plus",
                role="main",
                prompt_tokens=500,
                cached_tokens=0,
                completion_tokens=50,
                latency_ms=100,
            )
            raise RuntimeError("boom")
        finally:
            finish_task_metrics(task_id, status="failed", error="boom")
            reset_task_metrics(m_tok)
            reset_session_context(s_tok, th_tok, ta_tok)

    monkeypatch.setattr("app.services.research_service._run_agent", failing_agent)

    with SessionLocal() as session:
        task_repository.create_task(session, "task-fail-1", "thread-fail-1", "test")
        with pytest.raises(RuntimeError, match="boom"):
            research_service.run("task-fail-1", celery_task_id="c-f", session=session)
        events = task_repository.list_events(session, "task-fail-1")

    err_events = [e for e in events if e.event_type == "error"]
    assert err_events
    assert err_events[-1].payload["metrics"]["llm_calls"] == 1


def test_monitor_ephemeral_answer_delta_publishes_without_db_persist(monkeypatch, tmp_path):
    published: list[dict] = []
    monkeypatch.setattr(
        "app.api.monitor.publish_task_event", lambda msg: published.append(msg)
    )
    with SessionLocal() as session:
        task_repository.create_task(session, "task-stream-ephem", "thread-stream-ephem", "test")

    s_tok = set_session_context(str(tmp_path))
    th_tok = set_thread_context("thread-stream-ephem")
    ta_tok = set_task_context("task-stream-ephem")
    prev_ws = monitor.websocket_manager
    monitor.websocket_manager = None
    try:
        monitor.report_answer_delta("第一段流式正文")
        monitor.report_answer_reset()
    finally:
        monitor.websocket_manager = prev_ws
        reset_session_context(s_tok, th_tok, ta_tok)

    assert len(published) == 2
    assert published[0]["message"]["event"] == "answer_delta"
    assert published[0]["message"]["data"]["delta"] == "第一段流式正文"
    assert published[1]["message"]["event"] == "answer_reset"
    with SessionLocal() as session:
        events = task_repository.list_events(session, "task-stream-ephem")
    assert events == []


def test_main_agent_streams_answer_deltas_and_resets_on_tool_call(monkeypatch, tmp_path):
    import asyncio
    from contextlib import asynccontextmanager

    from langchain_core.messages import AIMessage, AIMessageChunk

    from app.agent import main_agent as main_agent_mod

    deltas: list[str] = []
    resets: list[bool] = []
    monkeypatch.setattr(main_agent_mod.monitor, "report_answer_delta", lambda d: deltas.append(d))
    monkeypatch.setattr(main_agent_mod.monitor, "report_answer_reset", lambda: resets.append(True))
    monkeypatch.setattr(main_agent_mod.monitor, "report_session_dir", lambda _p: None)
    monkeypatch.setattr(main_agent_mod.monitor, "report_file_generated", lambda _p: None)
    monkeypatch.setattr(main_agent_mod.monitor, "report_assistant", lambda _a, _d: None)
    monkeypatch.setattr(main_agent_mod, "is_cancel_requested", lambda _tid: False)
    monkeypatch.setattr(main_agent_mod, "project_root_path", tmp_path)

    class _FakeCheckpointer:
        async def setup(self):
            return None

    @asynccontextmanager
    async def _fake_from_conn_string(_url):
        yield _FakeCheckpointer()

    monkeypatch.setattr(
        main_agent_mod.AsyncPostgresSaver, "from_conn_string", _fake_from_conn_string
    )

    class _FakeAgent:
        async def astream(self, _inputs, config=None, stream_mode=None):
            assert stream_mode == ["updates", "messages"]
            # 第一轮：先预吐超过刷新阈值的过渡文本，然后实际发起 tool_call -> 触发 answer_reset
            yield ("messages", (AIMessageChunk(content="先调用知识库助手帮您查询一下相关技术笔记与高频考点数据，请稍候片刻！"), {"langgraph_node": "model"}))
            yield (
                "updates",
                {
                    "model": {
                        "messages": [
                            AIMessage(
                                content="先调用助手查询一下数据",
                                tool_calls=[{"name": "task", "args": {"subagent_type": "知识库助手", "description": "查笔记"}, "id": "tc1"}],
                            )
                        ]
                    }
                },
            )
            # 第二轮：正式流式输出最终回答
            yield ("messages", (AIMessageChunk(content="这是第一部分流式内容，"), {"langgraph_node": "model"}))
            yield ("messages", (AIMessageChunk(content="紧接着第二部分流式内容，包含完整证据标注 [E1]。"), {"langgraph_node": "model"}))
            yield (
                "updates",
                {
                    "model": {
                        "messages": [
                            AIMessage(content="这是第一部分流式内容，紧接着第二部分流式内容，包含完整证据标注 [E1]。")
                        ]
                    }
                },
            )

    monkeypatch.setattr(main_agent_mod, "create_main_agent", lambda _cp: _FakeAgent())

    answer = asyncio.run(main_agent_mod.run_deep_agent("测试流式", "th-stream-1", task_id="task-stream-1"))
    assert answer == "这是第一部分流式内容，紧接着第二部分流式内容，包含完整证据标注 [E1]。"
    assert len(resets) == 1
    assert "".join(deltas).endswith("这是第一部分流式内容，紧接着第二部分流式内容，包含完整证据标注 [E1]。")
