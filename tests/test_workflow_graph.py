"""LangGraph StateGraph 顶层工作流、硬分流路由与在线引文核验纠偏回环测试。"""

from __future__ import annotations

import asyncio
import importlib
import json
import os
from types import SimpleNamespace

os.environ.setdefault("SYSTEM_DATABASE_URL", "sqlite:////tmp/deepsearch_agents_test.db")
os.environ.setdefault("CELERY_TASK_ALWAYS_EAGER", "true")
os.environ.setdefault("OPENAI_API_KEY", "test-api-key")
os.environ.setdefault("OPENAI_BASE_URL", "https://example.com/v1")
os.environ.setdefault("EMBEDDING_API_KEY", "test-emb-key")
os.environ.setdefault("EMBEDDING_BASE_URL", "https://example.com/v1")
os.environ.setdefault("TAVILY_API_KEY", "test-tavily-key")
os.environ.setdefault(
    "POSTGRES_CHECKPOINT_DATABASE_URL",
    "postgresql://postgres:postgres@localhost:5432/deepsearch_checkpoints_test",
)

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.agent import workflow as workflow_module
from app.agent.cost_monitor import (
    finish_task_metrics,
    reset_task_metrics,
    start_task_metrics,
)
from app.api import context as context_module
from app.api.monitor import monitor
from app.core import config as config_module
from app.db.base import Base
from app.db.session import SessionLocal, engine
from app.governance.citation_verifier import (
    format_citation_repair_prompt,
    verify_answer_citations,
)
from app.governance.evidence_ledger import (
    reset_evidence_ledger,
    start_evidence_ledger,
)
from app.repositories import task_repository
from app.routing.schemas import PlanStep, ResearchPlan, RouteDecision
from app.services.cancellation import TaskCancelledError


@pytest.fixture(autouse=True)
def reset_env_and_db(monkeypatch):
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    monkeypatch.setattr("app.services.task_events.publish_task_event", lambda _m: None)
    monkeypatch.setattr("app.services.redis_service.clear_cancel", lambda _id: None)
    monkeypatch.setattr("app.services.research_service.clear_cancel", lambda _id: None)
    monkeypatch.setattr("app.api.monitor.is_cancel_requested", lambda _id: False)
    monkeypatch.setattr(workflow_module, "is_cancel_requested", lambda _id: False)
    yield


# =====================================================================
# 1. citation_verifier 单元测试
# =====================================================================


def _sample_ledger_snapshot() -> dict:
    return {
        "task_id": "t-cite-1",
        "enabled": True,
        "count": 2,
        "entries": [
            {
                "evidence_id": "E1",
                "source_type": "kb",
                "source_ref": "redis_notes.md#持久化",
                "file_path": "kb/redis_notes.md",
                "evidence": "Redis 支持 RDB 快照与 AOF 日志持久化机制。",
                "claim": "Redis 持久化包含 RDB 与 AOF",
                "url": None,
                "sql": None,
            },
            {
                "evidence_id": "E2",
                "source_type": "web",
                "source_ref": "Redis 官方持久化文档",
                "url": "https://redis.io/docs/latest/operate/oss_and_stack/management/persistence/",
                "evidence": "AOF appendfsync 支持 always / everysec / no 三种刷盘策略。",
                "claim": "AOF 三种刷盘策略",
                "file_path": None,
                "sql": None,
            },
        ],
    }


def test_verify_answer_citations_pass_with_valid_ids_and_grounded_urls():
    ledger = _sample_ledger_snapshot()
    answer = (
        "Redis 持久化主要提供 RDB 快照与 AOF 日志两种方式 [E1]，"
        "其中 AOF 支持 always / everysec / no 三种刷盘策略 [E1, E2]。\n"
        "官方说明见 https://redis.io/docs/latest/operate/oss_and_stack/management/persistence/#aof 。\n\n"
        "## 参考来源\n"
        "- [E1] kb/redis_notes.md\n"
        "- [E2] https://redis.io/docs/latest/operate/oss_and_stack/management/persistence/\n"
    )
    res = verify_answer_citations(answer, ledger)
    assert res["passed"] is True
    assert res["ledger_count"] == 2
    assert res["cited_ids"] == ["E1", "E2"]
    assert res["valid_evidence_id_ratio"] == 1.0
    assert res["invalid_evidence_ids"] == []
    assert res["grounded_url_ratio"] == 1.0
    assert res["ungrounded_urls"] == []
    assert res["has_reference_section"] is True
    assert res["issues"] == []


def test_verify_answer_citations_blocks_fabricated_evidence_id():
    ledger = _sample_ledger_snapshot()
    answer = "结论基于本地笔记 [E1] 与虚构来源 [E99]。\n\n## 参考来源\n- [E1] kb/redis_notes.md"
    res = verify_answer_citations(answer, ledger)
    assert res["passed"] is False
    assert res["cited_ids"] == ["E1", "E99"]
    assert res["invalid_evidence_ids"] == ["E99"]
    assert res["valid_evidence_id_ratio"] == 0.5
    assert any("E99" in issue for issue in res["issues"])

    repair_prompt = format_citation_repair_prompt(answer, res, ledger)
    assert "E99" in repair_prompt
    assert "[E1]" in repair_prompt
    assert "[E2]" in repair_prompt
    assert "https://redis.io/docs/latest/operate/oss_and_stack/management/persistence/" in repair_prompt


def test_verify_answer_citations_blocks_ungrounded_url():
    ledger = _sample_ledger_snapshot()
    fake_url = "https://fake-blog.example.com/redis-hallucinated"
    answer = (
        f"Redis 支持 RDB 与 AOF [E1]，更多细节参考 {fake_url} [E2]。\n\n"
        f"## 参考来源\n- [E1] kb/redis_notes.md\n- [E2] {fake_url}"
    )
    res = verify_answer_citations(answer, ledger)
    assert res["passed"] is False
    assert res["invalid_evidence_ids"] == []
    assert res["ungrounded_urls"] == [fake_url]
    assert res["grounded_url_ratio"] == 0.0
    assert any(fake_url in issue for issue in res["issues"])


def test_verify_answer_citations_blocks_zero_citations_and_missing_reference_section():
    ledger = _sample_ledger_snapshot()
    # 有账本证据但 0 引用（短回答）
    short_no_cite = "Redis 支持 RDB 和 AOF 两种持久化方案。"
    res_zero = verify_answer_citations(short_no_cite, ledger)
    assert res_zero["passed"] is False
    assert res_zero["cited_ids"] == []
    assert res_zero["valid_evidence_id_ratio"] is None
    assert any("未引用任何有效" in issue for issue in res_zero["issues"])

    # 超过 120 字有合法 [E1] 但缺少参考来源清单
    long_no_ref = "Redis 持久化结合 RDB 与 AOF 可兼顾恢复速度与数据安全性 [E1]。" * 6
    assert len(long_no_ref) > 120
    res_no_ref = verify_answer_citations(long_no_ref, ledger)
    assert res_no_ref["passed"] is False
    assert res_no_ref["has_reference_section"] is False
    assert any("参考来源" in issue for issue in res_no_ref["issues"])


def test_verify_answer_citations_allows_empty_or_disabled_ledger():
    for empty_ledger in (
        None,
        {"enabled": True, "count": 0, "entries": []},
        {"enabled": False, "count": 1, "entries": [{"evidence_id": "E1", "source_type": "kb"}]},
    ):
        res = verify_answer_citations("这是不依赖检索账本的直接回答。", empty_ledger)
        assert res["passed"] is True
        assert res["ledger_count"] == 0
        assert res["issues"] == []


def test_workflow_feature_flags_and_simple_namespace_compat(monkeypatch):
    monkeypatch.setattr(
        config_module,
        "settings",
        SimpleNamespace(postgres_checkpoint_database_url="postgresql://ckpt/test"),
    )
    for var in (
        "ENABLE_WORKFLOW_GRAPH",
        "ENABLE_CITATION_SELF_CHECK",
        "CITATION_MAX_REPAIR_ATTEMPTS",
    ):
        monkeypatch.delenv(var, raising=False)

    assert workflow_module.is_workflow_graph_enabled() is True
    assert workflow_module.is_citation_self_check_enabled() is True
    assert workflow_module.get_citation_max_repair_attempts() == 1

    monkeypatch.setenv("ENABLE_WORKFLOW_GRAPH", "false")
    monkeypatch.setenv("ENABLE_CITATION_SELF_CHECK", "0")
    monkeypatch.setenv("CITATION_MAX_REPAIR_ATTEMPTS", "2")
    assert workflow_module.is_workflow_graph_enabled() is False
    assert workflow_module.is_citation_self_check_enabled() is False
    assert workflow_module.get_citation_max_repair_attempts() == 2

    monkeypatch.setenv("CITATION_MAX_REPAIR_ATTEMPTS", "-5")
    assert workflow_module.get_citation_max_repair_attempts() == 0


# =====================================================================
# 2. monitor.report_citation_check 落库、进度与 trace.jsonl 测试
# =====================================================================


def test_monitor_report_citation_check_persists_progress_85_and_trace(
    monkeypatch, tmp_path
):
    published: list[dict] = []
    monkeypatch.setattr("app.services.task_events.publish_task_event", published.append)

    task_id = "task-cite-mon-1"
    thread_id = "thread-cite-mon-1"
    out_dir = tmp_path / task_id
    out_dir.mkdir(parents=True, exist_ok=True)

    with SessionLocal() as session:
        task_repository.create_task(session, task_id, thread_id, "测试引文核验事件落库")

    _collector, m_tok = start_task_metrics(task_id, session_dir=out_dir)
    s_tok = context_module.set_session_context(str(out_dir))
    th_tok = context_module.set_thread_context(thread_id)
    ta_tok = context_module.set_task_context(task_id)
    try:
        repair_payload = {
            "passed": False,
            "action": "repair",
            "attempt": 1,
            "max_repair_attempts": 1,
            "ledger_count": 2,
            "cited_ids": ["E1", "E99"],
            "valid_evidence_id_ratio": 0.5,
            "invalid_evidence_ids": ["E99"],
            "grounded_url_ratio": None,
            "ungrounded_urls": [],
            "has_reference_section": True,
            "issues": ["引用了账本中不存在的证据编号: E99"],
            "latency_ms": 2,
        }
        monitor.report_citation_check(repair_payload)

        passed_payload = {
            "passed": True,
            "action": "passed",
            "attempt": 1,
            "max_repair_attempts": 1,
            "ledger_count": 2,
            "cited_ids": ["E1"],
            "valid_evidence_id_ratio": 1.0,
            "invalid_evidence_ids": [],
            "grounded_url_ratio": None,
            "ungrounded_urls": [],
            "has_reference_section": True,
            "issues": [],
            "latency_ms": 1,
        }
        monitor.report_citation_check(passed_payload)

        with SessionLocal() as session:
            task_row = task_repository.get_task(session, task_id)
            assert task_row.progress == 85
            assert "引文核验通过" in (task_row.current_step or "")
            assert "0 幻觉" in (task_row.current_step or "")
            events = task_repository.list_events(session, task_id)

        finish_task_metrics(task_id, status="success")
    finally:
        reset_task_metrics(m_tok)
        context_module.reset_session_context(s_tok, th_tok, ta_tok)

    assert [e.event_type for e in events] == ["citation_check", "citation_check"]
    assert events[0].payload["action"] == "repair"
    assert "触发第 1 次自动纠偏" in events[0].message
    assert events[1].payload["action"] == "passed"
    assert events[1].payload["valid_evidence_id_ratio"] == 1.0

    # 验证 Pub/Sub 推送
    assert [p["message"]["event"] for p in published] == [
        "citation_check",
        "citation_check",
    ]

    # 验证 trace.jsonl 落盘
    trace_file = out_dir / "trace.jsonl"
    assert trace_file.is_file()
    trace_rows = [
        json.loads(line)
        for line in trace_file.read_text(encoding="utf-8").splitlines()
    ]
    cite_rows = [r for r in trace_rows if r["event_type"] == "citation_check"]
    assert len(cite_rows) == 2
    assert cite_rows[0]["args"]["action"] == "repair"
    assert cite_rows[0]["latency_ms"] == 2
    assert cite_rows[1]["args"]["action"] == "passed"
    assert cite_rows[1]["args"]["passed"] is True


# =====================================================================
# 3. StateGraph 顶层工作流集成测试（真实 LangGraph InMemorySaver）
# =====================================================================


class _StreamingStubLLM:
    """支持 astream 的轻量模型桩，记录每次收到的消息列表。"""

    def __init__(self, responses: list[list[str]]):
        self._responses = list(responses)
        self.calls: list[list] = []

    async def astream(self, messages):
        self.calls.append(list(messages))
        idx = min(len(self.calls) - 1, len(self._responses) - 1)
        for token in self._responses[idx]:
            yield AIMessageChunk(content=token)


def test_workflow_direct_chat_hard_routing_streaming_and_checkpoint_history(monkeypatch):
    checkpointer = InMemorySaver()
    deltas: list[str] = []
    routed_events: list[dict] = []
    seen_recent_histories: list[str] = []

    def _forbidden(*_a, **_kw):
        raise AssertionError("direct_chat 硬分流不得调用主智能体或任何子智能体")

    monkeypatch.setattr(workflow_module, "create_main_agent", _forbidden)
    monkeypatch.setattr(workflow_module, "build_knowledge_base_agent", _forbidden)
    monkeypatch.setattr(workflow_module, "build_database_query_agent", _forbidden)
    monkeypatch.setattr(workflow_module, "build_network_search_agent", _forbidden)
    monkeypatch.setattr(workflow_module, "is_intent_routing_enabled", lambda: True)
    monkeypatch.setattr(workflow_module.monitor, "report_answer_delta", deltas.append)
    monkeypatch.setattr(
        workflow_module.monitor, "report_intent_routed", routed_events.append
    )

    def fake_route(query, *, has_uploaded_files=False, recent_history=""):
        seen_recent_histories.append(recent_history)
        return RouteDecision(
            intent="direct_chat",
            source="rule_l0",
            confidence=0.98,
            reason="轻量直答命中",
            latency_ms=0,
        )

    monkeypatch.setattr(workflow_module, "route_intent", fake_route)

    stub_llm = _StreamingStubLLM(
        [
            ["你好！", "我是 DeepSearch ", "研搜助手。"],
            ["我记得你刚才", "打过招呼了。"],
        ]
    )

    thread_id = "thread-direct-chat-1"
    ans1 = asyncio.run(
        workflow_module.run_research_workflow(
            query="你好",
            thread_id=thread_id,
            task_id="task-dc-1",
            checkpointer=checkpointer,
            memory_block="【长期记忆参考】\n- 偏爱简洁中文回答",
            subagent_model=stub_llm,
        )
    )
    assert ans1 == "你好！我是 DeepSearch 研搜助手。"
    assert "".join(deltas) == ans1
    assert routed_events[-1]["hard_routed"] is True
    assert routed_events[-1]["execution_mode"] == "direct_chat"
    assert seen_recent_histories[0] == ""

    # 验证 InMemorySaver checkpoint 持久化了纯净的 [HumanMessage, AIMessage]（不含 memory_block）
    workflow_probe = workflow_module.build_research_workflow(
        checkpointer=checkpointer, subagent_model=stub_llm
    )
    snap1 = workflow_probe.get_state({"configurable": {"thread_id": thread_id}})
    msgs1 = snap1.values["messages"]
    assert len(msgs1) == 2
    assert isinstance(msgs1[0], HumanMessage) and msgs1[0].content == "你好"
    assert isinstance(msgs1[1], AIMessage) and msgs1[1].content == ans1

    # 同 thread_id 第二轮：route_node 与 direct_chat_node 均可见第一轮历史
    deltas.clear()
    ans2 = asyncio.run(
        workflow_module.run_research_workflow(
            query="你记得我刚才说了什么吗？",
            thread_id=thread_id,
            task_id="task-dc-2",
            checkpointer=checkpointer,
            subagent_model=stub_llm,
        )
    )
    assert ans2 == "我记得你刚才打过招呼了。"
    assert "".join(deltas) == ans2
    assert "用户: 你好" in seen_recent_histories[1]
    assert "我是 DeepSearch 研搜助手" in seen_recent_histories[1]

    second_call_msgs = stub_llm.calls[1]
    assert any(
        isinstance(m, HumanMessage) and m.content == "你好" for m in second_call_msgs
    )
    assert any(
        isinstance(m, AIMessage) and m.content == ans1 for m in second_call_msgs
    )

    snap2 = workflow_probe.get_state({"configurable": {"thread_id": thread_id}})
    assert len(snap2.values["messages"]) == 4


@pytest.mark.parametrize(
    ("intent", "builder_attr", "expected_assistant"),
    [
        ("single_kb", "build_knowledge_base_agent", "知识库助手"),
        ("single_db", "build_database_query_agent", "数据库查询助手"),
        ("single_web", "build_network_search_agent", "网络搜索助手"),
    ],
)
def test_workflow_single_agent_hard_routing_bypasses_main_agent_and_persists_history(
    monkeypatch, intent, builder_attr, expected_assistant
):
    checkpointer = InMemorySaver()
    deltas: list[str] = []
    assistant_calls: list[tuple[str, dict | None]] = []
    routed_events: list[dict] = []
    received_sub_inputs: list[list] = []

    def _forbidden_main(*_a, **_kw):
        raise AssertionError("single_* 硬分流必须物理绕开 create_main_agent")

    def _forbidden_other(name: str):
        def _inner(*_a, **_kw):
            raise AssertionError(f"intent={intent} 不应调用 {name}")

        return _inner

    class FakeSubAgentRunnable:
        async def astream(self, stream_input, **kwargs):
            received_sub_inputs.append(list(stream_input["messages"]))
            # 模拟先出 tool_call chunk（不得推送正文），再出最终流式正文与 updates
            yield (
                "messages",
                (
                    AIMessageChunk(
                        content="",
                        tool_call_chunks=[{"name": "tool_x", "args": "{}", "id": "tc1"}],
                    ),
                    {"langgraph_node": "model"},
                ),
            )
            turn_idx = len(received_sub_inputs)
            answer_text = f"{expected_assistant}第{turn_idx}轮直答结论"
            yield (
                "messages",
                (AIMessageChunk(content=answer_text), {"langgraph_node": "model"}),
            )
            yield ("updates", {"model": {"messages": [AIMessage(content=answer_text)]}})

    monkeypatch.setattr(workflow_module, "create_main_agent", _forbidden_main)
    for attr in (
        "build_knowledge_base_agent",
        "build_database_query_agent",
        "build_network_search_agent",
    ):
        if attr == builder_attr:
            monkeypatch.setattr(
                workflow_module,
                attr,
                lambda **_kw: {
                    "name": expected_assistant,
                    "runnable": FakeSubAgentRunnable(),
                },
            )
        else:
            monkeypatch.setattr(workflow_module, attr, _forbidden_other(attr))

    monkeypatch.setattr(workflow_module, "is_intent_routing_enabled", lambda: True)
    monkeypatch.setattr(workflow_module.monitor, "report_answer_delta", deltas.append)
    monkeypatch.setattr(
        workflow_module.monitor,
        "report_assistant",
        lambda name, args=None: assistant_calls.append((name, args)),
    )
    monkeypatch.setattr(
        workflow_module.monitor, "report_intent_routed", routed_events.append
    )
    monkeypatch.setattr(
        workflow_module,
        "route_intent",
        lambda *_a, **_kw: RouteDecision(
            intent=intent,
            source="semantic_l1",
            confidence=0.93,
            reason=f"命中 {intent}",
            latency_ms=35,
        ),
    )

    thread_id = f"thread-{intent}"
    # 第一轮
    ans1 = asyncio.run(
        workflow_module.run_research_workflow(
            query=f"请帮我查第一轮问题({intent})",
            thread_id=thread_id,
            task_id=f"task-{intent}-1",
            checkpointer=checkpointer,
            subagent_model=object(),
        )
    )
    assert ans1 == f"{expected_assistant}第1轮直答结论"
    assert "".join(deltas) == ans1
    assert assistant_calls == [(expected_assistant, {"description": f"请帮我查第一轮问题({intent})"})]
    assert routed_events[-1]["hard_routed"] is True
    assert routed_events[-1]["execution_mode"] == "single_agent"
    assert "【单源直答交付指令】" in received_sub_inputs[0][-1].content

    # 同 thread_id 第二轮：验证历史对话已持久化并透传给子 Agent
    deltas.clear()
    ans2 = asyncio.run(
        workflow_module.run_research_workflow(
            query="继续深入一下上一个问题",
            thread_id=thread_id,
            task_id=f"task-{intent}-2",
            checkpointer=checkpointer,
            subagent_model=object(),
        )
    )
    assert ans2 == f"{expected_assistant}第2轮直答结论"
    assert len(received_sub_inputs[1]) == 3
    assert received_sub_inputs[1][0].content == f"请帮我查第一轮问题({intent})"
    assert received_sub_inputs[1][1].content == ans1

    # 确认 checkpoint 中保存的仍是纯净用户问题（不含瞬态交付指令）
    probe = workflow_module.build_research_workflow(checkpointer=checkpointer)
    msgs = probe.get_state({"configurable": {"thread_id": thread_id}}).values["messages"]
    assert len(msgs) == 4
    assert msgs[0].content == f"请帮我查第一轮问题({intent})"
    assert "【单源直答交付指令】" not in msgs[0].content
    assert msgs[2].content == "继续深入一下上一个问题"
    assert msgs[3].content == ans2


def test_workflow_deep_research_plan_execute_and_citation_pass(monkeypatch, tmp_path):
    checkpointer = InMemorySaver()
    plan_events: list[dict] = []
    cite_events: list[dict] = []
    route_events: list[dict] = []
    repair_called = False
    observed_runtime: dict[str, str] = {}

    main_agent_module = importlib.import_module("app.agent.main_agent")

    class FakeDeepAgent:
        async def astream(self, stream_input, **kwargs):
            observed_runtime["routing"] = main_agent_module._runtime_routing_block_ctx.get()
            observed_runtime["memory"] = main_agent_module._runtime_memory_block_ctx.get()
            observed_runtime["path"] = main_agent_module._runtime_path_instruction_ctx.get()
            answer = (
                "综合本地笔记与高频题库，Redis AOF 支持 everysec 刷盘 [E1]。\n\n"
                "## 参考来源\n- [E1] kb/redis_notes.md"
            )
            yield ("messages", (AIMessageChunk(content=answer), {"langgraph_node": "model"}))
            yield ("updates", {"model": {"messages": [AIMessage(content=answer)]}})

    class ForbiddenRepairLLM:
        async def astream(self, _messages):
            nonlocal repair_called
            repair_called = True
            yield AIMessageChunk(content="should not run")

    fake_plan = ResearchPlan(
        goal="对比 Redis 持久化与高频考点",
        delivery_format="direct_answer",
        steps=[
            PlanStep(
                step_id=1,
                title="检索本地笔记",
                target_agent="知识库助手",
                query_focus="Redis RDB 与 AOF",
                parallel_group=1,
            ),
            PlanStep(
                step_id=2,
                title="整合结论",
                target_agent="主智能体",
                query_focus="综合输出",
                parallel_group=2,
            ),
        ],
        parallel_hint="阶段 1 检索后阶段 2 整合",
        latency_ms=120,
        model="qwen-flash",
    )

    monkeypatch.setattr(workflow_module, "is_intent_routing_enabled", lambda: True)
    monkeypatch.setattr(workflow_module, "is_explicit_planner_enabled", lambda: True)
    monkeypatch.setattr(
        workflow_module,
        "route_intent",
        lambda *_a, **_kw: RouteDecision(
            intent="deep_research",
            source="rule_l0",
            confidence=1.0,
            reason="多源深研",
        ),
    )
    monkeypatch.setattr(
        workflow_module, "generate_research_plan", lambda *_a, **_kw: fake_plan
    )
    monkeypatch.setattr(
        workflow_module, "create_main_agent", lambda *_a, **_kw: FakeDeepAgent()
    )
    monkeypatch.setattr(workflow_module.monitor, "report_intent_routed", route_events.append)
    monkeypatch.setattr(workflow_module.monitor, "report_plan_generated", plan_events.append)
    monkeypatch.setattr(workflow_module.monitor, "report_citation_check", cite_events.append)
    monkeypatch.setattr(workflow_module.monitor, "report_answer_delta", lambda _t: None)

    task_id = "task-deep-pass-1"
    ledger, ledger_tok = start_evidence_ledger(task_id, session_dir=tmp_path)
    ledger.record(
        "kb",
        "redis_notes.md",
        "Redis AOF 支持 everysec 刷盘策略",
        file_path="kb/redis_notes.md",
    )
    try:
        state = asyncio.run(
            workflow_module.run_research_workflow(
                query="结合本地笔记和大厂考频分析 Redis 持久化",
                thread_id="thread-deep-pass-1",
                task_id=task_id,
                checkpointer=checkpointer,
                memory_block="【长期记忆参考】\n- 先给结论",
                path_instruction="【工作环境指令】\n工作目录: output/s1",
                repair_model=ForbiddenRepairLLM(),
                return_state=True,
            )
        )
    finally:
        reset_evidence_ledger(ledger_tok)

    assert isinstance(state, dict)
    assert state["execution_mode"] == "deep_research"
    assert route_events[-1]["hard_routed"] is False
    assert route_events[-1]["execution_mode"] == "deep_research"
    assert len(plan_events) == 1
    assert plan_events[0]["goal"] == "对比 Redis 持久化与高频考点"
    assert "【结构化执行规划】" in observed_runtime["routing"]
    assert "先给结论" in observed_runtime["memory"]
    assert "output/s1" in observed_runtime["path"]

    assert repair_called is False
    assert state["repair_attempts"] == 0
    assert len(cite_events) == 1
    assert cite_events[0]["passed"] is True
    assert cite_events[0]["action"] == "passed"
    assert cite_events[0]["valid_evidence_id_ratio"] == 1.0


def test_workflow_bounded_citation_repair_loop_succeeds_and_updates_checkpoint(
    monkeypatch, tmp_path
):
    checkpointer = InMemorySaver()
    cite_events: list[dict] = []
    resets: list[str] = []
    deltas: list[str] = []

    class HallucinatingDeepAgent:
        async def astream(self, _stream_input, **kwargs):
            bad_draft = (
                "根据检索结果，Redis AOF 默认每秒刷盘一次 [E99]。\n\n"
                "## 参考来源\n- [E99] 虚构来源"
            )
            yield ("updates", {"model": {"messages": [AIMessage(content=bad_draft)]}})

    repaired_text = (
        "根据检索结果，Redis AOF 默认每秒刷盘一次 [E1]。\n\n"
        "## 参考来源\n- [E1] kb/redis_notes.md"
    )
    repair_llm = _StreamingStubLLM([[repaired_text]])

    monkeypatch.setattr(workflow_module, "is_intent_routing_enabled", lambda: True)
    monkeypatch.setattr(workflow_module, "is_explicit_planner_enabled", lambda: False)
    monkeypatch.setattr(
        workflow_module,
        "route_intent",
        lambda *_a, **_kw: RouteDecision(
            intent="deep_research", source="rule_l0", confidence=1.0, reason="深研"
        ),
    )
    monkeypatch.setattr(
        workflow_module, "create_main_agent", lambda *_a, **_kw: HallucinatingDeepAgent()
    )
    monkeypatch.setattr(workflow_module.monitor, "report_intent_routed", lambda _p: None)
    monkeypatch.setattr(workflow_module.monitor, "report_citation_check", cite_events.append)
    monkeypatch.setattr(workflow_module.monitor, "report_answer_reset", lambda: resets.append("reset"))
    monkeypatch.setattr(workflow_module.monitor, "report_answer_delta", deltas.append)

    task_id = "task-repair-ok-1"
    thread_id = "thread-repair-ok-1"
    ledger, ledger_tok = start_evidence_ledger(task_id, session_dir=tmp_path)
    ledger.record(
        "kb",
        "redis_notes.md",
        "Redis AOF appendfsync 默认 everysec",
        file_path="kb/redis_notes.md",
    )
    try:
        state = asyncio.run(
            workflow_module.run_research_workflow(
                query="分析 Redis AOF 刷盘策略",
                thread_id=thread_id,
                task_id=task_id,
                checkpointer=checkpointer,
                repair_model=repair_llm,
                citation_max_repair_attempts=1,
                return_state=True,
            )
        )
    finally:
        reset_evidence_ledger(ledger_tok)

    assert isinstance(state, dict)
    # 核验共运行 2 次：第 1 次触发 repair，第 2 次复验 passed
    assert [e["action"] for e in cite_events] == ["repair", "passed"]
    assert cite_events[0]["passed"] is False
    assert cite_events[0]["invalid_evidence_ids"] == ["E99"]
    assert cite_events[0]["attempt"] == 1
    assert cite_events[1]["passed"] is True
    assert cite_events[1]["cited_ids"] == ["E1"]
    assert cite_events[1]["attempt"] == 1

    assert len(repair_llm.calls) == 1
    assert "E99" in repair_llm.calls[0][-1].content
    assert "[E1]" in repair_llm.calls[0][-1].content
    assert resets == ["reset"]
    assert state["draft_answer"] == repaired_text
    assert state["repair_attempts"] == 1

    # 验证 checkpoint 中按同一 AIMessage.id 原地替换了修复后的回答，没有产生重复 AIMessage
    probe = workflow_module.build_research_workflow(checkpointer=checkpointer)
    msgs = probe.get_state({"configurable": {"thread_id": thread_id}}).values["messages"]
    assert len(msgs) == 2
    assert isinstance(msgs[0], HumanMessage)
    assert isinstance(msgs[1], AIMessage) and msgs[1].content == repaired_text


def test_workflow_bounded_citation_repair_never_loops_past_max_attempts(
    monkeypatch, tmp_path
):
    checkpointer = InMemorySaver()
    cite_events: list[dict] = []

    class AlwaysBadDeepAgent:
        async def astream(self, _stream_input, **kwargs):
            yield (
                "updates",
                {
                    "model": {
                        "messages": [
                            AIMessage(content="初稿引用了不存在的 [E99]。\n\n## 参考来源\n- [E99] 假")
                        ]
                    }
                },
            )

    # 修复模型依然给出无效编号 [E88]，验证最多回环 citation_max_repair_attempts=1 次后强制终止
    stubborn_repair_llm = _StreamingStubLLM(
        [["纠偏后依然错误引用了 [E88]。\n\n## 参考来源\n- [E88] 仍旧虚构"]]
    )

    monkeypatch.setattr(workflow_module, "is_intent_routing_enabled", lambda: True)
    monkeypatch.setattr(workflow_module, "is_explicit_planner_enabled", lambda: False)
    monkeypatch.setattr(
        workflow_module,
        "route_intent",
        lambda *_a, **_kw: RouteDecision(
            intent="deep_research", source="rule_l0", confidence=1.0, reason="深研"
        ),
    )
    monkeypatch.setattr(
        workflow_module, "create_main_agent", lambda *_a, **_kw: AlwaysBadDeepAgent()
    )
    monkeypatch.setattr(workflow_module.monitor, "report_intent_routed", lambda _p: None)
    monkeypatch.setattr(workflow_module.monitor, "report_citation_check", cite_events.append)
    monkeypatch.setattr(workflow_module.monitor, "report_answer_reset", lambda: None)
    monkeypatch.setattr(workflow_module.monitor, "report_answer_delta", lambda _t: None)

    task_id = "task-repair-cap-1"
    ledger, ledger_tok = start_evidence_ledger(task_id, session_dir=tmp_path)
    ledger.record(
        "kb",
        "mysql_notes.md",
        "InnoDB 使用 MVCC 配合 ReadView 实现非锁定一致性读",
        file_path="kb/mysql_notes.md",
    )
    try:
        state = asyncio.run(
            workflow_module.run_research_workflow(
                query="分析 InnoDB MVCC",
                thread_id="thread-repair-cap-1",
                task_id=task_id,
                checkpointer=checkpointer,
                repair_model=stubborn_repair_llm,
                citation_max_repair_attempts=1,
                return_state=True,
            )
        )
    finally:
        reset_evidence_ledger(ledger_tok)

    assert isinstance(state, dict)
    assert len(stubborn_repair_llm.calls) == 1
    assert state["repair_attempts"] == 1
    assert [e["action"] for e in cite_events] == ["repair", "limit_reached"]
    assert cite_events[1]["passed"] is False
    assert cite_events[1]["attempt"] == 1
    assert cite_events[1]["invalid_evidence_ids"] == ["E88"]


def test_workflow_respects_cancellation_and_main_agent_dispatch_toggle(
    monkeypatch, tmp_path
):
    # 1) 取消信号立即中断工作流
    monkeypatch.setattr(workflow_module, "is_cancel_requested", lambda tid: tid == "task-cancel-wf")
    with pytest.raises(TaskCancelledError):
        asyncio.run(
            workflow_module.run_research_workflow(
                query="测试取消",
                thread_id="thread-cancel-wf",
                task_id="task-cancel-wf",
                checkpointer=InMemorySaver(),
            )
        )

    # 2) run_deep_agent 在 ENABLE_WORKFLOW_GRAPH=true 且使用 BaseCheckpointSaver 时走 run_research_workflow
    main_agent_module = importlib.import_module("app.agent.main_agent")
    workflow_invoked: list[dict] = []

    class RealInMemoryContext:
        def __init__(self, saver):
            self._saver = saver

        async def __aenter__(self):
            return self._saver

        async def __aexit__(self, exc_type, exc, tb):
            pass

    class InMemorySaverWithSetup(InMemorySaver):
        async def setup(self):
            return None

    class FakeAsyncPostgresSaver:
        @classmethod
        def from_conn_string(cls, _conn):
            return RealInMemoryContext(InMemorySaverWithSetup())

    async def fake_run_workflow(**kwargs):
        workflow_invoked.append(kwargs)
        return "来自 StateGraph 工作流的最终答案"

    monkeypatch.setattr(workflow_module, "is_cancel_requested", lambda _tid: False)
    monkeypatch.setattr(main_agent_module, "AsyncPostgresSaver", FakeAsyncPostgresSaver)
    monkeypatch.setattr(main_agent_module, "project_root_path", tmp_path)
    monkeypatch.setattr(main_agent_module, "is_cancel_requested", lambda _tid: False)
    monkeypatch.setattr(main_agent_module, "is_long_term_memory_enabled", lambda: False)
    monkeypatch.setattr(main_agent_module.monitor, "report_session_dir", lambda _p: None)
    monkeypatch.setattr(main_agent_module.monitor, "report_file_generated", lambda _p: None)
    monkeypatch.setattr(
        main_agent_module,
        "settings",
        SimpleNamespace(
            postgres_checkpoint_database_url="postgresql://ckpt/test",
            enable_workflow_graph=True,
        ),
    )
    monkeypatch.setenv("ENABLE_WORKFLOW_GRAPH", "true")
    monkeypatch.setattr(workflow_module, "run_research_workflow", fake_run_workflow)

    ans = asyncio.run(
        main_agent_module.run_deep_agent(
            "你好",
            "thread-main-dispatch-1",
            task_id="task-main-dispatch-1",
            user_id="tester",
        )
    )
    assert ans == "来自 StateGraph 工作流的最终答案"
    assert len(workflow_invoked) == 1
    assert workflow_invoked[0]["query"] == "你好"
    assert isinstance(workflow_invoked[0]["checkpointer"], InMemorySaverWithSetup)
