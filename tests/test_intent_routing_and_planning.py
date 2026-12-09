"""三级意图路由（L0/L1/L2）与显式研搜规划（Planner）单元测试与集成验证。"""

from __future__ import annotations

import asyncio
import importlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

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
from langchain.agents.middleware import ModelRequest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult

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
from app.repositories import task_repository
from app.routing import intent_router as router_module
from app.routing import planner as planner_module
from app.routing.intent_router import (
    ROUTE_UTTERANCES,
    format_route_hint_for_prompt,
    is_intent_routing_enabled,
    is_semantic_router_enabled,
    reset_intent_router,
    route_intent,
)
from app.routing.planner import (
    format_plan_for_prompt,
    generate_research_plan,
    is_explicit_planner_enabled,
)
from app.routing.schemas import PlanStep, ResearchPlan, RouteDecision


@pytest.fixture(autouse=True)
def reset_router_and_db(monkeypatch):
    reset_intent_router()
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    monkeypatch.setattr("app.services.task_events.publish_task_event", lambda _m: None)
    monkeypatch.setattr("app.services.redis_service.clear_cancel", lambda _id: None)
    monkeypatch.setattr("app.services.research_service.clear_cancel", lambda _id: None)
    monkeypatch.setattr("app.api.monitor.is_cancel_requested", lambda _id: False)
    yield
    reset_intent_router()


# =====================================================================
# 1. Schema 与配置开关测试
# =====================================================================


def test_route_decision_and_research_plan_event_payloads():
    decision = RouteDecision(
        intent="single_kb",
        source="semantic_l1",
        confidence=0.88765,
        reason="命中知识库语义",
        latency_ms=65,
        top_candidates=[{"route": "single_kb", "score": 0.8877}],
    )
    assert decision.target_subagent == "知识库助手"
    payload = decision.to_event_payload()
    assert payload["intent"] == "single_kb"
    assert payload["intent_label"] == "知识库单源检索"
    assert payload["source"] == "semantic_l1"
    assert payload["source_label"] == "L1 语义路由"
    assert payload["confidence"] == 0.8877
    assert payload["target_subagent"] == "知识库助手"
    assert payload["latency_ms"] == 65
    assert payload["top_candidates"] == [{"route": "single_kb", "score": 0.8877}]

    plan = ResearchPlan(
        goal="对比 Redis 与 Kafka 持久化机制",
        delivery_format="markdown_file",
        steps=[
            PlanStep(
                step_id=1,
                title="检索本地笔记",
                target_agent="知识库助手",
                query_focus="Redis RDB/AOF 与 Kafka 日志刷盘",
                parallel_group=1,
            ),
            PlanStep(
                step_id=2,
                title="整理并导出报告",
                target_agent="主智能体",
                query_focus="横向对比并导出 Markdown",
                parallel_group=2,
            ),
        ],
        parallel_hint="阶段 1 检索后由阶段 2 汇总",
        latency_ms=320,
        model="qwen-flash",
    )
    plan_payload = plan.to_event_payload()
    assert plan_payload["goal"] == "对比 Redis 与 Kafka 持久化机制"
    assert plan_payload["delivery_format"] == "markdown_file"
    assert len(plan_payload["steps"]) == 2
    assert plan_payload["steps"][0]["parallel_group"] == 1
    assert plan_payload["latency_ms"] == 320
    assert plan_payload["model"] == "qwen-flash"


def test_dynamic_feature_flags_and_simple_namespace_compat(monkeypatch):
    # 兼容 test_agent_checkpoint 中的精简 SimpleNamespace settings
    monkeypatch.setattr(
        config_module,
        "settings",
        SimpleNamespace(postgres_checkpoint_database_url="postgresql://ckpt/test"),
    )
    for var in (
        "ENABLE_INTENT_ROUTING",
        "ENABLE_SEMANTIC_ROUTER",
        "ENABLE_EXPLICIT_PLANNER",
        "PLANNER_LLM_MODEL",
        "SUBAGENT_LLM_MODEL",
        "LLM_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)

    assert is_intent_routing_enabled() is True
    assert is_semantic_router_enabled() is True
    assert is_explicit_planner_enabled() is True
    assert router_module.resolve_planner_model_name() == "qwen-flash"

    monkeypatch.setenv("ENABLE_INTENT_ROUTING", "false")
    monkeypatch.setenv("ENABLE_SEMANTIC_ROUTER", "0")
    monkeypatch.setenv("ENABLE_EXPLICIT_PLANNER", "off")
    assert is_intent_routing_enabled() is False
    assert is_semantic_router_enabled() is False
    assert is_explicit_planner_enabled() is False

    monkeypatch.setenv("SUBAGENT_LLM_MODEL", "qwen-turbo")
    assert router_module.resolve_planner_model_name() == "qwen-turbo"
    monkeypatch.setenv("PLANNER_LLM_MODEL", "qwen-flash-custom")
    assert router_module.resolve_planner_model_name() == "qwen-flash-custom"


# =====================================================================
# 2. L0 硬规则路由测试
# =====================================================================


def test_l0_rules_uploaded_files_and_export_and_multi_source(monkeypatch):
    # 确保 L0 命中时不触发 L1/L2
    def _fail(*_args, **_kwargs):
        raise AssertionError("L0 硬规则命中后不应调用 L1/L2")

    monkeypatch.setattr(router_module, "_run_l1_semantic_router", _fail)
    monkeypatch.setattr(router_module, "_run_l2_llm_router", _fail)

    # 1) 附件上传触发 deep_research
    d_file = route_intent("帮我看下内容", has_uploaded_files=True)
    assert d_file.source == "rule_l0"
    assert d_file.intent == "deep_research"
    assert d_file.confidence == 1.0
    assert d_file.latency_ms == 0

    # 2) 导出 Markdown / PDF 触发 deep_research
    for q in (
        "整理 Redis 持久化要点并导出 Markdown 文件",
        "把这份分析保存为 PDF 报告",
        "生成一份 Agent 综述报告.md",
    ):
        d_export = route_intent(q)
        assert d_export.source == "rule_l0"
        assert d_export.intent == "deep_research"
        assert d_export.confidence == 1.0

    # 3) 多源关键词同时命中 >=2 个触发 deep_research
    d_multi = route_intent("结合我的本地笔记和字节大厂高频考频统计分析一下动态规划")
    assert d_multi.source == "rule_l0"
    assert d_multi.intent == "deep_research"
    assert d_multi.confidence == 0.95
    assert "数据库" in d_multi.reason and "知识库" in d_multi.reason


def test_l0_rules_explicit_single_agent_and_greeting(monkeypatch):
    def _fail(*_args, **_kwargs):
        raise AssertionError("L0 硬规则命中后不应调用 L1/L2")

    monkeypatch.setattr(router_module, "_run_l1_semantic_router", _fail)
    monkeypatch.setattr(router_module, "_run_l2_llm_router", _fail)

    d_kb = route_intent("请使用知识库助手帮我找一下 Redis AOF 重写机制")
    assert d_kb.source == "rule_l0"
    assert d_kb.intent == "single_kb"
    assert d_kb.target_subagent == "知识库助手"
    assert d_kb.confidence == 0.96

    d_db = route_intent("调用数据库查询助手看看高频算法题排名")
    assert d_db.source == "rule_l0"
    assert d_db.intent == "single_db"
    assert d_db.target_subagent == "数据库查询助手"
    assert d_db.confidence == 0.96

    d_web = route_intent("请使用网络搜索工具查一下 LangGraph 更新")
    assert d_web.source == "rule_l0"
    assert d_web.intent == "single_web"
    assert d_web.target_subagent == "网络搜索助手"
    assert d_web.confidence == 0.96

    # 同时显式点名多个助手 -> deep_research
    d_both = route_intent("先让知识库助手查原理，再让数据库查询助手看考频")
    assert d_both.source == "rule_l0"
    assert d_both.intent == "deep_research"

    # 极短寒暄 -> direct_chat
    for greeting in ("你好", "您好！", "hi", "谢谢你", "你是谁？", "能做什么"):
        d_greet = route_intent(greeting)
        assert d_greet.source == "rule_l0"
        assert d_greet.intent == "direct_chat"
        assert d_greet.confidence == 0.98
        assert d_greet.latency_ms == 0

    # 空输入 -> direct_chat
    d_empty = route_intent("   ")
    assert d_empty.source == "rule_l0"
    assert d_empty.intent == "direct_chat"


def test_l0_followup_pronoun_skips_l1_and_routes_to_l2(monkeypatch):
    l1_called = False
    l2_calls: list[dict] = []

    def fake_l1(_query: str):
        nonlocal l1_called
        l1_called = True
        return None, []

    def fake_l2(query: str, *, recent_history="", top_candidates=None, skip_l1_reason=False):
        l2_calls.append(
            {
                "query": query,
                "recent_history": recent_history,
                "top_candidates": top_candidates,
                "skip_l1_reason": skip_l1_reason,
            }
        )
        return RouteDecision(
            intent="deep_research",
            source="llm_l2",
            confidence=0.88,
            reason="多轮追问结合考频展开",
            latency_ms=120,
        )

    monkeypatch.setattr(router_module, "_run_l1_semantic_router", fake_l1)
    monkeypatch.setattr(router_module, "_run_l2_llm_router", fake_l2)

    decision = route_intent(
        "刚才那个结论再结合大厂考频帮我展开说说",
        recent_history="上一轮讨论了 Redis 持久化原理",
    )
    assert l1_called is False
    assert len(l2_calls) == 1
    assert l2_calls[0]["skip_l1_reason"] is True
    assert "Redis 持久化" in l2_calls[0]["recent_history"]
    assert decision.source == "llm_l2"
    assert decision.intent == "deep_research"


# =====================================================================
# 3. L1 semantic-router（命中、低分/margin 回退、本地缓存复用、无 Key 降级）
# =====================================================================


def _unit_vec(index: int, dim: int = 8) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[index] = 1.0
    return v


def _make_fake_embedding_client(embed_calls: list[list[str]], query_vectors: dict[str, np.ndarray]):
    """构造确定性 EmbeddingClient：5 类锚点分别映射到 5 个正交基向量，便于精准验证余弦相似度与 margin。"""
    route_to_axis = {
        "direct_chat": 0,
        "single_db": 1,
        "single_kb": 2,
        "single_web": 3,
        "deep_research": 4,
    }
    utterance_to_vec: dict[str, np.ndarray] = {}
    for route_name, utterances in ROUTE_UTTERANCES.items():
        axis = route_to_axis[route_name]
        for u in utterances:
            utterance_to_vec[u] = _unit_vec(axis)

    class FakeEmbeddingClient:
        def __init__(self, *, base_url: str, api_key: str, model: str):
            self.base_url = base_url
            self.api_key = api_key
            self.model = model

        def embed_texts(self, texts: list[str], batch_size: int = 10) -> np.ndarray:
            embed_calls.append(list(texts))
            rows = []
            for t in texts:
                if t in query_vectors:
                    rows.append(query_vectors[t])
                elif t in utterance_to_vec:
                    rows.append(utterance_to_vec[t])
                else:
                    rows.append(_unit_vec(7))
            return np.vstack(rows).astype(np.float32)

    return FakeEmbeddingClient


def test_l1_semantic_router_hit_cache_reuse_and_fallbacks(monkeypatch, tmp_path):
    cache_file = tmp_path / "semantic_router_cache.json"
    monkeypatch.setenv("EMBEDDING_BASE_URL", "https://emb.example/v1")
    monkeypatch.setenv("EMBEDDING_API_KEY", "sk-emb-test")
    monkeypatch.setenv("EMBEDDING_MODEL", "BAAI/bge-m3")
    monkeypatch.setenv("SEMANTIC_ROUTER_CACHE_PATH", str(cache_file))
    monkeypatch.setenv("SEMANTIC_ROUTER_THRESHOLD", "0.72")
    monkeypatch.setenv("SEMANTIC_ROUTER_MARGIN", "0.06")
    monkeypatch.setenv("ENABLE_SEMANTIC_ROUTER", "true")

    # 构造 3 个测试 query 的向量：
    # 1) 高分 + 大 margin -> 命中 single_kb
    vec_high_kb = np.array([0.0, 0.1, 0.995, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    vec_high_kb /= np.linalg.norm(vec_high_kb)
    # 2) 低分（< 0.72）-> 回退 L2
    vec_low_score = np.array([0.0, 0.0, 0.50, 0.0, 0.0, 0.0, 0.0, 0.866], dtype=np.float32)
    vec_low_score /= np.linalg.norm(vec_low_score)
    # 3) 高分但 margin 不足（single_kb ~0.73 vs single_web ~0.68 -> diff ~0.04 < 0.06）-> 回退 L2
    vec_tight_margin = np.array([0.0, 0.0, 0.725, 0.688, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    vec_tight_margin /= np.linalg.norm(vec_tight_margin)

    q_hit = "回顾本地笔记里 Redis 渐进式 Rehash 流程"
    q_low = "聊聊架构设计中的一般取舍思路"
    q_margin = "对比一下开源检索方案的实现原理"

    embed_calls: list[list[str]] = []
    fake_cls = _make_fake_embedding_client(
        embed_calls,
        {
            q_hit: vec_high_kb,
            q_low: vec_low_score,
            q_margin: vec_tight_margin,
        },
    )
    monkeypatch.setattr(router_module, "EmbeddingClient", fake_cls)

    l2_received: list[dict] = []

    def fake_l2(query: str, *, recent_history="", top_candidates=None, skip_l1_reason=False):
        l2_received.append(
            {"query": query, "top_candidates": list(top_candidates or [])}
        )
        return RouteDecision(
            intent="deep_research",
            source="llm_l2",
            confidence=0.81,
            reason="L2 兜底判定",
            top_candidates=list(top_candidates or []),
        )

    monkeypatch.setattr(router_module, "_run_l2_llm_router", fake_l2)

    # 第一次调用：冷启动编码所有锚点样例 + 写入本地缓存文件 + 编码 query
    d1 = route_intent(q_hit)
    assert d1.source == "semantic_l1"
    assert d1.intent == "single_kb"
    assert d1.target_subagent == "知识库助手"
    assert d1.confidence >= 0.95
    assert len(d1.top_candidates) == 3
    assert d1.top_candidates[0]["route"] == "single_kb"
    assert cache_file.is_file()
    cache_payload = json.loads(cache_file.read_text(encoding="utf-8"))
    total_anchors = sum(len(u) for u in ROUTE_UTTERANCES.values())
    assert len(cache_payload["embeddings"]) == total_anchors
    assert any(len(batch) > 1 for batch in embed_calls)  # 首次编码了锚点

    # 重置内存单例后二次加载：必须直接命中缓存文件，不再对锚点调用 embed_texts！
    embed_calls.clear()
    reset_intent_router()
    d2 = route_intent(q_hit)
    assert d2.source == "semantic_l1"
    assert d2.intent == "single_kb"
    assert embed_calls == [[q_hit]]  # 仅对 query 编码 1 次，锚点零重算！

    # 低分回退 L2（且携带 top_candidates）
    d_low = route_intent(q_low)
    assert d_low.source == "llm_l2"
    assert l2_received[-1]["query"] == q_low
    assert len(l2_received[-1]["top_candidates"]) == 3
    assert l2_received[-1]["top_candidates"][0]["score"] < 0.72

    # margin 不足回退 L2
    d_margin = route_intent(q_margin)
    assert d_margin.source == "llm_l2"
    assert l2_received[-1]["query"] == q_margin
    cands = l2_received[-1]["top_candidates"]
    assert cands[0]["score"] >= 0.72
    assert (cands[0]["score"] - cands[1]["score"]) < 0.06


def test_l1_graceful_degradation_when_missing_embedding_key(monkeypatch):
    monkeypatch.setenv("EMBEDDING_API_KEY", "")
    monkeypatch.setenv("ENABLE_SEMANTIC_ROUTER", "true")

    l2_called = False

    def fake_l2(query: str, **_kwargs):
        nonlocal l2_called
        l2_called = True
        return RouteDecision(
            intent="single_web",
            source="llm_l2",
            confidence=0.84,
            reason="缺 Embedding Key 平滑回退 L2",
        )

    monkeypatch.setattr(router_module, "_run_l2_llm_router", fake_l2)

    decision = route_intent("查一下 OpenAI 最新发布的框架特性")
    assert l2_called is True
    assert decision.source == "llm_l2"
    assert decision.intent == "single_web"
    assert decision.target_subagent == "网络搜索助手"


# =====================================================================
# 4. L2 轻量 LLM 兜底测试（structured output / JSON fallback / 异常降级）
# =====================================================================


def test_l2_llm_router_structured_json_fallback_and_error_degradation(monkeypatch):
    monkeypatch.setenv("ENABLE_SEMANTIC_ROUTER", "false")

    # 场景 A：with_structured_output 直接成功
    class StructuredSuccessLLM:
        def with_structured_output(self, schema):
            class _Runner:
                def invoke(self, _messages):
                    return schema(
                        intent="single_db",
                        confidence=0.91,
                        reason="需要按公司统计高频面试题",
                    )

            return _Runner()

    monkeypatch.setattr(router_module, "create_llm", lambda *_a, **_kw: StructuredSuccessLLM())
    d_struct = route_intent("统计一下字节跳动高频算法题")
    assert d_struct.source == "llm_l2"
    assert d_struct.intent == "single_db"
    assert d_struct.target_subagent == "数据库查询助手"
    assert d_struct.confidence == 0.91

    # 场景 B：with_structured_output 抛异常 -> JSON 代码块文本回退成功
    class JsonFallbackLLM:
        def with_structured_output(self, _schema):
            raise NotImplementedError("endpoint does not support structured output")

        def invoke(self, _messages):
            return AIMessage(
                content=(
                    "分析结果如下：\n```json\n"
                    '{"intent": "single_web", "confidence": 0.87, "reason": "需要检索最新外部发布动态"}\n'
                    "```"
                )
            )

    monkeypatch.setattr(router_module, "create_llm", lambda *_a, **_kw: JsonFallbackLLM())
    d_json = route_intent("查一下 Anthropic 最新动态")
    assert d_json.source == "llm_l2"
    assert d_json.intent == "single_web"
    assert d_json.target_subagent == "网络搜索助手"
    assert d_json.confidence == 0.87

    # 场景 C：模型完全报错 -> 安全降级 fallback + deep_research
    class CrashingLLM:
        def with_structured_output(self, _schema):
            raise RuntimeError("structured failed")

        def invoke(self, _messages):
            raise RuntimeError("upstream 503")

    monkeypatch.setattr(router_module, "create_llm", lambda *_a, **_kw: CrashingLLM())
    d_err = route_intent("帮我分析一个复杂问题")
    assert d_err.source == "fallback"
    assert d_err.intent == "deep_research"
    assert d_err.confidence == 0.0
    assert d_err.target_subagent is None
    assert "降级" in d_err.reason


# =====================================================================
# 5. 显式 Planner 测试
# =====================================================================


def test_explicit_planner_intent_gating_formatting_and_fallback(monkeypatch):
    deep_route = RouteDecision(
        intent="deep_research",
        source="rule_l0",
        confidence=1.0,
        reason="多源研报",
    )

    # 非 deep_research 意图必须直接返回 None，不调用 LLM
    def _fail_llm(*_a, **_kw):
        raise AssertionError("非 deep_research 意图不应调用 Planner LLM")

    monkeypatch.setattr(planner_module, "create_llm", _fail_llm)
    for intent in ("direct_chat", "single_db", "single_kb", "single_web"):
        r = RouteDecision(intent=intent, source="semantic_l1", confidence=0.9, reason="test")
        assert generate_research_plan("测试问题", route=r) is None

    # 开关关闭也返回 None
    monkeypatch.setenv("ENABLE_EXPLICIT_PLANNER", "false")
    assert generate_research_plan("多源分析", route=deep_route) is None
    monkeypatch.setenv("ENABLE_EXPLICIT_PLANNER", "true")

    # 正常生成 ResearchPlan（验证 structured output + 并行组 + delivery_format 推断）
    class FakePlannerLLM:
        def with_structured_output(self, schema):
            class _Runner:
                def invoke(self, _messages):
                    return schema(
                        goal="构建 Agent 上下文工程对比综述",
                        delivery_format="direct_answer",  # 故意给默认值，验证 query 导出提示纠偏为 markdown_file
                        steps=[
                            PlanStep(
                                step_id=1,
                                title="检索本地笔记",
                                target_agent="知识库助手",
                                query_focus="提取本地 Agent 上下文工程笔记",
                                parallel_group=1,
                            ),
                            PlanStep(
                                step_id=2,
                                title="统计高频考频",
                                target_agent="数据库查询助手",
                                query_focus="查询大厂 Agent 高频考题",
                                parallel_group=1,
                            ),
                            PlanStep(
                                step_id=3,
                                title="搜索最新公开资料",
                                target_agent="网络搜索助手",
                                query_focus="检索 2026 年上下文工程最新动态",
                                parallel_group=1,
                            ),
                            PlanStep(
                                step_id=4,
                                title="汇总并导出 Markdown",
                                target_agent="主智能体",
                                query_focus="整合三源证据并保存 Markdown 报告",
                                parallel_group=2,
                            ),
                        ],
                        parallel_hint="",
                    )

            return _Runner()

    monkeypatch.setattr(planner_module, "create_llm", lambda *_a, **_kw: FakePlannerLLM())
    plan = generate_research_plan(
        "结合本地笔记、大厂考频和最新公开资料整理 Agent 上下文工程综述并导出 Markdown",
        route=deep_route,
    )
    assert plan is not None
    assert plan.delivery_format == "markdown_file"
    assert len(plan.steps) == 4
    assert "阶段 1" in plan.parallel_hint
    assert "并行委派" in plan.parallel_hint

    prompt_block = format_plan_for_prompt(plan)
    assert "【结构化执行规划】" in prompt_block
    assert "并行组 1" in prompt_block
    assert "并行组 2" in prompt_block
    assert "parallel_group" in prompt_block
    assert "导出 Markdown 文件" in prompt_block

    # JSON fallback 路径
    class JsonPlannerLLM:
        def with_structured_output(self, _schema):
            raise RuntimeError("no structured output")

        def invoke(self, _messages):
            return AIMessage(
                content=json.dumps(
                    {
                        "goal": "PDF 分析报告",
                        "delivery_format": "pdf_file",
                        "steps": [
                            {
                                "step_id": 1,
                                "title": "收集资料",
                                "target_agent": "网络搜索助手",
                                "query_focus": "最新资料",
                                "parallel_group": 1,
                            },
                            {
                                "step_id": 2,
                                "title": "导出 PDF",
                                "target_agent": "主智能体",
                                "query_focus": "生成 PDF 文件",
                                "parallel_group": 2,
                            },
                        ],
                        "parallel_hint": "先搜索再汇总导出",
                    },
                    ensure_ascii=False,
                )
            )

    monkeypatch.setattr(planner_module, "create_llm", lambda *_a, **_kw: JsonPlannerLLM())
    plan_json = generate_research_plan("调研并导出 PDF", route=deep_route)
    assert plan_json is not None
    assert plan_json.delivery_format == "pdf_file"
    assert len(plan_json.steps) == 2

    # 异常降级返回 None
    class FailingPlannerLLM:
        def with_structured_output(self, _schema):
            raise RuntimeError("planner boom")

        def invoke(self, _messages):
            raise RuntimeError("planner boom 2")

    monkeypatch.setattr(planner_module, "create_llm", lambda *_a, **_kw: FailingPlannerLLM())
    assert generate_research_plan("多源分析", route=deep_route) is None


# =====================================================================
# 6. Monitor 落库 task_events、进度更新与 trace.jsonl 记录测试
# =====================================================================


def test_monitor_intent_routed_and_plan_generated_persist_and_trace(monkeypatch, tmp_path):
    published: list[dict] = []
    monkeypatch.setattr("app.services.task_events.publish_task_event", published.append)

    task_id = "task-route-mon-1"
    thread_id = "thread-route-mon-1"
    out_dir = tmp_path / task_id
    out_dir.mkdir(parents=True, exist_ok=True)

    with SessionLocal() as session:
        task_repository.create_task(session, task_id, thread_id, "测试路由与规划事件落库")

    collector, m_tok = start_task_metrics(task_id, session_dir=out_dir)
    s_tok = context_module.set_session_context(str(out_dir))
    th_tok = context_module.set_thread_context(thread_id)
    ta_tok = context_module.set_task_context(task_id)
    try:
        decision = RouteDecision(
            intent="deep_research",
            source="rule_l0",
            confidence=0.95,
            reason="同时命中多个数据源关键词",
            latency_ms=0,
        )
        monitor.report_intent_routed(decision.to_event_payload())
        with SessionLocal() as session:
            task_after_route = task_repository.get_task(session, task_id)
            assert task_after_route.progress == 10
            assert "深度多源研搜" in (task_after_route.current_step or "")

        plan = ResearchPlan(
            goal="多源对比 Agent 上下文工程",
            delivery_format="markdown_file",
            steps=[
                PlanStep(
                    step_id=1,
                    title="查本地笔记",
                    target_agent="知识库助手",
                    query_focus="上下文工程笔记",
                    parallel_group=1,
                ),
                PlanStep(
                    step_id=2,
                    title="查公开资料",
                    target_agent="网络搜索助手",
                    query_focus="最新论文与框架",
                    parallel_group=1,
                ),
                PlanStep(
                    step_id=3,
                    title="汇总导出",
                    target_agent="主智能体",
                    query_focus="整合导出 Markdown",
                    parallel_group=2,
                ),
            ],
            parallel_hint="阶段 1 并行",
            latency_ms=410,
            model="qwen-flash",
        )
        monitor.report_plan_generated(plan.to_event_payload())
        with SessionLocal() as session:
            task_after_plan = task_repository.get_task(session, task_id)
            assert task_after_plan.progress == 18
            assert "已生成 3 步研搜规划（2 个执行阶段）" in (task_after_plan.current_step or "")
            events = task_repository.list_events(session, task_id)
        finish_task_metrics(task_id, status="success")
    finally:
        reset_task_metrics(m_tok)
        context_module.reset_session_context(s_tok, th_tok, ta_tok)

    assert [e.event_type for e in events] == ["intent_routed", "plan_generated"]
    assert events[0].payload["intent"] == "deep_research"
    assert events[0].payload["source_label"] == "L0 硬规则"
    assert events[1].payload["delivery_format"] == "markdown_file"
    assert len(events[1].payload["steps"]) == 3

    # 验证 Redis Pub/Sub 推送
    assert [p["message"]["event"] for p in published] == ["intent_routed", "plan_generated"]

    # 验证 trace.jsonl 记录
    trace_file = out_dir / "trace.jsonl"
    assert trace_file.is_file()
    rows = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()]
    by_type = {row["event_type"]: row for row in rows}
    assert "intent_routed" in by_type
    assert "plan_generated" in by_type
    assert by_type["intent_routed"]["args"]["intent"] == "deep_research"
    assert by_type["plan_generated"]["latency_ms"] == 410
    assert by_type["plan_generated"]["args"]["goal"] == "多源对比 Agent 上下文工程"


# =====================================================================
# 7. RuntimeContextMiddleware 与 run_deep_agent 集成验证
# =====================================================================


def test_runtime_context_middleware_injects_routing_without_mutating_messages():
    main_agent_module = importlib.import_module("app.agent.main_agent")

    class DummyModel(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "dummy"

        def bind_tools(self, tools, **kwargs):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok"))])

    mw = main_agent_module.RuntimeContextMiddleware()
    orig_human = HumanMessage(content="对比 Agent 上下文工程并导出 Markdown")
    orig_system = SystemMessage(content="STATIC_SYSTEM_PROMPT_FOR_CACHE")
    req = ModelRequest(model=DummyModel(), messages=[orig_human], system_message=orig_system)

    tokens = main_agent_module.set_runtime_context(
        path_instruction="【工作环境指令】\n工作目录: output/s1",
        memory_block="【长期记忆参考】\n- 偏爱对比表格",
        routing_block="【前置意图路由提示】\n- 判定意图：深度多源研搜\n\n【结构化执行规划】\n- 核心目标：对比综述",
    )
    try:
        seen: list[ModelRequest] = []
        mw.wrap_model_call(req, lambda r: seen.append(r) or "ok")
        patched = seen[0]
        # 静态 system_prompt 不得被修改（保留 DashScope Prompt Cache）
        assert patched.system_message.content == "STATIC_SYSTEM_PROMPT_FOR_CACHE"
        # 原 HumanMessage 不得被原地修改
        assert orig_human.content == "对比 Agent 上下文工程并导出 Markdown"
        injected_text = patched.messages[-1].content
        assert isinstance(injected_text, str)
        # 注入顺序严格为 memory_block -> routing_block -> path_instruction
        pos_mem = injected_text.index("【长期记忆参考】")
        pos_route = injected_text.index("【前置意图路由提示】")
        pos_plan = injected_text.index("【结构化执行规划】")
        pos_path = injected_text.index("【工作环境指令】")
        assert pos_mem < pos_route < pos_plan < pos_path
    finally:
        main_agent_module.reset_runtime_context(tokens)

    assert main_agent_module._runtime_routing_block_ctx.get() == ""
    assert main_agent_module._runtime_memory_block_ctx.get() == ""
    assert main_agent_module._runtime_path_instruction_ctx.get() == ""

    # 验证向后兼容 2 元组 reset_runtime_context
    t_path = main_agent_module._runtime_path_instruction_ctx.set("p")
    t_mem = main_agent_module._runtime_memory_block_ctx.set("m")
    main_agent_module.reset_runtime_context((t_path, t_mem))
    assert main_agent_module._runtime_path_instruction_ctx.get() == ""
    assert main_agent_module._runtime_memory_block_ctx.get() == ""


def test_run_deep_agent_injects_routing_and_plan_cleanly_and_resets_on_error(
    monkeypatch, tmp_path
):
    main_agent_module = importlib.import_module("app.agent.main_agent")
    observed_stream_inputs: list[dict] = []
    observed_runtime: dict[str, str] = {}
    reported_events: list[tuple[str, dict]] = []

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
        async def astream(self, stream_input, *, config):
            observed_stream_inputs.append(stream_input)
            observed_runtime["path"] = main_agent_module._runtime_path_instruction_ctx.get()
            observed_runtime["memory"] = main_agent_module._runtime_memory_block_ctx.get()
            observed_runtime["routing"] = main_agent_module._runtime_routing_block_ctx.get()
            yield {
                "model": {
                    "messages": [SimpleNamespace(tool_calls=None, content="最终多源对比结论")]
                }
            }

    fake_decision = RouteDecision(
        intent="deep_research",
        source="rule_l0",
        confidence=1.0,
        reason="命中多源关键词与导出需求",
        latency_ms=0,
    )
    fake_plan = ResearchPlan(
        goal="多源对比 Agent 上下文工程并导出 Markdown",
        delivery_format="markdown_file",
        steps=[
            PlanStep(
                step_id=1,
                title="检索本地笔记",
                target_agent="知识库助手",
                query_focus="上下文工程笔记",
                parallel_group=1,
            ),
            PlanStep(
                step_id=2,
                title="查询大厂考频",
                target_agent="数据库查询助手",
                query_focus="Agent 高频考题",
                parallel_group=1,
            ),
            PlanStep(
                step_id=3,
                title="整合导出 Markdown",
                target_agent="主智能体",
                query_focus="汇总并落盘",
                parallel_group=2,
            ),
        ],
        parallel_hint="阶段 1 并行委派",
        latency_ms=260,
        model="qwen-flash",
    )

    monkeypatch.setattr(main_agent_module, "AsyncPostgresSaver", FakeAsyncPostgresSaver)
    monkeypatch.setattr(main_agent_module, "create_main_agent", lambda _cp: FakeAgent())
    monkeypatch.setattr(main_agent_module, "project_root_path", tmp_path)
    monkeypatch.setattr(main_agent_module, "is_cancel_requested", lambda _tid: False)
    monkeypatch.setattr(main_agent_module, "is_long_term_memory_enabled", lambda: False)
    monkeypatch.setattr(main_agent_module, "is_intent_routing_enabled", lambda: True)
    monkeypatch.setattr(main_agent_module, "is_explicit_planner_enabled", lambda: True)
    monkeypatch.setattr(main_agent_module, "route_intent", lambda *_a, **_kw: fake_decision)
    monkeypatch.setattr(
        main_agent_module, "generate_research_plan", lambda *_a, **_kw: fake_plan
    )
    monkeypatch.setattr(main_agent_module.monitor, "report_session_dir", lambda _p: None)
    monkeypatch.setattr(main_agent_module.monitor, "report_file_generated", lambda _p: None)
    monkeypatch.setattr(
        main_agent_module.monitor,
        "report_intent_routed",
        lambda payload: reported_events.append(("intent_routed", payload)),
    )
    monkeypatch.setattr(
        main_agent_module.monitor,
        "report_plan_generated",
        lambda payload: reported_events.append(("plan_generated", payload)),
    )
    monkeypatch.setattr(
        main_agent_module,
        "settings",
        SimpleNamespace(postgres_checkpoint_database_url="postgresql://ckpt/test"),
    )

    query = "结合本地笔记与大厂考频整理 Agent 上下文工程综述并导出 Markdown"
    ans = asyncio.run(
        main_agent_module.run_deep_agent(
            query,
            "thread-route-int-1",
            task_id="task-route-int-1",
            user_id="tester",
        )
    )

    assert ans == "最终多源对比结论"
    # checkpoint 输入必须保持绝对纯净，不含路由提示、规划块或路径指令
    assert observed_stream_inputs == [{"messages": [{"role": "user", "content": query}]}]
    assert "【前置意图路由提示】" in observed_runtime["routing"]
    assert "【结构化执行规划】" in observed_runtime["routing"]
    assert "并行组 1" in observed_runtime["routing"]
    assert [e[0] for e in reported_events] == ["intent_routed", "plan_generated"]

    # 正常结束后 ContextVar 全部复位
    assert main_agent_module._runtime_routing_block_ctx.get() == ""
    assert main_agent_module._runtime_memory_block_ctx.get() == ""
    assert main_agent_module._runtime_path_instruction_ctx.get() == ""
    assert context_module.get_user_context() is None

    # 验证异常分支同样彻底复位所有 ContextVar
    class FailingAgent:
        async def astream(self, _stream_input, *, config):
            # 在抛异常前确认 routing_block 处于注入态
            assert "【结构化执行规划】" in main_agent_module._runtime_routing_block_ctx.get()
            raise RuntimeError("stream exploded")
            yield {}  # pragma: no cover

    monkeypatch.setattr(main_agent_module, "create_main_agent", lambda _cp: FailingAgent())
    with pytest.raises(RuntimeError, match="stream exploded"):
        asyncio.run(
            main_agent_module.run_deep_agent(
                query,
                "thread-route-err-1",
                task_id="task-route-err-1",
                user_id="tester",
            )
        )

    assert main_agent_module._runtime_routing_block_ctx.get() == ""
    assert main_agent_module._runtime_memory_block_ctx.get() == ""
    assert main_agent_module._runtime_path_instruction_ctx.get() == ""
    assert context_module.get_user_context() is None
    assert context_module.get_task_context() is None
    assert context_module.get_thread_context() is None
    assert context_module.get_session_context() is None


def test_run_deep_agent_skips_planner_for_single_source_and_respects_disable_flag(
    monkeypatch, tmp_path
):
    main_agent_module = importlib.import_module("app.agent.main_agent")
    observed_routing: list[str] = []
    reported: list[str] = []
    planner_called = False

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
        async def astream(self, _stream_input, *, config):
            observed_routing.append(main_agent_module._runtime_routing_block_ctx.get())
            yield {"model": {"messages": [SimpleNamespace(tool_calls=None, content="单源回答")]}}

    def _fail_planner(*_a, **_kw):
        nonlocal planner_called
        planner_called = True
        raise AssertionError("single_kb 不应调用 generate_research_plan")

    monkeypatch.setattr(main_agent_module, "AsyncPostgresSaver", FakeAsyncPostgresSaver)
    monkeypatch.setattr(main_agent_module, "create_main_agent", lambda _cp: FakeAgent())
    monkeypatch.setattr(main_agent_module, "project_root_path", tmp_path)
    monkeypatch.setattr(main_agent_module, "is_cancel_requested", lambda _tid: False)
    monkeypatch.setattr(main_agent_module, "is_long_term_memory_enabled", lambda: False)
    monkeypatch.setattr(main_agent_module, "is_intent_routing_enabled", lambda: True)
    monkeypatch.setattr(main_agent_module, "is_explicit_planner_enabled", lambda: True)
    monkeypatch.setattr(
        main_agent_module,
        "route_intent",
        lambda *_a, **_kw: RouteDecision(
            intent="single_kb",
            source="semantic_l1",
            confidence=0.92,
            reason="命中本地笔记",
            latency_ms=42,
        ),
    )
    monkeypatch.setattr(main_agent_module, "generate_research_plan", _fail_planner)
    monkeypatch.setattr(main_agent_module.monitor, "report_session_dir", lambda _p: None)
    monkeypatch.setattr(main_agent_module.monitor, "report_file_generated", lambda _p: None)
    monkeypatch.setattr(
        main_agent_module.monitor,
        "report_intent_routed",
        lambda _p: reported.append("intent_routed"),
    )
    monkeypatch.setattr(
        main_agent_module.monitor,
        "report_plan_generated",
        lambda _p: reported.append("plan_generated"),
    )
    monkeypatch.setattr(
        main_agent_module,
        "settings",
        SimpleNamespace(postgres_checkpoint_database_url="postgresql://ckpt/test"),
    )

    ans = asyncio.run(
        main_agent_module.run_deep_agent(
            "帮我回顾本地笔记里 Redis 持久化原理",
            "thread-single-kb",
            task_id="task-single-kb",
        )
    )
    assert ans == "单源回答"
    assert planner_called is False
    assert reported == ["intent_routed"]
    assert "【前置意图路由提示】" in observed_routing[0]
    assert "【结构化执行规划】" not in observed_routing[0]

    # 关闭总开关时：路由和规划均跳过，routing_block 为空
    observed_routing.clear()
    reported.clear()
    monkeypatch.setattr(main_agent_module, "is_intent_routing_enabled", lambda: False)
    ans2 = asyncio.run(
        main_agent_module.run_deep_agent(
            "关闭路由总开关测试",
            "thread-route-off",
            task_id="task-route-off",
        )
    )
    assert ans2 == "单源回答"
    assert reported == []
    assert observed_routing == [""]


def test_format_route_hint_for_prompt_variants():
    d_chat = RouteDecision(
        intent="direct_chat", source="rule_l0", confidence=0.98, reason="寒暄"
    )
    h_chat = format_route_hint_for_prompt(d_chat)
    assert "轻量直答" in h_chat and "无需委派任何子智能体" in h_chat

    d_kb = RouteDecision(
        intent="single_kb", source="semantic_l1", confidence=0.9, reason="知识库命中"
    )
    h_kb = format_route_hint_for_prompt(d_kb)
    assert "知识库助手" in h_kb and "单源检索任务" in h_kb

    d_deep = RouteDecision(
        intent="deep_research", source="llm_l2", confidence=0.85, reason="多源深研"
    )
    h_deep = format_route_hint_for_prompt(d_deep)
    assert "深度多源研搜" in h_deep and "并行调度" in h_deep
