"""阶段 P3 真机量化评测脚本：三级意图路由 + StateGraph 硬分流 A/B + Mem0 pgvector 跨会话记忆。

运行方式：
    uv run python -m evals.run_routing_memory_eval
    uv run python -m evals.run_routing_memory_eval --experiments A,B,C

产出文件：
    evals/reports/routing_memory_workflow_report.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv())

# 兼容本机 Docker MySQL 默认连接参数（与 .env.example / docker-compose.yaml 保持一致，仅在未设置时补齐）
os.environ.setdefault("MYSQL_HOST", "localhost")
os.environ.setdefault("MYSQL_PORT", "3307")
os.environ.setdefault("AGENT_MYSQL_USER", "deepsearch_ro")
os.environ.setdefault("AGENT_MYSQL_PASSWORD", "deepsearch_ro_pass")
os.environ.setdefault("AGENT_MYSQL_DATABASE", "deepsearch_business")

import psycopg
from langgraph.checkpoint.memory import InMemorySaver

from app.agent.cost_monitor import (
    finish_task_metrics,
    reset_task_metrics,
    start_task_metrics,
)
from app.agent.llm import create_llm, resolve_main_model_name, resolve_subagent_model_name
from app.agent.main_agent import (
    _extract_stream_chunk_answer,
    create_main_agent,
    reset_runtime_context,
    set_runtime_context,
)
from app.agent.workflow import run_research_workflow
from app.api.context import (
    reset_session_context,
    set_session_context,
    set_task_context,
    set_thread_context,
    set_user_context,
)
from app.api.monitor import monitor
from app.core.config import settings
from app.governance.citation_verifier import verify_answer_citations
from app.governance.evidence_ledger import (
    finish_evidence_ledger,
    reset_evidence_ledger,
    start_evidence_ledger,
)
from app.memory.long_term_memory import (
    add_turn_memory,
    delete_all_memories,
    list_memories,
    search_memories,
)
from app.routing import (
    format_plan_for_prompt,
    format_route_hint_for_prompt,
    generate_research_plan,
    route_intent,
)
from app.routing.intent_router import (
    _get_or_build_semantic_router,
    _run_l2_llm_router,
    reset_intent_router,
    resolve_planner_model_name,
)
from app.worker.tasks import extract_long_term_memory_task

DEFAULT_REPORT_PATH = (
    REPO_ROOT / "evals" / "reports" / "routing_memory_workflow_report.json"
)
BENCH_MEM0_USER_ID = "eval_mem0_p3_bench_user"


# ===========================================================================
# 工具函数
# ===========================================================================


def _pct_change(new_val: float, base_val: float) -> float | None:
    if base_val == 0:
        return None
    return round((new_val - base_val) / base_val * 100.0, 2)


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(float(ordered[0]), 2)
    idx = (len(ordered) - 1) * (p / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return round(float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac), 2)


def _mean(values: list[float]) -> float:
    return round(float(statistics.mean(values)), 2) if values else 0.0


def _count_pgvector_rows(user_id: str) -> int:
    table = settings.mem0_collection_name
    with psycopg.connect(settings.mem0_database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"SELECT COUNT(*) FROM {table} WHERE payload->>'user_id' = %s",
                (user_id,),
            )
            row = cur.fetchone()
            return int(row[0]) if row else 0


# ===========================================================================
# 实验 A：三级意图路由准确率 + 免 LLM 路由占比 + 分层延迟对比（24 条真实中文样本）
# ===========================================================================

EXP_A_SAMPLES: list[dict[str, Any]] = [
    # --- direct_chat (4 条) ---
    {
        "id": "R-DC-01",
        "expected_intent": "direct_chat",
        "subtype": "l0_greeting",
        "query": "你好，请问你能做什么？",
        "has_uploaded_files": False,
        "recent_history": "",
    },
    {
        "id": "R-DC-02",
        "expected_intent": "direct_chat",
        "subtype": "l0_thanks",
        "query": "谢谢你的帮助！",
        "has_uploaded_files": False,
        "recent_history": "",
    },
    {
        "id": "R-DC-03",
        "expected_intent": "direct_chat",
        "subtype": "pure_semantic",
        "query": "Python 中列表和元组的核心区别是什么？",
        "has_uploaded_files": False,
        "recent_history": "",
    },
    {
        "id": "R-DC-04",
        "expected_intent": "direct_chat",
        "subtype": "pure_semantic",
        "query": "HTTP 状态码 401 和 403 分别代表什么意思？",
        "has_uploaded_files": False,
        "recent_history": "",
    },
    # --- single_db (5 条) ---
    {
        "id": "R-DB-01",
        "expected_intent": "single_db",
        "subtype": "l0_explicit_agent",
        "query": "调用数据库查询助手，统计字节跳动最常考的高频算法题 Top 5",
        "has_uploaded_files": False,
        "recent_history": "",
    },
    {
        "id": "R-DB-02",
        "expected_intent": "single_db",
        "subtype": "pure_semantic",
        "query": "查一下题库里字节跳动和阿里巴巴最常考的高频算法题排行榜",
        "has_uploaded_files": False,
        "recent_history": "",
    },
    {
        "id": "R-DB-03",
        "expected_intent": "single_db",
        "subtype": "pure_semantic",
        "query": "按公司维度查询业务数据库中面试题的数量分布和占比",
        "has_uploaded_files": False,
        "recent_history": "",
    },
    {
        "id": "R-DB-04",
        "expected_intent": "single_db",
        "subtype": "pure_semantic",
        "query": "统计美团和字节近一年考察频率最高的前十道算法题",
        "has_uploaded_files": False,
        "recent_history": "",
    },
    {
        "id": "R-DB-05",
        "expected_intent": "single_db",
        "subtype": "multi_turn_followup",
        "query": "刚才查到的这些大厂题库统计里，继续按分类统计一下各技术方向的未整理题数",
        "has_uploaded_files": False,
        "recent_history": (
            "用户: 统计业务数据库中各家大厂的面试题总命中次数排名\n"
            "助手: 已通过数据库查询助手查出字节、阿里、腾讯、美团等 8 家大厂的题库命中次数排名。"
        ),
    },
    # --- single_kb (5 条) ---
    {
        "id": "R-KB-01",
        "expected_intent": "single_kb",
        "subtype": "l0_explicit_agent",
        "query": "使用知识库助手，查一下 MySQL InnoDB 事务隔离级别与 MVCC 机制",
        "has_uploaded_files": False,
        "recent_history": "",
    },
    {
        "id": "R-KB-02",
        "expected_intent": "single_kb",
        "subtype": "pure_semantic",
        "query": "回顾一下本地笔记中 Redis 持久化机制与渐进式 Rehash 流程",
        "has_uploaded_files": False,
        "recent_history": "",
    },
    {
        "id": "R-KB-03",
        "expected_intent": "single_kb",
        "subtype": "pure_semantic",
        "query": "在我的本地知识库里检索关于 Redis 缓存穿透击穿雪崩的整理笔记",
        "has_uploaded_files": False,
        "recent_history": "",
    },
    {
        "id": "R-KB-04",
        "expected_intent": "single_kb",
        "subtype": "pure_semantic",
        "query": "查找个人笔记中关于 B+ 树索引与聚簇索引底层结构的复习要点",
        "has_uploaded_files": False,
        "recent_history": "",
    },
    {
        "id": "R-KB-05",
        "expected_intent": "single_kb",
        "subtype": "multi_turn_followup",
        "query": "针对刚才笔记里讲的锁机制，再补充一下本地文档里记录的死锁排查要点",
        "has_uploaded_files": False,
        "recent_history": (
            "用户: 从本地知识库检索 MySQL 行锁与间隙锁的整理笔记\n"
            "助手: 根据本地知识库《MySQL 锁机制面试核心问答》，Next-Key Lock 用于解决幻读问题。"
        ),
    },
    # --- single_web (5 条) ---
    {
        "id": "R-WEB-01",
        "expected_intent": "single_web",
        "subtype": "l0_explicit_agent",
        "query": "让网络搜索助手查一下 LangGraph 最新版本带来了哪些新特性",
        "has_uploaded_files": False,
        "recent_history": "",
    },
    {
        "id": "R-WEB-02",
        "expected_intent": "single_web",
        "subtype": "pure_semantic",
        "query": "搜索一下 OpenAI 近期发布的最新 Agent 开发框架与官方动态",
        "has_uploaded_files": False,
        "recent_history": "",
    },
    {
        "id": "R-WEB-03",
        "expected_intent": "single_web",
        "subtype": "pure_semantic",
        "query": "联网查询 Anthropic 最近发布的 Claude 新模型与工具能力更新",
        "has_uploaded_files": False,
        "recent_history": "",
    },
    {
        "id": "R-WEB-04",
        "expected_intent": "single_web",
        "subtype": "pure_semantic",
        "query": "查一下今年 MCP 协议生态的最新官方规范与主流支持工具",
        "has_uploaded_files": False,
        "recent_history": "",
    },
    {
        "id": "R-WEB-05",
        "expected_intent": "single_web",
        "subtype": "pure_semantic",
        "query": "帮我搜一下近期大模型推理优化和 Context Engineering 的前沿论文",
        "has_uploaded_files": False,
        "recent_history": "",
    },
    # --- deep_research (5 条) ---
    {
        "id": "R-DR-01",
        "expected_intent": "deep_research",
        "subtype": "l0_multi_source",
        "query": "结合题库大厂高频统计和本地笔记，总结字节跳动后端面试核心准备重点",
        "has_uploaded_files": False,
        "recent_history": "",
    },
    {
        "id": "R-DR-02",
        "expected_intent": "deep_research",
        "subtype": "l0_file_export",
        "query": "系统对比主流 AI Agent 记忆架构，并导出为 Markdown 研报文件",
        "has_uploaded_files": False,
        "recent_history": "",
    },
    {
        "id": "R-DR-03",
        "expected_intent": "deep_research",
        "subtype": "l0_uploaded_file",
        "query": "帮我分析这份上传的面试复盘文档，并补充薄弱知识点改进建议",
        "has_uploaded_files": True,
        "recent_history": "",
    },
    {
        "id": "R-DR-04",
        "expected_intent": "deep_research",
        "subtype": "pure_semantic",
        "query": "对 RAG、长上下文与 Agentic Search 进行深度对比调研，输出结构化选型评估结论",
        "has_uploaded_files": False,
        "recent_history": "",
    },
    {
        "id": "R-DR-05",
        "expected_intent": "deep_research",
        "subtype": "multi_turn_followup",
        "query": "基于刚才的初步对比，继续从架构原理、性能瓶颈和工程选型三个维度展开深入调研",
        "has_uploaded_files": False,
        "recent_history": (
            "用户: 调研一下 Mem0 和 Zep 在 Agent 长期记忆中的主要区别\n"
            "助手: 已梳理两者在存储结构和抽取方式上的基本差异。"
        ),
    },
]


def run_experiment_a() -> dict[str, Any]:
    print("\n" + "=" * 72)
    print("[Experiment A] 三级意图路由真机评测（24 条样本 + 纯 L2 对照基线）")
    print("=" * 72)

    # 1. 实测 L1 语义路由从本地缓存复载耗时（零 Embedding API 开销）
    reset_intent_router()
    t_reload0 = time.perf_counter()
    router = _get_or_build_semantic_router()
    l1_cache_reload_ms = round((time.perf_counter() - t_reload0) * 1000.0, 2)
    print(f"  L1 缓存复载耗时: {l1_cache_reload_ms} ms (loaded={router is not None})")

    # 2. 运行三级意图路由（L0 -> L1 -> L2）
    tiered_rows: list[dict[str, Any]] = []
    for sample in EXP_A_SAMPLES:
        t0 = time.perf_counter()
        dec = route_intent(
            sample["query"],
            has_uploaded_files=bool(sample["has_uploaded_files"]),
            recent_history=str(sample["recent_history"]),
        )
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        correct = dec.intent == sample["expected_intent"]
        tiered_rows.append(
            {
                "id": sample["id"],
                "subtype": sample["subtype"],
                "query": sample["query"],
                "expected_intent": sample["expected_intent"],
                "predicted_intent": dec.intent,
                "correct": correct,
                "source": dec.source,
                "confidence": dec.confidence,
                "latency_ms": wall_ms,
                "reported_latency_ms": dec.latency_ms,
                "reason": dec.reason,
                "top_candidates": dec.top_candidates,
            }
        )
        print(
            f"  [3-Tier] {sample['id']} ({sample['subtype']:19s}) "
            f"exp={sample['expected_intent']:13s} pred={dec.intent:13s} "
            f"ok={str(correct):5s} src={dec.source:11s} {wall_ms:7.2f}ms"
        )

    # 3. 运行纯 L2 基线（全部 24 条请求直接走 qwen-flash L2 路由）
    pure_l2_rows: list[dict[str, Any]] = []
    for sample in EXP_A_SAMPLES:
        query_for_l2 = sample["query"]
        if sample["has_uploaded_files"]:
            query_for_l2 += "（注：用户本次附带了上传文件）"
        t0 = time.perf_counter()
        dec = _run_l2_llm_router(
            query_for_l2,
            recent_history=str(sample["recent_history"]),
            skip_l1_reason=(sample["subtype"] == "multi_turn_followup"),
        )
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        correct = dec.intent == sample["expected_intent"]
        pure_l2_rows.append(
            {
                "id": sample["id"],
                "subtype": sample["subtype"],
                "expected_intent": sample["expected_intent"],
                "predicted_intent": dec.intent,
                "correct": correct,
                "source": dec.source,
                "confidence": dec.confidence,
                "latency_ms": wall_ms,
                "reason": dec.reason,
            }
        )
        print(
            f"  [PureL2] {sample['id']} ({sample['subtype']:19s}) "
            f"exp={sample['expected_intent']:13s} pred={dec.intent:13s} "
            f"ok={str(correct):5s} src={dec.source:11s} {wall_ms:7.2f}ms"
        )

    total = len(tiered_rows)
    l0_rows = [r for r in tiered_rows if r["source"] == "rule_l0"]
    l1_rows = [r for r in tiered_rows if r["source"] == "semantic_l1"]
    l2_rows = [r for r in tiered_rows if r["source"] == "llm_l2"]
    fb_rows = [r for r in tiered_rows if r["source"] == "fallback"]

    tiered_correct = sum(1 for r in tiered_rows if r["correct"])
    pure_l2_correct = sum(1 for r in pure_l2_rows if r["correct"])

    tiered_latencies = [r["latency_ms"] for r in tiered_rows]
    pure_l2_latencies = [r["latency_ms"] for r in pure_l2_rows]

    llm_free_count = len(l0_rows) + len(l1_rows)
    tiered_llm_calls = len(l2_rows)
    pure_l2_llm_calls = total

    per_intent_accuracy: dict[str, dict[str, Any]] = {}
    for intent in ("direct_chat", "single_db", "single_kb", "single_web", "deep_research"):
        subset_t = [r for r in tiered_rows if r["expected_intent"] == intent]
        subset_b = [r for r in pure_l2_rows if r["expected_intent"] == intent]
        per_intent_accuracy[intent] = {
            "count": len(subset_t),
            "tiered_correct": sum(1 for r in subset_t if r["correct"]),
            "tiered_accuracy": round(
                sum(1 for r in subset_t if r["correct"]) / max(1, len(subset_t)), 4
            ),
            "pure_l2_correct": sum(1 for r in subset_b if r["correct"]),
            "pure_l2_accuracy": round(
                sum(1 for r in subset_b if r["correct"]) / max(1, len(subset_b)), 4
            ),
        }

    summary = {
        "total_samples": total,
        "embedding_model": os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3"),
        "planner_llm_model": resolve_planner_model_name(),
        "l1_threshold": settings.semantic_router_threshold,
        "l1_margin": settings.semantic_router_margin,
        "l1_cache_reload_ms": l1_cache_reload_ms,
        "tiered_accuracy": round(tiered_correct / total, 4),
        "tiered_correct_count": tiered_correct,
        "l0_count": len(l0_rows),
        "l0_hit_rate": round(len(l0_rows) / total, 4),
        "l0_avg_latency_ms": _mean([r["latency_ms"] for r in l0_rows]),
        "l1_count": len(l1_rows),
        "l1_hit_rate": round(len(l1_rows) / total, 4),
        "l1_avg_latency_ms": _mean([r["latency_ms"] for r in l1_rows]),
        "l2_count": len(l2_rows),
        "l2_trigger_rate": round(len(l2_rows) / total, 4),
        "l2_avg_latency_ms": _mean([r["latency_ms"] for r in l2_rows]),
        "fallback_count": len(fb_rows),
        "llm_free_count": llm_free_count,
        "llm_free_rate": round(llm_free_count / total, 4),
        "tiered_avg_latency_ms": _mean(tiered_latencies),
        "tiered_p50_latency_ms": _percentile(tiered_latencies, 50),
        "tiered_p95_latency_ms": _percentile(tiered_latencies, 95),
        "tiered_routing_llm_calls": tiered_llm_calls,
        "pure_l2_accuracy": round(pure_l2_correct / total, 4),
        "pure_l2_correct_count": pure_l2_correct,
        "pure_l2_avg_latency_ms": _mean(pure_l2_latencies),
        "pure_l2_p50_latency_ms": _percentile(pure_l2_latencies, 50),
        "pure_l2_p95_latency_ms": _percentile(pure_l2_latencies, 95),
        "pure_l2_routing_llm_calls": pure_l2_llm_calls,
        "avg_latency_change_pct": _pct_change(
            _mean(tiered_latencies), _mean(pure_l2_latencies)
        ),
        "p50_latency_change_pct": _pct_change(
            _percentile(tiered_latencies, 50), _percentile(pure_l2_latencies, 50)
        ),
        "routing_llm_calls_change_pct": _pct_change(
            float(tiered_llm_calls), float(pure_l2_llm_calls)
        ),
        "per_intent_accuracy": per_intent_accuracy,
    }
    print(
        f"  => 3-Tier 准确率={summary['tiered_accuracy']*100:.1f}% ({tiered_correct}/{total}), "
        f"免LLM占比={summary['llm_free_rate']*100:.1f}% (L0={len(l0_rows)}, L1={len(l1_rows)}, L2={len(l2_rows)}), "
        f"均耗时={summary['tiered_avg_latency_ms']}ms vs PureL2={summary['pure_l2_avg_latency_ms']}ms "
        f"({summary['avg_latency_change_pct']}%)"
    )
    return {
        "summary": summary,
        "tiered_cases": tiered_rows,
        "pure_l2_cases": pure_l2_rows,
    }


# ===========================================================================
# 实验 B：StateGraph 硬分流 A/B 真机对比（ENABLE_WORKFLOW_GRAPH=true vs false）
# ===========================================================================

EXP_B_CASES: list[dict[str, Any]] = [
    {
        "id": "WF-DC-01",
        "group": "non_deep_research",
        "expected_intent": "direct_chat",
        "label": "direct_chat 寒暄直答",
        "query": "你好，请问你能帮我做什么？",
    },
    {
        "id": "WF-KB-01",
        "group": "non_deep_research",
        "expected_intent": "single_kb",
        "label": "single_kb 本地笔记",
        "query": "回顾一下本地笔记中 MySQL InnoDB 事务隔离级别与 MVCC 机制的核心要点，直接总结并标注来源即可，不需要生成文件。",
    },
    {
        "id": "WF-DB-01",
        "group": "non_deep_research",
        "expected_intent": "single_db",
        "label": "single_db 数据库统计",
        "query": "使用数据库查询助手，统计题库中各家大厂考察的面试题总命中次数排名，直接输出前 8 名统计表格即可，不要生成文件。",
    },
    {
        "id": "WF-WEB-01",
        "group": "non_deep_research",
        "expected_intent": "single_web",
        "label": "single_web 联网动态",
        "query": "让网络搜索助手查一下 LangGraph 近期最新版本带来了哪些核心特性，简明列出 3 到 5 条要点并附来源链接，不要生成文件。",
    },
    {
        "id": "WF-DR-01",
        "group": "deep_research",
        "expected_intent": "deep_research",
        "label": "deep_research 多源研搜（Planner + 引文核验）",
        "query": (
            "结合数据库大厂高频考点统计与本地知识库笔记，总结字节跳动后端面试最常考察的 "
            "Redis 与 MySQL 核心知识点，直接给出一份结构化复习建议并附 [E#] 引用与参考来源，不需要生成文件。"
        ),
    },
]


def _build_eval_path_instruction(rel_dir: str) -> str:
    return f"""
    【工作环境指令】
    工作目录: {rel_dir}

    规则：
    1. 仅当用户明确要求生成/保存文件时才调用文件生成工具；新生成文件必须保存到工作目录：'{rel_dir}/filename'
    2. 读取已上传的文件时，请直接将文件名作为 filename 参数传入（read_file_content）读取工具，不要带上任何目录前缀。
    3. 使用相对路径，禁止使用绝对路径
    """


async def _run_soft_routed_main_agent(
    *,
    query: str,
    thread_id: str,
    path_instruction: str,
    main_llm: Any,
    sub_llm: Any,
) -> dict[str, Any]:
    """完全对齐 main_agent.py 中 ENABLE_WORKFLOW_GRAPH=false 的软路由主智能体分支（InMemorySaver）。"""
    routing_parts: list[str] = []
    decision = await asyncio.to_thread(route_intent, query, has_uploaded_files=False)
    route_payload = decision.to_event_payload()
    route_payload["hard_routed"] = False
    route_payload["execution_mode"] = "soft_main_agent"
    monitor.report_intent_routed(route_payload)

    hint = format_route_hint_for_prompt(decision)
    if hint:
        routing_parts.append(hint)

    plan_payload: dict[str, Any] | None = None
    if decision.intent == "deep_research":
        plan = await asyncio.to_thread(
            generate_research_plan,
            query,
            route=decision,
            has_uploaded_files=False,
            uploaded_files=[],
            memory_block="",
        )
        if plan is not None:
            plan_payload = plan.to_event_payload()
            monitor.report_plan_generated(plan_payload)
            plan_prompt = format_plan_for_prompt(plan)
            if plan_prompt:
                routing_parts.append(plan_prompt)

    routing_block = "\n\n".join(routing_parts)
    runtime_tokens = set_runtime_context(
        path_instruction=path_instruction,
        memory_block="",
        routing_block=routing_block,
    )
    try:
        checkpointer = InMemorySaver()
        agent = create_main_agent(
            checkpointer,
            main_model=main_llm,
            subagent_model=sub_llm,
            enable_db_semantics=True,
            enable_runtime_guard=True,
            enable_evidence_ledger=True,
            enable_long_term_memory=False,
        )
        final_answer = ""
        async for chunk in agent.astream(
            {"messages": [{"role": "user", "content": query}]},
            config={"configurable": {"thread_id": thread_id}},
            stream_mode="updates",
        ):
            if not isinstance(chunk, dict):
                continue
            for node_name, state in chunk.items():
                if not isinstance(state, dict) or "messages" not in state:
                    continue
                raw_messages = state["messages"]
                messages = getattr(raw_messages, "value", raw_messages)
                if not messages or not isinstance(messages, list):
                    continue
                last_msg = messages[-1]
                extracted = _extract_stream_chunk_answer(node_name, last_msg)
                if extracted is not None:
                    final_answer = extracted
    finally:
        reset_runtime_context(runtime_tokens)

    return {
        "answer": final_answer,
        "route_decision": route_payload,
        "research_plan": plan_payload,
        "citation_check": None,
        "repair_attempts": 0,
        "execution_mode": "soft_main_agent",
    }


async def _run_exp_b_single(
    case: dict[str, Any],
    *,
    workflow_graph_enabled: bool,
    main_model_name: str,
    sub_model_name: str,
    work_root: Path,
) -> dict[str, Any]:
    mode_tag = "graph_on" if workflow_graph_enabled else "graph_off"
    case_id = case["id"]
    task_id = f"eval-p3-{mode_tag}-{case_id}-{int(time.time() * 1000) % 100000}"
    thread_id = f"thread-{task_id}"
    session_dir = work_root / f"{mode_tag}_{case_id}"
    session_dir.mkdir(parents=True, exist_ok=True)
    session_dir_str = str(session_dir.resolve()).replace("\\", "/")

    prev_env = {
        "ENABLE_WORKFLOW_GRAPH": os.environ.get("ENABLE_WORKFLOW_GRAPH"),
        "ENABLE_CITATION_SELF_CHECK": os.environ.get("ENABLE_CITATION_SELF_CHECK"),
        "ENABLE_INTENT_ROUTING": os.environ.get("ENABLE_INTENT_ROUTING"),
        "ENABLE_SEMANTIC_ROUTER": os.environ.get("ENABLE_SEMANTIC_ROUTER"),
        "ENABLE_EXPLICIT_PLANNER": os.environ.get("ENABLE_EXPLICIT_PLANNER"),
        "ENABLE_DB_SEMANTICS": os.environ.get("ENABLE_DB_SEMANTICS"),
        "ENABLE_EVIDENCE_LEDGER": os.environ.get("ENABLE_EVIDENCE_LEDGER"),
        "ENABLE_RUNTIME_GUARD": os.environ.get("ENABLE_RUNTIME_GUARD"),
        "ENABLE_LONG_TERM_MEMORY": os.environ.get("ENABLE_LONG_TERM_MEMORY"),
    }
    os.environ["ENABLE_WORKFLOW_GRAPH"] = "true" if workflow_graph_enabled else "false"
    os.environ["ENABLE_CITATION_SELF_CHECK"] = "true"
    os.environ["ENABLE_INTENT_ROUTING"] = "true"
    os.environ["ENABLE_SEMANTIC_ROUTER"] = "true"
    os.environ["ENABLE_EXPLICIT_PLANNER"] = "true"
    os.environ["ENABLE_DB_SEMANTICS"] = "true"
    os.environ["ENABLE_EVIDENCE_LEDGER"] = "true"
    os.environ["ENABLE_RUNTIME_GUARD"] = "true"
    os.environ["ENABLE_LONG_TERM_MEMORY"] = "false"

    s_tok = set_session_context(session_dir_str)
    th_tok = set_thread_context(thread_id)
    ta_tok = set_task_context(task_id)
    u_tok = set_user_context("eval_workflow_ab_user")
    collector, m_tok = start_task_metrics(task_id, session_dir=session_dir)
    ledger, l_tok = start_evidence_ledger(task_id, session_dir=session_dir)

    orig_persist = monitor._persist_event
    monitor._persist_event = lambda *_a, **_kw: None  # type: ignore[method-assign]

    status = "success"
    error_message: str | None = None
    answer = ""
    route_decision: dict[str, Any] = {}
    research_plan: dict[str, Any] | None = None
    online_citation_check: dict[str, Any] | None = None
    repair_attempts = 0
    execution_mode = "unknown"

    t0 = time.perf_counter()
    try:
        main_llm = create_llm(main_model_name, role="main")
        sub_llm = create_llm(sub_model_name, role="subagent")
        path_instruction = _build_eval_path_instruction(".")

        if workflow_graph_enabled:
            checkpointer = InMemorySaver()
            final_state = await asyncio.wait_for(
                run_research_workflow(
                    query=case["query"],
                    thread_id=thread_id,
                    task_id=task_id,
                    user_id="eval_workflow_ab_user",
                    checkpointer=checkpointer,
                    has_uploaded_files=False,
                    uploaded_files=[],
                    memory_block="",
                    path_instruction=path_instruction,
                    main_model=main_llm,
                    subagent_model=sub_llm,
                    repair_model=sub_llm,
                    enable_db_semantics=True,
                    enable_runtime_guard=True,
                    enable_evidence_ledger=True,
                    enable_long_term_memory=False,
                    enable_citation_self_check=True,
                    citation_max_repair_attempts=1,
                    return_state=True,
                ),
                timeout=240,
            )
            assert isinstance(final_state, dict)
            answer = str(final_state.get("draft_answer") or "")
            route_decision = dict(final_state.get("route_decision") or {})
            research_plan = final_state.get("research_plan")
            online_citation_check = final_state.get("citation_check")
            repair_attempts = int(final_state.get("repair_attempts") or 0)
            execution_mode = str(final_state.get("execution_mode") or "")
        else:
            res = await asyncio.wait_for(
                _run_soft_routed_main_agent(
                    query=case["query"],
                    thread_id=thread_id,
                    path_instruction=path_instruction,
                    main_llm=main_llm,
                    sub_llm=sub_llm,
                ),
                timeout=240,
            )
            answer = str(res["answer"] or "")
            route_decision = dict(res["route_decision"] or {})
            research_plan = res["research_plan"]
            online_citation_check = None
            repair_attempts = 0
            execution_mode = str(res["execution_mode"])
    except Exception as exc:
        status = "failed"
        error_message = str(exc)
    finally:
        wall_ms = int(round((time.perf_counter() - t0) * 1000.0))
        monitor._persist_event = orig_persist  # type: ignore[method-assign]
        ledger_snap = finish_evidence_ledger(task_id) or ledger.snapshot()
        reset_evidence_ledger(l_tok)
        metrics_snap = (
            finish_task_metrics(task_id, status=status, error=error_message)
            or collector.snapshot()
        )
        reset_task_metrics(m_tok)
        reset_session_context(s_tok, th_tok, ta_tok, u_tok)
        for env_key, prev_val in prev_env.items():
            if prev_val is None:
                os.environ.pop(env_key, None)
            else:
                os.environ[env_key] = prev_val

    offline_citation_check = (
        verify_answer_citations(answer, ledger_snap)
        if int(ledger_snap.get("count") or 0) > 0
        else {"passed": True, "skipped": True, "ledger_count": 0}
    )

    model_breakdown = metrics_snap.get("model_breakdown") or {}
    main_model_calls = int((model_breakdown.get(main_model_name) or {}).get("calls", 0))
    sub_model_calls = int((model_breakdown.get(sub_model_name) or {}).get("calls", 0))

    effective_cite = online_citation_check or offline_citation_check
    result = {
        "case_id": case_id,
        "group": case["group"],
        "label": case["label"],
        "expected_intent": case["expected_intent"],
        "mode": mode_tag,
        "enable_workflow_graph": workflow_graph_enabled,
        "status": status,
        "error": error_message,
        "route_intent": route_decision.get("intent"),
        "route_source": route_decision.get("source"),
        "hard_routed": bool(route_decision.get("hard_routed", False)),
        "execution_mode": execution_mode,
        "plan_steps": len((research_plan or {}).get("steps") or []),
        "latency_ms": wall_ms,
        "collector_latency_ms": metrics_snap.get("latency_ms", wall_ms),
        "llm_calls": int(metrics_snap.get("llm_calls", 0)),
        "main_model_calls": main_model_calls,
        "subagent_model_calls": sub_model_calls,
        "prompt_tokens": int(metrics_snap.get("prompt_tokens", 0)),
        "cached_tokens": int(metrics_snap.get("cached_tokens", 0)),
        "completion_tokens": int(metrics_snap.get("completion_tokens", 0)),
        "total_tokens": int(metrics_snap.get("total_tokens", 0)),
        "cache_hit_rate": float(metrics_snap.get("cache_hit_rate", 0.0)),
        "estimated_cost": float(metrics_snap.get("estimated_cost", 0.0)),
        "subagent_calls": metrics_snap.get("subagent_calls") or {},
        "tool_calls": metrics_snap.get("tool_calls") or {},
        "tool_errors": metrics_snap.get("tool_errors") or {},
        "model_breakdown": model_breakdown,
        "ledger_count": int(ledger_snap.get("count") or 0),
        "online_citation_check": online_citation_check,
        "offline_citation_check": offline_citation_check,
        "citation_check_passed": effective_cite.get("passed"),
        "repair_attempts": repair_attempts,
        "answer_length": len(answer),
        "answer_preview": answer[:300],
    }
    print(
        f"  [{mode_tag:9s}] {case_id} ({case['expected_intent']:13s}) "
        f"status={status} exec={execution_mode:15s} "
        f"latency={wall_ms:6d}ms llm={result['llm_calls']} "
        f"(plus={main_model_calls},flash={sub_model_calls}) "
        f"tokens={result['total_tokens']:6d} cache={result['cache_hit_rate']*100:4.1f}% "
        f"cost=¥{result['estimated_cost']:.5f} cite_pass={result['citation_check_passed']} "
        f"repairs={repair_attempts}"
    )
    return result


async def run_experiment_b() -> dict[str, Any]:
    print("\n" + "=" * 72)
    print("[Experiment B] StateGraph 硬分流 A/B 真机对比（ENABLE_WORKFLOW_GRAPH=true vs false）")
    print("=" * 72)

    main_model_name = resolve_main_model_name()
    sub_model_name = resolve_subagent_model_name() or main_model_name
    print(f"  模型配置：main={main_model_name}, subagent={sub_model_name}, planner={resolve_planner_model_name()}")

    # 预热 L1 语义路由本地缓存，确保冷启动加载不干扰 A/B 对比计时
    _get_or_build_semantic_router()

    with tempfile.TemporaryDirectory(prefix="eval_p3_workflow_ab_") as tmpdir:
        work_root = Path(tmpdir)
        pairs: list[dict[str, Any]] = []
        for case in EXP_B_CASES:
            print(f"\n  --- Case {case['id']}: {case['label']} ---")
            # 先跑 graph_off 再跑 graph_on（对每条用例紧邻对照，保证网络/模型负载环境一致）
            off_res = await _run_exp_b_single(
                case,
                workflow_graph_enabled=False,
                main_model_name=main_model_name,
                sub_model_name=sub_model_name,
                work_root=work_root,
            )
            on_res = await _run_exp_b_single(
                case,
                workflow_graph_enabled=True,
                main_model_name=main_model_name,
                sub_model_name=sub_model_name,
                work_root=work_root,
            )
            pairs.append(
                {
                    "case_id": case["id"],
                    "group": case["group"],
                    "label": case["label"],
                    "expected_intent": case["expected_intent"],
                    "query": case["query"],
                    "graph_off": off_res,
                    "graph_on": on_res,
                    "delta": {
                        "latency_change_pct": _pct_change(
                            float(on_res["latency_ms"]), float(off_res["latency_ms"])
                        ),
                        "llm_calls_change_pct": _pct_change(
                            float(on_res["llm_calls"]), float(off_res["llm_calls"])
                        ),
                        "prompt_tokens_change_pct": _pct_change(
                            float(on_res["prompt_tokens"]), float(off_res["prompt_tokens"])
                        ),
                        "total_tokens_change_pct": _pct_change(
                            float(on_res["total_tokens"]), float(off_res["total_tokens"])
                        ),
                        "cost_change_pct": _pct_change(
                            float(on_res["estimated_cost"]), float(off_res["estimated_cost"])
                        ),
                    },
                }
            )

    non_dr_pairs = [p for p in pairs if p["group"] == "non_deep_research"]
    dr_pairs = [p for p in pairs if p["group"] == "deep_research"]

    def _agg_group(group_pairs: list[dict[str, Any]]) -> dict[str, Any]:
        off_list = [p["graph_off"] for p in group_pairs]
        on_list = [p["graph_on"] for p in group_pairs]
        off_avg_lat = _mean([float(x["latency_ms"]) for x in off_list])
        on_avg_lat = _mean([float(x["latency_ms"]) for x in on_list])
        off_avg_llm = round(_mean([float(x["llm_calls"]) for x in off_list]), 2)
        on_avg_llm = round(_mean([float(x["llm_calls"]) for x in on_list]), 2)
        off_avg_prompt = _mean([float(x["prompt_tokens"]) for x in off_list])
        on_avg_prompt = _mean([float(x["prompt_tokens"]) for x in on_list])
        off_avg_tok = _mean([float(x["total_tokens"]) for x in off_list])
        on_avg_tok = _mean([float(x["total_tokens"]) for x in on_list])
        off_avg_cost = round(
            sum(float(x["estimated_cost"]) for x in off_list) / max(1, len(off_list)), 6
        )
        on_avg_cost = round(
            sum(float(x["estimated_cost"]) for x in on_list) / max(1, len(on_list)), 6
        )
        off_total_cost = round(sum(float(x["estimated_cost"]) for x in off_list), 6)
        on_total_cost = round(sum(float(x["estimated_cost"]) for x in on_list), 6)
        return {
            "count": len(group_pairs),
            "graph_off": {
                "avg_latency_ms": off_avg_lat,
                "avg_llm_calls": off_avg_llm,
                "total_main_model_calls": sum(int(x["main_model_calls"]) for x in off_list),
                "total_subagent_model_calls": sum(
                    int(x["subagent_model_calls"]) for x in off_list
                ),
                "avg_prompt_tokens": off_avg_prompt,
                "avg_total_tokens": off_avg_tok,
                "avg_cost_cny": off_avg_cost,
                "total_cost_cny": off_total_cost,
            },
            "graph_on": {
                "avg_latency_ms": on_avg_lat,
                "avg_llm_calls": on_avg_llm,
                "total_main_model_calls": sum(int(x["main_model_calls"]) for x in on_list),
                "total_subagent_model_calls": sum(
                    int(x["subagent_model_calls"]) for x in on_list
                ),
                "avg_prompt_tokens": on_avg_prompt,
                "avg_total_tokens": on_avg_tok,
                "avg_cost_cny": on_avg_cost,
                "total_cost_cny": on_total_cost,
            },
            "delta": {
                "avg_latency_change_pct": _pct_change(on_avg_lat, off_avg_lat),
                "avg_llm_calls_change_pct": _pct_change(on_avg_llm, off_avg_llm),
                "avg_prompt_tokens_change_pct": _pct_change(on_avg_prompt, off_avg_prompt),
                "avg_total_tokens_change_pct": _pct_change(on_avg_tok, off_avg_tok),
                "avg_cost_change_pct": _pct_change(on_avg_cost, off_avg_cost),
            },
        }

    non_dr_summary = _agg_group(non_dr_pairs)
    dr_summary = _agg_group(dr_pairs)
    all_summary = _agg_group(pairs)

    print(
        f"\n  => 非深研 4 题硬分流变化：耗时 {non_dr_summary['delta']['avg_latency_change_pct']}%, "
        f"Tokens {non_dr_summary['delta']['avg_total_tokens_change_pct']}%, "
        f"费用 {non_dr_summary['delta']['avg_cost_change_pct']}%, "
        f"qwen-plus 调用 {non_dr_summary['graph_off']['total_main_model_calls']} -> "
        f"{non_dr_summary['graph_on']['total_main_model_calls']}"
    )
    return {
        "config": {
            "main_model": main_model_name,
            "subagent_model": sub_model_name,
            "planner_model": resolve_planner_model_name(),
            "checkpointer": "InMemorySaver",
            "dashscope_prompt_cache_enabled": True,
            "cache_note": "执行前已预热 L1 语义路由磁盘缓存；DashScope ephemeral Prompt Cache 默认开启并在每条用例明细中如实披露 cached_tokens 与 cache_hit_rate。",
        },
        "non_deep_research_summary": non_dr_summary,
        "deep_research_summary": dr_summary,
        "overall_summary": all_summary,
        "cases": pairs,
    }


# ===========================================================================
# 实验 C：Mem0 + pgvector 跨会话长期记忆真机评测（隔离用户 + 彻底清空断言）
# ===========================================================================


def run_experiment_c() -> dict[str, Any]:
    print("\n" + "=" * 72)
    print(f"[Experiment C] Mem0 + pgvector 跨会话长期记忆真机评测（user_id={BENCH_MEM0_USER_ID}）")
    print("=" * 72)

    # 预清理，确保干净起点
    delete_all_memories(user_id=BENCH_MEM0_USER_ID)
    pre_rows = _count_pgvector_rows(BENCH_MEM0_USER_ID)
    assert pre_rows == 0, f"预清理后 pgvector 仍有残留行: {pre_rows}"

    session1_thread = f"eval-mem0-s1-{int(time.time())}"
    session2_thread = f"eval-mem0-s2-{int(time.time())}"

    session1_turns = [
        {
            "case_id": "C1_write_profile",
            "description": "Session 1 第 1 轮：写入输出格式偏好、技术栈重点与目标公司初值（字节跳动）",
            "query": (
                "我目前重点准备 Go 后端与分布式存储方向，希望你以后回答技术问题时"
                "都先给核心结论，再附简洁对比表格；最近我的目标求职公司是字节跳动。"
            ),
            "answer": (
                "好的，已记住您当前专注 Go 后端与分布式存储方向，目标求职公司为字节跳动，"
                "后续回答将默认采用“先给核心结论、再附简洁对比表格”的输出格式。"
            ),
        },
        {
            "case_id": "C2_update_company",
            "description": "Session 1 第 2 轮：目标公司变更切换（字节跳动 -> 腾讯）",
            "query": (
                "更新一下我的求职目标：我不再准备字节跳动了，现在已经切换把腾讯作为"
                "当前最新且唯一的目标求职公司，技术栈重点仍然保持 Go 后端和高并发系统设计。"
            ),
            "answer": (
                "收到，已将您当前的最新目标求职公司更新为腾讯（此前曾关注字节跳动），"
                "核心技术方向维持 Go 后端与高并发系统设计。"
            ),
        },
        {
            "case_id": "C3_noise_filter",
            "description": "Session 1 第 3 轮：纯寒暄噪声检验（应被 CUSTOM_FACT_EXTRACTION_PROMPT 过滤）",
            "query": "你好呀，今天天气真不错，谢谢你刚才的帮忙！",
            "answer": "不客气！随时欢迎继续提问。",
        },
    ]

    session2_queries = [
        {
            "case_id": "C4_recall_format_pref",
            "description": "Session 2 跨会话召回：输出格式偏好命中",
            "query": "回答技术问题时我偏好什么样的输出格式和排版风格？",
            "expected_hit": True,
            "match_keywords": ["结论", "表格"],
        },
        {
            "case_id": "C5_recall_tech_stack",
            "description": "Session 2 跨会话召回：技术栈重点命中",
            "query": "我重点准备的编程语言和后端技术方向是什么？",
            "expected_hit": True,
            "match_keywords": ["Go", "分布式存储", "高并发", "后端"],
        },
        {
            "case_id": "C6_recall_latest_company",
            "description": "Session 2 跨会话召回：变更后最新目标公司（腾讯）排序验证",
            "query": "我现在最新的目标求职公司是哪一家？",
            "expected_hit": True,
            "match_keywords": ["腾讯"],
        },
        {
            "case_id": "C7_unrelated_reject",
            "description": "Session 2 跨会话召回：无关话题低分拒召精确率验证",
            "query": "法式焦糖布丁的烤箱预热温度与烘焙时长分别是多少？",
            "expected_hit": False,
            "match_keywords": [],
        },
    ]

    write_results: list[dict[str, Any]] = []
    recall_results: list[dict[str, Any]] = []
    stored_memories_snapshot: list[dict[str, Any]] = []
    async_enqueue_result: dict[str, Any] = {}
    post_cleanup_rows = -1

    try:
        # --- Session 1：3 轮真实写入与后台单次抽取耗时实测 ---
        for idx, turn in enumerate(session1_turns, start=1):
            before_count = _count_pgvector_rows(BENCH_MEM0_USER_ID)
            t0 = time.perf_counter()
            raw_res = add_turn_memory(
                query=turn["query"],
                answer=turn["answer"],
                user_id=BENCH_MEM0_USER_ID,
                thread_id=session1_thread,
                task_id=f"eval-mem0-task-{idx}",
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            after_count = _count_pgvector_rows(BENCH_MEM0_USER_ID)
            events = raw_res.get("results", []) if isinstance(raw_res, dict) else []
            write_results.append(
                {
                    "case_id": turn["case_id"],
                    "description": turn["description"],
                    "thread_id": session1_thread,
                    "latency_ms": elapsed_ms,
                    "rows_before": before_count,
                    "rows_after": after_count,
                    "rows_delta": after_count - before_count,
                    "mem0_events": events,
                }
            )
            print(
                f"  [Write] {turn['case_id']:18s} {elapsed_ms:7.1f}ms "
                f"rows: {before_count} -> {after_count} (events={len(events)})"
            )

        stored_memories_snapshot = list_memories(user_id=BENCH_MEM0_USER_ID, limit=50)
        print(f"  当前 pgvector 持久化记忆数: {len(stored_memories_snapshot)}")
        for m in stored_memories_snapshot:
            print(f"    - [{m['id'][:8]}] {m['memory']}")

        # 核查噪声过滤：第 3 轮纯寒暄是否新增或写入“天气/你好/谢谢”类噪声记忆
        turn3 = write_results[2]
        noise_keywords = ("天气", "你好", "谢谢", "不客气")
        noise_persisted = any(
            any(kw in str(m.get("memory") or "") for kw in noise_keywords)
            for m in stored_memories_snapshot
        )
        noise_filtered_ok = (turn3["rows_delta"] <= 0) and (not noise_persisted)

        # --- Session 2（全新 thread_id）：4 个新问题跨会话召回验证 ---
        for q_item in session2_queries:
            t0 = time.perf_counter()
            hits = search_memories(
                q_item["query"],
                user_id=BENCH_MEM0_USER_ID,
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            top1_text = hits[0]["memory"] if hits else ""
            top1_score = hits[0]["score"] if hits else None
            all_text = "\n".join(h["memory"] for h in hits)

            if q_item["expected_hit"]:
                hit_ok = bool(hits) and any(
                    kw.lower() in all_text.lower() for kw in q_item["match_keywords"]
                )
                top1_contains_expected = bool(hits) and any(
                    kw.lower() in top1_text.lower() for kw in q_item["match_keywords"]
                )
                # 变更后最新目标公司排序验证：检查 Top-1 是否直接指向腾讯
                passed = top1_contains_expected if q_item["case_id"] == "C6_recall_latest_company" else hit_ok
            else:
                hit_ok = len(hits) > 0
                top1_contains_expected = False
                passed = len(hits) == 0

            recall_results.append(
                {
                    "case_id": q_item["case_id"],
                    "description": q_item["description"],
                    "thread_id": session2_thread,
                    "query": q_item["query"],
                    "expected_hit": q_item["expected_hit"],
                    "latency_ms": elapsed_ms,
                    "recalled_count": len(hits),
                    "top1_score": top1_score,
                    "top1_memory": top1_text,
                    "top1_contains_expected": top1_contains_expected,
                    "passed": passed,
                    "results": [
                        {"id": h["id"], "memory": h["memory"], "score": h["score"]}
                        for h in hits
                    ],
                }
            )
            print(
                f"  [Recall] {q_item['case_id']:24s} {elapsed_ms:6.1f}ms "
                f"hits={len(hits)} top1_score={top1_score} passed={passed} "
                f"top1={top1_text[:50]!r}"
            )

        # --- 异步抽取任务主链路同步耗时验证 & Celery 入队耗时实测 ---
        # 说明：app/services/research_service.py 在 record_event("task_result") 向用户交付结果后
        # 才调用 extract_long_term_memory_task.delay(...)，故主链路交付前同步增量严格为 0ms；
        # 此处用空转安全载荷（empty_turn 立即跳过不写库）实测 Celery+Redis 真实 .delay() 投递耗时。
        t_enq0 = time.perf_counter()
        async_res = extract_long_term_memory_task.delay(
            task_id="eval-mem0-noop-enqueue",
            thread_id=session2_thread,
            user_id=BENCH_MEM0_USER_ID,
            query="",
            answer="",
        )
        celery_delay_ms = round((time.perf_counter() - t_enq0) * 1000.0, 2)
        bg_write_latencies = [w["latency_ms"] for w in write_results[:2]]
        async_enqueue_result = {
            "main_path_sync_overhead_ms": 0.0,
            "mechanism": "ResearchService.run 先执行 mark_task_success 与 record_event('task_result')，再调用 extract_long_term_memory_task.delay(...) 异步投递 Celery 队列",
            "celery_delay_enqueue_ms": celery_delay_ms,
            "celery_task_id": getattr(async_res, "id", None),
            "background_extract_avg_ms": _mean(bg_write_latencies),
            "background_extract_all_turns_avg_ms": _mean(
                [w["latency_ms"] for w in write_results]
            ),
        }
        print(
            f"  [Async] 主链路同步耗时增量=0.0ms, Celery .delay() 入队耗时={celery_delay_ms}ms, "
            f"后台有效抽取均耗时={async_enqueue_result['background_extract_avg_ms']}ms"
        )

    finally:
        # 强制清空并断言 pgvector 表内该测试账号残留严格为 0
        deleted_ok = delete_all_memories(user_id=BENCH_MEM0_USER_ID)
        post_cleanup_rows = _count_pgvector_rows(BENCH_MEM0_USER_ID)
        remaining_via_api = list_memories(user_id=BENCH_MEM0_USER_ID, limit=50)
        print(
            f"  [Cleanup] delete_all_memories={deleted_ok}, "
            f"pgvector_rows={post_cleanup_rows}, list_memories={len(remaining_via_api)}"
        )
        assert post_cleanup_rows == 0, (
            f"清理失败！pgvector 表内 {BENCH_MEM0_USER_ID} 仍残留 {post_cleanup_rows} 行"
        )
        assert len(remaining_via_api) == 0, (
            f"清理失败！list_memories 仍返回 {len(remaining_via_api)} 条"
        )

    positive_recalls = [r for r in recall_results if r["expected_hit"]]
    negative_recalls = [r for r in recall_results if not r["expected_hit"]]
    positive_hits = sum(1 for r in positive_recalls if r["passed"])
    false_positives = sum(1 for r in negative_recalls if r["recalled_count"] > 0)
    all_recall_latencies = [r["latency_ms"] for r in recall_results]

    c6_case = next(r for r in recall_results if r["case_id"] == "C6_recall_latest_company")
    summary = {
        "user_id": BENCH_MEM0_USER_ID,
        "collection_name": settings.mem0_collection_name,
        "embedding_model": os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3"),
        "mem0_llm_model": settings.mem0_llm_model,
        "min_score_threshold": settings.mem0_min_score,
        "top_k": settings.mem0_top_k,
        "session1_turns": len(write_results),
        "persisted_memories_after_session1": len(stored_memories_snapshot),
        "noise_filtered_passed": noise_filtered_ok,
        "session2_recall_queries": len(recall_results),
        "cross_session_recall_hit_rate": round(
            positive_hits / max(1, len(positive_recalls)), 4
        ),
        "cross_session_recall_hits": f"{positive_hits}/{len(positive_recalls)}",
        "latest_company_top1_passed": bool(c6_case["passed"]),
        "unrelated_false_positive_rate": round(
            false_positives / max(1, len(negative_recalls)), 4
        ),
        "unrelated_rejection_precision": round(
            (len(negative_recalls) - false_positives) / max(1, len(negative_recalls)), 4
        ),
        "search_memories_avg_latency_ms": _mean(all_recall_latencies),
        "search_memories_p50_latency_ms": _percentile(all_recall_latencies, 50),
        "main_path_sync_overhead_ms": 0.0,
        "celery_delay_enqueue_ms": async_enqueue_result["celery_delay_enqueue_ms"],
        "background_extract_avg_ms": async_enqueue_result["background_extract_avg_ms"],
        "cleanup_verified_zero_rows": (post_cleanup_rows == 0),
        "post_cleanup_pgvector_rows": post_cleanup_rows,
    }
    return {
        "summary": summary,
        "session1_writes": write_results,
        "stored_memories_snapshot": stored_memories_snapshot,
        "session2_recalls": recall_results,
        "async_pipeline": async_enqueue_result,
    }


# ===========================================================================
# 主入口
# ===========================================================================


async def main_async(selected: set[str], output_path: Path) -> dict[str, Any]:
    report: dict[str, Any] = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "experiments_run": sorted(selected),
            "models": {
                "main_model": resolve_main_model_name(),
                "subagent_model": resolve_subagent_model_name(),
                "planner_model": resolve_planner_model_name(),
                "mem0_llm_model": settings.mem0_llm_model,
                "embedding_model": os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3"),
                "embedding_dims": settings.mem0_embedding_dims,
            },
            "environment": {
                "mysql_host": os.getenv("MYSQL_HOST"),
                "mysql_port": os.getenv("MYSQL_PORT"),
                "mysql_database": os.getenv("AGENT_MYSQL_DATABASE"),
                "pgvector_collection": settings.mem0_collection_name,
            },
        }
    }

    if "A" in selected:
        report["experiment_a_intent_routing"] = run_experiment_a()
    if "B" in selected:
        report["experiment_b_workflow_ab"] = await run_experiment_b()
    if "C" in selected:
        report["experiment_c_mem0_memory"] = run_experiment_c()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\n[Done] 真实评测报告已写入: {output_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="阶段 P3 三级意图路由 / StateGraph 硬分流 / Mem0 长期记忆真机评测"
    )
    parser.add_argument(
        "--experiments",
        default="A,B,C",
        help="要运行的实验列表，逗号分隔，例如 A,B,C",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help="JSON 评测报告输出路径",
    )
    args = parser.parse_args()
    selected = {x.strip().upper() for x in args.experiments.split(",") if x.strip()}
    asyncio.run(main_async(selected, args.output))


if __name__ == "__main__":
    main()
