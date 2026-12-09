"""第二层：轨迹与效率评测器（基于 trace.jsonl）。

度量维度：
- 路由精确率（Routing Exact Match）、Subagent Recall / Precision / F1；
- 任务完成率、平均工具调用轮次、无效重试率；
- P50 / P95 延迟、平均单任务 Token 与预估费用、Prompt Cache 命中率。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence


def load_trace_jsonl(trace_path: str | Path | None) -> list[dict[str, Any]]:
    if trace_path is None:
        return []
    path = Path(trace_path)
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return float(ordered[lo])
    frac = rank - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def evaluate_trajectory(
    case: dict[str, Any],
    trace_records: Sequence[dict[str, Any]],
    metrics_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """从单条任务的 trace.jsonl 与 metrics 快照计算轨迹与效率指标。"""
    snap = metrics_snapshot or {}

    actual_subagents_ordered = [
        str(rec.get("agent"))
        for rec in trace_records
        if rec.get("event_type") == "assistant_call" and rec.get("agent")
    ]
    actual_subagents = set(actual_subagents_ordered)

    expected_subagents = set(case.get("expected_subagents") or [])
    forbidden_subagents = set(case.get("forbidden_subagents") or [])
    has_routing_spec = (
        "expected_subagents" in case or "forbidden_subagents" in case
    )

    if not has_routing_spec:
        routing_exact_match: bool | None = None
        subagent_recall: float | None = None
        subagent_precision: float | None = None
        forbidden_triggered: bool | None = None
    else:
        forbidden_triggered = bool(actual_subagents & forbidden_subagents)
        if not expected_subagents:
            subagent_recall = 1.0
            subagent_precision = 1.0 if not actual_subagents else 0.0
            routing_exact_match = len(actual_subagents) == 0
        else:
            hits = len(actual_subagents & expected_subagents)
            subagent_recall = round(hits / len(expected_subagents), 4)
            subagent_precision = (
                round(hits / len(actual_subagents), 4) if actual_subagents else 0.0
            )
            routing_exact_match = actual_subagents == expected_subagents

    # 工具调用与无效重试统计
    tool_starts = [
        rec for rec in trace_records if rec.get("event_type") == "tool_start"
    ]
    tool_errors = [
        rec for rec in trace_records if rec.get("event_type") == "tool_error"
    ]
    seen_calls: set[str] = set()
    duplicate_calls = 0
    for rec in tool_starts:
        sig = f"{rec.get('tool')}|{json.dumps(rec.get('args') or {}, sort_keys=True, ensure_ascii=False, default=str)}"
        if sig in seen_calls:
            duplicate_calls += 1
        seen_calls.add(sig)

    total_tool_calls = len(tool_starts)
    total_tool_errors = len(tool_errors)
    wasted_calls = duplicate_calls + total_tool_errors
    redundant_retry_rate = (
        round(min(1.0, wasted_calls / total_tool_calls), 4)
        if total_tool_calls > 0
        else 0.0
    )

    prompt_tokens = int(snap.get("prompt_tokens", 0) or 0)
    cached_tokens = int(snap.get("cached_tokens", 0) or 0)
    completion_tokens = int(snap.get("completion_tokens", 0) or 0)

    return {
        "actual_subagents": sorted(actual_subagents),
        "expected_subagents": sorted(expected_subagents),
        "routing_exact_match": routing_exact_match,
        "subagent_recall": subagent_recall,
        "subagent_precision": subagent_precision,
        "forbidden_subagent_triggered": forbidden_triggered,
        "tool_call_count": total_tool_calls,
        "tool_error_count": total_tool_errors,
        "duplicate_tool_calls": duplicate_calls,
        "redundant_retry_rate": redundant_retry_rate,
        "llm_calls": int(snap.get("llm_calls", 0) or 0),
        "latency_ms": int(snap.get("latency_ms", 0) or 0),
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "cache_hit_rate": (
            round(cached_tokens / prompt_tokens, 4) if prompt_tokens > 0 else 0.0
        ),
        "estimated_cost": round(float(snap.get("estimated_cost", 0.0) or 0.0), 6),
        "model_breakdown": dict(snap.get("model_breakdown") or {}),
    }


def aggregate_trajectory_metrics(
    case_results: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """汇总整批评测结果的轨迹、效率与成本指标。"""
    n = len(case_results)
    if n == 0:
        return {"total_cases": 0}

    completed = sum(1 for r in case_results if r.get("status") == "success")
    det_passed = sum(
        1 for r in case_results if (r.get("deterministic") or {}).get("passed")
    )

    trajs = [r.get("trajectory") or {} for r in case_results]
    routing_vals = [
        1.0 if t["routing_exact_match"] else 0.0
        for t in trajs
        if t.get("routing_exact_match") is not None
    ]
    recalls = [
        float(t["subagent_recall"])
        for t in trajs
        if t.get("subagent_recall") is not None
    ]
    precisions = [
        float(t["subagent_precision"])
        for t in trajs
        if t.get("subagent_precision") is not None
    ]

    latencies = [float(t.get("latency_ms", 0)) for t in trajs]
    tool_counts = [float(t.get("tool_call_count", 0)) for t in trajs]
    retry_rates = [float(t.get("redundant_retry_rate", 0.0)) for t in trajs]
    total_tokens_list = [float(t.get("total_tokens", 0)) for t in trajs]
    costs = [float(t.get("estimated_cost", 0.0)) for t in trajs]

    sum_prompt = sum(int(t.get("prompt_tokens", 0)) for t in trajs)
    sum_cached = sum(int(t.get("cached_tokens", 0)) for t in trajs)
    sum_completion = sum(int(t.get("completion_tokens", 0)) for t in trajs)
    sum_cost = sum(costs)

    sql_acc_vals = [
        float((r.get("deterministic") or {}).get("sql", {}).get("sql_execution_accuracy"))
        for r in case_results
        if (r.get("deterministic") or {}).get("sql", {}).get("sql_execution_accuracy") is not None
    ]
    first_sql_vals = [
        1.0 if (r.get("deterministic") or {}).get("sql", {}).get("first_sql_success") else 0.0
        for r in case_results
        if (r.get("deterministic") or {}).get("sql", {}).get("first_sql_success") is not None
    ]
    num_match_vals = [
        float((r.get("deterministic") or {}).get("number_exact_match_rate"))
        for r in case_results
        if (r.get("deterministic") or {}).get("number_exact_match_rate") is not None
    ]

    return {
        "total_cases": n,
        "completion_rate": round(completed / n, 4),
        "deterministic_pass_rate": round(det_passed / n, 4),
        "sql_execution_accuracy": (
            round(sum(sql_acc_vals) / len(sql_acc_vals), 4) if sql_acc_vals else None
        ),
        "first_sql_accuracy": (
            round(sum(first_sql_vals) / len(first_sql_vals), 4) if first_sql_vals else None
        ),
        "number_exact_match_avg": (
            round(sum(num_match_vals) / len(num_match_vals), 4) if num_match_vals else None
        ),
        "routing_accuracy": (
            round(sum(routing_vals) / len(routing_vals), 4) if routing_vals else None
        ),
        "subagent_recall_avg": (
            round(sum(recalls) / len(recalls), 4) if recalls else None
        ),
        "subagent_precision_avg": (
            round(sum(precisions) / len(precisions), 4) if precisions else None
        ),
        "avg_tool_calls": round(sum(tool_counts) / n, 2),
        "avg_redundant_retry_rate": round(sum(retry_rates) / n, 4),
        "p50_latency_ms": round(_percentile(latencies, 50), 1),
        "p95_latency_ms": round(_percentile(latencies, 95), 1),
        "avg_latency_ms": round(sum(latencies) / n, 1),
        "avg_total_tokens": round(sum(total_tokens_list) / n, 1),
        "total_prompt_tokens": sum_prompt,
        "total_cached_tokens": sum_cached,
        "total_completion_tokens": sum_completion,
        "overall_cache_hit_rate": (
            round(sum_cached / sum_prompt, 4) if sum_prompt > 0 else 0.0
        ),
        "avg_cost_cny": round(sum_cost / n, 6),
        "total_cost_cny": round(sum_cost, 6),
    }
