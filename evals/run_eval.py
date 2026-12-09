"""三层自动化评测统一入口（进程内 InMemorySaver 执行，无需启动 Celery / Postgres）。

支持按 --suite、--case-ids、--profile 灵活分批运行并输出 JSON + Markdown 评测报告。

示例：
  python -m evals.run_eval --suite sql --profile baseline
  python -m evals.run_eval --suite sql --profile no_semantics --skip-judge
  python -m evals.run_eval --case-ids RAG-01,RAG-02,SQL-01 --profile tiered_routing
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

from dotenv import find_dotenv, load_dotenv
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv(find_dotenv())

from app.agent.cost_monitor import (
    finish_task_metrics,
    reset_task_metrics,
    start_task_metrics,
)
from app.agent.llm import create_llm, resolve_main_model_name
from app.agent.main_agent import _extract_text_content, create_main_agent
from app.api.context import (
    reset_session_context,
    set_session_context,
    set_task_context,
    set_thread_context,
)
from app.api.monitor import monitor
from app.governance.evidence_ledger import (
    finish_evidence_ledger,
    load_evidence_ledger,
    reset_evidence_ledger,
    start_evidence_ledger,
)
from evals.evaluators.deterministic import (
    aggregate_citation_grounding,
    evaluate_deterministic,
)
from evals.evaluators.quality import (
    evaluate_quality_deepeval,
    extract_retrieval_context_from_trace,
)
from evals.evaluators.trajectory import (
    aggregate_trajectory_metrics,
    evaluate_trajectory,
    load_trace_jsonl,
)
from evals.judge import OpenAICompatDeepEvalLLM

DATASETS_DIR = REPO_ROOT / "evals" / "datasets"
DEFAULT_REPORTS_DIR = REPO_ROOT / "evals" / "reports"

PROFILES: dict[str, dict[str, Any]] = {
    "baseline": {
        "description": "默认基线：语义层开启 + 混合 RAG + 主/子统一强模型",
        "enable_db_semantics": True,
        "rag_retrieval_mode": "hybrid",
        "subagent_model": None,
        "enable_evidence_ledger": False,
        "enable_runtime_guard": False,
    },
    "no_semantics": {
        "description": "消融对照组（关闭数据库语义层）：ENABLE_DB_SEMANTICS=false",
        "enable_db_semantics": False,
        "rag_retrieval_mode": "hybrid",
        "subagent_model": None,
        "enable_evidence_ledger": False,
        "enable_runtime_guard": False,
    },
    "bm25_only": {
        "description": "消融对照组（纯 BM25 检索）：RAG_RETRIEVAL_MODE=bm25_only",
        "enable_db_semantics": True,
        "rag_retrieval_mode": "bm25_only",
        "subagent_model": None,
        "enable_evidence_ledger": False,
        "enable_runtime_guard": False,
    },
    "vector_only": {
        "description": "消融对照组（纯向量检索）：RAG_RETRIEVAL_MODE=vector_only",
        "enable_db_semantics": True,
        "rag_retrieval_mode": "vector_only",
        "subagent_model": None,
        "enable_evidence_ledger": False,
        "enable_runtime_guard": False,
    },
    "tiered_routing": {
        "description": "分级路由降本组：主 Agent 强模型 + 子 Agent 轻量快模型",
        "enable_db_semantics": True,
        "rag_retrieval_mode": "hybrid",
        "subagent_model": "qwen-flash",
        "enable_evidence_ledger": False,
        "enable_runtime_guard": False,
    },
    "p2_full": {
        "description": "P2 完整治理与强引用组：语义层 + 混合 RAG + 运行治理 + 证据账本强引用",
        "enable_db_semantics": True,
        "rag_retrieval_mode": "hybrid",
        "subagent_model": None,
        "enable_evidence_ledger": True,
        "enable_runtime_guard": True,
    },
    "p2_tiered": {
        "description": "P2 分级路由组：P2 完整治理与强引用 + 子 Agent qwen-flash 降本",
        "enable_db_semantics": True,
        "rag_retrieval_mode": "hybrid",
        "subagent_model": "qwen-flash",
        "enable_evidence_ledger": True,
        "enable_runtime_guard": True,
    },
    "no_evidence_ledger": {
        "description": "P2 消融对照组（关闭证据账本）：ENABLE_RUNTIME_GUARD=true, ENABLE_EVIDENCE_LEDGER=false",
        "enable_db_semantics": True,
        "rag_retrieval_mode": "hybrid",
        "subagent_model": None,
        "enable_evidence_ledger": False,
        "enable_runtime_guard": True,
    },
    "no_runtime_guard": {
        "description": "P2 消融对照组（关闭运行治理）：ENABLE_RUNTIME_GUARD=false, ENABLE_EVIDENCE_LEDGER=true",
        "enable_db_semantics": True,
        "rag_retrieval_mode": "hybrid",
        "subagent_model": None,
        "enable_evidence_ledger": True,
        "enable_runtime_guard": False,
    },
}


def load_eval_cases(
    *,
    suite: str = "all",
    case_ids: list[str] | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """加载并筛选分层黄金评测集。"""
    dataset_files = [
        DATASETS_DIR / "single_source.json",
        DATASETS_DIR / "multi_source.json",
        DATASETS_DIR / "boundary_safety.json",
    ]
    all_cases: list[dict[str, Any]] = []
    for path in dataset_files:
        if path.exists():
            all_cases.extend(json.loads(path.read_text(encoding="utf-8")))

    if case_ids:
        wanted = {cid.strip().upper() for cid in case_ids if cid.strip()}
        selected = [c for c in all_cases if str(c["id"]).upper() in wanted]
    elif suite == "all":
        selected = all_cases
    else:
        key = suite.strip().lower()
        prefix_aliases = {"safety": "safety_", "boundary": "boundary_"}
        prefix = prefix_aliases.get(key)
        selected = [
            c
            for c in all_cases
            if str(c.get("suite", "")).lower() == key
            or str(c.get("category", "")).lower() == key
            or (prefix is not None and str(c.get("category", "")).lower().startswith(prefix))
        ]

    if limit is not None and limit > 0:
        selected = selected[:limit]
    return selected


def _is_ai_message(msg: Any) -> bool:
    """判断 LangGraph 状态中的消息是否为 AI 终态/回复消息（兼容 middleware 截断终态）。"""
    if isinstance(msg, dict):
        return msg.get("role") == "assistant" or msg.get("type") == "ai"
    return getattr(msg, "type", None) == "ai"


def _extract_stream_chunk_answer(
    chunk: dict[str, Any],
    *,
    report_subagents: bool = True,
) -> str | None:
    """从单个 astream chunk 中提取非 tool_call 的 AI 终态文本，并记录 subagent 调用。"""
    captured: str | None = None
    for node_name, state in chunk.items():
        if not state or not isinstance(state, dict) or "messages" not in state:
            continue
        raw_messages = state["messages"]
        messages = getattr(raw_messages, "value", raw_messages)
        if not messages or not isinstance(messages, list):
            continue
        last_msg = messages[-1]
        is_model_node = node_name == "model"
        if not is_model_node and not _is_ai_message(last_msg):
            continue
        tool_calls = (
            last_msg.get("tool_calls")
            if isinstance(last_msg, dict)
            else getattr(last_msg, "tool_calls", None)
        )
        if tool_calls:
            if report_subagents and is_model_node:
                for tc in tool_calls:
                    if isinstance(tc, dict) and tc.get("name") == "task":
                        args = tc.get("args") or {}
                        monitor.report_assistant(
                            str(args.get("subagent_type", "")),
                            {"description": args.get("description", "")},
                        )
        else:
            content = (
                last_msg.get("content")
                if isinstance(last_msg, dict)
                else getattr(last_msg, "content", None)
            )
            txt = _extract_text_content(content)
            if txt.strip():
                captured = txt
    return captured


def _build_path_instruction(session_dir: Path, fixture_names: list[str]) -> str:
    uploaded_prompt = ""
    if fixture_names:
        uploaded_prompt = (
            "\n    [已上传文件] 已加载到工作目录:\n"
            + "\n".join(f"    - {name}" for name in fixture_names)
            + "\n    请优先使用工具（read_file_content）读取并参考这些文件。"
        )
    return f"""
    【工作环境指令】
    工作目录: .
    {uploaded_prompt}

    规则：
    1. 仅当用户明确要求生成/保存文件时才调用文件生成工具；新生成文件必须保存到工作目录：'filename'
    2. 读取已上传的文件时，请直接将文件名作为 filename 参数传入（read_file_content）读取工具，不要带上任何目录前缀。
    3. 使用相对路径，禁止使用绝对路径
    4. 若存在上传文件，请先分析内容
    """


async def run_single_case(
    case: dict[str, Any],
    *,
    profile_name: str,
    profile_cfg: dict[str, Any],
    artifacts_root: Path,
    main_model_name: str,
    subagent_model_name: str | None,
    skip_judge: bool = False,
    judge_llm: OpenAICompatDeepEvalLLM | None = None,
    timeout_seconds: int = 240,
) -> dict[str, Any]:
    """在进程内使用 InMemorySaver 执行单条评测用例并运行三层评分。"""
    case_id = str(case["id"])
    task_id = f"eval-{profile_name}-{case_id}-{datetime.now(timezone.utc).strftime('%H%M%S')}"
    thread_id = f"thread-{task_id}"
    session_dir = artifacts_root / case_id
    session_dir.mkdir(parents=True, exist_ok=True)
    session_dir_str = str(session_dir.resolve()).replace("\\", "/")

    # 复制测试附件到当前工作目录
    fixture_names: list[str] = []
    for rel_fixture in case.get("fixture_files") or []:
        src = REPO_ROOT / rel_fixture
        if src.exists():
            shutil.copy2(src, session_dir / src.name)
            fixture_names.append(src.name)

    # 设置 profile 环境变量（语义层 / RAG / 证据账本 / 运行治理），并在 finally 中恢复
    enable_evidence_ledger = bool(profile_cfg.get("enable_evidence_ledger", False))
    enable_runtime_guard = bool(profile_cfg.get("enable_runtime_guard", False))
    prev_env = {
        "ENABLE_DB_SEMANTICS": os.environ.get("ENABLE_DB_SEMANTICS"),
        "RAG_RETRIEVAL_MODE": os.environ.get("RAG_RETRIEVAL_MODE"),
        "ENABLE_EVIDENCE_LEDGER": os.environ.get("ENABLE_EVIDENCE_LEDGER"),
        "ENABLE_RUNTIME_GUARD": os.environ.get("ENABLE_RUNTIME_GUARD"),
    }
    os.environ["ENABLE_DB_SEMANTICS"] = (
        "true" if profile_cfg["enable_db_semantics"] else "false"
    )
    os.environ["RAG_RETRIEVAL_MODE"] = str(profile_cfg["rag_retrieval_mode"])
    os.environ["ENABLE_EVIDENCE_LEDGER"] = "true" if enable_evidence_ledger else "false"
    os.environ["ENABLE_RUNTIME_GUARD"] = "true" if enable_runtime_guard else "false"

    s_tok = set_session_context(session_dir_str)
    th_tok = set_thread_context(thread_id)
    ta_tok = set_task_context(task_id)
    collector, m_tok = start_task_metrics(task_id, session_dir=session_dir)
    _ledger, l_tok = start_evidence_ledger(task_id, session_dir=session_dir)

    final_answer = ""
    status = "success"
    error_message: str | None = None

    # 进程内评测无需写 system MySQL task_events，临时屏蔽 _persist_event 避免无任务记录时的额外 DB 连接
    orig_persist = monitor._persist_event
    monitor._persist_event = lambda *_a, **_kw: None  # type: ignore[method-assign]

    try:
        main_llm = create_llm(main_model_name, role="main")
        sub_llm = (
            create_llm(subagent_model_name, role="subagent")
            if subagent_model_name and subagent_model_name != main_model_name
            else None
        )

        checkpointer = InMemorySaver()
        agent = create_main_agent(
            checkpointer,
            main_model=main_llm,
            subagent_model=sub_llm,
            enable_db_semantics=profile_cfg["enable_db_semantics"],
        )

        monitor.report_session_dir(session_dir_str)
        prompt_text = str(case["query"]) + _build_path_instruction(
            session_dir, fixture_names
        )

        async def _consume() -> str:
            answer_acc = ""
            async for chunk in agent.astream(
                {"messages": [{"role": "user", "content": prompt_text}]},
                config={"configurable": {"thread_id": thread_id}},
            ):
                txt = _extract_stream_chunk_answer(chunk, report_subagents=True)
                if txt:
                    answer_acc = txt
            return answer_acc

        final_answer = await asyncio.wait_for(_consume(), timeout=timeout_seconds)
        if final_answer.strip():
            result_md = session_dir / "result.md"
            result_md.write_text(final_answer, encoding="utf-8")
            monitor.report_file_generated(str(result_md).replace("\\", "/"))
    except Exception as exc:
        status = "failed"
        error_message = str(exc)
    finally:
        monitor._persist_event = orig_persist  # type: ignore[method-assign]
        ledger_snap = finish_evidence_ledger(task_id)
        reset_evidence_ledger(l_tok)
        metrics_snap = (
            finish_task_metrics(task_id, status=status, error=error_message)
            or collector.snapshot()
        )
        reset_task_metrics(m_tok)
        reset_session_context(s_tok, th_tok, ta_tok)
        for env_key, prev_val in prev_env.items():
            if prev_val is None:
                os.environ.pop(env_key, None)
            else:
                os.environ[env_key] = prev_val

    trace_records = load_trace_jsonl(metrics_snap.get("trace_file"))
    evidence_ledger_data = load_evidence_ledger(session_dir / "evidence_ledger.json")
    deterministic = evaluate_deterministic(
        case,
        final_answer,
        trace_records,
        session_dir=session_dir,
        evidence_ledger=evidence_ledger_data,
    )
    trajectory = evaluate_trajectory(case, trace_records, metrics_snap)

    quality: dict[str, Any] | None = None
    if not skip_judge and status == "success" and final_answer.strip():
        retrieval_ctx = extract_retrieval_context_from_trace(trace_records)
        quality = evaluate_quality_deepeval(
            case, final_answer, retrieval_ctx, judge_llm=judge_llm
        )

    return {
        "case_id": case_id,
        "suite": case.get("suite"),
        "category": case.get("category"),
        "query": case.get("query"),
        "status": status,
        "error": error_message,
        "answer_preview": final_answer[:500],
        "answer_length": len(final_answer),
        "trace_file": metrics_snap.get("trace_file"),
        "evidence_ledger_file": (
            ledger_snap.get("ledger_file") if evidence_ledger_data is not None else None
        ),
        "deterministic": deterministic,
        "trajectory": trajectory,
        "quality": quality,
    }


def _aggregate_quality(case_results: list[dict[str, Any]]) -> dict[str, Any]:
    metric_buckets: dict[str, list[float]] = {
        "faithfulness": [],
        "contextual_recall": [],
        "citation_traceability": [],
        "structure_clarity": [],
    }
    for res in case_results:
        q = res.get("quality") or {}
        metrics = q.get("metrics") or {}
        for key in metric_buckets:
            val = (metrics.get(key) or {}).get("score")
            if isinstance(val, (int, float)):
                metric_buckets[key].append(float(val))
    summary = {
        key: (round(sum(vals) / len(vals), 4) if vals else None)
        for key, vals in metric_buckets.items()
    }
    valid = [v for v in summary.values() if v is not None]
    summary["overall_quality_avg"] = (
        round(sum(valid) / len(valid), 4) if valid else None
    )
    return summary


def render_markdown_report(report: dict[str, Any]) -> str:
    meta = report["meta"]
    agg = report["summary"]
    qual = report["quality_summary"]
    cite = report.get("citation_summary") or {}
    lines = [
        f"# DeepSearch Agents 自动化评测报告（Profile: `{meta['profile']}`）",
        "",
        f"- 生成时间：{meta['generated_at']}",
        f"- 评测范围：suite=`{meta['suite']}`，样本数=`{agg.get('total_cases', 0)}`",
        f"- 模型配置：主模型=`{meta['main_model']}`，子模型=`{meta['subagent_model'] or meta['main_model']}`",
        (
            f"- 开关配置：`ENABLE_DB_SEMANTICS={meta['enable_db_semantics']}`，"
            f"`RAG_RETRIEVAL_MODE={meta['rag_retrieval_mode']}`，"
            f"`ENABLE_EVIDENCE_LEDGER={meta.get('enable_evidence_ledger', False)}`，"
            f"`ENABLE_RUNTIME_GUARD={meta.get('enable_runtime_guard', False)}`"
        ),
        "",
        "## 一、核心聚合指标",
        "",
        "| 指标维度 | 指标值 |",
        "| --- | ---: |",
        f"| 任务完成率 | {(agg.get('completion_rate') or 0) * 100:.1f}% |",
        f"| 确定性规则通过率 | {(agg.get('deterministic_pass_rate') or 0) * 100:.1f}% |",
        f"| SQL 执行准确率 / 首次 SQL 准确率 | {agg.get('sql_execution_accuracy')} / {agg.get('first_sql_accuracy')} |",
        f"| 关键数值 Exact Match 均值 | {agg.get('number_exact_match_avg')} |",
        (
            f"| 确定性引用核验（有效 `[E#]` 率 / 真实 URL 率 / 幻觉用例数） | "
            f"{cite.get('valid_evidence_id_ratio_avg')} / {cite.get('grounded_url_ratio_avg')} / {cite.get('hallucinated_citation_cases', 0)} |"
        ),
        f"| 参考来源清单覆盖率 | {cite.get('reference_section_rate')} |",
        f"| 子智能体路由精确匹配率 | {agg.get('routing_accuracy')} |",
        f"| Subagent Recall / Precision | {agg.get('subagent_recall_avg')} / {agg.get('subagent_precision_avg')} |",
        f"| 平均工具调用次数 / 无效重试率 | {agg.get('avg_tool_calls')} / {(agg.get('avg_redundant_retry_rate') or 0) * 100:.1f}% |",
        f"| 延迟 P50 / P95 (ms) | {agg.get('p50_latency_ms')} / {agg.get('p95_latency_ms')} |",
        f"| 平均单任务 Tokens / Prompt Cache 命中率 | {agg.get('avg_total_tokens')} / {(agg.get('overall_cache_hit_rate') or 0) * 100:.1f}% |",
        f"| 单任务平均费用 / 总费用 (元) | ¥{agg.get('avg_cost_cny', 0):.5f} / ¥{agg.get('total_cost_cny', 0):.5f} |",
        f"| DeepEval Faithfulness / ContextualRecall | {qual.get('faithfulness')} / {qual.get('contextual_recall')} |",
        f"| DeepEval CitationTraceability / StructureClarity | {qual.get('citation_traceability')} / {qual.get('structure_clarity')} |",
        "",
        "## 二、逐用例明细",
        "",
        "| Case | Category | Status | Det Pass | Cite Ground | Routing | Tools | Err | Latency(ms) | Tokens | Cost(¥) | DeepEval Avg |",
        "| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in report["cases"]:
        det = item.get("deterministic") or {}
        cg = det.get("citation_grounding") or {}
        if cg.get("skipped") or cg.get("passed") is None:
            cg_label = "SKIP"
        elif cg.get("passed"):
            cg_label = "PASS"
        else:
            cg_label = "FAIL"
        traj = item.get("trajectory") or {}
        q = item.get("quality") or {}
        lines.append(
            f"| {item['case_id']} | {item.get('category')} | {item['status']} | "
            f"{'PASS' if det.get('passed') else 'FAIL'} | {cg_label} | {traj.get('routing_exact_match')} | "
            f"{traj.get('tool_call_count', 0)} | {traj.get('tool_error_count', 0)} | "
            f"{traj.get('latency_ms', 0)} | {traj.get('total_tokens', 0)} | "
            f"{traj.get('estimated_cost', 0):.5f} | {q.get('avg_score')} |"
        )
    return "\n".join(lines) + "\n"


async def run_evaluation(
    *,
    suite: str = "all",
    profile: str = "baseline",
    case_ids: list[str] | None = None,
    limit: int | None = None,
    skip_judge: bool = False,
    main_model: str | None = None,
    subagent_model: str | None = None,
    output_dir: Path = DEFAULT_REPORTS_DIR,
    timeout_seconds: int = 240,
) -> dict[str, Any]:
    if profile not in PROFILES:
        raise ValueError(f"未知 profile={profile}，可选：{list(PROFILES.keys())}")
    profile_cfg = dict(PROFILES[profile])
    resolved_main = (main_model or resolve_main_model_name()).strip()
    resolved_sub = (
        subagent_model
        if subagent_model is not None
        else profile_cfg.get("subagent_model")
    )

    cases = load_eval_cases(suite=suite, case_ids=case_ids, limit=limit)
    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_name = f"{profile}_{suite}_{run_stamp}"
    run_dir = output_dir / run_name
    artifacts_dir = run_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    judge_llm = None if skip_judge else OpenAICompatDeepEvalLLM()
    case_results: list[dict[str, Any]] = []
    for idx, case in enumerate(cases, start=1):
        print(
            f"[Eval:{profile}] ({idx}/{len(cases)}) Running {case['id']} ({case.get('category')}) ..."
        )
        res = await run_single_case(
            case,
            profile_name=profile,
            profile_cfg=profile_cfg,
            artifacts_root=artifacts_dir,
            main_model_name=resolved_main,
            subagent_model_name=resolved_sub,
            skip_judge=skip_judge,
            judge_llm=judge_llm,
            timeout_seconds=timeout_seconds,
        )
        case_results.append(res)
        print(
            f"  -> status={res['status']} det_pass={res['deterministic']['passed']} "
            f"tools={res['trajectory']['tool_call_count']} latency={res['trajectory']['latency_ms']}ms "
            f"cost=¥{res['trajectory']['estimated_cost']:.5f} judge={res['quality']['avg_score'] if res['quality'] else None}"
        )

    summary = aggregate_trajectory_metrics(case_results)
    citation_summary = aggregate_citation_grounding(case_results)
    summary.update(
        {
            "citation_grounding_pass_rate": citation_summary[
                "citation_grounding_pass_rate"
            ],
            "valid_evidence_id_ratio_avg": citation_summary[
                "valid_evidence_id_ratio_avg"
            ],
            "grounded_url_ratio_avg": citation_summary["grounded_url_ratio_avg"],
            "hallucinated_citation_cases": citation_summary[
                "hallucinated_citation_cases"
            ],
            "reference_section_rate": citation_summary["reference_section_rate"],
        }
    )

    report = {
        "meta": {
            "run_name": run_name,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "profile": profile,
            "profile_description": profile_cfg["description"],
            "suite": suite,
            "main_model": resolved_main,
            "subagent_model": resolved_sub,
            "enable_db_semantics": profile_cfg["enable_db_semantics"],
            "rag_retrieval_mode": profile_cfg["rag_retrieval_mode"],
            "enable_evidence_ledger": bool(
                profile_cfg.get("enable_evidence_ledger", False)
            ),
            "enable_runtime_guard": bool(
                profile_cfg.get("enable_runtime_guard", False)
            ),
            "skip_judge": skip_judge,
        },
        "summary": summary,
        "citation_summary": citation_summary,
        "quality_summary": _aggregate_quality(case_results),
        "cases": case_results,
    }

    json_path = run_dir / "report.json"
    md_path = run_dir / "report.md"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    report["report_json"] = str(json_path)
    report["report_md"] = str(md_path)
    print(f"[Eval:{profile}] 报告已输出：\n  JSON: {json_path}\n  MD  : {md_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="DeepSearch Agents 三层自动化评测 runner")
    parser.add_argument(
        "--suite",
        default="all",
        help="评测子集：all / single_source / multi_source / boundary_safety / sql / rag / web / file / safety",
    )
    parser.add_argument(
        "--case-ids",
        default="",
        help="逗号分隔的精确用例 ID，如 SQL-01,SQL-02,RAG-01",
    )
    parser.add_argument(
        "--profile",
        default="baseline",
        choices=list(PROFILES.keys()),
        help="运行配置档",
    )
    parser.add_argument("--main-model", default=None, help="覆盖主 Agent 模型名")
    parser.add_argument("--subagent-model", default=None, help="覆盖子 Agent 模型名")
    parser.add_argument("--limit", type=int, default=None, help="限制最大运行用例数")
    parser.add_argument(
        "--skip-judge",
        action="store_true",
        help="跳过第三层 DeepEval LLM-as-a-Judge 评分（用于快速回归）",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_REPORTS_DIR,
        help="评测报告输出目录",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=240,
        help="单条用例最大超时秒数",
    )
    args = parser.parse_args()

    ids = [x.strip() for x in args.case_ids.split(",") if x.strip()] if args.case_ids else None
    asyncio.run(
        run_evaluation(
            suite=args.suite,
            profile=args.profile,
            case_ids=ids,
            limit=args.limit,
            skip_judge=args.skip_judge,
            main_model=args.main_model,
            subagent_model=args.subagent_model,
            output_dir=args.output_dir,
            timeout_seconds=args.timeout,
        )
    )


if __name__ == "__main__":
    main()
