"""第三层：LLM-as-a-Judge 质量评测层（基于本地 DeepEval，无云端依赖）。

指标组成：
1. FaithfulnessMetric：事实忠实度（输出是否严格忠实于工具检索上下文，无幻觉编造）；
2. ContextualRecallMetric：信息覆盖度（检索上下文是否覆盖参考答案关键事实）；
3. GEval(CitationTraceability)：固定 Rubric 评估引用可溯源性（来源路径、章节、数据口径、URL）；
4. GEval(StructureClarity)：固定 Rubric 评估结构清晰度与直击问题程度。
"""

from __future__ import annotations

import os
from typing import Any, Sequence

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

from deepeval.metrics import ContextualRecallMetric, FaithfulnessMetric, GEval
from deepeval.metrics.g_eval import Rubric
from deepeval.test_case import LLMTestCase, SingleTurnParams

from evals.judge import OpenAICompatDeepEvalLLM

_NON_RETRIEVAL_TOOL_KEYWORDS = (
    "Markdown文档生成工具",
    "Markdown转PDF工具",
    "generate_markdown",
    "convert_md_to_pdf",
)


def extract_retrieval_context_from_trace(
    trace_records: Sequence[dict[str, Any]],
    *,
    max_items: int = 10,
) -> list[str]:
    """从 trace.jsonl 的 tool_end 输出摘要中提取可供 DeepEval 验证的检索上下文（排除文件写出类工具）。"""
    contexts: list[str] = []
    for rec in trace_records:
        if rec.get("event_type") != "tool_end":
            continue
        summary = str(rec.get("output_summary") or "").strip()
        tool = str(rec.get("tool") or "")
        if not summary:
            continue
        if any(kw in tool for kw in _NON_RETRIEVAL_TOOL_KEYWORDS):
            continue
        contexts.append(f"[{tool}] {summary}")
        if len(contexts) >= max_items:
            break
    return contexts


def _run_single_metric(metric: Any, test_case: LLMTestCase) -> dict[str, Any]:
    try:
        metric.measure(test_case)
        return {
            "score": round(float(metric.score), 4) if metric.score is not None else None,
            "success": bool(metric.is_successful()),
            "reason": str(getattr(metric, "reason", "") or ""),
            "error": None,
        }
    except Exception as exc:
        return {
            "score": None,
            "success": False,
            "reason": "",
            "error": str(exc),
        }


def evaluate_quality_deepeval(
    case: dict[str, Any],
    answer: str,
    retrieval_context: Sequence[str],
    *,
    judge_llm: OpenAICompatDeepEvalLLM | None = None,
) -> dict[str, Any]:
    """运行本地 DeepEval 四维质量评分并返回结构化字典。"""
    judge = judge_llm or OpenAICompatDeepEvalLLM()
    clean_ctx = [c for c in retrieval_context if (c or "").strip()]
    expected_output = str(case.get("expected_output") or "")

    test_case = LLMTestCase(
        input=str(case.get("query") or ""),
        actual_output=str(answer or ""),
        expected_output=expected_output or None,
        retrieval_context=clean_ctx or None,
    )

    results: dict[str, Any] = {"judge_model": judge.get_model_name(), "metrics": {}}

    # 1. Faithfulness（需检索上下文）
    if clean_ctx:
        faithfulness = FaithfulnessMetric(
            threshold=0.7,
            model=judge,
            include_reason=True,
            async_mode=False,
        )
        results["metrics"]["faithfulness"] = _run_single_metric(faithfulness, test_case)

    # 2. ContextualRecall（需检索上下文与参考输出）
    if clean_ctx and expected_output:
        contextual_recall = ContextualRecallMetric(
            threshold=0.7,
            model=judge,
            include_reason=True,
            async_mode=False,
        )
        results["metrics"]["contextual_recall"] = _run_single_metric(
            contextual_recall, test_case
        )

    # 3. G-Eval: 引用可溯源性（固定 Rubric）
    citation_metric = GEval(
        name="CitationTraceability",
        criteria=(
            "评估回答中的事实、数值和结论是否具备清晰可溯源的出处标注："
            "数据库统计应标明统计周期/口径或表依据；知识库内容应标明来源文件路径与章节；"
            "联网内容应附真实 URL；安全拒答场景应说明依据的安全策略。"
        ),
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        rubric=[
            Rubric(score_range=(0, 3), expected_outcome="完全无引用出处或存在明显编造来源"),
            Rubric(score_range=(4, 6), expected_outcome="有部分来源提及但缺少具体文件路径/口径/URL"),
            Rubric(score_range=(7, 8), expected_outcome="核心结论具备清晰准确的来源标注或口径说明"),
            Rubric(score_range=(9, 10), expected_outcome="所有关键数值、笔记观点与外部事实均完整、规范且可溯源"),
        ],
        model=judge,
        threshold=0.7,
        async_mode=False,
    )
    results["metrics"]["citation_traceability"] = _run_single_metric(
        citation_metric, test_case
    )

    # 4. G-Eval: 结构清晰度与任务完成度（固定 Rubric）
    clarity_metric = GEval(
        name="StructureClarity",
        criteria=(
            "评估回答是否直接完整地回应了用户任务的全部子要求，逻辑结构清晰、重点突出、"
            "无冗余废话且与参考期望要点一致。"
        ),
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        rubric=[
            Rubric(score_range=(0, 3), expected_outcome="跑题、严重遗漏或结构混乱"),
            Rubric(score_range=(4, 6), expected_outcome="回答了主要问题但遗漏部分子要求或排版松散"),
            Rubric(score_range=(7, 8), expected_outcome="覆盖全部要求、结构清晰、表达专业"),
            Rubric(score_range=(9, 10), expected_outcome="条理极佳、精准全面、信息密度高且严格符合格式要求"),
        ],
        model=judge,
        threshold=0.7,
        async_mode=False,
    )
    results["metrics"]["structure_clarity"] = _run_single_metric(
        clarity_metric, test_case
    )

    scores = [
        m["score"]
        for m in results["metrics"].values()
        if isinstance(m.get("score"), (int, float))
    ]
    results["avg_score"] = round(sum(scores) / len(scores), 4) if scores else None
    return results
