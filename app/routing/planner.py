"""针对深度多源研搜任务的显式结构化规划模块（ResearchPlan Planner）。"""

from __future__ import annotations

from collections import defaultdict
import logging
import re
import time
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.agent.llm import create_llm
from app.routing.intent_router import (
    _content_to_text,
    _extract_json_object,
    _get_bool_setting,
    resolve_planner_model_name,
)
from app.routing.schemas import (
    DELIVERY_FORMAT_LABELS,
    DeliveryFormat,
    PlanStep,
    ResearchPlan,
    RouteDecision,
)

logger = logging.getLogger(__name__)

_PLANNER_SYSTEM_PROMPT = """你是 DeepSearch 多智能体系统的显式研搜规划器。请为复杂的深度多源研搜任务生成一份紧凑、可执行的结构化执行规划（ResearchPlan）。

可用执行角色（target_agent 必须严格取以下 4 个值之一）：
- "数据库查询助手"：查询 MySQL 业务库（面试题库、大厂考频统计、高频算法题分布与 SQL 聚合）。
- "知识库助手"：检索本地个人知识库与 Markdown 技术笔记。
- "网络搜索助手"：联网检索最新公开资料、技术新闻、开源动态与前沿论文。
- "主智能体"：读取上传文件、交叉整合多源证据、撰写深度对比综述及导出 Markdown/PDF 文件。

规划规范：
1. 步骤数量严格控制在 2 到 5 步，每步 title 不超过 20 字，query_focus 简洁明确（指出具体检索维度或聚合口径）。
2. 将相互独立、可同时执行的子智能体检索任务分配到同一个 `parallel_group`（如均为 1），将依赖前置证据的汇总/对比/文件导出步骤安排到下一个 `parallel_group`（如 2，target_agent 为 "主智能体"）。
3. `delivery_format` 必须严格取以下值之一：
   - 用户明确要求生成/导出/保存 Markdown（.md）报告 → "markdown_file"
   - 用户明确要求生成/导出/保存 PDF 报告 → "pdf_file"
   - 其他情况 → "direct_answer"
4. `parallel_hint` 用一句简短中文说明哪些步骤可在同一阶段并行委派。
5. 必须严格输出 JSON 对象，包含字段：goal, delivery_format, steps（含 step_id, title, target_agent, query_focus, parallel_group）, parallel_hint。"""

_MARKDOWN_EXPORT_HINT_RE = re.compile(
    r"(?:导出|生成|保存|输出)[^\n。！？!?]{0,16}(?:markdown|\.md\b|md\s*文件|md\s*格式)",
    re.IGNORECASE,
)
_PDF_EXPORT_HINT_RE = re.compile(
    r"(?:导出|生成|保存|输出)[^\n。！？!?]{0,16}pdf",
    re.IGNORECASE,
)


class _LLMPlanOutput(BaseModel):
    goal: str
    delivery_format: DeliveryFormat = "direct_answer"
    steps: list[PlanStep] = Field(default_factory=list)
    parallel_hint: str = ""


def is_explicit_planner_enabled() -> bool:
    """是否开启显式结构化研搜规划（默认开启）。"""
    return _get_bool_setting("ENABLE_EXPLICIT_PLANNER", "enable_explicit_planner", True)


def _infer_delivery_format(query: str, model_choice: DeliveryFormat) -> DeliveryFormat:
    if model_choice in ("markdown_file", "pdf_file"):
        return model_choice
    if _PDF_EXPORT_HINT_RE.search(query):
        return "pdf_file"
    if _MARKDOWN_EXPORT_HINT_RE.search(query):
        return "markdown_file"
    return "direct_answer"


def _normalize_steps(raw_steps: list[PlanStep]) -> list[PlanStep]:
    trimmed = raw_steps[:5]
    normalized: list[PlanStep] = []
    for idx, step in enumerate(trimmed, start=1):
        normalized.append(
            PlanStep(
                step_id=idx,
                title=step.title.strip() or f"步骤 {idx}",
                target_agent=step.target_agent,
                query_focus=step.query_focus.strip() or step.title.strip(),
                parallel_group=max(1, int(step.parallel_group)),
            )
        )
    return normalized


def _build_default_parallel_hint(steps: list[PlanStep]) -> str:
    groups: dict[int, list[PlanStep]] = defaultdict(list)
    for step in steps:
        groups[step.parallel_group].append(step)
    parallel_desc = [
        f"阶段 {gid}（{', '.join(s.target_agent for s in gsteps)}）可同轮并行委派"
        for gid, gsteps in sorted(groups.items())
        if len(gsteps) >= 2
    ]
    if parallel_desc:
        return "；".join(parallel_desc)
    return "按阶段顺序推进并汇总全部证据"


def generate_research_plan(
    query: str,
    *,
    route: RouteDecision,
    has_uploaded_files: bool = False,
    uploaded_files: list[str] | None = None,
    memory_block: str = "",
) -> ResearchPlan | None:
    """仅为 deep_research 意图生成 2–5 步结构化 ResearchPlan；关闭或异常时降级返回 None。"""
    if not is_explicit_planner_enabled():
        return None
    if route.intent != "deep_research":
        return None
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        return None

    started = time.perf_counter()
    user_parts = [f"用户研究任务：{cleaned_query}"]
    if has_uploaded_files or uploaded_files:
        files_text = ", ".join(uploaded_files or []) or "已上传附件"
        user_parts.append(f"附带上传文件：{files_text}（主智能体可直接读取分析）")
    if memory_block and memory_block.strip():
        user_parts.append(f"用户长期偏好参考：\n{memory_block.strip()[:800]}")

    messages = [
        SystemMessage(content=_PLANNER_SYSTEM_PROMPT),
        HumanMessage(content="\n\n".join(user_parts)),
    ]

    try:
        model_name = resolve_planner_model_name()
        llm = create_llm(
            model_name,
            role="subagent",
            streaming=False,
            stream_usage=False,
            temperature=0,
        )

        parsed: _LLMPlanOutput | None = None
        try:
            structured_llm = llm.with_structured_output(_LLMPlanOutput)
            result = structured_llm.invoke(messages)
            if isinstance(result, _LLMPlanOutput):
                parsed = result
            elif isinstance(result, dict):
                parsed = _LLMPlanOutput.model_validate(result)
        except Exception as struct_exc:
            logger.debug("Planner with_structured_output 失败，回退 JSON 文本解析: %s", struct_exc)

        if parsed is None:
            raw_resp = llm.invoke(messages)
            raw_text = _content_to_text(getattr(raw_resp, "content", raw_resp))
            data = _extract_json_object(raw_text)
            parsed = _LLMPlanOutput.model_validate(data)

        steps = _normalize_steps(parsed.steps)
        if not steps:
            logger.warning("显式规划返回空步骤列表，降级跳过规划注入")
            return None

        delivery_format = _infer_delivery_format(cleaned_query, parsed.delivery_format)
        parallel_hint = (parsed.parallel_hint or "").strip() or _build_default_parallel_hint(steps)
        elapsed_ms = int(round((time.perf_counter() - started) * 1000))

        return ResearchPlan(
            goal=(parsed.goal or "").strip() or cleaned_query[:80],
            delivery_format=delivery_format,
            steps=steps,
            parallel_hint=parallel_hint,
            latency_ms=elapsed_ms,
            model=model_name,
        )
    except Exception as exc:
        logger.warning("显式研搜规划生成失败，降级返回 None: %s", exc)
        return None


def format_plan_for_prompt(plan: ResearchPlan) -> str:
    """将 ResearchPlan 格式化为紧凑中文【结构化执行规划】提示块。"""
    delivery_label = DELIVERY_FORMAT_LABELS.get(plan.delivery_format, plan.delivery_format)
    lines = [
        "【结构化执行规划】",
        f"- 核心目标：{plan.goal}",
        f"- 交付格式：{delivery_label}（{plan.delivery_format}）",
        "- 执行步骤：",
    ]
    for step in plan.steps:
        lines.append(
            f"  {step.step_id}. [并行组 {step.parallel_group} | {step.target_agent}] "
            f"{step.title}：{step.query_focus}"
        )
    if plan.parallel_hint:
        lines.append(f"- 并行调度提示：{plan.parallel_hint}")
    lines.append(
        "- 执行要求：属于同一 parallel_group（并行组）的子智能体任务请在同一轮工具调用中并行委派，"
        "待前置证据收齐后再由主智能体综合分析并按目标交付格式输出。"
    )
    return "\n".join(lines)


__all__ = [
    "format_plan_for_prompt",
    "generate_research_plan",
    "is_explicit_planner_enabled",
]
