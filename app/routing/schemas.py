"""意图路由与显式研搜规划的数据契约定义。"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

RouteSource = Literal["rule_l0", "semantic_l1", "llm_l2", "fallback"]
RouteIntent = Literal[
    "direct_chat",
    "single_db",
    "single_kb",
    "single_web",
    "deep_research",
]
PlanTargetAgent = Literal[
    "数据库查询助手",
    "知识库助手",
    "网络搜索助手",
    "主智能体",
]
DeliveryFormat = Literal["direct_answer", "markdown_file", "pdf_file"]

ROUTE_SOURCE_LABELS: dict[str, str] = {
    "rule_l0": "L0 硬规则",
    "semantic_l1": "L1 语义路由",
    "llm_l2": "L2 轻量模型",
    "fallback": "默认降级",
}

ROUTE_INTENT_LABELS: dict[str, str] = {
    "direct_chat": "轻量直答",
    "single_db": "数据库单源查询",
    "single_kb": "知识库单源检索",
    "single_web": "网络单源搜索",
    "deep_research": "深度多源研搜",
}

INTENT_TO_SUBAGENT: dict[str, str] = {
    "single_db": "数据库查询助手",
    "single_kb": "知识库助手",
    "single_web": "网络搜索助手",
}

DELIVERY_FORMAT_LABELS: dict[str, str] = {
    "direct_answer": "直接回答",
    "markdown_file": "导出 Markdown 文件",
    "pdf_file": "导出 PDF 文件",
}


class RouteDecision(BaseModel):
    """三级意图路由的标准化决策结果。"""

    intent: RouteIntent
    source: RouteSource
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str
    target_subagent: str | None = None
    latency_ms: int = 0
    top_candidates: list[dict[str, Any]] = Field(default_factory=list)

    @model_validator(mode="after")
    def _sync_target_subagent(self) -> "RouteDecision":
        if self.target_subagent is None and self.intent in INTENT_TO_SUBAGENT:
            self.target_subagent = INTENT_TO_SUBAGENT[self.intent]
        return self

    def to_event_payload(self) -> dict[str, Any]:
        """转换为 monitor / 前端消费的标准化事件 payload。"""
        return {
            "intent": self.intent,
            "intent_label": ROUTE_INTENT_LABELS.get(self.intent, self.intent),
            "source": self.source,
            "source_label": ROUTE_SOURCE_LABELS.get(self.source, self.source),
            "confidence": round(float(self.confidence), 4),
            "reason": self.reason,
            "target_subagent": self.target_subagent,
            "latency_ms": max(0, int(self.latency_ms)),
            "top_candidates": list(self.top_candidates),
        }


class PlanStep(BaseModel):
    """显式研搜规划中的单个执行步骤。"""

    step_id: int = Field(ge=1)
    title: str
    target_agent: PlanTargetAgent
    query_focus: str
    parallel_group: int = Field(default=1, ge=1)


class ResearchPlan(BaseModel):
    """针对复杂多源研搜任务的结构化执行规划。"""

    goal: str
    delivery_format: DeliveryFormat = "direct_answer"
    steps: list[PlanStep] = Field(default_factory=list)
    parallel_hint: str = ""
    latency_ms: int = 0
    model: str = ""

    def to_event_payload(self) -> dict[str, Any]:
        """转换为 monitor / 前端消费的标准化事件 payload。"""
        return {
            "goal": self.goal,
            "delivery_format": self.delivery_format,
            "steps": [step.model_dump() for step in self.steps],
            "parallel_hint": self.parallel_hint,
            "latency_ms": max(0, int(self.latency_ms)),
            "model": self.model,
        }


__all__ = [
    "DELIVERY_FORMAT_LABELS",
    "DeliveryFormat",
    "INTENT_TO_SUBAGENT",
    "PlanStep",
    "PlanTargetAgent",
    "ROUTE_INTENT_LABELS",
    "ROUTE_SOURCE_LABELS",
    "ResearchPlan",
    "RouteDecision",
    "RouteIntent",
    "RouteSource",
]
