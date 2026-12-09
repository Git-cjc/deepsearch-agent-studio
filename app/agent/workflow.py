"""基于 LangGraph StateGraph 的顶层研搜工作流编排模块。

核心拓扑（确定性条件边 + 单源物理直达 + 有界引文纠偏回环）：
    START -> route_node
        ├── (direct_chat)  -> direct_chat_node -> END
        ├── (single_db/kb/web) -> single_agent_node -> citation_check_node
        └── (deep_research) -> plan_node -> deep_agent_node -> citation_check_node

    citation_check_node
        ├── (passed / skipped / limit_reached) -> END
        └── (repair, attempt < max_repairs) -> citation_repair_node -> citation_check_node

设计要点：
1. `direct_chat` 与 `single_db / single_kb / single_web` 经条件边硬分流直达轻量模型或
   预编译专家子智能体，彻底跳过 ~9.7k tokens 的 `qwen-plus` 主智能体；
2. 外层 `StateGraph` 统一持有 `checkpointer`（生产 Postgres / 评测 InMemorySaver），
   通过 `add_messages` 仅持久化纯净的用户提问与最终回答，保证跨模式多轮对话连续性；
3. 引文核验节点纯确定性比对 `[E#]` 与真实 URL，异常时触发有界轻量纠偏并复验。
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import os
import time
import uuid
from typing import Annotated, Any, Literal, Sequence, TypedDict

from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    AnyMessage,
    HumanMessage,
    SystemMessage,
)
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

import app.core.config as app_config
from app.agent.llm import get_subagent_model
from app.agent.main_agent import (
    _extract_stream_chunk_answer,
    _extract_text_content,
    create_main_agent,
    reset_runtime_context,
    set_runtime_context,
)
from app.agent.subagents.database_query_agent import build_database_query_agent
from app.agent.subagents.knowledge_base_agent import build_knowledge_base_agent
from app.agent.subagents.network_search_agent import build_network_search_agent
from app.api.monitor import monitor
from app.governance.citation_verifier import (
    format_citation_repair_prompt,
    verify_answer_citations,
)
from app.governance.evidence_ledger import get_evidence_ledger
from app.routing import (
    ResearchPlan,
    RouteDecision,
    format_plan_for_prompt,
    format_route_hint_for_prompt,
    generate_research_plan,
    is_explicit_planner_enabled,
    is_intent_routing_enabled,
    route_intent,
)
from app.services.cancellation import TaskCancelledError
from app.services.redis_service import is_cancel_requested

logger = logging.getLogger(__name__)

_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"0", "false", "no", "off"}

_HARD_ROUTED_INTENTS: frozenset[str] = frozenset(
    {"direct_chat", "single_db", "single_kb", "single_web"}
)
_SINGLE_AGENT_INTENTS: frozenset[str] = frozenset(
    {"single_db", "single_kb", "single_web"}
)

_STREAM_FLUSH_CHARS = 24
_STREAM_FLUSH_INTERVAL = 0.06

_DIRECT_CHAT_SYSTEM_PROMPT = (
    "你是 DeepSearch Agents 的智能研搜助手。"
    "当前问题属于轻量直答/通用问答，请直接用简洁、准确、结构清晰的简体中文回答用户问题。"
    "若对话历史或长期记忆参考中包含用户的格式偏好，请自然遵循；"
    "切勿虚构不存在的工具调用、数据库统计结果或网页链接。"
)

_SINGLE_AGENT_DIRECT_DELIVERY_INSTRUCTION = (
    "【单源直答交付指令】\n"
    "本次由你直接向最终用户交付答复，无需经过主智能体二次转述：\n"
    "1. 请先使用你的专业工具获取真实数据或文档片段，严禁脱离工具凭空编造结论。\n"
    "2. 直接输出清晰、完整、面向用户的结构化 Markdown 回答，不要提及“返回给主智能体”或“交由主智能体汇总”。\n"
    "3. 在关键结论、数据或机制说明后使用工具返回的真实 `[E#]` 证据编号标注（例如 `[E1]`、`[E2]`），"
    "严禁编造不存在的 `[E#]` 或未在检索结果中出现的外部链接。\n"
    "4. 若本次回答使用了检索证据且篇幅较长，请在文末附上 `## 参考来源` 清单，"
    "逐条列明 `[E#]` 对应的真实出处（文件路径/章节、SQL 统计口径或完整 URL）。"
)

_CITATION_REPAIR_SYSTEM_PROMPT = (
    "你是一位严谨的技术编辑与引文核验员。"
    "你的唯一职责是根据真实证据账本修复草稿中的证据编号引用、URL 溯源与参考来源清单，"
    "同时完整保留原文的核心事实与结构，直接输出修复后的最终回答。"
)


class ResearchWorkflowState(TypedDict, total=False):
    """顶层 LangGraph 研搜工作流共享状态。"""

    messages: Annotated[list[AnyMessage], add_messages]
    query: str
    user_id: str
    thread_id: str
    task_id: str
    has_uploaded_files: bool
    uploaded_files: list[str]
    memory_block: str
    path_instruction: str
    route_decision: dict[str, Any]
    research_plan: dict[str, Any] | None
    draft_answer: str
    citation_check: dict[str, Any] | None
    repair_attempts: int
    execution_mode: str


def _parse_bool_flag(env_name: str, settings_attr: str, default: bool) -> bool:
    raw = os.getenv(env_name)
    if raw is not None and raw.strip():
        normalized = raw.strip().lower()
        if normalized in _TRUE_VALUES:
            return True
        if normalized in _FALSE_VALUES:
            return False
    return bool(getattr(app_config.settings, settings_attr, default))


def is_workflow_graph_enabled() -> bool:
    """判断是否启用 LangGraph StateGraph 顶层工作流（默认开启，兼容 SimpleNamespace settings）。"""
    return _parse_bool_flag("ENABLE_WORKFLOW_GRAPH", "enable_workflow_graph", True)


def is_citation_self_check_enabled() -> bool:
    """判断是否启用在线引文确定性自检与有界纠偏回环（默认开启）。"""
    return _parse_bool_flag(
        "ENABLE_CITATION_SELF_CHECK", "enable_citation_self_check", True
    )


def get_citation_max_repair_attempts() -> int:
    """读取引文自检异常时的最大自动纠偏回环次数（默认 1，最小为 0）。"""
    raw = os.getenv("CITATION_MAX_REPAIR_ATTEMPTS")
    if raw is not None and raw.strip():
        try:
            return max(0, int(raw.strip()))
        except ValueError:
            pass
    try:
        return max(
            0, int(getattr(app_config.settings, "citation_max_repair_attempts", 1))
        )
    except (TypeError, ValueError):
        return 1


def _check_cancelled(task_id: str) -> None:
    if task_id and is_cancel_requested(task_id):
        raise TaskCancelledError(task_id)


def _trim_history_messages(
    messages: Sequence[AnyMessage] | None,
    *,
    max_messages: int = 12,
) -> list[AnyMessage]:
    """筛选干净的 Human/AI 历史对话消息，剔除中间工具调用轮次并限制长度。"""
    cleaned: list[AnyMessage] = []
    for msg in messages or []:
        if isinstance(msg, HumanMessage):
            text = _extract_text_content(msg.content).strip()
            if text:
                cleaned.append(HumanMessage(content=text))
        elif isinstance(msg, AIMessage) and not getattr(msg, "tool_calls", None):
            text = _extract_text_content(msg.content).strip()
            if text:
                cleaned.append(AIMessage(content=text))
    if max_messages > 0 and len(cleaned) > max_messages:
        return cleaned[-max_messages:]
    return cleaned


def _format_recent_history(
    messages: Sequence[AnyMessage] | None,
    *,
    max_messages: int = 6,
    max_chars_per_msg: int = 240,
) -> str:
    """将最近若干轮对话压缩为简短摘要文本，用于增强 L2 多轮指代意图路由。"""
    trimmed = _trim_history_messages(messages, max_messages=max_messages)
    if not trimmed:
        return ""
    lines: list[str] = []
    for msg in trimmed:
        role_label = "用户" if isinstance(msg, HumanMessage) else "助手"
        text = _extract_text_content(msg.content).strip().replace("\n", " ")
        if len(text) > max_chars_per_msg:
            text = text[: max_chars_per_msg - 3] + "..."
        lines.append(f"{role_label}: {text}")
    return "\n".join(lines)


def _find_last_ai_message_id(messages: Sequence[AnyMessage] | None) -> str | None:
    for msg in reversed(list(messages or [])):
        if isinstance(msg, AIMessage) and getattr(msg, "id", None):
            return str(msg.id)
    return None


async def _stream_llm_text(
    llm: Any,
    prompt_messages: list[AnyMessage],
    *,
    task_id: str,
    reset_before_first_delta: bool = False,
) -> str:
    """流式调用轻量 LLM 并按节流策略向前端推送 answer_delta，同时兼容无 astream 的 mock。"""
    _check_cancelled(task_id)

    if hasattr(llm, "astream"):
        stream_buf: list[str] = []
        stream_buf_len = 0
        all_parts: list[str] = []
        last_flush_ts = time.monotonic()
        has_reset = False

        def _flush() -> None:
            nonlocal stream_buf_len, last_flush_ts, has_reset
            if not stream_buf:
                return
            if reset_before_first_delta and not has_reset:
                monitor.report_answer_reset()
                has_reset = True
            monitor.report_answer_delta("".join(stream_buf))
            stream_buf.clear()
            stream_buf_len = 0
            last_flush_ts = time.monotonic()

        try:
            async for chunk in llm.astream(prompt_messages):
                _check_cancelled(task_id)
                delta = _extract_text_content(getattr(chunk, "content", chunk))
                if not delta:
                    continue
                all_parts.append(delta)
                stream_buf.append(delta)
                stream_buf_len += len(delta)
                if (
                    stream_buf_len >= _STREAM_FLUSH_CHARS
                    or (time.monotonic() - last_flush_ts) >= _STREAM_FLUSH_INTERVAL
                ):
                    _flush()
            _flush()
            return "".join(all_parts)
        except NotImplementedError:
            pass

    if hasattr(llm, "ainvoke"):
        resp = await llm.ainvoke(prompt_messages)
    else:
        resp = await asyncio.to_thread(llm.invoke, prompt_messages)
    _check_cancelled(task_id)
    text = _extract_text_content(getattr(resp, "content", resp))
    if text:
        if reset_before_first_delta:
            monitor.report_answer_reset()
        monitor.report_answer_delta(text)
    return text


async def _stream_agent_runnable(
    agent_runnable: Any,
    stream_input: dict[str, Any],
    *,
    task_id: str,
    report_subagent_calls: bool = False,
) -> str:
    """流式消费预编译子智能体或主 DeepAgent，推送最终正文增量并正确处理 tool_calls 切换。"""
    _check_cancelled(task_id)

    astream_kwargs: dict[str, Any] = {}
    try:
        sig = inspect.signature(agent_runnable.astream)
        if "stream_mode" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        ):
            astream_kwargs["stream_mode"] = ["updates", "messages"]
    except (TypeError, ValueError):
        astream_kwargs["stream_mode"] = ["updates", "messages"]

    stream_buf: list[str] = []
    stream_buf_len = 0
    streamed_text_parts: list[str] = []
    last_flush_ts = time.monotonic()
    has_streamed_in_turn = False
    final_answer = ""

    def _flush_stream_buffer() -> None:
        nonlocal stream_buf_len, last_flush_ts, has_streamed_in_turn
        if not stream_buf:
            return
        chunk_text = "".join(stream_buf)
        monitor.report_answer_delta(chunk_text)
        streamed_text_parts.append(chunk_text)
        stream_buf.clear()
        stream_buf_len = 0
        last_flush_ts = time.monotonic()
        has_streamed_in_turn = True

    async for raw_item in agent_runnable.astream(stream_input, **astream_kwargs):
        _check_cancelled(task_id)

        if (
            isinstance(raw_item, tuple)
            and len(raw_item) == 2
            and raw_item[0] in ("messages", "updates")
        ):
            mode, payload = raw_item
        else:
            mode, payload = "updates", raw_item

        if mode == "messages":
            if not isinstance(payload, tuple) or len(payload) != 2:
                continue
            msg_chunk, metadata = payload
            node_name = (
                metadata.get("langgraph_node") if isinstance(metadata, dict) else None
            )
            if node_name not in ("model", "agent", None) or not isinstance(
                msg_chunk, AIMessageChunk
            ):
                continue
            if getattr(msg_chunk, "tool_call_chunks", None) or getattr(
                msg_chunk, "tool_calls", None
            ):
                stream_buf.clear()
                stream_buf_len = 0
                continue
            delta = _extract_text_content(getattr(msg_chunk, "content", None))
            if not delta:
                continue
            stream_buf.append(delta)
            stream_buf_len += len(delta)
            if (
                stream_buf_len >= _STREAM_FLUSH_CHARS
                or (time.monotonic() - last_flush_ts) >= _STREAM_FLUSH_INTERVAL
            ):
                _flush_stream_buffer()
            continue

        if not isinstance(payload, dict):
            continue
        for node_name, node_state in payload.items():
            if not isinstance(node_state, dict) or "messages" not in node_state:
                continue
            raw_messages = node_state["messages"]
            messages = getattr(raw_messages, "value", raw_messages)
            if not messages or not isinstance(messages, list):
                continue
            last_msg = messages[-1]
            tool_calls = getattr(last_msg, "tool_calls", None)
            if tool_calls:
                stream_buf.clear()
                stream_buf_len = 0
                if has_streamed_in_turn:
                    monitor.report_answer_reset()
                    streamed_text_parts.clear()
                    has_streamed_in_turn = False
                if report_subagent_calls and node_name == "model":
                    _extract_stream_chunk_answer(node_name, last_msg)
                continue

            if report_subagent_calls:
                extracted = _extract_stream_chunk_answer(node_name, last_msg)
            else:
                if node_name in ("model", "agent") or isinstance(last_msg, AIMessage):
                    txt = _extract_text_content(getattr(last_msg, "content", None))
                    extracted = txt if txt.strip() else None
                else:
                    extracted = None

            if extracted is not None:
                _flush_stream_buffer()
                final_answer = extracted
                has_streamed_in_turn = False

    _flush_stream_buffer()
    if not final_answer.strip() and streamed_text_parts:
        final_answer = "".join(streamed_text_parts)
    return final_answer


def _route_after_intent(
    state: ResearchWorkflowState,
) -> Literal["direct_chat_node", "single_agent_node", "plan_node"]:
    decision = state.get("route_decision") or {}
    intent = str(decision.get("intent") or "deep_research")
    if intent == "direct_chat":
        return "direct_chat_node"
    if intent in _SINGLE_AGENT_INTENTS:
        return "single_agent_node"
    return "plan_node"


def _route_after_citation_check(
    state: ResearchWorkflowState,
) -> Literal["citation_repair_node", "__end__"]:
    check = state.get("citation_check") or {}
    if check.get("action") == "repair":
        return "citation_repair_node"
    return END


def build_research_workflow(
    checkpointer: BaseCheckpointSaver | None = None,
    *,
    main_model: Any = None,
    subagent_model: Any = None,
    repair_model: Any = None,
    enable_db_semantics: bool | None = None,
    enable_runtime_guard: bool | None = None,
    enable_evidence_ledger: bool | None = None,
    enable_long_term_memory: bool | None = None,
    enable_citation_self_check: bool | None = None,
    citation_max_repair_attempts: int | None = None,
):
    """构建并编译基于 LangGraph StateGraph 的顶层研搜工作流。"""

    def _resolve_light_model() -> Any:
        if subagent_model is not None:
            return subagent_model
        return get_subagent_model()

    def _resolve_repair_model() -> Any:
        if repair_model is not None:
            return repair_model
        return _resolve_light_model()

    async def route_node(state: ResearchWorkflowState) -> dict[str, Any]:
        task_id = str(state.get("task_id") or "")
        _check_cancelled(task_id)

        query = str(state.get("query") or "")
        has_uploaded_files = bool(state.get("has_uploaded_files", False))

        if not is_intent_routing_enabled():
            return {
                "route_decision": {
                    "intent": "deep_research",
                    "hard_routed": False,
                    "disabled": True,
                },
                "execution_mode": "deep_research",
            }

        recent_history = _format_recent_history(state.get("messages"))
        decision: RouteDecision | None = None
        try:
            decision = await asyncio.to_thread(
                route_intent,
                query,
                has_uploaded_files=has_uploaded_files,
                recent_history=recent_history,
            )
        except Exception as exc:
            logger.warning("工作流前置意图路由失败，已降级为 deep_research: %s", exc)
            decision = RouteDecision(
                intent="deep_research",
                source="fallback",
                confidence=0.0,
                reason=f"意图路由异常降级: {exc}",
            )

        payload = decision.to_event_payload()
        hard_routed = decision.intent in _HARD_ROUTED_INTENTS

        if decision.intent == "direct_chat":
            execution_mode = "direct_chat"
        elif decision.intent in _SINGLE_AGENT_INTENTS:
            execution_mode = "single_agent"
        else:
            execution_mode = "deep_research"

        payload["hard_routed"] = hard_routed
        payload["execution_mode"] = execution_mode

        try:
            monitor.report_intent_routed(payload)
        except TaskCancelledError:
            raise
        except Exception as exc:
            logger.warning("上报意图路由事件失败，已降级继续: %s", exc)

        return {
            "route_decision": payload,
            "execution_mode": execution_mode,
        }

    async def direct_chat_node(state: ResearchWorkflowState) -> dict[str, Any]:
        task_id = str(state.get("task_id") or "")
        _check_cancelled(task_id)

        query = str(state.get("query") or "")
        memory_block = str(state.get("memory_block") or "").strip()
        history = _trim_history_messages(state.get("messages"), max_messages=12)

        user_prompt = f"{query}\n\n{memory_block}" if memory_block else query
        prompt_messages: list[AnyMessage] = [
            SystemMessage(content=_DIRECT_CHAT_SYSTEM_PROMPT),
            *history,
            HumanMessage(content=user_prompt),
        ]

        llm = _resolve_light_model()
        answer = await _stream_llm_text(llm, prompt_messages, task_id=task_id)
        ai_msg = AIMessage(content=answer, id=f"ai-{uuid.uuid4().hex}")
        return {
            "draft_answer": answer,
            "execution_mode": "direct_chat",
            "messages": [HumanMessage(content=query), ai_msg],
        }

    async def single_agent_node(state: ResearchWorkflowState) -> dict[str, Any]:
        task_id = str(state.get("task_id") or "")
        _check_cancelled(task_id)

        query = str(state.get("query") or "")
        memory_block = str(state.get("memory_block") or "").strip()
        decision = state.get("route_decision") or {}
        intent = str(decision.get("intent") or "single_kb")

        light_model = _resolve_light_model()
        if intent == "single_db":
            agent_spec = build_database_query_agent(
                model=light_model,
                enable_db_semantics=enable_db_semantics,
                enable_runtime_guard=enable_runtime_guard,
            )
        elif intent == "single_web":
            agent_spec = build_network_search_agent(
                model=light_model,
                enable_runtime_guard=enable_runtime_guard,
            )
        else:
            agent_spec = build_knowledge_base_agent(
                model=light_model,
                enable_runtime_guard=enable_runtime_guard,
            )

        target_subagent = str(
            decision.get("target_subagent") or agent_spec.get("name") or intent
        )
        monitor.report_assistant(target_subagent, {"description": query})

        history = _trim_history_messages(state.get("messages"), max_messages=8)
        transient_parts = [query]
        if memory_block:
            transient_parts.append(memory_block)
        transient_parts.append(_SINGLE_AGENT_DIRECT_DELIVERY_INSTRUCTION)
        sub_messages: list[AnyMessage] = [
            *history,
            HumanMessage(content="\n\n".join(transient_parts)),
        ]

        runnable = agent_spec["runnable"]
        answer = await _stream_agent_runnable(
            runnable,
            {"messages": sub_messages},
            task_id=task_id,
            report_subagent_calls=False,
        )
        ai_msg = AIMessage(content=answer, id=f"ai-{uuid.uuid4().hex}")
        return {
            "draft_answer": answer,
            "execution_mode": "single_agent",
            "messages": [HumanMessage(content=query), ai_msg],
        }

    async def plan_node(state: ResearchWorkflowState) -> dict[str, Any]:
        task_id = str(state.get("task_id") or "")
        _check_cancelled(task_id)

        decision_dict = state.get("route_decision") or {}
        if (
            decision_dict.get("disabled")
            or not is_intent_routing_enabled()
            or not is_explicit_planner_enabled()
        ):
            return {"research_plan": None}

        query = str(state.get("query") or "")
        has_uploaded_files = bool(state.get("has_uploaded_files", False))
        uploaded_files = list(state.get("uploaded_files") or [])
        memory_block = str(state.get("memory_block") or "")

        route_obj: RouteDecision | None = None
        try:
            route_obj = RouteDecision(
                intent=decision_dict.get("intent", "deep_research"),
                source=decision_dict.get("source", "fallback"),
                confidence=float(decision_dict.get("confidence", 0.0)),
                reason=str(decision_dict.get("reason") or ""),
                target_subagent=decision_dict.get("target_subagent"),
                latency_ms=int(decision_dict.get("latency_ms", 0)),
                top_candidates=list(decision_dict.get("top_candidates") or []),
            )
        except Exception:
            route_obj = RouteDecision(
                intent="deep_research",
                source="fallback",
                confidence=0.0,
                reason="深度多源研搜",
            )

        plan: ResearchPlan | None = None
        try:
            plan = await asyncio.to_thread(
                generate_research_plan,
                query,
                route=route_obj,
                has_uploaded_files=has_uploaded_files,
                uploaded_files=uploaded_files,
                memory_block=memory_block,
            )
        except Exception as exc:
            logger.warning("显式研搜规划失败，已降级跳过: %s", exc)

        if plan is None:
            return {"research_plan": None}

        plan_payload = plan.to_event_payload()
        try:
            monitor.report_plan_generated(plan_payload)
        except TaskCancelledError:
            raise
        except Exception as exc:
            logger.warning("上报研搜规划事件失败，已降级继续: %s", exc)
        return {"research_plan": plan_payload}

    async def deep_agent_node(state: ResearchWorkflowState) -> dict[str, Any]:
        task_id = str(state.get("task_id") or "")
        _check_cancelled(task_id)

        query = str(state.get("query") or "")
        memory_block = str(state.get("memory_block") or "")
        path_instruction = str(state.get("path_instruction") or "")
        decision_dict = state.get("route_decision") or {}
        plan_dict = state.get("research_plan")

        routing_parts: list[str] = []
        if decision_dict and not decision_dict.get("disabled"):
            try:
                route_obj = RouteDecision(
                    intent=decision_dict.get("intent", "deep_research"),
                    source=decision_dict.get("source", "fallback"),
                    confidence=float(decision_dict.get("confidence", 0.0)),
                    reason=str(decision_dict.get("reason") or ""),
                    target_subagent=decision_dict.get("target_subagent"),
                    latency_ms=int(decision_dict.get("latency_ms", 0)),
                    top_candidates=list(decision_dict.get("top_candidates") or []),
                )
                hint = format_route_hint_for_prompt(route_obj)
                if hint:
                    routing_parts.append(hint)
            except Exception as exc:
                logger.warning("格式化路由提示失败，已忽略: %s", exc)

        if isinstance(plan_dict, dict) and plan_dict:
            try:
                plan_obj = ResearchPlan.model_validate(plan_dict)
                plan_prompt = format_plan_for_prompt(plan_obj)
                if plan_prompt:
                    routing_parts.append(plan_prompt)
            except Exception as exc:
                logger.warning("格式化规划提示失败，已忽略: %s", exc)

        routing_block = "\n\n".join(routing_parts)
        runtime_tokens = set_runtime_context(
            path_instruction=path_instruction,
            memory_block=memory_block,
            routing_block=routing_block,
        )
        try:
            main_agent = create_main_agent(
                None,
                main_model=main_model,
                subagent_model=subagent_model,
                enable_db_semantics=enable_db_semantics,
                enable_runtime_guard=enable_runtime_guard,
                enable_evidence_ledger=enable_evidence_ledger,
                enable_long_term_memory=enable_long_term_memory,
            )
            history = _trim_history_messages(state.get("messages"), max_messages=16)
            agent_messages: list[AnyMessage] = [*history, HumanMessage(content=query)]
            answer = await _stream_agent_runnable(
                main_agent,
                {"messages": agent_messages},
                task_id=task_id,
                report_subagent_calls=True,
            )
        finally:
            reset_runtime_context(runtime_tokens)

        ai_msg = AIMessage(content=answer, id=f"ai-{uuid.uuid4().hex}")
        return {
            "draft_answer": answer,
            "execution_mode": "deep_research",
            "messages": [HumanMessage(content=query), ai_msg],
        }

    async def citation_check_node(state: ResearchWorkflowState) -> dict[str, Any]:
        task_id = str(state.get("task_id") or "")
        _check_cancelled(task_id)

        repair_attempts = int(state.get("repair_attempts") or 0)
        self_check_enabled = (
            is_citation_self_check_enabled()
            if enable_citation_self_check is None
            else bool(enable_citation_self_check)
        )
        if not self_check_enabled:
            return {
                "citation_check": {
                    "skipped": True,
                    "passed": True,
                    "action": "skipped",
                    "attempt": repair_attempts,
                }
            }

        ledger = get_evidence_ledger(task_id) if task_id else None
        if ledger is None:
            ledger = get_evidence_ledger()
        ledger_snapshot = (
            ledger.snapshot() if (ledger is not None and ledger.enabled) else None
        )
        if not ledger_snapshot or int(ledger_snapshot.get("count") or 0) == 0:
            return {
                "citation_check": {
                    "skipped": True,
                    "passed": True,
                    "ledger_count": 0,
                    "action": "skipped",
                    "attempt": repair_attempts,
                }
            }

        draft_answer = str(state.get("draft_answer") or "")
        t0 = time.monotonic()
        verification = verify_answer_citations(draft_answer, ledger_snapshot)
        latency_ms = int((time.monotonic() - t0) * 1000)

        max_repairs = (
            get_citation_max_repair_attempts()
            if citation_max_repair_attempts is None
            else max(0, int(citation_max_repair_attempts))
        )
        if verification["passed"]:
            action = "passed"
            attempt_val = repair_attempts
        elif repair_attempts < max_repairs:
            action = "repair"
            attempt_val = repair_attempts + 1
        else:
            action = "limit_reached"
            attempt_val = repair_attempts

        check_payload: dict[str, Any] = {
            **verification,
            "action": action,
            "attempt": attempt_val,
            "max_repair_attempts": max_repairs,
            "latency_ms": latency_ms,
        }

        try:
            monitor.report_citation_check(check_payload)
        except TaskCancelledError:
            raise
        except Exception as exc:
            logger.warning("上报引文核验事件失败，已降级继续: %s", exc)

        return {"citation_check": check_payload}

    async def citation_repair_node(state: ResearchWorkflowState) -> dict[str, Any]:
        task_id = str(state.get("task_id") or "")
        _check_cancelled(task_id)

        draft_answer = str(state.get("draft_answer") or "")
        verification = dict(state.get("citation_check") or {})
        repair_attempts = int(state.get("repair_attempts") or 0)

        ledger = get_evidence_ledger(task_id) if task_id else None
        if ledger is None:
            ledger = get_evidence_ledger()
        ledger_snapshot = (
            ledger.snapshot()
            if (ledger is not None and ledger.enabled)
            else {"entries": [], "count": 0}
        )

        repair_prompt = format_citation_repair_prompt(
            draft_answer, verification, ledger_snapshot
        )
        prompt_messages: list[AnyMessage] = [
            SystemMessage(content=_CITATION_REPAIR_SYSTEM_PROMPT),
            HumanMessage(content=repair_prompt),
        ]

        repaired_answer = draft_answer
        try:
            llm = _resolve_repair_model()
            candidate = await _stream_llm_text(
                llm,
                prompt_messages,
                task_id=task_id,
                reset_before_first_delta=True,
            )
            if candidate and candidate.strip():
                repaired_answer = candidate.strip()
        except TaskCancelledError:
            raise
        except Exception as exc:
            logger.warning("引文自动纠偏调用失败，保留原回答降级结束: %s", exc)

        last_ai_id = _find_last_ai_message_id(state.get("messages"))
        updated_ai_msg = (
            AIMessage(content=repaired_answer, id=last_ai_id)
            if last_ai_id
            else AIMessage(content=repaired_answer)
        )
        return {
            "draft_answer": repaired_answer,
            "repair_attempts": repair_attempts + 1,
            "messages": [updated_ai_msg],
        }

    graph = StateGraph(ResearchWorkflowState)
    graph.add_node("route_node", route_node)
    graph.add_node("direct_chat_node", direct_chat_node)
    graph.add_node("single_agent_node", single_agent_node)
    graph.add_node("plan_node", plan_node)
    graph.add_node("deep_agent_node", deep_agent_node)
    graph.add_node("citation_check_node", citation_check_node)
    graph.add_node("citation_repair_node", citation_repair_node)

    graph.add_edge(START, "route_node")
    graph.add_conditional_edges(
        "route_node",
        _route_after_intent,
        {
            "direct_chat_node": "direct_chat_node",
            "single_agent_node": "single_agent_node",
            "plan_node": "plan_node",
        },
    )
    graph.add_edge("direct_chat_node", END)
    graph.add_edge("single_agent_node", "citation_check_node")
    graph.add_edge("plan_node", "deep_agent_node")
    graph.add_edge("deep_agent_node", "citation_check_node")
    graph.add_conditional_edges(
        "citation_check_node",
        _route_after_citation_check,
        {
            "citation_repair_node": "citation_repair_node",
            END: END,
        },
    )
    graph.add_edge("citation_repair_node", "citation_check_node")

    return graph.compile(checkpointer=checkpointer)


async def run_research_workflow(
    query: str,
    thread_id: str,
    *,
    task_id: str | None = None,
    user_id: str | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    has_uploaded_files: bool = False,
    uploaded_files: Sequence[str] | None = None,
    memory_block: str = "",
    path_instruction: str = "",
    main_model: Any = None,
    subagent_model: Any = None,
    repair_model: Any = None,
    enable_db_semantics: bool | None = None,
    enable_runtime_guard: bool | None = None,
    enable_evidence_ledger: bool | None = None,
    enable_long_term_memory: bool | None = None,
    enable_citation_self_check: bool | None = None,
    citation_max_repair_attempts: int | None = None,
    return_state: bool = False,
) -> str | None | dict[str, Any]:
    """执行顶层 LangGraph 研搜工作流并返回最终文本回答（或完整末态字典）。"""
    effective_task_id = task_id or thread_id
    _check_cancelled(effective_task_id)

    workflow = build_research_workflow(
        checkpointer=checkpointer,
        main_model=main_model,
        subagent_model=subagent_model,
        repair_model=repair_model,
        enable_db_semantics=enable_db_semantics,
        enable_runtime_guard=enable_runtime_guard,
        enable_evidence_ledger=enable_evidence_ledger,
        enable_long_term_memory=enable_long_term_memory,
        enable_citation_self_check=enable_citation_self_check,
        citation_max_repair_attempts=citation_max_repair_attempts,
    )

    initial_state: ResearchWorkflowState = {
        "query": query,
        "user_id": user_id or "",
        "thread_id": thread_id,
        "task_id": effective_task_id,
        "has_uploaded_files": bool(has_uploaded_files),
        "uploaded_files": list(uploaded_files or []),
        "memory_block": memory_block,
        "path_instruction": path_instruction,
        "route_decision": {},
        "research_plan": None,
        "draft_answer": "",
        "citation_check": None,
        "repair_attempts": 0,
        "execution_mode": "deep_research",
    }

    invoke_config: dict[str, Any] = {"configurable": {"thread_id": thread_id}}
    final_state = await workflow.ainvoke(initial_state, config=invoke_config)

    _check_cancelled(effective_task_id)
    if return_state:
        return dict(final_state)

    draft = str(final_state.get("draft_answer") or "")
    return draft if draft.strip() else None


__all__ = [
    "ResearchWorkflowState",
    "build_research_workflow",
    "get_citation_max_repair_attempts",
    "is_citation_self_check_enabled",
    "is_workflow_graph_enabled",
    "run_research_workflow",
]
