"""
主智能体组装与异步执行模块

负责把模型、主提示词、文件类工具和三个专家子智能体组装成 DeepAgent，
并提供 run_deep_agent 作为服务层调用的统一入口。按 thread_id 维护会话记忆与
上传附件目录，按 task_id 维护单次运行的输出目录、取消检查与过程监控。
"""

import asyncio
import inspect
import logging
import shutil
import time
from contextvars import ContextVar, Token
from datetime import datetime, timezone
from pathlib import Path

from deepagents import create_deep_agent
from langchain.agents.middleware import AgentMiddleware, ModelRequest
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from app.agent.cost_monitor import (
    finish_task_metrics,
    reset_task_metrics,
    start_task_metrics,
)
from app.agent.llm import (
    get_main_model,
    get_subagent_model,
    resolve_subagent_model_name,
)
from app.agent.prompts import main_agent_content
from app.agent.subagents.database_query_agent import (
    build_database_query_agent,
)
from app.agent.subagents.knowledge_base_agent import (
    build_knowledge_base_agent,
)
from app.agent.subagents.network_search_agent import (
    build_network_search_agent,
)
from app.api.context import (
    reset_session_context,
    set_session_context,
    set_task_context,
    set_thread_context,
    set_user_context,
)
from app.api.monitor import monitor
from app.core.config import settings
from app.governance.evidence_ledger import (
    finish_evidence_ledger,
    get_evidence_ledger,
    is_evidence_ledger_enabled,
    list_evidence_ledger,
    reset_evidence_ledger,
    start_evidence_ledger,
)
from app.governance.runtime_guard import build_runtime_middlewares
from app.memory.long_term_memory import (
    format_memories_for_prompt,
    is_long_term_memory_enabled,
    resolve_user_id,
    search_memories,
)
from app.routing import (
    format_plan_for_prompt,
    format_route_hint_for_prompt,
    generate_research_plan,
    is_explicit_planner_enabled,
    is_intent_routing_enabled,
    route_intent,
)
from app.services.cancellation import TaskCancelledError
from app.services.redis_service import is_cancel_requested

# 文件类工具由主智能体直接掌握，负责读取上传附件和生成最终交付文档
from app.tools.markdown_tools import generate_markdown
from app.tools.memory_tools import search_long_term_memory
from app.tools.pdf_tools import convert_md_to_pdf
from app.tools.upload_file_read_tool import read_file_content

logger = logging.getLogger(__name__)

# 瞬态运行时上下文：仅在单次 LLM 模型调用时由 RuntimeContextMiddleware 附加到请求副本，
# 既不写入 Postgres checkpointer 污染短期记忆，也不修改静态 system_prompt 从而保留 Prompt Cache。
_runtime_path_instruction_ctx: ContextVar[str] = ContextVar(
    "runtime_path_instruction",
    default="",
)
_runtime_memory_block_ctx: ContextVar[str] = ContextVar(
    "runtime_memory_block",
    default="",
)
_runtime_routing_block_ctx: ContextVar[str] = ContextVar(
    "runtime_routing_block",
    default="",
)


def set_runtime_context(
    *,
    path_instruction: str = "",
    memory_block: str = "",
    routing_block: str = "",
) -> tuple[Token[str], Token[str], Token[str]]:
    """设置单次运行期瞬态指令、长期记忆与路由规划上下文，并返回重置 token。"""
    return (
        _runtime_path_instruction_ctx.set(path_instruction),
        _runtime_memory_block_ctx.set(memory_block),
        _runtime_routing_block_ctx.set(routing_block),
    )


def reset_runtime_context(
    tokens: tuple[Token[str], Token[str]] | tuple[Token[str], Token[str], Token[str]],
) -> None:
    """重置单次运行期瞬态上下文，避免跨请求串台（向后兼容 2 元组与 3 元组）。"""
    if len(tokens) == 2:
        path_token, memory_token = tokens
        routing_token = None
    else:
        path_token, memory_token, routing_token = tokens
    _runtime_path_instruction_ctx.reset(path_token)
    _runtime_memory_block_ctx.reset(memory_token)
    if routing_token is not None:
        _runtime_routing_block_ctx.reset(routing_token)


def _inject_runtime_context(request: ModelRequest) -> ModelRequest:
    """将当前运行的长期记忆块、路由规划块与 path_instruction 瞬态附加到最新 HumanMessage 副本。"""
    memory_block = _runtime_memory_block_ctx.get().strip()
    routing_block = _runtime_routing_block_ctx.get().strip()
    path_instruction = _runtime_path_instruction_ctx.get().strip()
    blocks = [
        block for block in (memory_block, routing_block, path_instruction) if block
    ]
    if not blocks:
        return request

    injection = "\n\n".join(blocks)
    messages = list(request.messages)
    for idx in range(len(messages) - 1, -1, -1):
        msg = messages[idx]
        if isinstance(msg, HumanMessage):
            if isinstance(msg.content, str):
                updated_content: str | list[object] = (
                    f"{msg.content}\n\n{injection}" if msg.content else injection
                )
            elif isinstance(msg.content, list):
                updated_content = [
                    *msg.content,
                    {"type": "text", "text": f"\n\n{injection}"},
                ]
            else:
                base_text = _extract_text_content(msg.content)
                updated_content = (
                    f"{base_text}\n\n{injection}" if base_text else injection
                )
            messages[idx] = msg.model_copy(update={"content": updated_content})
            return request.override(messages=messages)
    return request


class RuntimeContextMiddleware(AgentMiddleware):
    """在单次发往模型的瞬态请求中注入工作路径指令与长期记忆参考的轻量中间件。"""

    def wrap_model_call(self, request: ModelRequest, handler):
        return handler(_inject_runtime_context(request))

    async def awrap_model_call(self, request: ModelRequest, handler):
        return await handler(_inject_runtime_context(request))


def create_main_agent(
    checkpointer,
    *,
    main_model=None,
    subagent_model=None,
    enable_db_semantics: bool | None = None,
    enable_runtime_guard: bool | None = None,
    enable_evidence_ledger: bool | None = None,
    enable_long_term_memory: bool | None = None,
):
    resolved_main = main_model or get_main_model()
    resolved_sub = (
        subagent_model
        if subagent_model is not None
        else (
            get_subagent_model()
            if resolve_subagent_model_name()
            else resolved_main
        )
    )
    subagents = [
        build_database_query_agent(
            model=resolved_sub,
            enable_db_semantics=enable_db_semantics,
            enable_runtime_guard=enable_runtime_guard,
        ),
        build_network_search_agent(
            model=resolved_sub,
            enable_runtime_guard=enable_runtime_guard,
        ),
        build_knowledge_base_agent(
            model=resolved_sub,
            enable_runtime_guard=enable_runtime_guard,
        ),
    ]
    tools = [generate_markdown, convert_md_to_pdf, read_file_content]
    use_evidence_ledger = (
        is_evidence_ledger_enabled()
        if enable_evidence_ledger is None
        else bool(enable_evidence_ledger)
    )
    if use_evidence_ledger:
        tools.append(list_evidence_ledger)

    use_long_term_memory = (
        is_long_term_memory_enabled()
        if enable_long_term_memory is None
        else bool(enable_long_term_memory)
    )
    if use_long_term_memory:
        tools.append(search_long_term_memory)

    middlewares = build_runtime_middlewares("main", enabled=enable_runtime_guard)
    middlewares.append(RuntimeContextMiddleware())
    return create_deep_agent(
        model=resolved_main,
        system_prompt=main_agent_content["system_prompt"],
        tools=tools,
        middleware=middlewares,
        checkpointer=checkpointer,
        subagents=subagents,
    )


# 记录原始工厂函数引用：当旧单元测试 monkeypatch 了 create_main_agent 时自动回退直连路径
_ORIGINAL_CREATE_MAIN_AGENT = create_main_agent


# 当前文件位于 app/agent/main_agent.py，parents[1] 即 app 目录
project_root_path = Path(__file__).parents[1].resolve()


def _extract_text_content(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return ""


def _extract_stream_chunk_answer(node_name: str, last_msg: object) -> str | None:
    """从 astream 节点消息中提取最终文本答复，兼容模型正常结束与运行治理中间件提前终止。"""
    if node_name == "model":
        tool_calls = getattr(last_msg, "tool_calls", None)
        if tool_calls:
            for tool_call in tool_calls:
                if tool_call["name"] == "task":
                    monitor.report_assistant(
                        tool_call["args"]["subagent_type"],
                        {"description": tool_call["args"]["description"]},
                    )
            return None
        text = _extract_text_content(getattr(last_msg, "content", None))
        return text if text.strip() else None

    # ModelCallLimitMiddleware(exit_behavior="end") 等中间件触顶终止时，
    # node_name 为 "ModelCallLimitMiddleware.before_model" 而非 "model"，需放宽捕获 AIMessage
    if isinstance(last_msg, AIMessage) and not getattr(last_msg, "tool_calls", None):
        text = _extract_text_content(getattr(last_msg, "content", None))
        return text if text.strip() else None

    return None


async def run_deep_agent(
    task_query: str,
    thread_id: str,
    task_id: str | None = None,
    user_id: str | None = None,
) -> str | None:
    """
    异步流式执行主智能体

    :param task_query: 用户提交的任务问题
    :param thread_id: 会话线程 ID（用于 Postgres checkpointer 记忆与上传目录）
    :param task_id: 单次运行任务 ID（用于输出目录、取消检查与事件持久化）；缺省回退 thread_id
    :param user_id: 长期记忆用户 ID；缺省走配置默认用户
    :return: 模型最终文本回答；若无文本回答则返回 None
    """
    effective_task_id = task_id or thread_id
    resolved_user_id = resolve_user_id(user_id)
    print(
        f"[MainAgent] 开始执行任务，thread_id={thread_id}, task_id={effective_task_id}, user_id={resolved_user_id}"
    )
    if is_cancel_requested(effective_task_id):
        raise TaskCancelledError(effective_task_id)

    # 每次运行使用独立输出目录，避免同一会话多轮产物互相覆盖
    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    session_dir = (
        project_root_path
        / "output"
        / f"session_{thread_id}_{effective_task_id[:8]}_{run_stamp}"
    )
    session_dir.mkdir(parents=True, exist_ok=True)

    # 前端和工具使用绝对路径；提示词里只给模型相对路径，降低模型误用系统绝对路径的概率
    session_dir_str = str(session_dir).replace("\\", "/")
    relative_session_dir_str = str(session_dir.relative_to(project_root_path)).replace(
        "\\", "/"
    )

    # 上传文件落在 updated/session_{thread_id}，执行前复制到本次 output 工作目录
    updated_dir_path = project_root_path / "updated" / f"session_{thread_id}"
    updated_info_prompt = ""
    uploaded_files: list[str] = []
    if updated_dir_path.exists():
        uploaded_files = [f.name for f in updated_dir_path.iterdir() if f.is_file()]
        if uploaded_files:
            for filename in uploaded_files:
                shutil.copy2(updated_dir_path / filename, session_dir / filename)

            updated_info_prompt = (
                "\n    [已上传文件] 已加载到工作目录:\n"
                + "\n".join([f"    - {f}" for f in uploaded_files])
                + "\n    请优先使用工具（read_file_content）读取并参考这些文件。"
            )

    # ContextVar 让深层工具与监控模块自动感知当前工作目录、会话 thread_id、任务 task_id 与 user_id
    session_dir_token = set_session_context(session_dir_str)
    thread_id_token = set_thread_context(thread_id)
    task_id_token = set_task_context(effective_task_id)
    user_id_token = set_user_context(resolved_user_id)
    _metrics_collector, metrics_token = start_task_metrics(
        effective_task_id, session_dir=session_dir
    )
    # 若外层已为同一 task_id 初始化了活跃证据账本则复用，避免重复重置丢失证据
    existing_ledger = get_evidence_ledger()
    owns_ledger = (
        existing_ledger is None or existing_ledger.task_id != effective_task_id
    )
    ledger_token = None
    if owns_ledger:
        _evidence_ledger, ledger_token = start_evidence_ledger(
            effective_task_id, session_dir=session_dir
        )
    elif existing_ledger.ledger_path is None:
        existing_ledger.set_session_dir(session_dir)

    # checkpointer 依赖 thread_id 区分会话记忆；同一 thread_id 多轮追问复用上下文
    config = {"configurable": {"thread_id": thread_id}}

    path_instruction = f"""
    【工作环境指令】
    工作目录: {relative_session_dir_str}
    {updated_info_prompt}

    规则：
    1. 仅当用户明确要求生成/保存文件时才调用文件生成工具；新生成文件必须保存到工作目录：'{relative_session_dir_str}/filename'
    2. 读取已上传的文件时，请直接将文件名（例如：'开篇.txt'）作为 filename 参数传入（read_file_content）读取工具，不要带上任何目录前缀。
    3. 使用相对路径，禁止使用绝对路径
    4. 若存在上传文件，请先分析内容
    """

    runtime_ctx_tokens: tuple[Token[str], Token[str], Token[str]] | None = None
    final_answer: str | None = None
    run_status = "success"
    run_error: str | None = None
    _stream_flush_chars = 24
    _stream_flush_interval = 0.06
    try:
        monitor.report_session_dir(session_dir_str)

        memory_block = ""
        if is_long_term_memory_enabled():
            try:
                recalled_memories = await asyncio.to_thread(
                    search_memories,
                    task_query,
                    user_id=resolved_user_id,
                )
                memory_block = format_memories_for_prompt(recalled_memories)
            except Exception as exc:
                logger.warning("跨会话长期记忆召回失败，已降级为空: %s", exc)
                memory_block = ""

        async with AsyncPostgresSaver.from_conn_string(
            settings.postgres_checkpoint_database_url
        ) as checkpointer:
            await checkpointer.setup()

            from app.agent.workflow import (
                is_workflow_graph_enabled,
                run_research_workflow,
            )

            use_workflow_graph = (
                is_workflow_graph_enabled()
                and isinstance(checkpointer, BaseCheckpointSaver)
                and create_main_agent is _ORIGINAL_CREATE_MAIN_AGENT
            )

            if use_workflow_graph:
                workflow_result = await run_research_workflow(
                    query=task_query,
                    thread_id=thread_id,
                    task_id=effective_task_id,
                    user_id=resolved_user_id,
                    checkpointer=checkpointer,
                    has_uploaded_files=bool(uploaded_files),
                    uploaded_files=uploaded_files,
                    memory_block=memory_block,
                    path_instruction=path_instruction,
                )
                final_answer = (
                    workflow_result if isinstance(workflow_result, str) else None
                )
            else:
                routing_parts: list[str] = []
                if is_intent_routing_enabled():
                    decision = None
                    try:
                        decision = await asyncio.to_thread(
                            route_intent,
                            task_query,
                            has_uploaded_files=bool(uploaded_files),
                        )
                    except Exception as exc:
                        logger.warning("前置意图路由失败，已降级跳过: %s", exc)

                    if decision is not None:
                        try:
                            monitor.report_intent_routed(decision.to_event_payload())
                        except TaskCancelledError:
                            raise
                        except Exception as exc:
                            logger.warning("上报意图路由事件失败，已降级继续: %s", exc)

                        route_hint = format_route_hint_for_prompt(decision)
                        if route_hint:
                            routing_parts.append(route_hint)

                        if (
                            decision.intent == "deep_research"
                            and is_explicit_planner_enabled()
                        ):
                            plan = None
                            try:
                                plan = await asyncio.to_thread(
                                    generate_research_plan,
                                    task_query,
                                    route=decision,
                                    has_uploaded_files=bool(uploaded_files),
                                    uploaded_files=uploaded_files,
                                    memory_block=memory_block,
                                )
                            except Exception as exc:
                                logger.warning("显式研搜规划失败，已降级跳过: %s", exc)

                            if plan is not None:
                                try:
                                    monitor.report_plan_generated(
                                        plan.to_event_payload()
                                    )
                                except TaskCancelledError:
                                    raise
                                except Exception as exc:
                                    logger.warning(
                                        "上报研搜规划事件失败，已降级继续: %s", exc
                                    )

                                plan_prompt = format_plan_for_prompt(plan)
                                if plan_prompt:
                                    routing_parts.append(plan_prompt)

                routing_block = "\n\n".join(routing_parts)
                runtime_ctx_tokens = set_runtime_context(
                    path_instruction=path_instruction,
                    memory_block=memory_block,
                    routing_block=routing_block,
                )
                main_agent = create_main_agent(checkpointer)

                # 仅把纯净的用户提问写入短期记忆 checkpoint；path_instruction、memory_block 与 routing_block
                # 由 RuntimeContextMiddleware 在模型调用时瞬态附加，不污染持久化历史也不破坏 Prompt Cache。
                stream_input = {
                    "messages": [
                        {"role": "user", "content": task_query}
                    ]
                }
                astream_kwargs: dict[str, object] = {"config": config}
                try:
                    sig = inspect.signature(main_agent.astream)
                    if "stream_mode" in sig.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD
                        for p in sig.parameters.values()
                    ):
                        astream_kwargs["stream_mode"] = ["updates", "messages"]
                except (TypeError, ValueError):
                    astream_kwargs["stream_mode"] = ["updates", "messages"]

                stream_buf: list[str] = []
                stream_buf_len = 0
                last_flush_ts = time.monotonic()
                has_streamed_in_turn = False

                def _flush_stream_buffer() -> None:
                    nonlocal stream_buf_len, last_flush_ts, has_streamed_in_turn
                    if not stream_buf:
                        return
                    monitor.report_answer_delta("".join(stream_buf))
                    stream_buf.clear()
                    stream_buf_len = 0
                    last_flush_ts = time.monotonic()
                    has_streamed_in_turn = True

                async for raw_item in main_agent.astream(
                    stream_input, **astream_kwargs
                ):
                    if is_cancel_requested(effective_task_id):
                        raise TaskCancelledError(effective_task_id)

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
                            metadata.get("langgraph_node")
                            if isinstance(metadata, dict)
                            else None
                        )
                        if node_name != "model" or not isinstance(
                            msg_chunk, AIMessageChunk
                        ):
                            continue
                        # 工具调用轮次不推送正文流，若之前预吐过过渡句则交由 updates 分支清空
                        if getattr(msg_chunk, "tool_call_chunks", None) or getattr(
                            msg_chunk, "tool_calls", None
                        ):
                            stream_buf.clear()
                            stream_buf_len = 0
                            continue
                        delta = _extract_text_content(
                            getattr(msg_chunk, "content", None)
                        )
                        if not delta:
                            continue
                        stream_buf.append(delta)
                        stream_buf_len += len(delta)
                        if (
                            stream_buf_len >= _stream_flush_chars
                            or (time.monotonic() - last_flush_ts)
                            >= _stream_flush_interval
                        ):
                            _flush_stream_buffer()
                        continue

                    if not isinstance(payload, dict):
                        continue
                    for node_name, state in payload.items():
                        if not state or "messages" not in state:
                            continue
                        messages = state["messages"]
                        if messages and isinstance(messages, list):
                            last_msg = messages[-1]
                            if node_name == "model" and getattr(
                                last_msg, "tool_calls", None
                            ):
                                stream_buf.clear()
                                stream_buf_len = 0
                                if has_streamed_in_turn:
                                    monitor.report_answer_reset()
                                    has_streamed_in_turn = False
                            extracted = _extract_stream_chunk_answer(
                                node_name, last_msg
                            )
                            if extracted is not None:
                                _flush_stream_buffer()
                                final_answer = extracted
                                has_streamed_in_turn = False

                _flush_stream_buffer()

        if is_cancel_requested(effective_task_id):
            raise TaskCancelledError(effective_task_id)

        if final_answer and final_answer.strip():
            print(f"主智能体执行完成，最终结果：{final_answer[:100]}")
            result_path = session_dir / "result.md"
            result_path.write_text(final_answer, encoding="utf-8")
            monitor.report_file_generated(str(result_path).replace("\\", "/"))

        return final_answer
    except asyncio.CancelledError:
        run_status = "cancelled"
        raise
    except TaskCancelledError:
        run_status = "cancelled"
        raise
    except Exception as exc:
        run_status = "failed"
        run_error = str(exc)
        raise
    finally:
        if owns_ledger:
            finish_evidence_ledger(effective_task_id)
            if ledger_token is not None:
                reset_evidence_ledger(ledger_token)
        finish_task_metrics(effective_task_id, status=run_status, error=run_error)
        reset_task_metrics(metrics_token)
        if runtime_ctx_tokens is not None:
            reset_runtime_context(runtime_ctx_tokens)
        reset_session_context(
            session_dir_token,
            thread_id_token,
            task_id_token,
            user_id_token,
        )


if __name__ == "__main__":
    asyncio.run(
        run_deep_agent("从网络查询机器人信息，并生成Markdown文件", "test_session_001")
    )
