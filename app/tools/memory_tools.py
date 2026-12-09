"""跨会话长期记忆检索工具模块。"""

from __future__ import annotations

from langchain_core.tools import tool

import app.api.context as context_module
from app.api.monitor import monitor
from app.memory.long_term_memory import (
    format_memories_for_prompt,
    is_long_term_memory_enabled,
    resolve_user_id,
    search_memories,
)


def _current_user_id() -> str | None:
    getter = getattr(context_module, "get_user_context", None)
    if callable(getter):
        return getter()
    return None


@tool
def search_long_term_memory(query: str, limit: int = 5) -> str:
    """
    主动检索当前用户的跨会话长期记忆（研究偏好、输出格式习惯、关注目标及历史确认结论）。

    注意：长期记忆仅作跨会话偏好与背景参考；若与实时数据库、知识库或网络检索结果冲突，
    必须以本次最新工具证据为准。
    :param query: 需要回忆的偏好、主题或关键词
    :param limit: 返回的最相关记忆条数，默认 5
    :return: 格式化后的长期记忆参考文本；未命中或未启用时返回明确提示
    """
    monitor.report_tool(
        tool_name="长期记忆检索工具：search_long_term_memory",
        args={"query": query, "limit": limit},
    )

    try:
        if not is_long_term_memory_enabled():
            out = "当前未启用跨会话长期记忆功能，请直接依赖当前会话上下文与实时工具检索结果。"
            monitor.report_tool_result(
                "长期记忆检索工具：search_long_term_memory",
                output_summary=out,
            )
            return out

        cleaned_query = (query or "").strip()
        if not cleaned_query:
            out = "检索关键词不能为空，请提供明确的偏好或研究主题关键词。"
            monitor.report_tool_result(
                "长期记忆检索工具：search_long_term_memory",
                output_summary=out,
            )
            return out

        user_id = _current_user_id()
        safe_limit = max(1, min(int(limit), 20))
        memories = search_memories(
            cleaned_query,
            user_id=user_id,
            limit=safe_limit,
        )
        if not memories:
            resolved_uid = resolve_user_id(user_id)
            out = f"未检索到与 '{cleaned_query}' 相关的长期记忆（user_id={resolved_uid}）。"
            monitor.report_tool_result(
                "长期记忆检索工具：search_long_term_memory",
                output_summary=out,
            )
            return out

        out = format_memories_for_prompt(memories)
        monitor.report_tool_result(
            "长期记忆检索工具：search_long_term_memory",
            output_summary=out,
        )
        return out
    except Exception as exc:
        err = f"长期记忆检索失败：{exc}"
        monitor.report_tool_result(
            "长期记忆检索工具：search_long_term_memory",
            output_summary=err,
            error=err,
        )
        return err
