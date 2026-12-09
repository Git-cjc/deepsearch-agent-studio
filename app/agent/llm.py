"""
大模型初始化与分级路由模块

支持主 Agent 强模型（LLM_MODEL）与子 Agent 轻量快模型（SUBAGENT_LLM_MODEL）分级路由，
统一挂载按 task_id 隔离的 TokenCostLogger 及可选 Langfuse Hook，并为 DashScope / Qwen
端点提供显式 Prompt Caching（cache_control: ephemeral）以激活 qwen-flash / qwen-plus 缓存复用。
"""

from __future__ import annotations

import os
from typing import Any

from dotenv import find_dotenv, load_dotenv
from langchain_core.language_models import LanguageModelInput
from langchain_openai import ChatOpenAI

from app.agent.cost_monitor import (
    TokenCostLogger,
    build_optional_langfuse_callbacks,
    is_langfuse_enabled,
)

# find_dotenv 会从当前目录向上查找 .env，适合脚本和 Web 服务从不同入口启动的场景
load_dotenv(find_dotenv())

_FALSE_VALUES = {"0", "false", "no", "off"}
_EPHEMERAL_CACHE_CONTROL = {"type": "ephemeral"}


def is_dashscope_prompt_cache_enabled() -> bool:
    """是否对 DashScope / Qwen 端点注入显式 cache_control（默认开启）。"""
    return (
        os.getenv("ENABLE_DASHSCOPE_PROMPT_CACHE", "true").strip().lower()
        not in _FALSE_VALUES
    )


def is_dashscope_target(model_name: str, base_url: str | None) -> bool:
    """判断目标模型/端点是否为支持显式 ephemeral cache_control 的 DashScope Qwen 服务。"""
    url = (base_url or "").strip().lower()
    name = (model_name or "").strip().lower()
    return "dashscope" in url or name.startswith("qwen")


def _strip_cache_control(message: dict[str, Any]) -> dict[str, Any]:
    """浅拷贝消息并清除历史块上可能残留的 cache_control，避免超出服务端断点上限。"""
    cloned = dict(message)
    content = cloned.get("content")
    if isinstance(content, list):
        new_blocks: list[Any] = []
        for block in content:
            if isinstance(block, dict):
                block_copy = dict(block)
                block_copy.pop("cache_control", None)
                new_blocks.append(block_copy)
            else:
                new_blocks.append(block)
        cloned["content"] = new_blocks
    return cloned


def _mark_message_ephemeral(message: dict[str, Any]) -> bool:
    """在单条消息上附加 DashScope ephemeral 缓存断点。

    注意：DashScope 服务端对包含多个独立 text block 的消息（如 deepagents 拼接的多段
    SystemMessage）会忽略显式缓存并关闭隐式缓存；因此当 content 全部为 text block 时，
    先合并为单个 text block 再附加 cache_control。
    """
    content = message.get("content")
    if isinstance(content, str):
        if not content.strip():
            return False
        message["content"] = [
            {
                "type": "text",
                "text": content,
                "cache_control": dict(_EPHEMERAL_CACHE_CONTROL),
            }
        ]
        return True

    if isinstance(content, list) and content:
        if all(isinstance(block, dict) and block.get("type") == "text" for block in content):
            text_parts = [
                str(block.get("text") or "")
                for block in content
                if str(block.get("text") or "").strip()
            ]
            if not text_parts:
                return False
            merged_text = "\n\n".join(text_parts)
            message["content"] = [
                {
                    "type": "text",
                    "text": merged_text,
                    "cache_control": dict(_EPHEMERAL_CACHE_CONTROL),
                }
            ]
            return True

        for idx in range(len(content) - 1, -1, -1):
            block = content[idx]
            if (
                isinstance(block, dict)
                and block.get("type") == "text"
                and str(block.get("text") or "").strip()
            ):
                block_copy = dict(block)
                block_copy["cache_control"] = dict(_EPHEMERAL_CACHE_CONTROL)
                content[idx] = block_copy
                return True
    return False


def apply_dashscope_cache_control(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    为发往 DashScope 的 OpenAI 兼容 messages 列表注入显式 Prompt Cache 断点（最多 2 个）：
    1. 首个非空 system 消息（静态系统提示词，跨轮次及 5 分钟内跨请求复用；不足 1024 tokens 时服务端自动跳过，零写入开销）；
    2. 多轮对话（消息数 >= 3）时最新一条非空 tool / user 消息（在多轮工具调用场景缓存累积工具上下文，绕过 langchain_openai 剥离 ToolMessage.cache_control 的限制）。
    """
    if not messages:
        return messages

    cloned_messages = [_strip_cache_control(msg) for msg in messages]

    system_idx: int | None = None
    for idx, msg in enumerate(cloned_messages):
        if msg.get("role") == "system":
            if _mark_message_ephemeral(msg):
                system_idx = idx
            break

    if len(cloned_messages) >= 3:
        for idx in range(len(cloned_messages) - 1, -1, -1):
            if idx == system_idx:
                continue
            if cloned_messages[idx].get("role") in ("tool", "user"):
                if _mark_message_ephemeral(cloned_messages[idx]):
                    break

    return cloned_messages


class DashScopeChatOpenAI(ChatOpenAI):
    """兼容 DashScope 显式 Prompt Caching 的 ChatOpenAI 子类，不修改上游 state 消息结构。"""

    enable_prompt_cache: bool = True

    def _get_request_payload(
        self,
        input_: LanguageModelInput,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        if self.enable_prompt_cache and is_dashscope_prompt_cache_enabled():
            msgs = payload.get("messages")
            if isinstance(msgs, list) and msgs:
                payload["messages"] = apply_dashscope_cache_control(msgs)
        return payload


def resolve_main_model_name() -> str:
    """解析主智能体模型名。"""
    return (
        os.getenv("LLM_MODEL")
        or os.getenv("LLM_QWEN_MAX")
        or os.getenv("LLM_DEEPSEEK_V4")
        or "qwen-max"
    ).strip()


def resolve_subagent_model_name() -> str | None:
    """解析子智能体轻量模型名；未配置时返回 None（沿用主模型）。"""
    raw = os.getenv("SUBAGENT_LLM_MODEL", "").strip()
    return raw or None


def create_llm(
    target_model_name: str,
    *,
    role: str = "main",
    api_key: str | None = None,
    base_url: str | None = None,
    **extra_kwargs: Any,
) -> ChatOpenAI:
    """按角色创建带成本归因回调与 DashScope 显式缓存支持的 ChatOpenAI 实例。"""
    resolved_api_key = (
        api_key
        if api_key is not None
        else (
            os.getenv("SUBAGENT_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")
            if role == "subagent"
            else os.getenv("OPENAI_API_KEY")
        )
    )
    resolved_base_url = (
        base_url
        if base_url is not None
        else (
            os.getenv("SUBAGENT_OPENAI_BASE_URL") or os.getenv("OPENAI_BASE_URL")
            if role == "subagent"
            else os.getenv("OPENAI_BASE_URL")
        )
    )
    callbacks: list[Any] = [
        TokenCostLogger(target_model_name, role=role),
        *build_optional_langfuse_callbacks(),
    ]
    use_dashscope_cache = is_dashscope_prompt_cache_enabled() and is_dashscope_target(
        target_model_name, resolved_base_url
    )
    llm_cls: type[ChatOpenAI] = DashScopeChatOpenAI if use_dashscope_cache else ChatOpenAI
    return llm_cls(
        model=target_model_name,
        api_key=resolved_api_key,
        base_url=resolved_base_url,
        streaming=extra_kwargs.pop("streaming", True),
        stream_usage=extra_kwargs.pop("stream_usage", True),
        callbacks=callbacks,
        **extra_kwargs,
    )


def get_main_model() -> ChatOpenAI:
    """按当前环境变量获取主智能体模型实例。"""
    current_name = resolve_main_model_name()
    if current_name == model_name and not is_langfuse_enabled():
        return model
    return create_llm(current_name, role="main")


def get_subagent_model() -> ChatOpenAI:
    """按当前环境变量获取子智能体模型实例；未配置 SUBAGENT_LLM_MODEL 且无独立子端点时复用主模型。"""
    sub_name = resolve_subagent_model_name()
    has_sub_endpoint = bool(
        os.getenv("SUBAGENT_OPENAI_BASE_URL", "").strip()
        or os.getenv("SUBAGENT_OPENAI_API_KEY", "").strip()
    )
    main_name = resolve_main_model_name()
    if not sub_name and not has_sub_endpoint:
        return get_main_model()
    target_name = sub_name or main_name
    if target_name == main_name and not has_sub_endpoint:
        return get_main_model()
    return create_llm(target_name, role="subagent")


# 显式使用 Chat Completions 兼容接口，避免 OpenAI 兼容服务被 DeepAgents 默认路由到
# 部分厂商不支持的 Responses API。
model_name = resolve_main_model_name()
model = create_llm(model_name, role="main")

subagent_model_name = resolve_subagent_model_name() or model_name
subagent_model = (
    create_llm(subagent_model_name, role="subagent")
    if subagent_model_name != model_name
    else model
)
