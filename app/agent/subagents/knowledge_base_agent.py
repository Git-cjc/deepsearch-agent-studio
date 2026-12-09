"""
本地知识库子智能体配置模块

使用 langchain.agents.create_agent 预编译为轻量 CompiledSubAgent，
仅挂载本地混合 RAG 检索工具与运行治理中间件，剥离 deepagents 默认注入的
文件系统/待办等 ~3.5k tokens 冗余提示词与内置工具。
"""

from __future__ import annotations

from typing import Any

from langchain.agents import create_agent

from app.agent.llm import (
    get_main_model,
    get_subagent_model,
    resolve_subagent_model_name,
)
from app.agent.prompts import sub_agents_content
from app.governance.runtime_guard import build_runtime_middlewares
from app.rag.store import get_knowledge_base
from app.tools.knowledge_base_tools import list_knowledge_bases, search_knowledge_base

_DEFAULT_STATIC_KB_NAMES: frozenset[str] = frozenset({"AI与Agent", "后端与计算机基础"})


def _resolve_kb_system_prompt(base_prompt: str) -> str:
    """若本地索引存在除默认 2 个专题之外的新增自定义专题，动态追加至提示词尾部；
    无新增时保持原静态文本一字不变，100% 保留 Prompt Cache 命中率。
    """
    try:
        info = get_knowledge_base().list_collections()
        collections = info.get("collections") or []
    except Exception:
        return base_prompt

    custom_collections = sorted(
        (
            col
            for col in collections
            if isinstance(col, dict)
            and col.get("kb_name")
            and str(col["kb_name"]) not in _DEFAULT_STATIC_KB_NAMES
            and int(col.get("doc_count", 0) or 0) > 0
        ),
        key=lambda item: str(item["kb_name"]),
    )
    if not custom_collections:
        return base_prompt

    extra_lines = [
        "",
        "当前额外可用的自定义知识库专题（同样可直接传入 `search_knowledge_base` 的 `kb_name` 参数）：",
    ]
    for col in custom_collections:
        name = str(col["kb_name"]).strip()
        desc = str(col.get("description") or "").strip() or f"{name} 自定义技术知识库"
        doc_count = int(col.get("doc_count", 0) or 0)
        extra_lines.append(f" - `{name}`：{desc}（{doc_count} 篇文档）")
    return base_prompt.rstrip() + "\n" + "\n".join(extra_lines) + "\n"


def build_knowledge_base_agent(
    *,
    model: Any = None,
    enable_runtime_guard: bool | None = None,
) -> dict[str, Any]:
    """按模型分级与运行治理策略动态组装轻量本地知识库 CompiledSubAgent。"""
    kb_cfg = sub_agents_content["knowledge_base"]
    system_prompt = _resolve_kb_system_prompt(kb_cfg["system_prompt"])
    tools: list[Any] = [list_knowledge_bases, search_knowledge_base]

    resolved_model = (
        model
        if model is not None
        else (
            get_subagent_model()
            if resolve_subagent_model_name()
            else get_main_model()
        )
    )
    middlewares = build_runtime_middlewares("subagent", enabled=enable_runtime_guard)
    runnable = create_agent(
        model=resolved_model,
        tools=tools,
        system_prompt=system_prompt,
        middleware=middlewares,
        name=kb_cfg["name"],
    )

    agent_spec: dict[str, Any] = {
        "name": kb_cfg["name"],
        "description": kb_cfg["description"],
        "runnable": runnable,
        "system_prompt": system_prompt,
        "tools": tools,
        "model": resolved_model,
    }
    if middlewares:
        agent_spec["middleware"] = middlewares
    return agent_spec


knowledge_base_agent = build_knowledge_base_agent()
