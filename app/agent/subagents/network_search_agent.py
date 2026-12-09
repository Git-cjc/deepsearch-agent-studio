"""
网络搜索子智能体配置模块

使用 langchain.agents.create_agent 预编译为轻量 CompiledSubAgent，
仅挂载 internet_search 工具与运行治理中间件，剥离 deepagents 默认注入的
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
from app.tools.tavily_tool import internet_search


def build_network_search_agent(
    *,
    model: Any = None,
    enable_runtime_guard: bool | None = None,
) -> dict[str, Any]:
    """按模型分级与运行治理策略动态组装轻量网络搜索 CompiledSubAgent。"""
    cfg = sub_agents_content["tavily"]
    system_prompt = cfg["system_prompt"]
    tools: list[Any] = [internet_search]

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
        name=cfg["name"],
    )

    agent_spec: dict[str, Any] = {
        "name": cfg["name"],
        "description": cfg["description"],
        "runnable": runnable,
        "system_prompt": system_prompt,
        "tools": tools,
        "model": resolved_model,
    }
    if middlewares:
        agent_spec["middleware"] = middlewares
    return agent_spec


network_search_agent = build_network_search_agent()
