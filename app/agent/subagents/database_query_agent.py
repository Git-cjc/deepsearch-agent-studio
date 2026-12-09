"""
数据库查询子智能体配置模块

使用 langchain.agents.create_agent 预编译为轻量 CompiledSubAgent，
仅挂载业务数据库工具与运行治理中间件，剥离 deepagents 默认注入的
文件系统/待办等 ~3.5k tokens 冗余提示词与内置工具；同时支持通过
ENABLE_DB_SEMANTICS 控制语义层工具开关及 SUBAGENT_LLM_MODEL 轻量模型路由。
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
from app.tools.db_tools import (
    execute_sql_query,
    get_schema_semantics,
    get_table_data,
    is_db_semantics_enabled,
    list_sql_tables,
)


def build_database_query_agent(
    *,
    model: Any = None,
    enable_db_semantics: bool | None = None,
    enable_runtime_guard: bool | None = None,
) -> dict[str, Any]:
    """按当前语义层开关、运行治理与模型分级策略动态组装轻量 CompiledSubAgent。"""
    use_semantics = (
        is_db_semantics_enabled()
        if enable_db_semantics is None
        else bool(enable_db_semantics)
    )
    db_cfg = sub_agents_content["db"]
    system_prompt = db_cfg["system_prompt"]
    tools: list[Any] = [list_sql_tables, get_table_data, execute_sql_query]

    if use_semantics:
        addon = db_cfg.get("semantics_prompt_addon", "")
        if addon:
            system_prompt = system_prompt.rstrip() + "\n" + addon.lstrip("\n")
        tools = [get_schema_semantics, *tools]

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
        name=db_cfg["name"],
    )

    agent_spec: dict[str, Any] = {
        "name": db_cfg["name"],
        "description": db_cfg["description"],
        "runnable": runnable,
        # 保留只读元信息字段，兼容既有消融单测与上层配置检视
        "system_prompt": system_prompt,
        "tools": tools,
        "model": resolved_model,
    }
    if middlewares:
        agent_spec["middleware"] = middlewares
    return agent_spec


# 默认导出的子智能体配置（保持向后兼容）
database_query_agent = build_database_query_agent()
