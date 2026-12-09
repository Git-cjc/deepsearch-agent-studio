"""
请求上下文管理模块

负责在异步请求链路中保存当前任务的 session_dir、thread_id（会话记忆/WS 路由）
和 task_id（单次任务事件落库/取消标记/进度更新），供深层工具与监控模块读取。
"""

from contextvars import ContextVar, Token
from typing import Optional

# ContextVar 是协程级上下文变量，适合 FastAPI / 异步 Agent 执行链路，
# 避免多个并发任务共享全局变量导致目录、会话或任务 ID 串台。
_session_dir_ctx: ContextVar[Optional[str]] = ContextVar(
    "session_dir",
    default=None,
)
_thread_id_ctx: ContextVar[Optional[str]] = ContextVar(
    "thread_id",
    default=None,
)
_task_id_ctx: ContextVar[Optional[str]] = ContextVar(
    "task_id",
    default=None,
)
_user_id_ctx: ContextVar[Optional[str]] = ContextVar(
    "user_id",
    default=None,
)


def set_session_context(path: str) -> Token[Optional[str]]:
    """
    设置当前请求链路的会话工作目录

    :param path: 当前任务的工作目录
    :return: reset 时需要使用的上下文 token
    """
    return _session_dir_ctx.set(path)


def get_session_context() -> Optional[str]:
    """
    获取当前请求链路的会话工作目录

    :return: 当前任务工作目录；未设置时返回 None
    """
    return _session_dir_ctx.get()


def set_thread_context(thread_id: str) -> Token[Optional[str]]:
    """
    设置当前请求链路的会话 thread_id（用于会话记忆与 WS 路由）

    :param thread_id: 会话线程 ID
    :return: reset 时需要使用的上下文 token
    """
    return _thread_id_ctx.set(thread_id)


def get_thread_context() -> Optional[str]:
    """
    获取当前请求链路的会话 thread_id

    :return: 当前会话 ID；未设置时返回 None
    """
    return _thread_id_ctx.get()


def set_task_context(task_id: str) -> Token[Optional[str]]:
    """
    设置当前请求链路的单次运行 task_id（用于事件落库、取消检查与进度更新）

    :param task_id: 单次任务 ID
    :return: reset 时需要使用的上下文 token
    """
    return _task_id_ctx.set(task_id)


def get_task_context() -> Optional[str]:
    """
    获取当前请求链路的单次运行 task_id

    :return: 当前任务 ID；未设置时返回 None
    """
    return _task_id_ctx.get()


def set_user_context(user_id: str) -> Token[Optional[str]]:
    """
    设置当前请求链路的长期记忆用户 ID（用于跨会话记忆隔离与召回）

    :param user_id: 用户 ID
    :return: reset 时需要使用的上下文 token
    """
    return _user_id_ctx.set(user_id)


def get_user_context() -> Optional[str]:
    """
    获取当前请求链路的长期记忆用户 ID

    :return: 当前用户 ID；未设置时返回 None
    """
    return _user_id_ctx.get()


def reset_session_context(
    session_token: Token[Optional[str]],
    thread_token: Optional[Token[Optional[str]]] = None,
    task_token: Optional[Token[Optional[str]]] = None,
    user_token: Optional[Token[Optional[str]]] = None,
) -> None:
    """
    恢复请求上下文，避免本次任务信息残留到后续请求

    :param session_token: set_session_context 返回的 token
    :param thread_token: set_thread_context 返回的 token
    :param task_token: set_task_context 返回的 token
    :param user_token: set_user_context 返回的 token
    """
    _session_dir_ctx.reset(session_token)
    if thread_token is not None:
        _thread_id_ctx.reset(thread_token)
    if task_token is not None:
        _task_id_ctx.reset(task_token)
    if user_token is not None:
        _user_id_ctx.reset(user_token)
