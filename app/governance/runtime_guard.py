"""运行治理模块：模型/工具调用上限中间件、工具超时与指数退避重试、大结果受控截断。"""

from __future__ import annotations

import contextvars
import logging
import os
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import dataclass
from typing import Literal, TypeVar

from langchain.agents.middleware import (
    AgentMiddleware,
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
)

logger = logging.getLogger("app.governance.runtime_guard")


def _active_logger() -> logging.Logger:
    """获取活跃 logger，防止外部 logging.config.fileConfig(disable_existing_loggers=True) 静默禁用。"""
    if logger.disabled:
        logger.disabled = False
    return logger

T = TypeVar("T")
AgentRole = Literal["main", "subagent"]

DEFAULT_MAIN_MAX_MODEL_CALLS = 20
DEFAULT_SUBAGENT_MAX_MODEL_CALLS = 10
DEFAULT_MAIN_MAX_TOOL_CALLS = 25
DEFAULT_SUBAGENT_MAX_TOOL_CALLS = 12

DEFAULT_TOOL_TIMEOUT_SECONDS = 25.0
DEFAULT_TOOL_MAX_RETRIES = 2
DEFAULT_TOOL_RETRY_BASE_DELAY = 0.5

DEFAULT_FILE_READ_MAX_CHARS = 12000
DEFAULT_TAVILY_MAX_RESULT_CHARS = 8000

DEFAULT_RETRY_EXCEPTIONS: tuple[type[BaseException], ...] = (
    TimeoutError,
    ConnectionError,
    OSError,
)

_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"0", "false", "no", "off"}


@dataclass(frozen=True)
class RuntimeGuardLimits:
    """运行治理生效配置快照。"""

    role: AgentRole
    enabled: bool
    max_model_calls: int
    max_tool_calls: int


class ToolTimeoutError(TimeoutError):
    """单次工具调用超时异常。"""

    def __init__(
        self,
        tool_name: str,
        timeout_seconds: float,
        *,
        attempt: int = 1,
        total_attempts: int = 1,
    ) -> None:
        self.tool_name = tool_name
        self.timeout_seconds = timeout_seconds
        self.attempt = attempt
        self.total_attempts = total_attempts
        super().__init__(
            f"工具 '{tool_name}' 执行超时（超过 {timeout_seconds:g}s，"
            f"第 {attempt}/{total_attempts} 次尝试）"
        )


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    normalized = raw.strip().lower()
    if normalized in _TRUE_VALUES:
        return True
    if normalized in _FALSE_VALUES:
        return False
    logger.warning("环境变量 %s=%r 非法，回退默认值 %s", name, raw, default)
    return default


def _parse_int_env(name: str, default: int, *, minimum: int = 0) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        logger.warning("环境变量 %s=%r 不是合法整数，回退默认值 %d", name, raw, default)
        return default
    if value < minimum:
        logger.warning(
            "环境变量 %s=%d 小于最小值 %d，回退默认值 %d",
            name,
            value,
            minimum,
            default,
        )
        return default
    return value


def _parse_float_env(name: str, default: float, *, minimum: float = 0.0) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError:
        logger.warning(
            "环境变量 %s=%r 不是合法浮点数，回退默认值 %s", name, raw, default
        )
        return default
    if value < minimum:
        logger.warning(
            "环境变量 %s=%s 小于最小值 %s，回退默认值 %s",
            name,
            value,
            minimum,
            default,
        )
        return default
    return value


def is_runtime_guard_enabled() -> bool:
    """检查运行治理总开关（ENABLE_RUNTIME_GUARD，默认 true）。"""
    return _parse_bool_env("ENABLE_RUNTIME_GUARD", True)


def get_tool_timeout_seconds() -> float:
    """获取单次工具超时时间（秒），读取 TOOL_TIMEOUT_SECONDS（默认 25）。"""
    return _parse_float_env(
        "TOOL_TIMEOUT_SECONDS", DEFAULT_TOOL_TIMEOUT_SECONDS, minimum=0.01
    )


def get_tool_max_retries() -> int:
    """获取工具失败最大重试次数，读取 TOOL_MAX_RETRIES（默认 2）。"""
    return _parse_int_env("TOOL_MAX_RETRIES", DEFAULT_TOOL_MAX_RETRIES, minimum=0)


def get_file_read_max_chars() -> int:
    """获取上传文件单次读取最大字符数，读取 FILE_READ_MAX_CHARS（默认 12000）。"""
    return _parse_int_env(
        "FILE_READ_MAX_CHARS", DEFAULT_FILE_READ_MAX_CHARS, minimum=100
    )


def get_tavily_max_result_chars() -> int:
    """获取 Tavily 搜索返回最大字符数，读取 TAVILY_MAX_RESULT_CHARS（默认 8000）。"""
    return _parse_int_env(
        "TAVILY_MAX_RESULT_CHARS", DEFAULT_TAVILY_MAX_RESULT_CHARS, minimum=200
    )


def get_runtime_guard_limits(role: AgentRole = "main") -> RuntimeGuardLimits:
    """解析主/子 Agent 的运行治理上限配置。"""
    if role == "main":
        max_model_calls = _parse_int_env(
            "MAIN_MAX_MODEL_CALLS", DEFAULT_MAIN_MAX_MODEL_CALLS, minimum=1
        )
        max_tool_calls = _parse_int_env(
            "MAIN_MAX_TOOL_CALLS", DEFAULT_MAIN_MAX_TOOL_CALLS, minimum=1
        )
    elif role == "subagent":
        max_model_calls = _parse_int_env(
            "SUBAGENT_MAX_MODEL_CALLS", DEFAULT_SUBAGENT_MAX_MODEL_CALLS, minimum=1
        )
        max_tool_calls = _parse_int_env(
            "SUBAGENT_MAX_TOOL_CALLS", DEFAULT_SUBAGENT_MAX_TOOL_CALLS, minimum=1
        )
    else:
        raise ValueError(f"不支持的 Agent 角色: {role!r}，仅支持 'main' 或 'subagent'")

    return RuntimeGuardLimits(
        role=role,
        enabled=is_runtime_guard_enabled(),
        max_model_calls=max_model_calls,
        max_tool_calls=max_tool_calls,
    )


def build_runtime_middlewares(
    role: AgentRole = "main",
    *,
    enabled: bool | None = None,
    max_model_calls: int | None = None,
    max_tool_calls: int | None = None,
    model_exit_behavior: Literal["end", "error"] = "end",
    tool_exit_behavior: Literal["continue", "end", "error"] = "continue",
) -> list[AgentMiddleware]:
    """
    构建适用于 deepagents / langchain create_agent 的运行治理中间件列表。

    - ModelCallLimitMiddleware：按单次 run 限制模型调用次数，默认 exit_behavior='end'，
      达到上限时优雅终止并返回可控提示，避免死循环与预算失控。
    - ToolCallLimitMiddleware：按单次 run 限制工具调用次数，默认 exit_behavior='continue'，
      达到上限时拦截后续工具调用并交还模型收敛最终答复。

    :param role: Agent 角色，可选 'main' 或 'subagent'
    :param enabled: 可选显式开关，缺省读取 ENABLE_RUNTIME_GUARD（默认 true）
    :param max_model_calls: 可选覆写模型调用上限
    :param max_tool_calls: 可选覆写工具调用上限
    :param model_exit_behavior: 模型超限行为（'end' | 'error'）
    :param tool_exit_behavior: 工具超限行为（'continue' | 'end' | 'error'）
    :return: 中间件实例列表；当治理关闭时返回空列表
    """
    limits = get_runtime_guard_limits(role)
    effective_enabled = limits.enabled if enabled is None else enabled
    if not effective_enabled:
        return []

    resolved_model_limit = (
        limits.max_model_calls if max_model_calls is None else max_model_calls
    )
    resolved_tool_limit = (
        limits.max_tool_calls if max_tool_calls is None else max_tool_calls
    )

    if resolved_model_limit <= 0:
        raise ValueError("max_model_calls 必须为正整数")
    if resolved_tool_limit <= 0:
        raise ValueError("max_tool_calls 必须为正整数")

    return [
        ModelCallLimitMiddleware(
            run_limit=resolved_model_limit,
            exit_behavior=model_exit_behavior,
        ),
        ToolCallLimitMiddleware(
            run_limit=resolved_tool_limit,
            exit_behavior=tool_exit_behavior,
        ),
    ]


def _default_sleep(seconds: float) -> None:
    time.sleep(seconds)


def run_with_timeout_and_retry(
    fn: Callable[[], T],
    *,
    timeout_seconds: float | None = None,
    max_retries: int | None = None,
    base_delay: float | None = None,
    retry_exceptions: tuple[type[BaseException], ...] = DEFAULT_RETRY_EXCEPTIONS,
    tool_name: str = "tool",
    sleep_fn: Callable[[float], None] | None = None,
) -> T:
    """
    带单次调用硬超时与指数退避重试的同步执行器。

    - 每次尝试在独立单线程池中执行并保留 ContextVar 上下文；
    - 超时立即抛出 ToolTimeoutError（TimeoutError 子类）而不等待卡死线程；
    - 仅当异常匹配 retry_exceptions 且仍有剩余重试次数时执行指数退避重试，
      退避延迟为 base_delay * (2 ** (attempt - 1))。
    """
    effective_timeout = (
        get_tool_timeout_seconds() if timeout_seconds is None else float(timeout_seconds)
    )
    if effective_timeout <= 0:
        raise ValueError("timeout_seconds 必须大于 0")

    effective_retries = (
        get_tool_max_retries() if max_retries is None else max(0, int(max_retries))
    )
    effective_base_delay = (
        DEFAULT_TOOL_RETRY_BASE_DELAY if base_delay is None else max(0.0, float(base_delay))
    )
    total_attempts = 1 + effective_retries
    start_ts = time.monotonic()

    for attempt in range(1, total_attempts + 1):
        ctx = contextvars.copy_context()
        executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix=f"runtime-guard-{tool_name[:20]}",
        )
        future = executor.submit(ctx.run, fn)
        try:
            result = future.result(timeout=effective_timeout)
            if attempt > 1:
                elapsed_ms = int((time.monotonic() - start_ts) * 1000)
                _active_logger().info(
                    "工具 '%s' 在第 %d/%d 次尝试恢复成功（总耗时 %dms）",
                    tool_name,
                    attempt,
                    total_attempts,
                    elapsed_ms,
                )
            return result
        except FutureTimeoutError:
            future.cancel()
            exc: BaseException = ToolTimeoutError(
                tool_name=tool_name,
                timeout_seconds=effective_timeout,
                attempt=attempt,
                total_attempts=total_attempts,
            )
        except BaseException as raw_exc:
            exc = raw_exc
        finally:
            # wait=False 确保超时场景立即释放主流程，不被阻塞线程拖死
            executor.shutdown(wait=False, cancel_futures=True)

        can_retry = isinstance(exc, retry_exceptions) and attempt < total_attempts
        if can_retry:
            delay = effective_base_delay * (2 ** (attempt - 1))
            _active_logger().warning(
                "工具 '%s' 第 %d/%d 次执行失败（%s: %s），将在 %.2fs 后进行指数退避重试",
                tool_name,
                attempt,
                total_attempts,
                type(exc).__name__,
                exc,
                delay,
            )
            if delay > 0:
                (sleep_fn or _default_sleep)(delay)
            continue

        elapsed_ms = int((time.monotonic() - start_ts) * 1000)
        _active_logger().error(
            "工具 '%s' 执行失败并终止（尝试 %d/%d 次，总耗时 %dms，错误 %s: %s）",
            tool_name,
            attempt,
            total_attempts,
            elapsed_ms,
            type(exc).__name__,
            exc,
        )
        raise exc

    raise RuntimeError(f"工具 '{tool_name}' 重试执行器异常退出")


def truncate_text_with_notice(
    text: str,
    max_chars: int,
    *,
    source_label: str = "内容",
    next_hint: str | None = None,
) -> str:
    """
    将超长文本截断至不超过 max_chars，并附带总字符数与剩余字符数提示。

    :param text: 原始文本
    :param max_chars: 允许返回的最大字符数（必须大于 0）
    :param source_label: 提示语中的来源描述（如 '文档正文'、'Excel 摘要'）
    :param next_hint: 可选的后续分段读取提示
    :return: 未超限时原样返回；超限时返回带截断提示的受控文本（长度 <= max_chars）
    """
    if max_chars <= 0:
        raise ValueError("max_chars 必须大于 0")
    if len(text) <= max_chars:
        return text

    total_chars = len(text)
    hint_suffix = f"；{next_hint.strip()}" if next_hint and next_hint.strip() else ""

    def _build_notice(shown: int) -> str:
        remaining = max(total_chars - shown, 0)
        return (
            f"\n\n[已截断：{source_label}总计 {total_chars} 字符，"
            f"当前展示 {shown} 字符，剩余 {remaining} 字符未展示{hint_suffix}]"
        )

    # 迭代收敛保证 shown 数值与实际返回长度完全一致且总长 <= max_chars
    shown_chars = max(0, max_chars - len(_build_notice(max_chars)))
    for _ in range(3):
        notice = _build_notice(shown_chars)
        allowed_body = max_chars - len(notice)
        if allowed_body <= 0:
            return notice.lstrip("\n")[:max_chars]
        if allowed_body == shown_chars:
            break
        shown_chars = min(allowed_body, total_chars)

    notice = _build_notice(shown_chars)
    if shown_chars + len(notice) > max_chars:
        shown_chars = max(0, max_chars - len(notice))
        notice = _build_notice(shown_chars)
        if shown_chars + len(notice) > max_chars:
            return notice.lstrip("\n")[:max_chars]

    return f"{text[:shown_chars]}{notice}"


__all__ = [
    "DEFAULT_FILE_READ_MAX_CHARS",
    "DEFAULT_MAIN_MAX_MODEL_CALLS",
    "DEFAULT_MAIN_MAX_TOOL_CALLS",
    "DEFAULT_RETRY_EXCEPTIONS",
    "DEFAULT_SUBAGENT_MAX_MODEL_CALLS",
    "DEFAULT_SUBAGENT_MAX_TOOL_CALLS",
    "DEFAULT_TAVILY_MAX_RESULT_CHARS",
    "DEFAULT_TOOL_MAX_RETRIES",
    "DEFAULT_TOOL_RETRY_BASE_DELAY",
    "DEFAULT_TOOL_TIMEOUT_SECONDS",
    "RuntimeGuardLimits",
    "ToolTimeoutError",
    "build_runtime_middlewares",
    "get_file_read_max_chars",
    "get_runtime_guard_limits",
    "get_tavily_max_result_chars",
    "get_tool_max_retries",
    "get_tool_timeout_seconds",
    "is_runtime_guard_enabled",
    "run_with_timeout_and_retry",
    "truncate_text_with_notice",
]
