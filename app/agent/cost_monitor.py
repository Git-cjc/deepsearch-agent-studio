"""模型用量、按任务归因成本监控、结构化 trace.jsonl 与可选 Langfuse Hook。

改造要点：
1. 使用 ContextVar + task_id 注册表替代进程级全局 _totals，避免并发任务串台；
2. 统一采集 llm_calls、prompt_tokens、cached_tokens、completion_tokens、
   estimated_cost、latency_ms、subagent_calls、tool_calls、tool_errors、model_breakdown；
3. 自动向任务输出目录写入结构化 `trace.jsonl`；
4. 预留可选 Langfuse 环境变量 Hook（默认关闭，不依赖额外容器）。
"""

from __future__ import annotations

import json
import os
import time
from collections import OrderedDict, defaultdict
from contextvars import ContextVar, Token
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any

from langchain_core.callbacks import AsyncCallbackHandler

from app.api.context import get_task_context

# 单位：元 / 百万 tokens（参考各厂商公开标准/空闲时段单价）
PRICE: dict[str, dict[str, float]] = {
    "deepseek-flash": {"hit": 0.02, "miss": 1.0, "out": 4.0},
    "deepseek-v4-flash": {"hit": 0.02, "miss": 1.0, "out": 4.0},
    "deepseek-v4-pro": {"hit": 0.15, "miss": 4.5, "out": 13.5},
    "deepseek-chat": {"hit": 0.5, "miss": 2.0, "out": 8.0},
    "deepseek-reasoner": {"hit": 1.0, "miss": 4.0, "out": 16.0},
    "qwen-max": {"hit": 0.48, "miss": 2.4, "out": 9.6},
    "qwen-plus": {"hit": 0.16, "miss": 0.8, "out": 2.0},
    "qwen-turbo": {"hit": 0.06, "miss": 0.3, "out": 0.6},
    "qwen-flash": {"hit": 0.03, "miss": 0.15, "out": 0.6},
    "gpt-4o": {"hit": 9.0, "miss": 18.0, "out": 72.0},
    "gpt-4o-mini": {"hit": 0.54, "miss": 1.08, "out": 4.32},
}

_MAX_REGISTRY_SIZE = 500
_SUMMARY_MAX_CHARS = 600
_OUTPUT_SUMMARY_MAX_CHARS = 4000
_MAX_PENDING_RUNS = 1000


def _truncate(value: Any, max_chars: int = _SUMMARY_MAX_CHARS) -> str:
    if value is None:
        return ""
    text = value if isinstance(value, str) else str(value)
    text = text.strip()
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


def resolve_model_price(model_name: str) -> dict[str, float] | None:
    """按精确名或前缀查找模型单价表。"""
    key = (model_name or "").strip().lower()
    if not key:
        return None
    if key in PRICE:
        return PRICE[key]
    for candidate, price in PRICE.items():
        if key.startswith(candidate):
            return price
    return None


def calculate_cost(
    model_name: str,
    *,
    prompt_tokens: int,
    cached_tokens: int,
    completion_tokens: int,
) -> float:
    """计算单次或累计调用的预估费用（元）。"""
    price = resolve_model_price(model_name)
    if price is None:
        return 0.0
    hit = max(0, min(cached_tokens, prompt_tokens))
    miss = max(0, prompt_tokens - hit)
    out = max(0, completion_tokens)
    return (
        hit * price["hit"] + miss * price["miss"] + out * price["out"]
    ) / 1_000_000


class TaskMetricsCollector:
    """单个任务的线程/协程安全指标聚合器与 trace.jsonl 写入器。"""

    def __init__(
        self,
        task_id: str,
        session_dir: str | Path | None = None,
    ) -> None:
        self.task_id = task_id
        self._lock = Lock()
        self._seq = 0
        self.started_at_monotonic = time.monotonic()
        self.finished_at_monotonic: float | None = None

        self.llm_calls = 0
        self.prompt_tokens = 0
        self.cached_tokens = 0
        self.completion_tokens = 0
        self.estimated_cost = 0.0

        self.subagent_calls: dict[str, int] = defaultdict(int)
        self.tool_calls: dict[str, int] = defaultdict(int)
        self.tool_errors: dict[str, int] = defaultdict(int)
        self.model_breakdown: dict[str, dict[str, Any]] = {}
        self._tool_start_times: dict[str, list[float]] = defaultdict(list)

        self.trace_path: Path | None = None
        if session_dir is not None:
            self.set_session_dir(session_dir)

    def set_session_dir(self, session_dir: str | Path) -> None:
        with self._lock:
            out_dir = Path(session_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            self.trace_path = out_dir / "trace.jsonl"

    def _write_trace_locked(self, record: dict[str, Any]) -> None:
        if self.trace_path is None:
            return
        try:
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)
            with self.trace_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        except Exception as exc:
            print(f"[Trace] 写入 trace.jsonl 失败: {exc}")

    def append_trace(self, event_type: str, **fields: Any) -> dict[str, Any]:
        with self._lock:
            self._seq += 1
            record: dict[str, Any] = {
                "ts": datetime.now(timezone.utc).isoformat(),
                "seq": self._seq,
                "task_id": self.task_id,
                "event_type": event_type,
                "agent": fields.get("agent"),
                "tool": fields.get("tool"),
                "model": fields.get("model"),
                "input_summary": _truncate(fields.get("input_summary", "")),
                "args": fields.get("args"),
                "output_summary": _truncate(
                    fields.get("output_summary", ""),
                    _OUTPUT_SUMMARY_MAX_CHARS,
                ),
                "latency_ms": fields.get("latency_ms"),
                "prompt_tokens": fields.get("prompt_tokens", 0),
                "cached_tokens": fields.get("cached_tokens", 0),
                "completion_tokens": fields.get("completion_tokens", 0),
                "estimated_cost": fields.get("estimated_cost", 0.0),
                "error": _truncate(fields.get("error")) if fields.get("error") else None,
            }
            self._write_trace_locked(record)
            return record

    def record_llm_call(
        self,
        *,
        model_name: str,
        role: str = "main",
        prompt_tokens: int,
        cached_tokens: int,
        completion_tokens: int,
        latency_ms: int,
        input_summary: str = "",
        output_summary: str = "",
        error: str | None = None,
    ) -> float:
        cost = calculate_cost(
            model_name,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
        )
        with self._lock:
            self.llm_calls += 1
            self.prompt_tokens += prompt_tokens
            self.cached_tokens += cached_tokens
            self.completion_tokens += completion_tokens
            self.estimated_cost += cost

            bucket = self.model_breakdown.setdefault(
                model_name,
                {
                    "role": role,
                    "calls": 0,
                    "prompt_tokens": 0,
                    "cached_tokens": 0,
                    "completion_tokens": 0,
                    "estimated_cost": 0.0,
                    "latency_ms": 0,
                },
            )
            bucket["calls"] += 1
            bucket["prompt_tokens"] += prompt_tokens
            bucket["cached_tokens"] += cached_tokens
            bucket["completion_tokens"] += completion_tokens
            bucket["estimated_cost"] = round(bucket["estimated_cost"] + cost, 6)
            bucket["latency_ms"] += max(0, int(latency_ms))

            self._seq += 1
            record = {
                "ts": datetime.now(timezone.utc).isoformat(),
                "seq": self._seq,
                "task_id": self.task_id,
                "event_type": "llm_error" if error else "llm_end",
                "agent": role,
                "tool": None,
                "model": model_name,
                "input_summary": _truncate(input_summary),
                "args": None,
                "output_summary": _truncate(output_summary),
                "latency_ms": max(0, int(latency_ms)),
                "prompt_tokens": prompt_tokens,
                "cached_tokens": cached_tokens,
                "completion_tokens": completion_tokens,
                "estimated_cost": round(cost, 6),
                "error": _truncate(error) if error else None,
            }
            self._write_trace_locked(record)
        return cost

    def record_subagent_call(
        self, subagent_name: str, args: dict[str, Any] | None = None
    ) -> None:
        with self._lock:
            self.subagent_calls[subagent_name] += 1
        self.append_trace(
            "assistant_call",
            agent=subagent_name,
            input_summary=_truncate((args or {}).get("description", "")),
            args=args,
        )

    def record_tool_start(
        self, tool_name: str, args: dict[str, Any] | None = None
    ) -> None:
        with self._lock:
            self.tool_calls[tool_name] += 1
            self._tool_start_times[tool_name].append(time.monotonic())
        self.append_trace(
            "tool_start",
            tool=tool_name,
            args=args,
            input_summary=_truncate(json.dumps(args or {}, ensure_ascii=False, default=str)),
        )

    def record_tool_result(
        self,
        tool_name: str,
        *,
        output_summary: str = "",
        latency_ms: int | None = None,
        error: str | None = None,
    ) -> None:
        computed_latency = latency_ms
        with self._lock:
            if computed_latency is None:
                starts = self._tool_start_times.get(tool_name)
                if starts:
                    computed_latency = int((time.monotonic() - starts.pop(0)) * 1000)
                else:
                    # 尝试按简短工具名匹配（如 "execute_sql_query" 匹配 "数据库表数据查询工具：execute_sql_query"）
                    for full_name, stack in self._tool_start_times.items():
                        if stack and (
                            full_name.endswith(tool_name) or tool_name in full_name
                        ):
                            computed_latency = int((time.monotonic() - stack.pop(0)) * 1000)
                            break
            if error:
                self.tool_errors[tool_name] += 1

        self.append_trace(
            "tool_error" if error else "tool_end",
            tool=tool_name,
            output_summary=output_summary,
            latency_ms=computed_latency,
            error=error,
        )

    def record_file_generated(self, path: str) -> None:
        self.append_trace(
            "file_generated",
            output_summary=path,
            args={"filename": Path(path).name, "path": path},
        )

    def finish(self, *, status: str = "completed", error: str | None = None) -> dict[str, Any]:
        with self._lock:
            if self.finished_at_monotonic is None:
                self.finished_at_monotonic = time.monotonic()
        snap = self.snapshot()
        self.append_trace(
            "task_finished",
            output_summary=f"status={status}",
            latency_ms=snap["latency_ms"],
            prompt_tokens=snap["prompt_tokens"],
            cached_tokens=snap["cached_tokens"],
            completion_tokens=snap["completion_tokens"],
            estimated_cost=snap["estimated_cost"],
            error=error,
        )
        return snap

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            end_ts = self.finished_at_monotonic or time.monotonic()
            latency_ms = max(0, int((end_ts - self.started_at_monotonic) * 1000))
            cache_hit_rate = (
                round(self.cached_tokens / self.prompt_tokens, 4)
                if self.prompt_tokens > 0
                else 0.0
            )
            return {
                "task_id": self.task_id,
                "llm_calls": self.llm_calls,
                "prompt_tokens": self.prompt_tokens,
                "cached_tokens": self.cached_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.prompt_tokens + self.completion_tokens,
                "cache_hit_rate": cache_hit_rate,
                "estimated_cost": round(self.estimated_cost, 6),
                "latency_ms": latency_ms,
                "subagent_calls": dict(self.subagent_calls),
                "tool_calls": dict(self.tool_calls),
                "tool_errors": dict(self.tool_errors),
                "model_breakdown": {
                    k: dict(v) for k, v in self.model_breakdown.items()
                },
                "trace_file": str(self.trace_path).replace("\\", "/")
                if self.trace_path is not None
                else None,
            }


_current_metrics_ctx: ContextVar[TaskMetricsCollector | None] = ContextVar(
    "task_metrics", default=None
)
_registry_lock = Lock()
_metrics_registry: OrderedDict[str, TaskMetricsCollector] = OrderedDict()


def _register_collector(collector: TaskMetricsCollector) -> None:
    with _registry_lock:
        _metrics_registry[collector.task_id] = collector
        _metrics_registry.move_to_end(collector.task_id)
        while len(_metrics_registry) > _MAX_REGISTRY_SIZE:
            _metrics_registry.popitem(last=False)


def start_task_metrics(
    task_id: str,
    session_dir: str | Path | None = None,
) -> tuple[TaskMetricsCollector, Token[TaskMetricsCollector | None]]:
    """为指定 task_id 初始化隔离的指标采集器并绑定到当前协程上下文。"""
    collector = TaskMetricsCollector(task_id=task_id, session_dir=session_dir)
    _register_collector(collector)
    token = _current_metrics_ctx.set(collector)
    return collector, token


def reset_task_metrics(token: Token[TaskMetricsCollector | None]) -> None:
    """恢复 ContextVar，避免指标上下文泄露。"""
    _current_metrics_ctx.reset(token)


def get_task_metrics(task_id: str) -> TaskMetricsCollector | None:
    with _registry_lock:
        return _metrics_registry.get(task_id)


def get_current_metrics() -> TaskMetricsCollector | None:
    """获取当前协程/任务上下文绑定的采集器（优先 ContextVar，回退 task_id 注册表）。"""
    collector = _current_metrics_ctx.get()
    if collector is not None:
        return collector
    task_id = get_task_context()
    if task_id:
        return get_task_metrics(task_id)
    return None


def finish_task_metrics(
    task_id: str,
    *,
    status: str = "completed",
    error: str | None = None,
) -> dict[str, Any] | None:
    collector = get_task_metrics(task_id)
    if collector is None:
        return None
    return collector.finish(status=status, error=error)


def _get_or_create_fallback_collector() -> TaskMetricsCollector:
    collector = get_current_metrics()
    if collector is not None:
        return collector
    fallback_id = get_task_context() or "__default__"
    with _registry_lock:
        existing = _metrics_registry.get(fallback_id)
        if existing is not None:
            return existing
        created = TaskMetricsCollector(task_id=fallback_id)
        _metrics_registry[fallback_id] = created
        return created


class TokenCostLogger(AsyncCallbackHandler):
    """按 task_id 归因每次 LLM 调用的 token 用量、缓存命中率、耗时与预估成本。"""

    def __init__(self, model_name: str, *, role: str = "main") -> None:
        self.model_name = model_name
        self.role = role
        self._run_starts: dict[str, tuple[float, str]] = {}
        self._run_lock = Lock()

    @staticmethod
    def _extract_usage(response: Any) -> tuple[int, int, int, int]:
        """兼容 llm_output.token_usage 与 AIMessage.usage_metadata，返回 (hit, miss, completion, prompt)。"""
        usage = (getattr(response, "llm_output", None) or {}).get("token_usage") or {}
        prompt = int(usage.get("prompt_tokens", 0) or 0)
        hit = int(usage.get("prompt_cache_hit_tokens", 0) or 0)
        miss = int(usage.get("prompt_cache_miss_tokens", 0) or 0)
        completion = int(usage.get("completion_tokens", 0) or 0)

        if not hit and not miss and prompt:
            details = usage.get("prompt_tokens_details") or {}
            hit = int(details.get("cached_tokens", 0) or 0)
            miss = max(0, prompt - hit)

        # 兜底：部分 langchain-openai 版本把 usage 挂在 generation.message.usage_metadata
        if not prompt and not completion:
            generations = getattr(response, "generations", None) or []
            for gen_list in generations:
                for gen in gen_list:
                    msg = getattr(gen, "message", None)
                    meta = getattr(msg, "usage_metadata", None) or {}
                    if meta:
                        prompt += int(meta.get("input_tokens", 0) or 0)
                        completion += int(meta.get("output_tokens", 0) or 0)
                        in_details = meta.get("input_token_details") or {}
                        hit += int(in_details.get("cache_read", 0) or 0)
            miss = max(0, prompt - hit)

        if not prompt and (hit or miss):
            prompt = hit + miss

        return hit, miss, completion, prompt

    @staticmethod
    def _extract_output_summary(response: Any) -> str:
        generations = getattr(response, "generations", None) or []
        for gen_list in generations:
            for gen in gen_list:
                text = getattr(gen, "text", "")
                if text:
                    return _truncate(text, 300)
                msg = getattr(gen, "message", None)
                if msg is not None:
                    tool_calls = getattr(msg, "tool_calls", None)
                    if tool_calls:
                        names = [tc.get("name", "?") for tc in tool_calls if isinstance(tc, dict)]
                        return f"tool_calls={names}"
                    content = getattr(msg, "content", "")
                    if content:
                        return _truncate(content, 300)
        return ""

    def _mark_start(self, run_id: Any, input_summary: str) -> None:
        key = str(run_id)
        with self._run_lock:
            if len(self._run_starts) >= _MAX_PENDING_RUNS:
                oldest_key = next(iter(self._run_starts))
                self._run_starts.pop(oldest_key, None)
            self._run_starts[key] = (time.monotonic(), _truncate(input_summary, 300))

    def _pop_start(self, run_id: Any) -> tuple[int, str]:
        key = str(run_id)
        with self._run_lock:
            item = self._run_starts.pop(key, None)
        if item is None:
            return 0, ""
        started, summary = item
        return max(0, int((time.monotonic() - started) * 1000)), summary

    async def on_llm_start(
        self, serialized: dict[str, Any], prompts: list[str], *, run_id: Any = None, **kwargs: Any
    ) -> None:
        summary = prompts[-1] if prompts else ""
        self._mark_start(run_id, summary)

    async def on_chat_model_start(
        self, serialized: dict[str, Any], messages: list[list[Any]], *, run_id: Any = None, **kwargs: Any
    ) -> None:
        summary = ""
        if messages and messages[-1]:
            last_msg = messages[-1][-1]
            summary = str(getattr(last_msg, "content", last_msg))
        self._mark_start(run_id, summary)

    async def on_llm_end(self, response: Any, *, run_id: Any = None, **kwargs: Any) -> None:
        latency_ms, input_summary = self._pop_start(run_id)
        hit, miss, completion, prompt = self._extract_usage(response)
        if not prompt and not completion:
            return

        collector = _get_or_create_fallback_collector()
        call_cost = collector.record_llm_call(
            model_name=self.model_name,
            role=self.role,
            prompt_tokens=prompt,
            cached_tokens=hit,
            completion_tokens=completion,
            latency_ms=latency_ms,
            input_summary=input_summary,
            output_summary=self._extract_output_summary(response),
        )
        snap = collector.snapshot()
        print(
            f"[cost:{collector.task_id[:8]}|{self.model_name}] "
            f"本次 hit={hit} miss={miss} out={completion} ({latency_ms}ms) ≈ {call_cost:.5f} 元 | "
            f"任务累计 {snap['llm_calls']} 次 calls, tokens={snap['total_tokens']} "
            f"cache={snap['cache_hit_rate']*100:.1f}% ≈ {snap['estimated_cost']:.5f} 元"
        )

    async def on_llm_error(
        self, error: BaseException, *, run_id: Any = None, **kwargs: Any
    ) -> None:
        latency_ms, input_summary = self._pop_start(run_id)
        collector = _get_or_create_fallback_collector()
        collector.record_llm_call(
            model_name=self.model_name,
            role=self.role,
            prompt_tokens=0,
            cached_tokens=0,
            completion_tokens=0,
            latency_ms=latency_ms,
            input_summary=input_summary,
            error=str(error),
        )


def is_langfuse_enabled() -> bool:
    """判断是否显式启用可选 Langfuse Hook。"""
    return os.getenv("LANGFUSE_ENABLED", "false").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def build_optional_langfuse_callbacks() -> list[Any]:
    """预留可选 Langfuse Hook：仅在显式开启且本机安装了 langfuse 时挂载，无需 Docker 容器。"""
    if not is_langfuse_enabled():
        return []
    public_key = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
    secret_key = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
    if not (public_key and secret_key):
        print("[Observability] LANGFUSE_ENABLED=true 但未配置 LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY，跳过挂载。")
        return []
    host = os.getenv("LANGFUSE_HOST", "").strip() or None
    for module_path in ("langfuse.langchain", "langfuse.callback"):
        try:
            module = __import__(module_path, fromlist=["CallbackHandler"])
            handler_cls = getattr(module, "CallbackHandler", None)
            if handler_cls is None:
                continue
            kwargs: dict[str, Any] = {
                "public_key": public_key,
                "secret_key": secret_key,
            }
            if host:
                kwargs["host"] = host
            return [handler_cls(**kwargs)]
        except Exception:
            continue
    print("[Observability] 未安装 langfuse SDK，跳过可选 Langfuse CallbackHandler。")
    return []


def estimated_cost(model_name: str, task_id: str | None = None) -> float:
    """兼容旧签名：返回指定任务或当前上下文任务的累计预估费用（元）。"""
    collector = get_task_metrics(task_id) if task_id else get_current_metrics()
    if collector is None:
        collector = get_task_metrics("__default__")
    if collector is None:
        return 0.0
    snap = collector.snapshot()
    if snap["estimated_cost"] > 0:
        return float(snap["estimated_cost"])
    return calculate_cost(
        model_name,
        prompt_tokens=snap["prompt_tokens"],
        cached_tokens=snap["cached_tokens"],
        completion_tokens=snap["completion_tokens"],
    )


def usage_snapshot(task_id: str | None = None) -> dict[str, Any]:
    """返回指定任务或当前上下文任务的用量快照。"""
    collector = get_task_metrics(task_id) if task_id else get_current_metrics()
    if collector is None:
        collector = get_task_metrics("__default__")
    if collector is None:
        return {
            "task_id": task_id,
            "llm_calls": 0,
            "prompt_tokens": 0,
            "cached_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "cache_hit_rate": 0.0,
            "estimated_cost": 0.0,
            "latency_ms": 0,
            "subagent_calls": {},
            "tool_calls": {},
            "tool_errors": {},
            "model_breakdown": {},
            "trace_file": None,
        }
    return collector.snapshot()
