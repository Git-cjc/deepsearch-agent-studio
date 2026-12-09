"""
Agent 执行过程监控模块

负责把工具调用、子智能体调用、产物生成和会话目录等过程事件统一包装后推送给前端。
持久化层仅记录过程事件并更新进度；任务终态（success / cancelled / failed）由
ResearchService 独占写入，避免终态事件重复落库。
"""

import asyncio
import builtins
import datetime
from pathlib import Path
from typing import Any, Optional

from fastapi import WebSocket

from app.agent.cost_monitor import get_current_metrics
from app.api.context import (
    get_task_context,
    get_thread_context,
)
from app.db.session import SessionLocal
from app.repositories import task_repository
from app.services.cancellation import TaskCancelledError
from app.services.redis_service import is_cancel_requested, publish_task_event
from app.services.task_events import record_event

_PROCESS_EVENT_PROGRESS: dict[str, tuple[int, str | None]] = {
    "session_created": (5, "工作目录已创建"),
    "intent_routed": (10, None),
    "plan_generated": (18, None),
    "assistant_call": (35, None),
    "tool_start": (55, None),
    "citation_check": (85, None),
    "file_generated": (90, None),
}


class ToolMonitor:
    """
    工具和助手调用的统一监控入口

    业务工具只需要导入全局 monitor，并调用 report_tool/report_assistant 等方法。
    """

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ToolMonitor, cls).__new__(cls)
            cls._instance.websocket_manager = None
        return cls._instance

    def set_websocket_manager(self, manager: "ConnectionManager") -> None:
        """绑定 FastAPI WebSocket 连接管理器"""
        self.websocket_manager = manager

    def _emit(
        self,
        event_type: str,
        message: str,
        data: Optional[dict[str, Any]] = None,
    ) -> None:
        """
        构造统一监控事件，持久化过程事件并尝试推送给当前会话连接

        :param event_type: 事件类型，例如 session_created、assistant_call、tool_start、file_generated
        :param message: 面向前端展示的事件说明
        :param data: 附加结构化数据
        """
        thread_id = get_thread_context()
        task_id = get_task_context()
        payload: dict[str, Any] = {
            "type": "monitor_event",
            "task_id": task_id,
            "event": event_type,
            "message": message,
            "data": data or {},
            "timestamp": datetime.datetime.now().isoformat(),
        }

        try:
            if task_id:
                self._persist_event(
                    task_id,
                    event_type,
                    message,
                    data or {},
                    thread_id=thread_id,
                )
        except TaskCancelledError:
            raise
        except Exception as e:
            print(f"[Monitor] Persist event failed: {e}")

        if self.websocket_manager:
            try:
                manager_loop = self.websocket_manager.loop
                ws_targets: list[str] = []
                for target in (thread_id, task_id):
                    if target and target not in ws_targets:
                        ws_targets.append(target)

                if manager_loop and ws_targets:
                    for target in ws_targets:
                        self._send_to_websocket(payload, target, manager_loop)
            except Exception as e:
                print(f"[Monitor] WebSocket send failed: {e}")

        # DeepAgents 脚本调试时，如果运行时暴露了 stream_writer，也同步写入流式输出
        if hasattr(builtins, "runtime") and hasattr(builtins.runtime, "stream_writer"):
            try:
                builtins.runtime.stream_writer(payload)
            except Exception:
                pass

        # 控制台保底输出，便于无前端场景下观察执行过程
        print(f"\n[Monitor:{event_type}] {message}")

    def _persist_event(
        self,
        task_id: str,
        event_type: str,
        message: str,
        data: dict[str, Any],
        *,
        thread_id: str | None = None,
    ) -> None:
        """
        Persist process monitor events and update task progress.

        Only process events (session_created / intent_routed / plan_generated /
        assistant_call / tool_start / citation_check / file_generated) are persisted here.
        Terminal task states are managed exclusively by ResearchService.
        """
        if is_cancel_requested(task_id):
            raise TaskCancelledError(task_id)

        if event_type not in _PROCESS_EVENT_PROGRESS:
            return

        with SessionLocal() as session:
            try:
                task = task_repository.get_task(session, task_id)
            except task_repository.TaskNotFoundError:
                return

            agent_name = data.get("assistant_name")
            tool_name = data.get("tool_name")
            record_event(
                session,
                task_id,
                thread_id=thread_id or task.thread_id,
                event_type=event_type,
                message=message,
                payload=data,
                agent_name=agent_name if isinstance(agent_name, str) else None,
                tool_name=tool_name if isinstance(tool_name, str) else None,
            )

            progress, default_step = _PROCESS_EVENT_PROGRESS[event_type]
            if event_type == "session_created":
                path = data.get("path")
                task_repository.update_task_progress(
                    session,
                    task_id,
                    progress=progress,
                    current_step=default_step,
                    output_dir=path if isinstance(path, str) else None,
                )
            else:
                task_repository.update_task_progress(
                    session,
                    task_id,
                    progress=progress,
                    current_step=message,
                )

        if is_cancel_requested(task_id):
            raise TaskCancelledError(task_id)

    def _send_to_websocket(
        self,
        payload: dict[str, Any],
        thread_id: str,
        manager_loop: asyncio.AbstractEventLoop,
    ) -> None:
        """
        将监控事件投递到 WebSocket 所在事件循环

        FastAPI 的 WebSocket 必须在创建它的事件循环中发送消息
        如果当前代码已经在同一个循环里，直接 create_task；否则使用线程安全投递
        """
        try:
            current_loop = asyncio.get_running_loop()
        except RuntimeError:
            current_loop = None

        coroutine = self.websocket_manager.send_to_thread(payload, thread_id)
        if current_loop and current_loop == manager_loop:
            current_loop.create_task(coroutine)
        else:
            asyncio.run_coroutine_threadsafe(coroutine, manager_loop)

    def report_tool(
        self,
        tool_name: str,
        args: Optional[dict[str, Any]] = None,
    ) -> None:
        """报告开始执行某个工具"""
        collector = get_current_metrics()
        if collector is not None:
            collector.record_tool_start(tool_name, args=args)
        self._emit(
            "tool_start",
            f"开始执行工具: {tool_name}",
            {"tool_name": tool_name, "args": args},
        )

    def report_tool_result(
        self,
        tool_name: str,
        output_summary: str = "",
        *,
        latency_ms: int | None = None,
        error: str | None = None,
    ) -> None:
        """记录工具返回摘要、耗时与错误到当前任务的指标采集器和 trace.jsonl（不改变任务进度事件序列）。"""
        collector = get_current_metrics()
        if collector is not None:
            collector.record_tool_result(
                tool_name,
                output_summary=output_summary,
                latency_ms=latency_ms,
                error=error,
            )

    def report_assistant(
        self,
        assistant_name: str,
        args: Optional[dict[str, Any]] = None,
    ) -> None:
        """报告正在调用某个子智能体"""
        collector = get_current_metrics()
        if collector is not None:
            collector.record_subagent_call(assistant_name, args=args)
        self._emit(
            "assistant_call",
            f"正在调用助手: {assistant_name}",
            {"assistant_name": assistant_name, "args": args},
        )

    def report_file_generated(
        self,
        path: str,
        message: Optional[str] = None,
    ) -> None:
        """报告产物文件已生成"""
        collector = get_current_metrics()
        if collector is not None:
            collector.record_file_generated(path)
        filename = Path(path).name
        self._emit(
            "file_generated",
            message or f"最终回答已保存为 Markdown 文件: {filename}",
            {"path": path, "filename": filename},
        )

    def report_session_dir(self, path: str) -> None:
        """报告当前任务工作目录"""
        collector = get_current_metrics()
        if collector is not None:
            if collector.trace_path is None:
                collector.set_session_dir(path)
            collector.append_trace("session_created", output_summary=path)
        self._emit("session_created", f"工作目录已创建: {path}", {"path": path})

    def report_intent_routed(self, decision: dict[str, Any]) -> None:
        """报告前置意图路由决策（落库 task_events、更新进度并记录 trace.jsonl）。"""
        payload = dict(decision or {})
        intent_label = str(
            payload.get("intent_label") or payload.get("intent") or "未知意图"
        )
        source_label = str(
            payload.get("source_label") or payload.get("source") or "未知来源"
        )
        try:
            confidence = float(payload.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        confidence = max(0.0, min(1.0, confidence))
        target_subagent = payload.get("target_subagent")
        subagent_suffix = (
            f" → {target_subagent.strip()}"
            if isinstance(target_subagent, str) and target_subagent.strip()
            else ""
        )
        message = (
            f"意图路由：{intent_label}（来源：{source_label} · 置信度 "
            f"{int(round(confidence * 100))}%）{subagent_suffix}"
        )
        if (collector := get_current_metrics()) is not None:
            collector.append_trace(
                "intent_routed",
                output_summary=message,
                args=payload,
                latency_ms=payload.get("latency_ms"),
            )
        self._emit("intent_routed", message, payload)

    def report_plan_generated(self, plan: dict[str, Any]) -> None:
        """报告深度研搜结构化规划已生成（落库 task_events、更新进度并记录 trace.jsonl）。"""
        payload = dict(plan or {})
        raw_steps = payload.get("steps")
        steps = raw_steps if isinstance(raw_steps, list) else []
        groups = {
            step.get("parallel_group", 1)
            for step in steps
            if isinstance(step, dict)
        }
        group_count = len(groups) if groups else (1 if steps else 0)
        goal = str(payload.get("goal") or "").strip()
        message = (
            f"已生成 {len(steps)} 步研搜规划（{group_count} 个执行阶段）：{goal}"
            if goal
            else f"已生成 {len(steps)} 步研搜规划（{group_count} 个执行阶段）"
        )
        if (collector := get_current_metrics()) is not None:
            collector.append_trace(
                "plan_generated",
                output_summary=message,
                args=payload,
                latency_ms=payload.get("latency_ms"),
            )
        self._emit("plan_generated", message, payload)

    def report_citation_check(self, check_result: dict[str, Any]) -> None:
        """报告在线引文核验结果与纠偏回环决策（落库 task_events、更新进度并记录 trace.jsonl）。"""
        payload = dict(check_result or {})
        passed = bool(payload.get("passed", False))
        action = str(payload.get("action") or ("passed" if passed else "repair"))
        try:
            attempt = max(0, int(payload.get("attempt") or 0))
        except (TypeError, ValueError):
            attempt = 0

        valid_ratio = payload.get("valid_evidence_id_ratio")
        ratio_text = ""
        if valid_ratio is not None:
            try:
                pct = int(round(max(0.0, min(1.0, float(valid_ratio))) * 100))
                ratio_text = f"有效证据 {pct}%，"
            except (TypeError, ValueError):
                ratio_text = ""

        invalid_ids = payload.get("invalid_evidence_ids") or []
        ungrounded_urls = payload.get("ungrounded_urls") or []
        halluc_count = len(invalid_ids) + len(ungrounded_urls)
        issues = [str(item).strip() for item in (payload.get("issues") or []) if str(item).strip()]
        issue_summary = "；".join(issues[:2]) if issues else "引用与证据账本存在偏差"

        if passed:
            if attempt > 0:
                message = (
                    f"引文核验通过（第 {attempt} 次纠偏后{ratio_text}{halluc_count} 幻觉）"
                )
            else:
                message = f"引文核验通过（{ratio_text}{halluc_count} 幻觉）"
        elif action == "repair":
            repair_round = attempt if attempt > 0 else 1
            message = f"引文核验发现异常，触发第 {repair_round} 次自动纠偏：{issue_summary}"
        elif action == "limit_reached":
            message = f"引文核验达到最大纠偏次数（{attempt} 次），保留当前回答：{issue_summary}"
        else:
            message = f"引文核验未通过：{issue_summary}"

        if (collector := get_current_metrics()) is not None:
            collector.append_trace(
                "citation_check",
                output_summary=message,
                args=payload,
                latency_ms=payload.get("latency_ms"),
            )
        self._emit("citation_check", message, payload)

    def _emit_ephemeral(
        self,
        event_type: str,
        message: str,
        data: Optional[dict[str, Any]] = None,
    ) -> None:
        """
        发送纯实时瞬态事件（如 answer_delta / answer_reset）：
        仅通过 Redis Pub/Sub（跨进程）与进程内 WebSocket 实时推送，不落库 task_events，
        避免 Token 级流式分片造成数据库写放大。
        """
        thread_id = get_thread_context()
        task_id = get_task_context()
        if not thread_id and not task_id:
            return
        payload: dict[str, Any] = {
            "type": "monitor_event",
            "task_id": task_id,
            "event": event_type,
            "message": message,
            "data": data or {},
            "timestamp": datetime.datetime.now().isoformat(),
        }

        if self.websocket_manager:
            try:
                manager_loop = self.websocket_manager.loop
                ws_targets: list[str] = []
                for target in (thread_id, task_id):
                    if target and target not in ws_targets:
                        ws_targets.append(target)
                if manager_loop and ws_targets:
                    for target in ws_targets:
                        self._send_to_websocket(payload, target, manager_loop)
                    return
            except Exception:
                pass

        try:
            publish_task_event(
                {
                    "task_id": task_id,
                    "thread_id": thread_id,
                    "message": payload,
                }
            )
        except Exception:
            pass

    def report_answer_delta(self, delta: str) -> None:
        """实时推送主智能体最终回答的增量文本分片（不落库）。"""
        if not delta:
            return
        self._emit_ephemeral("answer_delta", "", {"delta": delta})

    def report_answer_reset(self) -> None:
        """当主智能体预吐过渡文本后转向工具调用时，通知前端清空临时流式缓冲。"""
        self._emit_ephemeral("answer_reset", "", {})


monitor = ToolMonitor()


class ConnectionManager:
    """
    WebSocket 连接管理器

    active_connections 使用 thread_id 或 task_id 作为 key，定向推送监控事件。
    """

    def __init__(self) -> None:
        self.active_connections: dict[str, WebSocket] = {}
        # WebSocket 发送必须回到创建连接的事件循环，因此启动时需要显式绑定 loop
        self.loop: Optional[asyncio.AbstractEventLoop] = None

    def set_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """绑定 FastAPI 主事件循环，并同步注册到 monitor"""
        self.loop = loop
        monitor.set_websocket_manager(self)
        print(f"[Monitor] ConnectionManager manually bound to loop: {id(self.loop)}")

    async def connect(self, websocket: WebSocket, thread_id: str) -> None:
        """接受 WebSocket 连接，并按连接标识保存"""
        await websocket.accept()
        self.active_connections[thread_id] = websocket
        print(f"Client connected: {thread_id}")

    def disconnect(self, websocket: WebSocket, thread_id: str) -> None:
        """移除已经断开的 WebSocket 连接"""
        if self.active_connections.get(thread_id) is websocket:
            del self.active_connections[thread_id]
            print(f"Client disconnected: {thread_id}")
        else:
            print(f"Stale websocket disconnected, current connection kept: {thread_id}")

    async def send_to_thread(self, message: dict[str, Any], thread_id: str) -> None:
        """向指定连接标识对应的前端连接发送 JSON 消息"""
        if thread_id in self.active_connections:
            websocket = self.active_connections[thread_id]
            await websocket.send_json(message)


manager = ConnectionManager()
