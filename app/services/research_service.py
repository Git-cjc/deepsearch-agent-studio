"""
Research task orchestration service used by Celery workers.

Owns all terminal task state transitions (success / cancelled / failed) and
their corresponding terminal events so each terminal event is persisted once.
"""

import asyncio
import inspect
import logging
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from app.agent.cost_monitor import finish_task_metrics, get_task_metrics
from app.db.models import TaskStatus
from app.db.session import SessionLocal
from app.memory.long_term_memory import (
    is_long_term_memory_enabled,
    resolve_user_id,
)
from app.repositories import task_repository
from app.services.cancellation import TaskCancelledError
from app.services.redis_service import clear_cancel
from app.services.task_events import record_event

logger = logging.getLogger(__name__)


async def _run_agent(
    task_query: str,
    thread_id: str,
    task_id: str,
    user_id: str | None = None,
) -> str | None:
    from app.agent.main_agent import run_deep_agent

    return await run_deep_agent(
        task_query,
        thread_id,
        task_id=task_id,
        user_id=user_id,
    )


class ResearchService:
    @staticmethod
    def _persist_task_metrics(
        db: Session,
        task_id: str,
        *,
        status: str,
        error: str | None = None,
    ) -> dict[str, Any] | None:
        collector = get_task_metrics(task_id)
        if collector is None:
            return None
        try:
            snap = (
                collector.snapshot()
                if collector.finished_at_monotonic is not None
                else finish_task_metrics(task_id, status=status, error=error)
            )
            if snap is not None:
                task_repository.upsert_task_metric(db, task_id, snap)
            return snap
        except Exception as exc:
            print(f"[ResearchService] Persist task_metrics failed: {exc}")
            return None

    def run(
        self,
        task_id: str,
        *,
        celery_task_id: str | None = None,
        session: Session | None = None,
        user_id: str | None = None,
    ) -> None:
        owns_session = session is None
        db = session or SessionLocal()
        thread_id: str | None = None
        try:
            task = task_repository.get_task(db, task_id)
            thread_id = task.thread_id

            if task.status == TaskStatus.CANCELLING.value:
                task_repository.mark_task_cancelled(db, task_id)
                record_event(
                    db,
                    task_id,
                    thread_id=thread_id,
                    event_type="task_cancelled",
                    message="任务已取消",
                )
                return

            task = task_repository.mark_task_running(db, task_id, celery_task_id)
            task_query = task.query
            record_event(
                db,
                task_id,
                thread_id=thread_id,
                event_type="task_started",
                message="任务开始执行",
            )
            # 结束当前读事务，避免长时间 Agent 执行期间持有快照/锁
            db.rollback()

            run_agent_sig = inspect.signature(_run_agent)
            if "user_id" in run_agent_sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD
                for p in run_agent_sig.parameters.values()
            ):
                result = asyncio.run(
                    _run_agent(task_query, thread_id, task_id, user_id=user_id)
                )
            else:
                result = asyncio.run(_run_agent(task_query, thread_id, task_id))

            # 结束可能残留的读事务并清空 ORM 缓存，确保在 MySQL REPEATABLE READ 下
            # 读取到执行期间其他 session 写入的最新 status（如 cancelling）与 output_dir
            db.rollback()
            task = task_repository.get_task(db, task_id)
            if task.status == TaskStatus.CANCELLING.value:
                metrics_snap = self._persist_task_metrics(db, task_id, status="cancelled")
                task_repository.mark_task_cancelled(db, task_id)
                record_event(
                    db,
                    task_id,
                    thread_id=thread_id,
                    event_type="task_cancelled",
                    message="任务已取消",
                    payload={"metrics": metrics_snap} if metrics_snap is not None else None,
                )
                return

            final_result = result if result is not None else task.result
            metrics_snap = self._persist_task_metrics(db, task_id, status="success")
            task_repository.mark_task_success(db, task_id, final_result)
            result_payload: dict[str, Any] = {"result": final_result or ""}
            if metrics_snap is not None:
                result_payload["metrics"] = metrics_snap
            if task.output_dir:
                artifact_path = Path(task.output_dir) / "result.md"
                if artifact_path.exists():
                    result_payload["artifact_path"] = str(artifact_path).replace(
                        "\\", "/"
                    )
            record_event(
                db,
                task_id,
                thread_id=thread_id,
                event_type="task_result",
                message="任务执行完成",
                payload=result_payload,
            )

            if is_long_term_memory_enabled() and final_result and str(final_result).strip():
                try:
                    from app.worker.tasks import extract_long_term_memory_task

                    extract_long_term_memory_task.delay(
                        task_id=task_id,
                        thread_id=thread_id,
                        user_id=resolve_user_id(user_id),
                        query=task_query,
                        answer=str(final_result),
                    )
                except Exception as exc:
                    logger.warning(
                        "投递长期记忆抽取任务失败（task_id=%s），已忽略: %s",
                        task_id,
                        exc,
                    )
        except (TaskCancelledError, asyncio.CancelledError):
            db.rollback()
            metrics_snap = self._persist_task_metrics(db, task_id, status="cancelled")
            task_repository.mark_task_cancelled(db, task_id)
            record_event(
                db,
                task_id,
                thread_id=thread_id,
                event_type="task_cancelled",
                message="任务已取消",
                payload={"metrics": metrics_snap} if metrics_snap is not None else None,
            )
        except Exception as exc:
            db.rollback()
            if thread_id is not None:
                metrics_snap = self._persist_task_metrics(
                    db, task_id, status="failed", error=str(exc)
                )
                task_repository.mark_task_failed(db, task_id, str(exc))
                err_payload: dict[str, Any] = {"error": str(exc)}
                if metrics_snap is not None:
                    err_payload["metrics"] = metrics_snap
                record_event(
                    db,
                    task_id,
                    thread_id=thread_id,
                    event_type="error",
                    message=f"任务执行失败: {exc}",
                    payload=err_payload,
                )
            raise
        finally:
            try:
                clear_cancel(task_id)
            except Exception as exc:
                print(f"[ResearchService] Clear cancel flag failed: {exc}")
            if owns_session:
                db.close()


research_service = ResearchService()
