"""
Repository helpers for research tasks, threads, and task events.
"""

from collections.abc import Sequence
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import ResearchTask, TaskEvent, TaskMetric, TaskStatus, utcnow

ACTIVE_TASK_STATUSES = (
    TaskStatus.PENDING.value,
    TaskStatus.RUNNING.value,
    TaskStatus.CANCELLING.value,
)
TERMINAL_TASK_STATUSES = (
    TaskStatus.SUCCESS.value,
    TaskStatus.FAILED.value,
    TaskStatus.CANCELLED.value,
)


class TaskNotFoundError(LookupError):
    pass


def create_task(
    session: Session, task_id: str, thread_id: str, query: str
) -> ResearchTask:
    task = ResearchTask(
        id=task_id,
        thread_id=thread_id,
        query=query,
        status=TaskStatus.PENDING.value,
        progress=0,
    )
    session.add(task)
    session.commit()
    session.refresh(task)
    return task


def get_task(session: Session, task_id: str) -> ResearchTask:
    task = session.get(ResearchTask, task_id)
    if not task:
        raise TaskNotFoundError(task_id)
    return task


def list_tasks(session: Session, limit: int) -> list[ResearchTask]:
    return list(
        session.scalars(
            select(ResearchTask)
            .order_by(ResearchTask.created_at.desc(), ResearchTask.id.desc())
            .limit(limit)
        )
    )


def get_active_task_for_thread(
    session: Session, thread_id: str
) -> ResearchTask | None:
    return session.scalars(
        select(ResearchTask)
        .where(
            ResearchTask.thread_id == thread_id,
            ResearchTask.status.in_(ACTIVE_TASK_STATUSES),
        )
        .order_by(ResearchTask.created_at.desc(), ResearchTask.id.desc())
        .limit(1)
    ).first()


def list_tasks_by_thread(session: Session, thread_id: str) -> list[ResearchTask]:
    return list(
        session.scalars(
            select(ResearchTask)
            .where(ResearchTask.thread_id == thread_id)
            .order_by(ResearchTask.created_at.asc(), ResearchTask.id.asc())
        )
    )


def list_threads(session: Session, limit: int) -> list[dict[str, Any]]:
    thread_rows = session.execute(
        select(
            ResearchTask.thread_id,
            func.count(ResearchTask.id).label("turn_count"),
            func.min(ResearchTask.created_at).label("created_at"),
            func.max(ResearchTask.updated_at).label("updated_at"),
        )
        .group_by(ResearchTask.thread_id)
        .order_by(
            func.max(ResearchTask.updated_at).desc(),
            func.max(ResearchTask.created_at).desc(),
        )
        .limit(limit)
    ).all()
    if not thread_rows:
        return []

    thread_ids = [row.thread_id for row in thread_rows]
    tasks = list(
        session.scalars(
            select(ResearchTask)
            .where(ResearchTask.thread_id.in_(thread_ids))
            .order_by(ResearchTask.created_at.asc(), ResearchTask.id.asc())
        )
    )
    tasks_by_thread: dict[str, list[ResearchTask]] = {}
    for task in tasks:
        tasks_by_thread.setdefault(task.thread_id, []).append(task)

    summaries: list[dict[str, Any]] = []
    for row in thread_rows:
        thread_tasks = tasks_by_thread.get(row.thread_id, [])
        if not thread_tasks:
            continue
        first_task = thread_tasks[0]
        latest_task = thread_tasks[-1]
        summaries.append(
            {
                "thread_id": row.thread_id,
                "title": first_task.query,
                "turn_count": int(row.turn_count),
                "latest_task_id": latest_task.id,
                "latest_status": latest_task.status,
                "created_at": row.created_at,
                "updated_at": row.updated_at,
            }
        )
    return summaries


def mark_task_running(
    session: Session, task_id: str, celery_task_id: str | None = None
) -> ResearchTask:
    task = get_task(session, task_id)
    task.status = TaskStatus.RUNNING.value
    task.progress = max(task.progress, 1)
    task.current_step = "任务开始执行"
    task.celery_task_id = celery_task_id
    task.started_at = task.started_at or utcnow()
    task.updated_at = utcnow()
    session.commit()
    session.refresh(task)
    return task


def update_task_progress(
    session: Session,
    task_id: str,
    *,
    progress: int | None = None,
    current_step: str | None = None,
    output_dir: str | None = None,
) -> ResearchTask:
    task = get_task(session, task_id)
    if progress is not None:
        clamped = max(0, min(progress, 99))
        task.progress = max(task.progress, clamped)
    if current_step is not None:
        task.current_step = current_step[:255]
    if output_dir is not None:
        task.output_dir = output_dir
    task.updated_at = utcnow()
    session.commit()
    session.refresh(task)
    return task


def mark_task_success(
    session: Session, task_id: str, result: str | None
) -> ResearchTask:
    task = get_task(session, task_id)
    task.status = TaskStatus.SUCCESS.value
    task.progress = 100
    task.current_step = "任务执行完成"
    task.result = result
    task.error_message = None
    task.finished_at = utcnow()
    task.updated_at = utcnow()
    session.commit()
    session.refresh(task)
    return task


def mark_task_failed(
    session: Session, task_id: str, error_message: str
) -> ResearchTask:
    task = get_task(session, task_id)
    task.status = TaskStatus.FAILED.value
    task.current_step = "任务执行失败"
    task.error_message = error_message
    task.finished_at = utcnow()
    task.updated_at = utcnow()
    session.commit()
    session.refresh(task)
    return task


def mark_task_cancelling(session: Session, task_id: str) -> ResearchTask:
    task = get_task(session, task_id)
    if task.status in TERMINAL_TASK_STATUSES:
        return task
    task.status = TaskStatus.CANCELLING.value
    task.current_step = "正在取消任务"
    task.updated_at = utcnow()
    session.commit()
    session.refresh(task)
    return task


def mark_task_cancelled(session: Session, task_id: str) -> ResearchTask:
    task = get_task(session, task_id)
    task.status = TaskStatus.CANCELLED.value
    task.current_step = "任务已取消"
    task.finished_at = utcnow()
    task.updated_at = utcnow()
    session.commit()
    session.refresh(task)
    return task


def add_event(
    session: Session,
    task_id: str,
    *,
    event_type: str,
    message: str,
    payload: dict[str, Any] | None = None,
    agent_name: str | None = None,
    tool_name: str | None = None,
) -> TaskEvent:
    event = TaskEvent(
        task_id=task_id,
        event_type=event_type,
        message=message,
        payload=payload or {},
        agent_name=agent_name,
        tool_name=tool_name,
    )
    session.add(event)
    session.commit()
    session.refresh(event)
    return event


def list_events(session: Session, task_id: str) -> list[TaskEvent]:
    get_task(session, task_id)
    return list(
        session.scalars(
            select(TaskEvent)
            .where(TaskEvent.task_id == task_id)
            .order_by(TaskEvent.created_at.asc(), TaskEvent.id.asc())
        )
    )


def list_events_for_tasks(
    session: Session, task_ids: Sequence[str]
) -> dict[str, list[TaskEvent]]:
    grouped: dict[str, list[TaskEvent]] = {task_id: [] for task_id in task_ids}
    if not task_ids:
        return grouped
    events = list(
        session.scalars(
            select(TaskEvent)
            .where(TaskEvent.task_id.in_(list(task_ids)))
            .order_by(TaskEvent.created_at.asc(), TaskEvent.id.asc())
        )
    )
    for event in events:
        grouped.setdefault(event.task_id, []).append(event)
    return grouped


def upsert_task_metric(
    session: Session,
    task_id: str,
    metrics: dict[str, Any],
) -> TaskMetric:
    """持久化或更新单次任务的观测指标快照。"""
    get_task(session, task_id)
    record = session.get(TaskMetric, task_id)
    if record is None:
        record = TaskMetric(task_id=task_id)
        session.add(record)

    record.llm_calls = int(metrics.get("llm_calls", 0) or 0)
    record.prompt_tokens = int(metrics.get("prompt_tokens", 0) or 0)
    record.cached_tokens = int(metrics.get("cached_tokens", 0) or 0)
    record.completion_tokens = int(metrics.get("completion_tokens", 0) or 0)
    record.estimated_cost = float(metrics.get("estimated_cost", 0.0) or 0.0)
    record.latency_ms = int(metrics.get("latency_ms", 0) or 0)
    record.subagent_calls = dict(metrics.get("subagent_calls") or {})
    record.tool_calls = dict(metrics.get("tool_calls") or {})
    record.tool_errors = dict(metrics.get("tool_errors") or {})
    record.model_breakdown = dict(metrics.get("model_breakdown") or {})
    trace_file = metrics.get("trace_file")
    record.trace_file = str(trace_file)[:1024] if trace_file else None
    record.updated_at = utcnow()
    session.commit()
    session.refresh(record)
    return record


def get_task_metric(session: Session, task_id: str) -> TaskMetric | None:
    return session.get(TaskMetric, task_id)


def list_metrics_for_tasks(
    session: Session, task_ids: Sequence[str]
) -> dict[str, TaskMetric]:
    if not task_ids:
        return {}
    metrics = list(
        session.scalars(
            select(TaskMetric).where(TaskMetric.task_id.in_(list(task_ids)))
        )
    )
    return {m.task_id: m for m in metrics}
