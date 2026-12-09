"""
Task event persistence and broadcast service.
"""

from typing import Any

from sqlalchemy.orm import Session

from app.db.models import ResearchTask
from app.repositories import task_repository
from app.schemas.task import event_to_monitor_message
from app.services.redis_service import publish_task_event


def record_event(
    session: Session,
    task_id: str,
    *,
    thread_id: str | None = None,
    event_type: str,
    message: str,
    payload: dict[str, Any] | None = None,
    agent_name: str | None = None,
    tool_name: str | None = None,
    publish: bool = True,
) -> dict[str, Any]:
    event = task_repository.add_event(
        session,
        task_id,
        event_type=event_type,
        message=message,
        payload=payload,
        agent_name=agent_name,
        tool_name=tool_name,
    )
    monitor_message = event_to_monitor_message(event).model_dump()
    if publish:
        effective_thread_id = thread_id
        if effective_thread_id is None:
            task = session.get(ResearchTask, task_id)
            effective_thread_id = task.thread_id if task is not None else task_id
        try:
            publish_task_event(
                {
                    "task_id": task_id,
                    "thread_id": effective_thread_id,
                    "message": monitor_message,
                }
            )
        except Exception as exc:
            print(f"[TaskEvents] Redis publish failed: {exc}")
    return monitor_message
