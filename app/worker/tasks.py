"""
Celery task entrypoints.
"""

import logging
from typing import Any

from app.memory.long_term_memory import add_turn_memory
from app.services.research_service import research_service
from app.worker.celery_app import celery_app

logger = logging.getLogger(__name__)


@celery_app.task(bind=True, max_retries=2, name="app.worker.tasks.run_research_task")
def run_research_task(
    self, task_id: str, user_id: str | None = None
) -> None:
    research_service.run(
        task_id,
        celery_task_id=self.request.id,
        user_id=user_id,
    )


@celery_app.task(
    bind=True,
    max_retries=1,
    name="app.worker.tasks.extract_long_term_memory_task",
)
def extract_long_term_memory_task(
    self,
    *,
    task_id: str,
    thread_id: str,
    user_id: str,
    query: str,
    answer: str,
) -> dict[str, Any] | None:
    """异步抽取单轮问答的跨会话长期记忆，失败仅记录日志而不抛出阻塞队列。"""
    try:
        return add_turn_memory(
            query=query,
            answer=answer,
            user_id=user_id,
            thread_id=thread_id,
            task_id=task_id,
        )
    except Exception as exc:
        logger.warning(
            "异步抽取长期记忆失败（task_id=%s, thread_id=%s, user_id=%s）: %s",
            task_id,
            thread_id,
            user_id,
            exc,
        )
        return {"skipped": True, "reason": f"error: {exc}"}
