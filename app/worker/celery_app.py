"""
Celery application for DeepSearch background workers.
"""

from celery import Celery

from app.core.config import settings

celery_app = Celery(
    "deepsearch_agents",
    broker=settings.redis_broker_url,
    include=["app.worker.tasks"],
)

celery_app.conf.update(
    task_ignore_result=True,
    task_track_started=True,
    task_time_limit=settings.celery_task_time_limit,
    task_soft_time_limit=settings.celery_task_soft_time_limit,
    task_always_eager=settings.celery_task_always_eager,
    worker_prefetch_multiplier=1,
    timezone="Asia/Shanghai",
)
