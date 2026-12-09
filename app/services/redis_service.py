"""
Redis helpers for cancellation flags and cross-process task event delivery.
"""

import json
from typing import Any

from redis import Redis

from app.core.config import settings


_redis_client: Redis | None = None


def get_redis_client() -> Redis:
    global _redis_client
    if _redis_client is None:
        _redis_client = Redis.from_url(settings.redis_url, decode_responses=True)
    return _redis_client


def cancel_key(task_id: str) -> str:
    return f"cancel:{task_id}"


def request_cancel(task_id: str) -> None:
    get_redis_client().set(cancel_key(task_id), "1", ex=3600)


def clear_cancel(task_id: str) -> None:
    get_redis_client().delete(cancel_key(task_id))


def is_cancel_requested(task_id: str) -> bool:
    return bool(get_redis_client().get(cancel_key(task_id)))


def publish_task_event(message: dict[str, Any]) -> None:
    get_redis_client().publish(settings.task_event_channel, json.dumps(message))
