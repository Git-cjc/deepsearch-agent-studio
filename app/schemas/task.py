"""
Pydantic schemas for task/thread APIs and WebSocket-compatible events.
"""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict

from app.db.models import ResearchTask, TaskEvent, TaskMetric


class TaskCreateRequest(BaseModel):
    query: str
    thread_id: str | None = None
    user_id: str | None = None


class TaskCreateResponse(BaseModel):
    task_id: str
    thread_id: str
    status: str


class TaskMetricResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    task_id: str
    llm_calls: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cache_hit_rate: float = 0.0
    estimated_cost: float = 0.0
    latency_ms: int = 0
    subagent_calls: dict[str, int] = {}
    tool_calls: dict[str, int] = {}
    tool_errors: dict[str, int] = {}
    model_breakdown: dict[str, dict[str, Any]] = {}
    trace_file: str | None = None


class TaskResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    task_id: str
    thread_id: str
    query: str
    status: str
    progress: int
    current_step: str | None
    result: str | None
    error_message: str | None
    output_dir: str | None
    celery_task_id: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    updated_at: datetime
    metrics: TaskMetricResponse | None = None


class TaskListResponse(BaseModel):
    tasks: list[TaskResponse]


class MonitorEventResponse(BaseModel):
    type: str = "monitor_event"
    task_id: str | None = None
    event: str
    message: str
    data: dict[str, Any]
    timestamp: str


class TaskEventsResponse(BaseModel):
    events: list[MonitorEventResponse]


class CancelTaskResponse(BaseModel):
    task_id: str
    status: str
    thread_id: str


class ThreadSummaryResponse(BaseModel):
    thread_id: str
    title: str
    turn_count: int
    latest_task_id: str
    latest_status: str
    created_at: datetime
    updated_at: datetime


class ThreadListResponse(BaseModel):
    threads: list[ThreadSummaryResponse]


class ThreadTurnResponse(BaseModel):
    task: TaskResponse
    events: list[MonitorEventResponse]


class ThreadDetailResponse(BaseModel):
    thread_id: str
    turns: list[ThreadTurnResponse]


def metric_to_response(metric: TaskMetric | None) -> TaskMetricResponse | None:
    if metric is None:
        return None
    prompt = int(metric.prompt_tokens or 0)
    cached = int(metric.cached_tokens or 0)
    completion = int(metric.completion_tokens or 0)
    hit_rate = round(cached / prompt, 4) if prompt > 0 else 0.0
    return TaskMetricResponse(
        task_id=metric.task_id,
        llm_calls=int(metric.llm_calls or 0),
        prompt_tokens=prompt,
        cached_tokens=cached,
        completion_tokens=completion,
        total_tokens=prompt + completion,
        cache_hit_rate=hit_rate,
        estimated_cost=round(float(metric.estimated_cost or 0.0), 6),
        latency_ms=int(metric.latency_ms or 0),
        subagent_calls=dict(metric.subagent_calls or {}),
        tool_calls=dict(metric.tool_calls or {}),
        tool_errors=dict(metric.tool_errors or {}),
        model_breakdown=dict(metric.model_breakdown or {}),
        trace_file=metric.trace_file,
    )


def task_to_response(
    task: ResearchTask,
    metric: TaskMetric | None = None,
) -> TaskResponse:
    return TaskResponse(
        task_id=task.id,
        thread_id=task.thread_id,
        query=task.query,
        status=task.status,
        progress=task.progress,
        current_step=task.current_step,
        result=task.result,
        error_message=task.error_message,
        output_dir=task.output_dir,
        celery_task_id=task.celery_task_id,
        created_at=task.created_at,
        started_at=task.started_at,
        finished_at=task.finished_at,
        updated_at=task.updated_at,
        metrics=metric_to_response(metric),
    )


def event_to_monitor_message(event: TaskEvent) -> MonitorEventResponse:
    payload = dict(event.payload or {})
    return MonitorEventResponse(
        task_id=event.task_id,
        event=event.event_type,
        message=event.message,
        data=payload,
        timestamp=event.created_at.isoformat(),
    )
