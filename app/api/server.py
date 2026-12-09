"""
FastAPI API layer for durable DeepAgents tasks and multi-turn threads.

The API process creates and queries persistent task/thread records, accepts
validated uploads, serves generated files, and forwards monitor events to
WebSocket clients. Long-running Agent execution is handled by Celery workers.
"""

import asyncio
import inspect
import json
import re
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, List

import redis.asyncio as redis_async
import uvicorn
from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.api.knowledge_routes import router as knowledge_router
from app.api.memory_routes import router as memory_router
from app.api.monitor import manager
from app.core.config import settings
from app.db.models import TaskStatus
from app.db.session import get_db_session
from app.repositories import task_repository
from app.schemas.task import (
    CancelTaskResponse,
    TaskCreateRequest,
    TaskCreateResponse,
    TaskEventsResponse,
    TaskListResponse,
    TaskMetricResponse,
    ThreadDetailResponse,
    ThreadListResponse,
    ThreadSummaryResponse,
    ThreadTurnResponse,
    event_to_monitor_message,
    metric_to_response,
    task_to_response,
)
from app.services.redis_service import request_cancel

THREAD_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
MAX_UPLOAD_FILES = 10
MAX_UPLOAD_FILE_BYTES = 20 * 1024 * 1024
UPLOAD_CHUNK_SIZE = 64 * 1024
ALLOWED_UPLOAD_EXTENSIONS = {
    ".md",
    ".txt",
    ".pdf",
    ".docx",
    ".xlsx",
    ".xls",
    ".csv",
}


def _validate_thread_id(thread_id: str) -> str:
    if not THREAD_ID_PATTERN.fullmatch(thread_id):
        raise HTTPException(
            status_code=400,
            detail="无效的 thread_id：仅允许 1-64 位字母、数字、下划线或短横线",
        )
    return thread_id


def _validate_user_id(user_id: str | None) -> str | None:
    if user_id is None or user_id == "":
        return None
    if not THREAD_ID_PATTERN.fullmatch(user_id):
        raise HTTPException(
            status_code=400,
            detail="无效的 user_id：仅允许 1-64 位字母、数字、下划线或短横线",
        )
    return user_id


def _sanitize_upload_filename(raw_filename: str | None) -> str:
    raw = raw_filename or ""
    if raw.endswith(("/", "\\")) or any(
        ord(ch) < 32 or ord(ch) == 127 for ch in raw
    ):
        raise HTTPException(status_code=400, detail="非法文件名")
    cleaned = Path(raw).name
    if (
        not cleaned
        or cleaned in {".", ".."}
        or "/" in cleaned
        or "\\" in cleaned
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned)
    ):
        raise HTTPException(status_code=400, detail="非法文件名")

    ext = Path(cleaned).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_UPLOAD_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件类型: {ext or '无后缀'}（仅允许 {allowed}）",
        )
    return cleaned


async def _dispatch_worker_event(event: dict[str, Any]) -> None:
    """
    Forward a single Redis Pub/Sub worker event to both thread_id and task_id
    WebSocket channels, deduplicating when both identifiers are equal.
    """
    message = event.get("message")
    if not isinstance(message, dict):
        return

    targets: list[str] = []
    for key in ("thread_id", "task_id"):
        target = event.get(key)
        if isinstance(target, str) and target and target not in targets:
            targets.append(target)

    for target in targets:
        await manager.send_to_thread(message, target)


async def _listen_for_worker_events() -> None:
    """
    Forward Redis-published worker events to WebSocket clients in this API process.
    """
    while True:
        try:
            redis_client = redis_async.from_url(settings.redis_url, decode_responses=True)
            pubsub = redis_client.pubsub()
            await pubsub.subscribe(settings.task_event_channel)
            print(f"[Server] Listening Redis channel: {settings.task_event_channel}")

            async for raw_message in pubsub.listen():
                if raw_message.get("type") != "message":
                    continue
                try:
                    event = json.loads(raw_message["data"])
                    if isinstance(event, dict):
                        await _dispatch_worker_event(event)
                except Exception as exc:
                    print(f"[Server] Redis event parse failed: {exc}")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            print(f"[Server] Redis listener failed: {exc}")
            await asyncio.sleep(2)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    loop = asyncio.get_running_loop()
    manager.set_loop(loop)
    listener_task = asyncio.create_task(_listen_for_worker_events())
    print(f"[Server] WebSocket Manager bound to loop: {id(loop)}")
    try:
        yield
    finally:
        listener_task.cancel()
        try:
            await listener_task
        except asyncio.CancelledError:
            pass


current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent

app = FastAPI(title="DeepAgents API", lifespan=lifespan)

output_dir = project_root / "output"
output_dir.mkdir(exist_ok=True)

updated_dir = project_root / "updated"
updated_dir.mkdir(exist_ok=True)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(knowledge_router)
app.include_router(memory_router)


def _enqueue_task(task_id: str, user_id: str | None = None) -> str | None:
    from app.worker.tasks import run_research_task

    if user_id is None:
        celery_result = run_research_task.delay(task_id)
    else:
        celery_result = run_research_task.delay(task_id, user_id=user_id)
    return getattr(celery_result, "id", None)


def _create_task(
    request: TaskCreateRequest,
    db: Session,
) -> TaskCreateResponse:
    thread_id = _validate_thread_id(request.thread_id or str(uuid.uuid4()))
    user_id = _validate_user_id(request.user_id)

    active_task = task_repository.get_active_task_for_thread(db, thread_id)
    if active_task is not None:
        raise HTTPException(
            status_code=409,
            detail=f"当前会话已有正在执行的任务（{active_task.id}），请等待完成或先取消后再提交",
        )

    task_id = str(uuid.uuid4())
    task = task_repository.create_task(db, task_id, thread_id, request.query)

    enqueue_sig = inspect.signature(_enqueue_task)
    if "user_id" in enqueue_sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD
        for p in enqueue_sig.parameters.values()
    ):
        celery_task_id = _enqueue_task(task.id, user_id=user_id)
    else:
        celery_task_id = _enqueue_task(task.id)
    if celery_task_id:
        task.celery_task_id = celery_task_id
        db.commit()
        db.refresh(task)

    return TaskCreateResponse(
        task_id=task.id,
        thread_id=task.thread_id,
        status=task.status,
    )


@app.post("/api/tasks", response_model=TaskCreateResponse)
def create_task(
    request: TaskCreateRequest,
    db: Session = Depends(get_db_session),
):
    try:
        return _create_task(request, db)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"创建任务失败: {exc}") from exc


@app.get("/api/tasks", response_model=TaskListResponse)
def list_tasks(db: Session = Depends(get_db_session)):
    tasks = task_repository.list_tasks(db, settings.task_list_limit)
    metrics_by_task = task_repository.list_metrics_for_tasks(
        db, [task.id for task in tasks]
    )
    return TaskListResponse(
        tasks=[
            task_to_response(task, metrics_by_task.get(task.id)) for task in tasks
        ]
    )


@app.get("/api/tasks/{task_id}")
def get_task(task_id: str, db: Session = Depends(get_db_session)):
    try:
        task = task_repository.get_task(db, task_id)
        metric = task_repository.get_task_metric(db, task_id)
        return task_to_response(task, metric)
    except task_repository.TaskNotFoundError as exc:
        raise HTTPException(status_code=404, detail="任务不存在") from exc


@app.get("/api/tasks/{task_id}/metrics", response_model=TaskMetricResponse)
def get_task_metrics_api(task_id: str, db: Session = Depends(get_db_session)):
    try:
        task_repository.get_task(db, task_id)
    except task_repository.TaskNotFoundError as exc:
        raise HTTPException(status_code=404, detail="任务不存在") from exc
    metric = task_repository.get_task_metric(db, task_id)
    if metric is None:
        return TaskMetricResponse(task_id=task_id)
    return metric_to_response(metric)


@app.get("/api/tasks/{task_id}/events", response_model=TaskEventsResponse)
def get_task_events(task_id: str, db: Session = Depends(get_db_session)):
    try:
        events = task_repository.list_events(db, task_id)
        return TaskEventsResponse(
            events=[event_to_monitor_message(event) for event in events]
        )
    except task_repository.TaskNotFoundError as exc:
        raise HTTPException(status_code=404, detail="任务不存在") from exc


@app.post("/api/tasks/{task_id}/cancel", response_model=CancelTaskResponse)
def cancel_research_task(task_id: str, db: Session = Depends(get_db_session)):
    try:
        task = task_repository.mark_task_cancelling(db, task_id)
        if task.status not in {
            TaskStatus.SUCCESS.value,
            TaskStatus.FAILED.value,
            TaskStatus.CANCELLED.value,
        }:
            request_cancel(task_id)
        return CancelTaskResponse(
            task_id=task.id,
            thread_id=task.thread_id,
            status=task.status,
        )
    except task_repository.TaskNotFoundError as exc:
        raise HTTPException(status_code=404, detail="任务不存在") from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"取消任务失败: {exc}") from exc


@app.get("/api/threads", response_model=ThreadListResponse)
def list_threads(db: Session = Depends(get_db_session)):
    threads = task_repository.list_threads(db, settings.task_list_limit)
    return ThreadListResponse(
        threads=[ThreadSummaryResponse(**item) for item in threads]
    )


@app.get("/api/threads/{thread_id}", response_model=ThreadDetailResponse)
def get_thread_detail(thread_id: str, db: Session = Depends(get_db_session)):
    _validate_thread_id(thread_id)
    tasks = task_repository.list_tasks_by_thread(db, thread_id)
    if not tasks:
        raise HTTPException(status_code=404, detail="会话不存在")

    events_by_task = task_repository.list_events_for_tasks(
        db, [task.id for task in tasks]
    )
    metrics_by_task = task_repository.list_metrics_for_tasks(
        db, [task.id for task in tasks]
    )
    turns = [
        ThreadTurnResponse(
            task=task_to_response(task, metrics_by_task.get(task.id)),
            events=[
                event_to_monitor_message(event)
                for event in events_by_task.get(task.id, [])
            ],
        )
        for task in tasks
    ]
    return ThreadDetailResponse(thread_id=thread_id, turns=turns)


@app.post("/api/upload")
async def upload_files(
    files: List[UploadFile] = File(...), thread_id: str = Form(...)
):
    _validate_thread_id(thread_id)

    if not files:
        raise HTTPException(status_code=400, detail="请至少上传一个文件")
    if len(files) > MAX_UPLOAD_FILES:
        raise HTTPException(
            status_code=400,
            detail=f"单次最多上传 {MAX_UPLOAD_FILES} 个文件",
        )

    validated_files: list[tuple[UploadFile, str]] = [
        (file, _sanitize_upload_filename(file.filename)) for file in files
    ]

    updated_root = updated_dir.resolve()
    target_dir = (updated_root / f"session_{thread_id}").resolve()
    if not target_dir.is_relative_to(updated_root):
        raise HTTPException(status_code=400, detail="无效的 thread_id")
    target_dir.mkdir(parents=True, exist_ok=True)

    saved_files: list[str] = []
    for file, safe_name in validated_files:
        file_path = (target_dir / safe_name).resolve()
        if not file_path.is_relative_to(target_dir):
            raise HTTPException(status_code=400, detail="非法文件名")

        total_bytes = 0
        try:
            with file_path.open("wb") as buffer:
                while True:
                    chunk = await file.read(UPLOAD_CHUNK_SIZE)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > MAX_UPLOAD_FILE_BYTES:
                        raise HTTPException(
                            status_code=413,
                            detail=f"文件 {safe_name} 超过单文件 20MB 大小限制",
                        )
                    buffer.write(chunk)
        except Exception:
            file_path.unlink(missing_ok=True)
            raise
        finally:
            await file.close()

        saved_files.append(safe_name)

    return {"status": "uploaded", "files": saved_files}


@app.get("/api/download")
async def download_file(path: str):
    try:
        abs_path = Path(path).resolve()
        output_abs = output_dir.resolve()

        if not abs_path.is_relative_to(output_abs):
            return {"error": "拒绝访问: 只能下载输出目录下的文件"}
    except Exception:
        return {"error": "无效的路径参数"}

    if not abs_path.exists():
        return {"error": "文件不存在"}

    return FileResponse(abs_path, filename=abs_path.name)


@app.get("/api/files")
async def list_files(path: str):
    try:
        abs_path = Path(path).resolve()
        output_abs = output_dir.resolve()

        if not abs_path.is_relative_to(output_abs):
            return {"error": "拒绝访问: 只能访问输出目录下的文件"}
    except Exception as e:
        return {"error": f"路径无效: {e}"}

    if not abs_path.exists():
        return {"files": []}

    files = []
    try:
        for file_path in abs_path.rglob("*"):
            if file_path.is_file():
                stat = file_path.stat()
                files.append(
                    {
                        "name": file_path.name,
                        "type": "file",
                        "path": str(file_path),
                        "size": stat.st_size,
                        "mtime": stat.st_mtime,
                    }
                )
    except Exception as e:
        return {"error": str(e)}

    files.sort(key=lambda x: x.get("mtime", 0), reverse=True)
    return {"files": files}


@app.websocket("/ws/{thread_id}")
async def websocket_endpoint(websocket: WebSocket, thread_id: str):
    await manager.connect(websocket, thread_id)
    try:
        while True:
            data = await websocket.receive_text()
            await websocket.send_json({"type": "pong", "message": f"服务端已收到: {data}"})
    except WebSocketDisconnect:
        manager.disconnect(websocket, thread_id)
    except Exception as e:
        print(f"[WebSocket] 连接异常: {e}")
        manager.disconnect(websocket, thread_id)


if __name__ == "__main__":
    uvicorn.run("app.api.server:app", host="0.0.0.0", port=8000, reload=True)
