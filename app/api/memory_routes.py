"""跨会话长期记忆管理 REST API 路由。"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from app.memory.long_term_memory import (
    add_manual_memory,
    delete_all_memories,
    delete_memory,
    list_memories,
    resolve_user_id,
    search_memories,
)

router = APIRouter(prefix="/api/memories", tags=["memories"])


class MemoryCreateRequest(BaseModel):
    """手动新增长期记忆请求体。"""

    content: str = Field(..., description="要写入长期记忆的文本内容")
    user_id: str | None = Field(default=None, description="用户标识，缺省使用系统默认用户")
    metadata: dict[str, Any] | None = Field(default=None, description="可选附加元数据")


class MemoryItemResponse(BaseModel):
    """单条长期记忆响应模型。"""

    id: str
    memory: str
    score: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str | None = None
    updated_at: str | None = None


class MemoryListResponse(BaseModel):
    """长期记忆列表/检索响应模型。"""

    user_id: str
    memories: list[MemoryItemResponse]
    count: int


@router.get("", response_model=MemoryListResponse)
def get_memories(
    user_id: str | None = Query(default=None, description="用户标识"),
    query: str | None = Query(default=None, description="语义检索关键词；不传则返回列表"),
    limit: int = Query(default=50, ge=1, le=500, description="返回数量上限"),
) -> MemoryListResponse:
    """查询指定用户的长期记忆列表，或在传入 query 时执行语义检索。"""
    resolved_uid = resolve_user_id(user_id)
    cleaned_query = (query or "").strip() if query is not None else ""
    if cleaned_query:
        items = search_memories(cleaned_query, user_id=resolved_uid, limit=limit)
    else:
        items = list_memories(user_id=resolved_uid, limit=limit)
    return MemoryListResponse(
        user_id=resolved_uid,
        memories=[MemoryItemResponse(**item) for item in items],
        count=len(items),
    )


@router.post("")
def create_memory(payload: MemoryCreateRequest) -> dict[str, Any]:
    """手动新增一条长期记忆。"""
    cleaned_content = (payload.content or "").strip()
    if not cleaned_content:
        raise HTTPException(status_code=400, detail="记忆内容不能为空")

    resolved_uid = resolve_user_id(payload.user_id)
    result = add_manual_memory(
        cleaned_content,
        user_id=resolved_uid,
        metadata=payload.metadata,
    )
    return {
        "status": "skipped" if result.get("skipped") else "ok",
        "user_id": resolved_uid,
        "skipped": bool(result.get("skipped", False)),
        "result": result,
    }


@router.delete("/{memory_id}")
def remove_memory(memory_id: str) -> dict[str, Any]:
    """按 ID 删除单条长期记忆。"""
    cleaned_id = (memory_id or "").strip()
    if not cleaned_id:
        raise HTTPException(status_code=400, detail="memory_id 不能为空")

    deleted = delete_memory(cleaned_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"记忆不存在或删除失败: {cleaned_id}")
    return {
        "status": "deleted",
        "memory_id": cleaned_id,
        "deleted": True,
    }


@router.delete("")
def clear_memories(
    user_id: str | None = Query(default=None, description="要清空记忆的用户标识"),
) -> dict[str, Any]:
    """清空指定用户的全部长期记忆。"""
    resolved_uid = resolve_user_id(user_id)
    deleted = delete_all_memories(user_id=resolved_uid)
    return {
        "status": "deleted" if deleted else "skipped",
        "user_id": resolved_uid,
        "deleted": deleted,
    }
