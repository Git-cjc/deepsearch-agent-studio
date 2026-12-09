"""知识库文档与高频题库在线管理 REST API 路由。"""

from __future__ import annotations

import importlib
import re
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile
from pydantic import ValidationError

from app.schemas.knowledge_admin import (
    KBCollectionsResponse,
    KBDeleteResponse,
    KBDocumentListResponse,
    KBIngestResponse,
    KBTextIngestRequest,
    QuestionCreateRequest,
    QuestionDeleteResponse,
    QuestionImportRequest,
    QuestionImportResponse,
    QuestionListResponse,
    QuestionMutationResponse,
    QuestionUpdateRequest,
)
from app.services import question_admin_service
from app.services.question_admin_service import (
    QuestionAdminError,
    QuestionNotFoundError,
    QuestionValidationError,
)

router = APIRouter(tags=["knowledge_admin"])

MAX_KB_UPLOAD_BYTES = 20 * 1024 * 1024
ALLOWED_KB_UPLOAD_EXTENSIONS = {".md", ".txt", ".pdf", ".docx"}
ALLOWED_QUESTION_IMPORT_EXTENSIONS = {".csv", ".md", ".markdown", ".txt"}


def _get_knowledge_admin_service() -> Any:
    """延迟加载知识库管理服务模块，便于测试替换与解耦启动顺序。"""
    try:
        return importlib.import_module("app.services.knowledge_admin_service")
    except ImportError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"知识库管理服务暂不可用：{exc}",
        ) from exc


def _validate_safe_segment(value: str, field_label: str) -> str:
    cleaned = (value or "").strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail=f"{field_label}不能为空")
    if (
        cleaned in {".", ".."}
        or ".." in cleaned
        or "/" in cleaned
        or "\\" in cleaned
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned)
    ):
        raise HTTPException(
            status_code=400,
            detail=f"非法的{field_label}：禁止包含路径分隔符、控制字符或 ..",
        )
    return cleaned


def _validate_upload_filename(
    raw_filename: str | None,
    allowed_extensions: set[str],
) -> tuple[str, str]:
    raw = (raw_filename or "").strip()
    if (
        not raw
        or raw.endswith(("/", "\\"))
        or ".." in raw
        or "/" in raw
        or "\\" in raw
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw)
    ):
        raise HTTPException(status_code=400, detail="非法文件名：禁止包含路径或控制字符")
    cleaned = Path(raw).name
    if not cleaned or cleaned in {".", ".."}:
        raise HTTPException(status_code=400, detail="非法文件名")
    ext = Path(cleaned).suffix.lower()
    if ext not in allowed_extensions:
        allowed = ", ".join(sorted(allowed_extensions))
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件后缀 '{ext or '无后缀'}'，仅支持：{allowed}",
        )
    return cleaned, ext


async def _read_upload_bytes(upload: UploadFile, max_bytes: int = MAX_KB_UPLOAD_BYTES) -> bytes:
    chunks: list[bytes] = []
    total = 0
    try:
        while True:
            chunk = await upload.read(64 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"文件超过单文件最大大小限制（{max_bytes // (1024 * 1024)}MB）",
                )
            chunks.append(chunk)
    finally:
        await upload.close()
    raw = b"".join(chunks)
    if not raw:
        raise HTTPException(status_code=400, detail="上传文件内容不能为空")
    return raw


def _parse_linked_codes(raw: str | None) -> list[str]:
    if not raw or not raw.strip():
        return []
    tokens = [
        tok.strip()
        for tok in re.split(r"[,，;；\s]+", raw.strip())
        if tok.strip()
    ]
    return tokens


def _map_kb_service_error(exc: Exception) -> HTTPException:
    if isinstance(exc, HTTPException):
        return exc
    if isinstance(exc, (LookupError, FileNotFoundError)):
        return HTTPException(status_code=404, detail=str(exc) or "目标文档不存在")
    if isinstance(exc, ValueError):
        msg = str(exc)
        if "不存在" in msg:
            return HTTPException(status_code=404, detail=msg)
        return HTTPException(status_code=400, detail=msg)
    return HTTPException(status_code=500, detail=f"知识库操作失败：{exc}")


def _map_question_service_error(exc: Exception) -> HTTPException:
    if isinstance(exc, HTTPException):
        return exc
    if isinstance(exc, QuestionNotFoundError):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, QuestionValidationError):
        return HTTPException(status_code=400, detail=str(exc))
    if isinstance(exc, QuestionAdminError):
        return HTTPException(status_code=500, detail=str(exc))
    return HTTPException(status_code=500, detail=f"题库操作失败：{exc}")


# =====================================================================
# 1. 知识库文档管理（/api/kb/*）
# =====================================================================


@router.get("/api/kb/collections", response_model=KBCollectionsResponse)
def get_kb_collections():
    kb_service = _get_knowledge_admin_service()
    try:
        return kb_service.list_kb_collections()
    except Exception as exc:
        raise _map_kb_service_error(exc) from exc


@router.get("/api/kb/documents", response_model=KBDocumentListResponse)
def get_kb_documents(
    kb_name: str | None = Query(default=None),
    q: str | None = Query(default=None),
):
    kb_service = _get_knowledge_admin_service()
    try:
        return kb_service.list_kb_documents(kb_name=kb_name, q=q)
    except Exception as exc:
        raise _map_kb_service_error(exc) from exc


@router.post("/api/kb/documents", response_model=KBIngestResponse)
async def upload_kb_document(
    file: UploadFile = File(...),
    kb_name: str = Form(...),
    title: str | None = Form(default=None),
    sub_category: str = Form(default="在线上传"),
    source_type: str = Form(default="在线上传"),
    linked_question_codes: str | None = Form(default=None),
):
    safe_filename, _ext = _validate_upload_filename(
        file.filename, ALLOWED_KB_UPLOAD_EXTENSIONS
    )
    safe_kb = _validate_safe_segment(kb_name, "知识库专题名称")
    safe_sub = _validate_safe_segment(sub_category or "在线上传", "二级分类")
    raw_bytes = await _read_upload_bytes(file)
    linked_codes = _parse_linked_codes(linked_question_codes)

    kb_service = _get_knowledge_admin_service()
    try:
        return kb_service.ingest_kb_file(
            filename=safe_filename,
            raw_bytes=raw_bytes,
            kb_name=safe_kb,
            title=title.strip() if title and title.strip() else None,
            sub_category=safe_sub,
            source_type=(source_type or "在线上传").strip() or "在线上传",
            linked_question_codes=linked_codes or None,
        )
    except Exception as exc:
        raise _map_kb_service_error(exc) from exc


@router.post("/api/kb/documents/text", response_model=KBIngestResponse)
def ingest_kb_document_text(payload: KBTextIngestRequest):
    safe_kb = _validate_safe_segment(payload.kb_name, "知识库专题名称")
    safe_sub = _validate_safe_segment(payload.sub_category or "研搜沉淀", "二级分类")
    safe_filename: str | None = None
    if payload.filename is not None and payload.filename.strip():
        safe_filename = _validate_safe_segment(payload.filename, "文件名")

    kb_service = _get_knowledge_admin_service()
    try:
        return kb_service.ingest_kb_text(
            kb_name=safe_kb,
            title=payload.title.strip(),
            content=payload.content,
            sub_category=safe_sub,
            source_type=(payload.source_type or "AI研搜沉淀").strip() or "AI研搜沉淀",
            filename=safe_filename,
            linked_question_codes=payload.linked_question_codes or None,
        )
    except Exception as exc:
        raise _map_kb_service_error(exc) from exc


@router.delete("/api/kb/documents/{note_id}", response_model=KBDeleteResponse)
def remove_kb_document(note_id: int):
    if note_id <= 0:
        raise HTTPException(status_code=400, detail="无效的 note_id：必须为正整数")
    kb_service = _get_knowledge_admin_service()
    try:
        return kb_service.delete_kb_document(note_id)
    except Exception as exc:
        raise _map_kb_service_error(exc) from exc


# =====================================================================
# 2. 高频题库表管理（/api/questions/*）
# =====================================================================


@router.get("/api/questions", response_model=QuestionListResponse)
def get_questions(
    category: str | None = Query(default=None),
    company: str | None = Query(default=None),
    has_note_answer: int | None = Query(default=None, ge=0, le=1),
    q: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
):
    try:
        return question_admin_service.list_questions(
            category=category,
            company=company,
            has_note_answer=has_note_answer,
            q=q,
            limit=limit,
            offset=offset,
        )
    except Exception as exc:
        raise _map_question_service_error(exc) from exc


@router.post("/api/questions", response_model=QuestionMutationResponse)
def create_question_api(payload: QuestionCreateRequest):
    try:
        return question_admin_service.create_question(payload.model_dump())
    except Exception as exc:
        raise _map_question_service_error(exc) from exc


@router.patch(
    "/api/questions/{question_code}", response_model=QuestionMutationResponse
)
def update_question_api(question_code: str, payload: QuestionUpdateRequest):
    try:
        return question_admin_service.update_question(
            question_code, payload.model_dump(exclude_unset=True)
        )
    except Exception as exc:
        raise _map_question_service_error(exc) from exc


@router.delete(
    "/api/questions/{question_code}", response_model=QuestionDeleteResponse
)
def delete_question_api(question_code: str):
    try:
        return question_admin_service.delete_question(question_code)
    except Exception as exc:
        raise _map_question_service_error(exc) from exc


@router.post("/api/questions/import", response_model=QuestionImportResponse)
async def import_questions_api(request: Request):
    content_type = (request.headers.get("content-type") or "").lower()

    if "multipart/form-data" in content_type:
        form = await request.form()
        upload = form.get("file")
        if upload is None or not hasattr(upload, "read"):
            raise HTTPException(
                status_code=400, detail="请通过 multipart 表单字段 file 上传 .csv 或 .md 文件"
            )
        safe_name, ext = _validate_upload_filename(
            getattr(upload, "filename", None), ALLOWED_QUESTION_IMPORT_EXTENSIONS
        )
        raw_bytes = await _read_upload_bytes(upload)  # type: ignore[arg-type]
        try:
            content_text = raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            try:
                content_text = raw_bytes.decode("gb18030")
            except UnicodeDecodeError as exc:
                raise HTTPException(
                    status_code=400,
                    detail=f"文件 '{safe_name}' 编码不支持，请使用 UTF-8 编码",
                ) from exc

        explicit_fmt = str(form.get("format") or "").strip().lower()
        if explicit_fmt in {"csv", "markdown"}:
            fmt = explicit_fmt
        elif ext == ".csv":
            fmt = "csv"
        elif ext in {".md", ".markdown"}:
            fmt = "markdown"
        else:
            fmt = "markdown" if "|" in content_text else "csv"
    else:
        try:
            raw_json = await request.json()
        except Exception as exc:
            raise HTTPException(
                status_code=400, detail="请求体必须为合法 JSON 或 multipart/form-data"
            ) from exc
        try:
            parsed_req = QuestionImportRequest.model_validate(raw_json)
        except ValidationError as exc:
            raise HTTPException(
                status_code=400, detail=f"导入参数校验失败：{exc.errors()[0]['msg']}"
            ) from exc
        fmt = parsed_req.format
        content_text = parsed_req.content

    try:
        return question_admin_service.import_questions(fmt, content_text)
    except Exception as exc:
        raise _map_question_service_error(exc) from exc
