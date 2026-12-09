"""在线知识库管理服务（文档上传/清洗/落盘、MySQL notes 联动、增量混合 RAG 索引与语义层刷新）。

安全与隔离约束：
1. 仅使用管理端 MySQL 写连接（`MYSQL_USER`/`MYSQL_PASSWORD`/`MYSQL_DATABASE`），
   与 Agent 只读账号 `AGENT_MYSQL_USER`（`deepsearch_ro`）严格隔离；
2. 全部用户输入的 `kb_name` / `sub_category` / `filename` 均经过路径段净化与沙箱二次校验，
   严禁目录穿越；
3. 文档入库经过 `quality_gate` 标题清洗与敏感片段（base64 图片 / 本地绝对路径）净化，
   并通过 `LocalHybridKnowledgeBase.upsert_document` / `delete_document` 做单文档增量索引更新。
"""

from __future__ import annotations

import io
import logging
import os
import re
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

from dotenv import find_dotenv, load_dotenv
from mysql.connector import connect as mysql_connect

from app.governance.quality_gate import (
    BASE64_LEAK_RE,
    FENCE_RE,
    LOCAL_URI_LEAK_RE,
    extract_clean_note_title,
    sanitize_note_title,
)
from app.governance.schema_semantics import (
    DEFAULT_SEMANTICS_PATH,
    build_schema_semantics,
    write_schema_semantics,
)
from app.rag.store import LocalHybridKnowledgeBase, get_knowledge_base

try:
    import docx
except ImportError:  # pragma: no cover
    docx = None

try:
    import pypdf
except ImportError:  # pragma: no cover
    pypdf = None

load_dotenv(find_dotenv())

logger = logging.getLogger("app.services.knowledge_admin_service")

SUPPORTED_KB_UPLOAD_EXTENSIONS: tuple[str, ...] = (".md", ".txt", ".pdf", ".docx")
MAX_KB_UPLOAD_BYTES: int = 20 * 1024 * 1024

_UNSAFE_SEGMENT_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_HEADING_COUNT_RE = re.compile(r"^#{2,3}\s+\S+")
_H1_LINE_RE = re.compile(r"^#\s+\S+")
_MARKDOWN_BASE64_IMG_RE = re.compile(
    r"!\[[^\]]*\]\(\s*data:image/[^)]+\)", re.IGNORECASE
)
_LOCAL_FILE_LINK_RE = re.compile(
    r"!\[[^\]]*\]\(\s*file:///[^)]+\)", re.IGNORECASE
)


class KnowledgeAdminError(ValueError):
    """知识库管理参数或格式校验异常（对应 HTTP 400）。"""


class KnowledgeDocumentNotFoundError(LookupError):
    """目标知识库文档不存在（对应 HTTP 404）。"""


def get_admin_mysql_config() -> dict[str, Any]:
    """构建管理端业务库写连接配置（严禁读取 AGENT_MYSQL_* 只读账号）。"""
    return {
        "host": os.getenv("MYSQL_HOST", "localhost").strip() or "localhost",
        "port": int(os.getenv("MYSQL_PORT", "3307")),
        "user": os.getenv("MYSQL_USER", "root").strip() or "root",
        "password": os.getenv("MYSQL_PASSWORD", "root"),
        "database": os.getenv("MYSQL_DATABASE", "deepsearch_business").strip()
        or "deepsearch_business",
        "charset": os.getenv("MYSQL_CHARSET", "utf8mb4").strip() or "utf8mb4",
        "collation": os.getenv("MYSQL_COLLATION", "utf8mb4_unicode_ci").strip()
        or "utf8mb4_unicode_ci",
    }


@contextmanager
def _open_business_db(conn: Any = None) -> Iterator[Any]:
    """打开管理端业务库连接；若调用方注入了外部连接则复用且不关闭。"""
    if conn is not None:
        yield conn
        return
    cfg = get_admin_mysql_config()
    connection = mysql_connect(**cfg)
    try:
        yield connection
    finally:
        connection.close()


def _sanitize_path_segment(raw: str, *, field_label: str, max_len: int = 60) -> str:
    """净化目录或文件名单段，彻底阻断路径穿越与非法字符。"""
    text = (raw or "").strip()
    if not text:
        raise KnowledgeAdminError(f"{field_label}不能为空。")
    if ".." in text or "/" in text or "\\" in text:
        raise KnowledgeAdminError(f"{field_label}包含非法路径字符：{raw!r}")
    cleaned = _UNSAFE_SEGMENT_CHARS_RE.sub("_", text)
    cleaned = re.sub(r"\s+", "_", cleaned).strip(" ._")
    if not cleaned or cleaned in {".", ".."}:
        raise KnowledgeAdminError(f"{field_label}格式非法：{raw!r}")
    return cleaned[:max_len]


def _sanitize_filename_stem(raw_name: str, fallback: str) -> str:
    """将文件名或标题转换为安全的 Markdown 文件主名（不含扩展名）。"""
    candidate = (raw_name or "").strip()
    if candidate:
        if ".." in candidate or "/" in candidate or "\\" in candidate:
            raise KnowledgeAdminError(f"文件名包含非法路径字符：{raw_name!r}")
        stem = Path(candidate).stem
    else:
        stem = fallback
    cleaned = _UNSAFE_SEGMENT_CHARS_RE.sub("_", stem)
    cleaned = re.sub(r"\s+", "_", cleaned).strip(" ._")
    if not cleaned:
        cleaned = _UNSAFE_SEGMENT_CHARS_RE.sub("_", fallback).strip(" ._") or "note"
    return cleaned[:80]


def _decode_text_bytes(raw_bytes: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise KnowledgeAdminError("无法按 UTF-8/GB18030 解码文本文件内容。")


def _convert_pdf_bytes_to_markdown(raw_bytes: bytes, fallback_title: str) -> str:
    if pypdf is None:
        raise KnowledgeAdminError("服务端未安装 pypdf，无法解析 PDF 文件。")
    try:
        reader = pypdf.PdfReader(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise KnowledgeAdminError(f"PDF 文件解析失败：{exc}") from exc

    sections: list[str] = [f"# {fallback_title}"]
    non_empty_pages = 0
    for idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        non_empty_pages += 1
        sections.append(f"## 第 {idx} 页\n\n{text}")

    if non_empty_pages == 0:
        raise KnowledgeAdminError("PDF 文件未提取到有效文本内容（可能为纯扫描图片）。")
    return "\n\n".join(sections)


def _convert_docx_bytes_to_markdown(raw_bytes: bytes, fallback_title: str) -> str:
    if docx is None:
        raise KnowledgeAdminError("服务端未安装 python-docx，无法解析 Word 文件。")
    try:
        document = docx.Document(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise KnowledgeAdminError(f"Word (.docx) 文件解析失败：{exc}") from exc

    lines: list[str] = []
    for para in document.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style_name = (getattr(para.style, "name", "") or "").lower()
        if "heading 1" in style_name:
            lines.append(f"# {text}")
        elif "heading 2" in style_name:
            lines.append(f"## {text}")
        elif "heading 3" in style_name:
            lines.append(f"### {text}")
        else:
            lines.append(text)

    for table in document.tables:
        rows = [
            [cell.text.strip().replace("\n", " ") for cell in row.cells]
            for row in table.rows
        ]
        if not rows:
            continue
        header = rows[0]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("| " + " | ".join(["---"] * len(header)) + " |")
        for data_row in rows[1:]:
            padded = data_row + [""] * max(0, len(header) - len(data_row))
            lines.append("| " + " | ".join(padded[: len(header)]) + " |")

    if not lines:
        raise KnowledgeAdminError("Word 文件内容为空，无法入库。")

    joined = "\n\n".join(lines)
    if not any(_H1_LINE_RE.match(line.strip()) for line in lines[:5]):
        return f"# {fallback_title}\n\n{joined}"
    return joined


def _clean_markdown_body(raw_markdown: str, clean_title: str) -> str:
    """按 quality_gate 规范清洗正文（清除 base64 图片/本地绝对路径、规范换行与首部 H1）。"""
    text = raw_markdown.replace("\r\n", "\n").replace("\r", "\n")
    text = _MARKDOWN_BASE64_IMG_RE.sub("[图片略]", text)
    text = _LOCAL_FILE_LINK_RE.sub("[本地资源略]", text)
    text = BASE64_LEAK_RE.sub("[base64图片略]", text)
    text = LOCAL_URI_LEAK_RE.sub("[本地路径略]/", text)
    text = text.strip()
    if not text:
        raise KnowledgeAdminError("文档正文清洗后为空，无法入库。")

    # 检查代码块外是否已有 H1；若无则补齐规范 H1 标题便于切分器与检索展示
    has_h1 = False
    in_fence = False
    for line in text.splitlines():
        if FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        if not in_fence and _H1_LINE_RE.match(line.strip()):
            has_h1 = True
            break
    if not has_h1:
        text = f"# {clean_title}\n\n{text}"
    return text + "\n"


def _compute_note_stats(markdown_text: str) -> tuple[int, int, int]:
    """计算 word_count、line_count、question_heading_count（跳过代码块围栏）。"""
    word_count = len(re.sub(r"\s+", "", markdown_text))
    lines = markdown_text.splitlines()
    line_count = len(lines)
    heading_count = 0
    in_fence = False
    for line in lines:
        if FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        if not in_fence and _HEADING_COUNT_RE.match(line.strip()):
            heading_count += 1
    return word_count, line_count, heading_count


def _normalize_question_codes(codes: list[str] | None) -> list[str]:
    if not codes:
        return []
    seen: set[str] = set()
    result: list[str] = []
    for raw in codes:
        code = str(raw or "").strip().upper()
        if code and code not in seen:
            seen.add(code)
            result.append(code)
    return result


def _format_date_str(value: Any) -> str:
    if isinstance(value, (date, datetime)):
        return value.strftime("%Y-%m-%d")
    return str(value or "")


def refresh_schema_semantics_from_db(
    *,
    conn: Any = None,
    output_path: Path | None = None,
) -> bool:
    """从当前业务库实时刷新 schema_semantics.yaml（容错：失败不阻断写主链路）。"""
    target_path = output_path or DEFAULT_SEMANTICS_PATH
    try:
        with _open_business_db(conn) as db_conn:
            cursor = db_conn.cursor(dictionary=True)
            try:
                cursor.execute(
                    "SELECT note_id, title, kb_name, sub_category, source_type, file_path, "
                    "word_count, line_count, question_heading_count, updated_at FROM notes"
                )
                note_rows = [SimpleNamespace(**row) for row in cursor.fetchall()]

                cursor.execute(
                    "SELECT question_code, question_type, category, title, frequency, "
                    "big_tech_hits, has_note_answer, note_id, source_period FROM knowledge_questions"
                )
                question_rows = [SimpleNamespace(**row) for row in cursor.fetchall()]

                cursor.execute(
                    "SELECT stat_id, question_code, company, hit_count FROM question_company_stats"
                )
                stat_rows = [SimpleNamespace(**row) for row in cursor.fetchall()]
            finally:
                cursor.close()

        source_period = (
            str(getattr(question_rows[0], "source_period", "2026-08~2026-11"))
            if question_rows
            else "2026-08~2026-11"
        )
        semantics = build_schema_semantics(
            note_rows,
            question_rows,
            stat_rows,
            source_period=source_period,
        )
        write_schema_semantics(semantics, output_path=target_path)
        return True
    except Exception as exc:
        logger.warning("刷新 schema_semantics.yaml 失败（已忽略，不影响主链路）: %s", exc)
        return False


def _persist_markdown_and_index(
    *,
    kb_name: str,
    sub_category: str,
    source_type: str,
    raw_markdown: str,
    requested_title: str | None,
    filename_hint: str,
    linked_question_codes: list[str] | None,
    kb: LocalHybridKnowledgeBase | None = None,
    conn: Any = None,
    semantics_path: Path | None = None,
) -> dict[str, Any]:
    """统一入库核心：清洗 -> 沙箱落盘 -> MySQL notes/questions 联动 -> 增量建索引 -> 刷新语义层。"""
    safe_kb = _sanitize_path_segment(kb_name, field_label="知识库名称", max_len=64)
    safe_sub = _sanitize_path_segment(
        sub_category or "在线上传", field_label="二级分类", max_len=64
    )
    safe_source_type = (source_type or "在线上传").strip()[:64] or "在线上传"

    raw_stem = _sanitize_filename_stem(filename_hint, fallback=requested_title or "note")
    if requested_title and requested_title.strip():
        clean_title, _ = sanitize_note_title(requested_title.strip(), raw_stem)
    else:
        clean_title, _ = extract_clean_note_title(raw_markdown, raw_stem)
    clean_title = clean_title[:200]

    clean_markdown = _clean_markdown_body(raw_markdown, clean_title)
    word_count, line_count, heading_count = _compute_note_stats(clean_markdown)
    updated_at_str = date.today().isoformat()

    rag_kb = kb or get_knowledge_base()
    docs_root = rag_kb.config.docs_dir.resolve()
    target_path = (docs_root / safe_kb / safe_sub / f"{raw_stem}.md").resolve()
    if not target_path.is_relative_to(docs_root):
        raise KnowledgeAdminError("目标落盘路径超出知识库目录沙箱，已拒绝。")

    rel_file_path = str(target_path.relative_to(docs_root)).replace("\\", "/")
    if len(rel_file_path) > 255:
        raise KnowledgeAdminError("生成的相对文件路径过长（超过 255 字符），请缩短标题或文件名。")

    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(clean_markdown, encoding="utf-8")

    norm_codes = _normalize_question_codes(linked_question_codes)
    linked_updated: list[str] = []

    with _open_business_db(conn) as db_conn:
        cursor = db_conn.cursor(dictionary=True)
        try:
            cursor.execute(
                "SELECT note_id FROM notes WHERE file_path = %s",
                (rel_file_path,),
            )
            existing = cursor.fetchone()
            if existing is not None:
                note_id = int(existing["note_id"])
                cursor.execute(
                    """
                    UPDATE notes
                    SET title = %s, kb_name = %s, sub_category = %s, source_type = %s,
                        word_count = %s, line_count = %s, question_heading_count = %s, updated_at = %s
                    WHERE note_id = %s
                    """,
                    (
                        clean_title,
                        safe_kb,
                        safe_sub,
                        safe_source_type,
                        word_count,
                        line_count,
                        heading_count,
                        updated_at_str,
                        note_id,
                    ),
                )
            else:
                cursor.execute("SELECT COALESCE(MAX(note_id), 0) + 1 AS next_id FROM notes")
                next_row = cursor.fetchone()
                note_id = int(next_row["next_id"])
                cursor.execute(
                    """
                    INSERT INTO notes (
                        note_id, title, kb_name, sub_category, source_type, file_path,
                        word_count, line_count, question_heading_count, updated_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        note_id,
                        clean_title,
                        safe_kb,
                        safe_sub,
                        safe_source_type,
                        rel_file_path,
                        word_count,
                        line_count,
                        heading_count,
                        updated_at_str,
                    ),
                )

            if norm_codes:
                placeholders = ", ".join(["%s"] * len(norm_codes))
                cursor.execute(
                    f"SELECT question_code FROM knowledge_questions WHERE question_code IN ({placeholders})",
                    tuple(norm_codes),
                )
                existing_codes = {str(r["question_code"]) for r in cursor.fetchall()}
                for code in norm_codes:
                    if code in existing_codes:
                        cursor.execute(
                            "UPDATE knowledge_questions SET has_note_answer = 1, note_id = %s WHERE question_code = %s",
                            (note_id, code),
                        )
                        linked_updated.append(code)

            db_conn.commit()
        except Exception:
            db_conn.rollback()
            raise
        finally:
            cursor.close()

    index_res = rag_kb.upsert_document(safe_kb, target_path)
    refresh_schema_semantics_from_db(conn=conn, output_path=semantics_path)

    return {
        "status": "ok",
        "document": {
            "note_id": note_id,
            "title": clean_title,
            "kb_name": safe_kb,
            "sub_category": safe_sub,
            "source_type": safe_source_type,
            "file_path": rel_file_path,
            "word_count": word_count,
            "line_count": line_count,
            "question_heading_count": heading_count,
            "updated_at": updated_at_str,
            "chunk_count": int(index_res["chunks_added"]),
        },
        "index_update": {
            "mode": str(index_res["mode"]),
            "chunks_added": int(index_res["chunks_added"]),
            "total_chunks": int(index_res["total_chunks"]),
            "retrieval_mode": str(index_res["retrieval_mode"]),
        },
        "linked_questions_updated": linked_updated,
    }


def list_kb_collections(
    *,
    kb: LocalHybridKnowledgeBase | None = None,
) -> dict[str, Any]:
    """列出全部知识库专题、文档数、分块数及当前生效检索模式。"""
    rag_kb = kb or get_knowledge_base()
    info = rag_kb.list_collections()
    return {
        "retrieval_mode": str(info.get("retrieval_mode", "bm25_only")),
        "collections": [
            {
                "kb_name": str(item["kb_name"]),
                "description": str(item["description"]),
                "doc_count": int(item["doc_count"]),
                "chunk_count": int(item["chunk_count"]),
            }
            for item in info.get("collections", [])
        ],
    }


def list_kb_documents(
    kb_name: str | None = None,
    q: str | None = None,
    *,
    kb: LocalHybridKnowledgeBase | None = None,
    conn: Any = None,
) -> dict[str, Any]:
    """联查 MySQL notes 元数据与本地 kb_index.sqlite 每文档分块数。"""
    rag_kb = kb or get_knowledge_base()
    chunk_counts = rag_kb.get_chunk_counts_by_file()

    where_clauses: list[str] = []
    params: list[Any] = []
    if kb_name and kb_name.strip() and kb_name.strip() not in {"全部", "all", "*"}:
        where_clauses.append("kb_name = %s")
        params.append(kb_name.strip())
    if q and q.strip():
        like_pat = f"%{q.strip()}%"
        where_clauses.append(
            "(title LIKE %s OR sub_category LIKE %s OR file_path LIKE %s OR source_type LIKE %s)"
        )
        params.extend([like_pat, like_pat, like_pat, like_pat])

    sql = (
        "SELECT note_id, title, kb_name, sub_category, source_type, file_path, "
        "word_count, line_count, question_heading_count, updated_at FROM notes"
    )
    if where_clauses:
        sql += " WHERE " + " AND ".join(where_clauses)
    sql += " ORDER BY updated_at DESC, note_id DESC"

    with _open_business_db(conn) as db_conn:
        cursor = db_conn.cursor(dictionary=True)
        try:
            cursor.execute(sql, tuple(params))
            rows = cursor.fetchall()
        finally:
            cursor.close()

    items = [
        {
            "note_id": int(row["note_id"]),
            "title": str(row["title"]),
            "kb_name": str(row["kb_name"]),
            "sub_category": str(row["sub_category"]),
            "source_type": str(row["source_type"]),
            "file_path": str(row["file_path"]),
            "word_count": int(row["word_count"]),
            "line_count": int(row["line_count"]),
            "question_heading_count": int(row["question_heading_count"]),
            "updated_at": _format_date_str(row["updated_at"]),
            "chunk_count": int(chunk_counts.get(str(row["file_path"]), 0)),
        }
        for row in rows
    ]
    return {"items": items, "total": len(items)}


def ingest_kb_file(
    filename: str,
    raw_bytes: bytes,
    kb_name: str,
    *,
    title: str | None = None,
    sub_category: str = "在线上传",
    source_type: str = "在线上传",
    linked_question_codes: list[str] | None = None,
    kb: LocalHybridKnowledgeBase | None = None,
    conn: Any = None,
    semantics_path: Path | None = None,
) -> dict[str, Any]:
    """解析上传文档（.md/.txt/.pdf/.docx），清洗落盘并执行增量 RAG 索引与库表联动。"""
    clean_filename = (filename or "").strip()
    if not clean_filename:
        raise KnowledgeAdminError("上传文件名不能为空。")
    if ".." in clean_filename or "/" in clean_filename or "\\" in clean_filename:
        raise KnowledgeAdminError(f"上传文件名包含非法路径字符：{filename!r}")
    if not raw_bytes:
        raise KnowledgeAdminError("上传文件内容为空。")
    if len(raw_bytes) > MAX_KB_UPLOAD_BYTES:
        raise KnowledgeAdminError(
            f"上传文件过大（上限 {MAX_KB_UPLOAD_BYTES // (1024 * 1024)} MB）。"
        )

    ext = Path(clean_filename).suffix.lower()
    if ext not in SUPPORTED_KB_UPLOAD_EXTENSIONS:
        raise KnowledgeAdminError(
            f"不支持的文件格式 '{ext or '无后缀'}'，仅支持：{', '.join(SUPPORTED_KB_UPLOAD_EXTENSIONS)}"
        )

    fallback_title, _ = sanitize_note_title(
        (title or "").strip() or Path(clean_filename).stem,
        Path(clean_filename).stem,
    )
    if ext in {".md", ".txt"}:
        raw_markdown = _decode_text_bytes(raw_bytes)
    elif ext == ".pdf":
        raw_markdown = _convert_pdf_bytes_to_markdown(raw_bytes, fallback_title)
    elif ext == ".docx":
        raw_markdown = _convert_docx_bytes_to_markdown(raw_bytes, fallback_title)
    else:  # pragma: no cover
        raise KnowledgeAdminError(f"不支持的文件格式：{ext}")

    return _persist_markdown_and_index(
        kb_name=kb_name,
        sub_category=sub_category,
        source_type=source_type,
        raw_markdown=raw_markdown,
        requested_title=title,
        filename_hint=clean_filename,
        linked_question_codes=linked_question_codes,
        kb=kb,
        conn=conn,
        semantics_path=semantics_path,
    )


def ingest_kb_text(
    kb_name: str,
    title: str,
    content: str,
    *,
    sub_category: str = "研搜沉淀",
    source_type: str = "AI研搜沉淀",
    filename: str | None = None,
    linked_question_codes: list[str] | None = None,
    kb: LocalHybridKnowledgeBase | None = None,
    conn: Any = None,
    semantics_path: Path | None = None,
) -> dict[str, Any]:
    """将在线新建 Markdown 笔记或 AI 回答一键沉淀入知识库并增量建索引。"""
    clean_title_input = (title or "").strip()
    if not clean_title_input:
        raise KnowledgeAdminError("笔记标题不能为空。")
    if not (content or "").strip():
        raise KnowledgeAdminError("笔记正文内容不能为空。")

    filename_hint = (filename or "").strip() or clean_title_input
    return _persist_markdown_and_index(
        kb_name=kb_name,
        sub_category=sub_category,
        source_type=source_type,
        raw_markdown=content,
        requested_title=clean_title_input,
        filename_hint=filename_hint,
        linked_question_codes=linked_question_codes,
        kb=kb,
        conn=conn,
        semantics_path=semantics_path,
    )


def delete_kb_document(
    note_id: int,
    *,
    kb: LocalHybridKnowledgeBase | None = None,
    conn: Any = None,
    semantics_path: Path | None = None,
) -> dict[str, Any]:
    """删除知识库文档：重置关联题状态、删 notes 行、删磁盘 .md、增量删索引并刷新语义层。"""
    with _open_business_db(conn) as db_conn:
        cursor = db_conn.cursor(dictionary=True)
        try:
            cursor.execute(
                "SELECT note_id, file_path FROM notes WHERE note_id = %s",
                (int(note_id),),
            )
            row = cursor.fetchone()
            if row is None:
                raise KnowledgeDocumentNotFoundError(
                    f"未找到 note_id={note_id} 对应的知识库文档。"
                )
            rel_file_path = str(row["file_path"])

            # 显式重算关联题 has_note_answer=0（外键 ON DELETE SET NULL 仅清 note_id）
            cursor.execute(
                "UPDATE knowledge_questions SET has_note_answer = 0, note_id = NULL WHERE note_id = %s",
                (int(note_id),),
            )
            cursor.execute("DELETE FROM notes WHERE note_id = %s", (int(note_id),))
            db_conn.commit()
        except Exception:
            db_conn.rollback()
            raise
        finally:
            cursor.close()

    rag_kb = kb or get_knowledge_base()
    docs_root = rag_kb.config.docs_dir.resolve()
    candidate = (docs_root / rel_file_path).resolve()
    if candidate.is_relative_to(docs_root) and candidate.exists() and candidate.is_file():
        candidate.unlink()

    del_res = rag_kb.delete_document(rel_file_path)
    refresh_schema_semantics_from_db(conn=conn, output_path=semantics_path)

    return {
        "status": "deleted",
        "note_id": int(note_id),
        "file_path": rel_file_path,
        "chunks_removed": int(del_res["chunks_removed"]),
        "remaining_chunks": int(del_res["remaining_chunks"]),
    }


__all__ = [
    "KnowledgeAdminError",
    "KnowledgeDocumentNotFoundError",
    "MAX_KB_UPLOAD_BYTES",
    "SUPPORTED_KB_UPLOAD_EXTENSIONS",
    "delete_kb_document",
    "get_admin_mysql_config",
    "ingest_kb_file",
    "ingest_kb_text",
    "list_kb_collections",
    "list_kb_documents",
    "refresh_schema_semantics_from_db",
]
