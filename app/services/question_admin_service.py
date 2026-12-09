"""高频题库表（knowledge_questions & question_company_stats）管理服务。

严格使用管理端 MySQL 写账号（MYSQL_USER / MYSQL_PASSWORD / MYSQL_DATABASE），
与 Agent 只读账号（AGENT_MYSQL_USER / deepsearch_ro）彻底隔离。
每次写操作均保证：
1. 大厂别名归一化（复用 schema_semantics.DEFAULT_COMPANY_ALIASES）；
2. big_tech_hits == SUM(hit_count) 严格对账；
3. 自动从当前业务库刷新 app/governance/schema_semantics.yaml（容错不阻断业务）。
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator, Sequence

from dotenv import load_dotenv
from mysql.connector import connect as mysql_connect

from app.governance.schema_semantics import (
    DEFAULT_COMPANY_ALIASES,
    DEFAULT_SEMANTICS_PATH,
    build_schema_semantics,
    write_schema_semantics,
)

load_dotenv()

DEFAULT_SOURCE_PERIOD = "2026-08~2026-11"
_QUESTION_CODE_RE = re.compile(r"^([A-Za-z])(\d{1,12})$")
_COMPANY_PAIR_RE = re.compile(r"★?\s*([^×xX:：、,;，；\s]+)\s*(?:×|[xX]|:|：)\s*(\d+)")


class QuestionAdminError(Exception):
    """题库管理服务基础异常。"""


class QuestionValidationError(QuestionAdminError):
    """输入校验或业务规则错误（映射 HTTP 400）。"""


class QuestionNotFoundError(QuestionAdminError):
    """目标题号不存在（映射 HTTP 404）。"""


def _build_alias_map() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for canonical, aliases in DEFAULT_COMPANY_ALIASES.items():
        mapping[canonical.strip().lower()] = canonical
        for alias in aliases:
            cleaned = alias.strip().lower()
            if cleaned:
                mapping[cleaned] = canonical
    return mapping


_COMPANY_ALIAS_MAP: dict[str, str] = _build_alias_map()


def normalize_company_name(raw_name: str) -> str:
    """将大厂别名规范化为业务库标准简称（如 字节跳动 -> 字节、阿里巴巴 -> 阿里）。"""
    cleaned = (raw_name or "").strip().lstrip("★").strip()
    if not cleaned:
        raise QuestionValidationError("大厂名称不能为空")
    return _COMPANY_ALIAS_MAP.get(cleaned.lower(), cleaned)


def normalize_question_code(raw_code: str) -> str:
    """规范化题号格式：Q 开头补齐 4 位（Q0001），H 开头补齐 3 位（H001）。"""
    cleaned = (raw_code or "").strip().upper()
    match = _QUESTION_CODE_RE.fullmatch(cleaned)
    if not match:
        raise QuestionValidationError(
            f"无效题号 '{raw_code}'：仅允许字母前缀加数字，如 Q0001 或 H001"
        )
    prefix, digits_str = match.group(1), match.group(2)
    num = int(digits_str)
    if num <= 0:
        raise QuestionValidationError(f"题号数字部分必须大于 0：{raw_code}")
    if prefix == "Q":
        return f"Q{num:04d}" if num < 10000 else f"Q{num}"
    return f"{prefix}{num:03d}" if num < 1000 else f"{prefix}{num}"


def normalize_company_stats(
    raw_stats: Sequence[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """规范化并合并重复大厂考频明细，返回按考频降序排列的列表。"""
    if not raw_stats:
        return []
    merged: dict[str, int] = {}
    for item in raw_stats:
        if not isinstance(item, dict):
            raise QuestionValidationError("company_stats 元素必须为对象")
        company = normalize_company_name(str(item.get("company") or ""))
        try:
            hit_count = int(item.get("hit_count", 0))
        except (TypeError, ValueError) as exc:
            raise QuestionValidationError(
                f"大厂 '{company}' 的考频必须为正整数"
            ) from exc
        if hit_count <= 0:
            raise QuestionValidationError(f"大厂 '{company}' 的考频必须大于 0")
        merged[company] = merged.get(company, 0) + hit_count
    return [
        {"company": comp, "hit_count": cnt}
        for comp, cnt in sorted(merged.items(), key=lambda kv: (-kv[1], kv[0]))
    ]


def get_business_admin_db_config() -> dict[str, Any]:
    """读取业务库管理端写连接配置（严禁回退使用 AGENT_MYSQL_USER 只读账号）。"""
    user = (os.getenv("MYSQL_USER") or "").strip()
    password = os.getenv("MYSQL_PASSWORD")
    database = (os.getenv("MYSQL_DATABASE") or "deepsearch_business").strip()
    if not user or password is None:
        raise QuestionAdminError(
            "缺失业务库管理端写账号配置（MYSQL_USER / MYSQL_PASSWORD）"
        )
    return {
        "host": os.getenv("MYSQL_HOST", "localhost"),
        "port": int(os.getenv("MYSQL_PORT", "3306")),
        "user": user,
        "password": password,
        "database": database,
        "charset": os.getenv("MYSQL_CHARSET", "utf8mb4"),
        "collation": os.getenv("MYSQL_COLLATION", "utf8mb4_unicode_ci"),
        "autocommit": False,
    }


def connect_business_admin_db() -> Any:
    """打开管理端 MySQL 写连接（供测试 monkeypatch 注入替换）。"""
    config = get_business_admin_db_config()
    return mysql_connect(**config)


@contextmanager
def _managed_conn(conn: Any | None = None) -> Iterator[Any]:
    if conn is not None:
        yield conn
        return
    created = connect_business_admin_db()
    try:
        yield created
    finally:
        created.close()


def _infer_code_prefix(question_type: str) -> str:
    qtype = (question_type or "").strip()
    if any(kw in qtype for kw in ("手撕", "编码", "算法")):
        return "H"
    return "Q"


def _next_question_code(cursor: Any, prefix: str) -> str:
    cursor.execute(
        "SELECT question_code FROM knowledge_questions WHERE question_code LIKE %s",
        (f"{prefix}%",),
    )
    max_num = 0
    for (code,) in cursor.fetchall():
        m = _QUESTION_CODE_RE.fullmatch(str(code or "").strip().upper())
        if m and m.group(1) == prefix:
            max_num = max(max_num, int(m.group(2)))
    next_num = max_num + 1
    if prefix == "Q":
        return f"Q{next_num:04d}" if next_num < 10000 else f"Q{next_num}"
    return f"{prefix}{next_num:03d}" if next_num < 1000 else f"{prefix}{next_num}"


def _ensure_note_exists(cursor: Any, note_id: int | None) -> None:
    if note_id is None:
        return
    cursor.execute("SELECT 1 FROM notes WHERE note_id = %s", (note_id,))
    if cursor.fetchone() is None:
        raise QuestionValidationError(f"关联的笔记 note_id={note_id} 不存在")


def _fetch_question_by_code(cursor: Any, code: str) -> dict[str, Any] | None:
    cursor.execute(
        "SELECT question_code, question_type, category, title, frequency, "
        "big_tech_hits, has_note_answer, note_id, source_period "
        "FROM knowledge_questions WHERE question_code = %s",
        (code,),
    )
    row = cursor.fetchone()
    if row is None:
        return None
    cursor.execute(
        "SELECT company, hit_count FROM question_company_stats "
        "WHERE question_code = %s ORDER BY hit_count DESC, company ASC",
        (code,),
    )
    stats = [{"company": str(c), "hit_count": int(h)} for c, h in cursor.fetchall()]
    return {
        "question_code": str(row[0]),
        "question_type": str(row[1]),
        "category": str(row[2]),
        "title": str(row[3]),
        "frequency": int(row[4]),
        "big_tech_hits": int(row[5]),
        "has_note_answer": int(row[6]),
        "note_id": int(row[7]) if row[7] is not None else None,
        "source_period": str(row[8]),
        "company_stats": stats,
    }


def refresh_schema_semantics_from_db(
    conn: Any | None = None,
    *,
    output_path: Path | None = None,
) -> bool:
    """从当前业务库实时刷新 app/governance/schema_semantics.yaml（容错返回 bool）。"""
    target_path = output_path or DEFAULT_SEMANTICS_PATH
    try:
        with _managed_conn(conn) as active_conn:
            cursor = active_conn.cursor()
            try:
                cursor.execute(
                    "SELECT kb_name, sub_category, source_type FROM notes"
                )
                notes = [
                    SimpleNamespace(
                        kb_name=str(r[0]),
                        sub_category=str(r[1]),
                        source_type=str(r[2]),
                    )
                    for r in cursor.fetchall()
                ]
                cursor.execute(
                    "SELECT question_type, category, has_note_answer, source_period "
                    "FROM knowledge_questions"
                )
                q_rows = cursor.fetchall()
                questions = [
                    SimpleNamespace(
                        question_type=str(r[0]),
                        category=str(r[1]),
                        has_note_answer=int(r[2]),
                    )
                    for r in q_rows
                ]
                source_period = (
                    str(q_rows[0][3]) if q_rows and q_rows[0][3] else DEFAULT_SOURCE_PERIOD
                )
                cursor.execute(
                    "SELECT company, hit_count FROM question_company_stats"
                )
                company_stats = [
                    SimpleNamespace(company=str(r[0]), hit_count=int(r[1]))
                    for r in cursor.fetchall()
                ]
            finally:
                cursor.close()

        semantics = build_schema_semantics(
            notes,
            questions,
            company_stats,
            source_period=source_period,
        )
        write_schema_semantics(semantics, output_path=target_path)
        return True
    except Exception as exc:
        print(f"[QuestionAdmin] 刷新 schema_semantics.yaml 跳过/失败: {exc}")
        return False


def list_questions(
    category: str | None = None,
    company: str | None = None,
    has_note_answer: int | None = None,
    q: str | None = None,
    limit: int = 50,
    offset: int = 0,
    *,
    conn: Any | None = None,
) -> dict[str, Any]:
    """分页筛选查询高频题库表及各题大厂考频明细。"""
    safe_limit = max(1, min(int(limit), 500))
    safe_offset = max(0, int(offset))

    where_clauses: list[str] = []
    params: list[Any] = []

    if category and category.strip():
        where_clauses.append("kq.category = %s")
        params.append(category.strip())

    if company and company.strip():
        canonical_company = normalize_company_name(company)
        where_clauses.append(
            "EXISTS (SELECT 1 FROM question_company_stats qcs "
            "WHERE qcs.question_code = kq.question_code AND qcs.company = %s)"
        )
        params.append(canonical_company)

    if has_note_answer is not None:
        if has_note_answer not in (0, 1):
            raise QuestionValidationError("has_note_answer 仅支持 0 或 1")
        where_clauses.append("kq.has_note_answer = %s")
        params.append(int(has_note_answer))

    if q and q.strip():
        pattern = f"%{q.strip()}%"
        where_clauses.append(
            "(kq.question_code LIKE %s OR kq.title LIKE %s OR kq.category LIKE %s)"
        )
        params.extend([pattern, pattern, pattern])

    where_sql = (" WHERE " + " AND ".join(where_clauses)) if where_clauses else ""

    with _managed_conn(conn) as active_conn:
        cursor = active_conn.cursor()
        try:
            cursor.execute(
                f"SELECT COUNT(*) FROM knowledge_questions kq{where_sql}",
                tuple(params),
            )
            total = int(cursor.fetchone()[0])

            cursor.execute(
                "SELECT kq.question_code, kq.question_type, kq.category, kq.title, "
                "kq.frequency, kq.big_tech_hits, kq.has_note_answer, kq.note_id, kq.source_period "
                f"FROM knowledge_questions kq{where_sql} "
                "ORDER BY kq.frequency DESC, kq.big_tech_hits DESC, kq.question_code ASC "
                "LIMIT %s OFFSET %s",
                tuple([*params, safe_limit, safe_offset]),
            )
            rows = cursor.fetchall()

            codes = [str(r[0]) for r in rows]
            stats_by_code: dict[str, list[dict[str, Any]]] = {c: [] for c in codes}
            if codes:
                placeholders = ", ".join(["%s"] * len(codes))
                cursor.execute(
                    f"SELECT question_code, company, hit_count "
                    f"FROM question_company_stats "
                    f"WHERE question_code IN ({placeholders}) "
                    "ORDER BY hit_count DESC, company ASC",
                    tuple(codes),
                )
                for q_code, comp, hits in cursor.fetchall():
                    stats_by_code.setdefault(str(q_code), []).append(
                        {"company": str(comp), "hit_count": int(hits)}
                    )

            cursor.execute(
                "SELECT category FROM knowledge_questions "
                "GROUP BY category ORDER BY COUNT(*) DESC, category ASC"
            )
            categories = [str(r[0]) for r in cursor.fetchall() if r[0]]

            cursor.execute(
                "SELECT company FROM question_company_stats "
                "GROUP BY company ORDER BY SUM(hit_count) DESC, company ASC"
            )
            companies = [str(r[0]) for r in cursor.fetchall() if r[0]]
        finally:
            cursor.close()

    items = [
        {
            "question_code": str(r[0]),
            "question_type": str(r[1]),
            "category": str(r[2]),
            "title": str(r[3]),
            "frequency": int(r[4]),
            "big_tech_hits": int(r[5]),
            "has_note_answer": int(r[6]),
            "note_id": int(r[7]) if r[7] is not None else None,
            "source_period": str(r[8]),
            "company_stats": stats_by_code.get(str(r[0]), []),
        }
        for r in rows
    ]
    return {
        "items": items,
        "total": total,
        "categories": categories,
        "companies": companies,
    }


def create_question(
    payload: dict[str, Any],
    *,
    conn: Any | None = None,
    semantics_output_path: Path | None = None,
) -> dict[str, Any]:
    """新增单条高频题及其大厂考频明细，自动顺位编号、归一化别名并刷新语义层。"""
    question_type = str(payload.get("question_type") or "技术问题").strip()
    category = str(payload.get("category") or "").strip()
    title = str(payload.get("title") or "").strip()
    if not question_type:
        raise QuestionValidationError("题型不能为空")
    if not category:
        raise QuestionValidationError("分类不能为空")
    if not title:
        raise QuestionValidationError("题干不能为空")

    try:
        frequency = int(payload.get("frequency", 0))
    except (TypeError, ValueError) as exc:
        raise QuestionValidationError("总频次必须为正整数") from exc
    if frequency <= 0:
        raise QuestionValidationError("总频次必须大于 0")

    note_id = payload.get("note_id")
    if note_id is not None:
        note_id = int(note_id)
    has_note_answer = payload.get("has_note_answer")
    if has_note_answer is None:
        has_note_answer = 1 if note_id is not None else 0
    else:
        has_note_answer = int(has_note_answer)
        if has_note_answer not in (0, 1):
            raise QuestionValidationError("has_note_answer 仅支持 0 或 1")
    if has_note_answer == 0:
        note_id = None

    source_period = (
        str(payload.get("source_period") or DEFAULT_SOURCE_PERIOD).strip()
        or DEFAULT_SOURCE_PERIOD
    )
    company_stats = normalize_company_stats(payload.get("company_stats"))
    big_tech_hits = sum(item["hit_count"] for item in company_stats)
    raw_code = str(payload.get("question_code") or "").strip()

    with _managed_conn(conn) as active_conn:
        cursor = active_conn.cursor()
        try:
            _ensure_note_exists(cursor, note_id)
            if raw_code:
                code = normalize_question_code(raw_code)
                cursor.execute(
                    "SELECT 1 FROM knowledge_questions WHERE question_code = %s",
                    (code,),
                )
                if cursor.fetchone() is not None:
                    raise QuestionValidationError(f"题号 {code} 已存在")
            else:
                code = _next_question_code(cursor, _infer_code_prefix(question_type))

            cursor.execute(
                "INSERT INTO knowledge_questions "
                "(question_code, question_type, category, title, frequency, "
                "big_tech_hits, has_note_answer, note_id, source_period) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
                (
                    code,
                    question_type,
                    category,
                    title,
                    frequency,
                    big_tech_hits,
                    has_note_answer,
                    note_id,
                    source_period,
                ),
            )
            for stat in company_stats:
                cursor.execute(
                    "INSERT INTO question_company_stats (question_code, company, hit_count) "
                    "VALUES (%s, %s, %s)",
                    (code, stat["company"], stat["hit_count"]),
                )
            active_conn.commit()
            question = _fetch_question_by_code(cursor, code)
        except Exception:
            active_conn.rollback()
            raise
        finally:
            cursor.close()

        refreshed = refresh_schema_semantics_from_db(
            active_conn, output_path=semantics_output_path
        )

    return {
        "status": "ok",
        "question": question,
        "semantics_refreshed": refreshed,
    }


def update_question(
    code: str,
    payload: dict[str, Any],
    *,
    conn: Any | None = None,
    semantics_output_path: Path | None = None,
) -> dict[str, Any]:
    """按题号局部更新题目及大厂考频明细，重算 big_tech_hits 并刷新语义层。"""
    norm_code = normalize_question_code(code)

    with _managed_conn(conn) as active_conn:
        cursor = active_conn.cursor()
        try:
            existing = _fetch_question_by_code(cursor, norm_code)
            if existing is None:
                raise QuestionNotFoundError(f"题号 {norm_code} 不存在")

            question_type = (
                str(payload["question_type"]).strip()
                if "question_type" in payload and payload["question_type"] is not None
                else existing["question_type"]
            )
            category = (
                str(payload["category"]).strip()
                if "category" in payload and payload["category"] is not None
                else existing["category"]
            )
            title = (
                str(payload["title"]).strip()
                if "title" in payload and payload["title"] is not None
                else existing["title"]
            )
            if not question_type or not category or not title:
                raise QuestionValidationError("题型、分类和题干均不能为空")

            if "frequency" in payload and payload["frequency"] is not None:
                frequency = int(payload["frequency"])
                if frequency <= 0:
                    raise QuestionValidationError("总频次必须大于 0")
            else:
                frequency = existing["frequency"]

            note_id = (
                payload["note_id"] if "note_id" in payload else existing["note_id"]
            )
            if note_id is not None:
                note_id = int(note_id)
                _ensure_note_exists(cursor, note_id)

            if "has_note_answer" in payload and payload["has_note_answer"] is not None:
                has_note_answer = int(payload["has_note_answer"])
                if has_note_answer not in (0, 1):
                    raise QuestionValidationError("has_note_answer 仅支持 0 或 1")
            elif "note_id" in payload:
                has_note_answer = 1 if note_id is not None else 0
            else:
                has_note_answer = existing["has_note_answer"]

            if has_note_answer == 0:
                note_id = None

            source_period = (
                str(payload["source_period"]).strip()
                if "source_period" in payload and payload["source_period"] is not None
                else existing["source_period"]
            ) or DEFAULT_SOURCE_PERIOD

            replace_stats = (
                "company_stats" in payload and payload["company_stats"] is not None
            )
            if replace_stats:
                new_stats = normalize_company_stats(payload["company_stats"])
                big_tech_hits = sum(item["hit_count"] for item in new_stats)
            else:
                new_stats = existing["company_stats"]
                big_tech_hits = existing["big_tech_hits"]

            cursor.execute(
                "UPDATE knowledge_questions "
                "SET question_type = %s, category = %s, title = %s, frequency = %s, "
                "big_tech_hits = %s, has_note_answer = %s, note_id = %s, source_period = %s "
                "WHERE question_code = %s",
                (
                    question_type,
                    category,
                    title,
                    frequency,
                    big_tech_hits,
                    has_note_answer,
                    note_id,
                    source_period,
                    norm_code,
                ),
            )
            if replace_stats:
                cursor.execute(
                    "DELETE FROM question_company_stats WHERE question_code = %s",
                    (norm_code,),
                )
                for stat in new_stats:
                    cursor.execute(
                        "INSERT INTO question_company_stats (question_code, company, hit_count) "
                        "VALUES (%s, %s, %s)",
                        (norm_code, stat["company"], stat["hit_count"]),
                    )
            active_conn.commit()
            updated = _fetch_question_by_code(cursor, norm_code)
        except Exception:
            active_conn.rollback()
            raise
        finally:
            cursor.close()

        refreshed = refresh_schema_semantics_from_db(
            active_conn, output_path=semantics_output_path
        )

    return {
        "status": "ok",
        "question": updated,
        "semantics_refreshed": refreshed,
    }


def delete_question(
    code: str,
    *,
    conn: Any | None = None,
    semantics_output_path: Path | None = None,
) -> dict[str, Any]:
    """删除指定题号及其大厂考频明细，并刷新语义层。"""
    norm_code = normalize_question_code(code)

    with _managed_conn(conn) as active_conn:
        cursor = active_conn.cursor()
        try:
            cursor.execute(
                "SELECT 1 FROM knowledge_questions WHERE question_code = %s",
                (norm_code,),
            )
            if cursor.fetchone() is None:
                raise QuestionNotFoundError(f"题号 {norm_code} 不存在")

            cursor.execute(
                "DELETE FROM question_company_stats WHERE question_code = %s",
                (norm_code,),
            )
            cursor.execute(
                "DELETE FROM knowledge_questions WHERE question_code = %s",
                (norm_code,),
            )
            active_conn.commit()
        except Exception:
            active_conn.rollback()
            raise
        finally:
            cursor.close()

        refreshed = refresh_schema_semantics_from_db(
            active_conn, output_path=semantics_output_path
        )

    return {
        "status": "deleted",
        "question_code": norm_code,
        "semantics_refreshed": refreshed,
    }


def _parse_company_stats_cell(raw: str) -> list[dict[str, Any]]:
    text = (raw or "").strip()
    if not text or text in {"-", "—", "无", "None"}:
        return []
    if text.startswith("["):
        parsed = json.loads(text)
        return normalize_company_stats(parsed)
    pairs = [
        {"company": m.group(1), "hit_count": int(m.group(2))}
        for m in _COMPANY_PAIR_RE.finditer(text)
    ]
    return normalize_company_stats(pairs)


def _parse_bool_flag(raw: Any) -> int:
    text = str(raw or "").strip().lower()
    return 1 if text in {"1", "true", "yes", "y", "是", "已整理"} else 0


def _parse_csv_questions(content: str) -> tuple[list[dict[str, Any]], list[str]]:
    cleaned = (content or "").lstrip("\ufeff").strip()
    if not cleaned:
        raise QuestionValidationError("导入的 CSV 内容不能为空")
    reader = csv.DictReader(io.StringIO(cleaned))
    if not reader.fieldnames:
        raise QuestionValidationError("CSV 缺少表头行")

    rows_out: list[dict[str, Any]] = []
    warnings: list[str] = []

    def _pick(row: dict[str, Any], *keys: str) -> str:
        for k in keys:
            for rk, rv in row.items():
                if rk is not None and rk.strip().lower() == k.lower():
                    val = (rv or "").strip()
                    if val:
                        return val
        return ""

    for line_no, raw_row in enumerate(reader, start=2):
        title = _pick(raw_row, "title", "题干", "题目", "question")
        if not title:
            warnings.append(f"第 {line_no} 行缺少题干，已跳过")
            continue
        raw_code = _pick(raw_row, "question_code", "题号", "code")
        q_code: str | None = None
        if raw_code:
            try:
                q_code = normalize_question_code(raw_code)
            except QuestionValidationError as exc:
                warnings.append(f"第 {line_no} 行题号非法（{exc}），已跳过")
                continue

        q_type = _pick(raw_row, "question_type", "题型")
        if not q_type:
            q_type = "手撕编码" if (q_code and q_code.startswith("H")) else "技术问题"
        category = _pick(raw_row, "category", "分类", "考点分类") or "未分类"
        source_period = (
            _pick(raw_row, "source_period", "统计周期") or DEFAULT_SOURCE_PERIOD
        )
        has_note_answer = _parse_bool_flag(
            _pick(raw_row, "has_note_answer", "已整理", "是否整理")
        )
        raw_stats = _pick(raw_row, "company_stats", "大厂考频", "大厂分布", "大厂")
        try:
            company_stats = _parse_company_stats_cell(raw_stats)
        except Exception as exc:
            warnings.append(f"第 {line_no} 行大厂考频解析失败（{exc}），已按空处理")
            company_stats = []

        raw_freq = _pick(raw_row, "frequency", "总频次", "频次")
        if raw_freq:
            try:
                frequency = int(re.sub(r"[^\d]", "", raw_freq))
            except ValueError:
                warnings.append(f"第 {line_no} 行频次非数字（{raw_freq}），已跳过")
                continue
        else:
            frequency = max(2, sum(s["hit_count"] for s in company_stats))

        if frequency <= 0:
            warnings.append(f"第 {line_no} 行频次必须大于 0，已跳过")
            continue

        rows_out.append(
            {
                "question_code": q_code,
                "question_type": q_type,
                "category": category,
                "title": title,
                "frequency": frequency,
                "has_note_answer": has_note_answer,
                "source_period": source_period,
                "company_stats": company_stats,
            }
        )
    return rows_out, warnings


def _parse_markdown_questions(content: str) -> tuple[list[dict[str, Any]], list[str]]:
    cleaned = (content or "").lstrip("\ufeff").strip()
    if not cleaned:
        raise QuestionValidationError("导入的 Markdown 内容不能为空")

    rows_out: list[dict[str, Any]] = []
    warnings: list[str] = []
    current_category = "未分类"
    header_map: dict[str, int] | None = None

    for line_no, raw_line in enumerate(cleaned.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("## "):
            current_category = line[3:].strip() or "未分类"
            header_map = None
            continue
        if not (line.startswith("|") and line.endswith("|")):
            continue

        cells = [c.strip() for c in line.strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c or "") for c in cells):
            continue

        # 检测表头行
        lowered = [c.lower() for c in cells]
        if any(
            kw in cell
            for cell in lowered
            for kw in ("题号", "question_code", "题干", "题目", "title")
        ) and not _QUESTION_CODE_RE.fullmatch(cells[0].upper()):
            header_map = {}
            for idx, cell in enumerate(lowered):
                if any(k in cell for k in ("题号", "question_code", "code")):
                    header_map["code"] = idx
                elif any(k in cell for k in ("题型", "question_type")):
                    header_map["type"] = idx
                elif any(k in cell for k in ("分类", "category")):
                    header_map["category"] = idx
                elif any(k in cell for k in ("题干", "题目", "title")):
                    header_map["title"] = idx
                elif any(k in cell for k in ("频次", "frequency")):
                    header_map["frequency"] = idx
                elif any(k in cell for k in ("大厂", "company")):
                    header_map["company"] = idx
            continue

        def _cell(key: str, default_idx: int | None) -> str:
            if header_map is not None:
                idx = header_map.get(key)
            else:
                idx = default_idx
            if idx is None or idx >= len(cells):
                return ""
            return cells[idx].strip()

        raw_code = _cell("code", 0)
        q_code: str | None = None
        if raw_code:
            try:
                q_code = normalize_question_code(raw_code)
            except QuestionValidationError:
                warnings.append(f"第 {line_no} 行题号格式无效（{raw_code}），已跳过")
                continue

        title = _cell("title", 1)
        if not title:
            warnings.append(f"第 {line_no} 行缺少题干，已跳过")
            continue

        raw_freq = _cell("frequency", 2)
        freq_digits = re.sub(r"[^\d]", "", raw_freq)
        if not freq_digits:
            warnings.append(f"第 {line_no} 行缺少有效频次（{raw_freq}），已跳过")
            continue
        frequency = int(freq_digits)
        if frequency <= 0:
            warnings.append(f"第 {line_no} 行频次必须大于 0，已跳过")
            continue

        raw_stats = _cell("company", 3)
        try:
            company_stats = _parse_company_stats_cell(raw_stats)
        except Exception as exc:
            warnings.append(f"第 {line_no} 行大厂考频解析失败（{exc}），已按空处理")
            company_stats = []

        category = _cell("category", None) or current_category
        q_type = _cell("type", None) or (
            "手撕编码" if (q_code and q_code.startswith("H")) else "技术问题"
        )
        rows_out.append(
            {
                "question_code": q_code,
                "question_type": q_type,
                "category": category,
                "title": title,
                "frequency": frequency,
                "has_note_answer": 0,
                "source_period": DEFAULT_SOURCE_PERIOD,
                "company_stats": company_stats,
            }
        )

    return rows_out, warnings


def import_questions(
    fmt: str,
    content: str,
    *,
    conn: Any | None = None,
    semantics_output_path: Path | None = None,
) -> dict[str, Any]:
    """批量导入并 UPSERT CSV 或 Markdown 统计表中的高频题与大厂考频明细。"""
    norm_fmt = (fmt or "").strip().lower()
    if norm_fmt == "csv":
        parsed_rows, warnings = _parse_csv_questions(content)
    elif norm_fmt in {"markdown", "md"}:
        parsed_rows, warnings = _parse_markdown_questions(content)
    else:
        raise QuestionValidationError(f"不支持的导入格式 '{fmt}'，仅支持 csv 或 markdown")

    if not parsed_rows:
        raise QuestionValidationError(
            "未解析到任何有效题目行，请检查表头或字段格式"
            + (f"（告警：{'；'.join(warnings[:3])}）" if warnings else "")
        )

    imported_count = 0
    updated_count = 0
    company_stats_rows = 0

    with _managed_conn(conn) as active_conn:
        cursor = active_conn.cursor()
        try:
            for item in parsed_rows:
                code = item["question_code"]
                if not code:
                    code = _next_question_code(
                        cursor, _infer_code_prefix(item["question_type"])
                    )
                company_stats = item["company_stats"]
                big_tech_hits = sum(s["hit_count"] for s in company_stats)

                cursor.execute(
                    "SELECT has_note_answer, note_id FROM knowledge_questions WHERE question_code = %s",
                    (code,),
                )
                existing_row = cursor.fetchone()
                if existing_row is not None:
                    # 保留已关联的笔记标记，不因批量重导丢失笔记外键
                    existing_answered = int(existing_row[0])
                    existing_note_id = existing_row[1]
                    final_answered = max(existing_answered, int(item["has_note_answer"]))
                    cursor.execute(
                        "UPDATE knowledge_questions "
                        "SET question_type = %s, category = %s, title = %s, frequency = %s, "
                        "big_tech_hits = %s, has_note_answer = %s, note_id = %s, source_period = %s "
                        "WHERE question_code = %s",
                        (
                            item["question_type"],
                            item["category"],
                            item["title"],
                            item["frequency"],
                            big_tech_hits,
                            final_answered,
                            existing_note_id,
                            item["source_period"],
                            code,
                        ),
                    )
                    cursor.execute(
                        "DELETE FROM question_company_stats WHERE question_code = %s",
                        (code,),
                    )
                    updated_count += 1
                else:
                    cursor.execute(
                        "INSERT INTO knowledge_questions "
                        "(question_code, question_type, category, title, frequency, "
                        "big_tech_hits, has_note_answer, note_id, source_period) "
                        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
                        (
                            code,
                            item["question_type"],
                            item["category"],
                            item["title"],
                            item["frequency"],
                            big_tech_hits,
                            int(item["has_note_answer"]),
                            None,
                            item["source_period"],
                        ),
                    )
                    imported_count += 1

                for stat in company_stats:
                    cursor.execute(
                        "INSERT INTO question_company_stats (question_code, company, hit_count) "
                        "VALUES (%s, %s, %s)",
                        (code, stat["company"], stat["hit_count"]),
                    )
                    company_stats_rows += 1

            active_conn.commit()
        except Exception:
            active_conn.rollback()
            raise
        finally:
            cursor.close()

        refreshed = refresh_schema_semantics_from_db(
            active_conn, output_path=semantics_output_path
        )

    return {
        "status": "ok",
        "imported_questions": imported_count,
        "updated_questions": updated_count,
        "company_stats_rows": company_stats_rows,
        "warnings": warnings,
        "semantics_refreshed": refreshed,
    }
