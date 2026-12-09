"""从 Obsidian「八股」目录只读同步清洗后的技术笔记并生成 MySQL 业务库初始化 SQL。

主要职责：
1. 筛选 27 篇有效技术笔记，清理 base64 图片、本地绝对路径与特殊字符文件名，
   归档至 docs/knowledge_base/AI与Agent/ 与 docs/knowledge_base/后端与计算机基础/；
2. 解析《Agent技术问题统计_2026年08-11月.md》与《Agent手撕题统计_2026年08-11月.md》，
   筛选频次 >= 2 的高频题目（732 题）及大厂考频明细（1151 条），并与已有精讲笔记建立外键关联；
3. 生成 docker/mysql/mysql.sql（notes、knowledge_questions、question_company_stats 三张表）；
4. 可选通过 --build-index 触发本地混合 RAG 索引构建。
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

DEFAULT_SOURCE_DIR = Path(os.getenv("KB_SYNC_SOURCE_DIR", "./source_notes"))
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.governance.quality_gate import (
    DEFAULT_QUALITY_REPORT_PATH,
    DataQualityGateError,
    extract_clean_note_title,
    validate_knowledge_dataset,
)
from app.governance.schema_semantics import (
    DEFAULT_SEMANTICS_PATH,
    build_schema_semantics,
    write_schema_semantics,
)

DEFAULT_KB_OUTPUT_DIR = REPO_ROOT / "docs" / "knowledge_base"
DEFAULT_SQL_OUTPUT_PATH = REPO_ROOT / "docker" / "mysql" / "mysql.sql"

EXCLUDED_REL_PATHS = {
    "AGENTS.md",
    "AI与Agent面试/01_面经统计/Agent技术问题统计_2026年08-11月.md",
    "AI与Agent面试/01_面经统计/Agent手撕题统计_2026年08-11月.md",
    "小林面试题/计网/标准版面经.md",
    "Go面试/Go基础_高频知识点笔记.md",
}

TECH_STATS_REL_PATH = "AI与Agent面试/01_面经统计/Agent技术问题统计_2026年08-11月.md"
CODING_STATS_REL_PATH = "AI与Agent面试/01_面经统计/Agent手撕题统计_2026年08-11月.md"
SOURCE_PERIOD = "2026-08~2026-11"

BASE64_IMAGE_MD_RE = re.compile(r"!\[[^\]]*\]\(data:image/[^)]+\)")
BASE64_RAW_RE = re.compile(r"data:image/[^;\s]+;base64,[A-Za-z0-9+/=]+")
LOCAL_FILE_LINK_RE = re.compile(r"\[([^\]]+)\]\(file:///[^)]+\)")
LOCAL_FILE_URI_RE = re.compile(r"file:///Users/[^\s)>]+")
ANSWER_HEADING_RE = re.compile(r"^###\s+(Q\d+)[（(](\d+)次[）)](.*)$", re.MULTILINE)
COMPANY_STAT_RE = re.compile(r"★?([^×、\s]+)×(\d+)")


@dataclass(frozen=True)
class NoteRecord:
    note_id: int
    title: str
    kb_name: str
    sub_category: str
    source_type: str
    file_path: str
    word_count: int
    line_count: int
    question_heading_count: int
    updated_at: str
    answered_codes: tuple[str, ...]


@dataclass(frozen=True)
class QuestionRecord:
    question_code: str
    question_type: str
    category: str
    title: str
    frequency: int
    big_tech_hits: int
    has_note_answer: int
    note_id: int | None
    source_period: str


@dataclass(frozen=True)
class CompanyStatRecord:
    question_code: str
    company: str
    hit_count: int


def sanitize_filename(name: str) -> str:
    """规范化文件名，替换跨平台不支持的字符（如冒号、斜杠等）。"""
    return re.sub(r'[:\\/?*"<>|]+', "_", name).strip()


def clean_markdown_content(text: str) -> str:
    """剥离内嵌 base64 图片与本机绝对路径链接，保留纯正 Markdown 语义。"""
    cleaned = BASE64_IMAGE_MD_RE.sub("[图片略]", text)
    cleaned = BASE64_RAW_RE.sub("[图片略]", cleaned)
    cleaned = LOCAL_FILE_LINK_RE.sub(r"\1", cleaned)
    cleaned = LOCAL_FILE_URI_RE.sub("[本地笔记引用]", cleaned)
    # 折叠因剥离图片产生的连续空行
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip() + "\n"
    return cleaned


def extract_note_title(cleaned_text: str, fallback_stem: str) -> str:
    """安全提取并清洗笔记标题（跳过代码块、剥离 Markdown 强调符并纠正常见拼写）。"""
    title, _repairs = extract_clean_note_title(cleaned_text, fallback_stem)
    return title


def normalize_question_code(raw_code: str) -> str:
    """把 Q01 / Q0311 统一规范为 Q0001 / Q0311，H001 保留 H001。"""
    prefix = raw_code[0].upper()
    digits = int(raw_code[1:])
    if prefix == "Q":
        return f"Q{digits:04d}"
    return f"{prefix}{digits:03d}"


def map_source_to_target(rel_path: str) -> tuple[str, str, str] | None:
    """把源目录相对路径映射到 (kb_name, sub_category, source_type)。"""
    if rel_path in EXCLUDED_REL_PATHS:
        return None
    parts = Path(rel_path).parts
    if not parts or any(part.startswith(".") for part in parts):
        return None
    if not rel_path.lower().endswith(".md"):
        return None

    top = parts[0]
    if top == "AI与Agent面试":
        sub = parts[1] if len(parts) > 2 else "其他"
        mapping = {
            "02_高频核心回答": ("AI与Agent", "高频核心回答", "高频核心回答"),
            "03_体系精讲与导图": ("AI与Agent", "体系精讲与导图", "体系精讲与导图"),
            "04_网页题库原文": ("AI与Agent", "网页题库原文", "网页题库原文"),
        }
        return mapping.get(sub)

    if top == "小林面试题":
        sub = parts[1] if len(parts) > 2 else ""
        mapping = {
            "ai面试题": ("AI与Agent", "AI专项题库", "小林面试题"),
            "GO面试题": ("后端与计算机基础", "Go", "小林面试题"),
            "MySql": ("后端与计算机基础", "MySQL", "小林面试题"),
            "Redis": ("后端与计算机基础", "Redis", "小林面试题"),
            "消息队列": ("后端与计算机基础", "消息队列", "小林面试题"),
            "计网": ("后端与计算机基础", "计算机网络", "小林面试题"),
        }
        return mapping.get(sub)

    if top == "Go面试":
        return ("后端与计算机基础", "Go", "个人总结")

    if top == "计算机基础":
        filename = parts[-1]
        sub_cat = "操作系统" if "操作系统" in filename else "计算机网络"
        return ("后端与计算机基础", sub_cat, "网页标准原文")

    return None


def parse_stats_markdown(
    text: str,
    *,
    code_prefix: str,
    question_type: str,
    min_frequency: int = 2,
    skip_sections: set[str] | None = None,
) -> tuple[list[dict], list[CompanyStatRecord]]:
    """解析统计表格中的题目与大厂考频明细。"""
    skip_sections = skip_sections or set()
    current_category = "未分类"
    questions: list[dict] = []
    company_stats: list[CompanyStatRecord] = []

    row_pattern = re.compile(
        rf"^\|\s*({code_prefix}\d+)\s*\|\s*(.*?)\s*\|\s*\*?\*?(\d+)\*?\*?\s*\|\s*(.*?)\s*\|\s*(.*?)\s*\|$"
    )

    for line in text.splitlines():
        if line.startswith("## "):
            current_category = line[3:].strip()
            continue
        if current_category in skip_sections:
            continue
        match = row_pattern.match(line.strip())
        if not match:
            continue

        raw_code, title, freq_str, companies_col, _sources = match.groups()
        frequency = int(freq_str)
        if frequency < min_frequency:
            continue

        code = normalize_question_code(raw_code)
        parsed_companies = COMPANY_STAT_RE.findall(companies_col)
        big_tech_hits = 0
        for company, count_str in parsed_companies:
            hits = int(count_str)
            big_tech_hits += hits
            company_stats.append(
                CompanyStatRecord(question_code=code, company=company, hit_count=hits)
            )

        questions.append(
            {
                "question_code": code,
                "question_type": question_type,
                "category": current_category,
                "title": title.strip()[:500],
                "frequency": frequency,
                "big_tech_hits": big_tech_hits,
            }
        )

    return questions, company_stats


def _sync_notes_with_repairs(
    source_dir: Path, kb_output_dir: Path
) -> tuple[list[NoteRecord], dict[str, int], list[dict[str, str]]]:
    """清洗并同步笔记到目标目录，返回 (NoteRecord列表, 题号->note_id映射, 自动修复明细)。"""
    if not source_dir.exists():
        raise FileNotFoundError(f"源目录不存在: {source_dir}")

    if kb_output_dir.exists():
        shutil.rmtree(kb_output_dir)
    kb_output_dir.mkdir(parents=True, exist_ok=True)

    candidates: list[tuple[Path, str, str, str, str]] = []
    for src_path in sorted(source_dir.rglob("*.md")):
        rel_str = str(src_path.relative_to(source_dir)).replace("\\", "/")
        mapped = map_source_to_target(rel_str)
        if mapped is None:
            continue
        kb_name, sub_category, source_type = mapped
        candidates.append((src_path, rel_str, kb_name, sub_category, source_type))

    notes: list[NoteRecord] = []
    code_to_note_id: dict[str, int] = {}
    all_repairs: list[dict[str, str]] = []

    for idx, (src_path, _rel_str, kb_name, sub_category, source_type) in enumerate(
        candidates, start=1
    ):
        raw_text = src_path.read_text(encoding="utf-8", errors="ignore")
        if not raw_text.strip():
            continue

        cleaned_text = clean_markdown_content(raw_text)
        clean_name = sanitize_filename(src_path.name)
        rel_target = Path(kb_name) / sub_category / clean_name
        target_path = kb_output_dir / rel_target
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(cleaned_text, encoding="utf-8")

        answered_codes: list[str] = []
        if sub_category == "高频核心回答":
            for raw_code, _freq, _title in ANSWER_HEADING_RE.findall(cleaned_text):
                norm_code = normalize_question_code(raw_code)
                answered_codes.append(norm_code)
                code_to_note_id[norm_code] = idx

        h2_h3_count = len(re.findall(r"^#{2,3}\s+", cleaned_text, re.MULTILINE))
        heading_count = len(answered_codes) if answered_codes else h2_h3_count
        word_count = len(re.sub(r"\s+", "", cleaned_text))
        line_count = len(cleaned_text.splitlines())
        updated_at = datetime.fromtimestamp(src_path.stat().st_mtime).strftime(
            "%Y-%m-%d"
        )
        rel_target_str = str(rel_target).replace("\\", "/")
        title, title_repairs = extract_clean_note_title(
            cleaned_text, Path(clean_name).stem, file_path=rel_target_str
        )
        all_repairs.extend(title_repairs)

        notes.append(
            NoteRecord(
                note_id=idx,
                title=title,
                kb_name=kb_name,
                sub_category=sub_category,
                source_type=source_type,
                file_path=rel_target_str,
                word_count=word_count,
                line_count=line_count,
                question_heading_count=heading_count,
                updated_at=updated_at,
                answered_codes=tuple(answered_codes),
            )
        )

    return notes, code_to_note_id, all_repairs


def sync_notes_and_collect_metadata(
    source_dir: Path, kb_output_dir: Path
) -> tuple[list[NoteRecord], dict[str, int]]:
    """清洗并同步笔记到目标目录，返回 NoteRecord 列表和 题号->note_id 映射。"""
    notes, code_to_note_id, _repairs = _sync_notes_with_repairs(
        source_dir, kb_output_dir
    )
    return notes, code_to_note_id


def sql_escape(value: str) -> str:
    """转义 SQL 字符串字面量中的反斜杠与单引号。"""
    return value.replace("\\", "\\\\").replace("'", "''")


def format_sql_str(value: str | None) -> str:
    if value is None:
        return "NULL"
    return f"'{sql_escape(value)}'"


def render_mysql_sql(
    notes: Iterable[NoteRecord],
    questions: Iterable[QuestionRecord],
    company_stats: Iterable[CompanyStatRecord],
) -> str:
    """渲染完整的 MySQL 初始化脚本内容。"""
    notes_list = list(notes)
    questions_list = list(questions)
    stats_list = list(company_stats)

    lines: list[str] = [
        "-- 个人技术知识库与高频考点业务数据库设计",
        "-- 包含：笔记元数据 (notes)、高频技术/手撕题库 (knowledge_questions)、大厂考频统计 (question_company_stats)",
        f"-- 数据来源：Obsidian 知识库目录自动解析生成（仅收录出现频次 >= 2 的高频题，统计周期 {SOURCE_PERIOD}）",
        "--",
        f"-- 数据规模：notes={len(notes_list)} 篇，knowledge_questions={len(questions_list)} 题，question_company_stats={len(stats_list)} 条",
        "",
        "SET NAMES utf8mb4 COLLATE utf8mb4_unicode_ci;",
        "",
        "CREATE DATABASE IF NOT EXISTS deepsearch_system",
        "    DEFAULT CHARACTER SET utf8mb4",
        "    DEFAULT COLLATE utf8mb4_unicode_ci;",
        "",
        "CREATE DATABASE IF NOT EXISTS deepsearch_business",
        "    DEFAULT CHARACTER SET utf8mb4",
        "    DEFAULT COLLATE utf8mb4_unicode_ci;",
        "USE deepsearch_business;",
        "",
        "-- 1. 知识库笔记元数据表",
        "CREATE TABLE notes (",
        "    note_id INT PRIMARY KEY,",
        "    title VARCHAR(200) NOT NULL,",
        "    kb_name VARCHAR(64) NOT NULL,",
        "    sub_category VARCHAR(64) NOT NULL,",
        "    source_type VARCHAR(64) NOT NULL,",
        "    file_path VARCHAR(255) NOT NULL UNIQUE,",
        "    word_count INT NOT NULL DEFAULT 0,",
        "    line_count INT NOT NULL DEFAULT 0,",
        "    question_heading_count INT NOT NULL DEFAULT 0,",
        "    updated_at DATE NOT NULL,",
        "    INDEX idx_notes_kb_sub (kb_name, sub_category)",
        ") CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;",
        "",
        "-- 2. 高频技术题与手撕题统计表（仅收录出现频次 >= 2 的高频题）",
        "CREATE TABLE knowledge_questions (",
        "    question_code VARCHAR(16) PRIMARY KEY,",
        "    question_type VARCHAR(32) NOT NULL,",
        "    category VARCHAR(64) NOT NULL,",
        "    title VARCHAR(500) NOT NULL,",
        "    frequency INT NOT NULL,",
        "    big_tech_hits INT NOT NULL DEFAULT 0,",
        "    has_note_answer TINYINT(1) NOT NULL DEFAULT 0,",
        "    note_id INT NULL,",
        "    source_period VARCHAR(32) NOT NULL,",
        "    INDEX idx_kq_type_cat (question_type, category),",
        "    INDEX idx_kq_freq (frequency),",
        "    INDEX idx_kq_answered (has_note_answer),",
        "    FOREIGN KEY (note_id) REFERENCES notes(note_id) ON DELETE SET NULL",
        ") CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;",
        "",
        "-- 3. 大厂考频明细表",
        "CREATE TABLE question_company_stats (",
        "    stat_id INT PRIMARY KEY AUTO_INCREMENT,",
        "    question_code VARCHAR(16) NOT NULL,",
        "    company VARCHAR(32) NOT NULL,",
        "    hit_count INT NOT NULL,",
        "    INDEX idx_qcs_company (company),",
        "    INDEX idx_qcs_code (question_code),",
        "    FOREIGN KEY (question_code) REFERENCES knowledge_questions(question_code) ON DELETE CASCADE",
        ") CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;",
        "",
        "-- --- 插入 notes 元数据 ---",
        "INSERT INTO notes (note_id, title, kb_name, sub_category, source_type, file_path, word_count, line_count, question_heading_count, updated_at) VALUES",
    ]

    note_values = [
        f"({n.note_id}, {format_sql_str(n.title)}, {format_sql_str(n.kb_name)}, "
        f"{format_sql_str(n.sub_category)}, {format_sql_str(n.source_type)}, "
        f"{format_sql_str(n.file_path)}, {n.word_count}, {n.line_count}, "
        f"{n.question_heading_count}, {format_sql_str(n.updated_at)})"
        for n in notes_list
    ]
    lines.append(",\n".join(note_values) + ";")
    lines.append("")
    lines.append("-- --- 插入 knowledge_questions 高频题数据 ---")

    batch_size = 100
    for start in range(0, len(questions_list), batch_size):
        batch = questions_list[start : start + batch_size]
        lines.append(
            "INSERT INTO knowledge_questions (question_code, question_type, category, title, frequency, big_tech_hits, has_note_answer, note_id, source_period) VALUES"
        )
        q_values = [
            f"({format_sql_str(q.question_code)}, {format_sql_str(q.question_type)}, "
            f"{format_sql_str(q.category)}, {format_sql_str(q.title)}, {q.frequency}, "
            f"{q.big_tech_hits}, {q.has_note_answer}, "
            f"{'NULL' if q.note_id is None else str(q.note_id)}, {format_sql_str(q.source_period)})"
            for q in batch
        ]
        lines.append(",\n".join(q_values) + ";")
        lines.append("")

    lines.append("-- --- 插入 question_company_stats 大厂考频明细 ---")
    for start in range(0, len(stats_list), batch_size):
        batch = stats_list[start : start + batch_size]
        lines.append(
            "INSERT INTO question_company_stats (question_code, company, hit_count) VALUES"
        )
        s_values = [
            f"({format_sql_str(s.question_code)}, {format_sql_str(s.company)}, {s.hit_count})"
            for s in batch
        ]
        lines.append(",\n".join(s_values) + ";")
        lines.append("")

    lines.extend(
        [
            "-- --- 业务库只读账号与最小授权（供数据库 Agent 只读查询使用） ---",
            "CREATE USER IF NOT EXISTS 'deepsearch_ro'@'%' IDENTIFIED BY 'deepsearch_ro_pass';",
            "GRANT SELECT ON deepsearch_business.* TO 'deepsearch_ro'@'%';",
            "FLUSH PRIVILEGES;",
            "",
        ]
    )

    return "\n".join(lines)


def run_sync(
    source_dir: Path,
    kb_output_dir: Path,
    sql_output_path: Path,
    *,
    build_index: bool = False,
    quality_report_path: Path | None = None,
    semantics_output_path: Path | None = None,
    enforce_quality_gate: bool = True,
) -> dict[str, int]:
    """执行完整知识同步、数据质量门禁、语义层与 SQL 生成，返回关键计数校验信息。"""
    notes, code_to_note_id, repairs = _sync_notes_with_repairs(
        source_dir, kb_output_dir
    )

    tech_text = (source_dir / TECH_STATS_REL_PATH).read_text(encoding="utf-8")
    coding_text = (source_dir / CODING_STATS_REL_PATH).read_text(encoding="utf-8")

    tech_rows, tech_company_stats = parse_stats_markdown(
        tech_text,
        code_prefix="Q",
        question_type="技术问题",
        min_frequency=2,
        skip_sections={"覆盖与分类概览", "来源索引与审计说明"},
    )
    coding_rows, coding_company_stats = parse_stats_markdown(
        coding_text,
        code_prefix="H",
        question_type="手撕编码",
        min_frequency=2,
        skip_sections={"概览", "来源索引"},
    )

    valid_note_ids = {n.note_id for n in notes}
    questions: list[QuestionRecord] = []
    for row in tech_rows + coding_rows:
        note_id = code_to_note_id.get(row["question_code"])
        if note_id is not None and note_id not in valid_note_ids:
            raise AssertionError(f"无效外键 note_id={note_id}")
        questions.append(
            QuestionRecord(
                question_code=row["question_code"],
                question_type=row["question_type"],
                category=row["category"],
                title=row["title"],
                frequency=row["frequency"],
                big_tech_hits=row["big_tech_hits"],
                has_note_answer=1 if note_id is not None else 0,
                note_id=note_id,
                source_period=SOURCE_PERIOD,
            )
        )

    valid_codes = {q.question_code for q in questions}
    company_stats = tech_company_stats + coding_company_stats
    for stat in company_stats:
        if stat.question_code not in valid_codes:
            raise AssertionError(f"无效外键 question_code={stat.question_code}")

    quality_report = validate_knowledge_dataset(
        notes,
        questions,
        company_stats,
        kb_dir=kb_output_dir,
        repairs=repairs,
    )
    if quality_report_path is not None:
        quality_report.save(quality_report_path)
    if enforce_quality_gate and not quality_report.passed:
        raise DataQualityGateError(quality_report)

    sql_content = render_mysql_sql(notes, questions, company_stats)
    sql_output_path.parent.mkdir(parents=True, exist_ok=True)
    sql_output_path.write_text(sql_content, encoding="utf-8")

    if semantics_output_path is not None:
        semantics = build_schema_semantics(
            notes,
            questions,
            company_stats,
            source_period=SOURCE_PERIOD,
        )
        write_schema_semantics(semantics, semantics_output_path)

    answered_count = sum(q.has_note_answer for q in questions)
    summary = {
        "notes": len(notes),
        "tech_questions": len(tech_rows),
        "coding_questions": len(coding_rows),
        "total_questions": len(questions),
        "answered_questions": answered_count,
        "company_stats": len(company_stats),
    }

    if build_index:
        from dataclasses import replace

        from app.rag.config import get_rag_config
        from app.rag.store import LocalHybridKnowledgeBase

        rag_cfg = replace(get_rag_config(), docs_dir=kb_output_dir)
        kb = LocalHybridKnowledgeBase(rag_cfg)
        index_stats = kb.build_index(force_rebuild=True)
        summary["chunks"] = index_stats["total_chunks"]
        summary["retrieval_mode"] = index_stats["retrieval_mode"]

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="同步技术知识库笔记并生成 MySQL SQL")
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=DEFAULT_SOURCE_DIR,
        help="Obsidian 八股源目录（只读）",
    )
    parser.add_argument(
        "--kb-dir",
        type=Path,
        default=DEFAULT_KB_OUTPUT_DIR,
        help="清洗后知识库输出目录",
    )
    parser.add_argument(
        "--sql-path",
        type=Path,
        default=DEFAULT_SQL_OUTPUT_PATH,
        help="MySQL 初始化 SQL 输出路径",
    )
    parser.add_argument(
        "--quality-report-path",
        type=Path,
        default=DEFAULT_QUALITY_REPORT_PATH,
        help="数据质量门禁报告输出路径（JSON）",
    )
    parser.add_argument(
        "--semantics-path",
        type=Path,
        default=DEFAULT_SEMANTICS_PATH,
        help="业务库语义层 YAML 输出路径",
    )
    parser.add_argument(
        "--no-quality-gate",
        action="store_true",
        help="仅生成报告而不阻断错误级质量门禁",
    )
    parser.add_argument(
        "--build-index",
        action="store_true",
        help="同步后立即构建本地混合 RAG 索引",
    )
    args = parser.parse_args()

    summary = run_sync(
        args.source_dir,
        args.kb_dir,
        args.sql_path,
        build_index=args.build_index,
        quality_report_path=args.quality_report_path,
        semantics_output_path=args.semantics_path,
        enforce_quality_gate=not args.no_quality_gate,
    )
    print("[SyncKnowledge] 同步完成:", summary)


if __name__ == "__main__":
    main()
