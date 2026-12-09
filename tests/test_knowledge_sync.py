import sqlite3
from pathlib import Path

from scripts.sync_knowledge_data import (
    clean_markdown_content,
    normalize_question_code,
    parse_stats_markdown,
    run_sync,
    sanitize_filename,
)


def test_clean_markdown_and_sanitize_filename():
    assert sanitize_filename("1.TCP:IP网络模型有哪几层.md") == "1.TCP_IP网络模型有哪几层.md"

    raw = (
        "# 标题\n\n"
        "> 参考：[导图](file:///Users/alice/Documents/八股/导图.md)\n\n"
        "![图1](data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAUA)\n\n"
        "正文保留。\n"
    )
    cleaned = clean_markdown_content(raw)
    assert "data:image" not in cleaned
    assert "file:///Users" not in cleaned
    assert "参考：导图" in cleaned
    assert "[图片略]" in cleaned


def test_normalize_question_code():
    assert normalize_question_code("Q01") == "Q0001"
    assert normalize_question_code("Q0311") == "Q0311"
    assert normalize_question_code("H1") == "H001"


def test_parse_stats_markdown_filters_min_frequency():
    sample = """
## Agent基础
| 编号 | 技术面试问题（题意归一） | 出现次数（篇） | ★ 大厂来源（篇） | 全部来源 |
| --- | --- | ---: | --- | --- |
| Q0001 | 为什么选固定 Workflow？ | **22** | ★字节×6、★阿里×2 | [S010] |
| Q0008 | Agent 开发主要包含哪些工作？ | 1 | — | [S123] |
"""
    questions, stats = parse_stats_markdown(
        sample,
        code_prefix="Q",
        question_type="技术问题",
        min_frequency=2,
    )
    assert len(questions) == 1
    assert questions[0]["question_code"] == "Q0001"
    assert questions[0]["big_tech_hits"] == 8
    assert [(s.company, s.hit_count) for s in stats] == [("字节", 6), ("阿里", 2)]


def test_run_sync_end_to_end_on_synthetic_vault(tmp_path):
    source_dir = tmp_path / "vault"
    (source_dir / "AI与Agent面试" / "01_面经统计").mkdir(parents=True)
    (source_dir / "AI与Agent面试" / "02_高频核心回答").mkdir(parents=True)
    (source_dir / "小林面试题" / "计网").mkdir(parents=True)

    (source_dir / "AGENTS.md").write_text("# 规范", encoding="utf-8")
    (source_dir / "小林面试题" / "计网" / "标准版面经.md").write_text("", encoding="utf-8")
    (source_dir / "小林面试题" / "计网" / "1.TCP:IP模型.md").write_text(
        "# TCP/IP\n\n四层结构。", encoding="utf-8"
    )
    (source_dir / "AI与Agent面试" / "02_高频核心回答" / "01_高频.md").write_text(
        "# 高频\n\n### Q01（22次）为什么选固定 Workflow？\n回答内容。\n",
        encoding="utf-8",
    )
    (source_dir / "AI与Agent面试" / "01_面经统计" / "Agent技术问题统计_2026年08-11月.md").write_text(
        "## Agent基础\n"
        "| Q0001 | 为什么选固定 Workflow？ | **22** | ★字节×6 | [S01] |\n"
        "| Q0002 | 单次问题 | 1 | — | [S02] |\n",
        encoding="utf-8",
    )
    (source_dir / "AI与Agent面试" / "01_面经统计" / "Agent手撕题统计_2026年08-11月.md").write_text(
        "## 算法\n| H001 | 三数之和 | **6** | ★字节×3 | [S01] |\n",
        encoding="utf-8",
    )

    kb_dir = tmp_path / "kb"
    sql_path = tmp_path / "mysql.sql"
    summary = run_sync(source_dir, kb_dir, sql_path, build_index=False)

    assert summary == {
        "notes": 2,
        "tech_questions": 1,
        "coding_questions": 1,
        "total_questions": 2,
        "answered_questions": 1,
        "company_stats": 2,
    }
    assert (kb_dir / "后端与计算机基础" / "计算机网络" / "1.TCP_IP模型.md").exists()
    sql_text = sql_path.read_text(encoding="utf-8")
    assert "CREATE TABLE notes" in sql_text
    assert "CREATE TABLE knowledge_questions" in sql_text
    assert "CREATE TABLE question_company_stats" in sql_text


def test_generated_repo_mysql_sql_integrity():
    sql_path = Path(__file__).resolve().parents[1] / "docker" / "mysql" / "mysql.sql"
    assert sql_path.exists()
    sql_text = sql_path.read_text(encoding="utf-8")
    assert "notes=27 篇，knowledge_questions=732 题，question_company_stats=1151 条" in sql_text
    assert "CREATE TABLE knowledge_questions" in sql_text
    assert "'Q0001'" in sql_text
    assert "'H001'" in sql_text
    assert sqlite3.sqlite_version  # sanity check runtime
