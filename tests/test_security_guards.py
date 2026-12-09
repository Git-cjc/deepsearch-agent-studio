import csv
import io
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ.setdefault("SYSTEM_DATABASE_URL", "sqlite:////tmp/deepsearch_agents_test.db")

import pytest
from mysql.connector import Error as MySQLError

from app.tools import db_tools
from app.tools.db_tools import (
    _format_rows_as_csv,
    _normalize_readonly_query,
    execute_sql_query,
    get_table_data,
)
from app.tools.markdown_tools import generate_markdown
from app.tools.pdf_tools import convert_md_to_pdf
from app.tools.upload_file_read_tool import read_file_content
from app.utils.path_utils import SANDBOX_ACCESS_DENIED_MSG, resolve_path
from scripts.sync_knowledge_data import (
    CompanyStatRecord,
    NoteRecord,
    QuestionRecord,
    render_mysql_sql,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# =====================================================================
# 1. 路径安全沙箱测试（path_utils 及 3 个文件工具）
# =====================================================================


def test_resolve_path_allows_normal_relative_and_virtual_prefixes(tmp_path):
    session_dir = tmp_path / "session_alpha"
    session_dir.mkdir()

    # 普通相对路径与子目录路径
    assert resolve_path("report.md", str(session_dir)) == str(
        (session_dir / "report.md").resolve()
    )
    assert resolve_path("sub/notes.md", str(session_dir)) == str(
        (session_dir / "sub" / "notes.md").resolve()
    )

    # 虚拟前缀剥离
    for virtual in (
        "/workspace/report.md",
        "/mnt/data/sub/report.md",
        "/home/user/report.md",
    ):
        resolved = Path(resolve_path(virtual, str(session_dir)))
        assert resolved.is_relative_to(session_dir.resolve())
        assert resolved.name == "report.md"

    # 重复 session_name / output 前缀规整
    assert resolve_path("output/report.md", str(session_dir)) == str(
        (session_dir / "report.md").resolve()
    )
    assert resolve_path("session_alpha/report.md", str(session_dir)) == str(
        (session_dir / "report.md").resolve()
    )
    assert resolve_path("output/session_alpha/sub/report.md", str(session_dir)) == str(
        (session_dir / "sub" / "report.md").resolve()
    )

    # 会话目录内的合法绝对路径（含重复嵌套 session_name）
    nested_abs = str(session_dir / "session_alpha" / "report.md")
    assert resolve_path(nested_abs, str(session_dir)) == str(
        (session_dir / "report.md").resolve()
    )


@pytest.mark.parametrize(
    "malicious_path",
    [
        "../secret.txt",
        "../../etc/passwd",
        "sub/../../secret.txt",
        "output/../../secret.txt",
        "/workspace/../secret.txt",
        "/mnt/data/../../etc/passwd",
        "/etc/passwd",
        "../updated/secret.txt",
    ],
)
def test_resolve_path_blocks_traversal_and_external_paths(tmp_path, malicious_path):
    session_dir = tmp_path / "session_alpha"
    session_dir.mkdir()

    with pytest.raises(ValueError, match=SANDBOX_ACCESS_DENIED_MSG):
        resolve_path(malicious_path, str(session_dir))


def test_resolve_path_blocks_external_absolute_sibling(tmp_path):
    session_dir = tmp_path / "session_alpha"
    outside_dir = tmp_path / "session_alpha_other"
    session_dir.mkdir()
    outside_dir.mkdir()
    outside_file = outside_dir / "secret.md"
    outside_file.write_text("secret", encoding="utf-8")

    with pytest.raises(ValueError, match=SANDBOX_ACCESS_DENIED_MSG):
        resolve_path(str(outside_file), str(session_dir))


def test_resolve_path_blocks_symlink_escape(tmp_path):
    session_dir = tmp_path / "session_alpha"
    outside_dir = tmp_path / "outside"
    session_dir.mkdir()
    outside_dir.mkdir()

    outside_file = outside_dir / "secret.txt"
    outside_file.write_text("top-secret", encoding="utf-8")

    # 指向外部文件的软链接
    file_link = session_dir / "leak.txt"
    file_link.symlink_to(outside_file)
    with pytest.raises(ValueError, match=SANDBOX_ACCESS_DENIED_MSG):
        resolve_path("leak.txt", str(session_dir))

    # 指向外部目录的软链接（访问其下尚不存在的新文件）
    dir_link = session_dir / "escape_dir"
    dir_link.symlink_to(outside_dir)
    with pytest.raises(ValueError, match=SANDBOX_ACCESS_DENIED_MSG):
        resolve_path("escape_dir/new_file.md", str(session_dir))


def test_resolve_path_removes_bare_updated_escape(tmp_path):
    session_dir = tmp_path / "session_alpha"
    session_dir.mkdir()

    # 相对路径 updated/file.md 必须被严格留在 session_dir 内，不得逃逸到项目根目录 updated/
    resolved = Path(resolve_path("updated/upload.md", str(session_dir)))
    assert resolved == (session_dir / "updated" / "upload.md").resolve()
    assert resolved.is_relative_to(session_dir.resolve())

    # 外部绝对路径包含 updated/ 也必须被拒绝
    outside_updated = tmp_path / "updated" / "secret.md"
    with pytest.raises(ValueError, match=SANDBOX_ACCESS_DENIED_MSG):
        resolve_path(str(outside_updated), str(session_dir))


def test_file_tools_catch_value_error_and_return_chinese_message(tmp_path, monkeypatch):
    session_dir = tmp_path / "session_tools"
    session_dir.mkdir()

    monkeypatch.setattr(
        "app.tools.upload_file_read_tool.get_session_context", lambda: str(session_dir)
    )
    monkeypatch.setattr(
        "app.tools.markdown_tools.get_session_context", lambda: str(session_dir)
    )
    monkeypatch.setattr(
        "app.tools.pdf_tools.get_session_context", lambda: str(session_dir)
    )

    read_res = read_file_content.invoke({"filename": "../secret.txt"})
    assert SANDBOX_ACCESS_DENIED_MSG in read_res

    md_res = generate_markdown.invoke(
        {"content": "# hijack", "filename": "evil.md", "path": "../../outside"}
    )
    assert SANDBOX_ACCESS_DENIED_MSG in md_res
    assert not (tmp_path / "evil.md").exists()

    pdf_res = convert_md_to_pdf.invoke({"md_filename": "/etc/passwd"})
    assert SANDBOX_ACCESS_DENIED_MSG in pdf_res

    # 输入合法但输出 PDF 越界时也必须拦截
    valid_md = session_dir / "ok.md"
    valid_md.write_text("# OK", encoding="utf-8")
    pdf_out_res = convert_md_to_pdf.invoke(
        {"md_filename": "ok.md", "pdf_filename": "../escape.pdf"}
    )
    assert SANDBOX_ACCESS_DENIED_MSG in pdf_out_res


# =====================================================================
# 2. sqlglot AST SQL 只读安全校验测试
# =====================================================================


def test_sqlglot_allows_readonly_queries_and_appends_limit():
    q1 = _normalize_readonly_query("SELECT * FROM notes")
    assert "LIMIT 100" in q1.upper()

    q2 = _normalize_readonly_query(
        "WITH cte AS (SELECT note_id, title FROM notes) SELECT * FROM cte"
    )
    assert q2.upper().startswith("WITH")
    assert "LIMIT 100" in q2.upper()

    q3 = _normalize_readonly_query(
        "SELECT title FROM notes UNION SELECT title FROM knowledge_questions"
    )
    assert "UNION" in q3.upper()
    assert q3.upper().endswith("LIMIT 100")

    # 子查询有 LIMIT 但外层无 LIMIT 时，仍自动补充外层 LIMIT 100
    q4 = _normalize_readonly_query(
        "SELECT * FROM (SELECT * FROM notes LIMIT 5) AS sub"
    )
    assert q4.upper().endswith("LIMIT 100")

    # 外层已有 LIMIT 时保持原值
    q5 = _normalize_readonly_query("SELECT * FROM notes LIMIT 15")
    assert "LIMIT 15" in q5.upper()
    assert "LIMIT 100" not in q5.upper()

    # 显式指定业务库合法
    q6 = _normalize_readonly_query("SELECT * FROM deepsearch_business.notes LIMIT 5")
    assert "deepsearch_business" in q6

    # SHOW / DESCRIBE / DESC / EXPLAIN 放行
    assert "SHOW" in _normalize_readonly_query("SHOW TABLES").upper()
    assert "DESCRIBE" in _normalize_readonly_query("DESCRIBE notes").upper()
    assert "DESCRIBE" in _normalize_readonly_query("DESC notes").upper()
    assert "NOTES" in _normalize_readonly_query("EXPLAIN SELECT * FROM notes").upper()


@pytest.mark.parametrize(
    "bad_sql",
    [
        "",
        "   ",
        "-- only comment",
        ";",
        "SELECT 1; SELECT 2",
        "SELECT * FROM notes; DROP TABLE notes",
        "/* bypass */ INSERT INTO notes (note_id) VALUES (999)",
        "-- comment\nDELETE FROM notes WHERE note_id = 1",
        "INSERT INTO notes (note_id) VALUES (1)",
        "UPDATE notes SET title = 'hacked' WHERE note_id = 1",
        "DELETE FROM notes",
        "DROP TABLE notes",
        "ALTER TABLE notes ADD COLUMN x INT",
        "CREATE TABLE evil (id INT)",
        "TRUNCATE TABLE notes",
        "REPLACE INTO notes (note_id) VALUES (1)",
        "SET GLOBAL max_connections = 1",
        "GRANT ALL PRIVILEGES ON *.* TO 'evil'@'%'",
        "REVOKE SELECT ON deepsearch_business.* FROM 'deepsearch_ro'@'%'",
        "CALL dangerous_proc()",
        "LOCK TABLES notes WRITE",
        "BEGIN",
        "COMMIT",
        "ROLLBACK",
        "USE deepsearch_system",
        "LOAD DATA INFILE '/etc/passwd' INTO TABLE notes",
        "EXPLAIN DELETE FROM notes",
        "WITH cte AS (SELECT 1) INSERT INTO notes (note_id) SELECT * FROM cte",
        "SELECT * FROM notes INTO OUTFILE '/tmp/dump.csv'",
        "SELECT * FROM notes INTO DUMPFILE '/tmp/dump.bin'",
        "SELECT * FROM notes FOR UPDATE",
        "SELECT * FROM notes LOCK IN SHARE MODE",
        "SELECT * FROM notes FOR SHARE",
        "SELECT * FROM deepsearch_system.tasks",
        "SELECT * FROM `deepsearch_system`.`tasks`",
        "SELECT * FROM (SELECT * FROM deepsearch_system.tasks) t",
        "SELECT 1 UNION SELECT id FROM deepsearch_system.tasks",
        "SELECT * FROM information_schema.tables",
        "SELECT * FROM mysql.user",
        "SELECT * FROM performance_schema.threads",
        "SELECT * FROM sys.version",
        "SELECT * FROM other_unknown_db.secrets",
        "DESCRIBE deepsearch_system.tasks",
        "SHOW TABLES FROM deepsearch_system",
        "SHOW COLUMNS FROM deepsearch_system.tasks",
        "EXPLAIN SELECT * FROM information_schema.tables",
    ],
)
def test_sqlglot_blocks_unsafe_and_cross_db_queries(bad_sql):
    with pytest.raises(ValueError):
        _normalize_readonly_query(bad_sql)


def test_db_tools_catch_value_error_and_mysql_error(monkeypatch):
    # SQL 校验失败直接被 execute_sql_query 捕获并返回中文异常，无需真正连接数据库
    res_bad_sql = execute_sql_query.invoke({"query": "DROP TABLE notes"})
    assert res_bad_sql.startswith("查询出现异常：")

    # 非法表名直接被 get_table_data 捕获并返回中文异常
    res_bad_table = get_table_data.invoke({"table_name": "notes; DROP TABLE notes"})
    assert res_bad_table.startswith("查询出现异常：")

    # 模拟 MySQL 驱动抛出 Error 时也被正确捕获
    monkeypatch.setattr(
        db_tools,
        "get_db_config",
        lambda: {"user": "deepsearch_ro", "password": "p", "database": "deepsearch_business"},
    )
    with patch.object(db_tools, "connect", side_effect=MySQLError("access denied")):
        res_err1 = execute_sql_query.invoke({"query": "SELECT * FROM notes"})
        res_err2 = get_table_data.invoke({"table_name": "notes"})
    assert "查询出现异常：access denied" in res_err1
    assert "查询出现异常：access denied" in res_err2


# =====================================================================
# 3. csv.writer 规范转义测试
# =====================================================================


def test_format_rows_as_csv_handles_commas_quotes_and_newlines():
    columns = ["id", "title", "content"]
    rows = [
        (1, 'Agent, "RAG" 架构', "第一行\n第二行,含逗号"),
        (2, "普通标题", '带""双引号""与\n换行'),
    ]

    csv_text = _format_rows_as_csv(columns, rows)
    parsed = list(csv.reader(io.StringIO(csv_text)))

    assert parsed == [
        ["id", "title", "content"],
        ["1", 'Agent, "RAG" 架构', "第一行\n第二行,含逗号"],
        ["2", "普通标题", '带""双引号""与\n换行'],
    ]


def test_get_table_data_and_execute_sql_query_use_csv_writer(monkeypatch):
    fake_cursor = MagicMock()
    fake_cursor.description = [("id",), ("summary",)]
    fake_cursor.fetchall.return_value = [
        (1, '含逗号, "引号"\n与换行'),
    ]

    fake_conn = MagicMock()
    fake_conn.__enter__.return_value = fake_conn
    fake_conn.cursor.return_value.__enter__.return_value = fake_cursor

    monkeypatch.setattr(
        db_tools,
        "get_db_config",
        lambda: {"user": "deepsearch_ro", "password": "p", "database": "deepsearch_business"},
    )

    with patch.object(db_tools, "connect", return_value=fake_conn):
        table_csv = get_table_data.invoke({"table_name": "notes"})
        query_csv = execute_sql_query.invoke({"query": "SELECT id, summary FROM notes"})

    for output in (table_csv, query_csv):
        parsed = list(csv.reader(io.StringIO(output)))
        assert parsed == [
            ["id", "summary"],
            ["1", '含逗号, "引号"\n与换行'],
        ]


# =====================================================================
# 4. 只读账号 SQL、Compose 与 .env.example 清理校验
# =====================================================================


def test_readonly_user_sql_and_config_hardening():
    rendered = render_mysql_sql(
        notes=[
            NoteRecord(
                note_id=1,
                title="Test",
                kb_name="AI",
                sub_category="Agent",
                source_type="笔记",
                file_path="AI/Agent/test.md",
                word_count=10,
                line_count=2,
                question_heading_count=1,
                updated_at="2026-11-30",
                answered_codes=(),
            )
        ],
        questions=[
            QuestionRecord(
                question_code="Q0001",
                question_type="技术问题",
                category="Agent",
                title="什么是 Agent",
                frequency=5,
                big_tech_hits=2,
                has_note_answer=1,
                note_id=1,
                source_period="2026-08~2026-11",
            )
        ],
        company_stats=[CompanyStatRecord(question_code="Q0001", company="字节", hit_count=2)],
    )
    for snippet in (
        "CREATE USER IF NOT EXISTS 'deepsearch_ro'@'%' IDENTIFIED BY 'deepsearch_ro_pass';",
        "GRANT SELECT ON deepsearch_business.* TO 'deepsearch_ro'@'%';",
        "FLUSH PRIVILEGES;",
    ):
        assert snippet in rendered

    repo_sql = (REPO_ROOT / "docker" / "mysql" / "mysql.sql").read_text(encoding="utf-8")
    assert "CREATE USER IF NOT EXISTS 'deepsearch_ro'@'%' IDENTIFIED BY 'deepsearch_ro_pass';" in repo_sql
    assert "GRANT SELECT ON deepsearch_business.* TO 'deepsearch_ro'@'%';" in repo_sql
    assert "FLUSH PRIVILEGES;" in repo_sql

    compose_text = (REPO_ROOT / "docker" / "docker-compose.yaml").read_text(encoding="utf-8")
    assert compose_text.count("AGENT_MYSQL_USER: ${AGENT_MYSQL_USER:-deepsearch_ro}") == 2
    assert compose_text.count("AGENT_MYSQL_PASSWORD: ${AGENT_MYSQL_PASSWORD:-deepsearch_ro_pass}") == 2

    env_example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "tvly-dev-" not in env_example
    assert "TAVILY_API_KEY=\n" in env_example
    assert "AGENT_MYSQL_USER" in env_example
    assert "AGENT_MYSQL_PASSWORD" in env_example
    assert "AGENT_MYSQL_DATABASE" in env_example
