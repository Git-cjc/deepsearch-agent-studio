"""
MySQL 数据库查询工具模块

封装数据库查询助手使用的三个 LangChain 工具：
list_sql_tables 用于发现真实表名，get_table_data 用于预览字段和样例数据，
execute_sql_query 用于在确认结构后执行自定义查询。
"""

import csv
import io
import os
import re

import sqlglot
from dotenv import load_dotenv
from langchain_core.tools import tool
from mysql.connector import Error, connect
from sqlglot import exp
from sqlglot.errors import SqlglotError

from app.api.monitor import monitor
from app.governance.evidence_ledger import record_evidence
from app.governance.schema_semantics import render_schema_semantics_text

load_dotenv()

_DEFAULT_QUERY_LIMIT = 100


def is_db_semantics_enabled() -> bool:
    """判断数据库语义层工具是否启用（由 ENABLE_DB_SEMANTICS 控制，默认开启）。"""
    return os.getenv("ENABLE_DB_SEMANTICS", "true").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }

# 仅允许顶层只读查询 AST 类型（兼容不同版本 sqlglot）
_ALLOWED_TOP_LEVEL_TYPES = tuple(
    cls
    for name in ("Select", "Union", "Show", "Describe", "Explain")
    if (cls := getattr(exp, name, None)) is not None
)

# Command 回退时仅允许只读元信息命令
_SAFE_COMMAND_KEYWORDS = {"SHOW", "DESCRIBE", "DESC", "EXPLAIN"}

# 遍历整棵 AST 时严格禁止的写/DDL/锁/导出/管理节点
_FORBIDDEN_AST_TYPES = tuple(
    cls
    for name in (
        "Insert",
        "Update",
        "Delete",
        "Drop",
        "Alter",
        "Create",
        "TruncateTable",
        "Truncate",
        "Merge",
        "Into",
        "Lock",
        "Set",
        "Grant",
        "Revoke",
        "LoadData",
        "Call",
        "Transaction",
        "Commit",
        "Rollback",
        "Use",
        "Copy",
        "Pragma",
        "Attach",
        "Detach",
        "Kill",
        "Command",
    )
    if (cls := getattr(exp, name, None)) is not None
)

# 明确禁止访问的系统库与非业务库
_FORBIDDEN_DATABASES = {
    "deepsearch_system",
    "mysql",
    "information_schema",
    "performance_schema",
    "sys",
    "ndbinfo",
}

_FORBIDDEN_COMMAND_PATTERN = re.compile(
    r"\b("
    r"INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE|REPLACE|MERGE|"
    r"GRANT|REVOKE|SET|CALL|LOAD\s+DATA|INTO\s+OUTFILE|INTO\s+DUMPFILE|"
    r"FOR\s+UPDATE|LOCK\s+IN\s+SHARE\s+MODE|FOR\s+SHARE|BEGIN|COMMIT|ROLLBACK"
    r")\b",
    re.IGNORECASE,
)


# 集中读取数据库配置，后续三个工具都复用这份连接参数
def get_db_config():
    """
    从环境变量读取 MySQL 连接配置

    所有数据库工具都通过此函数拿到同一份连接参数，避免每个工具重复读取环境变量
    :return: mysql.connector.connect 可直接使用的连接参数
    """
    config = {
        "host": os.getenv("MYSQL_HOST", "localhost"),
        "port": int(os.getenv("MYSQL_PORT", "3306")),
        "user": os.getenv("AGENT_MYSQL_USER") or os.getenv("MYSQL_USER"),
        "password": os.getenv("AGENT_MYSQL_PASSWORD") or os.getenv("MYSQL_PASSWORD"),
        "database": os.getenv("AGENT_MYSQL_DATABASE")
        or os.getenv("MYSQL_DATABASE", "deepsearch_business"),
        "charset": os.getenv("MYSQL_CHARSET", "utf8mb4"),
        "collation": os.getenv("MYSQL_COLLATION", "utf8mb4_unicode_ci"),
        "autocommit": True,
        "sql_mode": os.getenv("MYSQL_SQL_MODE", "TRADITIONAL"),
    }

    # 去掉未配置的可选项，避免把 None 传给 mysql.connector 造成连接参数异常
    config = {k: v for k, v in config.items() if v is not None}

    # user/password/database 是本教程工具能正常查询业务库的最小必要配置
    required_keys = ["user", "password", "database"]
    missing_keys = [k for k in required_keys if k not in config]
    if missing_keys:
        raise ValueError(f"缺失数据库核心配置：{', '.join(missing_keys)}")

    return config


def _get_allowed_business_database() -> str:
    return (
        os.getenv("AGENT_MYSQL_DATABASE")
        or os.getenv("MYSQL_DATABASE")
        or "deepsearch_business"
    ).strip().lower()


def _validate_database_name(db_name: str, allowed_db: str) -> None:
    normalized = db_name.strip().strip("`\"'").lower()
    if not normalized:
        return
    if normalized in _FORBIDDEN_DATABASES or normalized != allowed_db:
        raise ValueError(f"禁止访问系统库或非业务数据库：{normalized}")


def _validate_table_name(table_name: str) -> str:
    if not isinstance(table_name, str) or not re.fullmatch(r"[A-Za-z0-9_]+", table_name):
        raise ValueError("表名只能包含字母、数字和下划线")
    return table_name


def _validate_safe_command(statement: exp.Command, allowed_db: str) -> None:
    cmd_name = str(statement.this or "").strip()
    cmd_head = cmd_name.split(None, 1)[0].upper() if cmd_name else ""
    if cmd_head not in _SAFE_COMMAND_KEYWORDS:
        raise ValueError("数据库助手只允许执行只读查询")

    raw_expr = str(statement.expression or "")
    if _FORBIDDEN_COMMAND_PATTERN.search(raw_expr):
        raise ValueError("数据库助手只允许执行只读查询，禁止写/DDL/锁/导出操作")

    for db_match in re.finditer(r"`?([A-Za-z0-9_]+)`?\s*\.", raw_expr):
        _validate_database_name(db_match.group(1), allowed_db)

    for db_match in re.finditer(
        r"\b(?:FROM|IN)\s+`?([A-Za-z0-9_]+)`?(?:\s|$)", raw_expr, re.IGNORECASE
    ):
        candidate = db_match.group(1).lower()
        if candidate in _FORBIDDEN_DATABASES:
            raise ValueError(f"禁止访问系统库或非业务数据库：{candidate}")


def _normalize_readonly_query(query: str) -> str:
    """
    使用 sqlglot AST 严格校验只读 MySQL 查询，并为顶层 SELECT/UNION 自动补全 LIMIT 100
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("SQL 查询不能为空")

    try:
        parsed = sqlglot.parse(query, read="mysql")
    except SqlglotError as exc:
        raise ValueError(f"SQL 语法不合法或包含不支持的语句：{exc}") from exc

    statements = [stmt for stmt in parsed if stmt is not None]
    if not statements:
        raise ValueError("SQL 查询不能为空")
    if len(statements) > 1:
        raise ValueError("禁止执行多条 SQL")

    statement = statements[0]
    allowed_db = _get_allowed_business_database()

    if isinstance(statement, exp.Command):
        _validate_safe_command(statement, allowed_db)
        return statement.sql(dialect="mysql")

    if not isinstance(statement, _ALLOWED_TOP_LEVEL_TYPES):
        raise ValueError("数据库助手只允许执行只读查询")

    # 遍历整棵 AST，严格拦截任何写操作、DDL、行锁、导出或管理命令节点
    for node in statement.walk():
        if isinstance(node, _FORBIDDEN_AST_TYPES):
            if isinstance(node, exp.Lock):
                raise ValueError("禁止执行带锁查询（FOR UPDATE / LOCK IN SHARE MODE）")
            if isinstance(node, exp.Into):
                raise ValueError("禁止执行数据导出或写入目标表操作（INTO）")
            raise ValueError("数据库助手只允许执行只读查询，禁止写/DDL/管理操作")

    # 双重校验查询节点上的锁属性
    for query_node in statement.find_all((exp.Select, exp.Union)):
        if query_node.args.get("locks"):
            raise ValueError("禁止执行带锁查询（FOR UPDATE / LOCK IN SHARE MODE）")

    # 校验所有 Table 节点的 catalog/db，禁止跨库读取系统库或非业务库
    for table in statement.find_all(exp.Table):
        if table.catalog:
            _validate_database_name(table.catalog, allowed_db)
        if table.db:
            _validate_database_name(table.db, allowed_db)

    # 校验 SHOW ... FROM <db> 中的显式库名
    for show_node in statement.find_all(exp.Show):
        db_node = show_node.args.get("db")
        if db_node is not None:
            db_name = db_node.name if hasattr(db_node, "name") else str(db_node)
            _validate_database_name(db_name, allowed_db)

    # 顶层 SELECT / UNION 未显式设置外层 LIMIT 时，通过 AST 自动追加 LIMIT 100
    if isinstance(statement, (exp.Select, exp.Union)) and statement.args.get("limit") is None:
        statement = statement.limit(_DEFAULT_QUERY_LIMIT)

    return statement.sql(dialect="mysql")


def _format_rows_as_csv(columns: list[str], rows: list[tuple]) -> str:
    """
    使用标准库 csv.writer 规范格式化查询结果，确保逗号、双引号与换行符正确转义
    """
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow(row)
    return output.getvalue().removesuffix("\n")


@tool
def get_schema_semantics(table_name: str = "") -> str:
    """
    获取业务数据库语义层定义（表/字段含义、统计口径、大厂别名映射与标准 SQL JOIN 模板）。

    受环境变量 ENABLE_DB_SEMANTICS 控制（默认开启）。
    建议在编写复杂筛选、大厂考频统计或多表 JOIN SQL 前优先调用本工具，减少别名与口径误判。
    :param table_name: 可选，指定表名（notes / knowledge_questions / question_company_stats）；留空返回完整业务语义层与标准 JOIN 模板
    :return: 结构化语义层说明文本
    """
    monitor.report_tool(
        tool_name="数据库语义层查询工具：get_schema_semantics",
        args={"table_name": table_name},
    )

    if not is_db_semantics_enabled():
        msg = (
            "数据库语义层当前已关闭（ENABLE_DB_SEMANTICS=false），"
            "请直接使用 list_sql_tables 和 get_table_data 确认表结构与数据格式。"
        )
        monitor.report_tool_result("数据库语义层查询工具：get_schema_semantics", output_summary=msg)
        return msg

    try:
        out = render_schema_semantics_text(table_name=table_name)
        monitor.report_tool_result("数据库语义层查询工具：get_schema_semantics", output_summary=out)
        return out
    except Exception as exc:
        err = f"读取数据库语义层失败：{str(exc)}"
        monitor.report_tool_result("数据库语义层查询工具：get_schema_semantics", output_summary=err, error=err)
        return err


@tool
def list_sql_tables() -> str:
    """
    查询当前数据库中所有可用表

    作用：让模型先识别真实可用的表名，方便后续预览表结构和编写自定义 SQL。
    :return: 有表：可用的表有：表1,表2,表3...
             没有表：没有可用的表
             出现异常：查询出现异常：异常信息
    """

    # 埋点：工具一被调用，前端可以展示当前正在查询数据库表名
    monitor.report_tool(tool_name="数据库表名查询工具：list_sql_tables", args={})

    # MySQL 查询的固定步骤：
    # 1. 创建连接
    # 2. 创建 cursor
    # 3. 执行 SQL
    # 4. 获取返回结果
    # 5. 释放连接和 cursor 资源
    # 这里捕获异常并返回中文提示，避免工具报错直接中断 Agent 执行链路
    try:
        config = get_db_config()
        # 使用 with 管理连接和游标，查询结束后自动释放数据库资源
        with connect(**config) as conn:
            with conn.cursor() as cursor:
                sql = "SHOW TABLES"
                cursor.execute(sql)

                # SHOW TABLES 返回形如：[("drugs",), ("inventory",), ("sales_records",)]
                tables = cursor.fetchall()
                if not tables:
                    out = "没有可用的表"
                    monitor.report_tool_result("数据库表名查询工具：list_sql_tables", output_summary=out)
                    return out

                # 取每个元组的第一个元素，拼成模型容易阅读的表名列表
                table_names = [table[0] for table in tables]
                out = f"可用的表有：{', '.join(table_names)}"
                monitor.report_tool_result("数据库表名查询工具：list_sql_tables", output_summary=out)
                return out
    except (Error, ValueError) as e:
        err = f"查询出现异常：{str(e)}"
        monitor.report_tool_result("数据库表名查询工具：list_sql_tables", output_summary=err, error=err)
        return err


@tool
def get_table_data(table_name) -> str:
    """
    查询指定表的前 100 行数据

    当前工具调用之前，应先调用 list_sql_tables 完成表名校验。
    此工具的作用：
    1. 完成单表样例数据查询
    2. 为多表查询提供表结构信息和数据格式参考
    :param table_name: 表名
    :return: CSV 格式数据
             1. 第一行是列信息，列之间使用英文逗号分隔
             2. 第二行开始是表数据，值之间也使用英文逗号分隔
             3. 行和行之间使用 \n 分隔
             4. 至多查询 100 条表数据
             例如：
                id,name,age\n -> 列头
                1,张三,18\n
                1,张三,18\n
                1,张三,18\n -> 至多查询 100 条
    """
    # 埋点：工具二被调用，前端可以展示当前正在预览哪张表
    monitor.report_tool(
        tool_name="数据库表数据查询工具：get_table_data",
        args={"table_name": table_name},
    )

    # 查询流程同样是：参数校验 -> 连接 -> cursor -> 执行 SQL -> 获取列信息和数据 -> 自动释放资源
    try:
        safe_table_name = _validate_table_name(table_name)
        config = get_db_config()
        with connect(**config) as conn:
            with conn.cursor() as cursor:
                sql = f"SELECT * FROM {safe_table_name} LIMIT {_DEFAULT_QUERY_LIMIT}"
                cursor.execute(sql)

                # cursor.description 保存查询结果的列元信息
                # 如果 SQL 没有结果集，description 可能为 None
                description = cursor.description
                if not description:
                    out = f"数据表 {table_name} 暂无数据。"
                    monitor.report_tool_result("数据库表数据查询工具：get_table_data", output_summary=out)
                    return out

                columns = [desc[0] for desc in description]
                rows = cursor.fetchall()
                out = _format_rows_as_csv(columns, rows)
                monitor.report_tool_result("数据库表数据查询工具：get_table_data", output_summary=out)
                return out
    except (Error, ValueError) as e:
        err = f"查询出现异常：{str(e)}"
        monitor.report_tool_result("数据库表数据查询工具：get_table_data", output_summary=err, error=err)
        return err


@tool
def execute_sql_query(query) -> str:
    """
    执行自定义 SQL 查询

    切记：执行之前，需要通过 list_sql_tables 明确真实表名，
    再通过 get_table_data 明确表结构和数据格式。
    适合多表关联、筛选、聚合、排序等复杂查询。
    :param query: 要执行的自定义 SQL 语句
    :return: CSV 格式数据
             1. 第一行是列信息，列之间使用英文逗号分隔
             2. 第二行开始是表数据，值之间也使用英文逗号分隔
             3. 行和行之间使用 \n 分隔
             例如：
                id,name,age\n -> 列头
                1,张三,18\n
                1,张三,18\n
    """
    # 埋点：记录模型最终生成的 SQL，便于教学时观察是否真的落到了正确表字段上
    monitor.report_tool(
        tool_name="数据库表数据查询工具：execute_sql_query", args={"query": query}
    )

    # 自定义查询和 get_table_data 的结果处理逻辑一致：
    # AST 校验 -> 连接 -> 执行 SQL -> 读取 description 得到列名 -> fetchall 得到数据 -> CSV 返回
    try:
        safe_query = _normalize_readonly_query(query)
        config = get_db_config()
        with connect(**config) as conn:
            with conn.cursor() as cursor:
                cursor.execute(safe_query)

                # 非查询类 SQL 没有结果集描述，这里统一返回提示，避免工具调用直接抛错给模型
                description = cursor.description
                if not description:
                    out = f"执行自定义 SQL 语句没有查询结果，SQL 为：{safe_query}"
                    monitor.report_tool_result("数据库表数据查询工具：execute_sql_query", output_summary=out)
                    return out

                columns = [desc[0] for desc in description]
                rows = cursor.fetchall()
                csv_out = _format_rows_as_csv(columns, rows)
                db_name = config.get("database", "deepsearch_business")
                scope_text = f"{db_name} 2026-08~2026-11 频次>=2"
                compact_sql = " ".join(safe_query.split())
                evidence_id = record_evidence(
                    source_type="sql",
                    source_ref=f"口径: {scope_text} | SQL: {compact_sql}",
                    evidence=csv_out,
                    claim=f"SQL 查询返回 {len(rows)} 行，字段: {', '.join(columns[:10])}",
                    tool_name="execute_sql_query",
                    sql=compact_sql,
                )
                if evidence_id:
                    out = (
                        f"[证据ID: {evidence_id} | 口径: {scope_text} | SQL: {compact_sql}]\n"
                        f"{csv_out}"
                    )
                else:
                    out = csv_out
                monitor.report_tool_result("数据库表数据查询工具：execute_sql_query", output_summary=out)
                return out
    except (Error, ValueError) as e:
        err = f"查询出现异常：{str(e)}"
        monitor.report_tool_result("数据库表数据查询工具：execute_sql_query", output_summary=err, error=err)
        return err


if __name__ == "__main__":
    # 本地调试入口：直接运行本文件可验证 .env 中的 MySQL 连接配置是否可用
    print(
        execute_sql_query.invoke(
            {
                "query": "SELECT question_code, category, frequency, big_tech_hits FROM knowledge_questions ORDER BY frequency DESC LIMIT 10"
            }
        )
    )
