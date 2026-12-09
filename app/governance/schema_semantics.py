"""业务数据库语义层自动生成与加载模块。

负责基于同步出的真实业务库元数据与枚举分布，自动生成
`app/governance/schema_semantics.yaml`，并在运行时为数据库查询助手提供只读语义上下文。
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SEMANTICS_PATH = REPO_ROOT / "app" / "governance" / "schema_semantics.yaml"

DEFAULT_COMPANY_ALIASES: dict[str, list[str]] = {
    "字节": ["字节跳动", "ByteDance", "TikTok", "抖音", "火山引擎", "扣子", "Coze"],
    "阿里": ["阿里巴巴", "Alibaba", "淘天", "阿里云", "蚂蚁", "蚂蚁集团", "通义", "达摩院"],
    "腾讯": ["Tencent", "微信", "WXG", "TEG", "CSIG", "混元"],
    "美团": ["Meituan", "大众点评"],
    "百度": ["Baidu", "文心"],
    "快手": ["Kuaishou"],
    "华为": ["Huawei", "华为云", "盘古"],
    "拼多多": ["PDD", "Temu"],
}


def build_schema_semantics(
    notes: Iterable[Any],
    questions: Iterable[Any],
    company_stats: Iterable[Any],
    *,
    source_period: str = "2026-08~2026-11",
) -> dict[str, Any]:
    """根据当前同步数据构建业务数据库语义层定义字典。"""
    notes_list = list(notes)
    questions_list = list(questions)
    stats_list = list(company_stats)

    kb_names = sorted({n.kb_name for n in notes_list})
    sub_categories = sorted({n.sub_category for n in notes_list})
    source_types = sorted({n.source_type for n in notes_list})

    question_types = sorted({q.question_type for q in questions_list})
    category_counts = Counter(q.category for q in questions_list)
    categories_ordered = [cat for cat, _ in category_counts.most_common()]

    company_hits = Counter()
    for s in stats_list:
        company_hits[s.company] += int(s.hit_count)
    companies_ordered = [comp for comp, _ in company_hits.most_common()]

    company_aliases: dict[str, list[str]] = {}
    for comp in companies_ordered:
        company_aliases[comp] = DEFAULT_COMPANY_ALIASES.get(comp, [comp])

    answered_count = sum(1 for q in questions_list if int(q.has_note_answer) == 1)

    return {
        "version": "1.0",
        "database": "deepsearch_business",
        "source_period": source_period,
        "description": (
            "个人技术知识库与大厂高频面试考点业务数据库。"
            f"当前规模：notes={len(notes_list)} 篇，"
            f"knowledge_questions={len(questions_list)} 题（已整理笔记回答 {answered_count} 题），"
            f"question_company_stats={len(stats_list)} 条大厂考频明细。"
        ),
        "global_business_rules": [
            f"统计周期固定为 source_period = '{source_period}'，且 knowledge_questions 仅收录出现频次 frequency >= 2 的高频题，汇报统计结论时必须明确该口径。",
            "大厂名称在 question_company_stats.company 中统一使用两到三字标准简称（如 '字节'、'阿里'、'腾讯'、'美团'、'百度'、'快手'、'华为'、'拼多多'），严禁直接用 '字节跳动'、'阿里巴巴' 做精确等值匹配。",
            "判断是否已整理笔记回答统一使用 has_note_answer = 1（已整理，且 note_id 非空关联 notes.note_id）或 has_note_answer = 0（未整理缺口）。",
            "knowledge_questions.big_tech_hits 等于该题在 question_company_stats 中所有大厂 hit_count 之和；查询某家特定大厂考频时必须关联 question_company_stats。",
            "查询“同时被多家大厂考过”的题目（交集）时，必须使用对 question_company_stats 的自连接，或使用 WHERE company IN (...) GROUP BY question_code HAVING COUNT(DISTINCT company) = N，严禁用 company = 'A' AND company = 'B'。",
            "所有查询必须为单条只读 SQL，禁止跨库访问 deepsearch_system / information_schema 等系统库；顶层未指定 LIMIT 时工具会自动补齐 LIMIT 100。",
        ],
        "company_aliases": company_aliases,
        "tables": {
            "notes": {
                "chinese_name": "知识库笔记元数据表",
                "row_count": len(notes_list),
                "primary_key": "note_id",
                "description": "记录 docs/knowledge_base 下全部有效技术笔记的分类、路径、字数与更新时间。",
                "columns": {
                    "note_id": "INT，笔记主键 ID，被 knowledge_questions.note_id 外键引用",
                    "title": "VARCHAR(200)，规范化清洗后的笔记标题",
                    "kb_name": f"VARCHAR(64)，所属知识库，枚举值：{kb_names}",
                    "sub_category": f"VARCHAR(64)，二级专题分类，枚举值：{sub_categories}",
                    "source_type": f"VARCHAR(64)，笔记来源类型，枚举值：{source_types}",
                    "file_path": "VARCHAR(255)，相对 docs/knowledge_base 的文件路径（唯一）",
                    "word_count": "INT，去空白字符后的正文字数",
                    "line_count": "INT，Markdown 总行数",
                    "question_heading_count": "INT，包含的高频题或二级/三级小节数量",
                    "updated_at": "DATE，最近更新日期",
                },
            },
            "knowledge_questions": {
                "chinese_name": "高频技术题与手撕编码题表",
                "row_count": len(questions_list),
                "primary_key": "question_code",
                "foreign_keys": ["note_id -> notes.note_id"],
                "description": f"收录 {source_period} 期间面经出现频次 >= 2 的高频技术题（Q 开头）与手撕编码题（H 开头）。",
                "columns": {
                    "question_code": "VARCHAR(16)，题号主键，技术题如 Q0001，手撕题如 H001",
                    "question_type": f"VARCHAR(32)，题型枚举：{question_types}",
                    "category": f"VARCHAR(64)，考点分类（按题量降序）：{categories_ordered}",
                    "title": "VARCHAR(500)，归一后的面试题干",
                    "frequency": "INT，该题在全部面经中出现的总次数（均 >= 2）",
                    "big_tech_hits": "INT，该题在各大厂面经中的考频总和（等于 question_company_stats.hit_count 之和）",
                    "has_note_answer": "TINYINT(1)，是否已在精讲笔记整理回答（1=已整理，0=未整理）",
                    "note_id": "INT NULL，已整理回答时关联的 notes.note_id，未整理时为 NULL",
                    "source_period": f"VARCHAR(32)，统计周期（'{source_period}'）",
                },
            },
            "question_company_stats": {
                "chinese_name": "大厂考频明细表",
                "row_count": len(stats_list),
                "primary_key": "stat_id",
                "foreign_keys": ["question_code -> knowledge_questions.question_code"],
                "description": "每道高频题在具体某家大厂被考到的次数明细（一题多行，(question_code, company) 唯一）。",
                "columns": {
                    "stat_id": "INT，自增主键",
                    "question_code": "VARCHAR(16)，外键关联 knowledge_questions.question_code",
                    "company": f"VARCHAR(32)，标准大厂简称（按总考频降序）：{companies_ordered}",
                    "hit_count": "INT，该题在该大厂出现的考频次数（> 0）",
                },
            },
        },
        "standard_sql_templates": [
            {
                "name": "dual_company_unanswered_top",
                "intent": "查询同时被两家指定大厂（如字节和阿里）考过、满足频次阈值且尚未整理笔记回答的高频题 Top N",
                "sql": (
                    "SELECT kq.question_code, kq.category, kq.title, kq.frequency, kq.big_tech_hits, "
                    "c1.hit_count AS bytedance_hits, c2.hit_count AS alibaba_hits "
                    "FROM knowledge_questions kq "
                    "JOIN question_company_stats c1 ON kq.question_code = c1.question_code AND c1.company = '字节' "
                    "JOIN question_company_stats c2 ON kq.question_code = c2.question_code AND c2.company = '阿里' "
                    "WHERE kq.has_note_answer = 0 AND kq.frequency >= 5 "
                    "ORDER BY kq.frequency DESC, kq.big_tech_hits DESC LIMIT 10"
                ),
            },
            {
                "name": "category_coverage_summary",
                "intent": "按考点分类统计高频题总数、已整理数、未整理数、笔记覆盖率（%）与总频次",
                "sql": (
                    "SELECT category, COUNT(*) AS total_questions, "
                    "SUM(has_note_answer) AS answered_questions, "
                    "SUM(CASE WHEN has_note_answer = 0 THEN 1 ELSE 0 END) AS unanswered_questions, "
                    "ROUND(SUM(has_note_answer) * 100.0 / COUNT(*), 2) AS coverage_pct, "
                    "SUM(frequency) AS total_frequency "
                    "FROM knowledge_questions "
                    "GROUP BY category "
                    "ORDER BY total_questions DESC"
                ),
            },
            {
                "name": "company_category_distribution",
                "intent": "统计指定大厂在各考点分类上的考频总和与去重题量",
                "sql": (
                    "SELECT qcs.company, kq.category, COUNT(DISTINCT kq.question_code) AS question_count, "
                    "SUM(qcs.hit_count) AS total_hits "
                    "FROM question_company_stats qcs "
                    "JOIN knowledge_questions kq ON qcs.question_code = kq.question_code "
                    "WHERE qcs.company = '字节' "
                    "GROUP BY qcs.company, kq.category "
                    "ORDER BY total_hits DESC LIMIT 20"
                ),
            },
            {
                "name": "questions_with_note_detail",
                "intent": "查询已整理笔记回答的高频题及其对应的笔记标题与文件路径",
                "sql": (
                    "SELECT kq.question_code, kq.category, kq.title, kq.frequency, "
                    "n.note_id, n.title AS note_title, n.file_path "
                    "FROM knowledge_questions kq "
                    "JOIN notes n ON kq.note_id = n.note_id "
                    "WHERE kq.has_note_answer = 1 "
                    "ORDER BY kq.frequency DESC LIMIT 20"
                ),
            },
            {
                "name": "kb_notes_overview",
                "intent": "按知识库和二级分类统计笔记数量、总字数和总题数",
                "sql": (
                    "SELECT kb_name, sub_category, COUNT(*) AS note_count, "
                    "SUM(word_count) AS total_words, SUM(question_heading_count) AS total_headings "
                    "FROM notes "
                    "GROUP BY kb_name, sub_category "
                    "ORDER BY kb_name, total_words DESC"
                ),
            },
        ],
    }


def write_schema_semantics(
    semantics: dict[str, Any],
    output_path: Path = DEFAULT_SEMANTICS_PATH,
) -> Path:
    """将语义层字典持久化为 UTF-8 YAML 文件。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rendered = yaml.safe_dump(
        semantics,
        allow_unicode=True,
        sort_keys=False,
        width=120,
    )
    output_path.write_text(rendered, encoding="utf-8")
    return output_path


def load_schema_semantics(path: Path | None = None) -> dict[str, Any]:
    """加载语义层 YAML；若文件不存在抛出 FileNotFoundError。"""
    target = path or DEFAULT_SEMANTICS_PATH
    if not target.exists():
        raise FileNotFoundError(f"数据库语义层文件不存在：{target}")
    data = yaml.safe_load(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"语义层 YAML 格式非法：{target}")
    return data


def render_schema_semantics_text(
    table_name: str = "",
    path: Path | None = None,
) -> str:
    """将语义层格式化为紧凑易读的文本，供 LLM 数据库查询助手直接消费。"""
    data = load_schema_semantics(path)
    tables: dict[str, Any] = data.get("tables") or {}
    target_table = (table_name or "").strip()

    lines: list[str] = [
        f"# 业务库语义层：{data.get('database', 'deepsearch_business')}（周期：{data.get('source_period', '')}）",
        str(data.get("description", "")),
        "",
        "## 核心业务口径与避坑规则",
    ]
    for idx, rule in enumerate(data.get("global_business_rules") or [], start=1):
        lines.append(f"{idx}. {rule}")

    aliases = data.get("company_aliases") or {}
    if aliases:
        lines.append("")
        lines.append("## 大厂标准名与别名映射（SQL 中必须使用左侧标准简称）")
        for canonical, alias_list in aliases.items():
            lines.append(f"- `{canonical}` <= {', '.join(alias_list)}")

    selected_tables: dict[str, Any]
    if target_table:
        if target_table not in tables:
            available = ", ".join(tables.keys())
            return (
                f"未找到表 '{target_table}' 的语义定义。可用业务表：{available}。"
            )
        selected_tables = {target_table: tables[target_table]}
    else:
        selected_tables = tables

    lines.append("")
    lines.append("## 表结构与枚举语义")
    for tname, tinfo in selected_tables.items():
        lines.append(
            f"### {tname}（{tinfo.get('chinese_name', '')} | 行数约 {tinfo.get('row_count', '?')} | PK={tinfo.get('primary_key', '')}）"
        )
        if tinfo.get("foreign_keys"):
            lines.append(f"- 外键: {', '.join(tinfo['foreign_keys'])}")
        lines.append(f"- 说明: {tinfo.get('description', '')}")
        for col, col_desc in (tinfo.get("columns") or {}).items():
            lines.append(f"  - `{col}`: {col_desc}")

    templates = data.get("standard_sql_templates") or []
    if templates and not target_table:
        lines.append("")
        lines.append("## 标准只读 SQL JOIN 模板")
        for tpl in templates:
            lines.append(f"- **{tpl.get('name')}**（{tpl.get('intent')}）:")
            lines.append(f"  `{tpl.get('sql')}`")

    return "\n".join(lines)
