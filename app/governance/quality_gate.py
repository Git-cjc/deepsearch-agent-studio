"""知识库同步数据质量清洗与入库门禁模块。

提供：
1. 笔记标题安全提取与清洗（跳过代码围栏、剥离 Markdown 强调符、规避伪章节标题、纠正常见拼写错误）；
2. 三张业务表（notes / knowledge_questions / question_company_stats）入库前质量校验与门禁阻断；
3. 结构化 data_quality_report.json 报告生成。
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_QUALITY_REPORT_PATH = (
    REPO_ROOT / "app" / "governance" / "data_quality_report.json"
)

FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
MARKDOWN_DECORATION_RE = re.compile(r"(\*\*|__|~~|`+)")
SECTION_NUMBER_PREFIX_RE = re.compile(
    r"^(?:[一二三四五六七八九十]+、|第[一二三四五六七八九十0-9]+[章节部分讲篇]\s*|[0-9]+[.)、]\s*)"
)
INTERVIEW_QA_PREFIX_RE = re.compile(r"^\d+\s*[.、]?\s*面试官问")
QUESTION_CODE_RE = re.compile(r"^(?:Q\d{4}|H\d{3})$")
BASE64_LEAK_RE = re.compile(r"data:image/[^;\s]+;base64,", re.IGNORECASE)
LOCAL_URI_LEAK_RE = re.compile(r"file:///Users/", re.IGNORECASE)

# 已知明显拼写纠错表（按词边界或中文相邻替换）
KNOWN_TYPO_REPLACEMENTS: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"(?<![A-Za-z])reids(?![A-Za-z])", re.IGNORECASE), "Redis", "reids -> Redis"),
    (re.compile(r"(?<![A-Za-z])myslq(?![A-Za-z])", re.IGNORECASE), "MySQL", "myslq -> MySQL"),
    (re.compile(r"(?<![A-Za-z])kafak(?![A-Za-z])", re.IGNORECASE), "Kafka", "kafak -> Kafka"),
    (re.compile(r"^mysql(?=[\u4e00-\u9fff])"), "MySQL ", "mysql -> MySQL"),
)

# 不良标题残余检测正则（用于门禁复核）
BAD_TITLE_MARKERS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\*\*|__|~~|`+"), "残留 Markdown 装饰标记"),
    (re.compile(r"(?<![A-Za-z])reids(?![A-Za-z])", re.IGNORECASE), "存在拼写错误 reids"),
    (re.compile(r"(?<![A-Za-z])myslq(?![A-Za-z])", re.IGNORECASE), "存在拼写错误 myslq"),
    (re.compile(r"(?<![A-Za-z])kafak(?![A-Za-z])", re.IGNORECASE), "存在拼写错误 kafak"),
    (SECTION_NUMBER_PREFIX_RE, "误抽取章节编号型小节标题"),
)


class DataQualityGateError(RuntimeError):
    """当入库数据质量门禁存在 error 级阻断项时抛出。"""

    def __init__(self, report: "DataQualityReport") -> None:
        self.report = report
        failed = [c.name for c in report.checks if not c.passed and c.severity == "error"]
        super().__init__(
            f"数据质量门禁未通过，阻断项({len(failed)}): {', '.join(failed)}"
        )


@dataclass
class QualityCheckResult:
    name: str
    severity: str  # "error" | "warning"
    passed: bool
    detail: str
    affected_count: int = 0
    samples: list[str] = field(default_factory=list)


@dataclass
class DataQualityReport:
    passed: bool
    generated_at: str
    summary: dict[str, Any]
    repairs: list[dict[str, str]]
    checks: list[QualityCheckResult]
    errors: list[str]
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "generated_at": self.generated_at,
            "summary": self.summary,
            "repairs": self.repairs,
            "checks": [asdict(c) for c in self.checks],
            "errors": self.errors,
            "warnings": self.warnings,
        }

    def save(self, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return output_path


def _apply_typo_fixes(text: str) -> tuple[str, list[str]]:
    fixed = text
    reasons: list[str] = []
    for pattern, replacement, desc in KNOWN_TYPO_REPLACEMENTS:
        updated = pattern.sub(replacement, fixed)
        if updated != fixed:
            fixed = updated
            reasons.append(f"拼写规范化({desc})")
    fixed = re.sub(r"\s+", " ", fixed).strip()
    return fixed, reasons


def sanitize_note_title(
    raw_title: str,
    fallback_stem: str,
) -> tuple[str, list[str]]:
    """清洗单个候选标题（去除 Markdown 装饰符、规范空白与常见拼写）。"""
    reasons: list[str] = []
    candidate = (raw_title or "").strip()

    stripped = MARKDOWN_DECORATION_RE.sub("", candidate).strip()
    if stripped != candidate:
        reasons.append("剥离 Markdown 装饰标记")
    candidate = stripped

    candidate, typo_reasons = _apply_typo_fixes(candidate)
    reasons.extend(typo_reasons)

    if not candidate:
        fallback_clean = MARKDOWN_DECORATION_RE.sub("", fallback_stem).strip()
        fallback_clean, fb_reasons = _apply_typo_fixes(fallback_clean)
        reasons.append("标题为空回退文件名")
        reasons.extend(fb_reasons)
        candidate = fallback_clean

    return candidate[:200], reasons


def _find_leading_bold_title(lines: Sequence[str]) -> str | None:
    """仅当文档首个非空正文行是独立粗体总标题时才采用（排除正文总结句与问答行）。"""
    in_fence = False
    for line in lines:
        stripped = line.strip()
        if FENCE_RE.match(stripped):
            in_fence = not in_fence
            continue
        if in_fence or not stripped or stripped in {"[图片略]", "<br />", "<br/>", "---"}:
            continue
        if stripped.startswith("#"):
            return None
        m = re.fullmatch(r"\*\*(.+?)\*\*", stripped)
        if not m:
            return None
        inner = m.group(1).strip()
        if (
            inner
            and len(inner) <= 80
            and not inner.endswith(("。", "！", "!", "."))
            and "→" not in inner
            and not SECTION_NUMBER_PREFIX_RE.match(inner)
            and not INTERVIEW_QA_PREFIX_RE.match(inner)
        ):
            return inner
        return None
    return None


def extract_clean_note_title(
    cleaned_text: str,
    fallback_stem: str,
    *,
    file_path: str = "",
) -> tuple[str, list[dict[str, str]]]:
    """安全提取并清洗笔记标题，返回 (clean_title, repair_records)。

    相比朴素的“扫第一行 # ”，额外解决：
    1. 严格跳过 fenced code block，避免误抽代码块注释（如 `# 用户最终目标`）；
    2. 剥离 `# **xxx**` 中残留的 Markdown 强调符号；
    3. 规避以 `一、` 等章节编号开头的伪文档总标题，优先取文首粗体总标题或文件名；
    4. 修正明显拼写错误（如 `reids高频` -> `Redis高频`）。
    """
    lines = cleaned_text.splitlines()
    repairs: list[dict[str, str]] = []

    # 先算旧逻辑可能抽出的原始标题，用于记录真实数据修复轨迹
    legacy_raw = fallback_stem[:200]
    for line in lines:
        s = line.strip()
        if s.startswith("# "):
            legacy_raw = s[2:].strip()[:200]
            break

    # 正确扫描：跳过 fenced code block
    in_fence = False
    fence_char = ""
    raw_h1: str | None = None
    for line in lines:
        stripped = line.strip()
        fence_match = FENCE_RE.match(stripped)
        if fence_match:
            marker = fence_match.group(1)[0]
            if not in_fence:
                in_fence = True
                fence_char = marker
            elif marker == fence_char:
                in_fence = False
                fence_char = ""
            continue
        if in_fence:
            continue
        if stripped.startswith("# "):
            raw_h1 = stripped[2:].strip()
            break

    leading_bold = _find_leading_bold_title(lines)
    reasons: list[str] = []

    if raw_h1 is None:
        if leading_bold:
            chosen_raw = leading_bold
            reasons.append("无有效一级标题，采用文首总标题")
        else:
            chosen_raw = fallback_stem
            if legacy_raw != fallback_stem[:200]:
                reasons.append("跳过代码块内伪一级标题，回退文件名")
    else:
        stripped_h1 = MARKDOWN_DECORATION_RE.sub("", raw_h1).strip()
        if SECTION_NUMBER_PREFIX_RE.match(stripped_h1):
            if leading_bold:
                chosen_raw = leading_bold
                reasons.append("一级标题为章节编号，改用文首粗体总标题")
            else:
                chosen_raw = fallback_stem
                reasons.append("一级标题为章节编号，回退规范化文件名")
        else:
            chosen_raw = raw_h1

    clean_title, sanitize_reasons = sanitize_note_title(chosen_raw, fallback_stem)
    reasons.extend(sanitize_reasons)

    if clean_title != legacy_raw:
        repairs.append(
            {
                "entity": "notes.title",
                "target": file_path or fallback_stem,
                "before": legacy_raw,
                "after": clean_title,
                "reason": "；".join(dict.fromkeys(reasons)) or "标题规范化",
            }
        )

    return clean_title, repairs


def validate_knowledge_dataset(
    notes: Iterable[Any],
    questions: Iterable[Any],
    company_stats: Iterable[Any],
    *,
    kb_dir: Path | None = None,
    repairs: list[dict[str, str]] | None = None,
) -> DataQualityReport:
    """对同步产出的三张表和落地 Markdown 执行全量数据质量校验。"""
    notes_list = list(notes)
    questions_list = list(questions)
    stats_list = list(company_stats)
    repair_list = list(repairs or [])

    checks: list[QualityCheckResult] = []

    # 1. notes 主键与路径唯一性、必填字段非空
    note_id_counts = Counter(n.note_id for n in notes_list)
    dup_note_ids = [str(nid) for nid, cnt in note_id_counts.items() if cnt > 1]
    checks.append(
        QualityCheckResult(
            name="notes_primary_key_unique",
            severity="error",
            passed=not dup_note_ids,
            detail="notes.note_id 主键唯一性校验",
            affected_count=len(dup_note_ids),
            samples=dup_note_ids[:10],
        )
    )

    path_counts = Counter(n.file_path for n in notes_list)
    dup_paths = [p for p, cnt in path_counts.items() if cnt > 1]
    checks.append(
        QualityCheckResult(
            name="notes_file_path_unique",
            severity="error",
            passed=not dup_paths,
            detail="notes.file_path 唯一性校验",
            affected_count=len(dup_paths),
            samples=dup_paths[:10],
        )
    )

    empty_note_fields = [
        f"note_id={n.note_id}"
        for n in notes_list
        if not (n.title and n.kb_name and n.sub_category and n.source_type and n.file_path)
        or int(n.word_count) <= 0
    ]
    checks.append(
        QualityCheckResult(
            name="notes_required_fields_non_empty",
            severity="error",
            passed=not empty_note_fields,
            detail="notes 必填字段非空且 word_count > 0",
            affected_count=len(empty_note_fields),
            samples=empty_note_fields[:10],
        )
    )

    # 2. notes.title 洁净度门禁
    bad_titles: list[str] = []
    for n in notes_list:
        for pattern, desc in BAD_TITLE_MARKERS:
            if pattern.search(n.title):
                bad_titles.append(f"note_id={n.note_id} ({desc}): {n.title}")
                break
    checks.append(
        QualityCheckResult(
            name="notes_title_cleanliness",
            severity="error",
            passed=not bad_titles,
            detail="notes.title 无残留 Markdown 粗体、已知拼写错误或伪章节标题",
            affected_count=len(bad_titles),
            samples=bad_titles[:10],
        )
    )

    # 3. 落地文档存在性与隐私/base64 泄露扫描
    if kb_dir is not None:
        missing_files: list[str] = []
        leak_files: list[str] = []
        for n in notes_list:
            fp = kb_dir / n.file_path
            if not fp.exists():
                missing_files.append(n.file_path)
                continue
            content = fp.read_text(encoding="utf-8", errors="ignore")
            if BASE64_LEAK_RE.search(content) or LOCAL_URI_LEAK_RE.search(content):
                leak_files.append(n.file_path)
        checks.append(
            QualityCheckResult(
                name="notes_files_exist_on_disk",
                severity="error",
                passed=not missing_files,
                detail="notes.file_path 在本地知识库目录均存在对应文件",
                affected_count=len(missing_files),
                samples=missing_files[:10],
            )
        )
        checks.append(
            QualityCheckResult(
                name="notes_no_base64_or_local_uri_leak",
                severity="error",
                passed=not leak_files,
                detail="同步后的 Markdown 文档零残留 base64 图片与本机 file:///Users 路径",
                affected_count=len(leak_files),
                samples=leak_files[:10],
            )
        )

    # 4. knowledge_questions 主键、格式、频次阈值与外键一致性
    q_code_counts = Counter(q.question_code for q in questions_list)
    dup_q_codes = [code for code, cnt in q_code_counts.items() if cnt > 1]
    checks.append(
        QualityCheckResult(
            name="questions_primary_key_unique",
            severity="error",
            passed=not dup_q_codes,
            detail="knowledge_questions.question_code 主键唯一",
            affected_count=len(dup_q_codes),
            samples=dup_q_codes[:10],
        )
    )

    bad_codes = [
        q.question_code
        for q in questions_list
        if not QUESTION_CODE_RE.fullmatch(q.question_code)
    ]
    checks.append(
        QualityCheckResult(
            name="questions_code_format",
            severity="error",
            passed=not bad_codes,
            detail="question_code 符合规范格式 Q0001/H001",
            affected_count=len(bad_codes),
            samples=bad_codes[:10],
        )
    )

    low_freq = [
        f"{q.question_code}(freq={q.frequency})"
        for q in questions_list
        if int(q.frequency) < 2
    ]
    checks.append(
        QualityCheckResult(
            name="questions_min_frequency_gate",
            severity="error",
            passed=not low_freq,
            detail="knowledge_questions 严格满足 frequency >= 2 口径",
            affected_count=len(low_freq),
            samples=low_freq[:10],
        )
    )

    valid_note_ids = set(note_id_counts.keys())
    bad_note_links: list[str] = []
    for q in questions_list:
        expected_flag = 1 if q.note_id is not None else 0
        if int(q.has_note_answer) != expected_flag:
            bad_note_links.append(
                f"{q.question_code}(has_note_answer={q.has_note_answer}, note_id={q.note_id})"
            )
        elif q.note_id is not None and q.note_id not in valid_note_ids:
            bad_note_links.append(f"{q.question_code}(dangling note_id={q.note_id})")
    checks.append(
        QualityCheckResult(
            name="questions_note_fk_consistency",
            severity="error",
            passed=not bad_note_links,
            detail="has_note_answer 与 note_id 外键引用一致",
            affected_count=len(bad_note_links),
            samples=bad_note_links[:10],
        )
    )

    # 5. question_company_stats 外键、正数考频、复合唯一与聚合对账
    valid_q_codes = set(q_code_counts.keys())
    bad_stat_rows: list[str] = []
    pair_counts: Counter[tuple[str, str]] = Counter()
    summed_hits: dict[str, int] = defaultdict(int)
    for s in stats_list:
        if s.question_code not in valid_q_codes:
            bad_stat_rows.append(f"dangling {s.question_code}/{s.company}")
        if not (s.company or "").strip() or int(s.hit_count) <= 0:
            bad_stat_rows.append(f"invalid {s.question_code}/{s.company}={s.hit_count}")
        pair_counts[(s.question_code, s.company)] += 1
        summed_hits[s.question_code] += int(s.hit_count)

    checks.append(
        QualityCheckResult(
            name="company_stats_fk_and_positive_hits",
            severity="error",
            passed=not bad_stat_rows,
            detail="question_company_stats 外键完整且 company 非空、hit_count > 0",
            affected_count=len(bad_stat_rows),
            samples=bad_stat_rows[:10],
        )
    )

    dup_pairs = [
        f"{code}/{comp}×{cnt}" for (code, comp), cnt in pair_counts.items() if cnt > 1
    ]
    checks.append(
        QualityCheckResult(
            name="company_stats_question_company_unique",
            severity="error",
            passed=not dup_pairs,
            detail="(question_code, company) 组合无重复明细行",
            affected_count=len(dup_pairs),
            samples=dup_pairs[:10],
        )
    )

    reconciliation_mismatches: list[str] = []
    for q in questions_list:
        expected_hits = summed_hits.get(q.question_code, 0)
        if int(q.big_tech_hits) != expected_hits:
            reconciliation_mismatches.append(
                f"{q.question_code}: big_tech_hits={q.big_tech_hits} != SUM(hit_count)={expected_hits}"
            )
    checks.append(
        QualityCheckResult(
            name="big_tech_hits_reconciliation",
            severity="error",
            passed=not reconciliation_mismatches,
            detail="knowledge_questions.big_tech_hits 与 question_company_stats 聚合值 100% 对账",
            affected_count=len(reconciliation_mismatches),
            samples=reconciliation_mismatches[:10],
        )
    )

    # 6. Warning 级审计项：大厂命中 > 总频次、无子标题笔记
    hits_gt_freq = [
        f"{q.question_code}(big_tech_hits={q.big_tech_hits}, freq={q.frequency})"
        for q in questions_list
        if int(q.big_tech_hits) > int(q.frequency)
    ]
    checks.append(
        QualityCheckResult(
            name="big_tech_hits_within_frequency",
            severity="warning",
            passed=not hits_gt_freq,
            detail="审计是否存在 big_tech_hits > frequency（可能因同一面经多厂合并或来源标注差异）",
            affected_count=len(hits_gt_freq),
            samples=hits_gt_freq[:10],
        )
    )

    zero_heading_notes = [
        f"note_id={n.note_id}({n.file_path})"
        for n in notes_list
        if int(n.question_heading_count) == 0
    ]
    checks.append(
        QualityCheckResult(
            name="notes_markdown_heading_structure",
            severity="warning",
            passed=not zero_heading_notes,
            detail="审计缺少标准 H2/H3 标题结构的笔记（影响按章节细粒度分块）",
            affected_count=len(zero_heading_notes),
            samples=zero_heading_notes[:10],
        )
    )

    errors = [
        f"[{c.name}] {c.detail} (affected={c.affected_count}, samples={c.samples})"
        for c in checks
        if not c.passed and c.severity == "error"
    ]
    warnings = [
        f"[{c.name}] {c.detail} (affected={c.affected_count}, samples={c.samples})"
        for c in checks
        if not c.passed and c.severity == "warning"
    ]

    return DataQualityReport(
        passed=len(errors) == 0,
        generated_at=datetime.now(timezone.utc).isoformat(),
        summary={
            "notes": len(notes_list),
            "questions": len(questions_list),
            "company_stats": len(stats_list),
            "repairs_applied": len(repair_list),
            "total_checks": len(checks),
            "passed_checks": sum(1 for c in checks if c.passed),
            "error_checks_failed": len(errors),
            "warning_checks_flagged": len(warnings),
        },
        repairs=repair_list,
        checks=checks,
        errors=errors,
        warnings=warnings,
    )
