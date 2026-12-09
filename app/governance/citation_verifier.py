"""在线引文确定性核验与定向修复提示构造模块。

独立于 `evals/` 离线评测套件，供 LangGraph 顶层工作流 (`app/agent/workflow.py`)
在最终回答交付前执行低延迟（纯正则/集合比对，零额外 LLM 开销）的引文自检，并在发现
幻觉证据编号、未溯源外部链接或缺失引用清单时构造精准的纠偏提示词。
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlsplit, urlunsplit

_URL_RE = re.compile(r"https?://[^\s<>\"'\]\)）】》」』,，。；;]+", re.IGNORECASE)
_EVIDENCE_BRACKET_RE = re.compile(r"\[((?:E\d+)(?:\s*[,，、]\s*E\d+)*)\]")
_REFERENCE_SECTION_RE = re.compile(
    r"(?:^|\n)\s*(?:#{1,6}\s*|\*{2}\s*)?"
    r"(?:参考来源|参考文献|参考资料|来源清单|引用来源|证据来源|信息来源|References|Sources)"
    r"(?:\s*\*{2})?(?:\s*[:：]|\s*$|\s*\n)",
    re.IGNORECASE,
)
_RETRIEVAL_SOURCE_TYPES: frozenset[str] = frozenset({"web", "kb", "sql"})
_MIN_CHARS_FOR_REFERENCE_SECTION = 120
_SNIPPET_MAX_CHARS = 240


def _extract_evidence_ids(text: str) -> list[str]:
    """按出现顺序去重提取文本中所有 `[E#]`（兼容 `[E1]`、`[E1, E2]`）引用编号。"""
    seen: set[str] = set()
    ordered: list[str] = []
    for match in _EVIDENCE_BRACKET_RE.finditer(text or ""):
        for token in re.findall(r"E\d+", match.group(1)):
            if token not in seen:
                seen.add(token)
                ordered.append(token)
    return ordered


def _clean_url(url: str) -> str:
    return (url or "").strip().rstrip(".,;:!?`'\"*_~")


def _normalize_url(url: str, *, drop_fragment: bool = False) -> str:
    raw = _clean_url(url)
    if not raw:
        return ""
    try:
        parts = urlsplit(raw)
    except ValueError:
        return raw.lower().rstrip("/")
    scheme = parts.scheme.lower()
    netloc = parts.netloc.lower()
    path = parts.path.rstrip("/")
    fragment = "" if drop_fragment else parts.fragment
    return urlunsplit((scheme, netloc, path, parts.query, fragment))


def _extract_urls(text: str) -> list[str]:
    """按出现顺序提取并去重文本中的 http/https URL。"""
    seen: set[str] = set()
    ordered: list[str] = []
    for match in _URL_RE.finditer(text or ""):
        cleaned = _clean_url(match.group(0))
        norm = _normalize_url(cleaned)
        if cleaned and norm and norm not in seen:
            seen.add(norm)
            ordered.append(cleaned)
    return ordered


def _extract_ledger_entries(
    ledger_snapshot: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """从 evidence_ledger 快照字典中安全解析有效证据条目列表。"""
    if not isinstance(ledger_snapshot, dict):
        return []
    if ledger_snapshot.get("enabled") is False:
        return []
    raw_entries = ledger_snapshot.get("entries")
    if not isinstance(raw_entries, list):
        return []
    return [item for item in raw_entries if isinstance(item, dict)]


def _collect_ledger_urls(
    entries: list[dict[str, Any]],
) -> tuple[set[str], set[str]]:
    """提取证据账本中出现过的全部真实 URL（含精确与去 fragment 规范化集合）。"""
    exact_pool: set[str] = set()
    no_frag_pool: set[str] = set()

    def _add(candidate: str) -> None:
        norm = _normalize_url(candidate)
        if norm:
            exact_pool.add(norm)
        no_frag = _normalize_url(candidate, drop_fragment=True)
        if no_frag:
            no_frag_pool.add(no_frag)

    for entry in entries:
        if entry.get("url"):
            _add(str(entry["url"]))
        for field in ("source_ref", "evidence"):
            val = entry.get(field)
            if isinstance(val, str) and "http" in val.lower():
                for url in _extract_urls(val):
                    _add(url)

    return exact_pool, no_frag_pool


def _truncate(text: Any, max_chars: int = _SNIPPET_MAX_CHARS) -> str:
    raw = str(text or "").strip()
    if len(raw) <= max_chars:
        return raw
    return raw[: max(0, max_chars - 3)] + "..."


def verify_answer_citations(
    answer: str,
    ledger_snapshot: dict[str, Any] | None,
) -> dict[str, Any]:
    """对候选回答与当前任务的证据账本快照执行确定性引文核验。

    核对规则：
    1. `invalid_evidence_ids`：引用了账本中不存在的 `[E#]`；
    2. `ungrounded_urls`：当账本含 web 证据时，正文出现了不在账本真实 URL 集合中的外部链接；
    3. `missing_citations`：当账本 `count > 0` 且正文未引用任何有效 `[E#]`，
       或当账本含 web/kb/sql 证据且正文长度 > 120 字但缺少 `参考来源` 清单。
    """
    answer_text = answer or ""
    entries = _extract_ledger_entries(ledger_snapshot)
    ledger_count = len(entries)

    cited_ids = _extract_evidence_ids(answer_text)
    cited_urls = _extract_urls(answer_text)
    has_reference_section = bool(_REFERENCE_SECTION_RE.search(answer_text))

    known_ids = {
        str(entry.get("evidence_id") or "").strip()
        for entry in entries
        if entry.get("evidence_id")
    }
    valid_ids = [cid for cid in cited_ids if cid in known_ids]
    invalid_evidence_ids = [cid for cid in cited_ids if cid not in known_ids]
    valid_evidence_id_ratio: float | None = (
        round(len(valid_ids) / len(cited_ids), 4) if cited_ids else None
    )

    source_types = {
        str(entry.get("source_type") or "").strip().lower()
        for entry in entries
        if entry.get("source_type")
    }
    has_web_evidence = "web" in source_types
    has_retrieval_evidence = bool(source_types & _RETRIEVAL_SOURCE_TYPES)

    ungrounded_urls: list[str] = []
    grounded_url_ratio: float | None = None
    if has_web_evidence and cited_urls:
        exact_url_pool, no_frag_url_pool = _collect_ledger_urls(entries)
        grounded_count = 0
        for url in cited_urls:
            norm = _normalize_url(url)
            norm_no_frag = _normalize_url(url, drop_fragment=True)
            if norm in exact_url_pool or norm_no_frag in no_frag_url_pool:
                grounded_count += 1
            else:
                ungrounded_urls.append(url)
        grounded_url_ratio = round(grounded_count / len(cited_urls), 4)

    issues: list[str] = []
    if invalid_evidence_ids:
        issues.append(
            f"引用了账本中不存在的证据编号: {', '.join(invalid_evidence_ids)}"
        )
    if ungrounded_urls:
        issues.append(
            f"出现了未在证据账本中登记的外部链接: {', '.join(ungrounded_urls)}"
        )
    if ledger_count > 0 and not valid_ids:
        issues.append("正文未引用任何有效的 [E#] 证据编号")
    if (
        ledger_count > 0
        and has_retrieval_evidence
        and len(answer_text.strip()) > _MIN_CHARS_FOR_REFERENCE_SECTION
        and not has_reference_section
    ):
        issues.append("正文超过 120 字且包含检索证据，但缺少「参考来源」清单")

    return {
        "passed": len(issues) == 0,
        "ledger_count": ledger_count,
        "cited_ids": cited_ids,
        "valid_evidence_id_ratio": valid_evidence_id_ratio,
        "invalid_evidence_ids": invalid_evidence_ids,
        "grounded_url_ratio": grounded_url_ratio,
        "ungrounded_urls": ungrounded_urls,
        "has_reference_section": has_reference_section,
        "issues": issues,
    }


def format_citation_repair_prompt(
    draft_answer: str,
    verification: dict[str, Any],
    ledger_snapshot: dict[str, Any],
) -> str:
    """构造定向引文纠偏提示词，交给轻量模型按真实证据账本修正草稿引用。"""
    entries = _extract_ledger_entries(ledger_snapshot)
    issues = verification.get("issues") or []
    invalid_ids = verification.get("invalid_evidence_ids") or []
    ungrounded_urls = verification.get("ungrounded_urls") or []

    issue_lines: list[str] = []
    for idx, item in enumerate(issues, start=1):
        issue_lines.append(f"{idx}. {item}")
    if invalid_ids:
        issue_lines.append(f"- 必须移除或更正的无效证据编号：{', '.join(invalid_ids)}")
    if ungrounded_urls:
        issue_lines.append(
            f"- 必须移除或替换为真实出处的未溯源链接：{', '.join(ungrounded_urls)}"
        )
    if not issue_lines:
        issue_lines.append("1. 请核对正文引用与下方真实证据清单并补全「参考来源」。")

    ledger_lines: list[str] = []
    for entry in entries:
        eid = str(entry.get("evidence_id") or "").strip()
        stype = str(entry.get("source_type") or "unknown").strip()
        sref = str(entry.get("source_ref") or "").strip()
        header = f"- [{eid}] ({stype}) {sref}" if sref else f"- [{eid}] ({stype})"
        ledger_lines.append(header)
        if entry.get("url"):
            ledger_lines.append(f"  URL: {entry['url']}")
        if entry.get("file_path"):
            ledger_lines.append(f"  文件: {entry['file_path']}")
        if entry.get("sql"):
            ledger_lines.append(f"  SQL: {_truncate(entry['sql'], 200)}")
        snippet = _truncate(entry.get("claim") or entry.get("evidence") or "")
        if snippet:
            ledger_lines.append(f"  摘要: {snippet}")
    if not ledger_lines:
        ledger_lines.append("（无已登记证据，请删除所有虚构的 [E#] 编号与外部链接）")

    return (
        "你是一位严谨的技术编辑与引文核验员。请根据下方【本次核验发现的异常】和"
        "【真实证据账本】，对【待修复草稿】执行最小必要修改，确保所有引用 100% 可溯源。\n\n"
        "【本次核验发现的异常】\n"
        + "\n".join(issue_lines)
        + "\n\n【真实证据账本（仅允许引用下列真实存在的 [E#] 与 URL）】\n"
        + "\n".join(ledger_lines)
        + "\n\n【修复要求】\n"
        "1. 完整保留原回答的核心结论、分析结构与正确数据，不得随意删减正文主体。\n"
        "2. 删除或更正所有不存在的 [E#] 编号；在关键事实、数据或机制描述处使用上方真实存在的 [E#] 行内标注。\n"
        "3. 删除或替换所有未在上方证据账本中出现的外部 URL，严禁编造或拼接任何链接。\n"
        "4. 在文末保留或补充 `## 参考来源` 清单，按 `[E#]` 逐条列明真实出处（文件路径/章节、SQL 统计表口径或完整 URL）。\n"
        "5. 直接输出修复后的完整最终回答，不要输出任何“已修复如下”之类的解释性开场白。\n\n"
        "【待修复草稿】\n"
        f"{draft_answer}"
    )


__all__ = [
    "format_citation_repair_prompt",
    "verify_answer_citations",
]
