"""会话级证据账本（Evidence Ledger）与 [E#] 强引用管理模块。

设计要点：
1. 仿照 app/agent/cost_monitor.py 使用 ContextVar + task_id 注册表实现线程/协程级隔离，
   彻底避免并发任务串台；
2. 统一登记 SQL / 知识库 / 网络搜索 / 上传附件四类检索证据，按任务自增分配 E1, E2, ...；
3. 任务结束时将完整证据清单落盘至 `<session_dir>/evidence_ledger.json`，供评测器做确定性溯源核验；
4. 暴露主 Agent 只读工具 `list_evidence_ledger`，便于写报告或收尾前核对全部真实出处与 URL；
5. 通过环境变量 `ENABLE_EVIDENCE_LEDGER=true|false`（默认 true）支持消融实验。
"""

from __future__ import annotations

import json
import os
from collections import Counter, OrderedDict
from contextvars import ContextVar, Token
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any

from langchain_core.tools import tool

from app.api.context import get_task_context

_MAX_REGISTRY_SIZE = 500
_EVIDENCE_SUMMARY_MAX_CHARS = 1200
_CLAIM_MAX_CHARS = 400
_LEDGER_FILENAME = "evidence_ledger.json"

VALID_SOURCE_TYPES: tuple[str, ...] = ("sql", "kb", "web", "file")


def is_evidence_ledger_enabled() -> bool:
    """判断是否启用会话级证据账本（由 ENABLE_EVIDENCE_LEDGER 控制，默认开启）。"""
    return os.getenv("ENABLE_EVIDENCE_LEDGER", "true").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def _truncate(value: Any, max_chars: int = _EVIDENCE_SUMMARY_MAX_CHARS) -> str:
    if value is None:
        return ""
    text = value if isinstance(value, str) else str(value)
    text = text.strip()
    if len(text) <= max_chars:
        return text
    return text[: max(0, max_chars - 3)] + "..."


class EvidenceLedger:
    """单个任务的线程/协程安全证据账本。"""

    def __init__(
        self,
        task_id: str,
        session_dir: str | Path | None = None,
        *,
        enabled: bool | None = None,
    ) -> None:
        self.task_id = task_id
        self.enabled = (
            is_evidence_ledger_enabled() if enabled is None else bool(enabled)
        )
        self._lock = Lock()
        self._seq = 0
        self._entries: list[dict[str, Any]] = []
        self.created_at = datetime.now(timezone.utc).isoformat()
        self.finished_at: str | None = None
        self.ledger_path: Path | None = None
        if session_dir is not None:
            self.set_session_dir(session_dir)

    def set_session_dir(self, session_dir: str | Path) -> None:
        with self._lock:
            out_dir = Path(session_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            self.ledger_path = out_dir / _LEDGER_FILENAME

    def record(
        self,
        source_type: str,
        source_ref: str,
        evidence: str,
        *,
        claim: str = "",
        tool_name: str = "",
        url: str | None = None,
        file_path: str | None = None,
        sql: str | None = None,
    ) -> str:
        """登记一条证据并返回分配的证据编号（如 E1）；若未启用则返回空字符串。"""
        if not self.enabled:
            return ""
        normalized_type = (source_type or "unknown").strip().lower()
        clean_url = url.strip() if isinstance(url, str) and url.strip() else None
        clean_file = (
            file_path.strip()
            if isinstance(file_path, str) and file_path.strip()
            else None
        )
        clean_sql = sql.strip() if isinstance(sql, str) and sql.strip() else None

        with self._lock:
            self._seq += 1
            evidence_id = f"E{self._seq}"
            entry: dict[str, Any] = {
                "evidence_id": evidence_id,
                "source_type": normalized_type,
                "source_ref": str(source_ref or "").strip(),
                "evidence": _truncate(evidence, _EVIDENCE_SUMMARY_MAX_CHARS),
                "claim": _truncate(claim, _CLAIM_MAX_CHARS) if claim else "",
                "tool_name": str(tool_name or "").strip(),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "url": clean_url,
                "file_path": clean_file,
                "sql": clean_sql,
            }
            self._entries.append(entry)
            return evidence_id

    @property
    def entries(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(item) for item in self._entries]

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            type_counts = Counter(e["source_type"] for e in self._entries)
            return {
                "task_id": self.task_id,
                "enabled": self.enabled,
                "created_at": self.created_at,
                "finished_at": self.finished_at,
                "count": len(self._entries),
                "source_type_counts": dict(type_counts),
                "ledger_file": (
                    str(self.ledger_path).replace("\\", "/")
                    if self.ledger_path is not None
                    else None
                ),
                "entries": [dict(item) for item in self._entries],
            }

    def finish(self) -> dict[str, Any]:
        """标记任务结束并将完整证据账本落盘至 `<session_dir>/evidence_ledger.json`。"""
        with self._lock:
            if self.finished_at is None:
                self.finished_at = datetime.now(timezone.utc).isoformat()
            target_path = self.ledger_path
            should_persist = self.enabled and target_path is not None

        snap = self.snapshot()
        if should_persist and target_path is not None:
            try:
                target_path.parent.mkdir(parents=True, exist_ok=True)
                target_path.write_text(
                    json.dumps(snap, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
            except Exception as exc:
                print(f"[EvidenceLedger] 写入 evidence_ledger.json 失败: {exc}")
        return snap

    def format_entries_markdown(self, *, source_type: str = "") -> str:
        """将当前已登记证据格式化为标准化来源清单文本，供主 Agent 核对引用。"""
        filter_type = (source_type or "").strip().lower()
        items = self.entries
        if filter_type:
            items = [e for e in items if e.get("source_type") == filter_type]

        if not items:
            if filter_type:
                return f"当前任务在来源类型 '{filter_type}' 下暂无已登记证据。"
            return "当前任务尚未收集到任何已登记证据。"

        lines: list[str] = [
            f"当前任务已登记证据清单（共 {len(items)} 条，引用时请严格使用下列 [E#] 与真实出处）："
        ]
        for entry in items:
            eid = entry["evidence_id"]
            stype = entry["source_type"]
            sref = entry.get("source_ref") or ""
            lines.append(f"- [{eid}] ({stype}) {sref}")
            if entry.get("url"):
                lines.append(f"  URL: {entry['url']}")
            if entry.get("file_path"):
                lines.append(f"  文件: {entry['file_path']}")
            if entry.get("sql"):
                lines.append(f"  SQL: {entry['sql']}")
            if entry.get("claim"):
                lines.append(f"  要点: {entry['claim']}")
            snippet = _truncate(entry.get("evidence", ""), 260)
            if snippet:
                lines.append(f"  片段: {snippet}")
        return "\n".join(lines)


_current_ledger_ctx: ContextVar[EvidenceLedger | None] = ContextVar(
    "evidence_ledger", default=None
)
_registry_lock = Lock()
_ledger_registry: OrderedDict[str, EvidenceLedger] = OrderedDict()


def _register_ledger(ledger: EvidenceLedger) -> None:
    with _registry_lock:
        _ledger_registry[ledger.task_id] = ledger
        _ledger_registry.move_to_end(ledger.task_id)
        while len(_ledger_registry) > _MAX_REGISTRY_SIZE:
            _ledger_registry.popitem(last=False)


def start_evidence_ledger(
    task_id: str,
    session_dir: str | Path | None = None,
) -> tuple[EvidenceLedger, Token[EvidenceLedger | None]]:
    """为指定 task_id 初始化隔离的证据账本并绑定到当前协程上下文。"""
    ledger = EvidenceLedger(
        task_id=task_id,
        session_dir=session_dir,
        enabled=is_evidence_ledger_enabled(),
    )
    _register_ledger(ledger)
    token = _current_ledger_ctx.set(ledger)
    return ledger, token


def reset_evidence_ledger(token: Token[EvidenceLedger | None]) -> None:
    """恢复证据账本 ContextVar，避免上下文泄露到后续任务。"""
    _current_ledger_ctx.reset(token)


def get_evidence_ledger(task_id: str | None = None) -> EvidenceLedger | None:
    """获取指定任务或当前协程上下文绑定的证据账本（优先 ContextVar，回退 task_id 注册表）。"""
    if task_id is not None:
        with _registry_lock:
            return _ledger_registry.get(task_id)

    ledger = _current_ledger_ctx.get()
    if ledger is not None:
        return ledger

    ctx_task_id = get_task_context()
    if ctx_task_id:
        with _registry_lock:
            return _ledger_registry.get(ctx_task_id)
    return None


def finish_evidence_ledger(task_id: str) -> dict[str, Any]:
    """结束指定任务的证据账本、落盘 JSON 并返回快照字典。"""
    ledger = get_evidence_ledger(task_id)
    if ledger is None:
        return {
            "task_id": task_id,
            "enabled": is_evidence_ledger_enabled(),
            "created_at": None,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "count": 0,
            "source_type_counts": {},
            "ledger_file": None,
            "entries": [],
        }
    return ledger.finish()


def record_evidence(
    source_type: str,
    source_ref: str,
    evidence: str,
    *,
    claim: str = "",
    tool_name: str = "",
    url: str | None = None,
    file_path: str | None = None,
    sql: str | None = None,
) -> str:
    """向当前任务的活跃证据账本登记一条证据并返回分配的 ID（如 E1）。

    若 ENABLE_EVIDENCE_LEDGER=false 或当前无活跃账本，安全返回空字符串 ""，
    不影响独立单元测试与消融实验。
    """
    if not is_evidence_ledger_enabled():
        return ""
    ledger = get_evidence_ledger()
    if ledger is None or not ledger.enabled:
        return ""
    return ledger.record(
        source_type=source_type,
        source_ref=source_ref,
        evidence=evidence,
        claim=claim,
        tool_name=tool_name,
        url=url,
        file_path=file_path,
        sql=sql,
    )


def load_evidence_ledger(path_or_dir: str | Path | None) -> dict[str, Any] | None:
    """从文件路径或会话目录加载 evidence_ledger.json；不存在或损坏时返回 None。"""
    if path_or_dir is None:
        return None
    target = Path(path_or_dir)
    if target.is_dir():
        target = target / _LEDGER_FILENAME
    if not target.exists() or not target.is_file():
        return None
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


@tool
def list_evidence_ledger(source_type: str = "") -> str:
    """
    查看本次任务已收集的全部结构化证据清单（含 [E1]/[E2] 编号、来源路径/章节、SQL 口径与原始 URL）。

    只读工具：建议在撰写长篇 Markdown 报告或总结多源调研结论前调用，
    核对真实出处与完整 URL，确保正文中引用的每个 [E#] 均真实存在且不遗漏链接。
    :param source_type: 可选过滤条件（sql / kb / web / file）；留空返回全部已收集证据
    :return: 标准化证据清单文本
    """
    tool_label = "证据账本查询工具：list_evidence_ledger"
    from app.api.monitor import monitor

    monitor.report_tool(tool_name=tool_label, args={"source_type": source_type})

    if not is_evidence_ledger_enabled():
        out = "会话级证据账本当前已关闭（ENABLE_EVIDENCE_LEDGER=false）。"
        monitor.report_tool_result(tool_label, output_summary=out)
        return out

    ledger = get_evidence_ledger()
    if ledger is None or not ledger.enabled:
        out = "当前任务尚未初始化活跃证据账本，暂无已登记证据。"
        monitor.report_tool_result(tool_label, output_summary=out)
        return out

    out = ledger.format_entries_markdown(source_type=source_type)
    monitor.report_tool_result(tool_label, output_summary=out)
    return out
