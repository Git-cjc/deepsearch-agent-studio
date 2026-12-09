"""
上传文件读取工具

供主智能体读取用户在当前会话中上传的临时附件。工具会先通过 ContextVar
拿到本次 session_dir，再把模型传入的文件名解析到真实路径，支持文本、
Word、PDF 和 Excel 等常见格式，并提供大文件受控截断与按页/按字符偏移分段读取。
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

from langchain_core.tools import tool

from app.api.context import get_session_context
from app.api.monitor import monitor
from app.governance.evidence_ledger import record_evidence
from app.governance.runtime_guard import (
    get_file_read_max_chars,
    truncate_text_with_notice,
)
from app.utils.path_utils import resolve_path

# 文档解析依赖按需导入：缺少某类依赖时，只影响对应文件格式，不影响工具整体注册
try:
    import docx
except ImportError:
    docx = None

try:
    import pypdf
except ImportError:
    pypdf = None

try:
    import pandas as pd
except ImportError:
    pd = None


def _extract_markdown_outline(text: str, *, max_items: int = 12, max_chars: int = 600) -> str:
    """从文本中提取标题目录或首段摘要，供超长文档快速导航。"""
    headings: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("#"):
            headings.append(line[:120])
            if len(headings) >= max_items:
                break

    if headings:
        outline = "\n".join(f"- {item}" for item in headings)
    else:
        non_empty_lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not non_empty_lines:
            return ""
        preview = " ".join(non_empty_lines[:3])
        outline = preview[:max_chars]

    if len(outline) > max_chars:
        outline = outline[: max(0, max_chars - 3)].rstrip() + "..."
    return outline


def _extract_pdf_outline(
    reader: Any,
    page_texts: list[str],
    *,
    max_items: int = 15,
    max_chars: int = 900,
) -> str:
    """提取 PDF 书签目录；若无书签则回退为各页首行摘要。"""
    entries: list[str] = []

    raw_outline = None
    try:
        raw_outline = getattr(reader, "outline", None)
    except Exception:
        raw_outline = None

    def _walk_outline(items: Any, depth: int = 0) -> None:
        if not items or len(entries) >= max_items:
            return
        for item in items:
            if len(entries) >= max_items:
                return
            if isinstance(item, list):
                _walk_outline(item, depth + 1)
                continue
            title = getattr(item, "title", None)
            if not title and isinstance(item, dict):
                title = item.get("/Title") or item.get("title")
            if title:
                clean_title = " ".join(str(title).split())[:100]
                page_suffix = ""
                try:
                    page_idx = reader.get_destination_page_number(item)
                    if isinstance(page_idx, int) and page_idx >= 0:
                        page_suffix = f" (第 {page_idx + 1} 页)"
                except Exception:
                    pass
                indent = "  " * min(depth, 2)
                entries.append(f"{indent}- {clean_title}{page_suffix}")

    if raw_outline:
        _walk_outline(raw_outline)

    if not entries:
        total_pages = len(page_texts)
        sample_indices = list(range(min(total_pages, 6)))
        if total_pages > 6:
            step = max(1, total_pages // 6)
            for idx in range(6, total_pages, step):
                if idx not in sample_indices and len(sample_indices) < max_items:
                    sample_indices.append(idx)
            if (total_pages - 1) not in sample_indices:
                sample_indices.append(total_pages - 1)

        for idx in sample_indices:
            first_line = ""
            for line in page_texts[idx].splitlines():
                stripped = line.strip()
                if stripped:
                    first_line = stripped[:80]
                    break
            if first_line:
                entries.append(f"- 第 {idx + 1} 页: {first_line}")

    if not entries:
        return ""

    outline = "\n".join(entries)
    if len(outline) > max_chars:
        outline = outline[: max(0, max_chars - 3)].rstrip() + "..."
    return outline


def _format_windowed_text(
    text: str,
    *,
    filename: str,
    file_type: str,
    offset: int,
    max_chars: int,
    extra_meta: str = "",
    outline: str = "",
    extra_hint: str = "",
) -> str:
    """按 offset 和 max_chars 返回受控文本窗口，超长时附带元信息与续读提示。"""
    total_chars = len(text)
    if offset >= total_chars and total_chars > 0:
        return (
            f"提示：文件 '{filename}' 总计 {total_chars} 字符，"
            f"当前请求 offset={offset} 已超出文件末尾，无更多内容。"
        )

    # 未偏移且全文在预算内时，直接返回原文以保持小文件行为完全向后兼容
    if offset == 0 and total_chars <= max_chars:
        return text

    meta_parts = [f"文件: {filename}", f"类型: {file_type}", f"总字符数: {total_chars}"]
    if extra_meta:
        meta_parts.append(extra_meta)
    header_lines = ["[文件元信息]", " | ".join(meta_parts)]

    if offset == 0 and outline and max_chars >= 400:
        outline_budget = min(len(outline), max(120, max_chars // 4))
        clipped_outline = (
            outline
            if len(outline) <= outline_budget
            else outline[: max(0, outline_budget - 3)].rstrip() + "..."
        )
        header_lines.append("\n[目录/首段摘要]")
        header_lines.append(clipped_outline)

    header_lines.append("\n[正文窗口]")
    header = "\n".join(header_lines) + "\n"

    # 若 max_chars 非常小，缩减头部保留正文与续读提示空间
    if len(header) >= max_chars - 120:
        header = (
            f"[文件元信息] 文件: {filename} | 类型: {file_type} | "
            f"总字符数: {total_chars}\n"
        )

    remaining_slice = text[offset:]

    def _build_footer(shown: int) -> str:
        end_pos = offset + shown
        left = max(total_chars - end_pos, 0)
        if left > 0:
            next_cmd = (
                f"请使用 offset={end_pos}, max_chars={max_chars} 继续分段读取"
            )
            if extra_hint:
                next_cmd = f"{extra_hint}；或{next_cmd}"
            return (
                f"\n\n[已截断：总计 {total_chars} 字符，当前窗口 [{offset}:{end_pos}] "
                f"（展示 {shown} 字符，剩余 {left} 字符）；{next_cmd}]"
            )
        return (
            f"\n\n[分段读取完成：总计 {total_chars} 字符，"
            f"当前窗口 [{offset}:{end_pos}]，已到达文件末尾]"
        )

    # 迭代收敛计算精确窗口大小，确保总长度严格 <= max_chars 且 next offset 无缝衔接
    budget_for_body_and_footer = max_chars - len(header)
    if budget_for_body_and_footer <= 0:
        return truncate_text_with_notice(
            remaining_slice,
            max_chars,
            source_label=f"{filename}({file_type})",
            next_hint=extra_hint or "请调整 offset/max_chars 分段读取",
        )

    shown_chars = min(len(remaining_slice), budget_for_body_and_footer)
    for _ in range(3):
        footer = _build_footer(shown_chars)
        allowed = budget_for_body_and_footer - len(footer)
        if allowed <= 0:
            fallback = f"{header}{remaining_slice}"
            return truncate_text_with_notice(
                fallback,
                max_chars,
                source_label=f"{filename}({file_type})",
                next_hint=extra_hint or "请调整 offset/max_chars 分段读取",
            )
        next_shown = min(len(remaining_slice), allowed)
        if next_shown == shown_chars:
            break
        shown_chars = next_shown

    footer = _build_footer(shown_chars)
    output = f"{header}{remaining_slice[:shown_chars]}{footer}"
    if len(output) > max_chars:
        return truncate_text_with_notice(
            output,
            max_chars,
            source_label=f"{filename}({file_type})",
            next_hint=extra_hint or "请使用 offset/max_chars 分段读取",
        )
    return output


def _read_pdf_content(
    file_path: Path,
    *,
    filename: str,
    start_page: int | None,
    end_page: int | None,
    offset: int,
    max_chars: int,
) -> str:
    """读取 PDF 内容，支持按页码范围与按字符偏移量受控分段返回。"""
    if pypdf is None:
        return "错误：未安装 'pypdf' 库，无法读取 PDF 文件。"

    if start_page is not None and start_page < 1:
        return "错误：start_page 必须为大于等于 1 的整数。"
    if end_page is not None and end_page < 1:
        return "错误：end_page 必须为大于等于 1 的整数。"
    if start_page is not None and end_page is not None and start_page > end_page:
        return f"错误：start_page ({start_page}) 不能大于 end_page ({end_page})。"

    reader = pypdf.PdfReader(str(file_path))
    total_pages = len(reader.pages)
    if total_pages == 0:
        return f"提示：PDF 文件 '{filename}' 不包含任何页面。"

    page_scoped = start_page is not None or end_page is not None
    if page_scoped:
        p_start = start_page or 1
        if p_start > total_pages:
            return (
                f"错误：请求的 start_page={p_start} 超出 PDF 总页数"
                f"（文件 '{filename}' 共 {total_pages} 页）。"
            )
        p_end = min(end_page or total_pages, total_pages)
        page_blocks = [
            f"--- 第 {page_num} 页 ---\n{(reader.pages[page_num - 1].extract_text() or '').strip()}"
            for page_num in range(p_start, p_end + 1)
        ]
        scoped_text = "\n\n".join(page_blocks)
        span = max(1, p_end - p_start + 1)
        next_page_hint = (
            f"可继续读取下一页范围：start_page={p_end + 1}, "
            f"end_page={min(total_pages, p_end + span)}"
            if p_end < total_pages
            else "已到达 PDF 最后一页"
        )

        # 指定页范围且未超限时，附带清晰页码元信息直接返回
        header = (
            f"[文件元信息]\n"
            f"文件: {filename} | 类型: PDF | 总页数: {total_pages} | "
            f"当前页范围: 第 {p_start}-{p_end} 页 | 当前范围字符数: {len(scoped_text)}\n\n"
        )
        if offset == 0:
            footer = f"\n\n[页码分段提示：{next_page_hint}]"
            full_scoped = f"{header}{scoped_text}{footer}"
            if len(full_scoped) <= max_chars:
                return full_scoped

        extra_hint = (
            f"可缩小 start_page/end_page 页码范围（当前第 {p_start}-{p_end} 页，共 {total_pages} 页）"
        )
        if p_end < total_pages:
            extra_hint += f"，或翻页至 start_page={p_end + 1}, end_page={min(total_pages, p_end + span)}"
        return _format_windowed_text(
            scoped_text,
            filename=filename,
            file_type="PDF",
            offset=offset,
            max_chars=max_chars,
            extra_meta=f"总页数: {total_pages} | 当前页范围: 第 {p_start}-{p_end} 页",
            extra_hint=extra_hint,
        )

    # 未指定页码范围：先提取各页文本并检查总长度
    page_texts = [(page.extract_text() or "").strip() for page in reader.pages]
    full_text = "\n\n".join(
        f"--- 第 {idx + 1} 页 ---\n{txt}" for idx, txt in enumerate(page_texts)
    )

    if offset == 0 and len(full_text) <= max_chars:
        return "\n".join(page_texts)

    outline = (
        _extract_pdf_outline(reader, page_texts, max_chars=min(900, max(200, max_chars // 4)))
        if offset == 0
        else ""
    )
    suggested_end = min(total_pages, 5)
    page_hint = (
        f"建议按页分段读取：start_page=1, end_page={suggested_end}（共 {total_pages} 页）"
    )
    return _format_windowed_text(
        full_text,
        filename=filename,
        file_type="PDF",
        offset=offset,
        max_chars=max_chars,
        extra_meta=f"总页数: {total_pages}",
        outline=outline,
        extra_hint=page_hint,
    )


def _read_excel_content(
    file_path: Path,
    *,
    filename: str,
    offset: int,
    max_chars: int,
) -> str:
    """读取 Excel 数据预览与统计描述，保证大表格/宽表受 max_chars 严格管控。"""
    if pd is None:
        return "错误：未安装 'pandas' 库，无法读取 Excel 文件。"

    sheet_names: list[str] = []
    try:
        with pd.ExcelFile(str(file_path)) as excel_file:
            sheet_names = [str(name) for name in excel_file.sheet_names]
            df = excel_file.parse(sheet_names[0]) if sheet_names else pd.DataFrame()
    except Exception:
        try:
            df = pd.read_excel(str(file_path))
        except Exception as exc:
            return f"读取 Excel 失败: {str(exc)}"

    col_names = [str(col) for col in df.columns]
    sheet_info = f"工作表: {', '.join(sheet_names)}" if sheet_names else "工作表: 默认"

    # 避免宽表在 describe/head 阶段展开出极其庞大的文本
    preview_cols = col_names[:30]
    preview_df = df.iloc[:, :30] if len(col_names) > 30 else df
    col_trunc_note = (
        f"（宽表共 {len(col_names)} 列，预览与统计仅展示前 30 列）"
        if len(col_names) > 30
        else ""
    )

    try:
        describe_str = (
            preview_df.describe(include="all").to_string()
            if not preview_df.empty
            else "(空表，无统计描述)"
        )
    except Exception:
        describe_str = (
            preview_df.describe().to_string()
            if not preview_df.empty
            else "(空表，无统计描述)"
        )

    result_parts = [
        f"文件: {filename}",
        f"{sheet_info} | 行数: {len(df)}, 列数: {len(col_names)}{col_trunc_note}",
        f"列名: {', '.join(col_names)}",
        "\n[前5行数据预览]:",
        preview_df.head().to_string(index=False) if preview_cols else "(无列)",
        "\n[统计描述]:",
        describe_str,
    ]
    full_summary = "\n".join(result_parts)

    if offset == 0 and len(full_summary) <= max_chars:
        return full_summary

    return _format_windowed_text(
        full_summary,
        filename=filename,
        file_type="Excel",
        offset=offset,
        max_chars=max_chars,
        extra_meta=f"行数: {len(df)} | 列数: {len(col_names)}",
    )


def _describe_file_range(
    ext: str,
    *,
    start_page: int | None,
    end_page: int | None,
    offset: int,
    max_chars: int,
) -> str:
    """生成用于证据账本与头部标注的附件读取范围说明。"""
    parts: list[str] = []
    if ext == ".pdf" and (start_page is not None or end_page is not None):
        p_start = start_page or 1
        p_end = str(end_page) if end_page is not None else "末"
        parts.append(f"第{p_start}-{p_end}页")
    if offset > 0:
        parts.append(f"offset={offset}")
    if not parts:
        parts.append("全文/首段窗口")
    parts.append(f"max_chars={max_chars}")
    return ", ".join(parts)


def _attach_file_evidence(
    content: str,
    *,
    filename: str,
    ext: str,
    instruction: str,
    start_page: int | None,
    end_page: int | None,
    offset: int,
    max_chars: int,
) -> str:
    """将成功读取的附件片段登记到活跃证据账本，并按需在头部注入 [证据ID: E#]。"""
    range_desc = _describe_file_range(
        ext,
        start_page=start_page,
        end_page=end_page,
        offset=offset,
        max_chars=max_chars,
    )
    source_ref = f"{filename} | {range_desc}"
    evidence_id = record_evidence(
        source_type="file",
        source_ref=source_ref,
        evidence=content,
        claim=f"读取上传附件 {filename}（{range_desc}）：{instruction}",
        tool_name="read_file_content",
        file_path=filename,
    )
    if not evidence_id:
        return content

    prefix = f"[证据ID: {evidence_id} | 附件: {filename} | 范围: {range_desc}]\n"
    combined = f"{prefix}{content}"
    if len(combined) <= max_chars:
        return combined

    remaining_budget = max_chars - len(prefix)
    if remaining_budget <= 40:
        return truncate_text_with_notice(
            combined, max_chars, source_label=f"{filename} 附件内容"
        )
    return prefix + truncate_text_with_notice(
        content,
        remaining_budget,
        source_label=f"{filename} 附件内容",
        next_hint="请通过 start_page/end_page 或 offset/max_chars 分段读取",
    )


@tool
def read_file_content(
    filename: Annotated[
        str, "要读取的文件名或路径（支持 .md, .txt, .csv, .docx, .pdf, .xlsx, .xls）"
    ],
    instruction: Annotated[
        str, "对提取内容的具体指令（例如：'提取摘要', '统计数据'）"
    ] = "提取全部内容",
    start_page: Annotated[
        int | None, "PDF 起始页码（从 1 开始，含）；仅对 .pdf 生效，缺省不限制"
    ] = None,
    end_page: Annotated[
        int | None, "PDF 结束页码（从 1 开始，含）；仅对 .pdf 生效，缺省不限制"
    ] = None,
    offset: Annotated[
        int, "字符起始偏移量（从 0 开始），用于对超长文档按需继续分段读取"
    ] = 0,
    max_chars: Annotated[
        int | None,
        "单次返回的最大字符数上限，默认读取环境变量 FILE_READ_MAX_CHARS（12000）",
    ] = None,
) -> str:
    """
    读取当前会话目录中的指定文件内容，支持大文件受控截断与按页/按偏移分段读取。

    - 对于超长 PDF/Word/文本文件，首次读取会返回结构化元信息、目录/首段摘要与截断窗口，
      并提示通过 start_page/end_page 或 offset/max_chars 继续按需分段读取。
    - 对于 Excel 文件，会提供维度、列名、前 5 行预览与统计描述，并严格受 max_chars 保护。
    """
    tool_args: dict[str, Any] = {
        "filename": filename,
        "instruction": instruction,
    }
    if start_page is not None:
        tool_args["start_page"] = start_page
    if end_page is not None:
        tool_args["end_page"] = end_page
    if offset != 0:
        tool_args["offset"] = offset
    if max_chars is not None:
        tool_args["max_chars"] = max_chars
    monitor.report_tool("文件内容读取工具", tool_args)

    if offset < 0:
        err = f"错误：offset ({offset}) 不能为负数。"
        monitor.report_tool_result("文件内容读取工具", output_summary=err, error=err)
        return err

    effective_max_chars = (
        get_file_read_max_chars() if max_chars is None else max_chars
    )
    if effective_max_chars <= 0:
        err = f"错误：max_chars ({effective_max_chars}) 必须为正整数。"
        monitor.report_tool_result("文件内容读取工具", output_summary=err, error=err)
        return err

    # 解析路径时优先约束在当前 session_dir 内，避免模型传入绝对路径导致越界读取
    session_dir = get_session_context()
    try:
        file_path = Path(resolve_path(filename, session_dir))
    except ValueError as e:
        err = str(e)
        monitor.report_tool_result("文件内容读取工具", output_summary=err, error=err)
        return err

    if not file_path.exists():
        err = f"错误：文件 '{filename}' 不存在 (解析路径: {file_path})。"
        monitor.report_tool_result("文件内容读取工具", output_summary=err, error=err)
        return err

    ext = file_path.suffix.lower()

    try:
        if ext in [".md", ".txt", ".csv"]:
            content = file_path.read_text(encoding="utf-8")
            line_count = content.count("\n") + (1 if content else 0)
            outline = (
                _extract_markdown_outline(
                    content, max_chars=min(600, max(150, effective_max_chars // 4))
                )
                if offset == 0 and len(content) > effective_max_chars
                else ""
            )
            out = _format_windowed_text(
                content,
                filename=filename,
                file_type=ext.lstrip(".").upper(),
                offset=offset,
                max_chars=effective_max_chars,
                extra_meta=f"总行数: {line_count}",
                outline=outline,
            )
            if not out.startswith("提示："):
                out = _attach_file_evidence(
                    out,
                    filename=filename,
                    ext=ext,
                    instruction=instruction,
                    start_page=start_page,
                    end_page=end_page,
                    offset=offset,
                    max_chars=effective_max_chars,
                )
            monitor.report_tool_result("文件内容读取工具", output_summary=out[:4000])
            return out

        elif ext == ".docx":
            if docx is None:
                err = "错误：未安装 'python-docx' 库，无法读取 Word 文件。"
                monitor.report_tool_result(
                    "文件内容读取工具", output_summary=err, error=err
                )
                return err
            doc = docx.Document(str(file_path))
            paragraphs = [para.text for para in doc.paragraphs]
            content = "\n".join(paragraphs)
            outline = (
                _extract_markdown_outline(
                    content, max_chars=min(600, max(150, effective_max_chars // 4))
                )
                if offset == 0 and len(content) > effective_max_chars
                else ""
            )
            out = _format_windowed_text(
                content,
                filename=filename,
                file_type="DOCX",
                offset=offset,
                max_chars=effective_max_chars,
                extra_meta=f"总段落数: {len(paragraphs)}",
                outline=outline,
            )
            if not out.startswith("提示："):
                out = _attach_file_evidence(
                    out,
                    filename=filename,
                    ext=ext,
                    instruction=instruction,
                    start_page=start_page,
                    end_page=end_page,
                    offset=offset,
                    max_chars=effective_max_chars,
                )
            monitor.report_tool_result("文件内容读取工具", output_summary=out[:4000])
            return out

        elif ext == ".pdf":
            out = _read_pdf_content(
                file_path,
                filename=filename,
                start_page=start_page,
                end_page=end_page,
                offset=offset,
                max_chars=effective_max_chars,
            )
            is_err = out.startswith("错误：")
            if not is_err and not out.startswith("提示："):
                out = _attach_file_evidence(
                    out,
                    filename=filename,
                    ext=ext,
                    instruction=instruction,
                    start_page=start_page,
                    end_page=end_page,
                    offset=offset,
                    max_chars=effective_max_chars,
                )
            monitor.report_tool_result(
                "文件内容读取工具",
                output_summary=out[:4000],
                error=out if is_err else None,
            )
            return out

        elif ext in [".xlsx", ".xls"]:
            out = _read_excel_content(
                file_path,
                filename=filename,
                offset=offset,
                max_chars=effective_max_chars,
            )
            is_err = out.startswith("错误：") or out.startswith("读取 Excel 失败")
            if not is_err and not out.startswith("提示："):
                out = _attach_file_evidence(
                    out,
                    filename=filename,
                    ext=ext,
                    instruction=instruction,
                    start_page=start_page,
                    end_page=end_page,
                    offset=offset,
                    max_chars=effective_max_chars,
                )
            monitor.report_tool_result(
                "文件内容读取工具",
                output_summary=out[:4000],
                error=out if is_err else None,
            )
            return out

        else:
            try:
                content = file_path.read_text(encoding="utf-8")
                line_count = content.count("\n") + (1 if content else 0)
                outline = (
                    _extract_markdown_outline(
                        content, max_chars=min(600, max(150, effective_max_chars // 4))
                    )
                    if offset == 0 and len(content) > effective_max_chars
                    else ""
                )
                out = _format_windowed_text(
                    content,
                    filename=filename,
                    file_type=ext.lstrip(".").upper() or "TEXT",
                    offset=offset,
                    max_chars=effective_max_chars,
                    extra_meta=f"总行数: {line_count}",
                    outline=outline,
                )
                if not out.startswith("提示："):
                    out = _attach_file_evidence(
                        out,
                        filename=filename,
                        ext=ext,
                        instruction=instruction,
                        start_page=start_page,
                        end_page=end_page,
                        offset=offset,
                        max_chars=effective_max_chars,
                    )
                monitor.report_tool_result("文件内容读取工具", output_summary=out[:4000])
                return out
            except UnicodeDecodeError:
                err = f"错误：不支持的文件格式 '{ext}'，且无法作为文本读取。"
                monitor.report_tool_result(
                    "文件内容读取工具", output_summary=err, error=err
                )
                return err

    except Exception as e:
        err = f"读取文件出错: {str(e)}"
        monitor.report_tool_result("文件内容读取工具", output_summary=err, error=err)
        return err
