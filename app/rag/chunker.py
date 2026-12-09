"""Markdown 章节结构切分器。

优先按一级至三级标题切分语义章节，忽略代码块内部的 `#` 注释；
单个超长章节按段落和换行做带重叠窗口的二次切分，保持上下文完整。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
FENCE_RE = re.compile(r"^\s*```")


@dataclass(frozen=True)
class DocumentChunk:
    kb_name: str
    doc_title: str
    file_path: str
    section_path: str
    content: str


def _split_oversized_text(text: str, max_chars: int, overlap: int) -> list[str]:
    """把超长文本按段落优先切分为不超过 max_chars 的片段。"""
    stripped = text.strip()
    if not stripped:
        return []
    if len(stripped) <= max_chars:
        return [stripped]

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", stripped) if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) <= max_chars:
            current = candidate
            continue

        if current:
            chunks.append(current)
            tail = current[-overlap:].strip() if overlap > 0 else ""
            current = f"{tail}\n\n{para}".strip() if tail else para
        else:
            current = para

        # 单段本身仍超过 max_chars 时按行或硬窗口切分
        while len(current) > max_chars:
            split_pos = current.rfind("\n", 0, max_chars)
            if split_pos < max_chars // 3:
                split_pos = max_chars
            piece = current[:split_pos].strip()
            if piece:
                chunks.append(piece)
            next_start = max(0, split_pos - overlap)
            if next_start == 0:
                next_start = split_pos
            current = current[next_start:].strip()

    if current:
        chunks.append(current)
    return chunks


def split_markdown_document(
    text: str,
    *,
    kb_name: str,
    doc_title: str,
    file_path: str,
    max_chars: int = 900,
    overlap: int = 120,
) -> list[DocumentChunk]:
    """按 Markdown 标题层级切分文档并保留 section_path 元数据。"""
    heading_stack: dict[int, str] = {}
    sections: list[tuple[str, str]] = []
    buffer: list[str] = []
    current_section = doc_title
    in_fence = False

    for line in text.splitlines():
        if FENCE_RE.match(line):
            in_fence = not in_fence
            buffer.append(line)
            continue

        if not in_fence:
            heading_match = HEADING_RE.match(line)
            if heading_match:
                body = "\n".join(buffer).strip()
                if body:
                    sections.append((current_section, body))
                buffer = [line]

                level = len(heading_match.group(1))
                title = heading_match.group(2).strip()
                heading_stack[level] = title
                for deeper in [k for k in heading_stack if k > level]:
                    del heading_stack[deeper]
                current_section = " > ".join(
                    heading_stack[k] for k in sorted(heading_stack)
                )
                continue

        buffer.append(line)

    tail_body = "\n".join(buffer).strip()
    if tail_body:
        sections.append((current_section, tail_body))

    results: list[DocumentChunk] = []
    for section_path, body in sections:
        prefix = f"[{doc_title} | {section_path}]\n"
        budget = max(200, max_chars - len(prefix))
        for piece in _split_oversized_text(body, budget, overlap):
            results.append(
                DocumentChunk(
                    kb_name=kb_name,
                    doc_title=doc_title,
                    file_path=file_path,
                    section_path=section_path,
                    content=f"{prefix}{piece}",
                )
            )
    return results
