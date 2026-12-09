"""中英文混合分词器，用于 BM25 稀疏检索。"""

from __future__ import annotations

import re
import warnings

with warnings.catch_warnings():
    warnings.simplefilter("ignore", SyntaxWarning)
    import jieba

jieba.setLogLevel(20)

ASCII_TOKEN_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_./+-]*")
CHINESE_SEQ_RE = re.compile(r"[\u4e00-\u9fff]+")

STOPWORDS = {
    "的",
    "了",
    "和",
    "与",
    "及",
    "在",
    "是",
    "有",
    "为",
    "对",
    "中",
    "将",
    "把",
    "被",
    "由",
    "而",
    "或",
    "等",
    "一个",
    "一种",
    "可以",
    "通过",
    "使用",
    "进行",
    "如何",
    "什么",
    "哪些",
    "为什么",
    "怎么",
}


def tokenize_for_bm25(text: str) -> list[str]:
    """提取英文技术词（大小写归一）及中文搜索引擎粒度词元。"""
    if not text:
        return []

    tokens: list[str] = []
    for term in ASCII_TOKEN_RE.findall(text):
        lower = term.lower().strip("._+-/")
        if lower and len(lower) >= 1:
            tokens.append(lower)

    for segment in CHINESE_SEQ_RE.findall(text):
        for word in jieba.cut_for_search(segment):
            w = word.strip()
            if w and w not in STOPWORDS:
                tokens.append(w)

    return tokens
