"""本地自建混合 RAG 检索引擎（Markdown 章节切分 + jieba BM25 + 向量相似度 + RRF 融合）。"""

from app.rag.config import RAGConfig, get_rag_config
from app.rag.store import LocalHybridKnowledgeBase, get_knowledge_base

__all__ = [
    "LocalHybridKnowledgeBase",
    "RAGConfig",
    "get_knowledge_base",
    "get_rag_config",
]
