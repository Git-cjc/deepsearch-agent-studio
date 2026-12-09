"""本地混合 RAG 配置模块。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
VALID_RETRIEVAL_MODES = ("hybrid", "bm25_only", "vector_only")


def normalize_retrieval_mode(mode: str | None, *, default: str = "hybrid") -> str:
    """校验并规范化 RAG 检索消融模式（hybrid / bm25_only / vector_only）。"""
    raw = (mode or "").strip().lower()
    if not raw:
        return default
    if raw not in VALID_RETRIEVAL_MODES:
        raise ValueError(
            f"不支持的 RAG_RETRIEVAL_MODE={mode!r}，可选值：{', '.join(VALID_RETRIEVAL_MODES)}"
        )
    return raw


@dataclass(frozen=True)
class RAGConfig:
    docs_dir: Path = REPO_ROOT / "docs" / "knowledge_base"
    index_dir: Path = REPO_ROOT / "app" / "kb_index"
    embedding_base_url: str = ""
    embedding_api_key: str = ""
    embedding_model: str = "BAAI/bge-m3"
    embedding_batch_size: int = 10
    chunk_max_chars: int = 900
    chunk_overlap: int = 120
    rrf_k: int = 60
    retrieval_mode: str = "hybrid"

    @property
    def sqlite_path(self) -> Path:
        return self.index_dir / "kb_index.sqlite"

    @property
    def embeddings_path(self) -> Path:
        return self.index_dir / "embeddings.npy"

    @property
    def inverted_index_path(self) -> Path:
        return self.index_dir / "kb_inverted.idx"


def get_rag_config() -> RAGConfig:
    """从环境变量加载本地混合 RAG 配置。"""
    load_dotenv(find_dotenv())

    docs_env = os.getenv("KB_DOCS_DIR", "").strip()
    index_env = os.getenv("KB_INDEX_DIR", "").strip()

    return RAGConfig(
        docs_dir=Path(docs_env).expanduser() if docs_env else REPO_ROOT / "docs" / "knowledge_base",
        index_dir=Path(index_env).expanduser() if index_env else REPO_ROOT / "app" / "kb_index",
        embedding_base_url=os.getenv("EMBEDDING_BASE_URL", "").strip(),
        embedding_api_key=os.getenv("EMBEDDING_API_KEY", "").strip(),
        embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3").strip() or "BAAI/bge-m3",
        embedding_batch_size=max(1, int(os.getenv("EMBEDDING_BATCH_SIZE", "10"))),
        chunk_max_chars=int(os.getenv("KB_CHUNK_MAX_CHARS", "900")),
        chunk_overlap=int(os.getenv("KB_CHUNK_OVERLAP", "120")),
        rrf_k=int(os.getenv("KB_RRF_K", "60")),
        retrieval_mode=normalize_retrieval_mode(os.getenv("RAG_RETRIEVAL_MODE")),
    )
