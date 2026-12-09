"""本地混合 RAG 持久化存储与检索实现（SQLite + NumPy + BM25 + RRF）。

支持：
1. 全量构建与单文档真正增量索引（`upsert_document` / `delete_document`），
   仅对新增/更新文档的 chunks 调用 Embedding，严密维护 `embeddings.npy` 与 `vec_idx` 一致性；
2. 跨进程文件锁 + 原子文件替换 + SQLite WAL 并发读写安全；
3. 跨进程热感知（每次检索/列目录均轻检磁盘 `kb_meta` 版本，API 写入后 Worker 无需重启即时可见）。
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from app.governance.quality_gate import extract_clean_note_title
from app.rag.binary_index import (
    SearchHit,
    build_and_save_binary_index,
    read_binary_index_header,
    search_binary_index,
)
from app.rag.chunker import DocumentChunk, split_markdown_document
from app.rag.config import RAGConfig, get_rag_config, normalize_retrieval_mode
from app.rag.embeddings import EmbeddingClient
from app.rag.tokenizer import tokenize_for_bm25

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]

COLLECTION_DESCRIPTIONS = {
    "AI与Agent": "收录 AI 与 Agent 面试高频核心回答、Prompt/上下文工程体系精讲、RAG 原理、LangChain/工具调用等专题笔记。",
    "后端与计算机基础": "收录 Go 核心数据结构与基础、MySQL（索引/事务/锁/架构日志）、Redis、消息队列、计算机网络与操作系统笔记。",
}

INDEX_SCHEMA_VERSION = "2"


class LocalHybridKnowledgeBase:
    """本地持久化混合知识库：支持按知识库过滤、单文档增量索引、跨进程热感知与可消融检索。"""

    def __init__(
        self,
        config: RAGConfig | None = None,
        embedding_client: EmbeddingClient | None = None,
    ) -> None:
        self.config = config or get_rag_config()
        self.embedding_client = embedding_client or EmbeddingClient(
            base_url=self.config.embedding_base_url,
            api_key=self.config.embedding_api_key,
            model=self.config.embedding_model,
        )
        self._thread_lock = threading.RLock()
        self._lock_depth = 0
        self._last_seen_state: tuple[str, str, int] | None = None

    @contextmanager
    def _write_lock(self) -> Iterator[None]:
        """可重入的进程内 RLock + 跨进程文件锁，保护索引写操作原子性且避免同线程重入死锁。"""
        self.config.index_dir.mkdir(parents=True, exist_ok=True)
        lock_path = self.config.index_dir / ".kb_index.lock"
        with self._thread_lock:
            is_outermost = self._lock_depth == 0
            self._lock_depth += 1
            try:
                if fcntl is None or not is_outermost:
                    yield
                    return
                with open(lock_path, "a+", encoding="utf-8") as lock_file:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                    try:
                        yield
                    finally:
                        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
            finally:
                self._lock_depth -= 1

    def _connect(self) -> sqlite3.Connection:
        self.config.index_dir.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.config.sqlite_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=30000")
        except sqlite3.DatabaseError:
            pass
        return conn

    @staticmethod
    def _init_schema(conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS kb_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS kb_collections (
                kb_name TEXT PRIMARY KEY,
                description TEXT NOT NULL,
                doc_count INTEGER NOT NULL,
                chunk_count INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS kb_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                vec_idx INTEGER NOT NULL,
                kb_name TEXT NOT NULL,
                doc_title TEXT NOT NULL,
                file_path TEXT NOT NULL,
                section_path TEXT NOT NULL,
                content TEXT NOT NULL,
                tokens_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_kb_chunks_kb_name ON kb_chunks(kb_name);
            CREATE INDEX IF NOT EXISTS idx_kb_chunks_file_path ON kb_chunks(file_path);
            """
        )

    def _scan_documents(self) -> tuple[list[tuple[str, Path, str]], str]:
        docs_dir = self.config.docs_dir
        if not docs_dir.exists():
            return [], ""

        raw_files: list[tuple[str, Path, str]] = []
        for path in docs_dir.rglob("*.md"):
            if any(part.startswith(".") for part in path.parts):
                continue
            rel = path.relative_to(docs_dir)
            kb_name = rel.parts[0] if len(rel.parts) > 1 else "默认知识库"
            rel_str = str(rel).replace("\\", "/")
            raw_files.append((kb_name, path, rel_str))

        # 按 (kb_name, rel_str) 排序，使同知识库 chunks 在 vec_idx 上天然连续（is_contig=1）
        raw_files.sort(key=lambda item: (item[0], item[2]))
        hasher = hashlib.sha256()
        for _kb_name, path, rel_str in raw_files:
            text = path.read_text(encoding="utf-8", errors="ignore")
            hasher.update(rel_str.encode("utf-8"))
            hasher.update(text.encode("utf-8"))
        return raw_files, hasher.hexdigest()

    @staticmethod
    def _extract_title(text: str, fallback: str) -> str:
        title, _repairs = extract_clean_note_title(text, fallback)
        return title

    def _get_meta(self, conn: sqlite3.Connection) -> dict[str, str]:
        rows = conn.execute("SELECT key, value FROM kb_meta").fetchall()
        return {row["key"]: row["value"] for row in rows}

    def _save_embeddings_atomic(self, matrix: np.ndarray | None) -> None:
        """原子替换 embeddings.npy，避免并发读进程看到半截文件。"""
        target = self.config.embeddings_path
        if matrix is None or matrix.size == 0:
            if target.exists():
                target.unlink()
            return
        tmp_path = self.config.index_dir / f".embeddings.{os.getpid()}.{threading.get_ident()}.tmp.npy"
        try:
            with open(tmp_path, "wb") as fp:
                np.save(fp, matrix)
            os.replace(tmp_path, target)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    @staticmethod
    def _recompute_collections_table(conn: sqlite3.Connection) -> None:
        """基于当前 kb_chunks 实时重算 kb_collections（保留已有描述或按规则生成默认描述）。"""
        existing_desc = {
            row["kb_name"]: row["description"]
            for row in conn.execute("SELECT kb_name, description FROM kb_collections").fetchall()
        }
        agg_rows = conn.execute(
            """
            SELECT kb_name, COUNT(DISTINCT file_path) AS doc_count, COUNT(*) AS chunk_count
            FROM kb_chunks
            GROUP BY kb_name
            ORDER BY kb_name
            """
        ).fetchall()
        conn.execute("DELETE FROM kb_collections")
        for row in agg_rows:
            kb_name = row["kb_name"]
            desc = (
                existing_desc.get(kb_name)
                or COLLECTION_DESCRIPTIONS.get(kb_name)
                or f"{kb_name} 专题知识库文档集合。"
            )
            conn.execute(
                "INSERT INTO kb_collections (kb_name, description, doc_count, chunk_count) VALUES (?, ?, ?, ?)",
                (kb_name, desc, int(row["doc_count"]), int(row["chunk_count"])),
            )

    @staticmethod
    def _set_meta(conn: sqlite3.Connection, updates: dict[str, str]) -> None:
        conn.executemany(
            "INSERT OR REPLACE INTO kb_meta (key, value) VALUES (?, ?)",
            list(updates.items()),
        )

    @staticmethod
    def _next_index_version(meta: dict[str, str]) -> str:
        try:
            return str(int(meta.get("index_version", "0")) + 1)
        except ValueError:
            return "1"

    def _read_disk_state_signature(self) -> tuple[str, str, int] | None:
        """读取磁盘 SQLite 当前版本签名（index_version, content_hash, mtime_ns），用于跨进程热感知。"""
        if not self.config.sqlite_path.exists():
            return None
        try:
            mtime_ns = self.config.sqlite_path.stat().st_mtime_ns
            with self._connect() as conn:
                self._init_schema(conn)
                meta = self._get_meta(conn)
            return (
                meta.get("index_version", "0"),
                meta.get("content_hash", ""),
                mtime_ns,
            )
        except sqlite3.DatabaseError:
            return None

    def reload_if_stale(self) -> bool:
        """轻检磁盘版本号/mtime，感知其他进程写入变化并更新本地状态签名。"""
        current = self._read_disk_state_signature()
        if current != self._last_seen_state:
            self._last_seen_state = current
            return True
        return False

    def _write_binary_index_from_conn(
        self,
        conn: sqlite3.Connection,
        embeddings_matrix: np.ndarray | None = None,
    ) -> None:
        """从当前 SQLite 事务快照与向量矩阵原子构建持久化二进制倒排 + IVF 索引（零外部 Embedding 调用）。"""
        meta = self._get_meta(conn)
        try:
            index_version = int(meta.get("index_version", "0"))
        except ValueError:
            index_version = 0
        try:
            schema_version = int(meta.get("index_schema_version", INDEX_SCHEMA_VERSION))
        except ValueError:
            schema_version = int(INDEX_SCHEMA_VERSION)

        db_rows = conn.execute(
            "SELECT id, vec_idx, kb_name, doc_title, file_path, section_path, content, tokens_json "
            "FROM kb_chunks ORDER BY vec_idx ASC"
        ).fetchall()

        matrix = embeddings_matrix
        if (
            matrix is None
            and db_rows
            and meta.get("retrieval_mode") == "hybrid"
            and self.config.embeddings_path.exists()
        ):
            try:
                loaded = np.load(self.config.embeddings_path)
                if loaded.ndim == 2 and loaded.shape[0] == len(db_rows):
                    matrix = loaded
            except Exception:
                matrix = None

        row_records = [
            {
                "id": int(r["id"]),
                "vec_idx": int(r["vec_idx"]),
                "kb_name": r["kb_name"],
                "doc_title": r["doc_title"],
                "file_path": r["file_path"],
                "section_path": r["section_path"],
                "content": r["content"],
                "tokens": json.loads(r["tokens_json"]),
            }
            for r in db_rows
        ]
        build_and_save_binary_index(
            self.config.inverted_index_path,
            rows=row_records,
            embeddings_matrix=matrix,
            index_version=index_version,
            schema_version=schema_version,
        )

    def build_index(self, force_rebuild: bool = False) -> dict[str, Any]:
        """扫描文档并构建 SQLite 分块库与可选向量矩阵。"""
        with self._write_lock():
            files, content_hash = self._scan_documents()
            if not force_rebuild and self.config.sqlite_path.exists():
                with self._connect() as conn:
                    self._init_schema(conn)
                    meta = self._get_meta(conn)
                    if (
                        meta.get("content_hash") == content_hash
                        and meta.get("index_schema_version") == INDEX_SCHEMA_VERSION
                    ):
                        # 若二进制索引缺失或版本落后，直接离线补建（零 Embedding API 调用）
                        hdr = read_binary_index_header(self.config.inverted_index_path)
                        try:
                            cur_ver = int(meta.get("index_version", "0"))
                        except ValueError:
                            cur_ver = 0
                        if (
                            hdr is None
                            or hdr.index_version != cur_ver
                            or hdr.schema_version != int(INDEX_SCHEMA_VERSION)
                        ):
                            self._write_binary_index_from_conn(conn)
                        self.reload_if_stale()
                        return {
                            "rebuilt": False,
                            "total_docs": int(meta.get("total_docs", "0")),
                            "total_chunks": int(meta.get("total_chunks", "0")),
                            "retrieval_mode": meta.get("retrieval_mode", "bm25_only"),
                        }

            all_chunks: list[DocumentChunk] = []
            collection_docs: dict[str, set[str]] = {}
            collection_chunks: dict[str, int] = {}

            for kb_name, path, rel_str in files:
                text = path.read_text(encoding="utf-8", errors="ignore")
                if not text.strip():
                    continue
                doc_title = self._extract_title(text, path.stem)
                chunks = split_markdown_document(
                    text,
                    kb_name=kb_name,
                    doc_title=doc_title,
                    file_path=rel_str,
                    max_chars=self.config.chunk_max_chars,
                    overlap=self.config.chunk_overlap,
                )
                collection_docs.setdefault(kb_name, set()).add(rel_str)
                collection_chunks[kb_name] = collection_chunks.get(kb_name, 0) + len(chunks)
                all_chunks.extend(chunks)

            retrieval_mode = "bm25_only"
            embeddings_matrix: np.ndarray | None = None
            if all_chunks and self.embedding_client.is_configured:
                try:
                    embeddings_matrix = self.embedding_client.embed_texts(
                        [c.content for c in all_chunks],
                        batch_size=self.config.embedding_batch_size,
                    )
                    if embeddings_matrix.shape[0] == len(all_chunks):
                        retrieval_mode = "hybrid"
                except Exception as exc:
                    print(f"[LocalRAG] Embedding 构建失败，自动降级为 bm25_only: {exc}")
                    embeddings_matrix = None

            now_iso = datetime.now(timezone.utc).isoformat()
            with self._connect() as conn:
                self._init_schema(conn)
                old_meta = self._get_meta(conn)
                next_version = self._next_index_version(old_meta)

                conn.execute("DELETE FROM kb_chunks")
                conn.execute("DELETE FROM kb_collections")
                conn.execute("DELETE FROM kb_meta")

                for kb_name, doc_set in sorted(collection_docs.items()):
                    desc = COLLECTION_DESCRIPTIONS.get(
                        kb_name, f"{kb_name} 专题知识库文档集合。"
                    )
                    conn.execute(
                        "INSERT INTO kb_collections (kb_name, description, doc_count, chunk_count) VALUES (?, ?, ?, ?)",
                        (kb_name, desc, len(doc_set), collection_chunks.get(kb_name, 0)),
                    )

                chunk_rows = [
                    (
                        vec_idx,
                        chunk.kb_name,
                        chunk.doc_title,
                        chunk.file_path,
                        chunk.section_path,
                        chunk.content,
                        json.dumps(tokenize_for_bm25(chunk.content), ensure_ascii=False),
                    )
                    for vec_idx, chunk in enumerate(all_chunks)
                ]
                conn.executemany(
                    """
                    INSERT INTO kb_chunks (vec_idx, kb_name, doc_title, file_path, section_path, content, tokens_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    chunk_rows,
                )

                meta_items = {
                    "content_hash": content_hash,
                    "index_schema_version": INDEX_SCHEMA_VERSION,
                    "index_version": next_version,
                    "updated_at": now_iso,
                    "total_docs": str(len(files)),
                    "total_chunks": str(len(all_chunks)),
                    "retrieval_mode": retrieval_mode,
                    "embedding_model": self.config.embedding_model,
                }
                self._set_meta(conn, meta_items)
                self._save_embeddings_atomic(
                    embeddings_matrix if retrieval_mode == "hybrid" else None
                )
                conn.commit()
                self._write_binary_index_from_conn(
                    conn,
                    embeddings_matrix if retrieval_mode == "hybrid" else None,
                )

            self.reload_if_stale()
            return {
                "rebuilt": True,
                "total_docs": len(files),
                "total_chunks": len(all_chunks),
                "retrieval_mode": retrieval_mode,
            }

    def upsert_document(self, kb_name: str, file_path: Path) -> dict[str, Any]:
        """真正单文档增量写入/更新索引：仅切分该文档并仅对新 chunks 调用 Embedding。"""
        resolved_docs = self.config.docs_dir.resolve()
        target_path = Path(file_path)
        if not target_path.is_absolute():
            target_path = resolved_docs / target_path
        resolved_target = target_path.resolve()
        if not resolved_target.exists() or not resolved_target.is_file():
            raise FileNotFoundError(f"待索引文档不存在：{resolved_target}")
        if not resolved_target.is_relative_to(resolved_docs):
            raise ValueError(f"文档路径超出知识库根目录：{resolved_target}")

        rel_str = str(resolved_target.relative_to(resolved_docs)).replace("\\", "/")
        clean_kb = (kb_name or "").strip() or (
            rel_str.split("/", 1)[0] if "/" in rel_str else "默认知识库"
        )

        with self._write_lock():
            # 若尚未建过符合当前 schema 的索引，先走一次全量建索引
            need_full_init = not self.config.sqlite_path.exists()
            if not need_full_init:
                with self._connect() as conn:
                    self._init_schema(conn)
                    meta = self._get_meta(conn)
                    if meta.get("index_schema_version") != INDEX_SCHEMA_VERSION:
                        need_full_init = True

            if need_full_init:
                full_res = self.build_index(force_rebuild=True)
                with self._connect() as conn:
                    doc_chunks = int(
                        conn.execute(
                            "SELECT COUNT(*) FROM kb_chunks WHERE file_path = ?",
                            (rel_str,),
                        ).fetchone()[0]
                    )
                return {
                    "mode": "full",
                    "chunks_added": doc_chunks,
                    "total_chunks": full_res["total_chunks"],
                    "retrieval_mode": full_res["retrieval_mode"],
                }

            text = resolved_target.read_text(encoding="utf-8", errors="ignore")
            doc_title = self._extract_title(text, resolved_target.stem)
            new_chunks: list[DocumentChunk] = (
                split_markdown_document(
                    text,
                    kb_name=clean_kb,
                    doc_title=doc_title,
                    file_path=rel_str,
                    max_chars=self.config.chunk_max_chars,
                    overlap=self.config.chunk_overlap,
                )
                if text.strip()
                else []
            )

            with self._connect() as conn:
                self._init_schema(conn)
                meta = self._get_meta(conn)
                stored_mode = meta.get("retrieval_mode", "bm25_only")

                remaining_rows = conn.execute(
                    "SELECT id, vec_idx FROM kb_chunks WHERE file_path != ? ORDER BY vec_idx ASC",
                    (rel_str,),
                ).fetchall()
                remaining_old_indices = [int(r["vec_idx"]) for r in remaining_rows]
                remaining_count = len(remaining_rows)

                # 确定本次增量向量矩阵
                final_mode = stored_mode
                final_matrix: np.ndarray | None = None
                old_vectors: np.ndarray | None = None

                can_use_vectors = self.embedding_client.is_configured and (
                    stored_mode == "hybrid" or remaining_count == 0
                )

                if can_use_vectors:
                    if remaining_count > 0:
                        if self.config.embeddings_path.exists():
                            loaded = np.load(self.config.embeddings_path)
                            if (
                                loaded.ndim == 2
                                and remaining_old_indices
                                and max(remaining_old_indices) < loaded.shape[0]
                            ):
                                old_vectors = loaded[remaining_old_indices]
                            else:
                                # 历史向量损坏或行数失配时安全回退全量重建
                                full_res = self.build_index(force_rebuild=True)
                                return {
                                    "mode": "full",
                                    "chunks_added": len(new_chunks),
                                    "total_chunks": full_res["total_chunks"],
                                    "retrieval_mode": full_res["retrieval_mode"],
                                }
                        else:
                            full_res = self.build_index(force_rebuild=True)
                            return {
                                "mode": "full",
                                "chunks_added": len(new_chunks),
                                "total_chunks": full_res["total_chunks"],
                                "retrieval_mode": full_res["retrieval_mode"],
                            }

                    if new_chunks:
                        try:
                            new_vectors = self.embedding_client.embed_texts(
                                [c.content for c in new_chunks],
                                batch_size=self.config.embedding_batch_size,
                            )
                            if new_vectors.shape[0] != len(new_chunks):
                                raise ValueError("Embedding 返回行数与新增分块数不一致")
                            if old_vectors is not None and old_vectors.size > 0:
                                if old_vectors.shape[1] != new_vectors.shape[1]:
                                    full_res = self.build_index(force_rebuild=True)
                                    return {
                                        "mode": "full",
                                        "chunks_added": len(new_chunks),
                                        "total_chunks": full_res["total_chunks"],
                                        "retrieval_mode": full_res["retrieval_mode"],
                                    }
                                final_matrix = np.vstack([old_vectors, new_vectors])
                            else:
                                final_matrix = new_vectors
                            final_mode = "hybrid"
                        except Exception as exc:
                            print(
                                f"[LocalRAG] 增量 Embedding 失败，降级为 bm25_only: {exc}"
                            )
                            final_matrix = None
                            final_mode = "bm25_only"
                    else:
                        final_matrix = old_vectors
                        final_mode = (
                            "hybrid"
                            if (final_matrix is not None and final_matrix.size > 0)
                            else "bm25_only"
                        )
                else:
                    final_matrix = None
                    final_mode = "bm25_only"

                # 原子更新 SQLite：删旧文档 chunks -> 紧凑重排剩余 vec_idx -> 插入新 chunks -> 更新统计与 meta
                conn.execute("DELETE FROM kb_chunks WHERE file_path = ?", (rel_str,))
                if remaining_rows:
                    reindex_params = [
                        (new_idx, int(row["id"]))
                        for new_idx, row in enumerate(remaining_rows)
                        if int(row["vec_idx"]) != new_idx
                    ]
                    if reindex_params:
                        conn.executemany(
                            "UPDATE kb_chunks SET vec_idx = ? WHERE id = ?",
                            reindex_params,
                        )

                insert_rows = [
                    (
                        remaining_count + offset,
                        chunk.kb_name,
                        chunk.doc_title,
                        chunk.file_path,
                        chunk.section_path,
                        chunk.content,
                        json.dumps(tokenize_for_bm25(chunk.content), ensure_ascii=False),
                    )
                    for offset, chunk in enumerate(new_chunks)
                ]
                if insert_rows:
                    conn.executemany(
                        """
                        INSERT INTO kb_chunks (vec_idx, kb_name, doc_title, file_path, section_path, content, tokens_json)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        insert_rows,
                    )

                self._recompute_collections_table(conn)

                files, content_hash = self._scan_documents()
                total_chunks = remaining_count + len(new_chunks)
                now_iso = datetime.now(timezone.utc).isoformat()
                self._set_meta(
                    conn,
                    {
                        "content_hash": content_hash,
                        "index_schema_version": INDEX_SCHEMA_VERSION,
                        "index_version": self._next_index_version(meta),
                        "updated_at": now_iso,
                        "total_docs": str(len(files)),
                        "total_chunks": str(total_chunks),
                        "retrieval_mode": final_mode,
                        "embedding_model": self.config.embedding_model,
                    },
                )
                self._save_embeddings_atomic(
                    final_matrix if final_mode == "hybrid" else None
                )
                conn.commit()
                self._write_binary_index_from_conn(
                    conn,
                    final_matrix if final_mode == "hybrid" else None,
                )

            self.reload_if_stale()
            return {
                "mode": "incremental",
                "chunks_added": len(new_chunks),
                "total_chunks": total_chunks,
                "retrieval_mode": final_mode,
            }

    def delete_document(self, rel_file_path: str) -> dict[str, Any]:
        """从 SQLite 与 embeddings.npy 增量删除单篇文档并紧凑重排 vec_idx。"""
        rel_str = (rel_file_path or "").replace("\\", "/").lstrip("/")
        if not rel_str or not self.config.sqlite_path.exists():
            return {"chunks_removed": 0, "remaining_chunks": 0}

        with self._write_lock():
            with self._connect() as conn:
                self._init_schema(conn)
                meta = self._get_meta(conn)
                stored_mode = meta.get("retrieval_mode", "bm25_only")

                removed_count = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM kb_chunks WHERE file_path = ?",
                        (rel_str,),
                    ).fetchone()[0]
                )
                remaining_rows = conn.execute(
                    "SELECT id, vec_idx FROM kb_chunks WHERE file_path != ? ORDER BY vec_idx ASC",
                    (rel_str,),
                ).fetchall()
                remaining_old_indices = [int(r["vec_idx"]) for r in remaining_rows]
                remaining_count = len(remaining_rows)

                final_mode = stored_mode
                final_matrix: np.ndarray | None = None
                if removed_count > 0:
                    if (
                        stored_mode == "hybrid"
                        and self.config.embeddings_path.exists()
                        and remaining_count > 0
                    ):
                        loaded = np.load(self.config.embeddings_path)
                        if (
                            loaded.ndim == 2
                            and remaining_old_indices
                            and max(remaining_old_indices) < loaded.shape[0]
                        ):
                            final_matrix = loaded[remaining_old_indices]
                        else:
                            final_matrix = None
                            final_mode = "bm25_only"
                    elif remaining_count == 0:
                        final_matrix = None
                        final_mode = "bm25_only"

                    conn.execute("DELETE FROM kb_chunks WHERE file_path = ?", (rel_str,))
                    reindex_params = [
                        (new_idx, int(row["id"]))
                        for new_idx, row in enumerate(remaining_rows)
                        if int(row["vec_idx"]) != new_idx
                    ]
                    if reindex_params:
                        conn.executemany(
                            "UPDATE kb_chunks SET vec_idx = ? WHERE id = ?",
                            reindex_params,
                        )

                    self._recompute_collections_table(conn)

                files, content_hash = self._scan_documents()
                now_iso = datetime.now(timezone.utc).isoformat()
                self._set_meta(
                    conn,
                    {
                        "content_hash": content_hash,
                        "index_schema_version": INDEX_SCHEMA_VERSION,
                        "index_version": self._next_index_version(meta),
                        "updated_at": now_iso,
                        "total_docs": str(len(files)),
                        "total_chunks": str(remaining_count),
                        "retrieval_mode": final_mode,
                    },
                )
                if removed_count > 0:
                    self._save_embeddings_atomic(
                        final_matrix if final_mode == "hybrid" else None
                    )
                conn.commit()
                self._write_binary_index_from_conn(
                    conn,
                    final_matrix if final_mode == "hybrid" else None,
                )

            self.reload_if_stale()
            return {
                "chunks_removed": removed_count,
                "remaining_chunks": remaining_count,
            }

    def get_chunk_counts_by_file(self) -> dict[str, int]:
        """返回每篇文档（相对 file_path）对应的当前索引分块数。"""
        self.ensure_index()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT file_path, COUNT(*) AS cnt FROM kb_chunks GROUP BY file_path"
            ).fetchall()
        return {str(row["file_path"]): int(row["cnt"]) for row in rows}

    def ensure_index(self) -> None:
        """若索引不存在或源文档有变更，自动构建索引；并轻检跨进程磁盘更新。"""
        self.reload_if_stale()
        self.build_index(force_rebuild=False)

    def _resolve_requested_mode(self, retrieval_mode: str | None = None) -> str:
        """解析当前生效检索模式：显式参数 > 环境变量 RAG_RETRIEVAL_MODE > config.retrieval_mode。"""
        if retrieval_mode is not None and retrieval_mode.strip():
            return normalize_retrieval_mode(retrieval_mode)
        env_mode = os.getenv("RAG_RETRIEVAL_MODE", "").strip()
        if env_mode:
            return normalize_retrieval_mode(env_mode)
        return normalize_retrieval_mode(self.config.retrieval_mode)

    def list_collections(self) -> dict[str, Any]:
        """返回可用知识库列表及当前检索模式（实时读取磁盘最新状态）。"""
        self.ensure_index()
        with self._connect() as conn:
            meta = self._get_meta(conn)
            rows = conn.execute(
                "SELECT kb_name, description, doc_count, chunk_count FROM kb_collections ORDER BY kb_name"
            ).fetchall()
        stored_mode = meta.get("retrieval_mode", "bm25_only")
        requested_mode = self._resolve_requested_mode()
        effective_mode = (
            "bm25_only"
            if requested_mode == "bm25_only"
            else (
                "vector_only"
                if requested_mode == "vector_only" and stored_mode == "hybrid"
                else stored_mode
            )
        )
        return {
            "retrieval_mode": effective_mode,
            "requested_mode": requested_mode,
            "collections": [dict(row) for row in rows],
        }

    def search(
        self,
        query: str,
        *,
        kb_name: str | None = None,
        top_k: int = 5,
        retrieval_mode: str | None = None,
    ) -> dict[str, Any]:
        """执行可消融的本地检索（支持 hybrid / bm25_only / vector_only，跨进程零缓存热感知）。"""
        requested_mode = self._resolve_requested_mode(retrieval_mode)
        clean_query = (query or "").strip()
        if not clean_query:
            return {
                "retrieval_mode": requested_mode,
                "requested_mode": requested_mode,
                "query": query,
                "kb_name": kb_name or "全部",
                "total_candidates": 0,
                "hits": [],
            }

        embed_fn = (
            (lambda q: self.embedding_client.embed_texts([q])[0])
            if self.embedding_client.is_configured
            else None
        )
        expected_schema = int(INDEX_SCHEMA_VERSION)
        inv_path = self.config.inverted_index_path

        res = search_binary_index(
            inv_path,
            query=clean_query,
            kb_name=kb_name,
            top_k=top_k,
            requested_mode=requested_mode,
            rrf_k=self.config.rrf_k,
            embed_query_fn=embed_fn,
            expected_schema_version=expected_schema,
        )
        if res is None:
            # 二进制索引缺失、损坏或 schema 版本落后时自动构建/离线补建后重试
            self.ensure_index()
            res = search_binary_index(
                inv_path,
                query=clean_query,
                kb_name=kb_name,
                top_k=top_k,
                requested_mode=requested_mode,
                rrf_k=self.config.rrf_k,
                embed_query_fn=embed_fn,
                expected_schema_version=expected_schema,
            )

        if res is not None:
            return res

        normalized_kb = (kb_name or "").strip()
        if normalized_kb.lower() in {"", "all", "*"} or normalized_kb == "全部":
            normalized_kb = ""
        return {
            "retrieval_mode": requested_mode,
            "requested_mode": requested_mode,
            "query": clean_query,
            "kb_name": normalized_kb or "全部",
            "total_candidates": 0,
            "hits": [],
        }


_default_kb: LocalHybridKnowledgeBase | None = None


def get_knowledge_base() -> LocalHybridKnowledgeBase:
    """获取默认单例本地混合知识库实例。"""
    global _default_kb
    if _default_kb is None:
        _default_kb = LocalHybridKnowledgeBase()
    return _default_kb
