"""在线知识库管理服务与单文档增量混合 RAG 索引单测。"""

from __future__ import annotations

import io
import sqlite3
from types import SimpleNamespace
from typing import Any

import docx
import numpy as np
import pytest
import yaml

from app.rag.config import RAGConfig
from app.rag.store import LocalHybridKnowledgeBase
from app.services import knowledge_admin_service
from app.services.knowledge_admin_service import (
    KnowledgeAdminError,
    KnowledgeDocumentNotFoundError,
    delete_kb_document,
    get_admin_mysql_config,
    ingest_kb_file,
    ingest_kb_text,
    list_kb_collections,
    list_kb_documents,
)


class _CountingEmbeddingClient:
    """可追踪调用次数与文本内容的确定性 Embedding 桩，用于断言严格单文档增量向量化。"""

    is_configured = True

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed_texts(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        self.calls.append(list(texts))
        vectors: list[np.ndarray] = []
        for text in texts:
            v = np.array([0.05, 0.05, 0.05, 0.05], dtype=np.float32)
            if any(k in text for k in ("向量检索", "混合RAG", "RRF")):
                v[0] = 1.0
            if any(k in text for k in ("MySQL", "MVCC", "索引")):
                v[1] = 1.0
            if any(k in text for k in ("高并发", "限流", "熔断")):
                v[2] = 1.0
            if any(k in text for k in ("热更新", "跨进程", "实时可见")):
                v[3] = 1.0
            v = v / np.linalg.norm(v)
            vectors.append(v)
        return np.asarray(vectors, dtype=np.float32)


class _DictSQLiteCursor:
    """将 MySQL %s 占位符与 dictionary=True 游标接口适配到内存 SQLite，用于无外部 DB 端到端测试。"""

    def __init__(self, conn: sqlite3.Connection, dictionary: bool = False) -> None:
        self._conn = conn
        self._dictionary = dictionary
        self._cursor = conn.cursor()

    def execute(self, sql: str, params: tuple[Any, ...] | list[Any] = ()) -> None:
        adapted = sql.replace("%s", "?")
        self._cursor.execute(adapted, params)

    def fetchone(self) -> Any:
        row = self._cursor.fetchone()
        if row is None:
            return None
        if self._dictionary:
            cols = [d[0] for d in self._cursor.description]
            return dict(zip(cols, row))
        return row

    def fetchall(self) -> list[Any]:
        rows = self._cursor.fetchall()
        if self._dictionary and self._cursor.description:
            cols = [d[0] for d in self._cursor.description]
            return [dict(zip(cols, r)) for r in rows]
        return rows

    def close(self) -> None:
        self._cursor.close()


class _FakeBusinessDBConnection:
    """模拟 deepsearch_business 三张业务表的内存连接。"""

    def __init__(self) -> None:
        self._sqlite = sqlite3.connect(":memory:")
        self._sqlite.executescript(
            """
            CREATE TABLE notes (
                note_id INTEGER PRIMARY KEY,
                title TEXT NOT NULL,
                kb_name TEXT NOT NULL,
                sub_category TEXT NOT NULL,
                source_type TEXT NOT NULL,
                file_path TEXT NOT NULL UNIQUE,
                word_count INTEGER NOT NULL DEFAULT 0,
                line_count INTEGER NOT NULL DEFAULT 0,
                question_heading_count INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE knowledge_questions (
                question_code TEXT PRIMARY KEY,
                question_type TEXT NOT NULL,
                category TEXT NOT NULL,
                title TEXT NOT NULL,
                frequency INTEGER NOT NULL,
                big_tech_hits INTEGER NOT NULL DEFAULT 0,
                has_note_answer INTEGER NOT NULL DEFAULT 0,
                note_id INTEGER NULL,
                source_period TEXT NOT NULL
            );
            CREATE TABLE question_company_stats (
                stat_id INTEGER PRIMARY KEY AUTOINCREMENT,
                question_code TEXT NOT NULL,
                company TEXT NOT NULL,
                hit_count INTEGER NOT NULL
            );
            """
        )
        self._sqlite.execute(
            """
            INSERT INTO knowledge_questions
                (question_code, question_type, category, title, frequency, big_tech_hits, has_note_answer, note_id, source_period)
            VALUES
                ('Q0040', '技术问题', 'LLM基础', 'Reward Hacking 如何治理？', 3, 3, 0, NULL, '2026-08~2026-11'),
                ('Q0041', '技术问题', 'RAG', '混合检索如何融合排序？', 5, 4, 0, NULL, '2026-08~2026-11')
            """
        )
        self._sqlite.execute(
            """
            INSERT INTO question_company_stats (question_code, company, hit_count)
            VALUES ('Q0040', '字节', 3), ('Q0041', '阿里', 4)
            """
        )
        self._sqlite.commit()

    def cursor(self, dictionary: bool = False) -> _DictSQLiteCursor:
        return _DictSQLiteCursor(self._sqlite, dictionary=dictionary)

    def commit(self) -> None:
        self._sqlite.commit()

    def rollback(self) -> None:
        self._sqlite.rollback()

    def close(self) -> None:
        self._sqlite.close()


# =====================================================================
# 1. 真正单文档增量索引 + 删除索引 vec_idx 一致性 + 跨实例热感知
# =====================================================================


def test_incremental_upsert_only_embeds_new_document_and_supports_custom_collection(
    tmp_path,
):
    docs_dir = tmp_path / "docs"
    index_dir = tmp_path / "index"
    (docs_dir / "AI与Agent").mkdir(parents=True)
    (docs_dir / "后端与计算机基础").mkdir(parents=True)

    doc_a = docs_dir / "AI与Agent" / "rag.md"
    doc_a.write_text("# 混合RAG\n\n## RRF\n混合RAG通过向量检索与BM25融合。\n", encoding="utf-8")
    doc_b = docs_dir / "后端与计算机基础" / "mysql.md"
    doc_b.write_text("# MySQL\n\n## MVCC\nMySQL使用ReadView与索引实现MVCC。\n", encoding="utf-8")

    emb = _CountingEmbeddingClient()
    kb = LocalHybridKnowledgeBase(RAGConfig(docs_dir=docs_dir, index_dir=index_dir), embedding_client=emb)
    init_res = kb.build_index(force_rebuild=True)
    assert init_res["retrieval_mode"] == "hybrid"
    assert len(emb.calls) == 1
    initial_chunk_count = init_res["total_chunks"]

    # 新增第 3 篇文档到自定义新专题「系统设计」
    (docs_dir / "系统设计").mkdir(parents=True)
    doc_c = docs_dir / "系统设计" / "stability.md"
    doc_c.write_text(
        "# 高并发稳定性\n\n## 限流与熔断\n高并发服务通过令牌桶限流与熔断降级保护核心链路。\n",
        encoding="utf-8",
    )

    up_res = kb.upsert_document("系统设计", doc_c)
    assert up_res["mode"] == "incremental"
    assert up_res["chunks_added"] >= 1
    assert up_res["total_chunks"] == initial_chunk_count + up_res["chunks_added"]
    assert up_res["retrieval_mode"] == "hybrid"

    # 核心断言：本次增量更新仅调用 1 次 embed_texts，且仅包含 doc_c 的新分块，绝未重算 doc_a/doc_b
    assert len(emb.calls) == 2
    assert len(emb.calls[-1]) == up_res["chunks_added"]
    assert all("高并发" in txt for txt in emb.calls[-1])
    assert all("MySQL" not in txt and "混合RAG" not in txt for txt in emb.calls[-1])

    # 新建专题在 collections 中自动出现且带默认描述
    col_info = kb.list_collections()
    col_map = {c["kb_name"]: c for c in col_info["collections"]}
    assert "系统设计" in col_map
    assert col_map["系统设计"]["doc_count"] == 1
    assert "系统设计" in col_map["系统设计"]["description"]

    # 原地修改 doc_c 再次 upsert：旧块被替换、仅对新版 doc_c 调 Embedding、vec_idx 严格连续
    doc_c.write_text(
        "# 高并发稳定性v2\n\n## 限流\n高并发令牌桶限流。\n\n## 熔断\n依赖超时自动熔断。\n",
        encoding="utf-8",
    )
    up2 = kb.upsert_document("系统设计", doc_c)
    assert up2["mode"] == "incremental"
    assert len(emb.calls) == 3
    assert len(emb.calls[-1]) == up2["chunks_added"]

    with sqlite3.connect(kb.config.sqlite_path) as conn:
        vec_indices = [r[0] for r in conn.execute("SELECT vec_idx FROM kb_chunks ORDER BY vec_idx").fetchall()]
    matrix = np.load(kb.config.embeddings_path)
    assert vec_indices == list(range(up2["total_chunks"]))
    assert matrix.shape[0] == up2["total_chunks"]


def test_delete_document_reindexes_vec_idx_and_keeps_vector_alignment(tmp_path):
    docs_dir = tmp_path / "docs"
    index_dir = tmp_path / "index"
    (docs_dir / "AI与Agent").mkdir(parents=True)
    (docs_dir / "后端与计算机基础").mkdir(parents=True)
    (docs_dir / "系统设计").mkdir(parents=True)

    (docs_dir / "AI与Agent" / "rag.md").write_text("# 混合RAG\n\n向量检索与RRF。\n", encoding="utf-8")
    (docs_dir / "后端与计算机基础" / "mysql.md").write_text("# MySQL\n\nMVCC与索引。\n", encoding="utf-8")
    (docs_dir / "系统设计" / "rate.md").write_text("# 高并发\n\n限流与熔断机制。\n", encoding="utf-8")

    emb = _CountingEmbeddingClient()
    kb = LocalHybridKnowledgeBase(RAGConfig(docs_dir=docs_dir, index_dir=index_dir), embedding_client=emb)
    kb.build_index(force_rebuild=True)

    # 删除排在中间的文档（同时移除磁盘文件模拟完整删除流程）
    (docs_dir / "后端与计算机基础" / "mysql.md").unlink()
    del_res = kb.delete_document("后端与计算机基础/mysql.md")
    assert del_res["chunks_removed"] >= 1
    assert del_res["remaining_chunks"] >= 2

    with sqlite3.connect(kb.config.sqlite_path) as conn:
        rows = conn.execute(
            "SELECT vec_idx, file_path FROM kb_chunks ORDER BY vec_idx"
        ).fetchall()
    assert [r[0] for r in rows] == list(range(del_res["remaining_chunks"]))
    assert all(r[1] != "后端与计算机基础/mysql.md" for r in rows)

    matrix = np.load(kb.config.embeddings_path)
    assert matrix.shape[0] == del_res["remaining_chunks"]

    # 文档归零的专题应从 kb_collections 中清理
    col_names = {c["kb_name"] for c in kb.list_collections()["collections"]}
    assert "后端与计算机基础" not in col_names
    assert {"AI与Agent", "系统设计"} <= col_names

    # 用纯向量检索验证剩余每一行向量与对应文本严格对齐、无错位
    hit_rag = kb.search("向量检索", top_k=1, retrieval_mode="vector_only")
    assert hit_rag["hits"][0].file_path == "AI与Agent/rag.md"
    hit_rate = kb.search("高并发限流", top_k=1, retrieval_mode="vector_only")
    assert hit_rate["hits"][0].file_path == "系统设计/rate.md"


def test_cross_instance_hot_awareness_without_restart_or_full_rebuild(tmp_path):
    docs_dir = tmp_path / "docs"
    index_dir = tmp_path / "index"
    (docs_dir / "AI与Agent").mkdir(parents=True)
    (docs_dir / "AI与Agent" / "base.md").write_text("# 基础\n\n混合RAG基础。\n", encoding="utf-8")

    api_emb = _CountingEmbeddingClient()
    worker_emb = _CountingEmbeddingClient()
    cfg = RAGConfig(docs_dir=docs_dir, index_dir=index_dir)

    api_kb = LocalHybridKnowledgeBase(cfg, embedding_client=api_emb)
    worker_kb = LocalHybridKnowledgeBase(cfg, embedding_client=worker_emb)

    api_kb.build_index(force_rebuild=True)
    # Worker 进程启动并先执行一次检索
    before = worker_kb.search("热更新跨进程", top_k=3, retrieval_mode="bm25_only")
    assert before["hits"] == []
    assert len(worker_emb.calls) == 0

    # API 进程新增新专题文档并增量建索引
    (docs_dir / "运维专题").mkdir(parents=True)
    hot_doc = docs_dir / "运维专题" / "hot_reload.md"
    hot_doc.write_text("# 热更新机制\n\n## 跨进程实时可见\nAPI 增量索引后 Worker 无需重启实时可见。\n", encoding="utf-8")
    api_kb.upsert_document("运维专题", hot_doc)

    # Worker 进程不重启直接检索：立刻命中，且仅对 query 做 1 次 embedding（绝未触发全量重建）
    after = worker_kb.search("热更新跨进程实时可见", top_k=3, retrieval_mode="hybrid")
    assert after["hits"]
    assert after["hits"][0].file_path == "运维专题/hot_reload.md"
    assert len(worker_emb.calls) == 1
    assert worker_emb.calls[0] == ["热更新跨进程实时可见"]
    assert any(c["kb_name"] == "运维专题" for c in worker_kb.list_collections()["collections"])

    # API 进程删除后，Worker 立即感知消失
    hot_doc.unlink()
    api_kb.delete_document("运维专题/hot_reload.md")
    after_del = worker_kb.search("热更新跨进程实时可见", top_k=3, retrieval_mode="bm25_only")
    assert after_del["hits"] == []


# =====================================================================
# 2. 知识库管理服务：多格式解析、清洗、防路径穿越、MySQL 联动与语义刷新
# =====================================================================


def test_admin_mysql_config_ignores_readonly_agent_env(monkeypatch):
    monkeypatch.setenv("MYSQL_USER", "admin_writer")
    monkeypatch.setenv("MYSQL_PASSWORD", "admin_secret")
    monkeypatch.setenv("MYSQL_DATABASE", "deepsearch_business")
    monkeypatch.setenv("AGENT_MYSQL_USER", "deepsearch_ro")
    monkeypatch.setenv("AGENT_MYSQL_PASSWORD", "ro_pass")

    cfg = get_admin_mysql_config()
    assert cfg["user"] == "admin_writer"
    assert cfg["password"] == "admin_secret"
    assert cfg["database"] == "deepsearch_business"


def test_knowledge_admin_ingest_md_pdf_docx_text_link_and_delete(tmp_path, monkeypatch):
    docs_dir = tmp_path / "docs"
    index_dir = tmp_path / "index"
    semantics_path = tmp_path / "schema_semantics.yaml"
    docs_dir.mkdir(parents=True)

    emb = _CountingEmbeddingClient()
    kb = LocalHybridKnowledgeBase(RAGConfig(docs_dir=docs_dir, index_dir=index_dir), embedding_client=emb)
    db_conn = _FakeBusinessDBConnection()

    # 1) 上传含脏标题、base64 图片与本地绝对路径的 Markdown，并关联未整理题 Q0040
    dirty_md = (
        "# **reids高频核心**\n\n"
        "![图](data:image/png;base64,iVBORw0KGgoAAAANSUhEUg==)\n"
        "![本地](file:///Users/alice/secret.png)\n\n"
        "## Redis 持久化\nRDB 与 AOF 混合持久化机制。\n"
    ).encode("utf-8")

    md_res = ingest_kb_file(
        "reids_note.md",
        dirty_md,
        "后端与计算机基础",
        sub_category="Redis",
        linked_question_codes=[" q0040 ", "Q9999"],
        kb=kb,
        conn=db_conn,
        semantics_path=semantics_path,
    )
    assert md_res["status"] == "ok"
    assert md_res["document"]["title"] == "Redis高频核心"
    assert md_res["document"]["kb_name"] == "后端与计算机基础"
    assert md_res["document"]["chunk_count"] >= 1
    assert md_res["linked_questions_updated"] == ["Q0040"]

    saved_md_text = (docs_dir / md_res["document"]["file_path"]).read_text(encoding="utf-8")
    assert "data:image/" not in saved_md_text
    assert "file:///Users/" not in saved_md_text

    # 核验 schema_semantics.yaml 已自动刷新并体现新增笔记与已整理题数
    sem_data = yaml.safe_load(semantics_path.read_text(encoding="utf-8"))
    assert sem_data["tables"]["notes"]["row_count"] == 1
    assert "已整理笔记回答 1 题" in sem_data["description"]

    # 2) 上传 PDF（mock pypdf.PdfReader）转规范 Markdown 并走增量索引
    class FakePdfReader:
        def __init__(self, _stream) -> None:
            self.pages = [
                SimpleNamespace(extract_text=lambda: "第一页：高并发限流算法详解。"),
                SimpleNamespace(extract_text=lambda: "第二页：令牌桶与漏桶对比。"),
            ]

    monkeypatch.setattr(knowledge_admin_service, "pypdf", SimpleNamespace(PdfReader=FakePdfReader))
    pdf_res = ingest_kb_file(
        "rate_limit.pdf",
        b"%PDF-1.4 fake",
        "系统设计",
        title="高并发限流专题",
        kb=kb,
        conn=db_conn,
        semantics_path=semantics_path,
    )
    assert pdf_res["index_update"]["mode"] == "incremental"
    assert pdf_res["document"]["file_path"].endswith(".md")
    pdf_md = (docs_dir / pdf_res["document"]["file_path"]).read_text(encoding="utf-8")
    assert "## 第 1 页" in pdf_md and "令牌桶" in pdf_md

    # 3) 上传真实 Word (.docx) 转规范 Markdown
    doc_buf = io.BytesIO()
    word = docx.Document()
    word.add_heading("向量检索实践", level=1)
    word.add_heading("RRF 融合策略", level=2)
    word.add_paragraph("混合RAG使用倒数排名融合提升召回率。")
    word.save(doc_buf)

    docx_res = ingest_kb_file(
        "rag_practice.docx",
        doc_buf.getvalue(),
        "AI与Agent",
        kb=kb,
        conn=db_conn,
        semantics_path=semantics_path,
    )
    assert docx_res["index_update"]["mode"] == "incremental"
    assert docx_res["document"]["title"] == "向量检索实践"

    # 4) AI 回答一键沉淀（ingest_kb_text）并关联题号 Q0041
    text_res = ingest_kb_text(
        kb_name="AI与Agent",
        title="RAG 混合检索总结",
        content="## 核心结论\n混合RAG结合 BM25 与向量检索，通过 RRF 融合排序。",
        linked_question_codes=["Q0041"],
        kb=kb,
        conn=db_conn,
        semantics_path=semantics_path,
    )
    assert text_res["index_update"]["mode"] == "incremental"
    assert text_res["linked_questions_updated"] == ["Q0041"]
    note_id_text = text_res["document"]["note_id"]

    # 5) 列表查询（集合与文档过滤）
    cols = list_kb_collections(kb=kb)
    assert cols["retrieval_mode"] == "hybrid"
    assert len(cols["collections"]) == 3

    docs_all = list_kb_documents(kb=kb, conn=db_conn)
    assert docs_all["total"] == 4
    assert all(item["chunk_count"] >= 1 for item in docs_all["items"])

    docs_filtered = list_kb_documents(kb_name="AI与Agent", q="混合检索", kb=kb, conn=db_conn)
    assert docs_filtered["total"] == 1
    assert docs_filtered["items"][0]["note_id"] == note_id_text

    # 6) 删除文档：删磁盘文件、删 notes 行、重算关联题 has_note_answer=0、增量删索引、刷新语义层
    del_res = delete_kb_document(
        note_id_text, kb=kb, conn=db_conn, semantics_path=semantics_path
    )
    assert del_res["status"] == "deleted"
    assert del_res["note_id"] == note_id_text
    assert del_res["chunks_removed"] >= 1
    assert not (docs_dir / del_res["file_path"]).exists()

    cur = db_conn.cursor(dictionary=True)
    cur.execute("SELECT has_note_answer, note_id FROM knowledge_questions WHERE question_code = %s", ("Q0041",))
    q41 = cur.fetchone()
    assert q41["has_note_answer"] == 0
    assert q41["note_id"] is None

    # 删除不存在的 note_id 返回 404 语义异常
    with pytest.raises(KnowledgeDocumentNotFoundError):
        delete_kb_document(999999, kb=kb, conn=db_conn, semantics_path=semantics_path)

    # 7) 路径穿越与非法后缀校验
    with pytest.raises(KnowledgeAdminError, match="非法路径"):
        ingest_kb_file("../escape.md", b"# x", "AI与Agent", kb=kb, conn=db_conn)
    with pytest.raises(KnowledgeAdminError, match="非法路径"):
        ingest_kb_text("../evil", "标题", "内容", kb=kb, conn=db_conn)
    with pytest.raises(KnowledgeAdminError, match="不支持的文件格式"):
        ingest_kb_file("malware.exe", b"MZ", "AI与Agent", kb=kb, conn=db_conn)
