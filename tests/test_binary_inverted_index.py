"""持久化二进制倒排 + IVF-Flat 检索引擎专项测试。"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Plus

from app.rag.binary_index import (
    build_and_save_binary_index,
    read_binary_index_header,
    search_binary_index,
)
from app.rag.config import RAGConfig
from app.rag.store import LocalHybridKnowledgeBase
from app.rag.tokenizer import tokenize_for_bm25


class _DeterministicEmbeddingClient:
    """确定性本地向量桩（无外部网络依赖，按主题维度投影并归一化）。"""

    is_configured = True

    def __init__(self, dim: int = 16) -> None:
        self.dim = dim
        self.calls: list[list[str]] = []

    def embed_texts(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        self.calls.append(list(texts))
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            v = np.full(self.dim, 0.05, dtype=np.float32)
            if any(k in text for k in ("Redis", "缓存", "穿透", "雪崩")):
                v[0] += 1.0
            if any(k in text for k in ("MySQL", "MVCC", "Undo", "事务")):
                v[1] += 1.0
            if any(k in text for k in ("RAG", "BM25", "RRF", "向量")):
                v[2] += 1.0
            if any(k in text for k in ("Agent", "Harness", "工具", "编排")):
                v[3] += 1.0
            norm = float(np.linalg.norm(v))
            out[i] = v / norm if norm > 0 else v
        return out


def test_binary_bm25_exact_equivalence_and_maxscore_branch(tmp_path):
    """验证 SoA 稠密与 MaxScore 稀疏剪枝分支均与 rank_bm25.BM25Plus 严格等价。"""
    docs = [
        ("AI与Agent", "doc0.md", "Agent 使用 BM25 与 RRF 做混合检索，结合工具编排提升召回"),
        ("AI与Agent", "doc1.md", "Prompt Cache 前缀复用能大幅降低大模型推理成本与首字延迟"),
        ("AI与Agent", "doc2.md", "BM25 BM25 词频饱和度与长度归一化公式详解，RRF 融合排名"),
        ("后端与计算机基础", "doc3.md", "MySQL InnoDB 通过 Undo Log 与 ReadView 实现 MVCC 可重复读"),
        ("后端与计算机基础", "doc4.md", "Redis 分布式锁、缓存穿透布隆过滤器与持久化 RDB AOF 机制"),
        ("后端与计算机基础", "doc5.md", "Redis 主从复制与哨兵高可用架构解析，防止缓存雪崩"),
    ]
    rows = []
    for idx, (kb_name, fp, content) in enumerate(docs):
        rows.append(
            {
                "id": idx + 100,
                "vec_idx": idx,
                "kb_name": kb_name,
                "doc_title": fp,
                "file_path": f"{kb_name}/{fp}",
                "section_path": "正文",
                "content": content,
                "tokens": tokenize_for_bm25(content),
            }
        )

    idx_path = tmp_path / "kb_inverted.idx"
    build_and_save_binary_index(
        idx_path,
        rows=rows,
        embeddings_matrix=None,
        index_version=1,
        schema_version=2,
    )

    queries = [
        ("", "BM25 RRF 混合检索"),
        ("AI与Agent", "BM25 RRF"),
        ("后端与计算机基础", "Redis 缓存 穿透 雪崩"),
        ("", "BM25 BM25 词频 归一化"),
        ("", "完全不存在的词汇xyz"),
    ]

    for scope, q in queries:
        scoped_rows = [r for r in rows if not scope or r["kb_name"] == scope]
        corpus_tokens = [r["tokens"] for r in scoped_rows]
        q_tokens = tokenize_for_bm25(q)
        q_set = set(q_tokens)
        bm25 = BM25Plus(corpus_tokens)
        scores = bm25.get_scores(q_tokens)
        expected_ids = [
            scoped_rows[i]["id"]
            for i in sorted(
                [
                    i
                    for i, s in enumerate(scores)
                    if float(s) > 0.0 and (q_set & set(corpus_tokens[i]))
                ],
                key=lambda i: float(scores[i]),
                reverse=True,
            )[:5]
        ]

        # 1) 稠密 SoA 分支
        res_dense = search_binary_index(
            idx_path,
            query=q,
            kb_name=scope or "全部",
            top_k=5,
            requested_mode="bm25_only",
            sparse_threshold=1000,
        )
        assert res_dense is not None
        assert [h.chunk_id for h in res_dense["hits"]] == expected_ids

        # 2) 强制触发 MaxScore 稀疏剪枝分支（sparse_threshold=1）
        res_sparse = search_binary_index(
            idx_path,
            query=q,
            kb_name=scope or "全部",
            top_k=5,
            requested_mode="bm25_only",
            sparse_threshold=1,
        )
        assert res_sparse is not None
        assert [h.chunk_id for h in res_sparse["hits"]] == expected_ids


def test_binary_ivf_clustered_vector_and_hybrid_search(tmp_path):
    """验证 N > 64 时构建多簇 IVF-Flat 索引的高召回与 vector_only / hybrid 正确性。"""
    rng = np.random.default_rng(42)
    num_docs = 240
    dim = 32
    raw = rng.standard_normal((num_docs, dim)).astype(np.float32)
    # 构造 10 个明显聚簇，并确保 target_idx=77 指向特定专题
    centers = rng.standard_normal((10, dim)).astype(np.float32)
    for i in range(num_docs):
        raw[i] = centers[i % 10] + 0.15 * raw[i]
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    vecs = (raw / norms).astype(np.float32)

    rows = []
    for i in range(num_docs):
        kb_name = "AI与Agent" if i < 120 else "后端与计算机基础"
        text = (
            f"第{i}条记录：分布式事务 TCC 与 Saga 补偿机制"
            if i == 77
            else f"第{i}条普通技术笔记内容片段"
        )
        rows.append(
            {
                "id": i + 1,
                "vec_idx": i,
                "kb_name": kb_name,
                "doc_title": f"doc_{i}",
                "file_path": f"{kb_name}/doc_{i}.md",
                "section_path": "章节",
                "content": text,
                "tokens": tokenize_for_bm25(text),
            }
        )

    idx_path = tmp_path / "kb_inverted.idx"
    stats = build_and_save_binary_index(
        idx_path,
        rows=rows,
        embeddings_matrix=vecs,
        index_version=3,
        schema_version=2,
    )
    assert stats["has_vectors"] is True
    assert stats["num_docs"] == num_docs

    # 查询向量逼近第 77 号向量
    q_vec = vecs[77] + 0.05 * rng.standard_normal(dim).astype(np.float32)
    q_vec = (q_vec / np.linalg.norm(q_vec)).astype(np.float32)

    res_vec = search_binary_index(
        idx_path,
        query="分布式事务",
        kb_name="全部",
        top_k=5,
        requested_mode="vector_only",
        embed_query_fn=lambda _q: q_vec,
    )
    assert res_vec is not None
    assert res_vec["retrieval_mode"] == "vector_only"
    assert res_vec["hits"][0].chunk_id == 78  # id = 77 + 1

    res_hyb = search_binary_index(
        idx_path,
        query="分布式事务 TCC",
        kb_name="AI与Agent",
        top_k=5,
        requested_mode="hybrid",
        embed_query_fn=lambda _q: q_vec,
    )
    assert res_hyb is not None
    assert res_hyb["retrieval_mode"] == "hybrid"
    assert res_hyb["hits"][0].chunk_id == 78
    assert res_hyb["hits"][0].bm25_rank == 1
    assert res_hyb["hits"][0].vector_rank == 1


def test_non_contiguous_vec_idx_after_incremental_upsert_and_offline_recovery(tmp_path):
    """验证中间文档更新造成非连续 kb_name 分区（is_contig=0）及二进制文件损坏时的无损离线自愈。"""
    docs_dir = tmp_path / "docs"
    index_dir = tmp_path / "index"
    (docs_dir / "AI与Agent").mkdir(parents=True)
    (docs_dir / "后端与计算机基础").mkdir(parents=True)

    doc_ai = docs_dir / "AI与Agent" / "rag.md"
    doc_be = docs_dir / "后端与计算机基础" / "mysql.md"
    doc_ai.write_text("# RAG\n\n## BM25\nRAG 使用 BM25 与向量检索。", encoding="utf-8")
    doc_be.write_text("# MySQL\n\n## MVCC\nMySQL 使用 Undo 实现 MVCC。", encoding="utf-8")

    emb = _DeterministicEmbeddingClient()
    kb = LocalHybridKnowledgeBase(
        RAGConfig(docs_dir=docs_dir, index_dir=index_dir),
        embedding_client=emb,
    )
    kb.build_index(force_rebuild=True)
    assert len(emb.calls) == 1

    # 原地更新第一篇（AI与Agent），使其 vec_idx 排到后端与计算机基础之后，随后再插一篇 AI 文档使其不连续
    doc_ai2 = docs_dir / "AI与Agent" / "agent.md"
    doc_ai2.write_text("# Agent\n\n## Harness\nAgent 使用 Harness 控制工具调用。", encoding="utf-8")
    kb.upsert_document("AI与Agent", doc_ai2)
    doc_ai.write_text("# RAG v2\n\n## RRF\nRAG 通过 RRF 融合排序。", encoding="utf-8")
    kb.upsert_document("AI与Agent", doc_ai)

    calls_before_search = len(emb.calls)
    # 故意破坏 kb_inverted.idx 模拟文件丢失/损坏
    kb.config.inverted_index_path.write_bytes(b"CORRUPTED")
    assert read_binary_index_header(kb.config.inverted_index_path) is None

    # search 应离线从 SQLite + embeddings.npy 自动重建二进制索引，且除 query 外绝不重新 embed 文档
    res = kb.search("RRF 融合排序", kb_name="AI与Agent", top_k=3, retrieval_mode="hybrid")
    assert res["hits"]
    assert res["hits"][0].file_path == "AI与Agent/rag.md"
    assert len(emb.calls) == calls_before_search + 1
    assert emb.calls[-1] == ["RRF 融合排序"]
    assert read_binary_index_header(kb.config.inverted_index_path) is not None


def test_empty_index_and_missing_vector_client_behavior(tmp_path):
    """验证空文档库与无向量客户端时 vector_unavailable 的边界行为。"""
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir(parents=True)
    kb = LocalHybridKnowledgeBase(RAGConfig(docs_dir=docs_dir, index_dir=tmp_path / "index"))
    stats = kb.build_index(force_rebuild=True)
    assert stats["total_chunks"] == 0
    assert kb.config.inverted_index_path.exists()

    res_empty = kb.search("任意查询", top_k=5)
    assert res_empty["hits"] == []
    assert res_empty["total_candidates"] == 0

    (docs_dir / "AI与Agent").mkdir(parents=True)
    (docs_dir / "AI与Agent" / "a.md").write_text("# 标题\n\n纯 BM25 文档。", encoding="utf-8")
    kb.build_index(force_rebuild=True)
    res_unavail = kb.search("BM25", retrieval_mode="vector_only", top_k=3)
    assert res_unavail["retrieval_mode"] == "vector_unavailable"
    assert res_unavail["hits"] == []


def test_zero_cache_bm25_speedup_regression(tmp_path):
    """验证零缓存条件下，二进制倒排检索相比 BM25Plus 全表扫描具备显著数量级加速。"""
    base_doc = (
        "Redis 缓存穿透 缓存击穿 缓存雪崩 布隆过滤器 互斥锁 逻辑过期 "
        "MySQL InnoDB MVCC Undo Log ReadView 事务隔离级别 间隙锁 临键锁 "
        "B+树 聚簇索引 覆盖索引 回表 最左前缀原则 WAL Redo Log 刷盘 "
        "消息队列 顺序消费 幂等性 死信队列 分布式事务 TCC 补偿 "
    ) * 5
    base_tokens = tokenize_for_bm25(base_doc)
    num_docs = 1000
    rows = [
        {
            "id": i + 1,
            "vec_idx": i,
            "kb_name": "后端与计算机基础",
            "doc_title": f"doc_{i}",
            "file_path": f"后端与计算机基础/doc_{i}.md",
            "section_path": "核心原理",
            "content": f"文档 {i}：{base_doc[:200]}",
            "tokens": base_tokens,
        }
        for i in range(num_docs)
    ]
    # 插入一条精确高相关命中
    target_tokens = tokenize_for_bm25("布隆过滤器 互斥锁 逻辑过期 热点Key 缓存击穿 专项解决方案")
    rows[321]["tokens"] = target_tokens
    rows[321]["content"] = "布隆过滤器与互斥锁解决缓存击穿与热点Key问题。"

    idx_path = tmp_path / "perf.idx"
    build_and_save_binary_index(
        idx_path,
        rows=rows,
        embeddings_matrix=None,
        index_version=1,
        schema_version=2,
    )

    q = "布隆过滤器 互斥锁 缓存击穿 专项解决方案"
    q_tokens = tokenize_for_bm25(q)

    # 基准：每次现场构建 BM25Plus（与原 store.py 等价，尚不含 SQLite+json.loads 开销）
    corpus_tokens = [r["tokens"] for r in rows]
    t0 = time.perf_counter()
    for _ in range(10):
        bm25 = BM25Plus(corpus_tokens)
        scores = bm25.get_scores(q_tokens)
        _ = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)[:5]
    baseline_ms = (time.perf_counter() - t0) * 1000.0 / 10.0

    # 新引擎：每次独立 open/pread/close（零缓存）
    t1 = time.perf_counter()
    for _ in range(50):
        res = search_binary_index(
            idx_path,
            query=q,
            kb_name="后端与计算机基础",
            top_k=5,
            requested_mode="bm25_only",
        )
        assert res is not None and res["hits"][0].chunk_id == 322
    new_ms = (time.perf_counter() - t1) * 1000.0 / 50.0

    speedup = baseline_ms / max(new_ms, 1e-6)
    assert speedup >= 30.0, f"预期零缓存加速 >= 30x，实际 {speedup:.1f}x ({baseline_ms:.2f}ms -> {new_ms:.3f}ms)"
    assert math.isfinite(speedup)
