import numpy as np

from app.rag.chunker import split_markdown_document
from app.rag.config import RAGConfig
from app.rag.store import LocalHybridKnowledgeBase


class FakeEmbeddingClient:
    """模拟 OpenAI 兼容 Embedding 客户端，用于离线验证混合检索与 RRF 融合。"""

    is_configured = True

    def embed_texts(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        vectors = []
        for text in texts:
            v = np.array([0.05, 0.05, 0.05], dtype=np.float32)
            if any(k in text for k in ["语义召回", "混合检索", "向量", "RRF"]):
                v[0] = 1.0
            if any(k in text for k in ["事务", "MVCC", "隔离级别", "Undo"]):
                v[1] = 1.0
            if any(k in text for k in ["Cache", "缓存", "前缀"]):
                v[2] = 1.0
            v = v / np.linalg.norm(v)
            vectors.append(v)
        return np.asarray(vectors, dtype=np.float32)


def test_split_markdown_ignores_code_fence_hashes():
    doc = """# 主标题

## 第一节 原理
```python
# 这不是 Markdown 标题
def foo():
    return 1
```
这里讲解原理。

### 1.1 细节
细节说明。
"""
    chunks = split_markdown_document(
        doc,
        kb_name="AI与Agent",
        doc_title="主标题",
        file_path="AI与Agent/demo.md",
    )
    sections = [c.section_path for c in chunks]
    assert any("第一节 原理" in s for s in sections)
    assert any("第一节 原理 > 1.1 细节" in s for s in sections)
    assert not any("这不是 Markdown 标题" in s for s in sections)


def test_local_hybrid_kb_bm25_fallback_and_filter(tmp_path):
    docs_dir = tmp_path / "docs"
    ai_dir = docs_dir / "AI与Agent"
    be_dir = docs_dir / "后端与计算机基础"
    ai_dir.mkdir(parents=True)
    be_dir.mkdir(parents=True)

    (ai_dir / "rag.md").write_text(
        "# RAG笔记\n\n## 混合检索\n混合检索结合 BM25 关键词与向量相似度，通过 RRF 倒数排名融合。\n",
        encoding="utf-8",
    )
    (be_dir / "mysql.md").write_text(
        "# MySQL笔记\n\n## MVCC原理\nInnoDB 通过 Undo Log 版本链和 ReadView 实现可重复读隔离级别。\n",
        encoding="utf-8",
    )

    kb = LocalHybridKnowledgeBase(
        RAGConfig(docs_dir=docs_dir, index_dir=tmp_path / "index")
    )
    stats = kb.build_index(force_rebuild=True)
    assert stats["retrieval_mode"] == "bm25_only"
    assert stats["total_docs"] == 2

    res_ai = kb.search("RRF 混合检索", kb_name="AI与Agent", top_k=3)
    assert res_ai["retrieval_mode"] == "bm25_only"
    assert res_ai["hits"]
    assert res_ai["hits"][0].kb_name == "AI与Agent"
    assert "混合检索" in res_ai["hits"][0].section_path

    res_be = kb.search("Undo Log ReadView", kb_name="后端与计算机基础", top_k=3)
    assert res_be["hits"]
    assert res_be["hits"][0].kb_name == "后端与计算机基础"


def test_local_hybrid_kb_with_mock_embeddings_and_rebuild(tmp_path):
    docs_dir = tmp_path / "docs"
    ai_dir = docs_dir / "AI与Agent"
    ai_dir.mkdir(parents=True)
    (ai_dir / "rag.md").write_text(
        "# RAG\n\n## 召回策略\n使用 BM25 与向量语义召回做 RRF 融合。\n",
        encoding="utf-8",
    )
    (ai_dir / "cache.md").write_text(
        "# Prompt Cache\n\n## 前缀复用\n保持 System Prompt 静态在前以提高缓存命中率。\n",
        encoding="utf-8",
    )

    kb = LocalHybridKnowledgeBase(
        RAGConfig(docs_dir=docs_dir, index_dir=tmp_path / "index"),
        embedding_client=FakeEmbeddingClient(),
    )
    stats = kb.build_index(force_rebuild=True)
    assert stats["retrieval_mode"] == "hybrid"

    # 强制二次重建以验证 vec_idx 与 AUTOINCREMENT id 脱离后仍可对齐检索
    stats2 = kb.build_index(force_rebuild=True)
    assert stats2["retrieval_mode"] == "hybrid"

    res = kb.search("语义召回和混合检索", kb_name="全部", top_k=2)
    assert res["retrieval_mode"] == "hybrid"
    assert res["hits"][0].file_path == "AI与Agent/rag.md"
    assert res["hits"][0].vector_rank == 1


def test_knowledge_base_tools_output_citations(monkeypatch, tmp_path):
    from app.tools import knowledge_base_tools

    docs_dir = tmp_path / "docs"
    ai_dir = docs_dir / "AI与Agent"
    ai_dir.mkdir(parents=True)
    (ai_dir / "agent.md").write_text(
        "# Agent架构\n\n## Harness职责\nHarness 负责步数预算控制、权限校验与重试熔断。\n",
        encoding="utf-8",
    )

    kb = LocalHybridKnowledgeBase(
        RAGConfig(docs_dir=docs_dir, index_dir=tmp_path / "index")
    )
    monkeypatch.setattr(knowledge_base_tools, "get_knowledge_base", lambda: kb)
    monkeypatch.setattr(
        knowledge_base_tools.monitor, "report_tool", lambda **_kwargs: None
    )

    list_out = knowledge_base_tools.list_knowledge_bases.invoke({})
    assert "AI与Agent" in list_out

    search_out = knowledge_base_tools.search_knowledge_base.invoke(
        {"kb_name": "AI与Agent", "query": "Harness 职责 熔断", "top_k": 3}
    )
    assert "来源: AI与Agent/agent.md" in search_out
    assert "Harness职责" in search_out
