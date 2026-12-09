import json
from types import SimpleNamespace

import numpy as np
import pytest

from app.agent import llm as llm_module
from app.agent.subagents.database_query_agent import build_database_query_agent
from app.governance.quality_gate import (
    extract_clean_note_title,
    validate_knowledge_dataset,
)
from app.governance.schema_semantics import (
    DEFAULT_SEMANTICS_PATH,
    render_schema_semantics_text,
)
from app.rag.config import RAGConfig, normalize_retrieval_mode
from app.rag.store import LocalHybridKnowledgeBase
from app.tools import db_tools
from scripts.sync_knowledge_data import (
    CompanyStatRecord,
    NoteRecord,
    QuestionRecord,
    run_sync,
)


class _AblationEmbeddingClient:
    """让 BM25 与向量语义产生可控差异，用于精确验证三种检索消融模式。"""

    is_configured = True

    def embed_texts(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        vectors = []
        for text in texts:
            v = np.array([0.05, 0.05], dtype=np.float32)
            # 模拟“语义相近但无字面重叠”：词表 A 与 词表 B 在向量空间重合
            if any(k in text for k in ["前缀复用", "上下文缓存", "省钱降本"]):
                v[0] = 1.0
            if any(k in text for k in ["分布式锁", "Redlock"]):
                v[1] = 1.0
            v = v / np.linalg.norm(v)
            vectors.append(v)
        return np.asarray(vectors, dtype=np.float32)


def test_extract_clean_note_title_handles_all_dirty_patterns():
    # 1. 代码块内的 # 不得被误抽成一级标题
    code_doc = "1.面试官问：什么是 Agent？\n```python\n# 用户最终目标\nprint(1)\n```\n"
    title, repairs = extract_clean_note_title(code_doc, "Agent面试题")
    assert title == "Agent面试题"
    assert repairs and repairs[0]["before"] == "用户最终目标"

    # 2. 残留 ** 标记被剥离
    bold_doc = "# **MySQL 索引核心面试题（20 题）**\n正文\n"
    title2, repairs2 = extract_clean_note_title(bold_doc, "索引常见面试题")
    assert title2 == "MySQL 索引核心面试题（20 题）"
    assert "**" not in title2
    assert repairs2

    # 3. 章节编号型 H1 优先采用文首独立粗体总标题
    sec_doc = "**MySQL 锁机制面试核心问答（共 32 题）**\n\n# **一、MySQL 锁的基础概念（6 题）**\n"
    title3, _ = extract_clean_note_title(sec_doc, "锁")
    assert title3 == "MySQL 锁机制面试核心问答（共 32 题）"

    # 4. 章节编号型 H1 且无文首总标题时，回退并规范化文件名
    sec_doc_2 = "[图片略]\n# **一、整体分析：覆盖哪些部分？**\n正文\n"
    title4, _ = extract_clean_note_title(sec_doc_2, "mysql知识体系")
    assert title4 == "MySQL 知识体系"

    # 5. 明显拼写纠错 reids -> Redis
    typo_doc = "## Redis 为什么快\n内存访问。\n"
    title5, repairs5 = extract_clean_note_title(typo_doc, "reids高频")
    assert title5 == "Redis高频"
    assert repairs5


def test_quality_gate_blocks_reconciliation_mismatch_and_dirty_title(tmp_path):
    notes = [
        NoteRecord(
            note_id=1,
            title="**脏标题**",
            kb_name="AI与Agent",
            sub_category="高频核心回答",
            source_type="高频核心回答",
            file_path="AI与Agent/a.md",
            word_count=100,
            line_count=10,
            question_heading_count=1,
            updated_at="2026-11-30",
            answered_codes=("Q0001",),
        )
    ]
    questions = [
        QuestionRecord(
            question_code="Q0001",
            question_type="技术问题",
            category="Agent架构",
            title="测试题",
            frequency=5,
            big_tech_hits=10,  # 故意与 company_stats 合计 3 不一致
            has_note_answer=1,
            note_id=1,
            source_period="2026-08~2026-11",
        )
    ]
    stats = [CompanyStatRecord(question_code="Q0001", company="字节", hit_count=3)]

    report = validate_knowledge_dataset(notes, questions, stats)
    assert report.passed is False
    failed_names = {c.name for c in report.checks if not c.passed and c.severity == "error"}
    assert "notes_title_cleanliness" in failed_names
    assert "big_tech_hits_reconciliation" in failed_names

    out_path = tmp_path / "dq.json"
    report.save(out_path)
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["passed"] is False


def test_sync_generates_quality_report_and_schema_semantics(tmp_path):
    source_dir = tmp_path / "vault"
    (source_dir / "AI与Agent面试" / "01_面经统计").mkdir(parents=True)
    (source_dir / "AI与Agent面试" / "02_高频核心回答").mkdir(parents=True)
    (source_dir / "小林面试题" / "Redis").mkdir(parents=True)

    (source_dir / "小林面试题" / "Redis" / "reids高频.md").write_text(
        "## Redis 为什么快\n内存与单线程事件循环。\n", encoding="utf-8"
    )
    (source_dir / "AI与Agent面试" / "02_高频核心回答" / "01_高频.md").write_text(
        "# **Agent高频**\n\n### Q01（10次）为什么选 Workflow？\n内容。\n",
        encoding="utf-8",
    )
    (source_dir / "AI与Agent面试" / "01_面经统计" / "Agent技术问题统计_2026年08-11月.md").write_text(
        "## Agent架构\n| Q0001 | 为什么选 Workflow？ | **10** | ★字节×4、★阿里×2 | [S01] |\n",
        encoding="utf-8",
    )
    (source_dir / "AI与Agent面试" / "01_面经统计" / "Agent手撕题统计_2026年08-11月.md").write_text(
        "## 算法\n| H001 | LRU 缓存 | **4** | ★字节×2 | [S02] |\n",
        encoding="utf-8",
    )

    dq_path = tmp_path / "dq_report.json"
    sem_path = tmp_path / "schema_semantics.yaml"
    run_sync(
        source_dir,
        tmp_path / "kb",
        tmp_path / "mysql.sql",
        quality_report_path=dq_path,
        semantics_output_path=sem_path,
    )

    dq = json.loads(dq_path.read_text(encoding="utf-8"))
    assert dq["passed"] is True
    assert dq["summary"]["repairs_applied"] == 2  # **Agent高频** & reids高频

    rendered = render_schema_semantics_text(path=sem_path)
    assert "字节跳动" in rendered
    assert "dual_company_unanswered_top" in rendered
    assert "notes" in rendered


def test_get_schema_semantics_tool_and_ablation_flag(monkeypatch):
    monkeypatch.setattr(db_tools.monitor, "report_tool", lambda **_kwargs: None)
    monkeypatch.setattr(db_tools.monitor, "report_tool_result", lambda *_a, **_kw: None)

    monkeypatch.setenv("ENABLE_DB_SEMANTICS", "true")
    assert DEFAULT_SEMANTICS_PATH.exists()
    out_on = db_tools.get_schema_semantics.invoke({})
    assert "deepsearch_business" in out_on
    assert "字节跳动" in out_on

    agent_on = build_database_query_agent(enable_db_semantics=True)
    tool_names_on = [t.name for t in agent_on["tools"]]
    assert "get_schema_semantics" in tool_names_on
    assert "语义层增强模式已开启" in agent_on["system_prompt"]

    monkeypatch.setenv("ENABLE_DB_SEMANTICS", "false")
    out_off = db_tools.get_schema_semantics.invoke({})
    assert "ENABLE_DB_SEMANTICS=false" in out_off

    agent_off = build_database_query_agent(enable_db_semantics=False)
    tool_names_off = [t.name for t in agent_off["tools"]]
    assert "get_schema_semantics" not in tool_names_off
    assert "语义层增强模式已开启" not in agent_off["system_prompt"]


def test_rag_retrieval_mode_ablation_switch(tmp_path, monkeypatch):
    docs_dir = tmp_path / "docs"
    ai_dir = docs_dir / "AI与Agent"
    ai_dir.mkdir(parents=True)
    (ai_dir / "cache.md").write_text(
        "# Prompt Cache\n\n## 前缀复用\n保持系统提示词静态可提升上下文缓存命中率。\n",
        encoding="utf-8",
    )
    (ai_dir / "lock.md").write_text(
        "# Redis\n\n## 分布式锁\n使用 SET NX PX 与 Redlock 实现分布式锁。\n",
        encoding="utf-8",
    )

    kb = LocalHybridKnowledgeBase(
        RAGConfig(docs_dir=docs_dir, index_dir=tmp_path / "index"),
        embedding_client=_AblationEmbeddingClient(),
    )
    stats = kb.build_index(force_rebuild=True)
    assert stats["retrieval_mode"] == "hybrid"

    # 纯语义查询（无字面重合词）：bm25_only 无命中，vector_only 与 hybrid 均能召回 cache.md
    monkeypatch.setenv("RAG_RETRIEVAL_MODE", "bm25_only")
    res_bm25 = kb.search("省钱降本", top_k=2)
    assert res_bm25["retrieval_mode"] == "bm25_only"
    assert res_bm25["hits"] == []

    monkeypatch.setenv("RAG_RETRIEVAL_MODE", "vector_only")
    res_vec = kb.search("省钱降本", top_k=2)
    assert res_vec["retrieval_mode"] == "vector_only"
    assert res_vec["hits"]
    assert res_vec["hits"][0].file_path == "AI与Agent/cache.md"
    assert res_vec["hits"][0].bm25_rank is None
    assert res_vec["hits"][0].vector_rank == 1

    monkeypatch.setenv("RAG_RETRIEVAL_MODE", "hybrid")
    res_hyb = kb.search("上下文缓存", top_k=2)
    assert res_hyb["retrieval_mode"] == "hybrid"
    assert res_hyb["hits"][0].bm25_rank is not None
    assert res_hyb["hits"][0].vector_rank == 1

    with pytest.raises(ValueError, match="RAG_RETRIEVAL_MODE"):
        normalize_retrieval_mode("invalid_mode")


def test_tiered_llm_routing_resolves_subagent_model(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "qwen-plus")
    monkeypatch.delenv("SUBAGENT_LLM_MODEL", raising=False)
    assert llm_module.resolve_main_model_name() == "qwen-plus"
    assert llm_module.resolve_subagent_model_name() is None

    monkeypatch.setenv("SUBAGENT_LLM_MODEL", "qwen-turbo")
    assert llm_module.resolve_subagent_model_name() == "qwen-turbo"

    created: list[tuple[str, str]] = []

    def fake_create_llm(target_model_name, *, role="main", **_kw):
        created.append((target_model_name, role))
        return SimpleNamespace(model_name=target_model_name, role=role)

    monkeypatch.setattr(llm_module, "create_llm", fake_create_llm)
    sub = llm_module.get_subagent_model()
    assert sub.model_name == "qwen-turbo"
    assert sub.role == "subagent"
    assert created == [("qwen-turbo", "subagent")]

    # LANGFUSE_ENABLED=false 时 get_main_model 应复用缓存模型而不是误判为开启
    monkeypatch.setenv("LLM_MODEL", llm_module.model_name)
    monkeypatch.setenv("LANGFUSE_ENABLED", "false")
    assert llm_module.get_main_model() is llm_module.model


def test_rag_index_schema_version_triggers_rebuild_when_stale(tmp_path):
    import sqlite3

    docs_dir = tmp_path / "docs"
    ai_dir = docs_dir / "AI与Agent"
    ai_dir.mkdir(parents=True)
    (ai_dir / "Agent面试题.md").write_text(
        "1.面试官问：什么是 Agent？\n```python\n# 用户最终目标\nprint(1)\n```\n",
        encoding="utf-8",
    )
    kb = LocalHybridKnowledgeBase(
        RAGConfig(docs_dir=docs_dir, index_dir=tmp_path / "index"),
        embedding_client=_AblationEmbeddingClient(),
    )
    first = kb.build_index(force_rebuild=False)
    assert first["rebuilt"] is True

    # 模拟旧版无 index_schema_version 的 SQLite 索引（含脏 doc_title）
    with sqlite3.connect(kb.config.sqlite_path) as conn:
        conn.execute("DELETE FROM kb_meta WHERE key = 'index_schema_version'")
        conn.execute("UPDATE kb_chunks SET doc_title = '用户最终目标'")
        conn.commit()

    second = kb.build_index(force_rebuild=False)
    assert second["rebuilt"] is True
    with sqlite3.connect(kb.config.sqlite_path) as conn:
        titles = [r[0] for r in conn.execute("SELECT DISTINCT doc_title FROM kb_chunks").fetchall()]
    assert titles == ["Agent面试题"]
