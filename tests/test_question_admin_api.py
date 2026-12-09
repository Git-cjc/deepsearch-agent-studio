import os
import sqlite3
from types import SimpleNamespace

os.environ.setdefault("SYSTEM_DATABASE_URL", "sqlite:////tmp/deepsearch_agents_test.db")

import pytest
import yaml
from fastapi.testclient import TestClient

from app.agent.prompts import sub_agents_content
from app.agent.subagents import knowledge_base_agent as kb_agent_module
from app.api import knowledge_routes
from app.api.server import app
from app.services import question_admin_service
from app.services.question_admin_service import (
    QuestionNotFoundError,
    QuestionValidationError,
)


class _SQLiteCompatCursor:
    """将 MySQL `%s` 参数占位符透明转换为 SQLite `?`，用于离线真 SQL 单测。"""

    def __init__(self, inner: sqlite3.Cursor) -> None:
        self._inner = inner

    def execute(self, sql: str, params=None):
        translated = sql.replace("%s", "?")
        if params is None:
            return self._inner.execute(translated)
        return self._inner.execute(translated, params)

    def fetchone(self):
        return self._inner.fetchone()

    def fetchall(self):
        return self._inner.fetchall()

    def close(self):
        self._inner.close()


class _SQLiteCompatConn:
    """包装 SQLite 内存库以提供与 mysql.connector 相同的接口（close 不销毁内存库以便多请求复用）。"""

    def __init__(self, inner: sqlite3.Connection) -> None:
        self._inner = inner

    def cursor(self) -> _SQLiteCompatCursor:
        return _SQLiteCompatCursor(self._inner.cursor())

    def commit(self) -> None:
        self._inner.commit()

    def rollback(self) -> None:
        self._inner.rollback()

    def close(self) -> None:
        pass


def _create_in_memory_business_db() -> _SQLiteCompatConn:
    raw = sqlite3.connect(":memory:", check_same_thread=False)
    raw.executescript(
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
        INSERT INTO notes VALUES
            (1, 'RAG 精讲', 'AI与Agent', '高频核心回答', '高频核心回答', 'AI与Agent/rag.md', 5000, 120, 10, '2026-12-01');
        INSERT INTO knowledge_questions VALUES
            ('Q0001', '技术问题', 'Agent架构', '为什么选固定 Workflow？', 12, 5, 1, 1, '2026-08~2026-11'),
            ('H001', '手撕编码', '算法', '实现 LRU 缓存', 10, 4, 0, NULL, '2026-08~2026-11');
        INSERT INTO question_company_stats (question_code, company, hit_count) VALUES
            ('Q0001', '字节', 3),
            ('Q0001', '阿里', 2),
            ('H001', '字节', 4);
        """
    )
    raw.commit()
    return _SQLiteCompatConn(raw)


def test_admin_db_config_ignores_readonly_agent_credentials(monkeypatch):
    monkeypatch.setenv("AGENT_MYSQL_USER", "deepsearch_ro")
    monkeypatch.setenv("AGENT_MYSQL_PASSWORD", "ro_secret")
    monkeypatch.setenv("MYSQL_USER", "root")
    monkeypatch.setenv("MYSQL_PASSWORD", "admin_secret")
    monkeypatch.setenv("MYSQL_DATABASE", "deepsearch_business")

    cfg = question_admin_service.get_business_admin_db_config()
    assert cfg["user"] == "root"
    assert cfg["password"] == "admin_secret"
    assert cfg["database"] == "deepsearch_business"
    assert cfg["autocommit"] is False

    monkeypatch.delenv("MYSQL_USER", raising=False)
    with pytest.raises(question_admin_service.QuestionAdminError, match="MYSQL_USER"):
        question_admin_service.get_business_admin_db_config()


def test_question_admin_service_crud_alias_normalization_and_semantics_refresh(tmp_path):
    conn = _create_in_memory_business_db()
    sem_path = tmp_path / "schema_semantics.yaml"

    # 1. 新增技术题：自动顺位 Q0002、合并大厂别名（字节跳动+抖音 -> 字节）、对账 big_tech_hits
    created = question_admin_service.create_question(
        {
            "question_type": "技术问题",
            "category": "RAG",
            "title": "混合检索如何做 RRF 融合？",
            "frequency": 8,
            "company_stats": [
                {"company": "字节跳动", "hit_count": 3},
                {"company": "抖音", "hit_count": 1},
                {"company": "阿里巴巴", "hit_count": 2},
            ],
        },
        conn=conn,
        semantics_output_path=sem_path,
    )
    assert created["status"] == "ok"
    assert created["semantics_refreshed"] is True
    q_item = created["question"]
    assert q_item["question_code"] == "Q0002"
    assert q_item["big_tech_hits"] == 6
    assert q_item["company_stats"] == [
        {"company": "字节", "hit_count": 4},
        {"company": "阿里", "hit_count": 2},
    ]

    # 验证 schema_semantics.yaml 已刷新包含新分类与总题数
    sem_data = yaml.safe_load(sem_path.read_text(encoding="utf-8"))
    assert sem_data["tables"]["knowledge_questions"]["row_count"] == 3
    assert "RAG" in sem_data["tables"]["knowledge_questions"]["columns"]["category"]

    # 2. 新增手撕题：自动顺位 H002
    created_coding = question_admin_service.create_question(
        {
            "question_type": "手撕编码",
            "category": "算法",
            "title": "反转链表 II",
            "frequency": 4,
            "company_stats": [{"company": "Tencent", "hit_count": 2}],
        },
        conn=conn,
        semantics_output_path=sem_path,
    )
    assert created_coding["question"]["question_code"] == "H002"
    assert created_coding["question"]["company_stats"] == [{"company": "腾讯", "hit_count": 2}]

    # 3. 条件筛选（支持按大厂别名筛选）
    listed = question_admin_service.list_questions(
        category="RAG", company="字节跳动", has_note_answer=0, q="RRF", conn=conn
    )
    assert listed["total"] == 1
    assert listed["items"][0]["question_code"] == "Q0002"
    assert "RAG" in listed["categories"]
    assert "字节" in listed["companies"]

    # 4. 局部更新（关联已有 note_id=1 并替换大厂考频）
    updated = question_admin_service.update_question(
        "Q0002",
        {
            "frequency": 15,
            "note_id": 1,
            "company_stats": [{"company": "美团点评", "hit_count": 5}],
        },
        conn=conn,
        semantics_output_path=sem_path,
    )
    assert updated["question"]["frequency"] == 15
    assert updated["question"]["has_note_answer"] == 1
    assert updated["question"]["note_id"] == 1
    assert updated["question"]["big_tech_hits"] == 5
    assert updated["question"]["company_stats"] == [{"company": "美团点评", "hit_count": 5}]

    # 关联不存在的 note_id 必须报 400 级别校验错
    with pytest.raises(QuestionValidationError, match="note_id=999"):
        question_admin_service.update_question("Q0002", {"note_id": 999}, conn=conn)

    # 5. 删除及不存在报错
    deleted = question_admin_service.delete_question(
        "Q0002", conn=conn, semantics_output_path=sem_path
    )
    assert deleted == {"status": "deleted", "question_code": "Q0002", "semantics_refreshed": True}
    with pytest.raises(QuestionNotFoundError):
        question_admin_service.delete_question("Q0002", conn=conn)


def test_question_admin_service_import_csv_and_markdown_upsert(tmp_path):
    conn = _create_in_memory_business_db()
    sem_path = tmp_path / "schema_semantics.yaml"

    csv_text = (
        "question_code,question_type,category,title,frequency,company_stats\n"
        "Q0001,技术问题,Agent架构,为什么选固定 Workflow？（更新版）,18,字节跳动×6、阿里巴巴×3\n"
        ",技术问题,Agent评测,如何评测多智能体系统？,11,腾讯×4、美团×2\n"
        "BAD_CODE,技术问题,RAG,非法题号行,5,字节×1\n"
    )
    csv_res = question_admin_service.import_questions(
        "csv", csv_text, conn=conn, semantics_output_path=sem_path
    )
    assert csv_res["imported_questions"] == 1
    assert csv_res["updated_questions"] == 1
    assert csv_res["company_stats_rows"] == 4
    assert len(csv_res["warnings"]) == 1
    assert csv_res["semantics_refreshed"] is True

    # Q0001 更新后应保留原 note_id=1，且 big_tech_hits 重算为 9
    listed = question_admin_service.list_questions(q="Q0001", conn=conn)
    assert listed["items"][0]["frequency"] == 18
    assert listed["items"][0]["big_tech_hits"] == 9
    assert listed["items"][0]["note_id"] == 1
    assert listed["items"][0]["has_note_answer"] == 1

    md_text = (
        "## Agent安全\n"
        "| 题号 | 题干 | 频次 | 大厂分布 | 来源 |\n"
        "| --- | --- | --- | --- | --- |\n"
        "| Q0900 | 如何防御 Prompt Injection？ | **14** | ★字节跳动×5、★百度×2 | [S01] |\n"
        "| H001 | 实现 LRU 缓存（含并发安全） | **16** | ★阿里×4、★腾讯×3 | [S02] |\n"
    )
    md_res = question_admin_service.import_questions(
        "markdown", md_text, conn=conn, semantics_output_path=sem_path
    )
    assert md_res["imported_questions"] == 1
    assert md_res["updated_questions"] == 1
    assert md_res["company_stats_rows"] == 4

    q900 = question_admin_service.list_questions(q="Q0900", conn=conn)["items"][0]
    assert q900["category"] == "Agent安全"
    assert q900["big_tech_hits"] == 7
    assert q900["company_stats"] == [
        {"company": "字节", "hit_count": 5},
        {"company": "百度", "hit_count": 2},
    ]


def test_rest_api_all_kb_and_question_endpoints(monkeypatch, tmp_path):
    conn = _create_in_memory_business_db()
    sem_path = tmp_path / "schema_semantics.yaml"

    monkeypatch.setattr(question_admin_service, "connect_business_admin_db", lambda: conn)
    monkeypatch.setattr(question_admin_service, "DEFAULT_SEMANTICS_PATH", sem_path)

    # Mock knowledge_admin_service（验证路由契约、参数校验与委托签名）
    kb_calls: list[tuple[str, dict]] = []
    sample_doc = {
        "note_id": 28,
        "title": "Prompt Cache 工程实践",
        "kb_name": "AI与Agent",
        "sub_category": "研搜沉淀",
        "source_type": "AI研搜沉淀",
        "file_path": "AI与Agent/研搜沉淀/prompt_cache.md",
        "word_count": 820,
        "line_count": 32,
        "question_heading_count": 3,
        "updated_at": "2026-12-01",
        "chunk_count": 4,
    }
    fake_kb_service = SimpleNamespace(
        list_kb_collections=lambda: {
            "retrieval_mode": "hybrid",
            "collections": [
                {
                    "kb_name": "AI与Agent",
                    "description": "AI 笔记",
                    "doc_count": 11,
                    "chunk_count": 400,
                }
            ],
        },
        list_kb_documents=lambda kb_name=None, q=None: {
            "items": [sample_doc],
            "total": 1,
        },
        ingest_kb_file=lambda **kw: (
            kb_calls.append(("ingest_kb_file", kw))
            or {
                "status": "ok",
                "document": sample_doc,
                "index_update": {
                    "mode": "incremental",
                    "chunks_added": 4,
                    "total_chunks": 882,
                    "retrieval_mode": "hybrid",
                },
                "linked_questions_updated": kw.get("linked_question_codes") or [],
            }
        ),
        ingest_kb_text=lambda **kw: (
            kb_calls.append(("ingest_kb_text", kw))
            or {
                "status": "ok",
                "document": sample_doc,
                "index_update": {
                    "mode": "incremental",
                    "chunks_added": 4,
                    "total_chunks": 882,
                    "retrieval_mode": "hybrid",
                },
                "linked_questions_updated": kw.get("linked_question_codes") or [],
            }
        ),
        delete_kb_document=lambda note_id: (
            (_ for _ in ()).throw(FileNotFoundError(f"笔记 {note_id} 不存在"))
            if note_id == 999
            else {
                "status": "deleted",
                "note_id": note_id,
                "file_path": sample_doc["file_path"],
                "chunks_removed": 4,
                "remaining_chunks": 878,
            }
        ),
    )
    monkeypatch.setattr(
        knowledge_routes, "_get_knowledge_admin_service", lambda: fake_kb_service
    )

    client = TestClient(app)

    # 1. GET /api/kb/collections & GET /api/kb/documents
    r_col = client.get("/api/kb/collections")
    assert r_col.status_code == 200
    assert r_col.json()["retrieval_mode"] == "hybrid"

    r_docs = client.get("/api/kb/documents", params={"kb_name": "AI与Agent", "q": "Cache"})
    assert r_docs.status_code == 200
    assert r_docs.json()["total"] == 1

    # 2. POST /api/kb/documents（正常上传 + 恶意后缀/路径穿越拦截）
    r_up = client.post(
        "/api/kb/documents",
        files={"file": ("cache_note.md", b"# Cache\ncontent", "text/markdown")},
        data={
            "kb_name": "AI与Agent",
            "title": "Prompt Cache 工程实践",
            "linked_question_codes": "Q0001, Q0002",
        },
    )
    assert r_up.status_code == 200
    assert r_up.json()["index_update"]["chunks_added"] == 4
    assert r_up.json()["linked_questions_updated"] == ["Q0001", "Q0002"]
    assert kb_calls[-1][0] == "ingest_kb_file"

    r_bad_ext = client.post(
        "/api/kb/documents",
        files={"file": ("evil.exe", b"mz", "application/octet-stream")},
        data={"kb_name": "AI与Agent"},
    )
    assert r_bad_ext.status_code == 400

    r_bad_kb = client.post(
        "/api/kb/documents",
        files={"file": ("ok.md", b"# ok", "text/markdown")},
        data={"kb_name": "../escape"},
    )
    assert r_bad_kb.status_code == 400

    # 3. POST /api/kb/documents/text & DELETE /api/kb/documents/{note_id}
    r_text = client.post(
        "/api/kb/documents/text",
        json={
            "kb_name": "AI与Agent",
            "title": "AI 沉淀笔记",
            "content": "# 沉淀\n详细结论",
            "linked_question_codes": ["Q0001"],
        },
    )
    assert r_text.status_code == 200
    assert r_text.json()["linked_questions_updated"] == ["Q0001"]

    r_del_ok = client.delete("/api/kb/documents/28")
    assert r_del_ok.status_code == 200
    assert r_del_ok.json()["chunks_removed"] == 4

    r_del_404 = client.delete("/api/kb/documents/999")
    assert r_del_404.status_code == 404

    # 4. GET / POST / PATCH / DELETE /api/questions
    r_qlist = client.get("/api/questions", params={"company": "字节跳动"})
    assert r_qlist.status_code == 200
    assert r_qlist.json()["total"] == 2

    r_qcreate = client.post(
        "/api/questions",
        json={
            "question_type": "技术问题",
            "category": "Agent安全",
            "title": "沙箱逃逸如何防护？",
            "frequency": 7,
            "company_stats": [{"company": "字节跳动", "hit_count": 3}],
        },
    )
    assert r_qcreate.status_code == 200
    new_code = r_qcreate.json()["question"]["question_code"]
    assert new_code == "Q0002"
    assert r_qcreate.json()["question"]["company_stats"] == [{"company": "字节", "hit_count": 3}]

    r_qpatch = client.patch(
        f"/api/questions/{new_code}",
        json={"frequency": 9, "company_stats": [{"company": "阿里", "hit_count": 4}]},
    )
    assert r_qpatch.status_code == 200
    assert r_qpatch.json()["question"]["frequency"] == 9
    assert r_qpatch.json()["question"]["big_tech_hits"] == 4

    r_qpatch_404 = client.patch("/api/questions/Q9999", json={"frequency": 3})
    assert r_qpatch_404.status_code == 404

    # 5. POST /api/questions/import（JSON 与 multipart 双通道）
    r_imp_json = client.post(
        "/api/questions/import",
        json={
            "format": "csv",
            "content": "题号,分类,题干,频次,大厂考频\nQ0500,RAG,什么是 Contextual Retrieval？,6,字节跳动×2、腾讯×1\n",
        },
    )
    assert r_imp_json.status_code == 200
    assert r_imp_json.json()["imported_questions"] == 1

    r_imp_file = client.post(
        "/api/questions/import",
        files={
            "file": (
                "questions.md",
                "## 系统设计\n| Q0501 | 如何设计多租户 Agent 隔离？ | **9** | ★阿里×3 | [S1] |\n".encode(
                    "utf-8"
                ),
                "text/markdown",
            )
        },
    )
    assert r_imp_file.status_code == 200
    assert r_imp_file.json()["imported_questions"] == 1

    r_qdel = client.delete(f"/api/questions/{new_code}")
    assert r_qdel.status_code == 200
    assert r_qdel.json()["status"] == "deleted"

    r_qdel_404 = client.delete(f"/api/questions/{new_code}")
    assert r_qdel_404.status_code == 404


def test_knowledge_base_agent_dynamic_custom_collection_prompt(monkeypatch):
    base_prompt = sub_agents_content["knowledge_base"]["system_prompt"]

    # 1. 仅存在默认 2 个专题时，system_prompt 必须逐字不变以 100% 保留 Prompt Cache
    monkeypatch.setattr(
        kb_agent_module,
        "get_knowledge_base",
        lambda: SimpleNamespace(
            list_collections=lambda: {
                "retrieval_mode": "hybrid",
                "collections": [
                    {"kb_name": "AI与Agent", "description": "AI", "doc_count": 11, "chunk_count": 400},
                    {"kb_name": "后端与计算机基础", "description": "后端", "doc_count": 16, "chunk_count": 478},
                ],
            }
        ),
    )
    assert kb_agent_module._resolve_kb_system_prompt(base_prompt) == base_prompt

    # 2. 存在新建自定义专题时，动态追加至提示词尾部
    monkeypatch.setattr(
        kb_agent_module,
        "get_knowledge_base",
        lambda: SimpleNamespace(
            list_collections=lambda: {
                "retrieval_mode": "hybrid",
                "collections": [
                    {"kb_name": "AI与Agent", "description": "AI", "doc_count": 11, "chunk_count": 400},
                    {"kb_name": "后端与计算机基础", "description": "后端", "doc_count": 16, "chunk_count": 478},
                    {"kb_name": "系统架构专题", "description": "分布式架构与高可用笔记", "doc_count": 2, "chunk_count": 18},
                ],
            }
        ),
    )
    extended = kb_agent_module._resolve_kb_system_prompt(base_prompt)
    assert extended.startswith(base_prompt.rstrip())
    assert "系统架构专题" in extended
    assert "分布式架构与高可用笔记" in extended
