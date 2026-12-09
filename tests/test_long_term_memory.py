import asyncio
import importlib
import os
from types import SimpleNamespace
from unittest.mock import MagicMock

os.environ.setdefault("SYSTEM_DATABASE_URL", "sqlite:////tmp/deepsearch_agents_test.db")
os.environ.setdefault("CELERY_TASK_ALWAYS_EAGER", "true")
os.environ.setdefault("OPENAI_API_KEY", "test-api-key")
os.environ.setdefault("OPENAI_BASE_URL", "https://example.com/v1")
os.environ.setdefault("EMBEDDING_API_KEY", "test-emb-key")
os.environ.setdefault("EMBEDDING_BASE_URL", "https://example.com/v1")
os.environ.setdefault("TAVILY_API_KEY", "test-tavily-key")
os.environ.setdefault(
    "POSTGRES_CHECKPOINT_DATABASE_URL",
    "postgresql://postgres:postgres@localhost:5432/deepsearch_checkpoints_test",
)

import pytest
from fastapi.testclient import TestClient
from langchain.agents.middleware import ModelRequest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.api import context as context_module
from app.api import server as server_module
from app.api.server import app
from app.core import config as config_module
from app.db.base import Base
from app.db.session import SessionLocal, engine
from app.memory import long_term_memory as ltm
from app.repositories import task_repository
from app.services.cancellation import TaskCancelledError
from app.services.research_service import research_service
from app.tools.memory_tools import search_long_term_memory


@pytest.fixture(autouse=True)
def reset_ltm_and_db(monkeypatch):
    ltm.reset_memory_service()
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    monkeypatch.setattr("app.services.task_events.publish_task_event", lambda _message: None)
    monkeypatch.setattr("app.services.redis_service.clear_cancel", lambda _task_id: None)
    monkeypatch.setattr("app.services.research_service.clear_cancel", lambda _task_id: None)
    monkeypatch.setattr("app.api.monitor.is_cancel_requested", lambda _task_id: False)
    yield
    ltm.reset_memory_service()


def test_build_mem0_config_defaults_and_database_fallback(monkeypatch, tmp_path):
    monkeypatch.delenv("MEM0_DATABASE_URL", raising=False)
    monkeypatch.delenv("MEM0_EMBEDDING_DIMS", raising=False)
    monkeypatch.delenv("MEM0_COLLECTION_NAME", raising=False)
    monkeypatch.delenv("MEM0_LLM_MODEL", raising=False)
    monkeypatch.setenv(
        "POSTGRES_CHECKPOINT_DATABASE_URL",
        "postgresql://pguser:pgpass@dbhost:5432/ckpt_db",
    )
    monkeypatch.setenv("OPENAI_API_KEY", "sk-llm")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://llm.example/v1")
    monkeypatch.setenv("EMBEDDING_API_KEY", "sk-emb")
    monkeypatch.setenv("EMBEDDING_BASE_URL", "https://emb.example/v1")
    monkeypatch.setenv("MEM0_HISTORY_DB_PATH", str(tmp_path / "hist.db"))
    # 模拟 test_agent_checkpoint 中的精简 SimpleNamespace settings
    monkeypatch.setattr(
        config_module,
        "settings",
        SimpleNamespace(
            postgres_checkpoint_database_url="postgresql://pguser:pgpass@dbhost:5432/ckpt_db"
        ),
    )

    cfg = ltm.build_mem0_config()

    assert cfg["vector_store"]["provider"] == "pgvector"
    vs_cfg = cfg["vector_store"]["config"]
    assert vs_cfg["connection_string"] == "postgresql://pguser:pgpass@dbhost:5432/ckpt_db"
    assert vs_cfg["embedding_model_dims"] == 1024
    assert vs_cfg["collection_name"] == "deepsearch_memories"
    assert cfg["embedder"]["config"]["embedding_dims"] == 1024
    assert cfg["embedder"]["config"]["api_key"] == "sk-emb"
    assert cfg["embedder"]["config"]["openai_base_url"] == "https://emb.example/v1"
    assert cfg["llm"]["config"]["api_key"] == "sk-llm"
    assert cfg["llm"]["config"]["openai_base_url"] == "https://llm.example/v1"
    assert cfg["history_db_path"] == str(tmp_path / "hist.db")
    assert "custom_instructions" in cfg and "长期记忆" in cfg["custom_instructions"]

    # MEM0_DATABASE_URL 优先覆盖 POSTGRES_CHECKPOINT_DATABASE_URL
    monkeypatch.setenv("MEM0_DATABASE_URL", "postgresql://mem0:pw@memhost:5432/mem0_db")
    monkeypatch.setenv("MEM0_EMBEDDING_DIMS", "1536")
    cfg_override = ltm.build_mem0_config()
    assert cfg_override["vector_store"]["config"]["connection_string"] == (
        "postgresql://mem0:pw@memhost:5432/mem0_db"
    )
    assert cfg_override["vector_store"]["config"]["embedding_model_dims"] == 1536
    assert cfg_override["embedder"]["config"]["embedding_dims"] == 1536


def test_enable_flag_and_resolve_user_id(monkeypatch):
    monkeypatch.setattr(
        config_module,
        "settings",
        SimpleNamespace(enable_long_term_memory=True, mem0_default_user_id="cfg_user"),
    )

    for truthy in ("true", "1", "YES", " on "):
        monkeypatch.setenv("ENABLE_LONG_TERM_MEMORY", truthy)
        assert ltm.is_long_term_memory_enabled() is True

    for falsy in ("false", "0", "NO", " off "):
        monkeypatch.setenv("ENABLE_LONG_TERM_MEMORY", falsy)
        assert ltm.is_long_term_memory_enabled() is False

    monkeypatch.delenv("ENABLE_LONG_TERM_MEMORY", raising=False)
    assert ltm.is_long_term_memory_enabled() is True

    monkeypatch.delenv("MEM0_DEFAULT_USER_ID", raising=False)
    assert ltm.resolve_user_id("  alice  ") == "alice"
    assert ltm.resolve_user_id("   ") == "cfg_user"
    assert ltm.resolve_user_id(None) == "cfg_user"

    monkeypatch.setenv("MEM0_DEFAULT_USER_ID", " env_user ")
    assert ltm.resolve_user_id(None) == "env_user"


def test_search_memories_similarity_score_filtering_and_sorting(monkeypatch):
    captured_calls: list[tuple[str, dict]] = []

    class FakeMemory:
        # 故意使用 limit/无 threshold 签名，验证签名自适应逻辑
        def search(self, query: str, *, filters=None, limit: int = 5):
            captured_calls.append((query, {"filters": filters, "limit": limit}))
            return {
                "results": [
                    {
                        "id": "m-low",
                        "memory": "低相关记忆应被过滤",
                        "score": 0.25,
                        "metadata": {},
                    },
                    {
                        "id": "m-mid",
                        "memory": "偏爱简洁表格输出",
                        "score": 0.72,
                        "metadata": {"source": "turn"},
                        "created_at": "2026-12-01T10:00:00",
                    },
                    {
                        "id": "m-high",
                        "memory": "重点关注阿里云",
                        "score": 1.15,  # 超出 1.0 应裁剪为 1.0，而非 1-score 反转
                        "metadata": {"source": "turn"},
                        "updated_at": "2026-12-02T10:00:00",
                    },
                    {
                        "id": "m-empty",
                        "memory": "   ",
                        "score": 0.99,
                    },
                ]
            }

    monkeypatch.setenv("ENABLE_LONG_TERM_MEMORY", "true")
    monkeypatch.setattr(ltm, "_get_memory_service", lambda: (FakeMemory(), None))

    items = ltm.search_memories("研究偏好", user_id="u-1", limit=2, min_score=0.35)

    assert len(captured_calls) == 1
    assert captured_calls[0][1]["filters"] == {"user_id": "u-1"}
    assert [m["id"] for m in items] == ["m-high", "m-mid"]
    assert items[0]["score"] == 1.0
    assert items[1]["score"] == pytest.approx(0.72)


def test_format_memories_for_prompt_truncation_and_empty():
    assert ltm.format_memories_for_prompt([]) == ""
    assert ltm.format_memories_for_prompt([{"memory": "  "}]) == ""
    assert ltm.format_memories_for_prompt([{"memory": "有效记忆"}], max_chars=0) == ""

    memories = [
        {"memory": "用户偏好使用简洁对比表格展示结论", "score": 0.91},
        {"memory": "当前重点研究目标公司已经切换为阿里云", "score": 0.85},
        {"memory": "这是一条会被长度限制截断的第三条补充记忆内容" * 5, "score": 0.60},
    ]
    formatted = ltm.format_memories_for_prompt(memories, max_chars=180)
    assert formatted.startswith("【长期记忆参考（跨会话偏好与历史结论）】")
    assert "以本次最新工具证据为准" in formatted
    assert "用户偏好使用简洁对比表格展示结论" in formatted
    assert len(formatted) <= 180

    # 单条超长记忆也能在 header 后兜底截断而不超 max_chars
    single_long = ltm.format_memories_for_prompt(
        [{"memory": "超长内容" * 40, "score": 0.8}],
        max_chars=130,
    )
    assert len(single_long) <= 130
    assert single_long.endswith("...")


def test_graceful_degradation_when_disabled_missing_keys_or_db_down(monkeypatch):
    # 1) 开关关闭
    monkeypatch.setenv("ENABLE_LONG_TERM_MEMORY", "false")
    assert ltm.search_memories("偏好", user_id="u1") == []
    assert ltm.list_memories(user_id="u1") == []
    assert ltm.add_turn_memory(query="q", answer="a", user_id="u1") == {
        "skipped": True,
        "reason": "disabled",
    }
    assert ltm.add_manual_memory("手动记忆", user_id="u1") == {
        "skipped": True,
        "reason": "disabled",
    }
    assert ltm.delete_memory("m1") is False
    assert ltm.delete_all_memories(user_id="u1") is False

    # 2) 缺少 OPENAI_API_KEY / EMBEDDING_API_KEY
    monkeypatch.setenv("ENABLE_LONG_TERM_MEMORY", "true")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    res_no_llm_key = ltm.add_manual_memory("手动记忆", user_id="u1")
    assert res_no_llm_key == {"skipped": True, "reason": "missing_openai_api_key"}
    assert ltm.search_memories("偏好", user_id="u1") == []

    monkeypatch.setenv("OPENAI_API_KEY", "sk-llm")
    monkeypatch.delenv("EMBEDDING_API_KEY", raising=False)
    res_no_emb_key = ltm.add_turn_memory(query="q", answer="a", user_id="u1")
    assert res_no_emb_key == {"skipped": True, "reason": "missing_embedding_api_key"}

    # 3) Postgres / pgvector 初始化不可达（from_config 抛错）
    monkeypatch.setenv("EMBEDDING_API_KEY", "sk-emb")
    monkeypatch.setattr(
        ltm.Memory,
        "from_config",
        classmethod(lambda cls, _cfg: (_ for _ in ()).throw(RuntimeError("pg down"))),
    )
    res_db_down = ltm.add_turn_memory(query="q", answer="a", user_id="u1")
    assert res_db_down["skipped"] is True
    assert "init_failed" in res_db_down["reason"]
    assert ltm.search_memories("偏好", user_id="u1") == []
    assert ltm.list_memories(user_id="u1") == []
    assert ltm.delete_memory("m1") is False
    assert ltm.delete_all_memories(user_id="u1") is False

    # 4) 运行期单次方法抛异常也必须安全降级，且 add_turn_memory 截断超长 answer
    added_payloads: list[tuple[list[dict], dict]] = []

    class BrokenOpsMemory:
        def add(self, messages, **kwargs):
            added_payloads.append((messages, kwargs))
            if kwargs.get("metadata", {}).get("source") == "manual":
                raise RuntimeError("add failed")
            return {"results": [{"id": "ok-1"}]}

        def search(self, *_args, **_kwargs):
            raise RuntimeError("search failed")

        def get_all(self, **_kwargs):
            raise RuntimeError("get_all failed")

        def delete(self, _memory_id):
            raise RuntimeError("delete failed")

        def delete_all(self, **_kwargs):
            raise RuntimeError("delete_all failed")

    monkeypatch.setattr(ltm, "_get_memory_service", lambda: (BrokenOpsMemory(), None))
    turn_res = ltm.add_turn_memory(
        query="请分析",
        answer="A" * 5000,
        user_id="u1",
        thread_id="t1",
        task_id="task1",
    )
    assert turn_res == {"results": [{"id": "ok-1"}]}
    sent_msgs, sent_kwargs = added_payloads[0]
    assert len(sent_msgs[1]["content"]) == 4000
    assert sent_kwargs["metadata"] == {
        "thread_id": "t1",
        "task_id": "task1",
        "source": "deepsearch_turn",
    }
    assert ltm.add_manual_memory("x", user_id="u1")["skipped"] is True
    assert ltm.search_memories("x", user_id="u1") == []
    assert ltm.list_memories(user_id="u1") == []
    assert ltm.delete_memory("m1") is False
    assert ltm.delete_all_memories(user_id="u1") is False


def test_search_long_term_memory_tool_uses_user_context(monkeypatch):
    seen_calls: list[tuple[str, str | None, int | None]] = []
    monkeypatch.setenv("ENABLE_LONG_TERM_MEMORY", "true")

    def fake_search(query: str, *, user_id=None, limit=None, min_score=None):
        seen_calls.append((query, user_id, limit))
        return [{"id": "m1", "memory": "偏爱先给结论再给对比表", "score": 0.88}]

    monkeypatch.setattr("app.tools.memory_tools.search_memories", fake_search)

    tok = context_module.set_user_context("user_ctx_42")
    try:
        out = search_long_term_memory.invoke({"query": "格式偏好", "limit": 3})
    finally:
        context_module.reset_session_context(
            context_module.set_session_context("/tmp"),
            user_token=tok,
        )

    assert seen_calls == [("格式偏好", "user_ctx_42", 3)]
    assert "偏爱先给结论再给对比表" in out

    monkeypatch.setenv("ENABLE_LONG_TERM_MEMORY", "false")
    disabled_out = search_long_term_memory.invoke({"query": "格式偏好"})
    assert "未启用" in disabled_out


def test_memories_crud_api_routes(monkeypatch):
    calls: list[tuple[str, object]] = []

    monkeypatch.setattr(
        "app.api.memory_routes.list_memories",
        lambda *, user_id=None, limit=50: (
            calls.append(("list", (user_id, limit)))
            or [
                {
                    "id": "mem-1",
                    "memory": "喜欢对比表格",
                    "score": None,
                    "metadata": {"source": "manual"},
                    "created_at": "2026-12-05T10:00:00",
                    "updated_at": None,
                }
            ]
        ),
    )
    monkeypatch.setattr(
        "app.api.memory_routes.search_memories",
        lambda query, *, user_id=None, limit=None: (
            calls.append(("search", (query, user_id, limit)))
            or [
                {
                    "id": "mem-2",
                    "memory": "关注阿里云",
                    "score": 0.92,
                    "metadata": {},
                    "created_at": None,
                    "updated_at": None,
                }
            ]
        ),
    )
    monkeypatch.setattr(
        "app.api.memory_routes.add_manual_memory",
        lambda content, *, user_id=None, metadata=None: (
            calls.append(("add", (content, user_id, metadata)))
            or {"results": [{"id": "mem-3", "memory": content}]}
        ),
    )
    monkeypatch.setattr(
        "app.api.memory_routes.delete_memory",
        lambda memory_id: (
            calls.append(("delete", memory_id)) or memory_id == "mem-1"
        ),
    )
    monkeypatch.setattr(
        "app.api.memory_routes.delete_all_memories",
        lambda *, user_id=None: (calls.append(("delete_all", user_id)) or True),
    )

    client = TestClient(app)

    # GET 列表
    list_resp = client.get("/api/memories", params={"user_id": "u_api", "limit": 10})
    assert list_resp.status_code == 200
    assert list_resp.json()["user_id"] == "u_api"
    assert list_resp.json()["count"] == 1
    assert list_resp.json()["memories"][0]["id"] == "mem-1"

    # GET 语义检索
    search_resp = client.get(
        "/api/memories", params={"user_id": "u_api", "query": "阿里云", "limit": 5}
    )
    assert search_resp.status_code == 200
    assert search_resp.json()["memories"][0]["score"] == pytest.approx(0.92)

    # POST 手动添加 & 空内容校验
    bad_post = client.post("/api/memories", json={"content": "   ", "user_id": "u_api"})
    assert bad_post.status_code == 400

    ok_post = client.post(
        "/api/memories",
        json={"content": "偏爱简洁结论", "user_id": "u_api", "metadata": {"tag": "pref"}},
    )
    assert ok_post.status_code == 200
    assert ok_post.json()["status"] == "ok"
    assert ok_post.json()["skipped"] is False

    # DELETE 单条（存在 200 / 不存在 404）
    del_ok = client.delete("/api/memories/mem-1")
    assert del_ok.status_code == 200
    assert del_ok.json()["deleted"] is True

    del_missing = client.delete("/api/memories/not-exist")
    assert del_missing.status_code == 404

    # DELETE 清空
    clear_resp = client.delete("/api/memories", params={"user_id": "u_api"})
    assert clear_resp.status_code == 200
    assert clear_resp.json() == {"status": "deleted", "user_id": "u_api", "deleted": True}

    assert calls == [
        ("list", ("u_api", 10)),
        ("search", ("阿里云", "u_api", 5)),
        ("add", ("偏爱简洁结论", "u_api", {"tag": "pref"})),
        ("delete", "mem-1"),
        ("delete", "not-exist"),
        ("delete_all", "u_api"),
    ]


def test_create_task_validates_and_forwards_user_id(monkeypatch):
    enqueued: list[tuple[str, str | None]] = []
    monkeypatch.setattr(
        server_module,
        "_enqueue_task",
        lambda task_id, user_id=None: (enqueued.append((task_id, user_id)) or "c-1"),
    )
    client = TestClient(app)

    bad = client.post(
        "/api/tasks",
        json={"query": "测试", "user_id": "../bad_user"},
    )
    assert bad.status_code == 400

    ok = client.post(
        "/api/tasks",
        json={"query": "测试", "thread_id": "t-u1", "user_id": "analyst_01"},
    )
    assert ok.status_code == 200
    assert enqueued == [(ok.json()["task_id"], "analyst_01")]


def test_runtime_context_middleware_transient_injection_sync_and_async():
    main_agent_module = importlib.import_module("app.agent.main_agent")

    class DummyModel(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "dummy"

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok"))])

    mw = main_agent_module.RuntimeContextMiddleware()
    orig_human = HumanMessage(content="请分析阿里云与腾讯云")
    orig_system = SystemMessage(content="STATIC_SYSTEM_PROMPT")
    req = ModelRequest(
        model=DummyModel(),
        messages=[orig_human],
        system_message=orig_system,
    )

    tokens = main_agent_module.set_runtime_context(
        path_instruction="【工作环境指令】\n工作目录: output/s1",
        memory_block="【长期记忆参考（跨会话偏好与历史结论）】\n- 偏爱对比表格",
    )
    try:
        seen_sync: list[ModelRequest] = []
        mw.wrap_model_call(req, lambda r: seen_sync.append(r) or "sync-ok")
        assert len(seen_sync) == 1
        patched_sync = seen_sync[0]
        assert patched_sync.system_message.content == "STATIC_SYSTEM_PROMPT"
        assert orig_human.content == "请分析阿里云与腾讯云"
        assert "偏爱对比表格" in patched_sync.messages[-1].content
        assert "工作目录: output/s1" in patched_sync.messages[-1].content

        # 多模态 list content 也能安全瞬态注入
        list_human = HumanMessage(content=[{"type": "text", "text": "多模态问题"}])
        req_list = ModelRequest(
            model=DummyModel(),
            messages=[list_human],
            system_message=orig_system,
        )
        seen_async: list[ModelRequest] = []

        async def async_handler(r: ModelRequest):
            seen_async.append(r)
            return "async-ok"

        res = asyncio.run(mw.awrap_model_call(req_list, async_handler))
        assert res == "async-ok"
        assert len(list_human.content) == 1
        assert len(seen_async[0].messages[-1].content) == 2
        assert "偏爱对比表格" in seen_async[0].messages[-1].content[1]["text"]
    finally:
        main_agent_module.reset_runtime_context(tokens)


def test_create_main_agent_wires_memory_tool_and_middleware(monkeypatch):
    main_agent_module = importlib.import_module("app.agent.main_agent")

    class DummyModel(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "dummy"

        def bind_tools(self, tools, **kwargs):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok"))])

    captured: dict[str, object] = {}

    def fake_create_deep_agent(**kwargs):
        captured.clear()
        captured.update(kwargs)
        return MagicMock()

    monkeypatch.setattr(main_agent_module, "create_deep_agent", fake_create_deep_agent)
    dummy = DummyModel()

    main_agent_module.create_main_agent(
        None,
        main_model=dummy,
        subagent_model=dummy,
        enable_long_term_memory=True,
    )
    assert search_long_term_memory in captured["tools"]  # type: ignore[operator]
    assert any(
        isinstance(m, main_agent_module.RuntimeContextMiddleware)
        for m in captured["middleware"]  # type: ignore[attr-defined]
    )

    main_agent_module.create_main_agent(
        None,
        main_model=dummy,
        subagent_model=dummy,
        enable_long_term_memory=False,
    )
    assert search_long_term_memory not in captured["tools"]  # type: ignore[operator]
    assert any(
        isinstance(m, main_agent_module.RuntimeContextMiddleware)
        for m in captured["middleware"]  # type: ignore[attr-defined]
    )


def test_run_deep_agent_recalls_memory_without_polluting_checkpoint_and_cleans_context(
    monkeypatch, tmp_path
):
    main_agent_module = importlib.import_module("app.agent.main_agent")
    observed_stream_inputs: list[dict] = []
    observed_runtime: dict[str, str | None] = {}

    class FakeCheckpointer:
        async def setup(self):
            pass

    class FakeCheckpointerContext:
        async def __aenter__(self):
            return FakeCheckpointer()

        async def __aexit__(self, exc_type, exc, tb):
            pass

    class FakeAsyncPostgresSaver:
        @classmethod
        def from_conn_string(cls, _conn_string):
            return FakeCheckpointerContext()

    class FakeAgent:
        async def astream(self, stream_input, *, config):
            observed_stream_inputs.append(stream_input)
            observed_runtime["user_id"] = context_module.get_user_context()
            observed_runtime["path_instr"] = main_agent_module._runtime_path_instruction_ctx.get()
            observed_runtime["memory_block"] = main_agent_module._runtime_memory_block_ctx.get()
            yield {
                "model": {
                    "messages": [SimpleNamespace(tool_calls=None, content="最终研究结论")]
                }
            }

    monkeypatch.setattr(main_agent_module, "AsyncPostgresSaver", FakeAsyncPostgresSaver)
    monkeypatch.setattr(main_agent_module, "create_main_agent", lambda _cp: FakeAgent())
    monkeypatch.setattr(main_agent_module, "project_root_path", tmp_path)
    monkeypatch.setattr(main_agent_module, "is_cancel_requested", lambda _tid: False)
    monkeypatch.setattr(main_agent_module.monitor, "report_session_dir", lambda _p: None)
    monkeypatch.setattr(main_agent_module.monitor, "report_file_generated", lambda _p: None)
    monkeypatch.setattr(
        main_agent_module,
        "settings",
        SimpleNamespace(postgres_checkpoint_database_url="postgresql://ckpt/test"),
    )
    monkeypatch.setenv("ENABLE_LONG_TERM_MEMORY", "true")
    monkeypatch.setattr(
        main_agent_module,
        "search_memories",
        lambda query, *, user_id=None: [
            {"id": "m1", "memory": f"偏好简洁表格({user_id}:{query})", "score": 0.9}
        ],
    )

    ans = asyncio.run(
        main_agent_module.run_deep_agent(
            "对比阿里云和腾讯云",
            "thread-mem-1",
            task_id="task-mem-1",
            user_id="analyst_x",
        )
    )

    assert ans == "最终研究结论"
    # checkpoint 持久化输入必须纯净，不含工作环境指令与记忆块
    assert observed_stream_inputs == [
        {"messages": [{"role": "user", "content": "对比阿里云和腾讯云"}]}
    ]
    assert observed_runtime["user_id"] == "analyst_x"
    assert "工作环境指令" in (observed_runtime["path_instr"] or "")
    assert "偏好简洁表格(analyst_x:对比阿里云和腾讯云)" in (
        observed_runtime["memory_block"] or ""
    )

    # 执行完毕后上下文必须彻底清理
    assert context_module.get_user_context() is None
    assert main_agent_module._runtime_path_instruction_ctx.get() == ""
    assert main_agent_module._runtime_memory_block_ctx.get() == ""

    # 异常分支同样清理 user_id 与瞬态上下文
    class FailingAgent:
        async def astream(self, _stream_input, *, config):
            raise RuntimeError("boom")
            yield {}  # pragma: no cover

    monkeypatch.setattr(main_agent_module, "create_main_agent", lambda _cp: FailingAgent())
    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(
            main_agent_module.run_deep_agent(
                "异常任务", "thread-err", task_id="task-err", user_id="analyst_y"
            )
        )
    assert context_module.get_user_context() is None
    assert main_agent_module._runtime_path_instruction_ctx.get() == ""
    assert main_agent_module._runtime_memory_block_ctx.get() == ""


def test_research_service_dispatches_memory_extraction_only_on_nonempty_success(
    monkeypatch,
):
    from app.worker import tasks as worker_tasks

    dispatched: list[dict] = []
    monkeypatch.setattr(
        worker_tasks.extract_long_term_memory_task,
        "delay",
        lambda **kwargs: dispatched.append(kwargs),
    )
    monkeypatch.setenv("ENABLE_LONG_TERM_MEMORY", "true")

    # 1) 成功且有输出 -> 投递异步记忆抽取
    async def fake_run_success(_q, _tid, _task_id, user_id=None):
        assert user_id == "u-worker"
        return "完整研究报告"

    monkeypatch.setattr("app.services.research_service._run_agent", fake_run_success)
    with SessionLocal() as session:
        task_repository.create_task(session, "t-ok", "th-ok", "分析云厂商")
        research_service.run("t-ok", celery_task_id="c-1", session=session, user_id="u-worker")

    assert dispatched == [
        {
            "task_id": "t-ok",
            "thread_id": "th-ok",
            "user_id": "u-worker",
            "query": "分析云厂商",
            "answer": "完整研究报告",
        }
    ]

    # 2) 成功但输出为空 -> 不投递
    dispatched.clear()

    async def fake_run_empty(_q, _tid, _task_id, user_id=None):
        return "   "

    monkeypatch.setattr("app.services.research_service._run_agent", fake_run_empty)
    with SessionLocal() as session:
        task_repository.create_task(session, "t-empty", "th-empty", "空输出")
        research_service.run("t-empty", celery_task_id="c-2", session=session, user_id="u-worker")
    assert dispatched == []

    # 3) 开关关闭 -> 不投递
    monkeypatch.setenv("ENABLE_LONG_TERM_MEMORY", "false")
    monkeypatch.setattr("app.services.research_service._run_agent", fake_run_success)
    with SessionLocal() as session:
        task_repository.create_task(session, "t-off", "th-off", "关闭开关")
        research_service.run("t-off", celery_task_id="c-3", session=session, user_id="u-worker")
    assert dispatched == []

    # 4) 取消与失败 -> 不投递
    monkeypatch.setenv("ENABLE_LONG_TERM_MEMORY", "true")

    async def fake_run_cancel(_q, _tid, _task_id, user_id=None):
        raise TaskCancelledError("t-cancel")

    monkeypatch.setattr("app.services.research_service._run_agent", fake_run_cancel)
    with SessionLocal() as session:
        task_repository.create_task(session, "t-cancel", "th-cancel", "取消")
        research_service.run("t-cancel", celery_task_id="c-4", session=session, user_id="u-worker")
    assert dispatched == []

    async def fake_run_fail(_q, _tid, _task_id, user_id=None):
        raise RuntimeError("boom")

    monkeypatch.setattr("app.services.research_service._run_agent", fake_run_fail)
    with SessionLocal() as session:
        task_repository.create_task(session, "t-fail", "th-fail", "失败")
        with pytest.raises(RuntimeError, match="boom"):
            research_service.run("t-fail", celery_task_id="c-5", session=session, user_id="u-worker")
    assert dispatched == []

    # 5) 投递 delay() 失败不阻塞主任务；extract_long_term_memory_task 异常不抛崩队列
    monkeypatch.setattr(
        worker_tasks.extract_long_term_memory_task,
        "delay",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("broker down")),
    )
    monkeypatch.setattr("app.services.research_service._run_agent", fake_run_success)
    with SessionLocal() as session:
        task_repository.create_task(session, "t-delay-err", "th-delay-err", "投递失败")
        research_service.run(
            "t-delay-err", celery_task_id="c-6", session=session, user_id="u-worker"
        )
        assert task_repository.get_task(session, "t-delay-err").status == "success"

    monkeypatch.setattr(
        worker_tasks,
        "add_turn_memory",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("mem0 crash")),
    )
    task_res = worker_tasks.extract_long_term_memory_task(
        task_id="t-1",
        thread_id="th-1",
        user_id="u-1",
        query="q",
        answer="a",
    )
    assert task_res["skipped"] is True
