"""运行治理（阶段 P2）单元测试与端到端验证。"""

from __future__ import annotations

import asyncio
import contextvars
import json
import os
import re
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

os.environ.setdefault("SYSTEM_DATABASE_URL", "sqlite:////tmp/deepsearch_agents_test.db")

import docx
import pandas as pd
import pytest
from deepagents import create_deep_agent
from langchain.agents import create_agent
from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
)
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from app.agent import llm as llm_module
from app.agent import main_agent
from app.agent.llm import (
    DashScopeChatOpenAI,
    apply_dashscope_cache_control,
    create_llm,
)
from app.agent.subagents.database_query_agent import build_database_query_agent
from app.agent.subagents.knowledge_base_agent import build_knowledge_base_agent
from app.agent.subagents.network_search_agent import build_network_search_agent
from app.governance.evidence_ledger import (
    finish_evidence_ledger,
    list_evidence_ledger,
    load_evidence_ledger,
    record_evidence,
    reset_evidence_ledger,
    start_evidence_ledger,
)
from app.governance.runtime_guard import (
    ToolTimeoutError,
    build_runtime_middlewares,
    run_with_timeout_and_retry,
    truncate_text_with_notice,
)
from app.tools import tavily_tool, upload_file_read_tool
from app.tools.tavily_tool import compact_tavily_response, internet_search
from app.tools.upload_file_read_tool import read_file_content

# =====================================================================
# 1. 模型 / 工具调用上限中间件构建与真实 Agent 触发验证
# =====================================================================


def test_build_runtime_middlewares_defaults_and_env_overrides(monkeypatch):
    monkeypatch.delenv("ENABLE_RUNTIME_GUARD", raising=False)
    monkeypatch.delenv("MAIN_MAX_MODEL_CALLS", raising=False)
    monkeypatch.delenv("MAIN_MAX_TOOL_CALLS", raising=False)
    monkeypatch.delenv("SUBAGENT_MAX_MODEL_CALLS", raising=False)
    monkeypatch.delenv("SUBAGENT_MAX_TOOL_CALLS", raising=False)

    main_mws = build_runtime_middlewares("main")
    assert len(main_mws) == 2
    assert isinstance(main_mws[0], ModelCallLimitMiddleware)
    assert isinstance(main_mws[1], ToolCallLimitMiddleware)
    assert main_mws[0].run_limit == 20
    assert main_mws[0].exit_behavior == "end"
    assert main_mws[1].run_limit == 25
    assert main_mws[1].exit_behavior == "continue"

    sub_mws = build_runtime_middlewares("subagent")
    assert len(sub_mws) == 2
    assert sub_mws[0].run_limit == 10
    assert sub_mws[1].run_limit == 12

    monkeypatch.setenv("MAIN_MAX_MODEL_CALLS", "7")
    monkeypatch.setenv("MAIN_MAX_TOOL_CALLS", "9")
    monkeypatch.setenv("SUBAGENT_MAX_MODEL_CALLS", "4")
    monkeypatch.setenv("SUBAGENT_MAX_TOOL_CALLS", "5")

    custom_main = build_runtime_middlewares("main")
    custom_sub = build_runtime_middlewares("subagent")
    assert custom_main[0].run_limit == 7
    assert custom_main[1].run_limit == 9
    assert custom_sub[0].run_limit == 4
    assert custom_sub[1].run_limit == 5

    monkeypatch.setenv("ENABLE_RUNTIME_GUARD", "false")
    assert build_runtime_middlewares("main") == []
    assert build_runtime_middlewares("subagent") == []

    with pytest.raises(ValueError, match="不支持的 Agent 角色"):
        build_runtime_middlewares("unknown")  # type: ignore[arg-type]


def test_runtime_middlewares_enforce_tool_and_model_limits_in_agent_loop():
    executed_calls: list[str] = []

    @tool
    def ping_tool(tag: str) -> str:
        """测试工具：记录被真实执行的次数。"""
        executed_calls.append(tag)
        return f"pong:{tag}"

    class EndlessToolCallingModel(BaseChatModel):
        calls: int = 0

        @property
        def _llm_type(self) -> str:
            return "fake-endless-tool-caller"

        def bind_tools(self, tools, **kwargs):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            self.calls += 1
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "ping_tool",
                                    "args": {"tag": f"step-{self.calls}"},
                                    "id": f"call_{self.calls}",
                                }
                            ],
                        )
                    )
                ]
            )

    model = EndlessToolCallingModel()
    middlewares = build_runtime_middlewares(
        "subagent", enabled=True, max_model_calls=3, max_tool_calls=2
    )
    agent = create_agent(model=model, tools=[ping_tool], middleware=middlewares)
    result = agent.invoke({"messages": [{"role": "user", "content": "不断调用工具"}]})

    # 工具只允许真实执行 2 次，第 3 次被 ToolCallLimitMiddleware 拦截
    assert executed_calls == ["step-1", "step-2"]
    # 模型最多调用 3 次，随后被 ModelCallLimitMiddleware 优雅终止
    assert model.calls == 3

    messages = result["messages"]
    tool_errors = [
        m for m in messages if isinstance(m, ToolMessage) and m.status == "error"
    ]
    assert len(tool_errors) == 1
    assert "Tool call limit exceeded" in str(tool_errors[0].content)

    final_msg = messages[-1]
    assert isinstance(final_msg, AIMessage)
    assert "Model call limits exceeded" in str(final_msg.content)


def test_build_runtime_middlewares_compatible_with_deep_agent():
    class OneShotModel(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "fake-oneshot"

        def bind_tools(self, tools, **kwargs):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content="完成"))]
            )

    model = OneShotModel()
    agent = create_deep_agent(
        model=model,
        middleware=build_runtime_middlewares("main", enabled=True, max_model_calls=5, max_tool_calls=6),
        subagents=[
            {
                "name": "worker",
                "description": "测试子智能体",
                "system_prompt": "协助完成任务",
                "model": model,
                "middleware": build_runtime_middlewares(
                    "subagent", enabled=True, max_model_calls=3, max_tool_calls=3
                ),
            }
        ],
    )
    res = agent.invoke({"messages": [{"role": "user", "content": "hello"}]})
    assert res["messages"][-1].content == "完成"


# =====================================================================
# 2. 超时与指数退避重试 + 截断辅助函数验证
# =====================================================================


def test_run_with_timeout_and_retry_recovers_with_exponential_backoff(caplog):
    attempts = {"count": 0}
    sleeps: list[float] = []

    def flaky_fn() -> str:
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise ConnectionError(f"temporary network blip #{attempts['count']}")
        return "recovered-ok"

    with caplog.at_level("INFO", logger="app.governance.runtime_guard"):
        out = run_with_timeout_and_retry(
            flaky_fn,
            timeout_seconds=2.0,
            max_retries=2,
            base_delay=0.25,
            tool_name="flaky_api",
            sleep_fn=sleeps.append,
        )

    assert out == "recovered-ok"
    assert attempts["count"] == 3
    # 指数退避：0.25 * 2^0 = 0.25，0.25 * 2^1 = 0.50
    assert sleeps == [0.25, 0.5]
    assert any("指数退避重试" in rec.message for rec in caplog.records)
    assert any("恢复成功" in rec.message for rec in caplog.records)


def test_run_with_timeout_and_retry_persistent_timeout_degrades_fast(caplog):
    attempts = {"count": 0}
    sleeps: list[float] = []

    def hanging_fn() -> str:
        attempts["count"] += 1
        time.sleep(1.5)
        return "too-late"

    start = time.monotonic()
    with caplog.at_level("WARNING", logger="app.governance.runtime_guard"):
        with pytest.raises(ToolTimeoutError) as exc_info:
            run_with_timeout_and_retry(
                hanging_fn,
                timeout_seconds=0.05,
                max_retries=2,
                base_delay=0.02,
                tool_name="slow_tool",
                sleep_fn=sleeps.append,
            )
    elapsed = time.monotonic() - start

    assert isinstance(exc_info.value, TimeoutError)
    assert exc_info.value.tool_name == "slow_tool"
    assert attempts["count"] == 3
    assert sleeps == [0.02, 0.04]
    # 确认没有被后台 1.5s 睡眠阻塞，总耗时远小于单次睡眠时间
    assert elapsed < 0.8
    assert any("执行失败并终止" in rec.message for rec in caplog.records)


def test_run_with_timeout_and_retry_does_not_retry_non_retryable_and_preserves_context():
    sample_var: contextvars.ContextVar[str] = contextvars.ContextVar("sample_var")
    token = sample_var.set("ctx-value")
    try:
        assert (
            run_with_timeout_and_retry(
                lambda: sample_var.get(),
                timeout_seconds=1.0,
                max_retries=1,
                tool_name="ctx_tool",
            )
            == "ctx-value"
        )
    finally:
        sample_var.reset(token)

    calls = {"count": 0}

    def bad_param() -> None:
        calls["count"] += 1
        raise ValueError("invalid argument")

    with pytest.raises(ValueError, match="invalid argument"):
        run_with_timeout_and_retry(
            bad_param,
            timeout_seconds=1.0,
            max_retries=3,
            base_delay=0.01,
            tool_name="param_tool",
        )
    assert calls["count"] == 1


def test_truncate_text_with_notice_enforces_exact_budget():
    short = "短文本内容"
    assert truncate_text_with_notice(short, 100) == short

    long_text = "A" * 5000
    truncated = truncate_text_with_notice(
        long_text,
        500,
        source_label="长文档",
        next_hint="请传 offset 继续读取",
    )
    assert len(truncated) <= 500
    assert "总计 5000 字符" in truncated
    assert "剩余" in truncated
    assert "请传 offset 继续读取" in truncated

    tiny = truncate_text_with_notice(long_text, 20)
    assert len(tiny) <= 20


# =====================================================================
# 3. 上传文件读取工具：大 PDF / 大文本 / Word / 宽表 Excel 截断与分段
# =====================================================================


def test_read_file_content_large_63_page_pdf_truncates_and_supports_page_and_offset(
    tmp_path, monkeypatch
):
    session_dir = tmp_path / "session_pdf"
    session_dir.mkdir()
    pdf_path = session_dir / "annual_report_63p.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 mock placeholder")

    monkeypatch.setattr(
        "app.tools.upload_file_read_tool.get_session_context", lambda: str(session_dir)
    )
    monkeypatch.setenv("FILE_READ_MAX_CHARS", "1500")

    class FakePage:
        def __init__(self, idx: int) -> None:
            self._idx = idx

        def extract_text(self) -> str:
            body = f"第{self._idx}页核心业务数据明细。" * 60
            return f"第 {self._idx} 章 经营分析\n{body}"

    class FakePdfReader:
        def __init__(self, path: str) -> None:
            self.pages = [FakePage(i) for i in range(1, 64)]
            self.outline = [
                SimpleNamespace(title="第一章 财务概览"),
                SimpleNamespace(title="第十章 风险提示"),
            ]

        def get_destination_page_number(self, item) -> int:
            return 0 if "第一章" in item.title else 9

    monkeypatch.setattr(
        upload_file_read_tool,
        "pypdf",
        SimpleNamespace(PdfReader=FakePdfReader),
    )

    # 1) 默认读取 63 页 PDF：严禁塞入全文，必须返回结构化元信息 + 目录摘要 + 分段指引
    first_view = read_file_content.invoke({"filename": "annual_report_63p.pdf"})
    assert len(first_view) <= 1500
    assert "总页数: 63" in first_view
    assert "总字符数:" in first_view
    assert "第一章 财务概览" in first_view
    assert "start_page" in first_view and "end_page" in first_view
    assert "offset=" in first_view

    # 2) 按页码范围精准读取第 10-11 页
    paged_view = read_file_content.invoke(
        {
            "filename": "annual_report_63p.pdf",
            "start_page": 10,
            "end_page": 11,
            "max_chars": 4000,
        }
    )
    assert len(paged_view) <= 4000
    assert "当前页范围: 第 10-11 页" in paged_view
    assert "第10页核心业务数据明细" in paged_view
    assert "第11页核心业务数据明细" in paged_view
    assert "第12页核心业务数据明细" not in paged_view
    assert "start_page=12" in paged_view

    # 3) 按 offset 分段继续读取
    offset_match = re.search(r"offset=(\d+)", first_view)
    assert offset_match is not None
    next_offset = int(offset_match.group(1))
    second_chunk = read_file_content.invoke(
        {
            "filename": "annual_report_63p.pdf",
            "offset": next_offset,
            "max_chars": 1500,
        }
    )
    assert len(second_chunk) <= 1500
    assert f"[{next_offset}:" in second_chunk

    # 4) 越界与非法页码范围给出清晰中文错误
    bad_range = read_file_content.invoke(
        {"filename": "annual_report_63p.pdf", "start_page": 80, "end_page": 85}
    )
    assert "超出 PDF 总页数" in bad_range
    inverted = read_file_content.invoke(
        {"filename": "annual_report_63p.pdf", "start_page": 15, "end_page": 5}
    )
    assert "不能大于" in inverted


def test_read_file_content_large_text_docx_and_wide_excel_truncation(
    tmp_path, monkeypatch
):
    session_dir = tmp_path / "session_docs"
    session_dir.mkdir()
    monkeypatch.setattr(
        "app.tools.upload_file_read_tool.get_session_context", lambda: str(session_dir)
    )

    # 1) 小文本保持完全向后兼容
    small_txt = session_dir / "small.txt"
    small_txt.write_text("简短笔记内容", encoding="utf-8")
    assert read_file_content.invoke({"filename": "small.txt"}) == "简短笔记内容"

    # 2) 超长 Markdown 截断 + offset 分段无缝续读
    big_md = session_dir / "big_doc.md"
    sections = [
        f"# 第{i}节 专题分析\n" + (f"第{i}节正文段落内容。" * 40)
        for i in range(1, 20)
    ]
    full_md = "\n\n".join(sections)
    big_md.write_text(full_md, encoding="utf-8")

    chunk1 = read_file_content.invoke({"filename": "big_doc.md", "max_chars": 1200})
    assert len(chunk1) <= 1200
    assert "目录/首段摘要" in chunk1
    assert "# 第1节 专题分析" in chunk1
    assert "offset=" in chunk1

    m = re.search(r"offset=(\d+)", chunk1)
    assert m is not None
    offset1 = int(m.group(1))
    chunk2 = read_file_content.invoke(
        {"filename": "big_doc.md", "offset": offset1, "max_chars": 1200}
    )
    assert len(chunk2) <= 1200
    assert f"[{offset1}:" in chunk2
    # 验证第二段正文以原文本对应偏移处衔接
    assert full_md[offset1 : offset1 + 40] in chunk2

    # 3) 超长 Word (.docx) 受控截断
    big_docx = session_dir / "long.docx"
    document = docx.Document()
    for i in range(80):
        document.add_paragraph(f"第{i + 1}段：这是较长的企业调研访谈纪要文本。" * 5)
    document.save(str(big_docx))

    docx_out = read_file_content.invoke({"filename": "long.docx", "max_chars": 1000})
    assert len(docx_out) <= 1000
    assert "类型: DOCX" in docx_out
    assert "总段落数: 80" in docx_out
    assert "offset=" in docx_out

    # 4) 宽表 Excel (.xlsx) 输出受 max_chars 严格保护
    wide_xlsx = session_dir / "wide_metrics.xlsx"
    wide_data = {f"metric_col_{i:02d}": [i * 10 + r for r in range(10)] for i in range(45)}
    pd.DataFrame(wide_data).to_excel(str(wide_xlsx), index=False)

    excel_out = read_file_content.invoke(
        {"filename": "wide_metrics.xlsx", "max_chars": 1100}
    )
    assert len(excel_out) <= 1100
    assert "类型: Excel" in excel_out
    assert "列数: 45" in excel_out


# =====================================================================
# 4. Tavily 精简输出与超时重试验证
# =====================================================================


def test_compact_tavily_response_strips_bloat_and_enforces_max_chars():
    huge_raw = {
        "query": "AI Agent 架构",
        "response_time": 1.23,
        "request_id": "req-999",
        "images": [f"https://img.example.com/{i}.png" for i in range(50)],
        "results": [
            {
                "title": f"结果标题 {i}",
                "url": f"https://example.com/article/{i}",
                "content": f"第{i}条摘要正文内容。" * 200,
                "raw_content": "巨型网页原始 HTML/Markdown 正文" * 2000,
                "score": 0.987654 - i * 0.05,
                "favicon": "https://example.com/favicon.ico",
            }
            for i in range(5)
        ],
    }

    compact = compact_tavily_response(
        huge_raw, query="AI Agent 架构", max_total_chars=1200
    )
    assert isinstance(compact, dict)
    serialized = json.dumps(compact, ensure_ascii=False)
    assert len(serialized) <= 1200
    assert "images" not in compact
    assert "response_time" not in compact
    assert "request_id" not in compact
    assert compact["truncated"] is True
    assert len(compact["results"]) >= 1
    for item in compact["results"]:
        assert set(item.keys()) == {"title", "url", "content", "score"}
        assert "raw_content" not in item
        assert "favicon" not in item


def test_internet_search_retries_transient_error_and_returns_compact_result(
    monkeypatch,
):
    monkeypatch.setenv("TAVILY_MAX_RESULT_CHARS", "1600")
    monkeypatch.setenv("TOOL_TIMEOUT_SECONDS", "2")
    monkeypatch.setenv("TOOL_MAX_RETRIES", "2")

    calls = {"count": 0}
    fake_client = MagicMock()

    def flaky_search(**kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            raise ConnectionError("transient tcp reset")
        return {
            "query": kwargs["query"],
            "images": ["https://example.com/huge.png"],
            "results": [
                {
                    "title": "DeepSearch 技术报告",
                    "url": "https://example.com/report",
                    "content": "核心架构结论与评测摘要。" * 80,
                    "raw_content": "超大冗余全文" * 3000,
                    "score": 0.95,
                }
            ],
        }

    fake_client.search.side_effect = flaky_search
    monkeypatch.setattr(tavily_tool, "_get_tavily_client", lambda: fake_client)
    backoff_sleeps: list[float] = []
    monkeypatch.setattr(
        "app.governance.runtime_guard._default_sleep", backoff_sleeps.append
    )

    result = internet_search.invoke({"query": "DeepSearch 架构", "max_results": 3})
    assert calls["count"] == 2
    assert len(backoff_sleeps) == 1
    assert isinstance(result, dict)
    assert len(json.dumps(result, ensure_ascii=False)) <= 1600
    assert result["results"][0]["title"] == "DeepSearch 技术报告"
    assert set(result["results"][0].keys()) == {"title", "url", "content", "score"}


def test_internet_search_persistent_timeout_degrades_gracefully(monkeypatch):
    monkeypatch.setenv("TOOL_TIMEOUT_SECONDS", "0.05")
    monkeypatch.setenv("TOOL_MAX_RETRIES", "1")

    fake_client = MagicMock()
    blocker = threading.Event()

    def slow_search(**kwargs):
        blocker.wait(1.0)
        return {"results": []}

    fake_client.search.side_effect = slow_search
    monkeypatch.setattr(tavily_tool, "_get_tavily_client", lambda: fake_client)
    backoff_sleeps: list[float] = []
    monkeypatch.setattr(
        "app.governance.runtime_guard._default_sleep", backoff_sleeps.append
    )

    reported_errors: list[str] = []
    monkeypatch.setattr(
        tavily_tool.monitor,
        "report_tool_result",
        lambda tool_name, output_summary="", *, latency_ms=None, error=None: (
            reported_errors.append(error) if error else None
        ),
    )

    try:
        out = internet_search.invoke({"query": "slow query"})
    finally:
        blocker.set()

    assert isinstance(out, str)
    assert "网络搜索超时" in out
    assert fake_client.search.call_count == 2
    assert len(backoff_sleeps) == 1
    assert len(reported_errors) == 1
    assert "超时" in reported_errors[0]


def test_internet_search_missing_api_key_fails_without_retry(monkeypatch):
    monkeypatch.setattr(tavily_tool, "_tavily_client", None)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    backoff_sleeps: list[float] = []
    monkeypatch.setattr(
        "app.governance.runtime_guard._default_sleep", backoff_sleeps.append
    )

    out = internet_search.invoke({"query": "no key"})
    assert isinstance(out, str)
    assert "TAVILY_API_KEY" in out
    assert backoff_sleeps == []


# =====================================================================
# 5. 主链路集成接线验证（证据账本 + 中间件 + 终态捕获 + 生命周期）
# =====================================================================


def test_tavily_none_raw_content_not_truncated_and_records_all_urls_and_evidence(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("TAVILY_MAX_RESULT_CHARS", "4000")
    monkeypatch.setenv("ENABLE_EVIDENCE_LEDGER", "true")

    # 1) raw_content=None 时不得误标 truncated=True
    clean_raw = {
        "query": "LangGraph",
        "results": [
            {
                "title": "LangGraph Docs",
                "url": "https://docs.langchain.com/langgraph",
                "content": "简短摘要",
                "raw_content": None,
                "score": 0.91,
            }
        ],
    }
    compact = compact_tavily_response(clean_raw, query="LangGraph", max_total_chars=4000)
    assert isinstance(compact, dict)
    assert "truncated" not in compact

    # 2) 超过 5 条结果时，monitor 摘要应记录全部 URL，且活跃账本下写入 [证据ID: E#]
    seven_items = [
        {
            "title": f"文章 {i}",
            "url": f"https://example.com/post/{i}",
            "content": f"第 {i} 条精简内容。",
            "raw_content": None,
            "score": round(0.95 - i * 0.02, 2),
        }
        for i in range(1, 8)
    ]
    fake_client = MagicMock()
    fake_client.search.return_value = {"query": "Multi-Agent", "results": seven_items}
    monkeypatch.setattr(tavily_tool, "_get_tavily_client", lambda: fake_client)

    captured_summaries: list[str] = []
    monkeypatch.setattr(
        tavily_tool.monitor,
        "report_tool_result",
        lambda tool_name, output_summary="", *, latency_ms=None, error=None: (
            captured_summaries.append(output_summary)
        ),
    )

    ledger, token = start_evidence_ledger("task-tavily-e", session_dir=tmp_path)
    try:
        res = internet_search.invoke({"query": "Multi-Agent", "max_results": 7})
        assert isinstance(res, dict)
        assert len(json.dumps(res, ensure_ascii=False)) <= 4000
        assert len(res["results"]) == 7
        assert res["results"][0]["evidence_id"] == "E1"
        assert "[证据ID: E1" in res["results"][0]["citation"]
        assert res["results"][6]["evidence_id"] == "E7"

        assert len(captured_summaries) == 1
        for i in range(1, 8):
            assert f"https://example.com/post/{i}" in captured_summaries[0]

        snap = finish_evidence_ledger("task-tavily-e")
        assert snap["count"] == 7
        assert snap["source_type_counts"]["web"] == 7
        assert snap["entries"][6]["url"] == "https://example.com/post/7"
    finally:
        reset_evidence_ledger(token)


def test_upload_file_read_tool_records_evidence_when_ledger_active(
    tmp_path, monkeypatch
):
    session_dir = tmp_path / "session_file_ev"
    session_dir.mkdir()
    sample = session_dir / "notes.md"
    sample.write_text("# 标题\n" + "详细正文内容。" * 200, encoding="utf-8")

    monkeypatch.setattr(
        "app.tools.upload_file_read_tool.get_session_context", lambda: str(session_dir)
    )
    monkeypatch.setenv("ENABLE_EVIDENCE_LEDGER", "true")

    ledger, token = start_evidence_ledger("task-file-ev", session_dir=session_dir)
    try:
        out = read_file_content.invoke({"filename": "notes.md", "max_chars": 600})
        assert len(out) <= 600
        assert out.startswith("[证据ID: E1 | 附件: notes.md |")
        snap = finish_evidence_ledger("task-file-ev")
        assert snap["count"] == 1
        assert snap["entries"][0]["source_type"] == "file"
        assert snap["entries"][0]["file_path"] == "notes.md"
    finally:
        reset_evidence_ledger(token)

    # 关闭开关后回退原样输出，不注入 [证据ID]
    monkeypatch.setenv("ENABLE_EVIDENCE_LEDGER", "false")
    small = session_dir / "tiny.txt"
    small.write_text("hello", encoding="utf-8")
    assert read_file_content.invoke({"filename": "tiny.txt"}) == "hello"


def test_main_agent_and_subagents_wiring_respects_feature_flags(monkeypatch):
    class DummyModel(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "dummy"

        def bind_tools(self, tools, **kwargs):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content="ok"))]
            )

    dummy = DummyModel()
    captured_kwargs: dict[str, object] = {}

    def fake_create_deep_agent(**kwargs):
        captured_kwargs.clear()
        captured_kwargs.update(kwargs)
        return MagicMock()

    monkeypatch.setattr(main_agent, "create_deep_agent", fake_create_deep_agent)

    # 1) 默认全开：主/子 Agent 均挂运行治理中间件，主 Agent 挂载 list_evidence_ledger
    monkeypatch.setenv("ENABLE_RUNTIME_GUARD", "true")
    monkeypatch.setenv("ENABLE_EVIDENCE_LEDGER", "true")

    main_agent.create_main_agent(None, main_model=dummy, subagent_model=dummy)
    assert list_evidence_ledger in captured_kwargs["tools"]  # type: ignore[operator]
    guard_mws = [
        m
        for m in captured_kwargs["middleware"]  # type: ignore[attr-defined]
        if isinstance(m, (ModelCallLimitMiddleware, ToolCallLimitMiddleware))
    ]
    assert len(guard_mws) == 2
    assert any(
        isinstance(m, main_agent.RuntimeContextMiddleware)
        for m in captured_kwargs["middleware"]  # type: ignore[attr-defined]
    )
    for sub in captured_kwargs["subagents"]:  # type: ignore[union-attr]
        assert "middleware" in sub and len(sub["middleware"]) == 2

    # 独立校验三个子智能体构造器在关闭运行治理时不挂 middleware
    monkeypatch.setenv("ENABLE_RUNTIME_GUARD", "false")
    monkeypatch.setenv("ENABLE_EVIDENCE_LEDGER", "false")

    for builder in (
        build_database_query_agent,
        build_knowledge_base_agent,
        build_network_search_agent,
    ):
        spec = builder(model=dummy)
        assert "middleware" not in spec

    main_agent.create_main_agent(None, main_model=dummy, subagent_model=dummy)
    assert list_evidence_ledger not in captured_kwargs["tools"]  # type: ignore[operator]
    guard_mws_off = [
        m
        for m in captured_kwargs["middleware"]  # type: ignore[attr-defined]
        if isinstance(m, (ModelCallLimitMiddleware, ToolCallLimitMiddleware))
    ]
    assert guard_mws_off == []
    assert any(
        isinstance(m, main_agent.RuntimeContextMiddleware)
        for m in captured_kwargs["middleware"]  # type: ignore[attr-defined]
    )
    for sub in captured_kwargs["subagents"]:  # type: ignore[union-attr]
        assert "middleware" not in sub


def test_main_agent_astream_captures_model_call_limit_final_answer():
    @tool
    def noop_tool(x: str) -> str:
        """空操作工具。"""
        return x

    class LoopingModel(BaseChatModel):
        calls: int = 0

        @property
        def _llm_type(self) -> str:
            return "loop-astream"

        def bind_tools(self, tools, **kwargs):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            self.calls += 1
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "noop_tool",
                                    "args": {"x": str(self.calls)},
                                    "id": f"call_{self.calls}",
                                }
                            ],
                        )
                    )
                ]
            )

    agent = create_agent(
        model=LoopingModel(),
        tools=[noop_tool],
        middleware=build_runtime_middlewares(
            "main", enabled=True, max_model_calls=2, max_tool_calls=5
        ),
    )

    async def _collect_answer() -> tuple[str | None, list[str]]:
        answer: str | None = None
        seen_nodes: list[str] = []
        async for chunk in agent.astream(
            {"messages": [{"role": "user", "content": "loop"}]}
        ):
            for node_name, state in chunk.items():
                seen_nodes.append(node_name)
                if not state or "messages" not in state:
                    continue
                messages = state["messages"]
                if messages and isinstance(messages, list):
                    extracted = main_agent._extract_stream_chunk_answer(
                        node_name, messages[-1]
                    )
                    if extracted is not None:
                        answer = extracted
        return answer, seen_nodes

    final_answer, seen_nodes = asyncio.run(_collect_answer())
    assert any("ModelCallLimitMiddleware" in n for n in seen_nodes)
    assert final_answer is not None
    assert "Model call limits exceeded" in final_answer


def test_run_deep_agent_persists_evidence_ledger_and_respects_outer_ledger(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("ENABLE_EVIDENCE_LEDGER", "true")
    monkeypatch.setattr(main_agent, "project_root_path", tmp_path)
    monkeypatch.setattr(main_agent, "is_cancel_requested", lambda _tid: False)
    monkeypatch.setattr(main_agent.monitor, "_persist_event", lambda *_a, **_kw: None)

    class FakeCheckpointer:
        async def setup(self) -> None:
            return None

    @asynccontextmanager
    async def fake_from_conn_string(_conn_str: str):
        yield FakeCheckpointer()

    monkeypatch.setattr(
        main_agent.AsyncPostgresSaver,
        "from_conn_string",
        staticmethod(fake_from_conn_string),
    )

    class FakeCompiledAgent:
        async def astream(self, payload, config=None):
            eid = record_evidence(
                source_type="web",
                source_ref="Example | https://example.com/doc",
                evidence="实测证据片段",
                tool_name="internet_search",
                url="https://example.com/doc",
            )
            yield {
                "ModelCallLimitMiddleware.before_model": {
                    "messages": [AIMessage(content=f"已基于 [{eid}] 完成回答")]
                }
            }

    monkeypatch.setattr(
        main_agent, "create_main_agent", lambda _cp, **_kw: FakeCompiledAgent()
    )

    # 1) run_deep_agent 独立运行：自动创建并落盘 evidence_ledger.json
    ans = asyncio.run(
        main_agent.run_deep_agent("测试问题", thread_id="th-1", task_id="task-auto-1")
    )
    assert ans == "已基于 [E1] 完成回答"
    session_dirs = list((tmp_path / "output").glob("session_th-1_*"))
    assert len(session_dirs) == 1
    persisted = load_evidence_ledger(session_dirs[0])
    assert persisted is not None
    assert persisted["count"] == 1
    assert persisted["entries"][0]["evidence_id"] == "E1"

    # 2) 外层已初始化同一 task_id 的 ledger：run_deep_agent 复用而不覆盖/提前重置
    outer_ledger, outer_tok = start_evidence_ledger(
        "task-outer-1", session_dir=tmp_path / "outer_session"
    )
    try:
        outer_ledger.record("sql", "preset_sql", "row1", tool_name="execute_sql_query")
        ans2 = asyncio.run(
            main_agent.run_deep_agent(
                "二次问题", thread_id="th-2", task_id="task-outer-1"
            )
        )
        # 应接着外层 E1 分配为 E2，且外层 ledger 尚未被提前 finish
        assert ans2 == "已基于 [E2] 完成回答"
        assert outer_ledger.finished_at is None
        assert len(outer_ledger.entries) == 2
        assert Path(tmp_path / "outer_session" / "evidence_ledger.json").exists() is False
    finally:
        finish_evidence_ledger("task-outer-1")
        reset_evidence_ledger(outer_tok)


# =====================================================================
# 6. 轻量 CompiledSubAgent 剥离冗余 Prompt + DashScope 显式缓存验证
# =====================================================================


def test_compiled_subagents_strip_deepagents_builtin_tools_and_bloat_prompt():
    captured_tool_names: list[list[str]] = []
    captured_system_prompts: list[str] = []

    class InspectingSubModel(BaseChatModel):
        bound_tool_names: list[str] = []

        @property
        def _llm_type(self) -> str:
            return "inspecting-sub"

        def bind_tools(self, tools, **kwargs):
            names = [getattr(t, "name", str(t)) for t in tools]
            captured_tool_names.append(names)
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            for m in messages:
                if isinstance(m, SystemMessage):
                    captured_system_prompts.append(str(m.content))
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content="子助手已完成检索"))]
            )

    class DelegatingMainModel(BaseChatModel):
        calls: int = 0

        @property
        def _llm_type(self) -> str:
            return "delegating-main"

        def bind_tools(self, tools, **kwargs):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="",
                                tool_calls=[
                                    {
                                        "name": "task",
                                        "args": {
                                            "subagent_type": "知识库助手",
                                            "description": "检索 RAG 混合检索总结",
                                        },
                                        "id": "task_call_1",
                                    }
                                ],
                            )
                        )
                    ]
                )
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content="主助手最终汇总完成"))]
            )

    sub_model = InspectingSubModel()
    kb_spec = build_knowledge_base_agent(model=sub_model, enable_runtime_guard=True)
    db_spec = build_database_query_agent(model=sub_model, enable_runtime_guard=True)
    web_spec = build_network_search_agent(model=sub_model, enable_runtime_guard=True)

    # 三个子智能体均已编译为带 runnable 的 CompiledSubAgent
    for spec in (kb_spec, db_spec, web_spec):
        assert "runnable" in spec and spec["runnable"] is not None

    # 经由 create_main_agent 真实委派知识库助手，验证彻底剥离 deepagents 内置工具与 ~3.5k 冗余 Prompt
    captured_tool_names.clear()
    captured_system_prompts.clear()
    compiled_main = main_agent.create_main_agent(
        None,
        main_model=DelegatingMainModel(),
        subagent_model=sub_model,
        enable_runtime_guard=True,
        enable_evidence_ledger=False,
    )
    res = compiled_main.invoke(
        {"messages": [{"role": "user", "content": "请查 RAG 混合检索"}]}
    )
    assert res["messages"][-1].content == "主助手最终汇总完成"

    # 知识库助手绑定的工具仅含 2 个本地 RAG 工具，无任何 deepagents 内置文件系统/待办工具
    assert captured_tool_names
    kb_bound = captured_tool_names[0]
    assert set(kb_bound) == {"list_knowledge_bases", "search_knowledge_base"}
    for forbidden in ("ls", "read_file", "write_file", "edit_file", "glob", "grep", "write_todos"):
        assert forbidden not in kb_bound

    # 子 Agent 实际收到的 SystemMessage 仅包含精简业务提示词，不含框架冗余英文说明
    assert len(captured_system_prompts) == 1
    sys_prompt = captured_system_prompts[0]
    assert "知识库" in sys_prompt
    assert "write_todos" not in sys_prompt
    assert "read_file" not in sys_prompt
    assert len(sys_prompt) < 1500


def test_dashscope_prompt_cache_injection_and_factory_selection(monkeypatch):
    # 1) 纯函数单轮/多轮断点注入：最多 2 个断点（system + 最新非空 tool/user），并清除旧断点
    raw_multi = [
        {"role": "system", "content": "系统提示词"},
        {"role": "user", "content": "用户问题"},
        {"role": "assistant", "content": ""},
        {
            "role": "tool",
            "tool_call_id": "c1",
            "content": [{"type": "text", "text": "旧工具结果", "cache_control": {"type": "ephemeral"}}],
        },
        {"role": "assistant", "content": ""},
        {"role": "tool", "tool_call_id": "c2", "content": "最新工具结果"},
    ]
    marked = apply_dashscope_cache_control(raw_multi)
    # 原对象未被原地修改
    assert raw_multi[0]["content"] == "系统提示词"
    assert raw_multi[5]["content"] == "最新工具结果"

    assert marked[0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    # 旧工具结果上的旧断点已被清除
    assert "cache_control" not in marked[3]["content"][0]
    # 最新工具结果被注入断点
    assert marked[5]["content"][0]["cache_control"] == {"type": "ephemeral"}

    # 2) DashScopeChatOpenAI._get_request_payload 绕过 langchain_openai 剥离 ToolMessage.cache_control
    monkeypatch.setenv("ENABLE_DASHSCOPE_PROMPT_CACHE", "true")
    qwen_llm = DashScopeChatOpenAI(
        model="qwen-flash",
        api_key="test-key",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )
    payload = qwen_llm._get_request_payload(
        [
            SystemMessage(content="子助手系统提示词"),
            HumanMessage(content="检索 RAG"),
            AIMessage(
                content="",
                tool_calls=[{"id": "c1", "name": "search_kb", "args": {"q": "RAG"}}],
            ),
            ToolMessage(content="很长的检索片段结果", tool_call_id="c1", name="search_kb"),
        ]
    )
    msgs = payload["messages"]
    assert msgs[0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert msgs[-1]["role"] == "tool"
    assert msgs[-1]["content"][0]["cache_control"] == {"type": "ephemeral"}

    # 关闭环境变量开关后不注入 cache_control
    monkeypatch.setenv("ENABLE_DASHSCOPE_PROMPT_CACHE", "false")
    payload_off = qwen_llm._get_request_payload(
        [SystemMessage(content="系统提示词"), HumanMessage(content="hi")]
    )
    assert payload_off["messages"][0]["content"] == "系统提示词"

    # 3) create_llm 仅对 DashScope/Qwen 端点启用 DashScopeChatOpenAI，非 DashScope 端点保持普通 ChatOpenAI
    monkeypatch.setenv("ENABLE_DASHSCOPE_PROMPT_CACHE", "true")
    ds_llm = create_llm(
        "qwen-flash",
        role="subagent",
        api_key="k",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )
    assert isinstance(ds_llm, DashScopeChatOpenAI)
    assert isinstance(ds_llm, ChatOpenAI)

    other_llm = create_llm(
        "deepseek-chat",
        role="main",
        api_key="k",
        base_url="https://api.deepseek.com/v1",
    )
    assert type(other_llm) is ChatOpenAI
    assert llm_module.is_dashscope_target("qwen-plus", "https://example.com/v1") is True
    assert llm_module.is_dashscope_target("gpt-4o", "https://api.openai.com/v1") is False

    # 4) 多 text block 的 SystemMessage（deepagents 主 Agent 场景）必须合并为单个 text block 再打 cache_control
    multi_block_sys = [
        {
            "role": "system",
            "content": [
                {"type": "text", "text": "基础系统提示词"},
                {"type": "text", "text": "文件系统工具说明"},
                {"type": "text", "text": "子智能体调度说明"},
            ],
        },
        {"role": "user", "content": "检索 RAG"},
    ]
    merged_res = apply_dashscope_cache_control(multi_block_sys)
    # 原对象保持不变
    assert len(multi_block_sys[0]["content"]) == 3
    # 合并后仅含 1 个带 ephemeral cache_control 的 text block，且完整保留所有段落
    assert len(merged_res[0]["content"]) == 1
    single_block = merged_res[0]["content"][0]
    assert single_block["type"] == "text"
    assert single_block["cache_control"] == {"type": "ephemeral"}
    assert "基础系统提示词" in single_block["text"]
    assert "文件系统工具说明" in single_block["text"]
    assert "子智能体调度说明" in single_block["text"]

    # 通过 DashScopeChatOpenAI._get_request_payload 端到端验证多 block SystemMessage 合并
    multi_payload = qwen_llm._get_request_payload(
        [
            SystemMessage(
                content=[
                    {"type": "text", "text": "段1"},
                    {"type": "text", "text": "段2"},
                ]
            ),
            HumanMessage(content="测试问题"),
        ]
    )
    assert len(multi_payload["messages"][0]["content"]) == 1
    assert multi_payload["messages"][0]["content"][0]["cache_control"] == {
        "type": "ephemeral"
    }
    assert multi_payload["messages"][0]["content"][0]["text"] == "段1\n\n段2"
