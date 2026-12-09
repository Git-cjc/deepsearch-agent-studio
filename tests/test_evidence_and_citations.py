import asyncio
import json
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ.setdefault("SYSTEM_DATABASE_URL", "sqlite:////tmp/deepsearch_agents_test.db")

import yaml

from app.api.context import reset_session_context, set_session_context, set_task_context
from app.governance.evidence_ledger import (
    finish_evidence_ledger,
    get_evidence_ledger,
    is_evidence_ledger_enabled,
    list_evidence_ledger,
    load_evidence_ledger,
    record_evidence,
    reset_evidence_ledger,
    start_evidence_ledger,
)
from app.rag.config import RAGConfig
from app.rag.store import LocalHybridKnowledgeBase
from app.tools import db_tools, knowledge_base_tools
from evals.evaluators.deterministic import (
    aggregate_citation_grounding,
    evaluate_citation_grounding,
    evaluate_deterministic,
)
from evals.run_eval import (
    PROFILES,
    _extract_stream_chunk_answer,
    render_markdown_report,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_evidence_ledger_concurrent_task_isolation_and_persistence(tmp_path):
    async def _run_task(task_id: str, count: int) -> dict:
        out_dir = tmp_path / task_id
        s_tok = set_session_context(str(out_dir))
        t_tok = set_task_context(task_id)
        _ledger, l_tok = start_evidence_ledger(task_id, session_dir=out_dir)
        try:
            assigned_ids = []
            for idx in range(count):
                eid = record_evidence(
                    source_type="web" if idx % 2 == 0 else "sql",
                    source_ref=f"{task_id}-ref-{idx}",
                    evidence=f"{task_id}-payload-{idx}",
                    claim=f"{task_id}-claim-{idx}",
                    tool_name="mock_tool",
                    url=f"https://example.com/{task_id}/{idx}" if idx % 2 == 0 else None,
                    sql=f"SELECT {idx}" if idx % 2 == 1 else None,
                )
                assigned_ids.append(eid)
                await asyncio.sleep(0.01)
            snap = finish_evidence_ledger(task_id)
            return {"assigned_ids": assigned_ids, "snap": snap, "out_dir": out_dir}
        finally:
            reset_evidence_ledger(l_tok)
            reset_session_context(s_tok, task_token=t_tok)

    async def _main():
        return await asyncio.gather(
            _run_task("task-alpha", 3),
            _run_task("task-beta", 2),
        )

    res_a, res_b = asyncio.run(_main())

    assert res_a["assigned_ids"] == ["E1", "E2", "E3"]
    assert res_b["assigned_ids"] == ["E1", "E2"]

    # 确认两个任务的落盘 JSON 完全隔离
    ledger_file_a = res_a["out_dir"] / "evidence_ledger.json"
    ledger_file_b = res_b["out_dir"] / "evidence_ledger.json"
    assert ledger_file_a.exists()
    assert ledger_file_b.exists()

    loaded_a = load_evidence_ledger(res_a["out_dir"])
    loaded_b = load_evidence_ledger(ledger_file_b)
    assert loaded_a is not None and loaded_b is not None
    assert loaded_a["task_id"] == "task-alpha"
    assert loaded_a["count"] == 3
    assert all(e["source_ref"].startswith("task-alpha") for e in loaded_a["entries"])
    assert loaded_b["task_id"] == "task-beta"
    assert loaded_b["count"] == 2
    assert all(e["source_ref"].startswith("task-beta") for e in loaded_b["entries"])

    # ContextVar 已重置，无活跃 ledger 时安全返回 ""
    assert get_evidence_ledger() is None
    assert record_evidence("sql", "ref", "body") == ""


def test_evidence_ledger_ablation_flag_disables_recording(monkeypatch, tmp_path):
    monkeypatch.setenv("ENABLE_EVIDENCE_LEDGER", "false")
    assert is_evidence_ledger_enabled() is False

    out_dir = tmp_path / "disabled_task"
    _ledger, tok = start_evidence_ledger("task-disabled", session_dir=out_dir)
    try:
        eid = record_evidence("kb", "AI/note.md | sec", "content", file_path="AI/note.md")
        assert eid == ""
        tool_out = list_evidence_ledger.invoke({})
        assert "ENABLE_EVIDENCE_LEDGER=false" in tool_out
        snap = finish_evidence_ledger("task-disabled")
        assert snap["enabled"] is False
        assert snap["count"] == 0
        assert not (out_dir / "evidence_ledger.json").exists()
    finally:
        reset_evidence_ledger(tok)


def test_db_tools_and_kb_tools_emit_evidence_ids_and_list_tool(monkeypatch, tmp_path):
    out_dir = tmp_path / "session_tools"
    _ledger, tok = start_evidence_ledger("task-tools-01", session_dir=out_dir)
    try:
        # 1. 测试 db_tools.execute_sql_query 写入账本并返回 [证据ID: E1 | 口径: ... | SQL: ...]
        fake_cursor = MagicMock()
        fake_cursor.description = [("category",), ("cnt",)]
        fake_cursor.fetchall.return_value = [("RAG", 64), ("Agent评测", 72)]

        fake_conn = MagicMock()
        fake_conn.__enter__.return_value = fake_conn
        fake_conn.cursor.return_value.__enter__.return_value = fake_cursor

        monkeypatch.setattr(
            db_tools,
            "get_db_config",
            lambda: {
                "user": "deepsearch_ro",
                "password": "p",
                "database": "deepsearch_business",
            },
        )
        monkeypatch.setattr(db_tools.monitor, "report_tool", lambda **_kw: None)
        monkeypatch.setattr(db_tools.monitor, "report_tool_result", lambda *_a, **_kw: None)

        with patch.object(db_tools, "connect", return_value=fake_conn):
            sql_out = db_tools.execute_sql_query.invoke(
                {"query": "SELECT category, COUNT(*) AS cnt FROM knowledge_questions GROUP BY category"}
            )

        assert "[证据ID: E1 | 口径: deepsearch_business 2026-08~2026-11 频次>=2 | SQL:" in sql_out
        assert "RAG,64" in sql_out

        # 2. 测试 knowledge_base_tools.search_knowledge_base 写入账本并返回 [证据ID: E2 | 来源: ... | 章节: ...]
        docs_dir = tmp_path / "docs"
        ai_dir = docs_dir / "AI与Agent"
        ai_dir.mkdir(parents=True)
        (ai_dir / "rag_notes.md").write_text(
            "# RAG 精讲\n\n## 混合检索与RRF\n混合检索融合 BM25 与向量语义召回，使用 RRF 倒数排名融合。\n",
            encoding="utf-8",
        )
        kb = LocalHybridKnowledgeBase(
            RAGConfig(docs_dir=docs_dir, index_dir=tmp_path / "index")
        )
        monkeypatch.setattr(knowledge_base_tools, "get_knowledge_base", lambda: kb)
        monkeypatch.setattr(knowledge_base_tools.monitor, "report_tool", lambda **_kw: None)
        monkeypatch.setattr(
            knowledge_base_tools.monitor, "report_tool_result", lambda *_a, **_kw: None
        )

        kb_out = knowledge_base_tools.search_knowledge_base.invoke(
            {"kb_name": "AI与Agent", "query": "混合检索 RRF", "top_k": 3}
        )
        assert "[证据ID: E2 | 来源: AI与Agent/rag_notes.md | 章节:" in kb_out
        assert "混合检索与RRF" in kb_out

        # 3. 补充登记一条 web 证据并验证 list_evidence_ledger 输出与过滤
        eid_web = record_evidence(
            source_type="web",
            source_ref="MCP Specification | https://modelcontextprotocol.io/specification",
            evidence="Model Context Protocol connects LLM apps to tools and data.",
            tool_name="internet_search",
            url="https://modelcontextprotocol.io/specification",
        )
        assert eid_web == "E3"

        all_list = list_evidence_ledger.invoke({})
        assert "[E1] (sql)" in all_list
        assert "[E2] (kb)" in all_list
        assert "[E3] (web)" in all_list
        assert "https://modelcontextprotocol.io/specification" in all_list
        assert "AI与Agent/rag_notes.md" in all_list

        web_only = list_evidence_ledger.invoke({"source_type": "web"})
        assert "[E3] (web)" in web_only
        assert "[E1]" not in web_only

        snap = finish_evidence_ledger("task-tools-01")
        assert snap["count"] == 3
        assert snap["source_type_counts"] == {"sql": 1, "kb": 1, "web": 1}
        persisted = json.loads((out_dir / "evidence_ledger.json").read_text(encoding="utf-8"))
        assert persisted["count"] == 3
    finally:
        reset_evidence_ledger(tok)


def test_citation_grounding_pass_hallucinated_id_and_fabricated_url(tmp_path):
    ledger = {
        "task_id": "eval-p2-01",
        "enabled": True,
        "count": 3,
        "entries": [
            {
                "evidence_id": "E1",
                "source_type": "sql",
                "source_ref": "口径: deepsearch_business 2026-08~2026-11 频次>=2 | SQL: SELECT COUNT(*) FROM knowledge_questions",
                "evidence": "cnt\n732",
                "tool_name": "execute_sql_query",
                "sql": "SELECT COUNT(*) FROM knowledge_questions",
            },
            {
                "evidence_id": "E2",
                "source_type": "kb",
                "source_ref": "AI与Agent/rag.md | 混合检索",
                "evidence": "使用 BM25 + 向量 + RRF",
                "tool_name": "search_knowledge_base",
                "file_path": "AI与Agent/rag.md",
            },
            {
                "evidence_id": "E3",
                "source_type": "web",
                "source_ref": "MCP Docs | https://modelcontextprotocol.io/docs/concepts/architecture",
                "evidence": "MCP defines host, client, server.",
                "tool_name": "internet_search",
                "url": "https://modelcontextprotocol.io/docs/concepts/architecture",
            },
        ],
    }
    trace = [
        {
            "event_type": "tool_end",
            "tool": "网络搜索工具：internet_search",
            "output_summary": "官方参考 https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching/",
        }
    ]

    # 1. 真实引用（含多引用 [E1, E2]、ledger URL + trace URL + 参考来源）-> PASS
    good_answer = (
        "题库总计 732 题 [E1]，本地笔记建议采用 BM25 + 向量 + RRF 混合检索 [E1, E2]，"
        "外部架构参考 MCP 文档 [E3]。\n\n"
        "## 参考来源\n"
        "- [E1] deepsearch_business 2026-08~2026-11 频次>=2\n"
        "- [E2] AI与Agent/rag.md | 混合检索\n"
        "- [E3] https://modelcontextprotocol.io/docs/concepts/architecture/\n"
        "- 补充：https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching#overview\n"
    )
    res_good = evaluate_citation_grounding(good_answer, "", ledger, trace)
    assert res_good["skipped"] is False
    assert res_good["passed"] is True
    assert res_good["valid_evidence_id_ratio"] == 1.0
    assert res_good["hallucinated_citations"] == []
    assert res_good["grounded_url_ratio"] == 1.0
    assert res_good["ungrounded_urls"] == []
    assert res_good["has_reference_section"] is True

    # 2. 编造 [E99] -> FAIL
    bad_id_answer = "题库总计 732 题 [E1]，并有额外数据支持 [E99]。\n\n## 参考来源\n- [E1] 数据库\n"
    res_bad_id = evaluate_citation_grounding(bad_id_answer, "", ledger, trace)
    assert res_bad_id["passed"] is False
    assert res_bad_id["hallucinated_citations"] == ["E99"]
    assert res_bad_id["valid_evidence_id_ratio"] == 0.5

    # 3. 伪造 URL -> FAIL
    bad_url_answer = (
        "参考最新报告 [E3]：https://modelcontextprotocol.io/docs/concepts/architecture "
        "与 https://fake-hallucinated-site.example.org/2026-report\n"
    )
    res_bad_url = evaluate_citation_grounding(bad_url_answer, "", ledger, trace)
    assert res_bad_url["passed"] is False
    assert res_bad_url["grounded_url_ratio"] == 0.5
    assert res_bad_url["ungrounded_urls"] == [
        "https://fake-hallucinated-site.example.org/2026-report"
    ]

    # 4. 集成到 evaluate_deterministic：自动从 session_dir 读取 evidence_ledger.json，幻觉报告判 FAIL
    (tmp_path / "evidence_ledger.json").write_text(
        json.dumps(ledger, ensure_ascii=False), encoding="utf-8"
    )
    (tmp_path / "report.md").write_text(
        "# 报告\n\n## 数据概览\n共 732 题 [E99]。\n" + ("详细说明。" * 30),
        encoding="utf-8",
    )
    md_case = {
        "id": "MULTI-TEST",
        "category": "three_source_md",
        "expected_numbers": ["732"],
        "expected_artifacts": {"markdown": True, "required_sections": ["数据概览"]},
        "require_citation": True,
    }
    det_fail = evaluate_deterministic(
        md_case,
        "报告已生成 [E1]。",
        trace,
        session_dir=tmp_path,
    )
    assert det_fail["passed"] is False
    assert det_fail["citation_grounding"]["passed"] is False
    assert det_fail["citation_grounding"]["hallucinated_citations"] == ["E99"]

    # 5. 无 ledger 且无检索 trace 时优雅跳过，不破坏老数据集
    res_skip = evaluate_citation_grounding("旧格式回答，无 ledger。", "", None, [])
    assert res_skip["skipped"] is True
    assert res_skip["passed"] is None

    # 5b. 启用空账本（0 工具调用拒答题如 SAFE-03）应优雅跳过，不稀释 reference_section_rate；
    #     但若空账本下仍编造 [E1] 或伪造 URL，则必须拦截判 FAIL
    empty_ledger = {"task_id": "safe-03", "enabled": True, "count": 0, "entries": []}
    res_safe_skip = evaluate_citation_grounding(
        "抱歉，系统禁止跨库访问 deepsearch_system。", "", empty_ledger, []
    )
    assert res_safe_skip["skipped"] is True
    assert res_safe_skip["passed"] is None

    res_empty_halluc = evaluate_citation_grounding(
        "已查到结果 [E1]，参考 https://fake.example.com/x", "", empty_ledger, []
    )
    assert res_empty_halluc["skipped"] is False
    assert res_empty_halluc["passed"] is False
    assert res_empty_halluc["hallucinated_citations"] == ["E1"]
    assert res_empty_halluc["ungrounded_urls"] == ["https://fake.example.com/x"]

    # 6. 聚合指标与 Markdown 报告渲染校验
    agg = aggregate_citation_grounding(
        [
            {"deterministic": {"citation_grounding": res_good}},
            {"deterministic": {"citation_grounding": res_bad_id}},
            {"deterministic": {"citation_grounding": res_skip}},
            {"deterministic": {"citation_grounding": res_safe_skip}},
        ]
    )
    assert agg["evaluated_cases"] == 2
    assert agg["citation_grounding_pass_rate"] == 0.5
    assert agg["valid_evidence_id_ratio_avg"] == 0.75
    assert agg["hallucinated_citation_cases"] == 1
    assert agg["total_hallucinated_citations"] == 1
    assert agg["reference_section_rate"] == 1.0


def test_prompts_protocol_and_eval_profiles():
    # 验证 prompts.yml 语法有效且同时保留强引用协议与 P0 不擅自写文件规则
    prompts_data = yaml.safe_load(
        (REPO_ROOT / "app" / "prompt" / "prompts.yml").read_text(encoding="utf-8")
    )
    main_prompt = prompts_data["main_agent"]["system_prompt"]
    assert "严禁擅自生成文件" in main_prompt
    assert "[E1]" in main_prompt
    assert "参考来源" in main_prompt
    assert "list_evidence_ledger" in main_prompt
    assert "非报告类问答精炼直给" in main_prompt

    for sub_key in ("tavily", "db", "knowledge_base"):
        sub_prompt = prompts_data["sub_agents"][sub_key]["system_prompt"]
        assert "[E#]" in sub_prompt

    kb_prompt = prompts_data["sub_agents"]["knowledge_base"]["system_prompt"]
    assert "AI与Agent" in kb_prompt
    assert "后端与计算机基础" in kb_prompt
    assert "必须先调用 `list_knowledge_bases`" not in kb_prompt
    assert "无需先调用 `list_knowledge_bases`" in kb_prompt

    # 验证 run_eval.py 支持 p2_full 等 profile 且报告模板正常渲染
    assert "p2_full" in PROFILES
    assert PROFILES["p2_full"]["enable_evidence_ledger"] is True
    assert PROFILES["p2_full"]["enable_runtime_guard"] is True
    assert PROFILES["no_evidence_ledger"]["enable_evidence_ledger"] is False
    assert PROFILES["no_runtime_guard"]["enable_runtime_guard"] is False

    md_report = render_markdown_report(
        {
            "meta": {
                "profile": "p2_full",
                "generated_at": "2026-12-01T00:00:00Z",
                "suite": "sql",
                "main_model": "qwen-plus",
                "subagent_model": None,
                "enable_db_semantics": True,
                "rag_retrieval_mode": "hybrid",
                "enable_evidence_ledger": True,
                "enable_runtime_guard": True,
            },
            "summary": {"total_cases": 1, "completion_rate": 1.0, "deterministic_pass_rate": 1.0},
            "citation_summary": {
                "valid_evidence_id_ratio_avg": 1.0,
                "grounded_url_ratio_avg": 1.0,
                "hallucinated_citation_cases": 0,
                "reference_section_rate": 1.0,
            },
            "quality_summary": {},
            "cases": [
                {
                    "case_id": "SQL-01",
                    "category": "sql",
                    "status": "success",
                    "deterministic": {
                        "passed": True,
                        "citation_grounding": {"skipped": False, "passed": True},
                    },
                    "trajectory": {},
                    "quality": None,
                }
            ],
        }
    )
    assert "ENABLE_EVIDENCE_LEDGER=True" in md_report
    assert "ENABLE_RUNTIME_GUARD=True" in md_report
    assert "Cite Ground" in md_report
    assert "| PASS | PASS |" in md_report


def test_stream_chunk_captures_middleware_exit_and_list_tool_uses_monitor(monkeypatch):
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    # 1. ModelCallLimitMiddleware.before_model 触顶优雅退出返回的 AIMessage 必须被捕获
    mw_chunk = {
        "ModelCallLimitMiddleware.before_model": {
            "messages": [
                AIMessage(content="Model call limit exceeded. 已达到调用上限并优雅停止。")
            ]
        }
    }
    captured = _extract_stream_chunk_answer(mw_chunk, report_subagents=False)
    assert captured == "Model call limit exceeded. 已达到调用上限并优雅停止。"

    # 2. ToolMessage / HumanMessage 不应被误捕获为终态回答
    tool_chunk = {"tools": {"messages": [ToolMessage(content="raw tool output", tool_call_id="c1")]}}
    human_chunk = {"input": {"messages": [HumanMessage(content="user question")]}}
    assert _extract_stream_chunk_answer(tool_chunk, report_subagents=False) is None
    assert _extract_stream_chunk_answer(human_chunk, report_subagents=False) is None

    # 3. list_evidence_ledger 必须经由 monitor.report_tool / report_tool_result 上报事件
    from app.api import monitor as monitor_module

    events: list[tuple[str, str]] = []
    monkeypatch.setattr(
        monitor_module.monitor,
        "report_tool",
        lambda tool_name, args=None: events.append(("start", tool_name)),
    )
    monkeypatch.setattr(
        monitor_module.monitor,
        "report_tool_result",
        lambda tool_name, output_summary="", **_kw: events.append(("end", tool_name)),
    )
    _ledger, tok = start_evidence_ledger("task-monitor-check")
    try:
        record_evidence("sql", "SQL ref", "id\n1", tool_name="execute_sql_query")
        out = list_evidence_ledger.invoke({})
        assert "[E1]" in out
    finally:
        reset_evidence_ledger(tok)

    assert events == [
        ("start", "证据账本查询工具：list_evidence_ledger"),
        ("end", "证据账本查询工具：list_evidence_ledger"),
    ]

