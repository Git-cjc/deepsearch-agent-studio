"""本地混合 RAG 知识库工具模块。

提供两个给知识库助手使用的 LangChain 工具：
- list_knowledge_bases: 查看可用知识库专题、文档数、分块数与当前检索模式
- search_knowledge_base: 使用 BM25 + 向量相似度 + RRF 混合检索技术笔记片段
"""

from __future__ import annotations

from langchain_core.tools import tool

from app.api.monitor import monitor
from app.governance.evidence_ledger import record_evidence
from app.rag.store import get_knowledge_base


@tool
def list_knowledge_bases() -> str:
    """
    查询本地技术知识库中可用的专题集合、文档数量、分块数量与当前检索模式。

    调用 search_knowledge_base 之前，应先调用本工具确认可用知识库名称及覆盖范围。
    :return: 知识库专题列表与检索模式说明
    """
    monitor.report_tool(tool_name="知识库列表查询工具：list_knowledge_bases", args={})

    try:
        kb = get_knowledge_base()
        info = kb.list_collections()
        collections = info.get("collections", [])
        if not collections:
            out = "当前本地知识库暂无可用文档，请先运行知识同步脚本构建索引。"
            monitor.report_tool_result("知识库列表查询工具：list_knowledge_bases", output_summary=out)
            return out

        lines = [f"当前检索模式: {info.get('retrieval_mode', 'bm25_only')}"]
        for col in collections:
            lines.append(
                f"- 知识库名称: {col['kb_name']} | 文档数: {col['doc_count']} | "
                f"分块数: {col['chunk_count']} | 简介: {col['description']}"
            )
        out = "\n".join(lines)
        monitor.report_tool_result("知识库列表查询工具：list_knowledge_bases", output_summary=out)
        return out
    except Exception as exc:
        err = f"查询知识库列表失败：{str(exc)}"
        monitor.report_tool_result("知识库列表查询工具：list_knowledge_bases", output_summary=err, error=err)
        return err


@tool
def search_knowledge_base(
    kb_name: str,
    query: str,
    top_k: int = 5,
) -> str:
    """
    在本地技术知识库中执行混合检索（BM25 + 向量语义 + RRF 融合）。

    调用前建议先调用 list_knowledge_bases 确认可用知识库名称；
    若需要跨库检索，可将 kb_name 设为 "全部"。
    :param kb_name: 目标知识库名称（如 "AI与Agent"、"后端与计算机基础" 或 "全部"）
    :param query: 检索问题或技术关键词
    :param top_k: 返回的最相关片段数，默认 5
    :return: 包含来源文件路径、章节路径、检索模式与正文的检索结果
    """
    monitor.report_tool(
        tool_name="知识库混合检索工具：search_knowledge_base",
        args={"kb_name": kb_name, "query": query, "top_k": top_k},
    )

    try:
        kb = get_knowledge_base()
        result = kb.search(query=query, kb_name=kb_name, top_k=top_k)
        hits = result.get("hits", [])
        if not hits:
            out = (
                f"未在知识库 '{result.get('kb_name')}' 中检索到与 '{query}' 相关的内容"
                f"（检索模式: {result.get('retrieval_mode')}）。"
            )
            monitor.report_tool_result("知识库混合检索工具：search_knowledge_base", output_summary=out)
            return out

        blocks = [
            f"检索模式: {result['retrieval_mode']} | 检索范围: {result['kb_name']} | "
            f"候选分块数: {result['total_candidates']} | 命中数: {len(hits)}"
        ]
        for idx, hit in enumerate(hits, start=1):
            rank_info = f"BM25=#{hit.bm25_rank or '-'}, Vec=#{hit.vector_rank or '-'}"
            evidence_id = record_evidence(
                source_type="kb",
                source_ref=f"{hit.file_path} | {hit.section_path}",
                evidence=hit.content,
                claim=(
                    f"知识库({result['kb_name']})命中: "
                    f"{hit.file_path} | 章节: {hit.section_path}"
                ),
                tool_name="search_knowledge_base",
                file_path=hit.file_path,
            )
            if evidence_id:
                header = (
                    f"[证据ID: {evidence_id} | 来源: {hit.file_path} | 章节: {hit.section_path}]\n"
                    f"[模式: {result['retrieval_mode']} | RRF: {hit.rrf_score} ({rank_info})]"
                )
            else:
                header = (
                    f"[来源: {hit.file_path} | 章节: {hit.section_path} | "
                    f"模式: {result['retrieval_mode']} | RRF: {hit.rrf_score} ({rank_info})]"
                )
            blocks.append(f"\n--- 命中 {idx} ---\n{header}\n{hit.content}")
        out = "\n".join(blocks)
        monitor.report_tool_result("知识库混合检索工具：search_knowledge_base", output_summary=out)
        return out
    except Exception as exc:
        err = f"知识库检索失败：{str(exc)}"
        monitor.report_tool_result("知识库混合检索工具：search_knowledge_base", output_summary=err, error=err)
        return err
