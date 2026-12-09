"""
Tavily 网络搜索工具模块

封装 internet_search 工具，供网络搜索子智能体检索互联网公开信息。
工具接入统一超时与指数退避重试执行器，并将 Tavily 原始大响应精简为
受控的紧凑结构化结果，避免大网页正文直接撑爆 LLM 上下文。
"""

from __future__ import annotations

import json
import os
from typing import Any, Literal

from dotenv import load_dotenv
from langchain_core.tools import tool
from tavily import TavilyClient

from app.api.monitor import monitor
from app.governance.evidence_ledger import record_evidence
from app.governance.runtime_guard import (
    DEFAULT_RETRY_EXCEPTIONS,
    ToolTimeoutError,
    get_tavily_max_result_chars,
    run_with_timeout_and_retry,
    truncate_text_with_notice,
)

try:
    from requests.exceptions import RequestException as _RequestsException
except ImportError:
    _RequestsException = None

try:
    from tavily.errors import TimeoutError as _TavilyTimeoutError
except ImportError:
    _TavilyTimeoutError = None

load_dotenv()

DEFAULT_TAVILY_ITEM_MAX_CHARS = 1200


def _build_tavily_retry_exceptions() -> tuple[type[BaseException], ...]:
    exceptions: list[type[BaseException]] = list(DEFAULT_RETRY_EXCEPTIONS)
    if _RequestsException is not None:
        exceptions.append(_RequestsException)
    if _TavilyTimeoutError is not None:
        exceptions.append(_TavilyTimeoutError)
    return tuple(dict.fromkeys(exceptions))


TAVILY_RETRY_EXCEPTIONS: tuple[type[BaseException], ...] = (
    _build_tavily_retry_exceptions()
)

# 懒加载 Tavily 客户端：避免未配置 TAVILY_API_KEY 时在模块导入阶段报错
_tavily_client: TavilyClient | None = None


def _get_tavily_client() -> TavilyClient:
    global _tavily_client
    if _tavily_client is None:
        api_key = os.getenv("TAVILY_API_KEY", "").strip()
        if not api_key:
            raise ValueError("未配置 TAVILY_API_KEY，无法执行网络搜索。")
        _tavily_client = TavilyClient(api_key=api_key)
    return _tavily_client


def _clip_text(text: str, max_chars: int) -> tuple[str, bool]:
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_chars:
        return cleaned, False
    if max_chars <= 3:
        return cleaned[: max(0, max_chars)], True
    return cleaned[: max_chars - 3].rstrip() + "...", True


def _serialize_size(payload: dict[str, Any]) -> int:
    return len(json.dumps(payload, ensure_ascii=False))


def compact_tavily_response(
    raw_res: Any,
    *,
    query: str,
    max_total_chars: int | None = None,
    max_item_chars: int = DEFAULT_TAVILY_ITEM_MAX_CHARS,
) -> dict[str, Any] | str:
    """
    将 Tavily 原始返回结果精简为紧凑结构化字典，严格受 max_total_chars 管控。

    - 剥离 raw_content、images、response_time、request_id、favicon 等冗余大字段；
    - 每条结果仅保留 title、url、content、score 四个核心字段并限制单条摘要长度；
    - 整体 JSON 序列化字符数超过上限时自动压缩单条内容或裁剪尾部条目。
    """
    budget = (
        get_tavily_max_result_chars()
        if max_total_chars is None
        else int(max_total_chars)
    )
    if budget <= 0:
        raise ValueError("max_total_chars 必须大于 0")

    if not isinstance(raw_res, dict):
        return truncate_text_with_notice(
            str(raw_res), budget, source_label="Tavily 搜索结果"
        )

    raw_items = [
        item for item in raw_res.get("results", []) if isinstance(item, dict)
    ]
    total_results = len(raw_items)
    resolved_query = str(raw_res.get("query") or query).strip()

    item_limit = max(60, min(max_item_chars, budget))
    truncated = False

    def _build_items(items: list[dict[str, Any]], content_limit: int) -> tuple[list[dict[str, Any]], bool]:
        built: list[dict[str, Any]] = []
        any_clipped = False
        for item in items:
            title, title_clipped = _clip_text(str(item.get("title") or ""), 200)
            url = str(item.get("url") or "").strip()
            raw_snippet = str(item.get("content") or "").strip()
            if not raw_snippet and item.get("raw_content"):
                raw_snippet = str(item.get("raw_content") or "").strip()
            content, content_clipped = _clip_text(raw_snippet, content_limit)

            score_val = item.get("score")
            score: float | None = None
            if isinstance(score_val, (int, float)):
                score = round(float(score_val), 4)

            if title_clipped or content_clipped or bool(item.get("raw_content")):
                any_clipped = True

            built.append(
                {
                    "title": title,
                    "url": url,
                    "content": content,
                    "score": score,
                }
            )
        return built, any_clipped

    def _make_payload(
        items: list[dict[str, Any]],
        *,
        is_truncated: bool,
        dropped_count: int = 0,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "query": resolved_query,
            "total_results": total_results,
            "returned_results": len(items),
            "results": items,
        }
        if is_truncated:
            payload["truncated"] = True
            if dropped_count > 0:
                payload["notice"] = (
                    f"结果已按 {budget} 字符上限精简，保留前 {len(items)}/{total_results} 条摘要。"
                )
            else:
                payload["notice"] = f"结果摘要已按 {budget} 字符上限精简。"
        return payload

    compact_items, any_clipped = _build_items(raw_items, item_limit)
    truncated = any_clipped
    payload = _make_payload(compact_items, is_truncated=truncated)

    if _serialize_size(payload) <= budget:
        return payload

    # 第一阶段：保持条目数量，逐步收缩每条 content 字符上限
    truncated = True
    current_limit = item_limit
    while current_limit > 60 and compact_items:
        current_limit = max(60, current_limit // 2)
        compact_items, _ = _build_items(raw_items, current_limit)
        payload = _make_payload(compact_items, is_truncated=True)
        if _serialize_size(payload) <= budget:
            return payload

    # 第二阶段：从末尾减少条目数量，确保保留排名靠前的高分结果
    kept_raw = list(raw_items)
    while kept_raw:
        kept_raw.pop()
        compact_items, _ = _build_items(kept_raw, current_limit)
        dropped = total_results - len(compact_items)
        payload = _make_payload(
            compact_items, is_truncated=True, dropped_count=dropped
        )
        if _serialize_size(payload) <= budget:
            return payload

    # 极端小预算兜底：直接返回受控截断文本
    return truncate_text_with_notice(
        json.dumps(payload, ensure_ascii=False),
        budget,
        source_label="Tavily 搜索结果",
    )


# @tool 会把函数签名和 docstring 暴露给 DeepAgents，模型据此决定是否调用以及如何填参
@tool
def internet_search(
    query: str,
    topic: Literal["news", "finance", "general"] = "general",
    max_results: int = 5,
    include_raw_content: bool = False,
):
    """
    根据用户问题检索互联网公开信息

    注意：本工具只用于外部公开网页、官方文档、最新技术进展等信息，不用于查询业务数据库或本地私有知识库
    :param query: 搜索关键词或自然语言问题
    :param topic: 搜索主题，可选 news、finance、general
    :param max_results: 返回的最大结果数
    :param include_raw_content: 是否请求网页原文参与摘要提取；返回结果始终受控精简
    :return: 精简后的结构化搜索结果（仅保留 title、url、content、score），或中文错误提示
    """
    # 工具内部埋点比外层 stream 解析更直接：只要工具被调用，前端就能看到本次搜索参数
    monitor.report_tool(
        tool_name="网络搜索工具",
        args={
            "query": query,
            "topic": topic,
            "max_results": max_results,
            "include_raw_content": include_raw_content,
        },
    )

    try:
        client = _get_tavily_client()
        raw_res = run_with_timeout_and_retry(
            lambda: client.search(
                query=query,
                topic=topic,
                max_results=max_results,
                include_raw_content=include_raw_content,
            ),
            retry_exceptions=TAVILY_RETRY_EXCEPTIONS,
            tool_name="internet_search",
        )
        compact_res = compact_tavily_response(raw_res, query=query)

        if isinstance(compact_res, dict):
            budget = get_tavily_max_result_chars()
            results = compact_res.get("results", [])
            enriched = False
            for item in results:
                title = str(item.get("title") or "").strip()
                url = str(item.get("url") or "").strip()
                content = str(item.get("content") or "").strip()
                source_ref = (
                    f"{title} | {url}"
                    if title and url
                    else (url or title or query)
                )
                evidence_id = record_evidence(
                    source_type="web",
                    source_ref=source_ref,
                    evidence=content,
                    claim=(
                        f"网络搜索({query})命中: {title}"
                        if title
                        else f"网络搜索({query})"
                    ),
                    tool_name="internet_search",
                    url=url or None,
                )
                if evidence_id:
                    item["evidence_id"] = evidence_id
                    item["citation"] = (
                        f"[证据ID: {evidence_id} | 来源: {title} | URL: {url}]"
                        if url
                        else f"[证据ID: {evidence_id} | 来源: {title or query}]"
                    )
                    enriched = True

            # 注入证据编号与引用标签后，若超出总字符预算则压缩单条 content 保底不越界
            if enriched and _serialize_size(compact_res) > budget:
                compact_res["truncated"] = True
                for item in results:
                    if _serialize_size(compact_res) <= budget:
                        break
                    overflow = _serialize_size(compact_res) - budget
                    cur_content = str(item.get("content") or "")
                    target_len = max(40, len(cur_content) - overflow - 16)
                    item["content"], _ = _clip_text(cur_content, target_len)
                while results and _serialize_size(compact_res) > budget:
                    results.pop()
                    compact_res["returned_results"] = len(results)
                    compact_res["notice"] = (
                        f"结果已按 {budget} 字符上限精简，"
                        f"保留前 {len(results)}/{compact_res.get('total_results', len(results))} 条摘要。"
                    )

            summary_lines = [
                f"results={len(results)}/{compact_res.get('total_results', len(results))}"
            ]
            for item in results:
                eid = str(item.get("evidence_id") or "").strip()
                eid_prefix = f"[{eid}] " if eid else ""
                title = str(item.get("title") or "").strip()
                url = str(item.get("url") or "").strip()
                snippet = str(item.get("content") or "").strip()[:300]
                summary_lines.append(f"- {eid_prefix}{title} ({url}): {snippet}")
            monitor.report_tool_result(
                "网络搜索工具",
                output_summary="\n".join(summary_lines),
            )
        else:
            monitor.report_tool_result(
                "网络搜索工具",
                output_summary=str(compact_res)[:4000],
            )
        return compact_res
    except ToolTimeoutError as exc:
        err = f"网络搜索超时（重试后仍未响应）：{str(exc)}"
        monitor.report_tool_result("网络搜索工具", output_summary=err, error=err)
        return err
    except Exception as exc:
        err = f"网络搜索失败：{str(exc)}"
        monitor.report_tool_result("网络搜索工具", output_summary=err, error=err)
        return err


if __name__ == "__main__":
    from pprint import pprint

    # 本地调试入口：直接运行本文件可验证 TAVILY_API_KEY 和 Tavily API 是否可用
    pprint(
        internet_search.invoke(
            {"query": "2026中国法定节假日放假安排表，我天天都想要放假"}
        )
    )
