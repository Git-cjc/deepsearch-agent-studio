"""三级意图路由模块（L0 硬规则 -> L1 semantic-router 向量快筛 -> L2 轻量 LLM 兜底）。

实现说明（基于实测 semantic-router==1.3.1）：
- semantic-router 1.3.1 提供 `Route`、`IndexedRouter`、`LocalIndex` 与 `DenseEncoder`；
- 本模块通过继承 `DenseEncoder` 封装项目现有 `app.rag.embeddings.EmbeddingClient`
  （复用 `EMBEDDING_BASE_URL` / `EMBEDDING_API_KEY` / `EMBEDDING_MODEL=BAAI/bge-m3`），
  并将 5 类路由的锚点向量与样例签名持久化到 `semantic_router_cache.json`，
  重启时直接填充 `LocalIndex` 并以 `routes=()` 构造 `IndexedRouter`，实现零 API 开销毫秒级加载。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

from dotenv import find_dotenv, load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field, PrivateAttr
from semantic_router import Route
from semantic_router.encoders import DenseEncoder
from semantic_router.index import LocalIndex
from semantic_router.routers import IndexedRouter

import app.core.config as app_config
from app.agent.llm import create_llm
from app.rag.embeddings import EmbeddingClient
from app.routing.schemas import (
    INTENT_TO_SUBAGENT,
    ROUTE_INTENT_LABELS,
    ROUTE_SOURCE_LABELS,
    RouteDecision,
    RouteIntent,
)

load_dotenv(find_dotenv())

logger = logging.getLogger(__name__)

_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"0", "false", "no", "off"}
_CACHE_SCHEMA_VERSION = 1

_DEFAULT_CACHE_PATH = str(
    Path(__file__).resolve().parents[1] / "kb_index" / "semantic_router_cache.json"
)

# ---------------------------------------------------------------------------
# L0 硬规则正则表
# ---------------------------------------------------------------------------

_FILE_EXPORT_RE = re.compile(
    r"(?:"
    r"(?:生成|导出|保存|输出|落盘|整理成|整理为|汇总成|汇总为|写成|撰写成|制作成|制作)"
    r"[^\n。！？!?]{0,20}"
    r"(?:markdown|\.md\b|md\s*文件|md\s*格式|pdf|研报文件|报告文件|调研报告|分析报告|综述报告|文档文件)"
    r"|"
    r"(?:导出|保存为|输出为)\s*(?:markdown|\.md\b|md|pdf)"
    r"|"
    r"(?:markdown|\.md\b|pdf)\s*(?:格式)?(?:研报|报告|文档|文件)\s*(?:导出|保存|生成|输出)"
    r")",
    re.IGNORECASE,
)

_DB_SOURCE_RE = re.compile(
    r"(?:数据库|业务库|题库|考频|考题统计|面试题统计|面经统计|大厂高频|大厂统计|"
    r"高频算法题|高频面试题|高频题|mysql\s*(?:业务库|数据库|数据表|表|查询)|sql\s*查询|数据表|查表|出现次数|hot\s*100)",
    re.IGNORECASE,
)

_KB_SOURCE_RE = re.compile(
    r"(?:知识库|本地笔记|个人笔记|技术笔记|我的笔记|笔记里|笔记中|本地文档|本地资料|归档笔记)",
    re.IGNORECASE,
)

_WEB_SOURCE_RE = re.compile(
    r"(?:联网|网络搜索|上网查|上网搜|互联网资料|最新动态|最新进展|最新发布|近期发布|"
    r"前沿论文|最新论文|公开资料|新闻动态|官方公告|实时搜索|tavily)",
    re.IGNORECASE,
)

_EXPLICIT_KB_AGENT_RE = re.compile(
    r"(?:(?:使用|调用|让|找|交给|通过|派发给|委派给)\s*知识库(?:助手|工具|智能体)|知识库助手)",
    re.IGNORECASE,
)
_EXPLICIT_DB_AGENT_RE = re.compile(
    r"(?:(?:使用|调用|让|找|交给|通过|派发给|委派给)\s*(?:数据库查询助手|数据库助手|数据库工具|sql\s*助手)|数据库查询助手)",
    re.IGNORECASE,
)
_EXPLICIT_WEB_AGENT_RE = re.compile(
    r"(?:(?:使用|调用|让|找|交给|通过|派发给|委派给)\s*(?:网络搜索助手|网络搜索工具|联网搜索助手|联网搜索工具|搜索助手)|网络搜索助手|网络搜索工具)",
    re.IGNORECASE,
)

_PUNCT_STRIP_RE = re.compile(r"[\s,，。\.!！?？~～、；;：:\-—…\"'“”‘’()（）\[\]【】]+")
_PURE_GREETING_RE = re.compile(
    r"^(?:"
    r"(?:你好|您好|嗨|哈喽|hello|hi|hey|早上好|下午好|晚上好)(?:啊|呀|哈|哇|呢|吗)?"
    r"|(?:非常|多|太)?(?:谢谢|感谢)(?:你|您|啦|了|呀)?"
    r"|(?:在吗|在不在|你好在吗)"
    r"|(?:请问)?(?:你是谁|你叫什么|你能做什么|你可以做什么|你能干嘛|你有什么功能|能做什么)"
    r")$",
    re.IGNORECASE,
)

_FOLLOWUP_PRONOUN_RE = re.compile(
    r"(?:刚才|刚刚|上面|上述|前面|前述|上一轮|上一个|上文|这个|那个|这些|那些|"
    r"继续|接着|展开讲讲|展开说说|再补充|补充一下|结合上述|基于上面|基于前面|沿用之前|进一步展开)",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# L1 语义路由 5 类中文 + 技术锚点样例（每类 14 条）
# ---------------------------------------------------------------------------

ROUTE_UTTERANCES: dict[RouteIntent, list[str]] = {
    "direct_chat": [
        "你好，请问你是谁，能帮我做什么",
        "谢谢你的帮助，回答很清晰",
        "什么是时间复杂度 O(n log n)，简单举例说明",
        "Python 中列表和元组有什么区别",
        "用通俗的话解释一下什么是幂等性",
        "HTTP 状态码 401 和 403 分别代表什么意思",
        "帮我把这段中文润色得更专业简洁一些",
        "快速解释一下进程和线程的核心区别",
        "SQL 中的 INNER JOIN 和 LEFT JOIN 概念区别是什么",
        "什么是 CAP 定理，三句话概括一下",
        "Git rebase 和 merge 的基本区别是什么",
        "帮我写一个 Python 装饰器统计函数执行时间",
        "解释一下 RESTful API 的常见设计规范",
        "TCP 三次握手的基本流程是什么",
    ],
    "single_db": [
        "统计一下字节跳动和阿里巴巴最常考的高频算法题 Top 5",
        "查一下 2026 年各大厂面试考频最高的算法题排行榜",
        "帮我从题库统计腾讯后端面试最常问的高频题有哪些",
        "查询业务数据库中各公司面试题数量分布和占比",
        "统计美团和字节近一年考察频率最高的前十道算法题",
        "查一下数据库里按公司和难度分组的算法题统计结果",
        "哪些大厂最喜欢考动态规划和二叉树相关题目，给出考频统计",
        "按出现次数倒序列出题库中热度最高的面试原题",
        "统计各个岗位方向在题库中的高频考点 Top 10",
        "查询数据库表中阿里巴巴和百度共同高频考察的题目列表",
        "帮我统计一下去年到今年各家大厂最常考的算法题榜单",
        "查一下题库中某家公司一面二面最容易遇到的高频题排名",
        "从业务数据库查询面试题的考频趋势与公司维度汇总",
        "统计一下后端开发岗最常被考到的高频算法与八股题数量",
    ],
    "single_kb": [
        "回顾一下本地笔记中 Redis 持久化机制与渐进式 Rehash 流程",
        "在我的知识库笔记里查找 MySQL InnoDB 事务隔离级别与 MVCC 机制",
        "检索本地知识库中关于 Redis 缓存穿透击穿雪崩的整理笔记",
        "查一下知识库文档里记录的操作系统内存管理与虚拟内存知识点",
        "帮我翻一下本地笔记中关于分布式锁与消息队列可靠性投递的总结",
        "在本地技术笔记里找一下计网拥塞控制和滑动窗口的要点回顾",
        "回顾一下知识库里整理的 B+ 树索引与聚簇索引底层结构",
        "从我的本地文档中检索 LangGraph Checkpoint 与状态持久化说明",
        "查一下个人知识库里关于 JVM 垃圾回收器与内存分代的复习资料",
        "帮我看看知识库中记录的 Kafka 分区副本与高可用原理笔记",
        "在本地知识库里检索关于 RAG 混合检索与重排序的设计要点",
        "翻一下我的本地笔记，回顾一下 Redis 底层数据结构与淘汰策略",
        "查找本地整理的系统设计笔记里关于限流熔断降级的实现方案",
        "帮我从本地知识库里提取 MySQL 锁机制与死锁排查的复习要点",
    ],
    "single_web": [
        "搜索一下 OpenAI 近期发布的最新 Agent 开发框架与官方动态",
        "联网搜索 Anthropic 最近发布的 Claude 新模型与工具能力更新",
        "搜索一下最近开源社区最火的 AI Agent 框架和最新进展",
        "查一下 LangGraph 和 DeepAgents 最新版本带来了哪些新特性",
        "帮我搜一下近期大模型推理优化和 Context Engineering 的前沿论文",
        "联网查询最新发布的通义千问 Qwen 模型定价和上下文窗口信息",
        "搜索今年 MCP 协议生态的最新官方规范与主流支持工具",
        "查一下最近科技圈关于 AI Coding Agent 的最新行业新闻动态",
        "帮我上网查一下硅谷各大 AI 实验室近期开源的新框架发布公告",
        "搜索一下最新一篇关于多智能体协作架构的技术博客和评测报告",
        "查一下近期主流向量数据库和语义路由开源项目的版本更新动态",
        "联网检索 2026 年大模型记忆系统 Mem0 和 Zep 的最新官方对比资料",
        "搜一下最新发布的 DeepSeek 模型技术报告里的核心架构亮点",
        "查一下当前业界关于 Agent 评测框架最新的社区讨论和最佳实践",
    ],
    "deep_research": [
        "结合本地笔记、大厂考频数据和最新公开资料做一份全面技术综述",
        "请多维度深入调研主流 Agent 记忆架构，横向对比优缺点并给出选型建议",
        "综合题库考频统计和知识库原理笔记，为我制定一份系统的后端面试冲刺调研方案",
        "全面分析多智能体系统的上下文工程演进，结合前沿论文与本地资料做深度对比研究",
        "请交叉验证数据库统计结果与最新行业报告，深度拆解高并发架构演进趋势",
        "对 RAG、长上下文与 Agentic Search 进行深度对比调研，输出结构化评估结论",
        "结合我的个人知识库和最新互联网资料，做一次完整的分布式存储选型深度分析",
        "帮我系统性调研大模型路由架构，对比规则、语义向量与模型分类并给出落地评估",
        "把题库高频考点、本地技术文档和最新社区最佳实践串联起来，做一份全景深度分析",
        "针对企业级 AI 搜索系统的可观测性与成本治理，展开多来源深度研究与方案对比",
        "综合多个渠道的信息，深入剖析国内外主流大模型 API 缓存机制与成本优化策略",
        "请开展一次完整的深度研究，系统梳理近两年 Agent Planning 与 Tool Use 的范式变化",
        "对比分析本地知识库方案与前沿开源检索框架，给出一份带证据引用的深度调研",
        "结合内部数据统计与外部最新动态，全面评估不同技术路线的性能瓶颈与演进方向",
    ],
}

# ---------------------------------------------------------------------------
# L2 轻量 LLM 路由结构化输出与提示词
# ---------------------------------------------------------------------------

_L2_SYSTEM_PROMPT = """你是 DeepSearch 多智能体系统的前置意图路由器。请根据用户当前问题和可选的历史对话摘要，将意图精准分类为以下 5 类之一：

1. direct_chat：礼貌寒暄、系统能力询问、通用概念解释、简单代码片段或润色，无需查询数据库、本地知识库或互联网。
2. single_db：只需要查询本地 MySQL 业务数据库（如面试题库、大厂考频统计、公司/岗位高频算法题排名、数据聚合）即可完成。
3. single_kb：只需要检索本地个人知识库/Markdown 技术笔记（如 Redis/MySQL/计网/分布式/Agent 笔记复习）即可完成。
4. single_web：只需要联网搜索外部实时信息（如最新新闻动态、框架发布、前沿论文、官方公告、价格变动）即可完成。
5. deep_research：需要综合多个数据源交叉验证、深度调研对比、方案选型、导出报告文件，或基于上文结论再叠加新数据源做深入展开。

分类原则：
- 当用户使用“刚才/上面/这个/继续/展开说说”等指代词并结合新数据源或要求深入分析时，优先判为 deep_research；若明确只针对单一数据源追问，则判为对应 single_*。
- 拿不准时宁可判为 deep_research，避免漏掉必要检索来源。
- 必须严格输出 JSON 对象，包含字段：intent（上述 5 个枚举值之一）、confidence（0 到 1 之间浮点数）、reason（不超过 40 字的中文理由）。"""


class _LLMRouteOutput(BaseModel):
    intent: RouteIntent
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    reason: str = Field(default="轻量模型意图分类")


# ---------------------------------------------------------------------------
# 动态配置读取（兼容 SimpleNamespace settings mock 与 monkeypatch.setenv）
# ---------------------------------------------------------------------------


def _get_settings() -> Any:
    return getattr(app_config, "settings", None)


def _get_bool_setting(env_name: str, settings_attr: str, default: bool) -> bool:
    raw = os.getenv(env_name)
    if raw is not None and raw.strip():
        normalized = raw.strip().lower()
        if normalized in _TRUE_VALUES:
            return True
        if normalized in _FALSE_VALUES:
            return False
    settings_obj = _get_settings()
    if settings_obj is not None:
        val = getattr(settings_obj, settings_attr, None)
        if isinstance(val, bool):
            return val
    return default


def _get_float_setting(env_name: str, settings_attr: str, default: float) -> float:
    raw = os.getenv(env_name)
    if raw is not None and raw.strip():
        try:
            return float(raw.strip())
        except ValueError:
            logger.warning("环境变量 %s=%r 非法，回退默认值 %s", env_name, raw, default)
    settings_obj = _get_settings()
    if settings_obj is not None:
        val = getattr(settings_obj, settings_attr, None)
        if val is not None:
            try:
                return float(val)
            except (TypeError, ValueError):
                pass
    return default


def _get_str_setting(env_name: str, settings_attr: str, default: str) -> str:
    raw = os.getenv(env_name)
    if raw is not None and raw.strip():
        return raw.strip()
    settings_obj = _get_settings()
    if settings_obj is not None:
        val = getattr(settings_obj, settings_attr, None)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return default


def is_intent_routing_enabled() -> bool:
    """是否开启前置三级意图路由（默认开启）。"""
    return _get_bool_setting("ENABLE_INTENT_ROUTING", "enable_intent_routing", True)


def is_semantic_router_enabled() -> bool:
    """是否开启 L1 semantic-router 向量快筛（默认开启）。"""
    return _get_bool_setting("ENABLE_SEMANTIC_ROUTER", "enable_semantic_router", True)


def resolve_planner_model_name() -> str:
    """解析 L2 路由与显式规划使用的轻量模型名。"""
    for env_name in ("PLANNER_LLM_MODEL", "SUBAGENT_LLM_MODEL", "LLM_MODEL"):
        val = os.getenv(env_name, "").strip()
        if val:
            return val
    settings_obj = _get_settings()
    if settings_obj is not None:
        val = getattr(settings_obj, "planner_llm_model", None)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return "qwen-flash"


def _resolve_semantic_router_threshold() -> float:
    return _get_float_setting(
        "SEMANTIC_ROUTER_THRESHOLD", "semantic_router_threshold", 0.72
    )


def _resolve_semantic_router_margin() -> float:
    return _get_float_setting("SEMANTIC_ROUTER_MARGIN", "semantic_router_margin", 0.06)


def _resolve_semantic_router_cache_path() -> Path:
    raw = _get_str_setting(
        "SEMANTIC_ROUTER_CACHE_PATH",
        "semantic_router_cache_path",
        _DEFAULT_CACHE_PATH,
    )
    return Path(raw).expanduser()


# ---------------------------------------------------------------------------
# L1 semantic-router 封装（自定义 DenseEncoder + 本地向量缓存）
# ---------------------------------------------------------------------------


class ProjectEmbeddingEncoder(DenseEncoder):
    """复用项目 EmbeddingClient 的 semantic-router DenseEncoder 子类。"""

    type: str = "openai_compatible"
    base_url: str
    api_key: str
    batch_size: int = 10
    _client: EmbeddingClient | None = PrivateAttr(default=None)

    def _get_client(self) -> EmbeddingClient:
        if self._client is None:
            self._client = EmbeddingClient(
                base_url=self.base_url,
                api_key=self.api_key,
                model=self.name,
            )
        return self._client

    def __call__(self, docs: list[Any]) -> list[list[float]]:
        texts = [str(doc) for doc in docs]
        if not texts:
            return []
        matrix = self._get_client().embed_texts(texts, batch_size=self.batch_size)
        return matrix.tolist()

    async def acall(self, docs: list[Any]) -> list[list[float]]:
        return await asyncio.to_thread(self.__call__, docs)


_router_lock = threading.Lock()
_cached_router: IndexedRouter | None = None
_cached_router_key: tuple[str, str, str, str, str] | None = None


def reset_intent_router() -> None:
    """重置内存中的 L1 语义路由器单例（常用于配置变更或单元测试隔离）。"""
    global _cached_router, _cached_router_key
    with _router_lock:
        _cached_router = None
        _cached_router_key = None


def _build_route_objects() -> list[Route]:
    return [
        Route(
            name=intent,
            utterances=list(utterances),
            description=ROUTE_INTENT_LABELS.get(intent, intent),
        )
        for intent, utterances in ROUTE_UTTERANCES.items()
    ]


def _compute_route_signature(model: str, routes: list[Route]) -> str:
    payload = {
        "version": _CACHE_SCHEMA_VERSION,
        "embedding_model": model,
        "routes": [(r.name, [str(u) for u in r.utterances]) for r in routes],
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _try_load_cached_index(cache_path: Path, expected_signature: str) -> LocalIndex | None:
    if not cache_path.is_file():
        return None
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("signature") != expected_signature:
            return None
        routes = data.get("routes")
        utterances = data.get("utterances")
        embeddings = data.get("embeddings")
        if (
            not isinstance(routes, list)
            or not isinstance(utterances, list)
            or not isinstance(embeddings, list)
            or not routes
            or not (len(routes) == len(utterances) == len(embeddings))
        ):
            return None
        local_index = LocalIndex()
        local_index.add(
            embeddings=embeddings,
            routes=[str(r) for r in routes],
            utterances=[str(u) for u in utterances],
        )
        return local_index
    except Exception as exc:
        logger.warning("读取语义路由向量缓存失败 (%s)，将重新编码: %s", cache_path, exc)
        return None


def _save_cached_index(
    cache_path: Path,
    *,
    signature: str,
    embedding_model: str,
    local_index: LocalIndex,
) -> None:
    if (
        local_index.index is None
        or local_index.routes is None
        or local_index.utterances is None
    ):
        return
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": _CACHE_SCHEMA_VERSION,
            "signature": signature,
            "embedding_model": embedding_model,
            "routes": [str(r) for r in local_index.routes.tolist()],
            "utterances": [str(u) for u in local_index.utterances.tolist()],
            "embeddings": local_index.index.tolist(),
        }
        tmp_path = cache_path.with_suffix(f"{cache_path.suffix}.tmp.{os.getpid()}")
        tmp_path.write_text(
            json.dumps(payload, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(tmp_path, cache_path)
    except Exception as exc:
        logger.warning("写入语义路由向量缓存失败 (%s): %s", cache_path, exc)


def _get_or_build_semantic_router() -> IndexedRouter | None:
    """获取或构建 L1 IndexedRouter；未配置 Embedding 密钥时返回 None。"""
    global _cached_router, _cached_router_key

    base_url = os.getenv("EMBEDDING_BASE_URL", "").strip()
    api_key = os.getenv("EMBEDDING_API_KEY", "").strip()
    model = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3").strip() or "BAAI/bge-m3"
    if not (base_url and api_key and model):
        return None

    try:
        batch_size = max(1, int(os.getenv("EMBEDDING_BATCH_SIZE", "10").strip() or "10"))
    except ValueError:
        batch_size = 10

    routes = _build_route_objects()
    signature = _compute_route_signature(model, routes)
    cache_path = _resolve_semantic_router_cache_path()
    cache_key = (signature, str(cache_path), base_url, api_key, model)

    with _router_lock:
        if _cached_router is not None and _cached_router_key == cache_key:
            return _cached_router

        encoder = ProjectEmbeddingEncoder(
            name=model,
            base_url=base_url,
            api_key=api_key,
            batch_size=batch_size,
        )
        total_utterances = sum(len(r.utterances) for r in routes)
        top_k = max(200, total_utterances)

        cached_index = _try_load_cached_index(cache_path, signature)
        if cached_index is not None:
            router = IndexedRouter(
                encoder=encoder,
                routes=(),
                index=cached_index,
                top_k=top_k,
                aggregation="max",
            )
        else:
            local_index = LocalIndex()
            router = IndexedRouter(
                encoder=encoder,
                routes=routes,
                index=local_index,
                top_k=top_k,
                aggregation="max",
            )
            _save_cached_index(
                cache_path,
                signature=signature,
                embedding_model=model,
                local_index=local_index,
            )

        _cached_router = router
        _cached_router_key = cache_key
        return router


# ---------------------------------------------------------------------------
# L0 / L1 / L2 执行逻辑
# ---------------------------------------------------------------------------


def _evaluate_l0_rules(
    query: str,
    *,
    has_uploaded_files: bool,
) -> tuple[RouteDecision | None, bool]:
    """执行 L0 硬规则。返回 `(decision, skip_l1)`。"""
    if has_uploaded_files:
        return (
            RouteDecision(
                intent="deep_research",
                source="rule_l0",
                confidence=1.0,
                reason="检测到用户上传文件，进入主智能体深度研搜与文件分析链路",
                latency_ms=0,
            ),
            False,
        )

    text = (query or "").strip()
    if not text:
        return (
            RouteDecision(
                intent="direct_chat",
                source="rule_l0",
                confidence=1.0,
                reason="输入为空，交由主智能体直接回应",
                latency_ms=0,
            ),
            False,
        )

    if _FILE_EXPORT_RE.search(text):
        return (
            RouteDecision(
                intent="deep_research",
                source="rule_l0",
                confidence=1.0,
                reason="检测到明确 Markdown/PDF 文件导出需求，走主智能体完整研搜链路",
                latency_ms=0,
            ),
            False,
        )

    matched_sources: list[str] = []
    if _DB_SOURCE_RE.search(text):
        matched_sources.append("数据库")
    if _KB_SOURCE_RE.search(text):
        matched_sources.append("知识库")
    if _WEB_SOURCE_RE.search(text):
        matched_sources.append("网络搜索")

    if len(matched_sources) >= 2:
        return (
            RouteDecision(
                intent="deep_research",
                source="rule_l0",
                confidence=0.95,
                reason=f"同时命中多个数据源关键词（{' + '.join(matched_sources)}），进入深度多源研搜",
                latency_ms=0,
            ),
            False,
        )

    explicit_hits: list[RouteIntent] = []
    if _EXPLICIT_KB_AGENT_RE.search(text):
        explicit_hits.append("single_kb")
    if _EXPLICIT_DB_AGENT_RE.search(text):
        explicit_hits.append("single_db")
    if _EXPLICIT_WEB_AGENT_RE.search(text):
        explicit_hits.append("single_web")

    if len(explicit_hits) > 1:
        return (
            RouteDecision(
                intent="deep_research",
                source="rule_l0",
                confidence=0.95,
                reason="明确点名多个专业助手，进入主智能体协同研搜",
                latency_ms=0,
            ),
            False,
        )

    if len(explicit_hits) == 1:
        intent = explicit_hits[0]
        subagent = INTENT_TO_SUBAGENT[intent]
        return (
            RouteDecision(
                intent=intent,
                source="rule_l0",
                confidence=0.96,
                reason=f"用户显式点名「{subagent}」且不涉及多源或文件导出",
                target_subagent=subagent,
                latency_ms=0,
            ),
            False,
        )

    cleaned = _PUNCT_STRIP_RE.sub("", text)
    if cleaned and len(cleaned) <= 12 and _PURE_GREETING_RE.match(cleaned):
        return (
            RouteDecision(
                intent="direct_chat",
                source="rule_l0",
                confidence=0.98,
                reason="命中极短寒暄/能力问候规则，直接轻量作答",
                latency_ms=0,
            ),
            False,
        )

    if _FOLLOWUP_PRONOUN_RE.search(text):
        return None, True

    return None, False


def _run_l1_semantic_router(
    query: str,
) -> tuple[RouteDecision | None, list[dict[str, Any]]]:
    """执行 L1 semantic-router 向量语义快筛。返回 `(decision_or_none, top_candidates)`。"""
    if not is_semantic_router_enabled():
        return None, []

    started = time.perf_counter()
    try:
        router = _get_or_build_semantic_router()
        if router is None:
            return None, []

        choices = router(query, limit=None, threshold=-1.0)
        if not isinstance(choices, list):
            choices = [choices] if choices is not None else []

        scored: list[tuple[str, float]] = []
        for choice in choices:
            name = getattr(choice, "name", None)
            score = getattr(choice, "confidence", None)
            if name and score is not None:
                scored.append((str(name), float(score)))
        scored.sort(key=lambda item: item[1], reverse=True)

        if not scored:
            return None, []

        top_candidates = [
            {"route": name, "score": round(score, 4)} for name, score in scored[:3]
        ]

        top1_name, top1_score = scored[0]
        top2_score = scored[1][1] if len(scored) > 1 else 0.0
        margin = top1_score - top2_score
        threshold = _resolve_semantic_router_threshold()
        min_margin = _resolve_semantic_router_margin()
        elapsed_ms = int(round((time.perf_counter() - started) * 1000))

        if (
            top1_name in ROUTE_INTENT_LABELS
            and top1_score >= threshold
            and margin >= min_margin
        ):
            clamped_conf = max(0.0, min(1.0, top1_score))
            return (
                RouteDecision(
                    intent=top1_name,  # type: ignore[arg-type]
                    source="semantic_l1",
                    confidence=round(clamped_conf, 4),
                    reason=(
                        f"L1 语义快筛命中（相似度 {top1_score:.3f} ≥ {threshold:.2f}，"
                        f"领先次优 {margin:.3f} ≥ {min_margin:.2f}）"
                    ),
                    target_subagent=INTENT_TO_SUBAGENT.get(top1_name),
                    latency_ms=elapsed_ms,
                    top_candidates=top_candidates,
                ),
                top_candidates,
            )

        logger.debug(
            "L1 语义路由未达阈值回退 L2: top1=%s(%.4f), margin=%.4f, threshold=%.2f, min_margin=%.2f",
            top1_name,
            top1_score,
            margin,
            threshold,
            min_margin,
        )
        return None, top_candidates
    except Exception as exc:
        logger.warning("L1 语义路由执行异常，平滑回退 L2: %s", exc)
        return None, []


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """从模型自由文本输出中提取 JSON 对象，兼容 ```json 代码块包裹。"""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("空模型响应")
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        return json.loads(fenced.group(1))
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return json.loads(text[start : end + 1])
    return json.loads(text)


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return str(content or "")


def _run_l2_llm_router(
    query: str,
    *,
    recent_history: str = "",
    top_candidates: list[dict[str, Any]] | None = None,
    skip_l1_reason: bool = False,
) -> RouteDecision:
    """执行 L2 轻量 LLM 意图兜底分类；任何异常严格降级为 fallback + deep_research。"""
    started = time.perf_counter()
    candidates = list(top_candidates or [])
    user_parts = [f"当前用户问题：{query.strip()}"]
    if recent_history and recent_history.strip():
        user_parts.append(f"最近对话上下文摘要：\n{recent_history.strip()[:1200]}")
    if skip_l1_reason:
        user_parts.append("提示：检测到多轮指代或承接表达，请结合上下文准确判断是单源追问还是多源深研。")
    elif candidates:
        cand_desc = ", ".join(f"{c['route']}={c['score']}" for c in candidates)
        user_parts.append(f"语义候选参考分值：{cand_desc}")

    messages = [
        SystemMessage(content=_L2_SYSTEM_PROMPT),
        HumanMessage(content="\n\n".join(user_parts)),
    ]

    try:
        model_name = resolve_planner_model_name()
        llm = create_llm(
            model_name,
            role="subagent",
            streaming=False,
            stream_usage=False,
            temperature=0,
        )

        parsed: _LLMRouteOutput | None = None
        try:
            structured_llm = llm.with_structured_output(_LLMRouteOutput)
            result = structured_llm.invoke(messages)
            if isinstance(result, _LLMRouteOutput):
                parsed = result
            elif isinstance(result, dict):
                parsed = _LLMRouteOutput.model_validate(result)
        except Exception as struct_exc:
            logger.debug("L2 with_structured_output 失败，回退 JSON 文本解析: %s", struct_exc)

        if parsed is None:
            raw_resp = llm.invoke(messages)
            raw_text = _content_to_text(getattr(raw_resp, "content", raw_resp))
            data = _extract_json_object(raw_text)
            parsed = _LLMRouteOutput.model_validate(data)

        elapsed_ms = int(round((time.perf_counter() - started) * 1000))
        return RouteDecision(
            intent=parsed.intent,
            source="llm_l2",
            confidence=round(max(0.0, min(1.0, float(parsed.confidence))), 4),
            reason=parsed.reason.strip() or f"L2 轻量模型 ({model_name}) 综合语义与上下文判定",
            target_subagent=INTENT_TO_SUBAGENT.get(parsed.intent),
            latency_ms=elapsed_ms,
            top_candidates=candidates,
        )
    except Exception as exc:
        elapsed_ms = int(round((time.perf_counter() - started) * 1000))
        logger.warning("L2 轻量模型路由失败，触发安全降级: %s", exc)
        return RouteDecision(
            intent="deep_research",
            source="fallback",
            confidence=0.0,
            reason="路由服务降级，默认走主智能体完整链路",
            target_subagent=None,
            latency_ms=elapsed_ms,
            top_candidates=candidates,
        )


def route_intent(
    query: str,
    *,
    has_uploaded_files: bool = False,
    recent_history: str = "",
) -> RouteDecision:
    """执行三级意图路由：L0 硬规则 -> L1 semantic-router -> L2 轻量 LLM 兜底。"""
    l0_decision, skip_l1 = _evaluate_l0_rules(
        query, has_uploaded_files=has_uploaded_files
    )
    if l0_decision is not None:
        return l0_decision

    top_candidates: list[dict[str, Any]] = []
    if not skip_l1:
        l1_decision, top_candidates = _run_l1_semantic_router(query)
        if l1_decision is not None:
            return l1_decision

    return _run_l2_llm_router(
        query,
        recent_history=recent_history,
        top_candidates=top_candidates,
        skip_l1_reason=skip_l1,
    )


def format_route_hint_for_prompt(decision: RouteDecision) -> str:
    """将路由决策格式化为注入主智能体瞬态上下文的简洁中文提示块。"""
    intent_label = ROUTE_INTENT_LABELS.get(decision.intent, decision.intent)
    source_label = ROUTE_SOURCE_LABELS.get(decision.source, decision.source)
    conf_pct = int(round(decision.confidence * 100))

    if decision.intent == "direct_chat":
        guidance = "当前为轻量直答请求，请直接简洁准确地回答用户，无需委派任何子智能体。"
    elif decision.intent in INTENT_TO_SUBAGENT:
        target = decision.target_subagent or INTENT_TO_SUBAGENT[decision.intent]
        guidance = (
            f"当前为单源检索任务，请优先直接委派给「{target}」获取事实证据后汇总作答，"
            "除非结果明显不足，否则无需额外调度其他数据源。"
        )
    else:
        guidance = (
            "当前为深度多源研搜任务，请结合下方结构化执行规划（如有）合理并行调度相关子智能体，"
            "并在最终回答中严守证据引用规范。"
        )

    return (
        "【前置意图路由提示】\n"
        f"- 判定意图：{intent_label}（{decision.intent}）\n"
        f"- 路由来源：{source_label}（置信度 {conf_pct}%）\n"
        f"- 判定依据：{decision.reason}\n"
        f"- 执行建议：{guidance}"
    )


__all__ = [
    "ProjectEmbeddingEncoder",
    "ROUTE_UTTERANCES",
    "format_route_hint_for_prompt",
    "is_intent_routing_enabled",
    "is_semantic_router_enabled",
    "reset_intent_router",
    "resolve_planner_model_name",
    "route_intent",
]
