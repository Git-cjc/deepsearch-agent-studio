"""
跨会话长期记忆核心服务模块（基于 Mem0 + PostgreSQL pgvector）。

实测依据（mem0ai==2.2.1）：
1. 读取虚拟环境中 `mem0/vector_stores/pgvector.py`（`PGVector.search`）：
   底层 SQL 使用 `vector <=> %s::vector AS distance` 计算余弦距离，并在返回前显式执行
   `score=max(0.0, 1.0 - float(r[1]))`，因此 `PGVector.search` 返回的 `score` 已经是
   `[0.0, 1.0]` 区间内的余弦相似度（越大越相似），而非原始距离。
2. 读取 `mem0/memory/main.py`（`_search_vector_store`）与 `mem0/utils/scoring.py`
   （`score_and_rank`）：`Memory.search` 在语义相似度基础上融合 BM25 与实体加权，
   以 `semantic_score >= threshold` 过滤并按组合相似度 `[0.0, 1.0]` 降序返回。
   因此本模块不再做 `1 - score` 反转，统一裁剪到 `[0.0, 1.0]` 并按 `score >= min_score` 过滤。
3. 读取 `mem0/configs/base.py`（`MemoryConfig`）：`mem0ai==2.2.1` 使用 `custom_instructions`
   字段向 V3 抽取流水线注入自定义规则（`custom_fact_extraction_prompt` 会被忽略），
   且 `get_all` 的数量参数名为 `top_k`。
"""

from __future__ import annotations

import inspect
import logging
import os
import threading
from pathlib import Path
from typing import Any

from dotenv import find_dotenv, load_dotenv

# 在导入 mem0 之前默认关闭远程遥测，避免创建额外的 mem0migrations 向量表与外部上报请求
os.environ.setdefault("MEM0_TELEMETRY", "false")
load_dotenv(find_dotenv())

from mem0 import Memory

import app.core.config as app_config

logger = logging.getLogger(__name__)

_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"0", "false", "no", "off"}
_DEFAULT_ANSWER_MAX_CHARS = 4000
_DEFAULT_PROMPT_MAX_CHARS = 1800
_DEFAULT_POOL_TIMEOUT_SECONDS = 3.0

CUSTOM_FACT_EXTRACTION_PROMPT = """你正在为中文深度研究搜索智能体（DeepSearch Agent）提炼跨会话长期记忆。请严格遵守以下规则：

【必须提取的内容（统一用简洁的简体中文陈述句记录，保留必要英文专有名词）】
1. 用户研究偏好与分析习惯：如偏好的分析维度、指标口径、行业/技术比较视角。
2. 输出格式与表达习惯：如偏好简洁对比表格、结构化要点列表、先给结论再展开、避免冗长废话等。
3. 关注的技术栈、目标公司、核心产品或长期研究课题；若用户明确切换了研究对象（如目标公司从 A 切换为 B），请清晰记录“当前最新关注对象为 B（此前曾关注 A）”。
4. 已确认的长期研究结论、业务约束或数据源偏好。

【必须忽略的内容（严禁写入长期记忆）】
1. 一次性礼貌寒暄、测试性口令或无跨会话复用价值的客套话。
2. 临时会话工作目录或本地文件路径（如 app/output/...、session_...、updated/...）。
3. 瞬时网络超时、接口限流、服务重启等临时环境报错。
"""

_memory_lock = threading.Lock()
_memory_instance: Any | None = None
_last_config_signature: tuple[Any, ...] | None = None


def _get_settings() -> Any:
    """动态读取 app.core.config.settings，兼容单元测试中的 monkeypatch。"""
    return getattr(app_config, "settings", None)


def _get_env_str(name: str, default: str = "") -> str:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip()


def _get_int_setting(env_name: str, settings_attr: str, default: int) -> int:
    raw = _get_env_str(env_name)
    if raw:
        try:
            return int(raw)
        except ValueError:
            logger.warning("环境变量 %s=%r 非法，回退默认值 %s", env_name, raw, default)
    settings_obj = _get_settings()
    if settings_obj is not None:
        val = getattr(settings_obj, settings_attr, None)
        if val is not None:
            try:
                return int(val)
            except (TypeError, ValueError):
                pass
    return default


def _get_float_setting(env_name: str, settings_attr: str, default: float) -> float:
    raw = _get_env_str(env_name)
    if raw:
        try:
            return float(raw)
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


def is_long_term_memory_enabled() -> bool:
    """实时读取 ENABLE_LONG_TERM_MEMORY 开关，缺省回退 settings.enable_long_term_memory。"""
    raw = os.getenv("ENABLE_LONG_TERM_MEMORY")
    if raw is not None and raw.strip():
        normalized = raw.strip().lower()
        if normalized in _TRUE_VALUES:
            return True
        if normalized in _FALSE_VALUES:
            return False
        logger.warning("无法识别 ENABLE_LONG_TERM_MEMORY=%r，回退配置默认值", raw)
    settings_obj = _get_settings()
    return bool(getattr(settings_obj, "enable_long_term_memory", True))


def resolve_user_id(user_id: str | None = None) -> str:
    """规范化用户 ID：去除首尾空白，缺省回退 MEM0_DEFAULT_USER_ID / settings / 'default_user'。"""
    if user_id is not None:
        cleaned = str(user_id).strip()
        if cleaned:
            return cleaned
    env_default = _get_env_str("MEM0_DEFAULT_USER_ID")
    if env_default:
        return env_default
    settings_obj = _get_settings()
    cfg_default = str(getattr(settings_obj, "mem0_default_user_id", "") or "").strip()
    return cfg_default or "default_user"


def _resolve_database_url() -> str:
    settings_obj = _get_settings()
    return (
        _get_env_str("MEM0_DATABASE_URL")
        or str(getattr(settings_obj, "mem0_database_url", "") or "").strip()
        or _get_env_str("POSTGRES_CHECKPOINT_DATABASE_URL")
        or str(
            getattr(settings_obj, "postgres_checkpoint_database_url", "") or ""
        ).strip()
    )


def _resolve_collection_name() -> str:
    settings_obj = _get_settings()
    return (
        _get_env_str("MEM0_COLLECTION_NAME")
        or str(getattr(settings_obj, "mem0_collection_name", "") or "").strip()
        or "deepsearch_memories"
    )


def _resolve_llm_model() -> str:
    settings_obj = _get_settings()
    return (
        _get_env_str("MEM0_LLM_MODEL")
        or str(getattr(settings_obj, "mem0_llm_model", "") or "").strip()
        or _get_env_str("SUBAGENT_LLM_MODEL")
        or _get_env_str("LLM_MODEL")
        or "qwen-max"
    )


def _resolve_history_db_path() -> str:
    settings_obj = _get_settings()
    configured = (
        _get_env_str("MEM0_HISTORY_DB_PATH")
        or str(getattr(settings_obj, "mem0_history_db_path", "") or "").strip()
    )
    if configured:
        return configured
    return str(Path(__file__).resolve().parents[1] / "kb_index" / "mem0_history.db")


def build_mem0_config() -> dict[str, Any]:
    """构建传递给 Mem0 `Memory.from_config` 的完整配置字典。"""
    database_url = _resolve_database_url()
    collection_name = _resolve_collection_name()
    embedding_dims = _get_int_setting("MEM0_EMBEDDING_DIMS", "mem0_embedding_dims", 1024)
    llm_model = _resolve_llm_model()
    llm_api_key = _get_env_str("OPENAI_API_KEY")
    llm_base_url = _get_env_str("OPENAI_BASE_URL")
    embedding_model = _get_env_str("EMBEDDING_MODEL", "BAAI/bge-m3") or "BAAI/bge-m3"
    embedding_api_key = _get_env_str("EMBEDDING_API_KEY")
    embedding_base_url = _get_env_str("EMBEDDING_BASE_URL")
    history_db_path = _resolve_history_db_path()

    llm_config: dict[str, Any] = {
        "model": llm_model,
        "api_key": llm_api_key,
        "temperature": 0.1,
    }
    if llm_base_url:
        llm_config["openai_base_url"] = llm_base_url

    embedder_config: dict[str, Any] = {
        "model": embedding_model,
        "api_key": embedding_api_key,
        "embedding_dims": embedding_dims,
    }
    if embedding_base_url:
        embedder_config["openai_base_url"] = embedding_base_url

    return {
        "version": "v1.1",
        "vector_store": {
            "provider": "pgvector",
            "config": {
                "collection_name": collection_name,
                "connection_string": database_url,
                "embedding_model_dims": embedding_dims,
                "hnsw": True,
            },
        },
        "llm": {
            "provider": "openai",
            "config": llm_config,
        },
        "embedder": {
            "provider": "openai",
            "config": embedder_config,
        },
        "history_db_path": history_db_path,
        "custom_instructions": CUSTOM_FACT_EXTRACTION_PROMPT,
    }


def _config_signature(config: dict[str, Any]) -> tuple[Any, ...]:
    vs = config["vector_store"]["config"]
    llm = config["llm"]["config"]
    emb = config["embedder"]["config"]
    return (
        vs.get("connection_string"),
        vs.get("collection_name"),
        vs.get("embedding_model_dims"),
        llm.get("model"),
        llm.get("api_key"),
        llm.get("openai_base_url"),
        emb.get("model"),
        emb.get("api_key"),
        emb.get("openai_base_url"),
        emb.get("embedding_dims"),
        config.get("history_db_path"),
    )


def _close_memory_instance(instance: Any | None) -> None:
    if instance is None:
        return
    try:
        close_fn = getattr(instance, "close", None)
        if callable(close_fn):
            close_fn()
    except Exception:
        pass
    try:
        pool = getattr(getattr(instance, "vector_store", None), "connection_pool", None)
        if pool is not None and callable(getattr(pool, "close", None)):
            pool.close()
    except Exception:
        pass


def reset_memory_service() -> None:
    """清理懒加载的 Mem0 单例，供单元测试隔离状态使用。"""
    global _memory_instance, _last_config_signature
    with _memory_lock:
        _close_memory_instance(_memory_instance)
        _memory_instance = None
        _last_config_signature = None


def _configure_pool_timeout(instance: Any) -> None:
    """缩窄 psycopg_pool 获取连接超时时间，避免 Postgres 不可达时阻塞 30 秒。"""
    timeout_sec = _get_float_setting(
        "MEM0_POOL_TIMEOUT_SECONDS", "mem0_pool_timeout_seconds", _DEFAULT_POOL_TIMEOUT_SECONDS
    )
    pool = getattr(getattr(instance, "vector_store", None), "connection_pool", None)
    if pool is not None and hasattr(pool, "timeout"):
        try:
            pool.timeout = max(0.5, float(timeout_sec))
        except Exception:
            pass


def _get_memory_service() -> tuple[Any | None, str | None]:
    """懒加载并校验长期记忆服务；缺关键配置或初始化异常时严格降级返回原因。"""
    global _memory_instance, _last_config_signature

    if not is_long_term_memory_enabled():
        return None, "disabled"

    config = build_mem0_config()
    llm_api_key = config["llm"]["config"].get("api_key") or ""
    emb_api_key = config["embedder"]["config"].get("api_key") or ""
    db_url = config["vector_store"]["config"].get("connection_string") or ""

    if not llm_api_key:
        logger.warning("长期记忆已降级跳过：未配置 OPENAI_API_KEY")
        return None, "missing_openai_api_key"
    if not emb_api_key:
        logger.warning("长期记忆已降级跳过：未配置 EMBEDDING_API_KEY")
        return None, "missing_embedding_api_key"
    if not db_url:
        logger.warning("长期记忆已降级跳过：未配置 MEM0_DATABASE_URL / POSTGRES_CHECKPOINT_DATABASE_URL")
        return None, "missing_database_url"

    signature = _config_signature(config)
    with _memory_lock:
        if _memory_instance is not None and _last_config_signature == signature:
            return _memory_instance, None

        if _memory_instance is not None:
            _close_memory_instance(_memory_instance)
            _memory_instance = None
            _last_config_signature = None

        try:
            history_path = config.get("history_db_path")
            if history_path:
                Path(history_path).expanduser().parent.mkdir(parents=True, exist_ok=True)
            instance = Memory.from_config(config)
            _configure_pool_timeout(instance)
            _memory_instance = instance
            _last_config_signature = signature
            return _memory_instance, None
        except Exception as exc:
            logger.warning("初始化 Mem0 长期记忆服务失败，已自动降级: %s", exc)
            return None, f"init_failed: {exc}"


def _extract_results_list(raw: Any) -> list[dict[str, Any]]:
    if isinstance(raw, dict):
        items = raw.get("results", [])
    elif isinstance(raw, list):
        items = raw
    else:
        items = []
    return [item for item in items if isinstance(item, dict)]


def _clamp_similarity_score(raw_score: Any) -> float | None:
    if raw_score is None:
        return None
    try:
        numeric = float(raw_score)
    except (TypeError, ValueError):
        return None
    if numeric < 0.0:
        return 0.0
    if numeric > 1.0:
        return 1.0
    return numeric


def _normalize_memory_item(
    item: dict[str, Any], *, include_score: bool = True
) -> dict[str, Any]:
    raw_metadata = item.get("metadata")
    metadata = dict(raw_metadata) if isinstance(raw_metadata, dict) else {}
    raw_text = item.get("memory")
    if raw_text is None:
        raw_text = item.get("data", "")
    score = _clamp_similarity_score(item.get("score")) if include_score else None
    created_at = item.get("created_at")
    updated_at = item.get("updated_at")
    return {
        "id": str(item.get("id") or ""),
        "memory": str(raw_text or "").strip(),
        "score": score,
        "metadata": metadata,
        "created_at": str(created_at) if created_at is not None else None,
        "updated_at": str(updated_at) if updated_at is not None else None,
    }


def _accepts_kwarg(fn: Any, kwarg_name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return True
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == kwarg_name:
            return True
    return False


def search_memories(
    query: str,
    *,
    user_id: str | None = None,
    limit: int | None = None,
    min_score: float | None = None,
) -> list[dict[str, Any]]:
    """
    语义检索指定用户的长期记忆并做归一化过滤。

    实测核查结论（mem0ai==2.2.1）：
    - `mem0/vector_stores/pgvector.py`（第 357、367 行）在查询 `vector <=> %s::vector AS distance`
      后直接换算为 `score = max(0.0, 1.0 - float(r[1]))`；
    - `mem0/memory/main.py`（`Memory.search` -> `score_and_rank`）返回 `[0.0, 1.0]`
      区间内越大越相似的组合相似度分数。
    因此本函数将底层 `score` 直接视为 `[0, 1]` 相似度（越大越相似），并按 `score >= min_score` 过滤。
    """
    cleaned_query = (query or "").strip() if isinstance(query, str) else ""
    if not cleaned_query:
        return []

    memory, reason = _get_memory_service()
    if memory is None:
        if reason != "disabled":
            logger.debug("search_memories skipped: %s", reason)
        return []

    resolved_uid = resolve_user_id(user_id)
    effective_limit = (
        int(limit)
        if limit is not None
        else _get_int_setting("MEM0_TOP_K", "mem0_top_k", 5)
    )
    if effective_limit <= 0:
        return []

    raw_min_score = (
        float(min_score)
        if min_score is not None
        else _get_float_setting("MEM0_MIN_SCORE", "mem0_min_score", 0.35)
    )
    effective_min_score = max(0.0, min(1.0, raw_min_score))

    try:
        kwargs: dict[str, Any] = {
            "filters": {"user_id": resolved_uid},
            "top_k": effective_limit,
            "threshold": effective_min_score,
        }
        if not _accepts_kwarg(memory.search, "top_k") and _accepts_kwarg(memory.search, "limit"):
            kwargs.pop("top_k", None)
            kwargs["limit"] = effective_limit
        if not _accepts_kwarg(memory.search, "threshold"):
            kwargs.pop("threshold", None)

        raw = memory.search(cleaned_query, **kwargs)
    except Exception as exc:
        logger.warning("检索长期记忆失败，已降级返回空列表: %s", exc)
        return []

    normalized: list[dict[str, Any]] = []
    for raw_item in _extract_results_list(raw):
        item = _normalize_memory_item(raw_item, include_score=True)
        if not item["memory"]:
            continue
        if item["score"] is not None and item["score"] < effective_min_score:
            continue
        normalized.append(item)

    normalized.sort(
        key=lambda m: (
            m["score"] if m["score"] is not None else -1.0,
            m["updated_at"] or m["created_at"] or "",
        ),
        reverse=True,
    )
    return normalized[:effective_limit]


def format_memories_for_prompt(
    memories: list[dict[str, Any]], *, max_chars: int = _DEFAULT_PROMPT_MAX_CHARS
) -> str:
    """将检索到的长期记忆格式化为紧凑提示词参考块，并受控截断不超过 `max_chars`。"""
    if not memories or max_chars <= 0:
        return ""

    entries: list[str] = []
    for item in memories:
        if not isinstance(item, dict):
            continue
        text = str(item.get("memory") or item.get("data") or "").strip()
        if not text:
            continue
        score = _clamp_similarity_score(item.get("score"))
        if score is not None:
            entries.append(f"- {text}（相关度 {score:.2f}）")
        else:
            entries.append(f"- {text}")

    if not entries:
        return ""

    header = (
        "【长期记忆参考（跨会话偏好与历史结论）】\n"
        "注意：仅作跨会话偏好与背景参考；若与本次实时数据库、知识库或网络检索证据冲突，以本次最新工具证据为准。"
    )
    if len(header) >= max_chars:
        return header[:max_chars]

    lines = [header]
    current_len = len(header)
    for entry in entries:
        addition = f"\n{entry}"
        if current_len + len(addition) <= max_chars:
            lines.append(entry)
            current_len += len(addition)
        else:
            remaining = max_chars - current_len - 1  # 预留换行符
            if len(lines) == 1 and remaining > 10:
                lines.append(entry[: remaining - 3] + "...")
            break

    return "\n".join(lines)[:max_chars]


def add_turn_memory(
    *,
    query: str,
    answer: str,
    user_id: str | None = None,
    thread_id: str | None = None,
    task_id: str | None = None,
    max_answer_chars: int = _DEFAULT_ANSWER_MAX_CHARS,
) -> dict[str, Any]:
    """从单轮研搜问答抽取长期记忆并写入 pgvector；降级或异常时不抛错。"""
    cleaned_query = (query or "").strip()
    cleaned_answer = (answer or "").strip()
    if not cleaned_query and not cleaned_answer:
        return {"skipped": True, "reason": "empty_turn"}

    memory, reason = _get_memory_service()
    if memory is None:
        return {"skipped": True, "reason": reason or "unavailable"}

    resolved_uid = resolve_user_id(user_id)
    trimmed_answer = (
        cleaned_answer[:max_answer_chars]
        if max_answer_chars > 0 and len(cleaned_answer) > max_answer_chars
        else cleaned_answer
    )
    messages = [
        {"role": "user", "content": cleaned_query},
        {"role": "assistant", "content": trimmed_answer},
    ]
    metadata = {
        "thread_id": thread_id,
        "task_id": task_id,
        "source": "deepsearch_turn",
    }

    try:
        result = memory.add(messages, user_id=resolved_uid, metadata=metadata)
        return result if isinstance(result, dict) else {"results": result}
    except Exception as exc:
        logger.warning("写入单轮长期记忆失败，已忽略: %s", exc)
        return {"skipped": True, "reason": f"error: {exc}"}


def add_manual_memory(
    content: str,
    *,
    user_id: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """手动写入一条长期记忆（默认直写不额外触发 LLM 改写），异常时安全降级。"""
    cleaned_content = (content or "").strip() if isinstance(content, str) else ""
    if not cleaned_content:
        return {"skipped": True, "reason": "empty_content"}

    memory, reason = _get_memory_service()
    if memory is None:
        return {"skipped": True, "reason": reason or "unavailable"}

    resolved_uid = resolve_user_id(user_id)
    merged_metadata = {"source": "manual"}
    if isinstance(metadata, dict):
        merged_metadata.update(metadata)

    messages = [{"role": "user", "content": cleaned_content}]
    add_kwargs: dict[str, Any] = {
        "user_id": resolved_uid,
        "metadata": merged_metadata,
    }
    if _accepts_kwarg(memory.add, "infer"):
        add_kwargs["infer"] = False

    try:
        result = memory.add(messages, **add_kwargs)
        return result if isinstance(result, dict) else {"results": result}
    except Exception as exc:
        logger.warning("手动写入长期记忆失败，已降级跳过: %s", exc)
        return {"skipped": True, "reason": f"error: {exc}"}


def list_memories(
    *, user_id: str | None = None, limit: int = 50
) -> list[dict[str, Any]]:
    """列出指定用户的全部长期记忆；降级或异常时返回空列表。"""
    if limit <= 0:
        return []

    memory, reason = _get_memory_service()
    if memory is None:
        if reason != "disabled":
            logger.debug("list_memories skipped: %s", reason)
        return []

    resolved_uid = resolve_user_id(user_id)
    try:
        kwargs: dict[str, Any] = {"filters": {"user_id": resolved_uid}}
        if _accepts_kwarg(memory.get_all, "top_k"):
            kwargs["top_k"] = int(limit)
        elif _accepts_kwarg(memory.get_all, "limit"):
            kwargs["limit"] = int(limit)
        raw = memory.get_all(**kwargs)
    except Exception as exc:
        logger.warning("查询长期记忆列表失败，已降级返回空列表: %s", exc)
        return []

    items = [
        _normalize_memory_item(raw_item, include_score=False)
        for raw_item in _extract_results_list(raw)
    ]
    items = [item for item in items if item["memory"] or item["id"]]
    items.sort(
        key=lambda m: (m["updated_at"] or m["created_at"] or ""),
        reverse=True,
    )
    return items[:limit]


def delete_memory(memory_id: str) -> bool:
    """按 ID 删除单条长期记忆；不存在、未启用或异常时返回 False。"""
    cleaned_id = (memory_id or "").strip() if isinstance(memory_id, str) else ""
    if not cleaned_id:
        return False

    memory, _reason = _get_memory_service()
    if memory is None:
        return False

    try:
        memory.delete(cleaned_id)
        return True
    except Exception as exc:
        logger.warning("删除长期记忆(%s)失败: %s", cleaned_id, exc)
        return False


def delete_all_memories(*, user_id: str | None = None) -> bool:
    """清空指定用户的全部长期记忆；未启用或异常时返回 False。"""
    memory, _reason = _get_memory_service()
    if memory is None:
        return False

    resolved_uid = resolve_user_id(user_id)
    try:
        memory.delete_all(user_id=resolved_uid)
        return True
    except Exception as exc:
        logger.warning("清空用户(%s)长期记忆失败: %s", resolved_uid, exc)
        return False
