"""
Runtime configuration for API, worker, database, and Redis.
"""

from dataclasses import dataclass, field
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# LangGraph checkpoint 默认使用 msgpack 反序列化；开启严格模式可以降低
# checkpoint 数据库被篡改时的反序列化风险。
os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")

_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"0", "false", "no", "off"}


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    normalized = raw.strip().lower()
    if normalized in _TRUE_VALUES:
        return True
    if normalized in _FALSE_VALUES:
        return False
    return default


def _default_system_database_url() -> str:
    user = os.getenv("SYSTEM_MYSQL_USER") or os.getenv("MYSQL_USER", "root")
    password = os.getenv("SYSTEM_MYSQL_PASSWORD") or os.getenv("MYSQL_PASSWORD", "root")
    host = os.getenv("SYSTEM_MYSQL_HOST") or os.getenv("MYSQL_HOST", "localhost")
    port = os.getenv("SYSTEM_MYSQL_PORT") or os.getenv("MYSQL_PORT", "3307")
    database = os.getenv("SYSTEM_MYSQL_DATABASE", "deepsearch_system")
    return f"mysql+pymysql://{user}:{password}@{host}:{port}/{database}?charset=utf8mb4"


def _default_postgres_checkpoint_database_url() -> str:
    user = os.getenv("POSTGRES_CHECKPOINT_USER", "postgres")
    password = os.getenv("POSTGRES_CHECKPOINT_PASSWORD", "postgres")
    host = os.getenv("POSTGRES_CHECKPOINT_HOST", "localhost")
    port = os.getenv("POSTGRES_CHECKPOINT_PORT", "5432")
    database = os.getenv("POSTGRES_CHECKPOINT_DATABASE", "deepsearch_checkpoints")
    return f"postgresql://{user}:{password}@{host}:{port}/{database}"


def _default_mem0_database_url() -> str:
    return (
        os.getenv("MEM0_DATABASE_URL", "").strip()
        or os.getenv("POSTGRES_CHECKPOINT_DATABASE_URL", "").strip()
        or _default_postgres_checkpoint_database_url()
    )


def _default_mem0_llm_model() -> str:
    return (
        os.getenv("MEM0_LLM_MODEL", "").strip()
        or os.getenv("SUBAGENT_LLM_MODEL", "").strip()
        or os.getenv("LLM_MODEL", "").strip()
        or "qwen-max"
    )


def _default_mem0_history_db_path() -> str:
    return os.getenv("MEM0_HISTORY_DB_PATH", "").strip() or str(
        Path(__file__).resolve().parents[1] / "kb_index" / "mem0_history.db"
    )


def _default_semantic_router_cache_path() -> str:
    return os.getenv("SEMANTIC_ROUTER_CACHE_PATH", "").strip() or str(
        Path(__file__).resolve().parents[1] / "kb_index" / "semantic_router_cache.json"
    )


def _default_planner_llm_model() -> str:
    return (
        os.getenv("PLANNER_LLM_MODEL", "").strip()
        or os.getenv("SUBAGENT_LLM_MODEL", "").strip()
        or os.getenv("LLM_MODEL", "").strip()
        or "qwen-flash"
    )


@dataclass(frozen=True)
class Settings:
    system_database_url: str = field(
        default_factory=lambda: os.getenv(
            "SYSTEM_DATABASE_URL", _default_system_database_url()
        )
    )
    redis_url: str = field(
        default_factory=lambda: os.getenv("REDIS_URL", "redis://localhost:6379/0")
    )
    postgres_checkpoint_database_url: str = field(
        default_factory=lambda: os.getenv(
            "POSTGRES_CHECKPOINT_DATABASE_URL",
            _default_postgres_checkpoint_database_url(),
        )
    )
    redis_broker_url: str = field(
        default_factory=lambda: os.getenv(
            "REDIS_BROKER_URL", os.getenv("REDIS_URL", "redis://localhost:6379/0")
        )
    )
    task_event_channel: str = field(
        default_factory=lambda: os.getenv(
            "TASK_EVENT_CHANNEL", "deepsearch:task-events"
        )
    )
    celery_task_always_eager: bool = field(
        default_factory=lambda: _parse_bool_env("CELERY_TASK_ALWAYS_EAGER", False)
    )
    celery_task_time_limit: int = field(
        default_factory=lambda: int(os.getenv("CELERY_TASK_TIME_LIMIT", "600"))
    )
    celery_task_soft_time_limit: int = field(
        default_factory=lambda: int(os.getenv("CELERY_TASK_SOFT_TIME_LIMIT", "540"))
    )
    task_list_limit: int = field(
        default_factory=lambda: int(os.getenv("TASK_LIST_LIMIT", "50"))
    )
    enable_long_term_memory: bool = field(
        default_factory=lambda: _parse_bool_env("ENABLE_LONG_TERM_MEMORY", True)
    )
    mem0_database_url: str = field(default_factory=_default_mem0_database_url)
    mem0_collection_name: str = field(
        default_factory=lambda: (
            os.getenv("MEM0_COLLECTION_NAME", "").strip() or "deepsearch_memories"
        )
    )
    mem0_default_user_id: str = field(
        default_factory=lambda: (
            os.getenv("MEM0_DEFAULT_USER_ID", "").strip() or "default_user"
        )
    )
    mem0_top_k: int = field(
        default_factory=lambda: int(os.getenv("MEM0_TOP_K", "").strip() or "5")
    )
    mem0_min_score: float = field(
        default_factory=lambda: float(
            os.getenv("MEM0_MIN_SCORE", "").strip() or "0.35"
        )
    )
    mem0_embedding_dims: int = field(
        default_factory=lambda: int(
            os.getenv("MEM0_EMBEDDING_DIMS", "").strip() or "1024"
        )
    )
    mem0_llm_model: str = field(default_factory=_default_mem0_llm_model)
    mem0_history_db_path: str = field(default_factory=_default_mem0_history_db_path)
    enable_intent_routing: bool = field(
        default_factory=lambda: _parse_bool_env("ENABLE_INTENT_ROUTING", True)
    )
    enable_semantic_router: bool = field(
        default_factory=lambda: _parse_bool_env("ENABLE_SEMANTIC_ROUTER", True)
    )
    semantic_router_threshold: float = field(
        default_factory=lambda: float(
            os.getenv("SEMANTIC_ROUTER_THRESHOLD", "").strip() or "0.72"
        )
    )
    semantic_router_margin: float = field(
        default_factory=lambda: float(
            os.getenv("SEMANTIC_ROUTER_MARGIN", "").strip() or "0.06"
        )
    )
    semantic_router_cache_path: str = field(
        default_factory=_default_semantic_router_cache_path
    )
    enable_explicit_planner: bool = field(
        default_factory=lambda: _parse_bool_env("ENABLE_EXPLICIT_PLANNER", True)
    )
    planner_llm_model: str = field(default_factory=_default_planner_llm_model)
    enable_workflow_graph: bool = field(
        default_factory=lambda: _parse_bool_env("ENABLE_WORKFLOW_GRAPH", True)
    )
    enable_citation_self_check: bool = field(
        default_factory=lambda: _parse_bool_env("ENABLE_CITATION_SELF_CHECK", True)
    )
    citation_max_repair_attempts: int = field(
        default_factory=lambda: max(
            0, int(os.getenv("CITATION_MAX_REPAIR_ATTEMPTS", "").strip() or "1")
        )
    )


def get_settings() -> Settings:
    """无缓存读取当前环境变量并构造 Settings 实例。"""
    return Settings()


settings = Settings()
