<div align="center">

# DeepSearch Agent Studio

**生产级多智能体深度研究与私有知识库工作台**

*基于 LangGraph StateGraph、DeepAgents、本地混合 RAG（BM25 + Vector + RRF）与 Mem0 双层记忆构建，打通结构化数据库、私有知识库、联网检索与附件解析的异步流式研究全链路*

[![CI](https://github.com/Git-cjc/deepsearch-agent-studio/actions/workflows/ci.yml/badge.svg)](https://github.com/Git-cjc/deepsearch-agent-studio/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-WebSocket-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph-1C3C3C)](https://github.com/langchain-ai/langgraph)
[![React 19](https://img.shields.io/badge/React-19%20%2B%20TypeScript-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![Tests](https://img.shields.io/badge/Tests-217%20Passed-22c55e)](#测试与自动化评测)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[核心亮点](#-核心工程亮点) · [界面预览](#-工作台界面预览) · [架构设计](#-系统架构与编排流程) · [量化评测](#-量化评测与消融实验) · [快速启动](#-快速启动) · [路线图](#-roadmap)

</div>

---

## 🎯 项目简介

**DeepSearch Agent Studio** 是一个面向真实工程落地的**多智能体深度研究与私有知识库平台**（内置「技术知识库与高频考点分析」作为开箱即用演示场景）。

与简单的单轮 LLM 问答不同，本项目针对生产环境中 Agent 常见的 **高延迟、高成本、检索漏召回、引用幻觉、SQL 越权与长任务阻塞** 等核心痛点，完整落地了从 **三级意图硬分流、显式并行规划、本地混合 RAG、跨会话长期记忆、运行时治理到三层自动化评测** 的端到端工程体系。

---

## ✨ 核心工程亮点

| 维度 | 核心方案 | 实测量化效果（见 [`docs/eval_report.md`](docs/eval_report.md)） |
| :--- | :--- | :--- |
| **异步流式多智能体架构** | `FastAPI + Celery + Redis + WebSocket` 全双工解耦，支持中途取消、PostgreSQL Checkpoint 多轮持久化与逐字推流 | 长耗时任务零阻塞，实时推送阶段进度、Token 消耗与单任务费用 |
| **三级意图路由与硬分流** | `L0 硬规则 → L1 semantic-router 向量快筛 → L2 轻量模型` + `LangGraph StateGraph` 硬分流，闲聊/单源任务物理绕开主模型 | **87.5%** 路由免调 LLM；非深研任务耗时 **-74.3%**、费用 **-89.1%** |
| **零外部依赖本地混合 RAG** | 自建 `BM25 + Dense Vector + RRF` 混合检索、SQLite 元数据与二进制倒排索引，支持文件级增量同步与知识库热更新 | 15 题消融 **Recall@3/5 = 100%**、**NDCG@5 = 0.9012**，零外部检索引擎依赖 |
| **双层记忆管理** | 短期：PostgreSQL Checkpoint 多轮会话恢复；长期：`Mem0 + pgvector` 任务结束后 Celery 异步抽取跨会话偏好与上下文 | 跨会话召回命中 **100%**、无关查询 **0% 误召**、平均召回 **168.7 ms**，主链路零阻塞 |
| **防幻觉与运行时治理** | 会话级 `[E#]` 结构化证据账本 + 在线引文核验纠偏回环；`sqlglot` AST 只读 SQL 拦截、路径穿越防护、模型/工具调用上限熔断 | 引文核验 **100%**（**0 幻觉编号 / 0 伪造 URL**）；高危写库/越权 **100% 拦截** |
| **可观测与三层自动化评测** | 全链路 `trace.jsonl` + `task_metrics` 落盘；36 条分层黄金数据集覆盖规则层、轨迹效率层与本地 `DeepEval` 四维裁判 | 内置 **217 项离线单元测试** + 完整消融实验与 Error Analysis 闭环 |

---

## 🖥 工作台界面预览

### 1. 多智能体对话研搜与全链路可观测工作台
实时展示历史会话、结构化 `[E#]` 引用溯源与参考来源清单，底部提供单任务 LLM 调用次数、Token 与 Prompt Cache 命中率、实时费用及耗时监控，并支持一键沉淀研搜成果回知识库。

![DeepSearch Agent Studio 研究工作台](docs/images/studio-research-workspace.png)

### 2. 本地混合 RAG 知识库与结构化题库在线管理抽屉
支持按专题管理本地 Markdown/PDF 文档、在线新建与上传文档触发增量向量/倒排索引重建，并实时查看索引分块规模与当前检索模式（`hybrid`）。

![知识库与题库在线管理抽屉](docs/images/studio-knowledge-drawer.png)

---

## 🏗 系统架构与编排流程

### 1. 总体分层架构

```mermaid
flowchart TB
    subgraph Client["前端工作台 (React 19 + TypeScript + Ant Design)"]
        UI["对话研搜台 / 流式渲染 / 指标观测栏"]
        KBUI["知识库与题库在线管理抽屉"]
    end

    subgraph Gateway["API 与实时网关层 (FastAPI)"]
        REST["REST API (任务 / 会话 / 知识库 / 记忆 / 附件)"]
        WS["WebSocket Hub (Redis Pub/Sub 实时推流)"]
    end

    subgraph AsyncLayer["异步调度与状态层"]
        Celery["Celery Worker 异步任务队列"]
        Redis["Redis (Broker + Event Bus)"]
        PG["PostgreSQL + pgvector (Checkpoint / Mem0 / Task Metrics)"]
        MySQL["MySQL 8 (业务只读库 / 题库与文档元数据)"]
    end

    subgraph Orchestration["多智能体编排与治理内核 (LangGraph + DeepAgents)"]
        Router["三级意图路由 (L0 规则 → L1 向量 → L2 轻量模型)"]
        Planner["显式研搜规划器 (Parallel Plan)"]
        MainAgent["主研究智能体 (Coordinator)"]
        SubDB["数据库子智能体 (sqlglot AST 拦截 + 语义层)"]
        SubKB["本地混合 RAG 子智能体 (BM25 + Vec + RRF)"]
        SubWeb["联网检索子智能体 (Tavily + 紧凑裁剪)"]
        Guard["运行时治理与证据账本 (Budget / Timeout / [E#] 在线核验)"]
    end

    UI <--> WS
    UI --> REST
    KBUI --> REST
    REST --> Celery
    Celery <--> Redis
    Redis --> WS
    Celery --> Orchestration
    Router --> Planner --> MainAgent
    MainAgent --> SubDB & SubKB & SubWeb
    SubDB & SubKB & SubWeb --> Guard
    SubDB --> MySQL
    SubKB --> LocalIdx["本地索引 (SQLite + 二进制倒排 + NumPy 向量)"]
    Orchestration <--> PG
```

### 2. 三级意图路由与 LangGraph StateGraph 硬分流

```mermaid
flowchart LR
    Q["用户查询 + 对话历史"] --> L0{"L0 硬规则<br/>(显式指令/多源/导出/附件)"}
    L0 -- "命中 (0.03ms)" --> Dispatch
    L0 -- "未命中" --> L1{"L1 semantic-router<br/>(余弦相似度 >= 0.72)"}
    L1 -- "高置信命中 (181ms)" --> Dispatch
    L1 -- "边界/多轮指代" --> L2["L2 轻量 LLM 兜底"] --> Dispatch

    Dispatch{"StateGraph 硬分流"}
    Dispatch -- "direct_chat" --> Direct["直答节点 (轻量模型)<br/>物理绕开主智能体"]
    Dispatch -- "single_db / single_kb / single_web" --> Single["单源专职子智能体直达"]
    Dispatch -- "deep_research" --> Plan["Planner 拆解并行计划"] --> Deep["主从多智能体协同深研"]

    Single --> Verify{"在线引文核验<br/>([E#] & URL 一致性)"}
    Deep --> Verify
    Verify -- "通过" --> Output["流式交付 + 异步抽取 Mem0 长期记忆"]
    Verify -- "发现异常" --> Repair["受控纠偏重试"] --> Output
```

---

## 📊 量化评测与消融实验

所有数据均由仓库内置可复现评测脚手架（`evals/run_eval.py`、`evals/run_rag_ablation.py`、`evals/run_routing_memory_eval.py`）在本机真实依赖下跑出，完整实验过程与 Error Analysis 详见 **[`docs/eval_report.md`](docs/eval_report.md)**。

### 1. StateGraph 硬分流 A/B 实测（非深研单源与直答任务）

| 指标维度 | 软路由主智能体 (`graph_off`) | `StateGraph` 硬分流 (`graph_on`) | 变化幅度 |
| :--- | ---: | ---: | ---: |
| **平均端到端耗时** | 21,750.5 ms | **5,588.8 ms** | **-74.31%** |
| **主强模型 (`qwen-plus`) 调用次数** | 7 次 | **0 次** | **-100.0%** |
| **平均总 Tokens** | 25,357.0 | **6,569.8** | **-74.09%** |
| **单任务平均费用** | ¥0.00718 | **¥0.00079** | **-89.05%** |
| **单源任务引文核验通过率** | 66.7% | **100.0%** | **+33.3 pct** |

### 2. 三级意图路由对比（24 条真实中文查询，含纯语义与多轮指代）

| 指标维度 | 三级意图路由 (`L0 → L1 → L2`) | 纯 LLM 路由基线 (`qwen-flash`) | 变化幅度 |
| :--- | ---: | ---: | ---: |
| **总体路由准确率** | **91.7% (22/24)** | 87.5% (21/24) | **+4.2 pct** |
| **免调路由 LLM 占比** | **87.5% (21/24)** | 0.0% (0/24) | **+87.5 pct** |
| **P50 路由延迟** | **132.2 ms** | 601.5 ms | **-78.01%** |

### 3. 本地混合 RAG 消融实验（15 题标注基准 + 端到端 DeepEval）

| 检索模式 | Recall@3 | Recall@5 | NDCG@5 | 端到端 DeepEval 四维均分 |
| :--- | ---: | ---: | ---: | ---: |
| `bm25_only` | 0.8667 | 0.9333 | 0.7674 | 0.7892 |
| `vector_only` | 0.9333 | 0.9333 | 0.8812 | 0.5457 |
| **`hybrid` (BM25 + Vec + RRF)** | **1.0000** | **1.0000** | **0.9012** | **0.9266 → 0.9725 (P2 治理后)** |

### 4. 数据库语义层消融、长期记忆与防幻觉实测
- **数据库语义层 (`ENABLE_DB_SEMANTICS`)**：关键数值 Exact Match 提升 **+30.83 pct**（`0.5667 → 0.8750`，提示词治理后达 `0.9333`），平均工具调用 **-25.0%**，P95 延迟 **-20.4%**。
- **Mem0 + `pgvector` 长期记忆**：跨会话偏好/技术栈/变更排序召回命中 **100% (3/3)**，无关话题 **0% 误召**，平均召回耗时 **168.7 ms**，异步抽取对主链路同步耗时增量 **0.0 ms**。
- **结构化证据账本 (`[E#]`)**：跨 14 条端到端真机用例，确定性引文核验通过率 **100%**、有效证据编号率 **100%**、联网 URL 真实溯源率 **100%**（**0 编造**）。

---

## 🚀 快速启动

### 环境要求
- Python `3.12` + [`uv`](https://docs.astral.sh/uv/)
- Node.js `20+` + `pnpm`
- Docker & Docker Compose

### 方式一：Docker Compose 一键启动（推荐）

```bash
# 1. 克隆仓库并准备环境变量
git clone https://github.com/Git-cjc/deepsearch-agent-studio.git
cd deepsearch-agent-studio
cp .env.example .env
# 在 .env 中填入你的 LLM API Key（兼容 OpenAI / DashScope）与可选的 TAVILY_API_KEY

# 2. 启动完整服务栈（MySQL / PostgreSQL+pgvector / Redis / API / Celery Worker / Frontend）
docker compose -f docker/docker-compose.yaml up -d --build
```

启动后访问：
- 前端工作台：`http://localhost:5173`
- 后端 OpenAPI 文档：`http://localhost:8000/docs`

### 方式二：本地开发模式

```bash
# 1. 安装后端依赖并执行数据库迁移
uv sync --frozen
uv run alembic upgrade head

# 2. 启动后端 API 与 Celery Worker（需先启动 MySQL / PostgreSQL / Redis）
uv run uvicorn app.api.server:app --reload --port 8000
uv run celery -A app.worker.celery_app worker --loglevel=info

# 3. 启动前端开发服务器
cd frontend
pnpm install
pnpm run dev
```

---

## 🧪 测试与自动化评测

### 运行全量离线单元测试（无需外部 API Key）

```bash
uv run pytest -q
# 217 passed — 覆盖混合 RAG、二进制倒排索引、意图路由、工作流状态图、
# 长期记忆、SQL 安全拦截、证据账本、运行时治理、Alembic 迁移与 API 接口
```

### 复现核心消融与评测实验

```bash
# 本地混合 RAG 检索消融（BM25 vs Vector vs Hybrid RRF）
uv run python evals/run_rag_ablation.py

# 三级意图路由、StateGraph 硬分流与 Mem0 长期记忆评测
uv run python evals/run_routing_memory_eval.py

# 三层自动化端到端评测（规则层 + 轨迹效率层 + 本地 DeepEval）
uv run python evals/run_eval.py --suite single_source
```

---

## 📂 目录结构

```text
deepsearch-agent-studio/
├── app/
│   ├── agent/              # 主从多智能体、LangGraph StateGraph 编排、成本与 Token 监控
│   ├── api/                # FastAPI 路由（任务 / 会话 / 知识库管理 / 记忆 / WebSocket Hub）
│   ├── core/               # 集中式配置与环境加载
│   ├── db/                 # SQLAlchemy 模型与数据库连接管理
│   ├── governance/         # 运行时预算熔断、证据账本 [E#]、在线引文核验、数据质量门禁与语义层
│   ├── kb_index/           # 二进制倒排索引与本地向量索引引擎
│   ├── memory/             # Mem0 + pgvector 跨会话长期记忆封装
│   ├── prompt/             # 集中式 YAML 提示词模板
│   ├── rag/                # 本地混合 RAG（文档切分、BM25、向量检索、RRF 融合与增量同步）
│   ├── routing/            # L0/L1/L2 三级意图路由与显式研搜规划器
│   ├── services/           # 研搜执行、事件总线、知识库与题库管理服务
│   ├── tools/              # AST 只读 SQL 工具、本地知识库工具、Tavily 联网、附件与 PDF/MD 交付工具
│   └── worker/             # Celery 异步研搜与长期记忆抽取任务
├── frontend/               # React 19 + TypeScript + Ant Design + Tailwind CSS 研究工作台
├── evals/                  # 36 条分层黄金评测集、三层评测引擎与消融实验脚本
├── tests/                  # 217 项离线单元测试套件
├── alembic/                # 数据库 Schema 版本迁移脚本
├── docker/                 # Docker Compose、MySQL 与 PostgreSQL(pgvector) 初始化配置
├── docs/
│   ├── eval_report.md      # 完整消融实验、真机基准数据与 Error Analysis 报告
│   ├── images/             # 工作台与知识库管理实景截图
│   └── knowledge_base/     # 内置开箱即用示例技术知识库
└── .github/                # GitHub Actions CI 工作流与 Issue/PR 模板
```

---

## 🗺 Roadmap

- [x] **v1.0.0**：异步流式多智能体底座、三级意图路由与 StateGraph 硬分流、本地混合 RAG + 二进制倒排索引、Mem0 双层记忆、运行时治理与 `[E#]` 在线引文核验、三层自动化评测体系。
- [ ] **v1.1.0**：支持可配置加权 RRF（Weighted RRF）与本地轻量 Cross-Encoder Reranker，进一步提升混合检索 Top-1 精度。
- [ ] **v1.2.0**：细分各子智能体模型路由策略（DB/Web/KB 独立模型配置），并引入前端实时 Trace 瀑布流可视化面板。
- [ ] **v1.3.0**：支持 MCP（Model Context Protocol）外部工具热插拔接入与多租户权限隔离。

---

## 🤝 Contributing & Acknowledgements

欢迎通过 Issue 或 Pull Request 参与共建，详见 [CONTRIBUTING.md](CONTRIBUTING.md) 与 [CHANGELOG.md](CHANGELOG.md)。

- **Acknowledgements**：早期多智能体与 DeepAgents 入门原型受开源社区教学项目启发；本项目在此基础上进行了全面重构与工程演进，独立设计并实现了异步 Celery/WebSocket 调度、三级意图路由与 LangGraph StateGraph 硬分流、零外部依赖本地混合 RAG 与二进制倒排索引、Mem0 跨会话记忆、运行时治理与 `[E#]` 防幻觉核验以及三层自动化评测体系。

## 📄 License

本项目基于 [MIT License](LICENSE) 开源。
