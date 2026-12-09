# Changelog

All notable changes to **DeepSearch Agent Studio** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-09

### Added
- **Multi-Agent Async Streaming Architecture**: FastAPI + Celery + Redis + WebSocket full-duplex task execution with real-time stage streaming, token streaming, cooperative cancellation, and durable PostgreSQL checkpoints.
- **3-Tier Intent Routing & LangGraph StateGraph**: L0 deterministic rules + L1 `semantic-router` vector fast-path + L2 lightweight LLM fallback; hard-routing simple chat and single-source queries around the heavyweight orchestrator (`-74.3%` latency, `-89.1%` cost on non-deep tasks).
- **Explicit Research Planner**: Structured multi-step parallel planning before dispatching sub-agents on complex cross-source deep research queries.
- **Local Hybrid RAG Engine**: Zero-external-service BM25 + dense vector retrieval with RRF fusion, SQLite metadata store, binary inverted index, and incremental document synchronization (`Recall@5 = 100%`, `NDCG@5 = 0.9012`).
- **Dual-Layer Memory**: PostgreSQL short-term multi-turn conversation checkpoints paired with Mem0 + `pgvector` asynchronous cross-session long-term memory extraction and recall (`168.7ms` avg recall, `0%` false recall on unrelated queries).
- **Runtime Governance & Anti-Hallucination Grounding**:
  - `sqlglot` AST-based read-only SQL interceptor and sandboxed path guards (`100%` high-risk block rate).
  - Model/tool call budget middleware, per-tool hard timeouts, exponential backoff retries, and paginated large-PDF reading.
  - Session-level structured evidence ledger (`[E#]`) with deterministic citation verification and online self-repair loop (`0` fabricated citations / `0` hallucinated URLs).
- **3-Layer Automated Evaluation Suite**: 36 golden test cases (`single_source`, `multi_source`, `boundary_safety`) covering deterministic rules, `trace.jsonl` efficiency metrics, and local DeepEval quality scoring (`docs/eval_report.md`).
- **Modern React Research Studio**: Rebuilt React 19 + TypeScript + Ant Design + Tailwind CSS frontend with streaming conversation thread, Markdown/PDF deliverable preview, and slide-out Knowledge Base Management Drawer.
