# Contributing to DeepSearch Agent Studio

Thank you for considering contributing to **DeepSearch Agent Studio**! Whether it's bug reports, documentation improvements, new sub-agents, or evaluation benchmarks, all contributions are welcome.

## Development Setup

### Prerequisites
- Python `3.12` and [`uv`](https://docs.astral.sh/uv/)
- Node.js `20+` and `pnpm`
- Docker & Docker Compose (for MySQL, PostgreSQL + `pgvector`, and Redis)

### Backend Setup

```bash
cp .env.example .env
uv sync --frozen
uv run pytest -q
```

### Frontend Setup

```bash
cd frontend
pnpm install
pnpm run dev
```

## Code Style & Quality

- Python code follows [Ruff](https://docs.astral.sh/ruff/) formatting and lint rules (see `.pre-commit-config.yaml`).
- TypeScript/React code must pass strict type checking (`pnpm run build`).
- All new features or bug fixes should include unit tests under `tests/`.
- Commit messages should follow [Conventional Commits](https://www.conventionalcommits.org/) (e.g., `feat(rag): support weighted RRF fusion`, `fix(routing): handle multi-turn pronoun follow-up`).

## Pull Request Process

1. Fork the repository and create a feature branch from `main`.
2. Ensure all offline tests (`uv run pytest`) and frontend build (`pnpm run build`) pass locally.
3. Update `README.md`, `CHANGELOG.md`, or `docs/` if your change affects configuration, APIs, or benchmarks.
4. Open a Pull Request using the repository PR template and clearly describe the motivation and verification steps.
