# Agent Instructions · ai-tutor-content-agent

Read [docs/concepts/architecture.md](docs/concepts/architecture.md) before changing runtime boundaries or release contracts.

## Core Principles

- **Minimum Sufficient Architecture (KISS / YAGNI).** Use a non-linear PydanticAI 2.76.0 orchestrator loop over a persistent SQLite workspace. Keep tool order driven by workspace state. Leave human-review UI and fixed processing stages out of the runtime.
- **Module isolation.** Keep `sources`, `workspace`, `bundle`, `agent`, and `api` within the import boundaries in the architecture. Wire concrete services only in `__main__.py`.
- **Contract A v1.** Publish immutable bundles compatible with the read-only consumer in `ai-tutor-core` at `0235b0a`.
- **Public repository hygiene.** Keep private institutional names, local absolute paths, and secrets out of repository files. Keep AI attribution out of files, commits, and pull requests.

## Git Workflow

Develop on `main` in small, verified checkpoint commits. Never force-push or rewrite history.

## Orchestration & Quality Governance

- The orchestrator owns goals, contracts, sequencing, acceptance checks, and checkpoint commits. Delegate bounded implementation packages to builders.
- Default reasoning is `medium`, with a ceiling of `high`. Use `gpt-6.2-sol` for implementation.
- Run an independent multi-provider Council at milestones, with at most two rounds. Builders cannot review their own work.
- Run adversarial `gpt-6.2-astra` audits at `high` for core milestones. Periodically check the live code against [docs/concepts/architecture.md](docs/concepts/architecture.md) for boundary drift and unnecessary complexity.

## Code & Verification Standards

Use Python 3.12+, `uv`, and Pydantic v2. Use strict type hints without `Any`, flat control flow, Google-style docstrings, and Ruff `C901 <= 10`. Tests set `pydantic_ai.models.ALLOW_MODEL_REQUESTS = False` at startup. Local and CI verification cost USD 0.00 in external API and GPU calls.

Run all mandatory local checks (prefix each command with `heavy-slot` on a shared host):

```sh
uv sync --locked
uv run ruff format --check src tests docs/examples
uv run ruff check src tests docs/examples
uv run ty check src tests docs/examples
uv run pytest -q
uv run mkdocs build --strict
uv build
```

The suite enforces public repository hygiene in `tests/test_repo_hygiene.py`.

When the HTTP or Python API changes, regenerate its baseline with `uv run ai-tutor-content-agent export-openapi` or
`uv run ai-tutor-content-agent export-griffe`, respectively.
