# Agent Instructions · ai-tutor-content-agent

Read [docs/concepts/architecture.md](docs/concepts/architecture.md) before changing runtime boundaries or release contracts.

## Core Principles

- **Minimum Sufficient Architecture (KISS / YAGNI).** Use a non-linear PydanticAI 2.76.0 orchestrator loop over a persistent SQLite workspace. Keep tool order driven by workspace state. Leave human-review UI and fixed processing stages out of the runtime.
- **Module isolation.** Keep `sources`, `workspace`, `bundle`, `agent`, and `api` within the import boundaries in the architecture. Wire concrete services only in `__main__.py`.
- **Contract A v1.** Publish immutable bundles compatible with the read-only consumer in `ai-tutor-core` at `0235b0a`.
- **Public repository hygiene.** Keep private institutional names, local absolute paths, and secrets out of repository files. Keep AI attribution out of files, commits, and pull requests.

## Git Workflow

Develop on `main` in small, verified checkpoint commits. Get David's approval to push or publish. Never force-push or rewrite history. Preserve others' work and backups. Use a worktree only for two concurrent writers with overlapping changes.

Run a focused Council only for a merge to `main`, a release, an architecture milestone, or David's explicit request.

## Code & Verification Standards

Use Python 3.12+, `uv`, and Pydantic v2. Use strict type hints without `Any`, flat control flow, Google-style docstrings, and Ruff `C901 <= 10`. Tests set `pydantic_ai.models.ALLOW_MODEL_REQUESTS = False` at startup. Local and CI verification cost USD 0.00 in external API and GPU calls.

Run the relevant existing checks for each change. Run the full CI check set at integration, including strict docs and package builds. Prefix checks with `heavy-slot` on a shared host. Follow the global `test-audit` skill at `~/.agents/skills/test-audit/SKILL.md`.

The suite enforces public repository hygiene in `tests/test_repo_hygiene.py`.

When the HTTP or Python API changes, regenerate its baseline with `uv run ai-tutor-content-agent export-openapi` or
`uv run ai-tutor-content-agent export-griffe`, respectively.
