# ai-tutor-content-agent

Prepare courses from local sources and publish verified, immutable releases for AI Tutor. This repository currently provides the Python package, CLI skeleton, and foundation tests.

See [ARCHITECTURE.md](ARCHITECTURE.md) for runtime boundaries and the release format, and [AGENTS.md](AGENTS.md) for contribution and verification rules.

## Local verification

Use Python 3.12+ and `uv`. On a shared host, prefix each command with `heavy-slot`.

```sh
uv sync --locked
uv run ruff format --check src tests
uv run ruff check src tests
uv run ty check src tests
uv run pytest -q
uv build
```
