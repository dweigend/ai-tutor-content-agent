# Contract baselines

These generated snapshots capture the public HTTP and Python contracts.

- [`openapi-v1.json`](openapi-v1.json) describes FastAPI's `/v1` HTTP and SSE surface.
- [`griffe-baseline.json`](griffe-baseline.json) captures the full `ai_tutor_content_agent` package tree with portable source paths. Compatibility checks also preserve `__all__` and reject removed fields or newly required fields on exported Pydantic models.

Regenerate both files from the repository root with the CLI.

```sh
uv run ai-tutor-content-agent export-openapi
uv run ai-tutor-content-agent export-griffe
```

The tests compare the snapshots to the live code. Set
`AI_TUTOR_COMPAT_BASE_REF` to a Git ref to check compatibility against its
published snapshots. CI uses the pull request's base commit or the previous
commit from the push event. If the ref predates a snapshot, its comparison
is skipped. Invalid refs fail the check.

```sh
AI_TUTOR_COMPAT_BASE_REF=HEAD uv run pytest -q tests/test_griffe_compat.py
```
