# AI Tutor Content Agent

Prepare course material from local sources and publish verified, immutable
course releases for AI Tutor. The agent works from a persistent SQLite draft and
publishes only after a deterministic verification gate passes.

## How the repositories fit together

```mermaid
flowchart LR
    SOURCES["Local course sources"] --> CONTENT["ai-tutor-content-agent"]
    CONTENT -->|"Verified Contract A v1 bundle"| CORE["ai-tutor-core"]
```

- [AI Tutor Core](https://github.com/dweigend/ai-tutor-core) reads releases and runs tutoring sessions.
- [AI Tutor App](https://github.com/dweigend/ai-tutor-app) is the learner interface. Its public HTTP client still uses the earlier tutor endpoints. Direct integration with Core's session API is pending.
- [AI Tutor Bench](https://github.com/dweigend/ai-tutor-bench) contains the evaluation tooling.
- [Scaffolding Coach](https://github.com/dweigend/scaffolding-coach) documents an experiment in guiding a tutor model with a separate coaching model.

## Five runtime modules

| Module | Responsibility |
| --- | --- |
| [`sources`](src/ai_tutor_content_agent/README.md) | Read local course files and normalize them to hash-pinned source spans. |
| [`workspace`](src/ai_tutor_content_agent/README.md) | Persist drafts, coverage targets and the operation log in SQLite. |
| [`bundle`](src/ai_tutor_content_agent/README.md) | Verify drafts and publish Contract A v1 releases. |
| [`agent`](src/ai_tutor_content_agent/README.md) | Route model calls and run the workspace-driven tool loop and specialists. |
| [`api`](src/ai_tutor_content_agent/README.md) | Expose job submission, status, cancellation and SSE over authenticated HTTP. |

## Quickstart

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/). For the default
Codex profile, set the credential variables described in the
[quickstart](docs/quickstart.md). Place the input files in `./course`.

```sh
uv sync
uv run ai-tutor-content-agent login
uv run ai-tutor-content-agent probe
uv run ai-tutor-content-agent run --course-id arithmetic --source-dir ./course \
  --revision draft-1 --release-revision release-1 --publish
```

Set `CONTENT_AGENT_BEARER_TOKEN` to use the HTTP service.

```sh
uv run ai-tutor-content-agent serve --source-root ./course
```

Open [Swagger UI](http://127.0.0.1:8000/docs), [ReDoc](http://127.0.0.1:8000/redoc)
or [OpenAPI JSON](http://127.0.0.1:8000/openapi.json) on the default loopback listener.
The [Python examples](docs/quickstart.md#run-and-publish-an-offline-python-job) use
an offline model and run without credentials.

## Documentation and repository map

- [Quickstart](docs/quickstart.md) runs a job, follows it over HTTP and SSE, and grades an answer from the published release.
- [Architecture](docs/concepts/architecture.md) defines the system boundaries, module rules and Contract A format.
- [Operations and contracts](docs/guides/operations-and-contracts.md) covers auth, routing, job monitoring and release handoff.
- [Python API](docs/reference/python-api.md) and [HTTP API](docs/reference/http-api.md) describe the public surfaces.
- Directory guides for [source](src/ai_tutor_content_agent/README.md), [contract baselines](contracts/README.md), [tests](tests/README.md) and [docs](docs/README.md).

Preview the docs locally with `uv run mkdocs serve`. Run the quality gate from
the repository root. Prefix each command with `heavy-slot` on a shared host.

```sh
uv sync --locked
uv run ruff format --check src tests docs/examples
uv run ruff check src tests docs/examples
uv run ty check src tests docs/examples
uv run pytest -q
uv run mkdocs build --strict
uv build
```
