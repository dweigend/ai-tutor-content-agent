# ai-tutor-content-agent

Prepare courses from local Markdown, TXT, YAML and WebVTT sources. The content agent verifies the draft before publishing an immutable Contract A v1 release. The release format is tested against the read-only consumer in `ai-tutor-core` at commit `0235b0a`.

## Quickstart

Install with Python 3.12+ and `uv`. Use `uv sync --locked --extra pdf` if your sources include PDFs.

```sh
uv sync --locked
```

Store app-owned Codex credentials and check the default model profile. Set `CONTENT_AGENT_CODEX_ACCESS_TOKEN`, `CONTENT_AGENT_CODEX_REFRESH_TOKEN`, and `CONTENT_AGENT_CODEX_ACCOUNT_ID` in your environment before running `login`. You can also pass a JSON object with `access_token`, `refresh_token`, and `account_id` on stdin with `login --from-stdin`.

```sh
uv run ai-tutor-content-agent login
uv run ai-tutor-content-agent probe
```

The credential file is private to your user. `probe` checks route configuration and credential presence for all nine roles offline. The `openai-api` and `openrouter` profiles use `OPENAI_API_KEY` and `OPENROUTER_API_KEY`, respectively. Set `CONTENT_AGENT_ALLOW_PAID_FALLBACK=true` to let `codex-default` fall back to the OpenAI API when Codex credentials are missing.

Put your course sources in `courses/arithmetic`. Run one job and publish its verified result.

```sh
uv run ai-tutor-content-agent run \
  --course-id arithmetic --source-dir courses/arithmetic \
  --revision draft-1 --release-revision release-1 --publish
```

The command prints the job result as JSON and exits 0 on completion or 1 if the job is blocked or fails. The default release directory is `data/releases/arithmetic/release-1`. Use `--release-dir` to choose another destination on the same filesystem. Omit `--publish` to stop after verification and staging.

## HTTP API

Generate a Bearer token and start the server on the default loopback address, `127.0.0.1:8000`.

```sh
export CONTENT_AGENT_BEARER_TOKEN="$(uv run python -c 'from secrets import token_urlsafe; print(token_urlsafe(32))')"
uv run ai-tutor-content-agent serve --source-root courses
```

All `/v1` requests require `Authorization: Bearer <token>`. For HTTP jobs, `source_dir` is relative to the server's source root or an absolute path within it. The root defaults to the working directory. The interactive reference is at `/docs`, and the schema is at `/openapi.json`.

| Endpoint | Result |
| --- | --- |
| `GET /v1/profiles` | List configured routes and usage limits. |
| `POST /v1/jobs` | Queue a job and return 202 with its ID. Send `course_id`, `source_dir`, `revision`, and `release_revision`, plus optional `profile`, `publish`, and an `Idempotency-Key` header for safe retries. |
| `GET /v1/jobs/{job_id}` | Read job status and the server-authored public outcome projection (no free-form model prose or host paths). |
| `GET /v1/jobs/{job_id}/events` | Stream public job events as SSE until the job ends. |
| `POST /v1/jobs/{job_id}/cancel` | Cancel a queued or running job and wait for active work to unwind. |
| `GET /v1/jobs/{job_id}/bundle` | Re-verify both SQLite databases on disk against the published manifest and return path-free release metadata. Returns 409 until a valid release is available. |

To resume an SSE stream, send `Last-Event-ID` with the last event ID you received. The server sends events with greater IDs. You can also use the `after_seq` query parameter. Errors use RFC 9457 `application/problem+json`. Every response carries an `X-Request-ID` header.

Workspaces and releases are stored on disk. The job registry and SSE history live in the server process and reset on restart. See [ARCHITECTURE.md](ARCHITECTURE.md) for the release format and module boundaries.

## Local verification

On a shared host, prefix each command with `heavy-slot`. Tests use offline models and the pinned consumer.

```sh
uv sync --locked
uv run ruff format --check src tests
uv run ruff check src tests
uv run ty check src tests
uv run pytest -q
uv build
```
