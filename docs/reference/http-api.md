# HTTP API

With the default listener running, open [Swagger UI](http://127.0.0.1:8000/docs),
[ReDoc](http://127.0.0.1:8000/redoc), or the
[live OpenAPI document](http://127.0.0.1:8000/openapi.json). The repository
keeps a [versioned OpenAPI export](https://github.com/dweigend/ai-tutor-content-agent/blob/main/contracts/openapi-v1.json).
Regenerate it with `uv run ai-tutor-content-agent export-openapi`.

| Method and path | Access | Success response |
| --- | --- | --- |
| `GET /v1/profiles` | Bearer | `200` with profile summaries. |
| `POST /v1/jobs` | Bearer | `202` with a job record. |
| `GET /v1/jobs/{job_id}` | Bearer | `200` with the current job record. |
| `GET /v1/jobs/{job_id}/events` | Bearer | `200 text/event-stream` with ordered job events. |
| `POST /v1/jobs/{job_id}/cancel` | Bearer | `200` with the job record after cancellation. |
| `GET /v1/jobs/{job_id}/bundle` | Bearer | `200` with verified, path-free release metadata. |

Send `Authorization: Bearer <token>` on each API request. Provide an optional
`Idempotency-Key` when creating a job. Resume an event stream after a sequence
number with `Last-Event-ID` or the `after_seq` query parameter. Responses carry
`X-Request-ID`.

Errors use RFC 9457 `ProblemDetails` with `type`, `title`, `status`, `detail`,
`code` and `request_id`. See the
[error table](../guides/operations-and-contracts.md#handle-api-errors) for the
status codes and their meaning.
