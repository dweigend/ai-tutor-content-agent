# Operations and contracts

## Configure the HTTP listener

Set `CONTENT_AGENT_BEARER_TOKEN` in the process environment and run
`ai-tutor-content-agent serve --source-root ./courses`. The default listener is
`127.0.0.1:8000`. A non-loopback bind requires `--allow-non-loopback` and a
token with at least 32 characters and at least 16 distinct characters. All
tokens must consist of visible ASCII characters without spaces.

The server checks the Bearer header before reading or validating a `/v1`
request body. It uses the constant-time `hmac.compare_digest` comparison
exposed by `secrets.compare_digest`. Each response carries a server-generated
`X-Request-ID`. Error responses also include the same value as `request_id`
for correlation.

## Store application credentials

Run `login` with `CONTENT_AGENT_CODEX_ACCESS_TOKEN`,
`CONTENT_AGENT_CODEX_REFRESH_TOKEN` and `CONTENT_AGENT_CODEX_ACCOUNT_ID` set,
or pass a JSON object with `access_token`, `refresh_token` and `account_id`
to `login --from-stdin`. Use `--data-dir` or `CONTENT_AGENT_DATA_DIR` to
select the runtime directory. The default is `./data`.

The credential store writes `credentials/openai_codex.json` with mode `0600`
under that directory. The Codex CLI manages its own `auth.json` separately.
The data directory must be owned by the process user and must disallow group and
world writes. The `workspaces/` and `stage/` subdirectories require exact
mode `0700` and the same owner.

## Select a model profile

Run `ai-tutor-content-agent probe --profile PROFILE` to check configuration and
model routing for each role. Probe runs offline and checks local prerequisites.

| Profile | Route | Prerequisite |
| --- | --- | --- |
| `codex-default` | `openai-codex:` | App-owned Codex credentials from `login`. |
| `openai-api` | `openai:` | `OPENAI_API_KEY`. |
| `openrouter` | `openrouter:` | `OPENROUTER_API_KEY`. The route sets `openrouter_provider={"require_parameters": True}`. |

The default profile is `codex-default`. Set `CONTENT_AGENT_DEFAULT_PROFILE`
to change the configured default. The profile's `allow_paid_fallback` defaults
to `false`. Setting `CONTENT_AGENT_ALLOW_PAID_FALLBACK=true` permits the
configured fallback from `codex-default` to the OpenAI API when the primary
route is unavailable. Jobs freeze their role-to-model routes when they start.

## Review learner-facing explanations

The editorial tool prepares a conception brief, asks an Author to draft an
explanation, then calls a separate Editor to review it. The prompts use Mayer's
Coherence, Signaling, Segmenting and Personalization principles and ask the
Author to explain the concept before introducing jargon.

`EditorialConfig` supplies three to five few-shot reference texts and allows
up to two revision rounds per target in a run. The Author and Editor share the
job's PydanticAI `UsageLimits`. If the Editor still requests changes after the
last round, the tool quarantines the target. If the shared budget runs out,
the job escalates the issue as a blocked outcome.

## Author for understanding, transfer and creative application

- **Understanding.** Apply Mayer's coherence and segmenting principles by
  keeping each explanation focused and breaking it into manageable parts.
  Use prompts that surface common misconceptions, worked examples that show
  the reasoning, and contrasting examples that make the boundaries clear.
- **Transfer.** Vary the context and ask learners to compare contrasting cases
  so they can identify the principle and recognize when it applies. Use
  `transfer_family` to group related variants so Core can select a task from
  an unseen family for a delayed, unassisted check.
- **Open and creative application.** Use the `open` rule for tasks where
  learners devise their own approaches. Leave room for multiple valid
  solutions and ask learners to explain their choices and reflect on the
  trade-offs. The grader returns `unverifiable_or_alternative` for these answers.

## Submit and follow a job

1. Submit `POST /v1/jobs` with a source directory relative to the configured
   source root. Include an `Idempotency-Key` to retry the same request safely.
   Reusing the key with a different request returns `409`.
2. Follow `GET /v1/jobs/{job_id}/events`. SSE frames carry ordered sequence
   numbers as event IDs. Reconnect with `Last-Event-ID` or `after_seq` to
   receive events after that number. The header takes precedence.
3. Read the terminal status with `GET /v1/jobs/{job_id}`. To stop an active job,
   call `POST /v1/jobs/{job_id}/cancel`. Cancellation is cooperative and waits
   for the worker to finish with any in-flight I/O. Completed jobs and jobs
   whose publication already committed can return `409`.
4. For a published job, use `GET /v1/jobs/{job_id}/bundle` to retrieve the
   release identifiers, database filenames and SHA-256 checksums. The server
   checks both databases and the manifest against the published metadata on
   every request.

A public outcome reports the workspace revision, verification ID or fixed
blocked code, and counts of missing and quarantined targets. Public outcome and
bundle metadata exclude free-form model prose and host paths. The in-memory job
registry, idempotency keys and event buffers reset on process restart. The
workspace, stage and release directories persist.

## Handle API errors

Errors use RFC 9457 `application/problem+json`. Use `code` for branching and
`request_id` to identify the failed request in server logs.

| Status | Code | When it occurs |
| --- | --- | --- |
| `400` | `bad_request` | Invalid `Last-Event-ID` header, invalid `Idempotency-Key`, source directory outside or missing under the root, or unavailable model route. |
| `401` | `unauthorized` | Missing or invalid Bearer token. |
| `403` | `paid_fallback_forbidden` | The selected model route requires a paid fallback that the profile disallows. |
| `404` | `not_found` | Unknown job or profile. |
| `409` | `conflict`, `bundle_integrity_failed` | Request or job-state conflict, occupied destination, or damaged release files. |
| `422` | `validation_error` | Request fields fail schema validation, including an invalid `after_seq` query parameter. |
| `500` | `internal_error` | Unexpected request handling failure. |
| Other HTTP errors | `http_error` | An HTTP error such as `405 Method Not Allowed`. |

## Hand off a verified release

Set `publish: true` on an HTTP job or run the CLI with `--publish`. After a
current verification passes, the publisher moves the staged directory to an
unused destination using an atomic rename on the same filesystem. The default
destination is `data/releases/<course_id>/<release_revision>` under the default
data directory. A release contains `manifest.json`, `public.sqlite` and
`private.sqlite`. See the [Contract A v1 schema](../concepts/architecture.md#contract-a-v1)
for the manifest and database layouts.

Give AI Tutor Core the complete release directory. Its material reader opens
the public database and its grader opens the private database. Each verifies
the corresponding checksum before opening the database read-only. Set
`AI_TUTOR_BEARER_TOKEN` for the core server before starting it.

```sh
uv run ai-tutor-core serve --course-bundle ./data/releases/arithmetic/release-1
```

Keep the published directory immutable. Prepare a new release revision when the
source or draft changes.
