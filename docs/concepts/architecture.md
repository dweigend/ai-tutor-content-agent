# AI Tutor Content Agent · Architecture

The content agent prepares course material from local sources and publishes an immutable Contract A v1 release for the read-only consumer in `ai-tutor-core`. This document defines the runtime architecture and module boundaries.

## System Boundary

```mermaid
flowchart LR
    SOURCES["Local Course Sources"] --> WORKSPACE
    subgraph CONTENT["ai-tutor-content-agent"]
        WORKSPACE[("Persistent SQLite Workspace")] <--> LOOP["PydanticAI 2.76.0 Orchestrator Loop"]
    end
    CONTENT --> RELEASE["Contract A v1 Immutable Release Bundle<br/>manifest.json + public.sqlite + private.sqlite"]
    RELEASE --> CORE["ai-tutor-core · Read-Only Consumer"]
```

The orchestrator reads the workspace state and chooses which tools to call next. The persistent workspace supports revisiting earlier work as new evidence arrives. The deterministic release gate governs publication. The runtime has no human-review UI or fixed waterfall.

## Runtime Modules

Arrows show permitted imports from the caller to the dependency. Each area owns its implementation. Across runtime areas, import only named public symbols from the dependency's `ai_tutor_content_agent.<area>.contracts` module. Package-level imports, wildcard imports, and imports of names starting with `_` are forbidden across those boundaries. Only `__main__.py` imports concrete implementations across areas to wire services at startup. The root package exports contracts for consumers. Runtime areas import directly from the contract modules.

```mermaid
flowchart TD
    PUBLIC["__init__"] --> SRC["sources"] & WS["workspace"] & BUNDLE["bundle"] & AGENT["agent"]
    MAIN["__main__"] --> SRC["sources"] & WS["workspace"] & BUNDLE["bundle"] & AGENT["agent"] & API["api"]
    API --> WS & AGENT
    AGENT --> SRC & WS & BUNDLE
    BUNDLE --> SRC & WS
    WS --> SRC
```

| Area | Responsibility | Allowed project imports |
| --- | --- | --- |
| `sources` | Read local Markdown, TXT, VTT, YAML and optional PDF. Normalize content into immutable, hash-pinned source spans. Use the standard library, Pydantic, PyYAML and optional pypdf. | None outside its own area. |
| `workspace` | Own the private SQLite WAL store for source spans, the draft graph, and the frozen Target Inventory (Soll-Inventar). The inventory keeps required targets in scope even if draft nodes are deleted. Its source root hash is immutable after freeze. Persist an append-only, idempotent Ops-Log keyed by `job:run:tool_call_id`. Propagate `stale` state and expose a compact status digest and budget ledger. | `sources.contracts` |
| `bundle` | Compile and deterministically verify Contract A v1. | `sources.contracts`, `workspace.contracts`. Runtime imports of `pydantic_ai`, `ai_tutor_core`, and FastAPI are forbidden. |
| `agent` | Run the orchestrator, delegate specialist work, and route model requests. This area alone imports `pydantic_ai`. | `sources.contracts`, `workspace.contracts`, `bundle.contracts` |
| `api` | Adapt the job service to FastAPI and run jobs in process with `asyncio.Task`. | `workspace.contracts`, `agent.contracts`. No direct SQLite or model SDK access. |
| `__init__` | Re-export public types and ports listed in `__all__`. | Named public symbols from `sources.contracts`, `workspace.contracts`, `bundle.contracts` and `agent.contracts`. |
| `__main__` | Compose services for `serve`, `run`, `login` and `probe`. Generate baselines with `export-openapi` and `export-griffe`. | All five areas, including concrete modules and factories. |

## Contract A v1

The compiler targets `ai-tutor-core` commit `0235b0a`. A release contains three files. Each consumer adapter verifies only its own database against the manifest SHA-256 before opening it with `mode=ro&immutable=1`. The material reader opens `public.sqlite` and the grader opens `private.sqlite`.

The flat `manifest.json` holds integer `schema_version: 1` plus non-empty strings `course_id`, `revision`, `release_revision`, `public_file`, `public_sha256`, `private_file`, and `private_sha256`. `public_file` and `private_file` must literally be `"public.sqlite"` and `"private.sqlite"` pointing to regular files (never symlinks).

The compiler emits all required public tables plus `practice_families`, `media_assets`, and `materials_fts` deterministically, along with the consumer indexes `edges_by_destination(dst, relation)` and `materials_by_node(node_id, id)`. `material_embeddings` is optional and omitted by default because `ai-tutor-core` computes fallback vectors on read from `f"{title} {text}"` using the same local `blake2b` feature-hashing algorithm (at Python float precision); if stored blobs are enabled later, they must match `embedding_blob(f"{title} {text}")` (`1024` bytes, 256 little-endian `float32`) byte-for-byte in the consumer test.

| Database | Table | Fields and semantics |
| --- | --- | --- |
| `public.sqlite` (required) | `nodes` | `id, kind, title`. Kinds are `goal`, `concept`, `page`, `exercise`, `check_step`, and `module`. |
| | `edges` | `src, relation, dst`. Directions: `exercise -> goal` (exactly one goal per exercise) or `concept -> goal` (`targets`), `exercise -> check_step` (exactly one exercise parent per step) or `module -> node` (`contains`), `check_step\|exercise -> concept` (`targets_aspect`), `concept -> goal` (`aspect_of`), `node -> prerequisite` (`requires`). |
| | `materials` | `id, node_id, kind, text, source_ref, max_help`. Kinds are `prompt`, `definition`, `hint`, and `explanation`. Help levels range from 0 to 4 (`prompt`/`definition`/`explanation` default to 0; graded `hint` uses 1–3; level 4 is a worked parallel example). |
| | `aliases` | `term, node_id` |
| `public.sqlite` (optional) | `practice_families` | `task_id, family` |
| | `media_assets` | `id, svg` |
| | `materials_fts` | FTS5 with `material_id UNINDEXED, title, text` |
| | `material_embeddings` | Optional (`material_id, embedding`; omitted by default; 1024-byte 256-dim LE `float32` matching `embedding_blob(f"{title} {text}")` if emitted) |
| `private.sqlite` | `checks` | `step_id, target_id, rule_kind, rule_version, rule_payload, transfer_family`. `target_id` is the learning goal ID returned as `CheckVerdict.goal_id`. |

Every check uses `rule_version = 1`. In each JSON `rule_payload`, `task_id` is the parent exercise ID. The optional string `aspect_id` sets the grader's scope to `PARTIAL_ASPECT`.

| Rule kind | Required payload fields | Optional payload fields |
| --- | --- | --- |
| `exact_choice` | `task_id`, `expected` (string) | `aspect_id`, `options` (list of strings) |
| `numeric_tolerance` | `task_id`, `expected` (finite number) | `aspect_id`, `tolerance` (finite non-negative number, defaults to `0`) |
| `numeric_components` | `task_id`, `components` (non-empty JSON object mapping component names to finite numbers, preserving key order for positional answers) | `aspect_id`, `tolerance` (finite non-negative number, defaults to `0`) |
| `open` | `task_id` | `aspect_id` |

An open payload is `{"task_id": "<exercise_id>"}` with an optional `aspect_id`. It carries no grading fields. The grader returns `unverifiable_or_alternative` and preserves task attribution.

`transfer_family` is optional metadata on a check. The compiler exposes the
exercise's family in `practice_families` and defaults to the exercise ID when
no family is assigned. Explicit assignments for the same exercise must agree.

The verifier checks DAG acyclicity, source-span grounding, the restricted template and expression calculator, and spoilers. It raises an `inventory_source_root` finding if the current source root differs from the one pinned by the inventory. Public reads use only `public.sqlite`. The compiler stages a verified revision under `stage/<job_id>/<verification_id>/`. Publication atomically renames that directory on the same filesystem without rebuilding it.

## Orchestrator

- Drive the native loop with `orchestrator.run_stream_events()`. Supply the current workspace digest through `@orchestrator.instructions`. Use two `FunctionToolset` instances with parallel `read_tools` and `write_tools(sequential=True)`.
- Set `output_type=[ToolOutput(Finish, name="finish"), ToolOutput(Blocked, name="blocked")]`. The PydanticAI 2.76.0 defaults are `final_result_Finish` and `final_result_Blocked`, so the default finish tool would escape a filter keyed to `"finish"`. `PrepareOutputTools` filters on that exact name and exposes it only when the staged verification report passed and matches the current workspace revision. Recheck both conditions in `@orchestrator.output_validator`. Loop tests check the exposed output tools before verification, after verification passes, and after a subsequent workspace mutation.
- Use `ProcessHistory` to replace older tool returns with compact stubs while preserving every tool call and return ID. A watchdog detects stalls or oscillation and quarantines affected work.
- Delegate to `prereq`, `quiz`, `exercise`, and `faq` specialists with isolated context and shared `UsageLimits`. Exercise generation uses schemas and templates. An optional critic or blind solver can check for spoilers.
- Run editorial work as Conception → Author → separate Editor. Apply Mayer's Coherence, Signaling, Segmenting, and Personalization principles. Explain concepts before jargon and use three to five configurable few-shot reference texts. The Editor reviews independently and returns structured revision requests to the Author when it finds defects. Allow up to two revision rounds per item within the shared `UsageLimits` budget. Escalate or quarantine unresolved items when either limit is reached.

Use one route factory to map roles to models. Freeze that mapping when the job starts.

| Route | Provider setup |
| --- | --- |
| `openai-codex:` | Use `OpenAICodexModel` and an app-owned `OpenAICodexCredentialSource`. Keep credentials in the app data directory with mode `0600`. The CLI's `auth.json` stays separate. |
| `openai:…` | Use the OpenAI API with its configured key. |
| `openrouter:` | Use `OpenRouterModel` with `openrouter_provider={"require_parameters": True}`. Adding the route takes one profile entry. |

`allow_paid_fallback` defaults to `false`.

## HTTP Adapter

The API binds to loopback by default. The `serve` command requires explicit opt-in and a strong Bearer token for a non-loopback listener. All `/v1` endpoints require Bearer auth. Errors use RFC 9457 `application/problem+json`, and responses carry an `X-Request-ID` header.

The process owns job records and an ordered event buffer for each job. Each job runs in an `asyncio.Task` and writes its draft to a job-scoped SQLite workspace. Shutdown cancels active tasks and waits for them to exit. The filesystem retains workspaces, staging directories and releases across server restarts. The in-memory job registry and event buffers reset.

The composition root restricts HTTP source paths to the configured source root. Source ingestion and verification run in worker threads. Publication follows a current passing verification and commits atomically before the worker reports completion.

| Endpoint | Purpose |
| --- | --- |
| `POST /v1/jobs` | Start a job. |
| `GET /v1/jobs/{id}` | Read job status. |
| `GET /v1/jobs/{id}/events` | Stream SSE events and resume from `Last-Event-ID`. |
| `POST /v1/jobs/{id}/cancel` | Cancel a job. |
| `GET /v1/jobs/{id}/bundle` | Retrieve the published release. |
| `GET /v1/profiles` | List configured profiles. |

## Verification and Zero-Cost Policy

Tests set `pydantic_ai.models.ALLOW_MODEL_REQUESTS = False` before collection. Use `TestModel` or `FunctionModel` for model-dependent behavior. Local and CI verification spend USD 0.00 on external API and GPU calls.

Tests enforce AST import allowlists and public repository hygiene. The offline HTTP acceptance test submits a multi-file course, runs the production composition with a `FunctionModel`, publishes a release and opens it with the pinned `ai-tutor-core` reader and grader. The consumer dependency stays outside the runtime package.

The [reference pages](../reference/python-api.md) describe the Python and HTTP surfaces. The
repository's `contracts/` directory holds generated snapshots for exact export and
compatibility checks. The `docs/` directory contains the MkDocs site and the quickstart
examples verified by the test suite.
