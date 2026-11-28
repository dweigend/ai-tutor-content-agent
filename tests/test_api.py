import asyncio
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime
from pathlib import Path
from threading import Event

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient, Response
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo
from test_agent_loop import Calls, _orchestrator_model, _tool_result

from ai_tutor_content_agent.__main__ import build_runtime
from ai_tutor_content_agent.agent.contracts import (
    BundleIntegrityError,
    JobCancellation,
    JobEvent,
    JobRequest,
    JobRunResult,
    ModelProfile,
    PaidFallbackForbiddenError,
    PublicBundleDescriptor,
    PublicJobOutcome,
)
from ai_tutor_content_agent.api.app import create_app
from ai_tutor_content_agent.api.worker import InProcessJobService
from ai_tutor_content_agent.bundle.compiler import ContractABundleCompiler
from ai_tutor_content_agent.bundle.contracts import (
    PublishedRelease,
    ReleaseManifest,
    VerificationReport,
)
from ai_tutor_content_agent.workspace.contracts import WorkspaceSnapshot
from ai_tutor_content_agent.workspace.store import SqliteWorkspace

_TOKEN = "sample-bearer"
_REQUEST = JobRequest(
    course_id="groups", source_dir="lessons", revision="draft-1", release_revision="release-1"
)
_PROFILE = ModelProfile(name="local", routes={"orchestrator": "openai:offline"})
_CANARY = "PRIVATE-CANARY-991"


class _Runner:
    def __init__(self, release_dir: Path) -> None:
        self.release_dir = release_dir
        self.executions = 0
        self.started = asyncio.Event()
        self.proceed = asyncio.Event()
        self.closed = asyncio.Event()

    async def run_job(
        self,
        job_id: str,
        request: JobRequest,
        profile: ModelProfile,
        on_event: Callable[[JobEvent], None],
        cancel_event: JobCancellation,
    ) -> JobRunResult:
        self.executions += 1
        assert profile == _PROFILE
        on_event(
            JobEvent(
                seq=99,
                job_id=job_id,
                event_type="run_started",
                timestamp=datetime.now(UTC),
                payload={},
            )
        )
        self.started.set()
        try:
            await self.proceed.wait()
            if request.revision == "error":
                raise OSError("/private/internal/path")
            if request.revision == "blocked":
                return JobRunResult(
                    outcome=PublicJobOutcome(
                        kind="blocked", workspace_revision=2, blocked_code="model_blocked"
                    ),
                )
            return JobRunResult(
                outcome=PublicJobOutcome(
                    kind="finished", verification_id="verified", workspace_revision=3
                ),
                published_release=PublishedRelease(
                    verification_id="verified",
                    course_id=request.course_id,
                    workspace_revision=3,
                    release_dir=str(self.release_dir),
                    manifest=ReleaseManifest(
                        course_id=request.course_id,
                        revision=request.revision,
                        release_revision=request.release_revision,
                        public_sha256="a" * 64,
                        private_sha256="b" * 64,
                    ),
                )
                if request.publish
                else None,
            )
        finally:
            self.closed.set()

    def verify_published(self, release: PublishedRelease) -> PublicBundleDescriptor:
        for filename in (release.manifest.public_file, release.manifest.private_file):
            try:
                if (Path(release.release_dir) / filename).read_bytes() == b"original":
                    continue
            except OSError:
                pass
            raise BundleIntegrityError(str(self.release_dir))
        return PublicBundleDescriptor.from_release(release)


@pytest.fixture
def runner(tmp_path: Path) -> _Runner:
    release = tmp_path / "release"
    release.mkdir()
    for filename in ("public.sqlite", "private.sqlite"):
        (release / filename).write_bytes(b"original")
    return _Runner(release)


@pytest.fixture
def service(runner: _Runner) -> InProcessJobService:
    def admit(request: JobRequest, _profile: ModelProfile) -> None:
        if request.source_dir == "paid":
            raise PaidFallbackForbiddenError
        if request.source_dir == "error":
            raise OSError("/private/internal/path")

    return InProcessJobService({"local": _PROFILE}, "local", runner, admit=admit, integrity=runner)


@pytest_asyncio.fixture
async def client(service: InProcessJobService) -> AsyncIterator[AsyncClient]:
    app = create_app(service, bearer_token=_TOKEN)
    async with (
        app.router.lifespan_context(app),
        AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://testserver",
            headers={"Authorization": f"Bearer {_TOKEN}"},
        ) as http,
    ):
        yield http


def assert_problem(response: Response, status: int, code: str) -> None:
    assert response.status_code == status, response.text
    assert response.headers["content-type"] == "application/problem+json"
    body = response.json()
    assert set(body) == {"type", "title", "status", "detail", "code", "request_id"}
    assert body["status"] == status
    assert body["code"] == code
    assert body["type"] == "about:blank"
    assert body["title"] and body["detail"]
    assert body["request_id"] == response.headers["X-Request-ID"]
    assert "/private/internal/path" not in response.text
    assert "Traceback" not in response.text


def read_sse(response: Response) -> list[JobEvent]:
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["X-Request-ID"]
    frames = []
    for frame in response.text.split("\n\n"):
        if not frame:
            continue
        id_line, event_line, data_line = frame.splitlines()
        assert data_line.startswith("data: ")
        event = JobEvent.model_validate_json(data_line.removeprefix("data: "))
        assert id_line == f"id: {event.seq}"
        assert event_line == f"event: {event.event_type}"
        frames.append(event)
    return frames


async def submit(client: AsyncClient, **changes: object) -> str:
    response = await client.post("/v1/jobs", json={**_REQUEST.model_dump(), **changes})
    assert response.status_code == 202, response.text
    job = response.json()
    assert job["status"] == "queued"
    assert "source_dir" not in job["request"]
    return job["job_id"]


@pytest.mark.parametrize("token", ["", " \t", "contains spaces"])
def test_app_requires_configured_bearer(service: InProcessJobService, token: str) -> None:
    with pytest.raises(ValueError, match="Bearer token"):
        create_app(service, bearer_token=token)


@pytest.mark.asyncio
@pytest.mark.parametrize("auth", [None, "Bearer wrong", "Basic sample", "Bearer"])
async def test_bearer_rejected(client: AsyncClient, auth: str | None) -> None:
    client.headers.pop("Authorization")
    if auth is not None:
        client.headers["Authorization"] = auth
    result = await client.get("/v1/profiles")
    assert_problem(result, 401, "unauthorized")
    assert result.headers["WWW-Authenticate"] == "Bearer"


@pytest.mark.asyncio
async def test_bearer_auth_precedes_json_validation(client: AsyncClient) -> None:
    headers = {"Content-Type": "application/json"}
    authorized = await client.post("/v1/jobs", content="{not json", headers=headers)
    assert_problem(authorized, 422, "validation_error")

    client.headers.pop("Authorization")
    unauthorized = await client.post("/v1/jobs", content="{not json", headers=headers)
    assert_problem(unauthorized, 401, "unauthorized")
    assert unauthorized.headers["WWW-Authenticate"] == "Bearer"
    for path in ("/v1", "/v1/unknown"):
        assert_problem(await client.get(path), 401, "unauthorized")
    assert (await client.get("/openapi.json")).status_code == 200


@pytest.mark.asyncio
async def test_profiles_are_public_metadata(client: AsyncClient) -> None:
    result = await client.get("/v1/profiles")
    assert result.status_code == 200
    assert result.json() == [_PROFILE.model_dump(mode="json")]
    assert _TOKEN not in result.text


@pytest.mark.asyncio
async def test_job_lifecycle_and_sse_resume(client: AsyncClient, runner: _Runner) -> None:
    job_id = await submit(client, publish=True)
    job_url = f"/v1/jobs/{job_id}"
    assert (await client.get(job_url)).json()["status"] == "running"
    assert_problem(await client.get(f"{job_url}/bundle"), 409, "conflict")

    runner.proceed.set()
    events = read_sse(await client.get(f"{job_url}/events"))
    assert [event.seq for event in events] == [1, 2, 3, 4]
    assert [event.event_type for event in events] == [
        "job_queued",
        "job_started",
        "run_started",
        "job_completed",
    ]
    assert all(event.job_id == job_id for event in events)
    assert (
        read_sse(await client.get(f"{job_url}/events", headers={"Last-Event-ID": "2"}))
        == events[2:]
    )
    assert read_sse(await client.get(f"{job_url}/events", params={"after_seq": 3})) == events[3:]
    for cursor in ("abc", "-1"):
        response = await client.get(f"{job_url}/events", headers={"Last-Event-ID": cursor})
        assert_problem(response, 400, "bad_request")

    completed = (await client.get(job_url)).json()
    assert (completed["status"], completed["workspace_revision"]) == ("completed", 3)
    assert completed["outcome"]["verification_id"] == "verified"
    bundle = await client.get(f"{job_url}/bundle")
    assert bundle.status_code == 200
    assert bundle.json() == completed["bundle"]
    assert events[-1].payload["outcome"] == completed["outcome"]
    assert str(runner.release_dir) not in bundle.text


@pytest.mark.asyncio
async def test_cancel_wakes_live_subscriber_and_only_transitions_once(
    client: AsyncClient,
    runner: _Runner,
    service: InProcessJobService,
) -> None:
    job_id = await submit(client)
    job_url = f"/v1/jobs/{job_id}"
    await asyncio.wait_for(runner.started.wait(), timeout=2)
    pending = asyncio.create_task(client.get(f"{job_url}/events", headers={"Last-Event-ID": "3"}))
    await asyncio.sleep(0)
    cancelled = await client.post(f"{job_url}/cancel")
    assert cancelled.status_code == 200
    assert cancelled.json()["status"] == "cancelled"
    await asyncio.wait_for(runner.closed.wait(), timeout=2)
    events = read_sse(await asyncio.wait_for(pending, timeout=2))
    assert [event.event_type for event in events] == ["job_cancelled"]
    assert tuple(events) == service.list_events(job_id, after_seq=3)
    assert_problem(await client.post(f"{job_url}/cancel"), 409, "conflict")


@pytest.mark.asyncio
async def test_cancel_queued_job_and_lifespan_shutdown(
    service: InProcessJobService,
    runner: _Runner,
) -> None:
    app = create_app(service, bearer_token=_TOKEN)
    async with app.router.lifespan_context(app):
        queued = service.create_job(_REQUEST)
        await service.cancel_job(queued.job_id)
        live = service.create_job(_REQUEST)
        await asyncio.wait_for(runner.started.wait(), timeout=2)
    assert runner.closed.is_set()
    assert service.get_job(live.job_id).status == "cancelled"
    assert [event.event_type for event in service.list_events(queued.job_id)] == [
        "job_queued",
        "job_cancelled",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(("revision", "status"), [("blocked", "blocked"), ("error", "failed")])
async def test_terminal_without_release(
    revision: str,
    status: str,
    client: AsyncClient,
    runner: _Runner,
    caplog: pytest.LogCaptureFixture,
) -> None:
    job_id = await submit(client, revision=revision)
    runner.proceed.set()
    job_url = f"/v1/jobs/{job_id}"
    stream = await client.get(f"{job_url}/events")
    assert read_sse(stream)[-1].event_type == f"job_{status}"
    record = await client.get(job_url)
    assert record.json()["status"] == status
    assert "/private/internal/path" not in record.text + stream.text
    if status == "failed":
        (logged,) = [entry for entry in caplog.records if job_id in entry.getMessage()]
        assert logged.exc_info and isinstance(logged.exc_info[1], OSError)
    assert_problem(await client.get(f"{job_url}/bundle"), 409, "conflict")


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["finished", "blocked"])
async def test_model_prose_and_workspace_ids_are_absent_from_http_and_sse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    target = f"target-{_CANARY}"

    def verify(
        _compiler: ContractABundleCompiler,
        snapshot: WorkspaceSnapshot,
        *,
        revision: str,
        release_revision: str,
        **_options: object,
    ) -> VerificationReport:
        return VerificationReport(
            verification_id="verified",
            course_id=snapshot.course_id,
            workspace_revision=snapshot.workspace_revision,
            revision=revision,
            release_revision=release_revision,
            passed=True,
            findings=(),
        )

    def turn(index: int, messages: list[ModelMessage], _info: AgentInfo) -> Calls:
        if index == 0:
            return [("ingest_sources", {})]
        if index == 1:
            return [
                (
                    "freeze_inventory",
                    {"items": [{"target_id": target, "kind": "goal", "title": "Count groups"}]},
                ),
                ("quarantine_item", {"item_id": target, "reason": "Needs revision"}),
            ]
        if kind == "finished":
            if index == 2:
                return [("verify_and_stage_bundle", {})]
            result = _tool_result(messages, "verify_and_stage_bundle").model_response_object()
            return [
                (
                    "finish",
                    {
                        "summary": _CANARY,
                        "verification_id": result["verification_id"],
                        "workspace_revision": result["workspace_revision"],
                    },
                )
            ]
        return [
            (
                "blocked",
                {
                    "reason": _CANARY,
                    "summary": _CANARY,
                    "quarantined_ids": [_CANARY],
                    "missing_targets": [_CANARY],
                },
            )
        ]

    monkeypatch.setattr(ContractABundleCompiler, "verify_and_stage", verify)
    lessons = tmp_path / "lessons"
    lessons.mkdir()
    (lessons / "groups.txt").write_text("Count objects in equal groups.", encoding="utf-8")
    runtime = tmp_path / "runtime"
    service = build_runtime(
        runtime,
        source_root=tmp_path,
        override_models={"orchestrator": _orchestrator_model(turn)},
    )
    app = create_app(service, bearer_token=_TOKEN)
    async with (
        app.router.lifespan_context(app),
        AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://testserver",
            headers={"Authorization": f"Bearer {_TOKEN}"},
        ) as client,
    ):
        job_id = await submit(client)
        job_url = f"/v1/jobs/{job_id}"
        stream = await client.get(f"{job_url}/events")
        events = read_sse(stream)
        record = await client.get(job_url)
        assert record.status_code == 200
        assert _CANARY not in record.text and _CANARY not in stream.text
        assert record.json()["status"] == ("completed" if kind == "finished" else "blocked")
        outcome = record.json()["outcome"]
        with SqliteWorkspace(runtime / "workspaces" / f"{job_id}.sqlite", "groups") as workspace:
            digest = workspace.digest()
        assert digest.quarantined_ids == digest.inventory_missing == (target,)
        assert outcome == {
            "kind": kind,
            "verification_id": "verified" if kind == "finished" else None,
            "workspace_revision": digest.workspace_revision,
            "blocked_code": "model_blocked" if kind == "blocked" else None,
            "quarantined_count": 1,
            "missing_target_count": 1,
        }
        assert [event.payload["outcome"] for event in events[-2:]] == [outcome, outcome]


@pytest.mark.asyncio
@pytest.mark.parametrize("filename", ["public.sqlite", "private.sqlite"])
@pytest.mark.parametrize("damage", ["delete", "tamper"])
async def test_bundle_integrity_error_is_sanitized(
    client: AsyncClient, runner: _Runner, filename: str, damage: str
) -> None:
    job_id = await submit(client, publish=True, source_dir=str(runner.release_dir))
    job_url = f"/v1/jobs/{job_id}"
    runner.proceed.set()
    await client.get(f"{job_url}/events")
    status = await client.get(job_url)
    good = await client.get(f"{job_url}/bundle")
    assert good.status_code == 200
    assert str(runner.release_dir.parent) not in status.text + good.text
    path = runner.release_dir / filename
    if damage == "delete":
        path.unlink()
    else:
        path.write_bytes(b"Original")
    problem = await client.get(f"{job_url}/bundle")
    assert_problem(problem, 409, "bundle_integrity_failed")
    assert str(runner.release_dir.parent) not in problem.text


@pytest.mark.asyncio
@pytest.mark.parametrize("shutdown", [False, True])
async def test_cancellation_drains_worker_thread(
    client: AsyncClient,
    runner: _Runner,
    service: InProcessJobService,
    monkeypatch: pytest.MonkeyPatch,
    shutdown: bool,
) -> None:
    thread_started = asyncio.Event()
    release_thread = Event()
    thread_finished = Event()
    cancellation = JobCancellation()
    loop = asyncio.get_running_loop()
    published = runner.release_dir / "published"

    def verify() -> None:
        loop.call_soon_threadsafe(thread_started.set)
        assert release_thread.wait(5)
        thread_finished.set()

    async def run_job(
        _job_id: str,
        _request: JobRequest,
        _profile: ModelProfile,
        _on_event: Callable[[JobEvent], None],
        cancel_event: JobCancellation,
    ) -> JobRunResult:
        nonlocal cancellation
        cancellation = cancel_event
        await cancel_event.run_io(verify)
        published.touch()
        return JobRunResult(outcome=PublicJobOutcome(kind="finished", workspace_revision=0))

    monkeypatch.setattr(runner, "run_job", run_job)
    job_id = await submit(client, publish=True)
    job_url = f"/v1/jobs/{job_id}"
    await asyncio.wait_for(thread_started.wait(), 2)
    if shutdown:
        stopping = asyncio.create_task(service.shutdown())
    else:
        stopping = asyncio.create_task(client.post(f"{job_url}/cancel"))
    try:
        async with asyncio.timeout(2):
            while not cancellation.is_set():
                await asyncio.sleep(0)
        assert not stopping.done()
        assert not thread_finished.is_set()
        assert (await client.get(job_url)).json()["status"] == "running"
        assert "job_cancelled" not in [event.event_type for event in service.list_events(job_id)]
    finally:
        release_thread.set()
    response = await asyncio.wait_for(stopping, 2)
    if response is not None:
        assert response.status_code == 200 and response.json()["status"] == "cancelled"
        assert "source_dir" not in response.json()["request"]
    assert thread_finished.is_set()
    events = read_sse(await client.get(f"{job_url}/events"))
    assert [event.event_type for event in events] == ["job_queued", "job_started", "job_cancelled"]
    assert not published.exists()
    assert_problem(await client.get(f"{job_url}/bundle"), 409, "conflict")


@pytest.mark.asyncio
async def test_idempotency_reuses_existing_job_and_rejects_changed_request(
    client: AsyncClient, runner: _Runner
) -> None:
    body = _REQUEST.model_dump()
    headers = {"Idempotency-Key": "submit-groups"}
    first, retry = await asyncio.gather(
        client.post("/v1/jobs", json=body, headers=headers),
        client.post(
            "/v1/jobs",
            json=dict(reversed(list(body.items()))),
            headers={"Idempotency-Key": " submit-groups "},
        ),
    )
    assert first.status_code == retry.status_code == 202
    job_id = first.json()["job_id"]
    assert retry.json()["job_id"] == job_id
    changed = await client.post("/v1/jobs", json={**body, "publish": True}, headers=headers)
    assert_problem(changed, 409, "conflict")
    runner.proceed.set()
    await client.get(f"/v1/jobs/{job_id}/events")
    final_retry = await client.post("/v1/jobs", json=body, headers=headers)
    assert final_retry.status_code == 202
    assert final_retry.json()["job_id"] == job_id
    assert final_retry.json()["status"] == "completed"
    assert runner.executions == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["", "   ", "x" * 129])
async def test_invalid_idempotency_key(client: AsyncClient, runner: _Runner, key: str) -> None:
    response = await client.post(
        "/v1/jobs", json=_REQUEST.model_dump(), headers={"Idempotency-Key": key}
    )
    assert_problem(response, 400, "bad_request")
    assert runner.executions == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["course_id", "revision", "release_revision"])
@pytest.mark.parametrize("value", [" \t ", "x" * 129])
async def test_invalid_identifier(
    client: AsyncClient, runner: _Runner, field: str, value: str
) -> None:
    response = await client.post("/v1/jobs", json={**_REQUEST.model_dump(), field: value})
    assert_problem(response, 422, "validation_error")
    assert runner.executions == 0


def test_identifiers_are_trimmed_before_length_is_checked() -> None:
    value = "x" * 128
    request = JobRequest(
        course_id=f" {value} ", source_dir="lessons", revision=" r ", release_revision=" v "
    )
    assert (request.course_id, request.revision, request.release_revision) == (value, "r", "v")


@pytest.mark.asyncio
async def test_problem_responses_and_request_ids(
    client: AsyncClient, caplog: pytest.LogCaptureFixture
) -> None:
    responses = [
        (await client.get("/v1/jobs/missing"), 404, "not_found"),
        (await client.get("/v1/jobs/missing/events"), 404, "not_found"),
        (await client.get("/v1/jobs/missing/bundle"), 404, "not_found"),
        (await client.post("/v1/jobs", json={}), 422, "validation_error"),
        (
            await client.post("/v1/jobs", json={**_REQUEST.model_dump(), "course_id": " "}),
            422,
            "validation_error",
        ),
        (
            await client.post("/v1/jobs", json={**_REQUEST.model_dump(), "source_dir": "paid"}),
            403,
            "paid_fallback_forbidden",
        ),
        (
            await client.post("/v1/jobs", json={**_REQUEST.model_dump(), "source_dir": "error"}),
            500,
            "internal_error",
        ),
        (
            await client.post("/v1/jobs", json={**_REQUEST.model_dump(), "profile": "unknown"}),
            404,
            "not_found",
        ),
    ]
    for response, status, code in responses:
        assert_problem(response, status, code)
        if status == 500:
            request_id = response.headers["X-Request-ID"]
            (logged,) = [entry for entry in caplog.records if request_id in entry.getMessage()]
            assert logged.exc_info and isinstance(logged.exc_info[1], OSError)
    assert len({r.headers["X-Request-ID"] for r, _, _ in responses}) == len(responses)


@pytest.mark.asyncio
async def test_openapi_contract(client: AsyncClient) -> None:
    docs = await client.get("/docs")
    assert docs.status_code == 200 and "Swagger UI" in docs.text
    result = await client.get("/openapi.json")
    assert result.status_code == 200
    assert "HTTPValidationError" not in result.text
    assert "ValidationError" not in result.json()["components"]["schemas"]
    assert "_JobIdentifier" not in result.text
    schema = result.json()
    paths = schema["paths"]
    assert {path: set(methods) for path, methods in paths.items()} == {
        "/v1/profiles": {"get"},
        "/v1/jobs": {"post"},
        "/v1/jobs/{job_id}": {"get"},
        "/v1/jobs/{job_id}/events": {"get"},
        "/v1/jobs/{job_id}/cancel": {"post"},
        "/v1/jobs/{job_id}/bundle": {"get"},
    }
    assert schema["components"]["securitySchemes"]["HTTPBearer"] == {
        "type": "http",
        "scheme": "bearer",
    }
    problem = schema["components"]["schemas"]["ProblemDetails"]
    assert set(problem["required"]) == {"type", "title", "status", "detail", "code", "request_id"}
    for methods in paths.values():
        for operation in methods.values():
            assert operation["security"] == [{"HTTPBearer": []}]
            responses = operation["responses"]
            assert {"401", "422", "500"} <= responses.keys()
            for status, response in responses.items():
                if int(status) < 400:
                    continue
                assert response["content"] == {
                    "application/problem+json": {
                        "schema": {"$ref": "#/components/schemas/ProblemDetails"}
                    }
                }
    events = paths["/v1/jobs/{job_id}/events"]["get"]
    assert "text/event-stream" in events["responses"]["200"]["content"]
    assert {param["name"] for param in events["parameters"]} == {
        "job_id",
        "Last-Event-ID",
        "after_seq",
    }


@pytest.mark.asyncio
async def test_concurrent_publish_same_destination_returns_conflict(
    client: AsyncClient, runner: _Runner
) -> None:
    body = {**_REQUEST.model_dump(), "publish": True}
    first = await client.post("/v1/jobs", json=body)
    assert first.status_code == 202
    second = await client.post("/v1/jobs", json=body)
    assert_problem(second, 409, "conflict")
    runner.proceed.set()
    await client.get(f"/v1/jobs/{first.json()['job_id']}/events")
    assert runner.executions == 1


def test_ensure_private_dir_creates_0700_and_rejects_loose_mode(tmp_path: Path) -> None:
    from ai_tutor_content_agent.__main__ import _ensure_private_dir, _open_trusted_data_dir

    data_dir = tmp_path / "app-data"
    ws = _ensure_private_dir(data_dir / "workspaces")
    assert (data_dir.stat().st_mode & 0o777) == 0o700
    assert (ws.stat().st_mode & 0o777) == 0o700

    ws.chmod(0o500)
    try:
        with pytest.raises(PermissionError, match="owner-only"):
            _ensure_private_dir(ws)
    finally:
        ws.chmod(0o700)

    ws.chmod(0o755)
    with pytest.raises(PermissionError, match="0700"):
        _ensure_private_dir(ws)
    ws.chmod(0o700)

    data_dir.chmod(0o775)
    with pytest.raises(PermissionError, match="group/world writable"):
        _ensure_private_dir(ws)
    data_dir.chmod(0o700)

    symlink_root = tmp_path / "linked-data"
    symlink_root.symlink_to(data_dir)
    with pytest.raises(OSError):
        _open_trusted_data_dir(symlink_root)

    outside = tmp_path / "outside"
    outside.mkdir(mode=0o700)
    symlink_ws = data_dir / "stage"
    symlink_ws.symlink_to(outside)
    with pytest.raises(OSError):
        _ensure_private_dir(symlink_ws)
