import asyncio
import json
from collections.abc import Callable
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from shutil import copytree
from threading import Event
from unittest.mock import Mock

import pytest
from ai_tutor_core.course.grader import SqliteCheckGrader
from ai_tutor_core.course.manifest import BundleManifest
from ai_tutor_core.course.material import SqliteCourseMaterialReader
from ai_tutor_core.tutor.types import (
    CourseContext,
    EvidenceVerdict,
    HelpLevel,
    PracticeContext,
    ViewContext,
)
from httpx import ASGITransport, AsyncClient
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, FunctionModel
from test_agent_loop import Calls, _orchestrator_model, _tool_result
from test_api import _CANARY, assert_problem, read_sse

from ai_tutor_content_agent.__main__ import build_runtime, create_app
from ai_tutor_content_agent.agent.contracts import JobCancellation, JobRecord
from ai_tutor_content_agent.bundle import compiler
from ai_tutor_content_agent.sources.contracts import SourceSpan
from ai_tutor_content_agent.workspace.contracts import JsonValue

_SVG = '<svg xmlns="http://www.w3.org/2000/svg"><circle cx="5" cy="5" r="3"/></svg>'
_PAIR_HINT = "Write an expression for each operation."
_CHECKS: dict[str, tuple[str, dict[str, JsonValue]]] = {
    "choice": ("exact_choice", {"expected": "A", "options": ["A", "B"]}),
    "decimal": ("numeric_tolerance", {"expected": 1.5, "tolerance": 0.01}),
    "pair": ("numeric_components", {"components": {"product": 20, "sum": 25}}),
    "explain": ("open", {}),
}


def _graph_calls(spans: list[SourceSpan]) -> Calls:
    nodes: Calls = [
        (
            "upsert_node",
            {
                "node": {
                    "id": node,
                    "title": title,
                    "kind": kind,
                    "state": "ready",
                    "source_span_ids": [span.span_id for span in spans],
                }
            },
        )
        for node, title, kind in (
            ("groups", "Count groups", "goal"),
            ("reading", "Multiplication", "page"),
            ("choice", "Choose an operation", "exercise"),
            ("decimal", "Calculate a decimal", "exercise"),
            ("pair", "Calculate two components", "exercise"),
            ("explain", "Explain the method", "exercise"),
        )
    ]
    edges: Calls = [
        ("upsert_edge", {"edge": {"src": task, "relation": "targets", "dst": "groups"}})
        for task in _CHECKS
    ]
    return [
        (
            "freeze_inventory",
            {
                "items": [
                    {
                        "target_id": "groups",
                        "kind": "goal",
                        "title": "Count groups",
                        "min_exercises": 4,
                        "required_source_span_ids": [span.span_id for span in spans],
                    }
                ]
            },
        ),
        *nodes,
        *edges,
        *nodes,
    ]


def _pair_hint(span: SourceSpan, text: str) -> Calls:
    return [
        (
            "upsert_material",
            {
                "material": {
                    "id": "pair-hint",
                    "node_id": "pair",
                    "kind": "hint",
                    "text": text,
                    "source_ref": span.relative_path,
                    "max_help": 1,
                    "state": "ready",
                    "source_span_ids": [span.span_id],
                }
            },
        )
    ]


def _content_calls(spans: dict[str, SourceSpan]) -> Calls:
    materials: Calls = [
        (
            "upsert_material",
            {
                "material": {
                    "id": f"{node}-{kind}",
                    "node_id": node,
                    "kind": kind,
                    "text": text,
                    "source_ref": filename,
                    "max_help": help_level,
                    "state": "ready",
                    "source_span_ids": [spans[filename].span_id],
                }
            },
        )
        for node, kind, text, filename, help_level in (
            ("reading", "definition", "Combine equal groups by repeated addition.", "course.md", 0),
            ("choice", "prompt", "Choose A for addition or B for subtraction.", "course.md", 0),
            ("decimal", "prompt", "What is one half of three?", "exercises.yaml", 0),
            ("pair", "prompt", "Multiply 4 by 5, then add 5 to the product.", "exercises.yaml", 0),
            ("explain", "prompt", "Explain how equal groups work.", "lesson.vtt", 0),
        )
    ]
    checks: Calls = [
        (
            "upsert_check",
            {
                "check": {
                    "step_id": task,
                    "target_id": "groups",
                    "task_id": task,
                    "rule_kind": kind,
                    "rule_payload": payload,
                    "state": "ready",
                    "source_span_ids": [spans["exercises.yaml"].span_id],
                }
            },
        )
        for task, (kind, payload) in _CHECKS.items()
    ]
    return [
        *materials,
        *checks,
        ("upsert_alias", {"alias": {"term": "Times rules", "node_id": "reading"}}),
        (
            "upsert_media_asset",
            {
                "asset": {
                    "id": "diagram",
                    "svg": _SVG,
                    "state": "ready",
                    "source_span_ids": [spans["course.md"].span_id],
                }
            },
        ),
    ]


def _course_model() -> FunctionModel:
    hint_source: SourceSpan | None = None

    def turn(index: int, messages: list[ModelMessage], info: AgentInfo) -> Calls:
        nonlocal hint_source
        if index == 0:
            return [("ingest_sources", {})]
        if index == 1:
            return [("list_source_spans", {"limit": 20})]
        if index == 2:
            result = _tool_result(messages, "list_source_spans")
            spans = {
                span.relative_path: span
                for span in (
                    SourceSpan.model_validate(row)
                    for row in json.loads(result.model_response_str())
                )
            }
            assert set(spans) == {"course.md", "exercises.yaml", "lesson.vtt"}
            hint_source = spans["lesson.vtt"]
            return [
                *_graph_calls(list(spans.values())),
                *_content_calls(spans),
                *_pair_hint(hint_source, "The answer is 20 and 25."),
            ]
        if index in (3, 5):
            return [("verify_and_stage_bundle", {})]
        report = json.loads(_tool_result(messages, "verify_and_stage_bundle").model_response_str())
        if index == 4:
            assert not report["passed"]
            assert [(finding["code"], finding["target_id"]) for finding in report["findings"]] == [
                ("spoiler", "pair-hint")
            ]
            assert "finish" not in {tool.name for tool in info.output_tools}
            assert hint_source is not None
            return _pair_hint(hint_source, _PAIR_HINT)
        assert index == 6
        assert report["passed"], report["findings"]
        assert "finish" in {tool.name for tool in info.output_tools}
        return [
            (
                "finish",
                {
                    "verification_id": report["verification_id"],
                    "workspace_revision": report["workspace_revision"],
                    "summary": _CANARY,
                },
            )
        ]

    return _orchestrator_model(turn)


@pytest.fixture
def source_root(tmp_path: Path) -> Path:
    root = tmp_path / "input"
    course = root / "arithmetic"
    course.mkdir(parents=True)
    (course / "course.md").write_text(
        "# Multiplication\n\nCombine equal groups by repeated addition.\n", encoding="utf-8"
    )
    (course / "exercises.yaml").write_text(
        'decimal: "Find half of three."\npair: "Multiply four by five, then add five."\n',
        encoding="utf-8",
    )
    (course / "lesson.vtt").write_text(
        "WEBVTT\n\n00:00:01.000 --> 00:00:04.000\nWrite an expression for each operation.\n",
        encoding="utf-8",
    )
    return root


def _assert_public_reader(release: Path) -> None:
    reader = SqliteCourseMaterialReader(release)
    (course,) = reader.courses()
    page = reader.material(course, ViewContext(ref="reading"))
    assert isinstance(page, tuple)
    assert [row.id for row in page] == ["reading-definition"]
    assert reader.material(course, CourseContext(), query="repeated addition") == page
    assert reader.material(course, CourseContext(), query="TIMES RULES") == page
    practice = reader.material(course, PracticeContext(ref="pair"))
    assert isinstance(practice, tuple)
    assert {row.max_help for row in practice} == {HelpLevel(0), HelpLevel(1)}
    assert [row.text for row in practice if row.max_help == HelpLevel(1)] == [_PAIR_HINT]
    assert {candidate.task_id for candidate in reader.probe_candidates(course, "groups")} == set(
        _CHECKS
    )
    assert reader.media("diagram") == _SVG


def _assert_grader(release: Path, manifest: BundleManifest) -> None:
    grader = SqliteCheckGrader(release)
    course = manifest.course
    for task, correct, incorrect in (
        ("choice", "A", "B"),
        ("decimal", "1.505", "1.4"),
        ("pair", "20; 25", "25; 20"),
    ):
        verdict = grader.check(course, task, correct)
        assert verdict.verdict is EvidenceVerdict.VERIFIED_CORRECT
        assert verdict.task_id == task
        assert grader.check(course, task, incorrect).verdict is EvidenceVerdict.VERIFIED_ERROR
    verdict = grader.check(course, "explain", "Put equal quantities into groups.")
    assert verdict.verdict is EvidenceVerdict.UNVERIFIABLE_OR_ALTERNATIVE
    assert verdict.task_id == "explain"


@pytest.mark.asyncio
async def test_offline_job_publishes_a_release_for_pinned_core(
    source_root: Path, tmp_path: Path
) -> None:
    token = "test-bearer"
    model = _course_model()
    model_calls = Mock(wraps=model.stream_function)
    model.stream_function = model_calls
    service = build_runtime(
        tmp_path / "runtime",
        source_root=source_root,
        override_models={"orchestrator": model},
    )
    app = create_app(service, bearer_token=token)
    request = {
        "course_id": "arithmetic",
        "source_dir": "arithmetic",
        "revision": "draft-1",
        "release_revision": "release-1",
        "publish": True,
    }
    release = tmp_path / "runtime" / "releases" / "arithmetic" / "release-1"
    async with (
        app.router.lifespan_context(app),
        AsyncClient(
            base_url="http://testserver",
            transport=ASGITransport(app=app),
            headers={"Authorization": f"Bearer {token}"},
        ) as client,
    ):
        queued = await client.post("/v1/jobs", json=request)
        assert queued.status_code == 202, queued.text
        assert "source_dir" not in queued.json()["request"]
        job_url = f"/v1/jobs/{queued.json()['job_id']}"
        async with asyncio.timeout(10):
            async with client.stream("GET", f"{job_url}/events") as stream:
                await stream.aread()
                events = read_sse(stream)
                assert _CANARY not in stream.text
        assert events[0].event_type == "job_queued"
        verifications = [
            event
            for event in events
            if event.event_type == "tool_call"
            and event.payload.get("tool_name") == "verify_and_stage_bundle"
        ]
        assert len(verifications) == 2
        assert events[-1].event_type == "job_completed"
        assert [event.seq for event in events] == list(range(1, len(events) + 1))
        status = await client.get(job_url)
        assert status.status_code == 200
        assert _CANARY not in status.text
        record = JobRecord.model_validate_json(status.content)
        assert record.status == "completed"
        assert record.outcome is not None and record.outcome.kind == "finished"
        assert [event.payload["outcome"] for event in events[-2:]] == [
            record.outcome.model_dump(mode="json")
        ] * 2
        result = await client.get(f"{job_url}/bundle")
        assert result.status_code == 200
        assert record.bundle is not None
        assert result.json() == record.bundle.model_dump(mode="json")
        assert str(tmp_path) not in status.text + result.text

        assert model_calls.call_count > 0
        model_calls.reset_mock()
        duplicate = await client.post("/v1/jobs", json=request)
        assert_problem(duplicate, 409, "conflict")
        assert duplicate.json()["detail"] == "Release destination already exists"
        model_calls.assert_not_called()

        await _assert_damaged_release_is_rejected(client, job_url, release, tmp_path)
        assert (await client.get(f"{job_url}/bundle")).json() == result.json()
    manifest = BundleManifest(release)
    assert (manifest.course.course_id, manifest.course.revision, manifest.release_revision) == (
        "arithmetic",
        "draft-1",
        "release-1",
    )
    with closing(manifest.verify_database("public").open()) as public:
        assert public.execute(
            "SELECT material_id FROM materials_fts WHERE materials_fts MATCH 'multiplication'"
        ).fetchall() == [("reading-definition",)]
    with closing(manifest.verify_database("private").open()) as private:
        assert private.execute("SELECT count(*) FROM checks").fetchone() == (4,)
    _assert_public_reader(release)
    _assert_grader(release, manifest)

    public_only = copytree(release, tmp_path / "public-only")
    (public_only / "private.sqlite").unlink()
    _assert_public_reader(public_only)


async def _assert_integrity_failure(client: AsyncClient, job_url: str, tmp_path: Path) -> None:
    problem = await client.get(f"{job_url}/bundle")
    assert_problem(problem, 409, "bundle_integrity_failed")
    assert str(tmp_path) not in problem.text


async def _assert_damaged_release_is_rejected(
    client: AsyncClient, job_url: str, release: Path, tmp_path: Path
) -> None:
    manifest = release / "manifest.json"
    original_manifest = manifest.read_bytes()
    for database in ("public", "private"):
        db_file = release / f"{database}.sqlite"
        original = db_file.read_bytes()
        db_file.unlink()
        await _assert_integrity_failure(client, job_url, tmp_path)
        tampered = bytes([original[0] ^ 1]) + original[1:]
        db_file.write_bytes(tampered)
        await _assert_integrity_failure(client, job_url, tmp_path)
        changed_manifest = json.loads(original_manifest)
        changed_manifest[f"{database}_sha256"] = sha256(tampered).hexdigest()
        manifest.write_text(json.dumps(changed_manifest), encoding="utf-8")
        await _assert_integrity_failure(client, job_url, tmp_path)
        manifest.write_bytes(original_manifest)
        backup = tmp_path / db_file.name
        backup.write_bytes(original)
        db_file.unlink()
        db_file.symlink_to(backup)
        await _assert_integrity_failure(client, job_url, tmp_path)
        db_file.unlink()
        db_file.write_bytes(original)


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["staging", "publishing"])
async def test_cancel_during_real_bundle_write(
    source_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    requested = asyncio.Event()
    resume = Event()
    unwound = Event()

    def pause[T, **P](operation: Callable[P, T]) -> Callable[P, T]:
        def blocked(*args: P.args, **kwargs: P.kwargs) -> T:
            loop.call_soon_threadsafe(started.set)
            try:
                assert resume.wait(5)
                return operation(*args, **kwargs)
            finally:
                unwound.set()

        return blocked

    request_cancel = JobCancellation.request

    def note_cancellation(token: JobCancellation) -> bool:
        requested.set()
        return request_cancel(token)

    monkeypatch.setattr(JobCancellation, "request", note_cancellation)
    if phase == "staging":
        monkeypatch.setattr(compiler, "_write_bundle", pause(compiler._write_bundle))
    else:
        monkeypatch.setattr(compiler, "_publish_directory", pause(compiler._publish_directory))

    runtime = tmp_path / "runtime"
    service = build_runtime(
        runtime, source_root=source_root, override_models={"orchestrator": _course_model()}
    )
    app = create_app(service, bearer_token="test-bearer")
    async with (
        app.router.lifespan_context(app),
        AsyncClient(
            base_url="http://testserver",
            transport=ASGITransport(app=app),
            headers={"Authorization": "Bearer test-bearer"},
        ) as client,
    ):
        queued = await client.post(
            "/v1/jobs",
            json={
                "course_id": "arithmetic",
                "source_dir": "arithmetic",
                "revision": "draft-1",
                "release_revision": "release-1",
                "publish": True,
            },
        )
        assert queued.status_code == 202, queued.text
        job_id = queued.json()["job_id"]
        job_url = f"/v1/jobs/{job_id}"
        await asyncio.wait_for(started.wait(), 2)
        cancelling = asyncio.create_task(client.post(f"{job_url}/cancel"))
        try:
            await asyncio.wait_for(requested.wait(), 2)
            assert not cancelling.done()
            assert (await client.get(job_url)).json()["status"] == "running"
            assert all(event.event_type != "job_cancelled" for event in service.list_events(job_id))
            assert not unwound.is_set()
        finally:
            resume.set()
        response = await asyncio.wait_for(cancelling, 2)
        assert response.status_code == 200
        assert response.json()["status"] == "cancelled"
        assert unwound.is_set()
        events = read_sse(await client.get(f"{job_url}/events"))
        assert events[-1].event_type == "job_cancelled"
        assert_problem(await client.get(f"{job_url}/bundle"), 409, "conflict")
        assert not (runtime / "releases" / "arithmetic" / "release-1").exists()
        if phase == "staging":
            assert not list((runtime / "stage" / job_id).iterdir())


@pytest.mark.asyncio
async def test_production_api_checks_source_root_and_paid_fallback(
    source_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CONTENT_AGENT_ALLOW_PAID_FALLBACK", "false")
    (source_root / "link").symlink_to(tmp_path, target_is_directory=True)
    service = build_runtime(tmp_path / "runtime", source_root=source_root)
    app = create_app(service, bearer_token="test-bearer")
    request = {"course_id": "arithmetic", "revision": "draft-1", "release_revision": "release-1"}
    async with AsyncClient(
        base_url="http://testserver",
        transport=ASGITransport(app=app),
        headers={"Authorization": "Bearer test-bearer"},
    ) as client:
        for source_dir in (str(tmp_path), "../input/arithmetic", "link", "link/input/arithmetic"):
            response = await client.post("/v1/jobs", json={**request, "source_dir": source_dir})
            assert_problem(response, 400, "bad_request")
            assert str(tmp_path) not in response.text
        response = await client.post("/v1/jobs", json={**request, "source_dir": "arithmetic"})
        assert_problem(response, 403, "paid_fallback_forbidden")
