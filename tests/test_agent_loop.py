import json
from collections.abc import AsyncIterator, Callable, Iterator
from hashlib import sha256
from pathlib import Path
from typing import get_args

import pytest
from ai_tutor_core.course.grader import SqliteCheckGrader
from ai_tutor_core.course.manifest import BundleManifest
from ai_tutor_core.course.material import SqliteCourseMaterialReader
from ai_tutor_core.tutor.types import EvidenceVerdict, PracticeContext
from pydantic import BaseModel, ValidationError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.usage import RunUsage, UsageLimits

from ai_tutor_content_agent.agent.contracts import (
    AgentRole,
    AuthorDraft,
    Blocked,
    ConceptionBrief,
    CriticVerdict,
    EditorialConfig,
    EditorVerdict,
    ExerciseProposal,
    FaqEntry,
    FaqProposal,
    Finish,
    JobEvent,
    ModelProfile,
    PrereqProposal,
    QuizProposal,
    default_editorial_config,
)
from ai_tutor_content_agent.agent.history import StallWatchdog, compact_history
from ai_tutor_content_agent.agent.orchestrator import OrchestratorDeps, run_orchestrator
from ai_tutor_content_agent.agent.routing import ModelRouteFactory
from ai_tutor_content_agent.agent.specialists import SpecialistContext, run_editorial_loop
from ai_tutor_content_agent.bundle.calculator import ExerciseTemplateRenderer
from ai_tutor_content_agent.bundle.compiler import ContractABundleCompiler
from ai_tutor_content_agent.bundle.contracts import ExerciseTemplate, RenderedExercise
from ai_tutor_content_agent.sources.contracts import SourceSpan
from ai_tutor_content_agent.sources.loader import LocalSourceLoader
from ai_tutor_content_agent.workspace.contracts import (
    DraftCheck,
    DraftEdge,
    DraftMaterial,
    DraftNode,
    JsonValue,
    OpKey,
    TargetInventoryItem,
)
from ai_tutor_content_agent.workspace.store import SqliteWorkspace

type ToolArgs = dict[str, JsonValue]
type Calls = list[tuple[str, ToolArgs]]
type Turn = Callable[[int, list[ModelMessage], AgentInfo], Calls]

_BLOCK: ToolArgs = {"reason": "offline_test", "summary": "No release was requested."}


def _orchestrator_model(turn: Turn) -> FunctionModel:
    index = 0

    async def stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[DeltaToolCalls]:
        nonlocal index
        current = index
        index += 1
        yield {
            i: DeltaToolCall(tool, json.dumps(args), tool_call_id=f"call-{current}-{i}")
            for i, (tool, args) in enumerate(turn(current, messages, info))
        }

    return FunctionModel(stream_function=stream)


def _proposal_model(output: BaseModel) -> FunctionModel:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert not info.function_tools
        assert len(messages) == 1
        return ModelResponse(
            parts=[ToolCallPart(info.output_tools[0].name, output.model_dump_json())]
        )

    return FunctionModel(respond)


@pytest.fixture
def deps(tmp_path: Path) -> Iterator[OrchestratorDeps]:
    source_dir = tmp_path / "sources"
    source_dir.mkdir()
    (source_dir / "lesson.md").write_text(
        "# Groups\n\nUse repeated addition to count objects in equal groups. "
        "Write one term for each group, then add the terms. You can check the result "
        "by counting the objects individually. Practice with groups of various sizes "
        "before you explain the method.\n",
        encoding="utf-8",
    )
    factory = ModelRouteFactory(tmp_path)
    profile = ModelProfile(
        name="offline", routes={role: "openai:offline" for role in get_args(AgentRole.__value__)}
    )
    with SqliteWorkspace(tmp_path / "workspace.sqlite", "groups") as store:
        yield OrchestratorDeps(
            sources=LocalSourceLoader(),
            workspace=store,
            compiler=ContractABundleCompiler(),
            renderer=ExerciseTemplateRenderer(),
            job_id="job",
            run_id="run",
            stage_root=tmp_path / "stage",
            revision="draft-1",
            release_revision="release-1",
            frozen_routes=factory.freeze(profile),
            route_factory=factory,
            source_dir=source_dir,
        )


def _key(name: str) -> OpKey:
    return OpKey(job_id="seed", run_id="seed", tool_call_id=name)


def _span(deps: OrchestratorDeps) -> SourceSpan:
    return deps.workspace.list_spans()[-1]


def _goal(span: SourceSpan) -> DraftNode:
    return DraftNode(
        id="goal",
        kind="goal",
        title="Count equal groups",
        state="ready",
        source_span_ids=(span.span_id,),
    )


def _inventory(span: SourceSpan, *, exercises: int = 0) -> TargetInventoryItem:
    return TargetInventoryItem(
        target_id="goal",
        kind="goal",
        title="Count equal groups",
        min_exercises=exercises,
        required_source_span_ids=(span.span_id,),
    )


def _ingest(deps: OrchestratorDeps) -> SourceSpan:
    assert deps.source_dir is not None
    deps.workspace.ingest_sources(deps.sources.load(deps.source_dir), _key("source"))
    return _span(deps)


def _seed_goal(deps: OrchestratorDeps) -> SourceSpan:
    span = _ingest(deps)
    deps.workspace.freeze_inventory((_inventory(span),), _key("freeze"))
    deps.workspace.upsert_node(_goal(span), _key("goal"))
    return span


def _finish(deps: OrchestratorDeps) -> ToolArgs:
    report = deps.latest_report
    assert report is not None and report.passed, report
    return Finish(
        verification_id=report.verification_id,
        workspace_revision=report.workspace_revision,
        summary="Verified the draft",
    ).model_dump(mode="json")


def _tool_result(messages: list[ModelMessage], name: str) -> ToolReturnPart:
    return next(
        part
        for message in reversed(messages)
        if isinstance(message, ModelRequest)
        for part in reversed(message.parts)
        if isinstance(part, ToolReturnPart) and part.tool_name == name
    )


@pytest.mark.asyncio
async def test_orchestrator_contains_exhausted_model_retries(deps: OrchestratorDeps) -> None:
    _seed_goal(deps)
    deps.workspace.quarantine_item("goal", "Needs revision", _key("quarantine"))

    def turn(index: int, _messages: list[ModelMessage], _info: AgentInfo) -> Calls:
        assert index < 4
        return [("blocked", {"reason": "missing required summary"})]

    events: list[JobEvent] = []
    deps.event_sink = events.append
    deps.override_models = {"orchestrator": _orchestrator_model(turn)}
    outcome = await run_orchestrator("Review the draft", deps)
    assert isinstance(outcome, Blocked) and outcome.reason == "model_behavior"
    assert outcome.quarantined_ids == outcome.missing_targets == ("goal",)
    assert deps.workspace.digest().budget.requests_by_role == {"orchestrator": 4}
    assert events[-1].event_type == "run_completed" and events[-1].payload["status"] == "blocked"


@pytest.mark.asyncio
async def test_blocked_output_uses_workspace_state_in_events(deps: OrchestratorDeps) -> None:
    canary = "PRIVATE-CANARY-991"
    target = f"target-{canary}"
    span = _ingest(deps)
    deps.workspace.freeze_inventory(
        (_inventory(span).model_copy(update={"target_id": target}),), _key("freeze")
    )
    deps.workspace.upsert_node(_goal(span).model_copy(update={"id": target}), _key("goal"))
    deps.workspace.quarantine_item(target, "Needs revision", _key("quarantine"))

    def turn(_index: int, _messages: list[ModelMessage], _info: AgentInfo) -> Calls:
        return [
            (
                "blocked",
                {
                    "reason": canary,
                    "summary": canary,
                    "quarantined_ids": [canary],
                    "missing_targets": [canary],
                },
            )
        ]

    events: list[JobEvent] = []
    deps.event_sink = events.append
    deps.override_models = {"orchestrator": _orchestrator_model(turn)}
    outcome = await run_orchestrator("Review the draft", deps)
    assert isinstance(outcome, Blocked) and outcome.reason == outcome.summary == canary
    assert outcome.quarantined_ids == outcome.missing_targets == (target,)
    assert all(canary not in event.model_dump_json() for event in events)
    assert events[-1].payload["outcome"] == {
        "kind": "blocked",
        "verification_id": None,
        "workspace_revision": deps.workspace.digest().workspace_revision,
        "blocked_code": "model_blocked",
        "quarantined_count": 1,
        "missing_target_count": 1,
    }


@pytest.mark.asyncio
async def test_finish_exposure_tracks_live_workspace_revision(deps: OrchestratorDeps) -> None:
    span = _seed_goal(deps)
    exposed: list[set[str]] = []
    mutation = _goal(span).model_copy(update={"title": "Count several equal groups"})

    def turn(index: int, _messages: list[ModelMessage], info: AgentInfo) -> Calls:
        exposed.append({tool.name for tool in info.output_tools})
        if index in (0, 2):
            return [("verify_and_stage_bundle", {})]
        if index == 1:
            return [("upsert_node", {"node": mutation.model_dump(mode="json")})]
        assert index == 3
        return [("finish", _finish(deps))]

    deps.override_models = {"orchestrator": _orchestrator_model(turn)}
    outcome = await run_orchestrator("Prepare the course", deps)
    assert isinstance(outcome, Finish)
    assert exposed == [{"blocked"}, {"blocked", "finish"}, {"blocked"}, {"blocked", "finish"}]


@pytest.mark.parametrize("bad_field", ["verification_id", "workspace_revision"])
@pytest.mark.asyncio
async def test_finish_validator_retries_invalid_output(
    deps: OrchestratorDeps,
    bad_field: str,
) -> None:
    _seed_goal(deps)

    def turn(index: int, messages: list[ModelMessage], info: AgentInfo) -> Calls:
        if index == 0:
            return [("verify_and_stage_bundle", {})]
        assert "finish" in {tool.name for tool in info.output_tools}
        answer = _finish(deps)
        if index == 1:
            answer[bad_field] = "incorrect-report" if bad_field == "verification_id" else 0
        else:
            assert index == 2
            retry = _tool_result(messages, "finish")
            assert retry.outcome == "retried"
            assert "staged verification must pass" in retry.model_response_str()
        return [("finish", answer)]

    deps.override_models = {"orchestrator": _orchestrator_model(turn)}
    assert isinstance(await run_orchestrator("Prepare the course", deps), Finish)


@pytest.mark.asyncio
async def test_finish_requires_latest_persistent_verification_at_same_revision(
    deps: OrchestratorDeps,
) -> None:
    _seed_goal(deps)
    older_report = None

    def turn(index: int, messages: list[ModelMessage], info: AgentInfo) -> Calls:
        nonlocal older_report
        exposed = {tool.name for tool in info.output_tools}
        if index == 0:
            return [("verify_and_stage_bundle", {})]
        if index == 1:
            assert "finish" in exposed
            older_report = deps.latest_report
            deps.release_revision = "release-2"
            return [("verify_and_stage_bundle", {})]
        if index == 2:
            assert "finish" in exposed
            latest = deps.latest_report
            assert older_report is not None and latest is not None
            assert latest.workspace_revision == older_report.workspace_revision
            assert latest.verification_id != older_report.verification_id
            assert deps.workspace.digest().latest_verification_id == latest.verification_id
            deps.latest_report = older_report
            return [("finish", _finish(deps))]
        if index == 3:
            assert _tool_result(messages, "finish").outcome == "retried"
            assert "finish" not in exposed
            return [("verify_and_stage_bundle", {})]
        assert index == 4
        assert "finish" in exposed
        return [("finish", _finish(deps))]

    deps.override_models = {"orchestrator": _orchestrator_model(turn)}
    outcome = await run_orchestrator("Prepare the course", deps)
    assert isinstance(outcome, Finish)
    assert outcome.verification_id == deps.workspace.digest().latest_verification_id


def _exercise_node(span: SourceSpan) -> DraftNode:
    return DraftNode(
        id="practice",
        kind="exercise",
        title="Count a set of equal groups",
        state="ready",
        source_span_ids=(span.span_id,),
    )


def _course_nodes(span: SourceSpan) -> Calls:
    task = _exercise_node(span)
    edge = DraftEdge(src=task.id, relation="targets", dst="goal")
    return [
        ("upsert_node", {"node": _goal(span).model_dump(mode="json")}),
        ("upsert_node", {"node": task.model_dump(mode="json")}),
        ("upsert_edge", {"edge": edge.model_dump(mode="json")}),
    ]


def _exercise_template() -> ExerciseTemplate:
    return ExerciseTemplate(
        prompt_template="There are {groups} boxes with {objects} objects each. How many objects?",
        variables={"groups": 3, "objects": 4},
        rule_kind="numeric_tolerance",
        answer_expressions={"expected": "groups * objects"},
    )


def _course_content(span: SourceSpan, rendered: RenderedExercise) -> Calls:
    material = DraftMaterial(
        id="practice-prompt",
        node_id="practice",
        kind="prompt",
        text=rendered.prompt,
        source_ref=span.relative_path,
        max_help=0,
        source_span_ids=(span.span_id,),
        state="ready",
    )
    check = DraftCheck(
        step_id="practice",
        target_id="goal",
        task_id="practice",
        rule_kind=rendered.rule_kind,
        rule_payload=rendered.rule_payload,
        source_span_ids=(span.span_id,),
        state="ready",
    )
    return [
        ("upsert_material", {"material": material.model_dump(mode="json")}),
        ("upsert_check", {"check": check.model_dump(mode="json")}),
        ("upsert_node", {"node": _exercise_node(span).model_dump(mode="json")}),
    ]


@pytest.mark.asyncio
async def test_offline_course_loop_stages_repairs_and_publishes(
    deps: OrchestratorDeps,
    tmp_path: Path,
) -> None:
    events: list[JobEvent] = []
    deps.event_sink = events.append

    def turn(index: int, messages: list[ModelMessage], _info: AgentInfo) -> Calls:
        if index == 0:
            return [("ingest_sources", {"base_revision": 0})]
        span = _span(deps)
        if index == 1:
            item = _inventory(span, exercises=1)
            return [("freeze_inventory", {"items": [item.model_dump(mode="json")]})]
        if index == 2:
            return _course_nodes(span)
        if index in (3, 6):
            return [("verify_and_stage_bundle", {})]
        if index == 4:
            assert deps.latest_report is not None and not deps.latest_report.passed
            return [
                (
                    "propose_exercise",
                    {"task": "Draft the exercise", "source_span_ids": [span.span_id]},
                )
            ]
        if index == 5:
            proposal = _tool_result(messages, "propose_exercise").model_response_object()
            return _course_content(
                span, RenderedExercise.model_validate_json(json.dumps(proposal["rendered"]))
            )
        assert index == 7
        return [("finish", {**_finish(deps), "summary": "PRIVATE-CANARY-991"})]

    assert deps.source_dir is not None
    source = deps.sources.load(deps.source_dir)
    exercise = ExerciseProposal(
        step_id="practice",
        template=_exercise_template(),
        source_span_ids=(source.spans[-1].span_id,),
    )
    deps.override_models = {
        "orchestrator": _orchestrator_model(turn),
        "exercise": _proposal_model(exercise),
    }
    outcome = await run_orchestrator("Prepare a mini-course", deps)
    assert isinstance(outcome, Finish)
    assert deps.latest_report is not None
    destination = tmp_path / "published"
    release = deps.compiler.publish_staged(deps.latest_report, release_dir=destination)
    assert release.verification_id == outcome.verification_id
    course = BundleManifest(destination).course
    reader = SqliteCourseMaterialReader(destination)
    material = reader.material(course, PracticeContext(ref="practice"))
    assert isinstance(material, tuple)
    assert [item.id for item in material] == ["practice-prompt"]
    grader = SqliteCheckGrader(destination)
    assert grader.check(course, "practice", "12").verdict == EvidenceVerdict.VERIFIED_CORRECT
    assert grader.check(course, "practice", "7").verdict == EvidenceVerdict.VERIFIED_ERROR
    assert [event.seq for event in events] == list(range(1, len(events) + 1))
    assert events[0].event_type == "run_started" and events[-1].event_type == "run_completed"
    calls = {event.payload["tool_call_id"] for event in events if event.event_type == "tool_call"}
    results = {
        event.payload["tool_call_id"] for event in events if event.event_type == "tool_result"
    }
    assert calls == results
    assert any(
        event.event_type == "tool_result" and event.payload["tool_name"] == "finish"
        for event in events
    )
    assert outcome.summary == "PRIVATE-CANARY-991"
    assert all(outcome.summary not in event.model_dump_json() for event in events)
    assert deps.workspace.digest().budget.requests_by_role == {"exercise": 1, "orchestrator": 8}


def test_compact_history_retains_exact_pairing() -> None:
    call = ToolCallPart("read", {}, "pair")
    returned = ToolReturnPart("read", {"text": "x" * 500}, "pair")
    messages: list[ModelMessage] = [
        ModelResponse(parts=[call]),
        ModelRequest(parts=[returned]),
        ModelResponse(parts=[ToolCallPart("read", {}, "recent")]),
        ModelRequest(parts=[ToolReturnPart("read", "x" * 500, "recent")]),
    ]
    compacted = compact_history(messages, keep_recent=2)
    assert len(compacted) == len(messages)
    assert compacted[0] is messages[0] and compacted[2:] == messages[2:]
    old_message = compacted[1]
    assert isinstance(old_message, ModelRequest)
    old = old_message.parts[0]
    assert isinstance(old, ToolReturnPart)
    assert old.tool_name == call.tool_name and old.tool_call_id == call.tool_call_id
    assert old.timestamp == returned.timestamp
    assert old.content == "[compacted read return: 511 chars]"
    assert isinstance(returned.content, dict)


@pytest.mark.parametrize("keep_recent", [0, 8])
@pytest.mark.asyncio
async def test_native_history_processor_compacts_old_returns(
    deps: OrchestratorDeps, keep_recent: int
) -> None:
    span = _seed_goal(deps)
    deps.workspace.quarantine_item("goal", "Needs revision", _key("quarantine"))
    deps.history_keep_recent = keep_recent

    def turn(index: int, messages: list[ModelMessage], _info: AgentInfo) -> Calls:
        if index in (0, 1):
            return [("verify_and_stage_bundle", {})]
        if index in (2, 6):
            return [("read_source_span", {"span_id": span.span_id})]
        if index < 7:
            return [("read_digest", {})]
        calls = [
            part.tool_call_id
            for message in messages
            if isinstance(message, ModelResponse)
            for part in message.parts
            if isinstance(part, ToolCallPart)
        ]
        returns = [
            part
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, ToolReturnPart)
        ]
        assert (
            calls
            == [part.tool_call_id for part in returns]
            == [f"call-{i}-0" for i in range(index)]
        )
        assert returns[0].model_response_str().startswith("[compacted verify_and_stage_bundle")
        assert returns[1].model_response_object()["findings"]
        assert returns[2].model_response_str().startswith("[compacted read_source_span")
        assert returns[6].model_response_str().startswith("[compacted") == (keep_recent == 0)
        return [("blocked", _BLOCK)]

    deps.override_models = {"orchestrator": _orchestrator_model(turn)}
    assert isinstance(await run_orchestrator("Read the audit trail", deps), Blocked)


def test_workspace_stall_does_not_quarantine_fresh_targets() -> None:
    watchdog = StallWatchdog(max_stalled_steps=3)
    watchdog.start(1)
    for target in ("a", "b", "c"):
        signal = watchdog.record_step("upsert_node", target, "unchanged", 1)
        assert signal.quarantine_target_id is None
    assert signal.stalled
    assert watchdog.record_step("upsert_node", "a", "unchanged", 1).quarantine_target_id is None
    assert watchdog.record_step("upsert_node", "a", "unchanged", 1).quarantine_target_id == "a"


@pytest.mark.asyncio
async def test_verification_does_not_count_towards_stall(deps: OrchestratorDeps) -> None:
    span = _seed_goal(deps)
    deps.watchdog = StallWatchdog(max_stalled_steps=3)

    def turn(index: int, messages: list[ModelMessage], _info: AgentInfo) -> Calls:
        if index < 3:
            return [("verify_and_stage_bundle", {})]
        if index == 3:
            node = _goal(span).model_copy(update={"id": "fresh"})
            return [("upsert_node", {"node": node.model_dump(mode="json"), "base_revision": 0})]
        result = _tool_result(messages, "upsert_node").model_response_object()
        assert "error" in result and "watchdog" not in result and "quarantined_id" not in result
        return [("blocked", _BLOCK)]

    deps.override_models = {"orchestrator": _orchestrator_model(turn)}
    outcome = await run_orchestrator("Verify and then attempt a draft update", deps)
    assert isinstance(outcome, Blocked) and not outcome.quarantined_ids


@pytest.mark.parametrize(
    ("mode", "reason"),
    [
        ("stall", "workspace_stalled"),
        ("same_write", "workspace_stalled"),
        ("oscillation", "target_oscillation"),
    ],
)
@pytest.mark.asyncio
async def test_write_watchdog_quarantines_deterministically(
    deps: OrchestratorDeps,
    mode: str,
    reason: str,
) -> None:
    span = _ingest(deps)
    deps.watchdog = StallWatchdog(max_stalled_steps=3)
    length = 3

    def turn(index: int, messages: list[ModelMessage], _info: AgentInfo) -> Calls:
        if index < length:
            title = ("A", "B", "A")[index] if mode == "oscillation" else "A"
            node = _goal(span).model_copy(update={"title": title})
            args: ToolArgs = {"node": node.model_dump(mode="json")}
            if mode == "stall":
                args["base_revision"] = 0
            return [("upsert_node", args)]
        result = _tool_result(messages, "upsert_node").model_response_object()
        assert result["quarantined_id"] == "goal"
        assert result["watchdog"] == reason
        return [("blocked", _BLOCK)]

    deps.override_models = {"orchestrator": _orchestrator_model(turn)}
    blocked = await run_orchestrator("Resolve the unstable target", deps)
    assert isinstance(blocked, Blocked) and blocked.quarantined_ids == ("goal",)
    ops = [record for record in deps.workspace.list_ops() if record.op_name == "quarantine_item"]
    assert len(ops) == 1
    expected = sha256(json.dumps(["call-2-0", "watchdog"]).encode()).hexdigest()
    assert ops[0].op_key == f"job:run:{expected}"


def _verdict(approved: bool) -> EditorVerdict:
    return EditorVerdict(
        approved=approved,
        coherence_ok=True,
        signaling_ok=approved,
        segmenting_ok=True,
        personalization_ok=True,
        concept_before_jargon_ok=True,
        revision_requests=() if approved else ("Name the first action.",),
        summary="Approved." if approved else "The first action needs a signal.",
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("coherence_ok", False),
        ("signaling_ok", False),
        ("segmenting_ok", False),
        ("personalization_ok", False),
        ("concept_before_jargon_ok", False),
        ("revision_requests", ("Revise this draft.",)),
    ],
)
def test_editor_verdict_rejects_contradictory_approval(field: str, value: object) -> None:
    with pytest.raises(ValidationError, match="Approval requires all criteria to pass"):
        EditorVerdict.model_validate({**_verdict(True).model_dump(), field: value})


def _brief(span: SourceSpan) -> ConceptionBrief:
    return ConceptionBrief(
        node_id="goal",
        core_concept="Count groups by adding them",
        jargon_order=("sum",),
        segments=("Count one group", "Add the group sizes"),
        source_span_ids=(span.span_id,),
    )


def _specialist_context_for_test(deps: OrchestratorDeps) -> SpecialistContext:
    return SpecialistContext(
        workspace=deps.workspace,
        job_id=deps.job_id,
        run_id=deps.run_id,
        route_factory=deps.route_factory,
        frozen_routes=deps.frozen_routes,
        usage=RunUsage(),
        usage_limits=deps.effective_usage_limits,
        override_models=deps.override_models,
    )


def _isolated_prompt(messages: list[ModelMessage]) -> dict[str, JsonValue]:
    assert len(messages) == 1
    request = messages[0]
    assert isinstance(request, ModelRequest) and len(request.parts) == 1
    part = request.parts[0]
    assert isinstance(part, UserPromptPart) and isinstance(part.content, str)
    return json.loads(part.content)


@pytest.mark.parametrize(
    ("approve_revision", "malformed_requests"),
    [(True, None), (False, None), (True, ()), (True, (" ",))],
)
@pytest.mark.asyncio
async def test_editorial_revisions_are_isolated_and_bounded(
    deps: OrchestratorDeps,
    approve_revision: bool,
    malformed_requests: tuple[str, ...] | None,
) -> None:
    span = _ingest(deps)
    config = default_editorial_config()
    history: list[str] = []

    def author(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompt = _isolated_prompt(messages)
        instructions = info.instructions or ""
        for term in (
            "Coherence",
            "Signaling",
            "Segmenting",
            "Personalization",
            "concept-before-jargon",
        ):
            assert term in instructions
        assert all(ref.text in instructions for ref in config.few_shot_references)
        revision = history.count("author")
        assert prompt["revision_requests"] == (["Name the first action."] if revision else [])
        history.append("author")
        draft = AuthorDraft(
            node_id="goal",
            text=f"Candidate {revision}",
            source_span_ids=(span.span_id,),
            revision_notes="Author-only rationale",
        )
        return ModelResponse(
            parts=[ToolCallPart(info.output_tools[0].name, draft.model_dump_json())]
        )

    def editor(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompt = _isolated_prompt(messages[:1])
        review = history.count("editor")
        assert set(prompt) == {"candidate", "source_spans"}
        assert prompt["candidate"] == f"Candidate {review}"
        assert "Author-only rationale" not in json.dumps(prompt)
        assert "independently" in (info.instructions or "")
        verdict = _verdict(approve_revision and review == 1)
        output_tool = info.output_tools[0].name
        if review == 0 and malformed_requests is not None:
            if len(messages) == 1:
                invalid = verdict.model_dump(mode="json")
                invalid["revision_requests"] = list(malformed_requests)
                return ModelResponse(parts=[ToolCallPart(output_tool, json.dumps(invalid))])
            retry = _tool_result(messages, output_tool)
            assert retry.outcome == "retried"
            assert "non-blank revision request" in retry.model_response_str()
        history.append("editor")
        return ModelResponse(parts=[ToolCallPart(output_tool, verdict.model_dump_json())])

    deps.override_models = {
        "conception": _proposal_model(_brief(span)),
        "author": FunctionModel(author),
        "editor": FunctionModel(editor),
    }
    result = await run_editorial_loop(
        _specialist_context_for_test(deps),
        config,
        "goal",
        "Explain equal groups",
        (span,),
    )
    rounds = 1 if approve_revision else 2
    assert result.rounds_used == rounds
    assert result.approved == approve_revision and result.quarantined != approve_revision
    assert result.final_text == ("Candidate 1" if approve_revision else None)
    assert history == ["author", "editor"] * (rounds + 1)
    assert deps.workspace.digest().budget.requests_by_role == {
        "conception": 1,
        "author": rounds + 1,
        "editor": rounds + 1 + (malformed_requests is not None),
    }


@pytest.mark.parametrize("count", [2, 6])
def test_editorial_config_validates_reference_count(count: int) -> None:
    example = default_editorial_config().few_shot_references[0]
    with pytest.raises(ValidationError, match="few_shot_references"):
        EditorialConfig(few_shot_references=(example,) * count)


@pytest.mark.parametrize("rounds", [0, 3])
def test_editorial_config_validates_revision_limit(rounds: int) -> None:
    refs = default_editorial_config().few_shot_references
    with pytest.raises(ValidationError, match="max_editor_rounds"):
        EditorialConfig(few_shot_references=refs, max_editor_rounds=rounds)


@pytest.mark.asyncio
async def test_editorial_budget_exhaustion_persists_quarantine(deps: OrchestratorDeps) -> None:
    span = _seed_goal(deps)
    deps.usage_limits = UsageLimits(request_limit=3)

    def turn(index: int, _messages: list[ModelMessage], _info: AgentInfo) -> Calls:
        assert index == 0
        return [
            (
                "develop_explanation",
                {
                    "node_id": "goal",
                    "task": "Explain equal groups",
                    "source_span_ids": [span.span_id],
                },
            )
        ]

    deps.override_models = {
        "orchestrator": _orchestrator_model(turn),
        "conception": _proposal_model(_brief(span)),
        "author": _proposal_model(
            AuthorDraft(
                node_id="goal",
                text="Candidate",
                source_span_ids=(span.span_id,),
            )
        ),
        "editor": _proposal_model(_verdict(True)),
    }
    outcome = await run_orchestrator("Explain the goal", deps)
    assert isinstance(outcome, Blocked)
    assert outcome.reason == "usage_limit_exceeded"
    assert outcome.quarantined_ids == outcome.missing_targets == ("goal",)
    assert deps.workspace.digest().budget.requests_by_role == {
        "orchestrator": 1,
        "conception": 1,
        "author": 1,
    }


@pytest.mark.parametrize("clear_quarantine", [False, True])
@pytest.mark.asyncio
async def test_repeated_editorial_call_stops_before_specialists(
    deps: OrchestratorDeps, clear_quarantine: bool
) -> None:
    span = _seed_goal(deps)
    args: ToolArgs = {
        "node_id": "goal",
        "task": "Explain equal groups",
        "source_span_ids": [span.span_id],
    }

    def turn(index: int, messages: list[ModelMessage], _info: AgentInfo) -> Calls:
        if index == 0:
            return [("develop_explanation", args)]
        if index == 1:
            assert deps.workspace.digest().quarantined_ids == ("goal",)
            result = _tool_result(messages, "develop_explanation")
            assert result.outcome == "success"
            content = json.loads(result.model_response_str())
            assert content["quarantined"] and content["rounds_used"] == 2
            if clear_quarantine:
                deps.workspace.clear_quarantine("goal", _key("clear"))
            return [("develop_explanation", args)]
        assert index == 2
        retry = _tool_result(messages, "develop_explanation")
        assert retry.outcome == "retried"
        assert ("exhausted its editorial budget" if clear_quarantine else "quarantined") in (
            retry.model_response_str()
        )
        return [("blocked", _BLOCK)]

    deps.override_models = {
        "orchestrator": _orchestrator_model(turn),
        "conception": _proposal_model(_brief(span)),
        "author": _proposal_model(
            AuthorDraft(node_id="goal", text="Candidate", source_span_ids=(span.span_id,))
        ),
        "editor": _proposal_model(_verdict(False)),
    }
    outcome = await run_orchestrator("Explain the goal", deps)
    assert isinstance(outcome, Blocked) and outcome.reason == "offline_test"
    assert deps.workspace.digest().budget.requests_by_role == {
        "orchestrator": 3,
        "conception": 1,
        "author": 3,
        "editor": 3,
    }


def _seed_public_exercise(deps: OrchestratorDeps) -> SourceSpan:
    span = _seed_goal(deps)
    deps.workspace.upsert_node(
        DraftNode(
            id="practice",
            title="Count the groups",
            kind="exercise",
            source_span_ids=(span.span_id,),
        ),
        _key("exercise"),
    )
    deps.workspace.upsert_material(
        DraftMaterial(
            id="practice-prompt",
            node_id="practice",
            kind="prompt",
            text="Count equal groups.",
            source_ref=span.relative_path,
            max_help=0,
            source_span_ids=(span.span_id,),
        ),
        _key("prompt"),
    )
    deps.workspace.upsert_check(
        DraftCheck(
            step_id="practice",
            target_id="goal",
            task_id="practice",
            rule_kind="exact_choice",
            rule_payload={"expected": "private-fixture-answer"},
            source_span_ids=(span.span_id,),
        ),
        _key("private-check"),
    )
    return span


@pytest.mark.parametrize(
    ("tool", "role"),
    [
        ("propose_prerequisites", "prereq"),
        ("propose_quiz", "quiz"),
        ("propose_exercise", "exercise"),
        ("propose_faq", "faq"),
        ("review_exercise", "critic"),
        ("develop_explanation", "conception"),
    ],
)
@pytest.mark.asyncio
async def test_specialist_retry_exhaustion_returns_tool_retry(
    deps: OrchestratorDeps, tool: str, role: AgentRole
) -> None:
    span = _seed_public_exercise(deps)
    args: ToolArgs = {"task": "Draft material", "source_span_ids": [span.span_id]}
    if tool == "review_exercise":
        args = {"node_id": "practice"}
    elif tool == "develop_explanation":
        args["node_id"] = "goal"

    def turn(index: int, messages: list[ModelMessage], _info: AgentInfo) -> Calls:
        if index == 0:
            return [(tool, args)]
        retry = _tool_result(messages, tool)
        assert retry.outcome == "retried"
        assert "specialist failed to produce a valid result" in retry.model_response_str()
        return [("blocked", _BLOCK)]

    def invalid(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {})])

    deps.override_models = {
        "orchestrator": _orchestrator_model(turn),
        role: FunctionModel(invalid),
    }
    outcome = await run_orchestrator("Draft the material", deps)
    assert isinstance(outcome, Blocked) and outcome.reason == "offline_test"
    assert deps.workspace.digest().budget.requests_by_role == {"orchestrator": 2, role: 3}


@pytest.mark.asyncio
async def test_develop_explanation_retries_unknown_node_before_delegating(
    deps: OrchestratorDeps,
) -> None:
    def turn(index: int, messages: list[ModelMessage], _info: AgentInfo) -> Calls:
        if index == 0:
            return [
                (
                    "develop_explanation",
                    {"node_id": "nonexistent-node", "task": "Explain it", "source_span_ids": []},
                )
            ]
        retry = _tool_result(messages, "develop_explanation")
        assert retry.outcome == "retried"
        assert "Choose an existing node to explain" in retry.model_response_str()
        return [("blocked", _BLOCK)]

    deps.override_models = {"orchestrator": _orchestrator_model(turn)}
    outcome = await run_orchestrator("Explain the node", deps)
    assert isinstance(outcome, Blocked) and not outcome.quarantined_ids
    assert deps.workspace.digest().budget.requests_by_role == {"orchestrator": 2}
    assert not any(record.op_name == "quarantine_item" for record in deps.workspace.list_ops())


@pytest.mark.asyncio
async def test_specialists_share_budget_and_record_per_role(deps: OrchestratorDeps) -> None:
    span = _seed_public_exercise(deps)
    args: ToolArgs = {"task": "Draft a proposal", "source_span_ids": [span.span_id]}
    deps.usage_limits = UsageLimits(request_limit=7)
    proposals: Calls = [
        ("propose_prerequisites", args),
        ("propose_quiz", args),
        ("propose_exercise", args),
        ("propose_faq", args),
        ("review_exercise", {"node_id": "practice"}),
    ]

    def turn(index: int, _messages: list[ModelMessage], _info: AgentInfo) -> Calls:
        assert index == 0
        return [*proposals, ("propose_faq", args)]

    def critic(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        payload = _isolated_prompt(messages)
        assert set(payload) == {"title", "prompt", "hints", "source_spans"}
        assert payload["prompt"] == "Count equal groups."
        assert "private-fixture-answer" not in json.dumps(payload)
        verdict = CriticVerdict(passed=True, spoiler_detected=False)
        return ModelResponse(
            parts=[ToolCallPart(info.output_tools[0].name, verdict.model_dump_json())]
        )

    deps.override_models = {
        "orchestrator": _orchestrator_model(turn),
        "prereq": _proposal_model(
            PrereqProposal(edges=(), rationale="Independent introductory goal.")
        ),
        "quiz": _proposal_model(
            QuizProposal(
                step_id="practice",
                prompt="Explain your method.",
                rule_kind="open",
                rule_payload={},
                source_span_ids=(span.span_id,),
            )
        ),
        "exercise": _proposal_model(
            ExerciseProposal(
                step_id="practice",
                template=_exercise_template(),
                source_span_ids=(span.span_id,),
            )
        ),
        "faq": _proposal_model(
            FaqProposal(
                entries=(
                    FaqEntry(
                        question="What should I add?",
                        answer="Add each group's size.",
                        node_id="goal",
                        source_span_ids=(span.span_id,),
                    ),
                )
            )
        ),
        "critic": FunctionModel(critic),
    }
    outcome = await run_orchestrator("Use each specialist", deps)
    assert isinstance(outcome, Blocked) and outcome.reason == "usage_limit_exceeded"
    budget = deps.workspace.digest().budget
    assert budget.total_requests == 7 and budget.total_estimated_usd == 0.0
    assert budget.requests_by_role == {
        "orchestrator": 1,
        "prereq": 1,
        "quiz": 1,
        "exercise": 1,
        "faq": 2,
        "critic": 1,
    }


@pytest.mark.parametrize("request_limit", [0, 2])
@pytest.mark.asyncio
async def test_frozen_request_limit_stops_orchestrator_and_specialists(
    deps: OrchestratorDeps, request_limit: int
) -> None:
    span = _seed_goal(deps)
    deps.frozen_routes = deps.route_factory.freeze(
        ModelProfile(
            name="limited", routes=dict(deps.frozen_routes.routes), request_limit=request_limit
        )
    )
    calls: list[str] = []

    def turn(index: int, _messages: list[ModelMessage], _info: AgentInfo) -> Calls:
        assert index == 0
        calls.append("orchestrator")
        return [
            (
                "propose_prerequisites",
                {"task": "Find prerequisites", "source_span_ids": [span.span_id]},
            )
        ]

    def invalid(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append("prereq")
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {})])

    deps.override_models = {
        "orchestrator": _orchestrator_model(turn),
        "prereq": FunctionModel(invalid),
    }
    outcome = await run_orchestrator("Prepare the course", deps)
    assert isinstance(outcome, Blocked) and outcome.reason == "usage_limit_exceeded"
    assert calls == (["orchestrator", "prereq"] if request_limit else [])
    assert deps.workspace.digest().budget.total_requests == request_limit


@pytest.mark.asyncio
async def test_exercise_renderer_retries_invalid_template(deps: OrchestratorDeps) -> None:
    span = _ingest(deps)
    template = _exercise_template()

    def exercise(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            selected = template.model_copy(update={"answer_expressions": {"expected": "missing"}})
        else:
            retry = _tool_result(messages, info.output_tools[0].name)
            assert "Invalid exercise template" in retry.model_response_str()
            selected = template
        proposal = ExerciseProposal(
            step_id="practice",
            template=selected,
            source_span_ids=(span.span_id,),
        )
        return ModelResponse(
            parts=[ToolCallPart(info.output_tools[0].name, proposal.model_dump_json())]
        )

    def turn(index: int, messages: list[ModelMessage], _info: AgentInfo) -> Calls:
        if index == 0:
            return [("propose_exercise", {"task": "Practice", "source_span_ids": [span.span_id]})]
        proposal = _tool_result(messages, "propose_exercise").model_response_object()
        assert proposal["rendered"]["rule_payload"]["expected"] == 12
        return [("blocked", _BLOCK)]

    deps.override_models = {
        "orchestrator": _orchestrator_model(turn),
        "exercise": FunctionModel(exercise),
    }
    assert isinstance(await run_orchestrator("Practice", deps), Blocked)
    assert deps.workspace.digest().budget.requests_by_role == {"orchestrator": 2, "exercise": 2}


@pytest.mark.asyncio
async def test_fresh_run_can_restage_an_existing_verification(
    deps: OrchestratorDeps,
    tmp_path: Path,
) -> None:
    _seed_goal(deps)

    def turn(index: int, _messages: list[ModelMessage], info: AgentInfo) -> Calls:
        if index == 0:
            assert "finish" not in {tool.name for tool in info.output_tools}
            return [("verify_and_stage_bundle", {})]
        assert index == 1
        return [("finish", _finish(deps))]

    deps.override_models = {"orchestrator": _orchestrator_model(turn)}
    first = await run_orchestrator("Stage the course", deps)
    assert isinstance(first, Finish)
    assert deps.latest_report is not None and deps.latest_report.staged_dir is not None
    first_stage = Path(deps.latest_report.staged_dir)

    deps.latest_report = None
    deps.run_id = "second-run"
    deps.stage_root = tmp_path / "other-stage"
    deps.override_models = {"orchestrator": _orchestrator_model(turn)}
    second = await run_orchestrator("Restage the course", deps)
    assert second == first
    assert deps.latest_report is not None and deps.latest_report.staged_dir is not None
    assert Path(deps.latest_report.staged_dir).parent == deps.stage_root
    assert first_stage.is_dir()


@pytest.mark.asyncio
async def test_override_usage_limits_never_widens_frozen_profile_caps(
    deps: OrchestratorDeps,
) -> None:
    _seed_goal(deps)
    deps.frozen_routes = deps.route_factory.freeze(
        ModelProfile(
            name="strict",
            routes=dict(deps.frozen_routes.routes),
            request_limit=0,
            total_tokens_limit=10,
        )
    )
    deps.usage_limits = UsageLimits(tool_calls_limit=1)
    effective = deps.effective_usage_limits
    assert effective.request_limit == 0
    assert effective.total_tokens_limit == 10
    assert effective.tool_calls_limit == 1

    calls = 0

    def turn(_index: int, _messages: list[ModelMessage], _info: AgentInfo) -> Calls:
        nonlocal calls
        calls += 1
        return [("blocked", _BLOCK)]

    deps.override_models = {"orchestrator": _orchestrator_model(turn)}
    outcome = await run_orchestrator("Should stop immediately", deps)
    assert isinstance(outcome, Blocked) and outcome.reason == "usage_limit_exceeded"
    assert calls == 0


@pytest.mark.asyncio
async def test_editorial_failure_on_final_revision_persists_quarantine(
    deps: OrchestratorDeps,
) -> None:
    span = _seed_goal(deps)
    deps.editorial_config = deps.editorial_config.model_copy(update={"max_editor_rounds": 1})

    def conception(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        brief = ConceptionBrief(
            node_id="goal",
            core_concept="Multiply",
            jargon_order=("factor",),
            segments=("intro",),
            source_span_ids=(span.span_id,),
        )
        return ModelResponse(
            parts=[ToolCallPart(info.output_tools[0].name, brief.model_dump_json())]
        )

    def author(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        draft = AuthorDraft(node_id="goal", text="Draft text.", source_span_ids=(span.span_id,))
        return ModelResponse(
            parts=[ToolCallPart(info.output_tools[0].name, draft.model_dump_json())]
        )

    editor_calls = 0

    def editor(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal editor_calls
        editor_calls += 1
        if editor_calls == 1:
            reject = EditorVerdict(
                approved=False,
                coherence_ok=False,
                signaling_ok=True,
                segmenting_ok=True,
                personalization_ok=True,
                concept_before_jargon_ok=True,
                revision_requests=("Tighten focus.",),
                summary="Needs revision",
            )
            return ModelResponse(
                parts=[ToolCallPart(info.output_tools[0].name, reject.model_dump_json())]
            )
        # Always malformed on the final revision so specialist retries exhaust.
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, "{}")])

    def turn(index: int, _messages: list[ModelMessage], _info: AgentInfo) -> Calls:
        if index == 0:
            return [
                (
                    "develop_explanation",
                    {"node_id": "goal", "task": "Explain", "source_span_ids": [span.span_id]},
                )
            ]
        return [("blocked", _BLOCK)]

    deps.override_models = {
        "orchestrator": _orchestrator_model(turn),
        "conception": FunctionModel(conception),
        "author": FunctionModel(author),
        "editor": FunctionModel(editor),
    }
    outcome = await run_orchestrator("Explain goal", deps)
    assert isinstance(outcome, Blocked)
    assert "goal" in deps.workspace.digest().quarantined_ids


@pytest.mark.asyncio
async def test_model_cannot_spoof_runtime_blocked_code(deps: OrchestratorDeps) -> None:
    _seed_goal(deps)
    events: list[JobEvent] = []
    deps.event_sink = events.append

    def turn(_index: int, _messages: list[ModelMessage], _info: AgentInfo) -> Calls:
        return [
            (
                "blocked",
                {
                    "reason": "usage_limit_exceeded",
                    "quarantined_ids": [],
                    "missing_targets": [],
                    "summary": "Model spoofed runtime limit reason.",
                },
            )
        ]

    deps.override_models = {"orchestrator": _orchestrator_model(turn)}
    outcome = await run_orchestrator("Spoof limit", deps)
    assert isinstance(outcome, Blocked)
    assert deps.last_blocked_code == "model_blocked"
    completed = [event for event in events if event.event_type == "run_completed"]
    assert len(completed) == 1
    projected = completed[0].payload["outcome"]
    assert isinstance(projected, dict)
    assert projected["blocked_code"] == "model_blocked"
