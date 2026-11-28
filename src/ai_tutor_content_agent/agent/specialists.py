"""Run isolated specialists and the editorial revision loop."""

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace

from pydantic import BaseModel
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.models import Model
from pydantic_ai.usage import RunUsage, UsageLimits

from ..bundle.contracts import ExpressionError, RenderedExercise, TemplateRendererPort
from ..sources.contracts import SourceSpan
from ..workspace.contracts import WorkspacePort
from .contracts import (
    AgentRole,
    AuthorDraft,
    ConceptionBrief,
    CriticVerdict,
    EditorialConfig,
    EditorialResult,
    EditorVerdict,
    ExerciseProposal,
    FaqProposal,
    FrozenRouteMap,
    PrereqProposal,
    QuizProposal,
    RenderedExerciseProposal,
)
from .routing import ModelRouteFactory

_SPECIALIST_RETRIES = 2
_RUBRIC = (
    "Coherence: remove details unrelated to the learning goal. "
    "Signaling: cue the important ideas and transitions. "
    "Segmenting: break the explanation into short, ordered steps. "
    "Personalization: address the learner in a conversational voice. "
    "Concept-before-jargon: explain the idea in familiar language before naming it."
)


@dataclass(frozen=True)
class SpecialistContext:
    """Share only routing, usage, and budget bookkeeping across specialist calls."""

    workspace: WorkspacePort
    job_id: str
    run_id: str
    route_factory: ModelRouteFactory
    frozen_routes: FrozenRouteMap
    usage: RunUsage
    usage_limits: UsageLimits
    override_models: Mapping[AgentRole, Model] | None = None
    delegated_usage: RunUsage = field(default_factory=RunUsage)


def record_usage(
    workspace: WorkspacePort, job_id: str, run_id: str, role: AgentRole, route: str, usage: RunUsage
) -> None:
    """Append the usage attributable to a role, including cost when the provider reports it."""
    if usage.requests or usage.input_tokens or usage.output_tokens:
        workspace.record_budget(
            job_id,
            run_id,
            role,
            route,
            usage.input_tokens,
            usage.output_tokens,
            usage.requests,
            float(usage.cost or 0),
        )


async def _run[Output: BaseModel](
    ctx: SpecialistContext,
    role: AgentRole,
    prompt: str,
    instructions: str,
    output_type: type[Output],
) -> Output:
    model, route = ctx.route_factory.resolve(
        role, ctx.frozen_routes, override_models=ctx.override_models
    )
    agent = Agent[None, Output](
        model,
        output_type=output_type,
        instructions=instructions,
        name=role,
        retries=_SPECIALIST_RETRIES,
    )
    return await _run_agent(ctx, role, route, prompt, agent)


async def _run_agent[Output: BaseModel](
    ctx: SpecialistContext,
    role: AgentRole,
    route: str,
    prompt: str,
    agent: Agent[None, Output],
) -> Output:
    before = replace(ctx.usage, details=ctx.usage.details.copy())
    try:
        result = await agent.run(prompt, usage=ctx.usage, usage_limits=ctx.usage_limits)
        return result.output
    finally:
        used = ctx.usage - before
        ctx.delegated_usage.incr(used)
        record_usage(ctx.workspace, ctx.job_id, ctx.run_id, role, route, used)


def _evidence(spans: tuple[SourceSpan, ...]) -> list[dict[str, str]]:
    return [{"span_id": span.span_id, "text": span.text} for span in spans]


def _grounded_prompt(task: str, spans: tuple[SourceSpan, ...]) -> str:
    return json.dumps({"task": task, "source_spans": _evidence(spans)}, ensure_ascii=False)


async def run_prereq_specialist(
    ctx: SpecialistContext, task: str, spans: tuple[SourceSpan, ...]
) -> PrereqProposal:
    """Suggest prerequisite edges from the task and supplied evidence."""
    return await _run(
        ctx,
        "prereq",
        _grounded_prompt(task, spans),
        "Propose source-grounded prerequisite edges. Use requires edges from the dependent node "
        "to its prerequisite. Use existing node IDs and avoid cycles.",
        PrereqProposal,
    )


async def run_quiz_specialist(
    ctx: SpecialistContext, task: str, spans: tuple[SourceSpan, ...]
) -> QuizProposal:
    """Draft a short grounded quiz with a separate grading rule."""
    return await _run(
        ctx,
        "quiz",
        _grounded_prompt(task, spans),
        "Draft a short grounded quiz. Keep the answer out of the prompt and hints. "
        "For exact_choice supply expected and options, and for open supply an empty payload.",
        QuizProposal,
    )


async def run_exercise_specialist(
    ctx: SpecialistContext, task: str, spans: tuple[SourceSpan, ...], renderer: TemplateRendererPort
) -> RenderedExerciseProposal:
    """Draft and validate an exercise template through the deterministic renderer."""
    model, route = ctx.route_factory.resolve(
        "exercise", ctx.frozen_routes, override_models=ctx.override_models
    )
    agent = Agent[None, ExerciseProposal](
        model,
        name="exercise",
        output_type=ExerciseProposal,
        retries=_SPECIALIST_RETRIES,
        instructions=(
            "Draft a grounded exercise using named template variables and restricted arithmetic "
            "expressions. Keep grading answers private. Use different values in parallel examples."
        ),
    )
    rendered: RenderedExercise | None = None

    @agent.output_validator
    def validate_template(_ctx: RunContext[None], proposal: ExerciseProposal) -> ExerciseProposal:
        nonlocal rendered
        try:
            rendered = renderer.render(proposal.template)
        except ExpressionError as error:
            raise ModelRetry(f"Invalid exercise template: {error}") from error
        return proposal

    proposal = await _run_agent(ctx, "exercise", route, _grounded_prompt(task, spans), agent)
    assert rendered is not None
    return RenderedExerciseProposal(
        step_id=proposal.step_id,
        rendered=rendered,
        hints=proposal.hints,
        parallel_example=proposal.parallel_example,
        source_span_ids=proposal.source_span_ids,
    )


async def run_faq_specialist(
    ctx: SpecialistContext, task: str, spans: tuple[SourceSpan, ...]
) -> FaqProposal:
    """Draft learner questions and answers from the supplied evidence."""
    return await _run(
        ctx,
        "faq",
        _grounded_prompt(task, spans),
        "Write concise answers to likely learner questions. Ground each in the supplied spans.",
        FaqProposal,
    )


async def run_critic_specialist(
    ctx: SpecialistContext,
    *,
    title: str,
    prompt: str,
    hints: tuple[str, ...],
    spans: tuple[SourceSpan, ...],
) -> CriticVerdict:
    """Review a public exercise for clues that give away the solution."""
    public = json.dumps(
        {"title": title, "prompt": prompt, "hints": hints, "source_spans": _evidence(spans)},
        ensure_ascii=False,
    )
    return await _run(
        ctx,
        "critic",
        public,
        "Approach the public text as a blind solver. Flag wording or hints that reveal the "
        "answer or remove the intended reasoning, and report the specific leak.",
        CriticVerdict,
    )


def _author_instructions(config: EditorialConfig) -> str:
    references = "\n\n".join(
        f"{ref.title}\nConcept: {ref.concept}\nExample: {ref.text}"
        for ref in config.few_shot_references
    )
    return f"Write using Mayer's principles and concept-before-jargon. {_RUBRIC}\n\n{references}"


async def _draft_and_review(
    ctx: SpecialistContext,
    config: EditorialConfig,
    brief: ConceptionBrief,
    spans: tuple[SourceSpan, ...],
    previous: AuthorDraft | None,
    verdict: EditorVerdict | None,
) -> tuple[AuthorDraft, EditorVerdict]:
    evidence = _evidence(spans)
    draft = await _run(
        ctx,
        "author",
        json.dumps(
            {
                "brief": brief.model_dump(mode="json"),
                "source_spans": evidence,
                "prior_candidate": previous.text if previous else None,
                "revision_requests": verdict.revision_requests if verdict else (),
            },
            ensure_ascii=False,
        ),
        _author_instructions(config),
        AuthorDraft,
    )
    verdict = await _run(
        ctx,
        "editor",
        json.dumps({"candidate": draft.text, "source_spans": evidence}, ensure_ascii=False),
        f"Review the candidate independently against its evidence and Mayer's rubric. {_RUBRIC} "
        "Approve only if all criteria pass, otherwise request specific revisions.",
        EditorVerdict,
    )
    return draft, verdict


async def run_editorial_loop(
    ctx: SpecialistContext,
    config: EditorialConfig,
    node_id: str,
    task: str,
    spans: tuple[SourceSpan, ...],
    *,
    on_revision: Callable[[], None] | None = None,
) -> EditorialResult:
    """Plan, draft, and independently review with up to the configured author revisions."""
    draft: AuthorDraft | None = None
    rounds_used = 0
    verdict: EditorVerdict | None = None
    try:
        brief = await _run(
            ctx,
            "conception",
            _grounded_prompt(f"Node {node_id}: {task}", spans),
            "Plan the core concept and short learning segments. Sequence terminology after "
            "the ideas it describes, and cite the evidence spans.",
            ConceptionBrief,
        )
        for rounds_used in range(config.max_editor_rounds + 1):
            if rounds_used and on_revision is not None:
                on_revision()
            draft, verdict = await _draft_and_review(ctx, config, brief, spans, draft, verdict)
            if verdict.approved:
                return EditorialResult(
                    node_id=node_id,
                    approved=True,
                    rounds_used=rounds_used,
                    final_text=draft.text,
                    last_verdict=verdict,
                    quarantined=False,
                )
    except UsageLimitExceeded:
        pass
    if verdict is None:
        verdict = EditorVerdict(
            approved=False,
            coherence_ok=False,
            signaling_ok=False,
            segmenting_ok=False,
            personalization_ok=False,
            concept_before_jargon_ok=False,
            revision_requests=("Obtain an editor review when model usage is available.",),
            summary="The editor did not complete a review within the shared usage budget.",
        )
    return EditorialResult(
        node_id=node_id,
        approved=False,
        rounds_used=rounds_used,
        final_text=None,
        last_verdict=verdict,
        quarantined=True,
    )
