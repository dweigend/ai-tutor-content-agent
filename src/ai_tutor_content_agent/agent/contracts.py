"""Model-independent agent, job, and event contracts."""

from collections.abc import Mapping
from datetime import datetime
from typing import Literal, Protocol

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

from ..bundle.contracts import ExerciseTemplate, PublishedRelease, RenderedExercise
from ..workspace.contracts import DraftEdge, JsonValue

type AgentRole = Literal[
    "orchestrator", "prereq", "quiz", "exercise", "faq", "conception", "author", "editor", "critic"
]
type JobStatus = Literal["queued", "running", "completed", "blocked", "failed", "cancelled"]


class _AgentModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)


class ModelProfile(_AgentModel):
    """Configure per-role routes, fallback policy, and shared run limits."""

    name: str
    routes: dict[AgentRole, str]
    fallback_routes: dict[AgentRole, str] = Field(default_factory=dict)
    allow_paid_fallback: bool = False
    request_limit: int = Field(default=50, ge=0)
    tool_calls_limit: int | None = Field(default=None, ge=0)
    total_tokens_limit: int | None = Field(default=None, ge=0)


class FrozenRouteMap(_AgentModel):
    """Hold a read-only snapshot of the job's model routes and usage limits."""

    profile_name: str
    routes: Mapping[AgentRole, str]
    fallback_routes: Mapping[AgentRole, str]
    allow_paid_fallback: bool
    request_limit: int = Field(default=50, ge=0)
    tool_calls_limit: int | None = Field(default=None, ge=0)
    total_tokens_limit: int | None = Field(default=None, ge=0)

    @field_validator("routes", "fallback_routes")
    @classmethod
    def _freeze_routes(cls, routes: Mapping[AgentRole, str]) -> Mapping[AgentRole, str]:
        # The dict view exposes a read-only proxy over a new, job-owned copy.
        return dict(routes).keys().mapping

    @field_serializer("routes", "fallback_routes")
    def _serialize_routes(self, routes: Mapping[AgentRole, str]) -> dict[AgentRole, str]:
        return dict(routes)


class FewShotReference(_AgentModel):
    """Show how to explain a concept in learner-facing prose."""

    title: str
    concept: str
    text: str


class EditorialConfig(_AgentModel):
    """Set examples and cap author revisions after the initial editor review."""

    few_shot_references: tuple[FewShotReference, ...] = Field(min_length=3, max_length=5)
    max_editor_rounds: int = Field(default=2, ge=1, le=2)


def default_editorial_config() -> EditorialConfig:
    """Provide short examples of focused, sequenced, conversational explanations."""
    return EditorialConfig(
        few_shot_references=(
            FewShotReference(
                title="Sort the cards",
                concept="Group items by a shared feature",
                text=(
                    "First, pick one feature to look for, such as color. Put cards with the "
                    "same color together. You just sorted the cards by color."
                ),
            ),
            FewShotReference(
                title="Compare two walks",
                concept="Keep one condition the same to compare the rest",
                text=(
                    "Imagine you time two walks to the same shop. Start from the same corner "
                    "each time, so the routes are the main difference. A condition you keep "
                    "the same is called a control."
                ),
            ),
            FewShotReference(
                title="Describe the repeating tiles",
                concept="Find the shortest piece that repeats",
                text=(
                    "Look at a row that goes blue, green, blue, green. Find the shortest piece "
                    "you can copy to make that row. Here it is blue, green. That piece is the "
                    "repeating unit."
                ),
            ),
        )
    )


class Finish(_AgentModel):
    """Identify a staged verification that passed for the current revision."""

    verification_id: str
    workspace_revision: int
    summary: str
    published_dir: str | None = None


class Blocked(_AgentModel):
    """Explain why work cannot currently reach the release gate."""

    reason: str
    quarantined_ids: tuple[str, ...] = ()
    missing_targets: tuple[str, ...] = ()
    summary: str


class PrereqProposal(_AgentModel):
    """Propose prerequisite edges for the draft graph."""

    edges: tuple[DraftEdge, ...]
    rationale: str


class QuizProposal(_AgentModel):
    """Propose a prompt and grading rule for a short check."""

    step_id: str
    prompt: str
    rule_kind: Literal["exact_choice", "open"]
    rule_payload: dict[str, JsonValue]
    hints: tuple[str, ...] = ()
    source_span_ids: tuple[str, ...]


class ExerciseProposal(_AgentModel):
    """Propose an exercise template with public scaffolding and provenance."""

    step_id: str
    template: ExerciseTemplate
    hints: tuple[str, ...] = ()
    parallel_example: str | None = None
    source_span_ids: tuple[str, ...]


class RenderedExerciseProposal(_AgentModel):
    """Return a deterministically rendered prompt and grading rule."""

    step_id: str
    rendered: RenderedExercise
    hints: tuple[str, ...] = ()
    parallel_example: str | None = None
    source_span_ids: tuple[str, ...]


class FaqEntry(_AgentModel):
    """Ground a learner question and answer in the supplied material."""

    question: str
    answer: str
    node_id: str
    source_span_ids: tuple[str, ...]


class FaqProposal(_AgentModel):
    """Collect proposed questions and answers."""

    entries: tuple[FaqEntry, ...]


class ConceptionBrief(_AgentModel):
    """Plan a source-grounded explanation and sequence its terminology."""

    node_id: str
    core_concept: str
    jargon_order: tuple[str, ...]
    segments: tuple[str, ...]
    source_span_ids: tuple[str, ...]


class AuthorDraft(_AgentModel):
    """Supply one candidate for editorial review."""

    node_id: str
    text: str
    source_span_ids: tuple[str, ...]
    revision_notes: str = ""


class EditorVerdict(_AgentModel):
    """Assess the candidate against the editorial rubric."""

    approved: bool
    coherence_ok: bool
    signaling_ok: bool
    segmenting_ok: bool
    personalization_ok: bool
    concept_before_jargon_ok: bool
    revision_requests: tuple[str, ...] = ()
    summary: str

    @model_validator(mode="after")
    def _validate_verdict(self) -> "EditorVerdict":
        """Require approval to agree with the rubric and revision requests."""
        if self.approved:
            if self.revision_requests or not all(
                (
                    self.coherence_ok,
                    self.signaling_ok,
                    self.segmenting_ok,
                    self.personalization_ok,
                    self.concept_before_jargon_ok,
                )
            ):
                raise ValueError("Approval requires all criteria to pass and no revision requests")
        elif not any(req.strip() for req in self.revision_requests):
            raise ValueError("A rejected draft requires at least one non-blank revision request")
        return self


class EditorialResult(_AgentModel):
    """Report approval or quarantine and the number of author revisions attempted."""

    node_id: str
    approved: bool
    rounds_used: int
    final_text: str | None
    last_verdict: EditorVerdict
    quarantined: bool


class CriticVerdict(_AgentModel):
    """Report whether public exercise content gives away a solution."""

    passed: bool
    spoiler_detected: bool
    findings: tuple[str, ...] = ()


class JobEvent(_AgentModel):
    """Carry a sequenced event for one job."""

    seq: int
    job_id: str
    event_type: str
    timestamp: datetime
    payload: dict[str, JsonValue]


class JobRequest(_AgentModel):
    """Specify the inputs and release options for a course job."""

    course_id: str
    source_dir: str
    revision: str
    release_revision: str
    profile: str = "default"
    publish: bool = False


class JobRecord(_AgentModel):
    """Describe the persisted status and outcome of a course job."""

    job_id: str
    request: JobRequest
    status: JobStatus
    created_at: datetime
    updated_at: datetime
    workspace_revision: int = 0
    outcome: Finish | Blocked | None = None
    published_release: PublishedRelease | None = None
    error: str | None = None


class JobServicePort(Protocol):
    """Expose job lifecycle operations to delivery adapters."""

    def list_profiles(self) -> tuple[ModelProfile, ...]:
        """List configured model profiles."""
        ...

    def create_job(self, request: JobRequest) -> JobRecord:
        """Create a course job."""
        ...

    def get_job(self, job_id: str) -> JobRecord:
        """Read a course job."""
        ...

    def cancel_job(self, job_id: str) -> JobRecord:
        """Request cancellation of a course job."""
        ...

    def list_events(self, job_id: str, after_seq: int = 0) -> tuple[JobEvent, ...]:
        """Read events after the supplied sequence number."""
        ...

    def get_bundle(self, job_id: str) -> PublishedRelease | None:
        """Read the published release, if available."""
        ...


class AgentError(Exception):
    """Report an agent operation failure."""


class RouteResolutionError(AgentError):
    """Report an invalid model route or missing provider configuration."""


class PaidFallbackForbiddenError(RouteResolutionError):
    """Report an attempt to fall back to a paid API without permission."""


class CredentialStoreError(AgentError):
    """Report invalid or inaccessible app-owned Codex credentials."""
