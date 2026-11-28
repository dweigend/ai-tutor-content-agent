"""Model-independent agent, job, and event contracts."""

import asyncio
from collections.abc import AsyncIterator, Callable, Generator, Mapping
from contextlib import contextmanager
from datetime import datetime
from threading import Event, Lock
from typing import Annotated, Literal, Protocol

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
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


class ProfileSummary(_AgentModel):
    """Expose the public routes and limits of a configured profile."""

    name: str
    routes: dict[AgentRole, str]
    fallback_routes: dict[AgentRole, str]
    allow_paid_fallback: bool
    request_limit: int
    tool_calls_limit: int | None
    total_tokens_limit: int | None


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


type JobIdentifier = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)
]


class PublicJobRequest(_AgentModel):
    """Describe the course and release options of a job."""

    course_id: JobIdentifier
    revision: JobIdentifier
    release_revision: JobIdentifier
    profile: str = Field(default="default", pattern=r"\S")
    publish: bool = False

    @field_validator("course_id", "release_revision")
    @classmethod
    def _validate_path_component(cls, value: str) -> str:
        if value in {".", ".."} or any(char in value for char in ("/", "\\", "\0")):
            raise ValueError("Identifiers must be single path components")
        return value


class JobRequest(PublicJobRequest):
    """Specify the job options and the private source directory."""

    source_dir: str = Field(pattern=r"\S")


class PublicJobOutcome(_AgentModel):
    """Expose the terminal outcome using workspace state and fixed codes."""

    kind: Literal["finished", "blocked"]
    verification_id: str | None = None
    workspace_revision: int
    blocked_code: Literal["usage_limit_exceeded", "model_behavior", "model_blocked"] | None = None
    quarantined_count: int = 0
    missing_target_count: int = 0


class PublicBundleDescriptor(_AgentModel):
    """Expose release identifiers and checksums for the Contract A files."""

    verification_id: str
    course_id: str
    workspace_revision: int
    revision: str
    release_revision: str
    schema_version: Literal[1] = 1
    public_file: Literal["public.sqlite"] = "public.sqlite"
    public_sha256: str
    private_file: Literal["private.sqlite"] = "private.sqlite"
    private_sha256: str

    @classmethod
    def from_release(cls, release: PublishedRelease) -> "PublicBundleDescriptor":
        """Project the stored release metadata into its public representation."""
        return cls(
            verification_id=release.verification_id,
            workspace_revision=release.workspace_revision,
            **release.manifest.model_dump(),
        )


class BundleIntegrityPort(Protocol):
    """Verify the integrity of an already published release."""

    def verify_published(self, release: PublishedRelease) -> PublicBundleDescriptor:
        """Read and verify the current release files."""
        ...


class JobRecord(_AgentModel):
    """Describe public job status and release metadata."""

    job_id: str
    request: PublicJobRequest
    status: JobStatus
    created_at: datetime
    updated_at: datetime
    workspace_revision: int = 0
    outcome: PublicJobOutcome | None = None
    bundle: PublicBundleDescriptor | None = None
    error: str | None = None


class JobRunResult(_AgentModel):
    """Return the final workspace revision, outcome, and optional release."""

    outcome: PublicJobOutcome
    published_release: PublishedRelease | None = None


class JobCancellation:
    """Coordinate cancellation and atomic filesystem changes across threads."""

    def __init__(self) -> None:
        """Create an active cancellation token."""
        self._event = Event()
        self._lock = Lock()
        self._published = False

    def request(self) -> bool:
        """Set the cancellation signal once, unless publication has committed."""
        with self._lock:
            if self._published or self._event.is_set():
                return False
            self._event.set()
            return True

    def is_set(self) -> bool:
        """Return whether cancellation has been requested."""
        return self._event.is_set()

    def check(self) -> None:
        """Stop work if cancellation has been requested."""
        if self.is_set():
            raise asyncio.CancelledError

    async def run_io[T](self, operation: Callable[[], T]) -> T:
        """Run blocking job work and drain the thread before unwinding cancellation."""
        self.check()

        def execute() -> T:
            self.check()
            return operation()

        task = asyncio.create_task(asyncio.to_thread(execute))
        try:
            result = await asyncio.shield(task)
        except asyncio.CancelledError:
            await asyncio.gather(task, return_exceptions=True)
            raise
        self.check()
        return result

    @contextmanager
    def commit(self, *, publication: bool = False) -> Generator[None]:
        """Guard a filesystem rename against a concurrent cancellation."""
        with self._lock:
            self.check()
            yield
            if publication:
                self._published = True


class JobRunnerPort(Protocol):
    """Run a job and report events from its owning event loop."""

    async def run_job(
        self,
        job_id: str,
        request: JobRequest,
        profile: ModelProfile,
        on_event: Callable[[JobEvent], None],
        cancel_event: JobCancellation,
    ) -> JobRunResult:
        """Run the job to its final outcome."""
        ...


class JobServicePort(Protocol):
    """Expose job lifecycle operations to delivery adapters."""

    def list_profiles(self) -> tuple[ProfileSummary, ...]:
        """List configured model profiles."""
        ...

    def create_job(self, request: JobRequest, *, idempotency_key: str | None = None) -> JobRecord:
        """Create a course job."""
        ...

    def get_job(self, job_id: str) -> JobRecord:
        """Read a course job."""
        ...

    async def cancel_job(self, job_id: str) -> JobRecord:
        """Request cancellation of a course job."""
        ...

    def list_events(self, job_id: str, after_seq: int = 0) -> tuple[JobEvent, ...]:
        """Read events after the supplied sequence number."""
        ...

    def subscribe_events(self, job_id: str, after_seq: int = 0) -> AsyncIterator[JobEvent]:
        """Stream events after the supplied sequence number."""
        ...

    async def get_bundle(self, job_id: str) -> PublicBundleDescriptor:
        """Read the published release, or raise if unavailable."""
        ...


class AgentError(Exception):
    """Report an agent operation failure."""


class JobNotFoundError(AgentError):
    """Report a missing job or profile."""


class JobInputError(AgentError):
    """Report an invalid job input or missing runtime prerequisite."""


class JobConflictError(AgentError):
    """Report an operation incompatible with the current job state."""


class BundleIntegrityError(JobConflictError):
    """Report a published release that failed live verification."""


class RouteResolutionError(AgentError):
    """Report an invalid model route or missing provider configuration."""


class PaidFallbackForbiddenError(RouteResolutionError):
    """Report an attempt to fall back to a paid API without permission."""


class CredentialStoreError(AgentError):
    """Report invalid or inaccessible app-owned Codex credentials."""
