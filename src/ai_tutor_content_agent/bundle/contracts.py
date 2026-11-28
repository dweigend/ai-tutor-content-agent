"""Contract A release records and the bundle compiler port."""

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, field_validator

from ..workspace.contracts import CheckRuleKind, JsonValue, WorkspaceSnapshot

type VerificationSeverity = Literal["error", "warning"]


class _BundleModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)


class VerificationFinding(_BundleModel):
    """Identify a specific release-gate failure or warning."""

    code: str
    severity: VerificationSeverity
    target_id: str | None = None
    message: str


class VerificationReport(_BundleModel):
    """Bind a verification result and staged directory to one workspace revision."""

    verification_id: str
    course_id: str
    workspace_revision: int
    revision: str
    release_revision: str
    passed: bool
    findings: tuple[VerificationFinding, ...]
    staged_dir: str | None = None


class ReleaseManifest(_BundleModel):
    """Describe the two hash-pinned databases in a Contract A v1 release."""

    schema_version: Literal[1] = 1
    course_id: str
    revision: str
    release_revision: str
    public_file: Literal["public.sqlite"] = "public.sqlite"
    public_sha256: str
    private_file: Literal["private.sqlite"] = "private.sqlite"
    private_sha256: str

    @field_validator("schema_version", mode="before")
    @classmethod
    def _require_integer_version(cls, value: object) -> object:
        if type(value) is not int:
            raise ValueError("Schema version must be an integer")
        return value


class PublishedRelease(_BundleModel):
    """Identify the published release and verified manifest."""

    verification_id: str
    course_id: str
    workspace_revision: int
    release_dir: str
    manifest: ReleaseManifest


class ExerciseTemplate(_BundleModel):
    """Describe a prompt and private grading payload to render."""

    prompt_template: str
    variables: dict[str, int | float | str]
    rule_kind: CheckRuleKind
    answer_expressions: dict[str, str]
    options: tuple[str, ...] = ()
    tolerance: float = 0.0


class RenderedExercise(_BundleModel):
    """Hold a rendered public prompt and its separate private rule."""

    prompt: str
    rule_kind: CheckRuleKind
    rule_payload: dict[str, JsonValue]


class BundleError(Exception):
    """Report a bundle operation failure."""


class VerificationFailedError(BundleError):
    """Report invalid verification input or a failed staging integrity check."""


class ExpressionError(BundleError):
    """Report an invalid arithmetic expression or exercise template."""


class PublishError(BundleError):
    """Report a failed publication."""


class ReleaseIntegrityError(BundleError):
    """Report inconsistent or unavailable published files."""


class TemplateRendererPort(Protocol):
    """Render public prompts and their separate grading payloads."""

    def render(self, template: ExerciseTemplate) -> RenderedExercise:
        """Render one exercise template."""
        ...


class BundleCompilerPort(Protocol):
    """Stage verified draft content and publish the staged directory."""

    def verify_and_stage(
        self,
        snapshot: WorkspaceSnapshot,
        *,
        stage_root: Path,
        revision: str,
        release_revision: str,
        commit_guard: Callable[[], AbstractContextManager[None]] = nullcontext,
    ) -> VerificationReport:
        """Verify and stage one workspace revision."""
        ...

    def publish_staged(
        self,
        report: VerificationReport,
        *,
        release_dir: Path,
        commit_guard: Callable[[], AbstractContextManager[None]] = nullcontext,
    ) -> PublishedRelease:
        """Publish an intact staged bundle by renaming its directory."""
        ...
