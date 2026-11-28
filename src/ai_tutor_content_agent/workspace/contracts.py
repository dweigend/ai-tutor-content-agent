"""Draft models and the persistent workspace port."""

import json
from datetime import datetime
from hashlib import sha256
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..sources.contracts import SourceBundle, SourceDocument, SourceSpan

type JsonScalar = str | int | float | bool | None
type JsonValue = JsonScalar | list[JsonValue] | dict[str, JsonValue]
type NodeKind = Literal["goal", "concept", "page", "exercise", "check_step", "module"]
type EdgeRelation = Literal["contains", "targets", "targets_aspect", "aspect_of", "requires"]
type MaterialKind = Literal["prompt", "definition", "hint", "explanation"]
type CheckRuleKind = Literal["exact_choice", "numeric_tolerance", "numeric_components", "open"]
type ItemState = Literal["draft", "ready", "stale"]


class _WorkspaceModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)


class DraftNode(_WorkspaceModel):
    """Represent a node in the draft course graph."""

    id: str
    kind: NodeKind
    title: str
    state: ItemState = "draft"
    source_span_ids: tuple[str, ...] = ()
    revision: int = Field(default=1, ge=1)


class DraftEdge(_WorkspaceModel):
    """Connect two draft course nodes."""

    src: str
    relation: EdgeRelation
    dst: str


class DraftMaterial(_WorkspaceModel):
    """Represent draft text attached to a course node."""

    id: str
    node_id: str
    kind: MaterialKind
    text: str
    source_ref: str
    max_help: int = Field(ge=0, le=4)
    source_span_ids: tuple[str, ...] = ()
    state: ItemState = "draft"
    revision: int = Field(default=1, ge=1)


class DraftAlias(_WorkspaceModel):
    """Associate a search term with a course node."""

    term: str
    node_id: str


class DraftPracticeFamily(_WorkspaceModel):
    """Associate an exercise with its practice family."""

    task_id: str
    family: str


class DraftMediaAsset(_WorkspaceModel):
    """Store a draft SVG and its source references."""

    id: str
    svg: str
    source_span_ids: tuple[str, ...] = ()
    state: ItemState = "draft"


class DraftCheck(_WorkspaceModel):
    """Store a draft grading rule attached to a check step."""

    step_id: str
    target_id: str
    task_id: str
    rule_kind: CheckRuleKind
    rule_version: Literal[1] = 1
    rule_payload: dict[str, JsonValue]
    transfer_family: str | None = None
    aspect_id: str | None = None
    source_span_ids: tuple[str, ...] = ()
    state: ItemState = "draft"
    revision: int = Field(default=1, ge=1)

    @field_validator("rule_version", mode="before")
    @classmethod
    def _validate_rule_version(cls, value: object) -> int:
        if type(value) is not int or value != 1:
            raise ValueError("rule_version must be integer 1")
        return value

    @model_validator(mode="after")
    def _validate_rule_identity(self) -> "DraftCheck":
        if {"task_id", "aspect_id"}.intersection(self.rule_payload):
            raise ValueError("task_id and aspect_id belong on DraftCheck, outside rule_payload")
        return self


def _component_order(check: DraftCheck) -> tuple[str, ...]:
    if check.rule_kind != "numeric_components":
        return ()
    components = check.rule_payload.get("components")
    return tuple(components if isinstance(components, dict) else check.rule_payload)


def draft_content_sha256(draft: DraftNode | DraftMaterial | DraftCheck | DraftMediaAsset) -> str:
    """Hash the stored draft for optimistic concurrency, including state and revision."""
    content = draft.model_dump(mode="json")
    order = _component_order(draft) if isinstance(draft, DraftCheck) else ()
    canonical = json.dumps([content, order], sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(canonical.encode("utf-8")).hexdigest()


class TargetInventoryItem(_WorkspaceModel):
    """Pin a required course target and its coverage requirements."""

    target_id: str
    kind: Literal["goal", "concept", "exercise"]
    title: str
    required_aspects: tuple[str, ...] = ()
    min_exercises: int = Field(default=0, ge=0)
    required_source_span_ids: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _validate_goal_requirements(self) -> "TargetInventoryItem":
        if self.kind != "goal" and (self.min_exercises or self.required_aspects):
            raise ValueError("Only goals can require exercises or aspects")
        return self


class TargetInventory(_WorkspaceModel):
    """Capture the immutable course targets at inventory freeze time."""

    course_id: str
    source_root_sha256: str
    frozen_at: datetime
    items: tuple[TargetInventoryItem, ...]


class OpKey(_WorkspaceModel):
    """Identify one tool call across retries."""

    job_id: str
    run_id: str
    tool_call_id: str

    @field_validator("job_id", "run_id", "tool_call_id")
    @classmethod
    def _validate_component(cls, value: str) -> str:
        if not value.strip() or ":" in value:
            raise ValueError("Operation key components must be non-empty and omit colons")
        return value

    @property
    def canonical(self) -> str:
        """Return the persistent operation key."""
        return f"{self.job_id}:{self.run_id}:{self.tool_call_id}"


class OpRecord(_WorkspaceModel):
    """Record an operation and its original result."""

    seq: int = Field(ge=1)
    op_key: str
    op_name: str
    payload_sha256: str
    workspace_revision: int = Field(ge=0)
    result_json: str
    created_at: datetime


class BudgetLedgerEntry(_WorkspaceModel):
    """Record one model usage charge."""

    seq: int = Field(ge=1)
    job_id: str
    run_id: str
    role: str
    model_id: str
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    requests: int = Field(ge=0)
    estimated_usd: float = Field(ge=0)
    created_at: datetime


class BudgetSummary(_WorkspaceModel):
    """Summarize model usage across the course workspace."""

    total_requests: int
    total_input_tokens: int
    total_output_tokens: int
    total_estimated_usd: float
    requests_by_role: dict[str, int]


class VerificationStamp(_WorkspaceModel):
    """Bind a staged verification result to a workspace revision."""

    verification_id: str
    workspace_revision: int = Field(ge=0)
    passed: bool
    staged_dir: str
    report_json: str
    created_at: datetime


class MutationReceipt(_WorkspaceModel):
    """Acknowledge a tool mutation or a replay of its original result."""

    op_key: str
    workspace_revision: int = Field(ge=0)
    replayed: bool
    stale_node_ids: tuple[str, ...]
    result: dict[str, JsonValue]


class WorkspaceDigest(_WorkspaceModel):
    """Summarize progress, stale drafts, verification, and model usage."""

    course_id: str
    workspace_revision: int
    source_span_count: int
    inventory_frozen: bool
    inventory_total: int
    inventory_covered: int
    inventory_missing: tuple[str, ...]
    node_counts: dict[str, int]
    total_nodes: int
    stale_node_count: int
    stale_node_ids: tuple[str, ...]
    total_materials: int
    stale_material_count: int
    stale_material_ids: tuple[str, ...]
    total_checks: int
    stale_check_count: int
    stale_check_ids: tuple[str, ...]
    total_media_assets: int
    stale_media_asset_count: int
    stale_media_asset_ids: tuple[str, ...]
    quarantined_count: int
    quarantined_ids: tuple[str, ...]
    ids_truncated: bool
    op_count: int
    latest_verification_id: str | None = None
    latest_verification_passed: bool | None
    latest_verification_matches_revision: bool
    budget: BudgetSummary


class WorkspaceSnapshot(_WorkspaceModel):
    """Expose the course draft and its provenance at one revision."""

    course_id: str
    workspace_revision: int
    source_root_sha256: str
    documents: tuple[SourceDocument, ...]
    spans: tuple[SourceSpan, ...]
    inventory: TargetInventory | None
    nodes: tuple[DraftNode, ...]
    edges: tuple[DraftEdge, ...]
    materials: tuple[DraftMaterial, ...]
    aliases: tuple[DraftAlias, ...]
    practice_families: tuple[DraftPracticeFamily, ...]
    media_assets: tuple[DraftMediaAsset, ...]
    checks: tuple[DraftCheck, ...]
    quarantined_ids: tuple[str, ...]


class WorkspaceError(Exception):
    """Report a workspace operation failure."""


class InventoryAlreadyFrozenError(WorkspaceError):
    """Report an attempted second inventory freeze."""


class IdempotencyConflictError(WorkspaceError):
    """Report reuse of an operation key with different input."""


class ConcurrencyConflictError(WorkspaceError):
    """Report that a mutation precondition no longer holds."""


class NotFoundError(WorkspaceError):
    """Report a missing workspace item."""


class InvalidReferenceError(WorkspaceError):
    """Report a draft or source reference that cannot be resolved."""


class WorkspacePort(Protocol):
    """Read and update the persistent course drafting workspace."""

    def ingest_sources(
        self,
        bundle: SourceBundle,
        op_key: OpKey,
        *,
        base_revision: int | None = None,
    ) -> MutationReceipt:
        """Replace the active source bundle."""
        ...

    def freeze_inventory(
        self,
        items: tuple[TargetInventoryItem, ...],
        op_key: OpKey,
        *,
        base_revision: int | None = None,
    ) -> MutationReceipt:
        """Freeze the required course targets."""
        ...

    def upsert_node(
        self,
        node: DraftNode,
        op_key: OpKey,
        *,
        base_revision: int | None = None,
        expected_content_sha256: str | None = None,
    ) -> MutationReceipt:
        """Store a draft graph node."""
        ...

    def delete_node(
        self,
        node_id: str,
        op_key: OpKey,
        *,
        base_revision: int | None = None,
        expected_content_sha256: str | None = None,
    ) -> MutationReceipt:
        """Delete a draft node and its dependent records."""
        ...

    def upsert_edge(
        self,
        edge: DraftEdge,
        op_key: OpKey,
        *,
        base_revision: int | None = None,
    ) -> MutationReceipt:
        """Store a draft graph edge."""
        ...

    def delete_edge(
        self,
        edge: DraftEdge,
        op_key: OpKey,
        *,
        base_revision: int | None = None,
    ) -> MutationReceipt:
        """Delete a draft graph edge."""
        ...

    def upsert_material(
        self,
        material: DraftMaterial,
        op_key: OpKey,
        *,
        base_revision: int | None = None,
        expected_content_sha256: str | None = None,
    ) -> MutationReceipt:
        """Store draft text on a course node."""
        ...

    def upsert_alias(
        self,
        alias: DraftAlias,
        op_key: OpKey,
        *,
        base_revision: int | None = None,
    ) -> MutationReceipt:
        """Store a course node alias."""
        ...

    def upsert_practice_family(
        self,
        family: DraftPracticeFamily,
        op_key: OpKey,
        *,
        base_revision: int | None = None,
    ) -> MutationReceipt:
        """Store an exercise practice family."""
        ...

    def upsert_media_asset(
        self,
        asset: DraftMediaAsset,
        op_key: OpKey,
        *,
        base_revision: int | None = None,
        expected_content_sha256: str | None = None,
    ) -> MutationReceipt:
        """Store an SVG asset."""
        ...

    def upsert_check(
        self,
        check: DraftCheck,
        op_key: OpKey,
        *,
        base_revision: int | None = None,
        expected_content_sha256: str | None = None,
    ) -> MutationReceipt:
        """Store a draft grading rule."""
        ...

    def quarantine_item(
        self,
        item_id: str,
        reason: str,
        op_key: OpKey,
        *,
        base_revision: int | None = None,
    ) -> MutationReceipt:
        """Quarantine an item."""
        ...

    def clear_quarantine(
        self,
        item_id: str,
        op_key: OpKey,
        *,
        base_revision: int | None = None,
    ) -> MutationReceipt:
        """Clear an item's quarantine record."""
        ...

    def record_verification(
        self,
        verification_id: str,
        workspace_revision: int,
        passed: bool,
        staged_dir: str,
        report_json: str,
    ) -> VerificationStamp:
        """Record a verification result for a known revision."""
        ...

    def record_budget(
        self,
        job_id: str,
        run_id: str,
        role: str,
        model_id: str,
        input_tokens: int,
        output_tokens: int,
        requests: int,
        estimated_usd: float,
    ) -> BudgetLedgerEntry:
        """Append model usage to the budget ledger."""
        ...

    def get_span(self, span_id: str) -> SourceSpan:
        """Find a source span by ID."""
        ...

    def list_spans(
        self, doc_id: str | None = None, *, offset: int = 0, limit: int = -1
    ) -> tuple[SourceSpan, ...]:
        """List source spans in source order, optionally filtered by document."""
        ...

    def list_ops(self, after_seq: int = 0) -> tuple[OpRecord, ...]:
        """Read operations after a sequence number."""
        ...

    def digest(self, *, max_ids: int = 25) -> WorkspaceDigest:
        """Read the current workspace status."""
        ...

    def snapshot(self) -> WorkspaceSnapshot:
        """Read a consistent draft snapshot."""
        ...
