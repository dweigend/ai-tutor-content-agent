import sqlite3
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import partial
from hashlib import sha256
from pathlib import Path
from typing import Literal, Protocol

import pytest
from pydantic import ValidationError

from ai_tutor_content_agent.sources.contracts import SourceBundle
from ai_tutor_content_agent.sources.loader import LocalSourceLoader
from ai_tutor_content_agent.workspace.contracts import (
    ConcurrencyConflictError,
    DraftAlias,
    DraftCheck,
    DraftEdge,
    DraftMaterial,
    DraftMediaAsset,
    DraftNode,
    DraftPracticeFamily,
    EdgeRelation,
    IdempotencyConflictError,
    InvalidReferenceError,
    InventoryAlreadyFrozenError,
    JsonValue,
    MutationReceipt,
    NotFoundError,
    OpKey,
    TargetInventoryItem,
    WorkspaceError,
    draft_content_sha256,
)
from ai_tutor_content_agent.workspace.store import SqliteWorkspace


def _key(call: str) -> OpKey:
    return OpKey(job_id="job", run_id="run", tool_call_id=call)


@pytest.fixture
def workspace(tmp_path: Path) -> Iterator[SqliteWorkspace]:
    with SqliteWorkspace(tmp_path / "workspace.sqlite", "algebra") as store:
        yield store


def _goal() -> DraftNode:
    return DraftNode(id="goal", kind="goal", title="Differentiate", state="ready")


def _material(*, span_ids: tuple[str, ...] = ()) -> DraftMaterial:
    return DraftMaterial(
        id="explanation",
        node_id="exercise",
        kind="explanation",
        text="A worked example",
        source_ref="lesson.txt",
        max_help=0,
        source_span_ids=span_ids,
        state="ready",
    )


def _check(*, span_ids: tuple[str, ...] = ()) -> DraftCheck:
    return DraftCheck(
        step_id="step",
        target_id="goal",
        task_id="exercise",
        rule_kind="open",
        rule_payload={},
        source_span_ids=span_ids,
        state="ready",
    )


def _seed_nodes(workspace: SqliteWorkspace) -> None:
    for node in (
        _goal(),
        DraftNode(id="concept", kind="concept", title="Linear rule", state="ready"),
        DraftNode(id="exercise", kind="exercise", title="Exercise 1", state="ready"),
        DraftNode(id="step", kind="check_step", title="Compute", state="ready"),
    ):
        workspace.upsert_node(node, _key(f"add-{node.id}"))


def _seed_graph(workspace: SqliteWorkspace) -> None:
    _seed_nodes(workspace)
    edges = (
        DraftEdge(src="exercise", relation="targets", dst="goal"),
        DraftEdge(src="exercise", relation="contains", dst="step"),
        DraftEdge(src="concept", relation="aspect_of", dst="goal"),
        DraftEdge(src="step", relation="targets_aspect", dst="concept"),
    )
    for index, edge in enumerate(edges):
        workspace.upsert_edge(edge, _key(f"edge-{index}"))


def test_sqlite_settings_and_persistence(tmp_path: Path) -> None:
    db_path = tmp_path / "workspace.sqlite"
    with SqliteWorkspace(db_path, "algebra") as workspace:
        for name, expected in (
            ("journal_mode", "wal"),
            ("foreign_keys", 1),
            ("synchronous", 1),
            ("busy_timeout", 5000),
        ):
            assert workspace._db.execute(f"PRAGMA {name}").fetchone()[0] == expected
        _seed_graph(workspace)
        workspace.upsert_material(_material(), _key("write-material"))
        workspace.upsert_check(_check(), _key("write-check"))
        workspace.upsert_alias(DraftAlias(term="slope", node_id="concept"), _key("alias"))
        workspace.upsert_practice_family(
            DraftPracticeFamily(task_id="exercise", family="derivatives"),
            _key("family"),
        )
        asset = DraftMediaAsset(id="sketch", svg="<svg/>")
        workspace.upsert_media_asset(asset, _key("asset"))
        expected = workspace.snapshot()
        expected_ops = workspace.list_ops()
    with SqliteWorkspace(db_path, "algebra") as reopened:
        assert reopened.snapshot() == expected
        assert reopened.list_ops() == expected_ops
    with pytest.raises(WorkspaceError, match="different course"):
        SqliteWorkspace(db_path, "geometry")


def test_ingest_and_validate_references(workspace: SqliteWorkspace, tmp_path: Path) -> None:
    source = tmp_path / "lesson.txt"
    source.write_text("Source paragraph\n\nNext paragraph", encoding="utf-8")
    bundle = LocalSourceLoader().load(source)
    workspace.ingest_sources(bundle, _key("sources"))
    span = bundle.spans[0]
    assert workspace.get_span(span.span_id) == span
    assert workspace.list_spans(span.doc_id, offset=1, limit=1) == bundle.spans[1:]
    assert workspace.snapshot().documents == bundle.documents
    assert workspace.snapshot().spans == bundle.spans
    assert workspace.digest().source_span_count == 2
    _seed_graph(workspace)
    revision = workspace.digest().workspace_revision
    missing = ("missing",)
    with pytest.raises(InvalidReferenceError, match="Unknown source span"):
        workspace.upsert_node(_goal().model_copy(update={"source_span_ids": missing}), _key("bad"))
    with pytest.raises(InvalidReferenceError, match="Unknown source span"):
        workspace.upsert_material(_material(span_ids=missing), _key("bad"))
    with pytest.raises(InvalidReferenceError, match="Unknown source span"):
        workspace.upsert_check(_check(span_ids=missing), _key("bad"))
    with pytest.raises(InvalidReferenceError, match="Unknown source span"):
        workspace.upsert_media_asset(
            DraftMediaAsset(id="svg", svg="<svg/>", source_span_ids=missing), _key("bad")
        )
    with pytest.raises(NotFoundError):
        workspace.get_span("missing")
    assert workspace.digest().workspace_revision == revision
    assert len(workspace.list_ops()) == revision


def test_reingest_marks_missing_evidence_stale_and_keeps_inventory_binding(
    workspace: SqliteWorkspace,
    tmp_path: Path,
) -> None:
    source = tmp_path / "lesson.txt"
    source.write_text("Old title", encoding="utf-8")
    original = LocalSourceLoader().load(source)
    required = (original.spans[0].span_id,)
    workspace.ingest_sources(original, _key("old-source"))
    _seed_graph(workspace)
    workspace.upsert_node(_goal().model_copy(update={"source_span_ids": required}), _key("ground"))
    workspace.freeze_inventory(
        (
            TargetInventoryItem(
                target_id="goal",
                kind="goal",
                title="Differentiate",
                required_source_span_ids=required,
            ),
        ),
        _key("freeze"),
    )
    assert workspace.digest().inventory_covered == 1
    source.write_text("New title", encoding="utf-8")
    updated = LocalSourceLoader().load(source)
    receipt = workspace.ingest_sources(updated, _key("new-source"))
    assert receipt.stale_node_ids == ("concept", "exercise", "goal", "step")
    snapshot = workspace.snapshot()
    assert snapshot.source_root_sha256 == updated.root_sha256
    assert snapshot.inventory is not None
    assert snapshot.inventory.source_root_sha256 == original.root_sha256
    assert workspace.digest().inventory_missing == ("goal",)


def test_failed_source_replacement_rolls_back_and_leaves_the_key_reusable(
    workspace: SqliteWorkspace,
    tmp_path: Path,
) -> None:
    source = tmp_path / "lesson.txt"
    source.write_text("Original", encoding="utf-8")
    loader = LocalSourceLoader()
    workspace.ingest_sources(loader.load(source), _key("original"))
    original = workspace.snapshot()

    source.write_text("Replacement", encoding="utf-8")
    updated = loader.load(source)
    duplicate_span = updated.model_copy(update={"spans": updated.spans * 2})
    key = _key("replace")
    with pytest.raises(InvalidReferenceError, match="Duplicate source span ID"):
        workspace.ingest_sources(duplicate_span, key)
    assert workspace.snapshot() == original
    assert workspace.list_ops(after_seq=1) == ()

    receipt = workspace.ingest_sources(updated, key)
    assert receipt.workspace_revision == 2 and not receipt.replayed
    assert workspace.list_spans() == updated.spans


def test_inventory_freezes_and_retains_targets_after_draft_deletion(
    workspace: SqliteWorkspace, tmp_path: Path
) -> None:
    _ingest_lesson(workspace, tmp_path)
    _seed_graph(workspace)
    items = (
        TargetInventoryItem(
            target_id="goal",
            kind="goal",
            title="Differentiate",
            required_aspects=("concept",),
            min_exercises=1,
        ),
        TargetInventoryItem(target_id="exercise", kind="exercise", title="Exercise 1"),
    )
    key = _key("freeze")
    original = workspace.freeze_inventory(items, key)
    assert workspace.freeze_inventory(items, key) == original.model_copy(update={"replayed": True})
    with pytest.raises(InventoryAlreadyFrozenError):
        workspace.freeze_inventory(items, _key("freeze-again"))
    assert workspace.digest().inventory_covered == 2

    aspect_edge = DraftEdge(src="step", relation="targets_aspect", dst="concept")
    workspace.delete_edge(aspect_edge, _key("untarget-aspect"))
    assert workspace.digest().inventory_missing == ("goal",)
    workspace.upsert_edge(aspect_edge, _key("retarget-aspect"))
    workspace.quarantine_item("exercise", "review", _key("quarantine-exercise"))
    assert workspace.digest().inventory_missing == ("exercise", "goal")
    workspace.clear_quarantine("exercise", _key("clear-exercise"))
    assert workspace.digest().inventory_missing == ()
    workspace.delete_node("exercise", _key("delete-exercise"))
    assert workspace.digest().inventory_missing == ("exercise", "goal")
    workspace.delete_node("goal", _key("delete-goal"))
    inventory = workspace.snapshot().inventory
    assert inventory is not None and inventory.items == items
    assert workspace.digest().inventory_total == 2


def test_inventory_covers_direct_exercise_aspect(
    workspace: SqliteWorkspace, tmp_path: Path
) -> None:
    sources = _ingest_lesson(workspace, tmp_path)
    spans = (sources.spans[-1].span_id,)
    _seed_nodes(workspace)
    workspace.delete_node("step", _key("remove-child-step"))
    edges = (
        DraftEdge(src="exercise", relation="targets", dst="goal"),
        DraftEdge(src="concept", relation="aspect_of", dst="goal"),
        DraftEdge(src="exercise", relation="targets_aspect", dst="concept"),
    )
    for index, edge in enumerate(edges):
        workspace.upsert_edge(edge, _key(f"edge-{index}"))
    workspace.upsert_material(
        _material(span_ids=spans).model_copy(update={"kind": "prompt"}),
        _key("prompt"),
    )
    workspace.upsert_check(
        _check(span_ids=spans).model_copy(update={"step_id": "exercise", "aspect_id": "concept"}),
        _key("direct-check"),
    )
    workspace.freeze_inventory(
        (
            TargetInventoryItem(
                target_id="goal",
                kind="goal",
                title="Differentiate",
                required_aspects=("concept",),
                min_exercises=1,
            ),
        ),
        _key("freeze"),
    )
    assert workspace.digest().inventory_covered == 1
    assert workspace.digest().inventory_missing == ()


def test_replay_pins_original_revision_and_detects_conflicts(workspace: SqliteWorkspace) -> None:
    key = _key("goal")
    goal = _goal()
    first = workspace.upsert_node(goal, key)
    workspace.upsert_node(goal.model_copy(update={"title": "Edited"}), _key("edit-goal"))
    repeated = workspace.upsert_node(goal, key)
    assert repeated == first.model_copy(update={"replayed": True})
    assert workspace.digest().workspace_revision == 2
    assert workspace.snapshot().nodes[0].title == "Edited"
    with pytest.raises(IdempotencyConflictError):
        workspace.upsert_node(goal.model_copy(update={"title": "Different payload"}), key)
    with pytest.raises(IdempotencyConflictError):
        workspace.delete_node(goal.id, key)
    (record,) = workspace.list_ops(after_seq=1)
    assert record.seq == 2
    assert record.op_key == "job:run:edit-goal"
    assert len(record.payload_sha256) == 64
    assert MutationReceipt.model_validate_json(record.result_json).workspace_revision == 2


def test_concurrent_retries_on_separate_connections(tmp_path: Path) -> None:
    db_path = tmp_path / "workspace.sqlite"
    with (
        SqliteWorkspace(db_path, "algebra") as first,
        SqliteWorkspace(db_path, "algebra") as second,
    ):
        with ThreadPoolExecutor(max_workers=2) as workers:
            futures = [
                workers.submit(store.upsert_node, _goal(), _key("same"))
                for store in (first, second)
            ]
            receipts = [future.result(timeout=5) for future in futures]
        assert sorted(receipt.replayed for receipt in receipts) == [False, True]
        assert {receipt.workspace_revision for receipt in receipts} == {1}
        assert first.digest().op_count == 1


def test_database_blocks_direct_log_and_inventory_writes(tmp_path: Path) -> None:
    db_path = tmp_path / "workspace.sqlite"
    with SqliteWorkspace(db_path, "algebra") as workspace:
        _ingest_lesson(workspace, tmp_path)
        item = TargetInventoryItem(target_id="goal", kind="goal", title="Differentiate")
        workspace.freeze_inventory((item,), _key("freeze"))
        workspace.record_budget("job", "run", "author", "model", 3, 4, 1, 0)
    with closing(sqlite3.connect(db_path)) as db:
        for table, column in (
            ("ops_log", "op_key"),
            ("budget_ledger", "role"),
            ("target_inventory", "target_id"),
        ):
            with pytest.raises(sqlite3.IntegrityError, match="append-only"):
                db.execute(f"UPDATE {table} SET {column} = 'different'")
            with pytest.raises(sqlite3.IntegrityError, match="append-only"):
                db.execute(f"DELETE FROM {table}")
            with pytest.raises(sqlite3.IntegrityError):
                db.execute(f"INSERT OR REPLACE INTO {table} SELECT * FROM {table}")
        with pytest.raises(sqlite3.IntegrityError, match="frozen"):
            db.execute("INSERT INTO target_inventory VALUES ('different', 99, '{}')")
        for column in ("inventory_frozen_at", "inventory_source_root_sha256"):
            with pytest.raises(sqlite3.IntegrityError, match="freeze marker is immutable"):
                db.execute(f"UPDATE workspace SET {column} = NULL")


def test_node_edit_invalidates_attached_material_and_check_target(
    workspace: SqliteWorkspace,
) -> None:
    _seed_nodes(workspace)
    workspace.upsert_material(_material().model_copy(update={"node_id": "goal"}), _key("material"))
    workspace.upsert_check(_check(), _key("check"))

    receipt = workspace.upsert_node(
        _goal().model_copy(update={"title": "Edited goal"}), _key("edit")
    )
    snapshot = workspace.snapshot()
    assert receipt.stale_node_ids == ("step",)
    assert {node.id: node.state for node in snapshot.nodes if node.id in {"goal", "step"}} == {
        "goal": "ready",
        "step": "stale",
    }
    assert snapshot.materials[0].state == snapshot.checks[0].state == "stale"


@pytest.mark.parametrize("node_id", ["goal", "exercise", "concept"])
def test_node_deletion_invalidates_step_and_prompt_of_cascading_check(
    workspace: SqliteWorkspace, node_id: str
) -> None:
    _seed_nodes(workspace)
    dependent = DraftNode(id="follow-up", kind="check_step", title="Explain", state="ready")
    workspace.upsert_node(dependent, _key("follow-up"))
    workspace.upsert_edge(
        DraftEdge(src=dependent.id, relation="requires", dst="step"), _key("step-dependency")
    )
    workspace.upsert_node(dependent, _key("ready-follow-up"))
    workspace.upsert_material(
        _material().model_copy(update={"node_id": "step", "kind": "prompt"}), _key("prompt")
    )
    workspace.upsert_check(_check().model_copy(update={"aspect_id": "concept"}), _key("check"))

    receipt = workspace.delete_node(node_id, _key("delete"))
    snapshot = workspace.snapshot()
    assert receipt.stale_node_ids == ("follow-up", "step")
    assert {node.id for node in snapshot.nodes if node.state == "stale"} == {"follow-up", "step"}
    assert snapshot.materials[0].state == "stale"
    assert snapshot.checks == ()


def test_stale_bfs_through_all_edge_directions_and_cycles(workspace: SqliteWorkspace) -> None:
    _seed_graph(workspace)
    prereq = DraftNode(id="prereq", kind="concept", title="Terms", state="ready")
    workspace.upsert_node(prereq, _key("prereq"))
    for index, edge in enumerate(
        (
            DraftEdge(src="concept", relation="requires", dst="prereq"),
            DraftEdge(src="exercise", relation="requires", dst="concept"),
            DraftEdge(src="prereq", relation="requires", dst="step"),
        )
    ):
        workspace.upsert_edge(edge, _key(f"extra-edge-{index}"))
    _ready_nodes(workspace, "prepare-bfs")
    workspace.upsert_material(_material(), _key("material"))
    workspace.upsert_check(_check(), _key("check"))

    refreshed = prereq.model_copy(update={"title": "New definitions"})
    key = _key("change-prereq")
    first = workspace.upsert_node(refreshed, key)
    assert first.stale_node_ids == ("concept", "exercise", "step")
    snapshot = workspace.snapshot()
    assert {n.id: n.state for n in snapshot.nodes} == {
        "concept": "stale",
        "exercise": "stale",
        "goal": "ready",
        "prereq": "ready",
        "step": "stale",
    }
    assert snapshot.materials[0].state == snapshot.checks[0].state == "stale"
    assert workspace.upsert_node(refreshed, key) == first.model_copy(update={"replayed": True})
    workspace.upsert_check(_check(), _key("refresh-check"))
    changed_material = _material().model_copy(update={"text": "A new example"})
    assert workspace.upsert_material(changed_material, _key("refresh-material")).stale_node_ids == (
        "concept",
        "prereq",
        "step",
    )
    assert workspace.snapshot().materials[0].state == "ready"
    assert workspace.snapshot().checks[0].state == "stale"
    workspace.quarantine_item("concept", "pending", _key("quarantine-concept"))
    receipt = workspace.delete_node("prereq", _key("delete-prereq"))
    assert receipt.stale_node_ids == ("concept", "exercise", "step")


def test_latest_verification_matches_only_a_pass_at_current_revision(
    workspace: SqliteWorkspace,
) -> None:
    assert workspace.digest().latest_verification_passed is None
    revision = workspace.upsert_node(_goal(), _key("goal")).workspace_revision
    workspace.record_verification("pass", revision, True, "stage/pass", "{}")
    assert workspace.digest().latest_verification_matches_revision
    workspace.quarantine_item("goal", "recheck", _key("change"))
    assert not workspace.digest().latest_verification_matches_revision
    workspace.record_verification("old", revision, True, "stage/old", "{}")
    assert not workspace.digest().latest_verification_matches_revision
    workspace.record_verification("fail", revision + 1, False, "stage/fail", "{}")
    assert workspace.digest().latest_verification_passed is False
    assert not workspace.digest().latest_verification_matches_revision
    with pytest.raises(InvalidReferenceError, match="Unknown workspace revision"):
        workspace.record_verification("future", revision + 2, True, "stage/future", "{}")


def test_component_order_round_trip_and_idempotency(workspace: SqliteWorkspace) -> None:
    _seed_graph(workspace)

    def numeric(components: dict[str, JsonValue]) -> DraftCheck:
        return DraftCheck(
            step_id="step",
            target_id="goal",
            task_id="exercise",
            rule_kind="numeric_components",
            rule_payload={"components": components},
            state="ready",
        )

    first = numeric({"linear": 3, "produkt": 10})
    reversed_order = numeric({"produkt": 10, "linear": 3})
    for index, (check, expected) in enumerate(
        ((first, ["linear", "produkt"]), (reversed_order, ["produkt", "linear"]))
    ):
        key = _key(f"check-{index}")
        workspace.upsert_check(check, key)
        (saved,) = workspace.snapshot().checks
        components = saved.rule_payload["components"]
        assert isinstance(components, dict) and list(components) == expected
        assert saved.revision == index + 1
        if index == 0:
            with pytest.raises(IdempotencyConflictError):
                workspace.upsert_check(reversed_order, key)


def test_quarantine_and_clear_are_reflected_in_reads(workspace: SqliteWorkspace) -> None:
    workspace.upsert_node(_goal(), _key("goal"))
    workspace.quarantine_item("goal", "pending review", _key("quarantine"))
    assert workspace.snapshot().quarantined_ids == workspace.digest().quarantined_ids == ("goal",)
    workspace.clear_quarantine("goal", _key("clear"))
    assert workspace.snapshot().quarantined_ids == workspace.digest().quarantined_ids == ()
    assert workspace.snapshot().nodes[0].state == "ready"


def test_budget_aggregation_and_validation(workspace: SqliteWorkspace) -> None:
    for role, inputs, outputs, requests, usd in (
        ("author", 3, 5, 1, 0.125),
        ("editor", 4, 6, 1, 0.25),
        ("author", 7, 2, 2, 0.5),
    ):
        workspace.record_budget("job", "run", role, "model", inputs, outputs, requests, usd)
    with pytest.raises(ValidationError):
        workspace.record_budget("job", "run", "author", "model", -1, 0, 0, 0)
    with pytest.raises(ValidationError):
        workspace.record_budget("job", "run", "author", "model", 0, 0, 0, float("inf"))
    digest = workspace.digest()
    assert digest.workspace_revision == 0
    assert digest.budget.model_dump() == {
        "total_requests": 4,
        "total_input_tokens": 14,
        "total_output_tokens": 13,
        "total_estimated_usd": 0.875,
        "requests_by_role": {"author": 3, "editor": 1},
    }


@pytest.mark.parametrize("tool_call_id", ["", " ", "call:other"])
def test_operation_key_rejects_empty_or_ambiguous_components(tool_call_id: str) -> None:
    with pytest.raises(ValidationError):
        _key(tool_call_id)


def _ingest_lesson(workspace: SqliteWorkspace, directory: Path) -> SourceBundle:
    path = directory / "lesson.txt"
    path.write_text("Source lesson", encoding="utf-8")
    bundle = LocalSourceLoader().load(path)
    workspace.ingest_sources(bundle, _key("lesson"))
    return bundle


def _ready_nodes(workspace: SqliteWorkspace, call: str) -> None:
    for node in workspace.snapshot().nodes:
        workspace.upsert_node(node.model_copy(update={"state": "ready"}), _key(f"{call}-{node.id}"))


def test_optimistic_preconditions_are_checked_after_exact_replay(tmp_path: Path) -> None:
    db_path = tmp_path / "optimistic.sqlite"
    with (
        SqliteWorkspace(db_path, "algebra") as workspace,
        SqliteWorkspace(db_path, "algebra") as writer,
    ):
        original = _goal()
        revision = workspace.upsert_node(original, _key("original"), base_revision=0)
        expected = draft_content_sha256(workspace.snapshot().nodes[0])
        edit = original.model_copy(update={"title": "Edited by another writer"})
        key = _key("edit")
        first = writer.upsert_node(
            edit, key, base_revision=revision.workspace_revision, expected_content_sha256=expected
        )
        before, ops = workspace.snapshot(), workspace.list_ops()

        with pytest.raises(ConcurrencyConflictError, match="revision"):
            workspace.upsert_node(original, _key("stale-revision"), base_revision=1)
        with pytest.raises(ConcurrencyConflictError, match="Draft content"):
            workspace.upsert_node(
                original,
                _key("stale-content"),
                base_revision=first.workspace_revision,
                expected_content_sha256=expected,
            )
        assert workspace.upsert_node(
            edit, key, base_revision=1, expected_content_sha256=expected
        ) == first.model_copy(update={"replayed": True})
        with pytest.raises(IdempotencyConflictError):
            workspace.upsert_node(edit, key, base_revision=2, expected_content_sha256=expected)
        with pytest.raises(IdempotencyConflictError):
            workspace.upsert_node(
                edit,
                key,
                base_revision=1,
                expected_content_sha256=draft_content_sha256(before.nodes[0]),
            )
        assert workspace.snapshot() == before
        assert workspace.digest().workspace_revision == before.workspace_revision == 2
        assert workspace.list_ops() == ops


def test_adding_requires_edge_rejects_late_ready_upserts(workspace: SqliteWorkspace) -> None:
    workspace.upsert_node(_goal(), _key("goal"))
    workspace.upsert_node(
        DraftNode(id="prerequisite", kind="concept", title="Algebra", state="ready"),
        _key("prerequisite"),
    )
    ready = workspace.snapshot()
    goal = next(node for node in ready.nodes if node.id == "goal")
    assert goal.state == "ready"
    expected = draft_content_sha256(goal)

    workspace.upsert_edge(
        DraftEdge(src="goal", relation="requires", dst="prerequisite"),
        _key("requires"),
    )
    stale, ops = workspace.snapshot(), workspace.list_ops()
    stale_goal = next(node for node in stale.nodes if node.id == "goal")
    assert stale_goal.state == "stale"
    assert stale_goal.revision == goal.revision + 1

    with pytest.raises(ConcurrencyConflictError, match="Draft content"):
        workspace.upsert_node(goal, _key("late-hash"), expected_content_sha256=expected)
    assert workspace.snapshot() == stale and workspace.list_ops() == ops
    with pytest.raises(ConcurrencyConflictError, match="revision"):
        workspace.upsert_node(goal, _key("late-revision"), base_revision=ready.workspace_revision)
    assert workspace.snapshot() == stale and workspace.list_ops() == ops


def test_each_draft_mutation_checks_base_revision(
    workspace: SqliteWorkspace, tmp_path: Path
) -> None:
    bundle = _ingest_lesson(workspace, tmp_path)
    _seed_graph(workspace)
    workspace.quarantine_item("goal", "review", _key("quarantine"))
    edge = workspace.snapshot().edges[0]
    item = TargetInventoryItem(target_id="goal", kind="goal", title="Differentiate")
    calls = (
        partial(workspace.ingest_sources, bundle),
        partial(workspace.freeze_inventory, (item,)),
        partial(workspace.upsert_node, _goal()),
        partial(workspace.delete_node, "goal"),
        partial(workspace.upsert_edge, edge),
        partial(workspace.delete_edge, edge),
        partial(workspace.upsert_material, _material()),
        partial(workspace.upsert_alias, DraftAlias(term="slope", node_id="concept")),
        partial(
            workspace.upsert_practice_family, DraftPracticeFamily(task_id="exercise", family="f")
        ),
        partial(workspace.upsert_media_asset, DraftMediaAsset(id="svg", svg="<svg/>")),
        partial(workspace.upsert_check, _check()),
        partial(workspace.quarantine_item, "exercise", "review"),
        partial(workspace.clear_quarantine, "goal"),
    )
    before, ops = workspace.snapshot(), workspace.list_ops()
    for index, mutate in enumerate(calls):
        with pytest.raises(ConcurrencyConflictError, match="revision"):
            mutate(_key(f"stale-{index}"), base_revision=before.workspace_revision - 1)
        assert workspace.snapshot() == before and workspace.list_ops() == ops


class _Overwrite[T](Protocol):
    def __call__(
        self, draft: T, op_key: OpKey, /, *, expected_content_sha256: str | None = None
    ) -> MutationReceipt: ...


def _assert_content_precondition[T: DraftMaterial | DraftMediaAsset | DraftCheck](
    workspace: SqliteWorkspace,
    call: str,
    mutate: _Overwrite[T],
    draft: T,
    edit: T,
    stored: Callable[[], T],
) -> None:
    before, ops = workspace.snapshot(), workspace.list_ops()
    with pytest.raises(ConcurrencyConflictError):
        mutate(draft, _key(f"new-{call}"), expected_content_sha256="0" * 64)
    assert workspace.snapshot() == before and workspace.list_ops() == ops
    mutate(draft, _key(f"new-{call}"))
    expected = draft_content_sha256(stored())
    key = _key(f"edit-{call}")
    first = mutate(edit, key, expected_content_sha256=expected)
    before, ops = workspace.snapshot(), workspace.list_ops()
    with pytest.raises(ConcurrencyConflictError):
        mutate(draft, _key(f"stale-{call}"), expected_content_sha256=expected)
    assert mutate(edit, key, expected_content_sha256=expected) == first.model_copy(
        update={"replayed": True}
    )
    assert workspace.snapshot() == before and workspace.list_ops() == ops


def test_all_content_preconditions_guard_existing_drafts(workspace: SqliteWorkspace) -> None:
    _seed_graph(workspace)
    material, check = _material(), _check()
    asset = DraftMediaAsset(id="sketch", svg="<svg/>")
    _assert_content_precondition(
        workspace,
        "material",
        workspace.upsert_material,
        material,
        material.model_copy(update={"text": "New"}),
        lambda: workspace.snapshot().materials[0],
    )
    _assert_content_precondition(
        workspace,
        "asset",
        workspace.upsert_media_asset,
        asset,
        asset.model_copy(update={"svg": "<svg />"}),
        lambda: workspace.snapshot().media_assets[0],
    )
    _assert_content_precondition(
        workspace,
        "check",
        workspace.upsert_check,
        check,
        check.model_copy(update={"transfer_family": "new"}),
        lambda: workspace.snapshot().checks[0],
    )

    before, ops = workspace.snapshot(), workspace.list_ops()
    with pytest.raises(ConcurrencyConflictError):
        workspace.delete_node("goal", _key("stale-delete"), expected_content_sha256="0" * 64)
    assert workspace.snapshot() == before and workspace.list_ops() == ops
    expected = draft_content_sha256(next(node for node in before.nodes if node.id == "goal"))
    key = _key("delete")
    receipt = workspace.delete_node("goal", key, expected_content_sha256=expected)
    assert workspace.delete_node("goal", key, expected_content_sha256=expected).replayed
    with pytest.raises(ConcurrencyConflictError):
        workspace.delete_node("goal", _key("missing-delete"), expected_content_sha256=expected)
    assert workspace.snapshot().workspace_revision == receipt.workspace_revision
    assert workspace.list_ops()[-1].op_key == key.canonical


def test_draft_hash_captures_state_revision_and_component_order() -> None:
    check = _check().model_copy(
        update={
            "rule_kind": "numeric_components",
            "rule_payload": {"components": {"x": 1, "y": 2}, "tolerance": 1},
        }
    )
    same_content = check.model_copy(
        update={"rule_payload": {"tolerance": 1, "components": {"x": 1, "y": 2}}}
    )
    reordered = check.model_copy(
        update={"rule_payload": {"components": {"y": 2, "x": 1}, "tolerance": 1}}
    )
    assert draft_content_sha256(check) == draft_content_sha256(same_content)
    assert draft_content_sha256(check) != draft_content_sha256(reordered)
    assert draft_content_sha256(check) != draft_content_sha256(
        check.model_copy(update={"state": "stale"})
    )
    assert draft_content_sha256(check) != draft_content_sha256(
        check.model_copy(update={"revision": 8})
    )


@pytest.mark.parametrize(
    "relation", ["targets", "contains", "requires", "targets_aspect", "aspect_of"]
)
def test_edge_insert_duplicate_and_delete_invalidate_dependents(
    workspace: SqliteWorkspace, relation: EdgeRelation
) -> None:
    upstream, dependent = ("goal", "exercise")
    if relation == "contains":
        upstream, dependent = ("exercise", "concept")
    for node in (
        _goal(),
        DraftNode(id="exercise", kind="exercise", title="Exercise", state="ready"),
        DraftNode(id="concept", kind="concept", title="Concept", state="ready"),
        DraftNode(id="step", kind="check_step", title="Step", state="ready"),
    ):
        workspace.upsert_node(node, _key(node.id))
    downstream = DraftEdge(src="step", relation="requires", dst=dependent)
    workspace.upsert_edge(downstream, _key("downstream"))
    edge = DraftEdge(
        src=upstream if relation == "contains" else dependent,
        relation=relation,
        dst=dependent if relation == "contains" else upstream,
    )
    material = _material().model_copy(update={"node_id": dependent})
    expected = (dependent, "step")
    for stage, mutate in (("insert", workspace.upsert_edge), ("delete", workspace.delete_edge)):
        _ready_nodes(workspace, stage)
        workspace.upsert_check(_check(), _key(f"{stage}-check"))
        workspace.upsert_material(material, _key(f"{stage}-material"))
        before = workspace.snapshot()
        if stage == "delete":
            assert workspace.upsert_edge(edge, _key("duplicate")).stale_node_ids == ()
            after = workspace.snapshot()
            assert (after.nodes, after.materials, after.checks, after.edges) == (
                before.nodes,
                before.materials,
                before.checks,
                before.edges,
            )
        assert mutate(edge, _key(stage)).stale_node_ids == expected
        snapshot = workspace.snapshot()
        assert {node.id for node in snapshot.nodes if node.state == "stale"} == set(expected)
        assert snapshot.materials[0].state == snapshot.checks[0].state == "stale"
        assert (edge in snapshot.edges) == (stage == "insert")

    before, ops = workspace.snapshot(), workspace.list_ops()
    with pytest.raises(NotFoundError):
        workspace.delete_edge(edge, _key("missing"))
    assert workspace.snapshot() == before and workspace.list_ops() == ops


def test_ingest_rejects_tampered_span_hash_atomically(
    workspace: SqliteWorkspace, tmp_path: Path
) -> None:
    bundle = _ingest_lesson(workspace, tmp_path)
    (span,) = bundle.spans
    bad_span = span.model_copy(update={"text_sha256": "0" * 64})
    invalid = bundle.model_copy(update={"spans": (bad_span,)})
    before, ops = workspace.snapshot(), workspace.list_ops()
    with pytest.raises(InvalidReferenceError, match="Invalid text hash"):
        workspace.ingest_sources(invalid, _key("tampered"))
    assert workspace.snapshot() == before and workspace.list_ops() == ops


@pytest.mark.parametrize("change", ["locator", "text", "document", "offsets"])
def test_reingest_detects_changed_span_provenance_with_stable_id(
    workspace: SqliteWorkspace, tmp_path: Path, change: str
) -> None:
    source = tmp_path / "lesson.md"
    source.write_text("# Intro\nSource lesson", encoding="utf-8")
    bundle = LocalSourceLoader().load(source)
    workspace.ingest_sources(bundle, _key("lesson"))
    (span,) = bundle.spans
    (doc,) = bundle.documents
    _seed_graph(workspace)
    workspace.upsert_node(
        _goal().model_copy(update={"source_span_ids": (span.span_id,)}), _key("ground")
    )
    _ready_nodes(workspace, "before-reingest")
    asset = DraftMediaAsset(id="svg", svg="<svg/>", source_span_ids=(span.span_id,), state="ready")
    workspace.upsert_media_asset(asset, _key("asset"))
    if change == "text":
        updated = span.model_copy(
            update={"text": "Edited", "text_sha256": sha256(b"Edited").hexdigest()}
        )
    elif change == "locator":
        assert span.locator == "Intro · L1-L2"
        updated = span.model_copy(update={"locator": "Other · L1-L2"})
    elif change == "document":
        updated = span.model_copy(update={"doc_id": "new-doc", "relative_path": "new.md"})
        doc = doc.model_copy(
            update={"doc_id": updated.doc_id, "relative_path": updated.relative_path}
        )
    else:
        updated = span.model_copy(update={"start_offset": span.start_offset + 1})
    replacement = bundle.model_copy(update={"spans": (updated,), "documents": (doc,)})
    receipt = workspace.ingest_sources(replacement, _key("reingest"))
    assert workspace.get_span(span.span_id) == updated
    if change == "offsets":
        assert receipt.stale_node_ids == ()
        assert workspace.snapshot().media_assets[0].state == "ready"
    else:
        assert receipt.stale_node_ids == ("concept", "exercise", "goal", "step")
        assert all(node.state == "stale" for node in workspace.snapshot().nodes)
        assert workspace.snapshot().media_assets[0].state == "stale"


def test_digest_reports_media_assets_made_stale_by_reingest(
    workspace: SqliteWorkspace, tmp_path: Path
) -> None:
    (span,) = _ingest_lesson(workspace, tmp_path).spans
    for asset_id, evidence in (("b", (span.span_id,)), ("a", (span.span_id,)), ("c", ())):
        workspace.upsert_media_asset(
            DraftMediaAsset(id=asset_id, svg="<svg/>", source_span_ids=evidence, state="ready"),
            _key(asset_id),
        )
    source = tmp_path / "lesson.txt"
    source.write_text("Changed source", encoding="utf-8")
    workspace.ingest_sources(LocalSourceLoader().load(source), _key("reingest"))

    digest = workspace.digest(max_ids=1)
    assert (digest.total_media_assets, digest.stale_media_asset_count) == (3, 2)
    assert digest.stale_media_asset_ids == ("a",)
    assert digest.ids_truncated
    complete = workspace.digest(max_ids=2)
    assert complete.stale_media_asset_ids == ("a", "b")
    assert not complete.ids_truncated


@pytest.mark.parametrize(
    ("kind", "min_exercises", "required_aspects"),
    [("concept", 1, ()), ("exercise", 0, ("a",))],
)
def test_inventory_rejects_goal_requirements_for_other_kinds(
    kind: Literal["concept", "exercise"], min_exercises: int, required_aspects: tuple[str, ...]
) -> None:
    with pytest.raises(ValidationError, match="Only goals can require exercises or aspects"):
        TargetInventoryItem(
            target_id=kind,
            kind=kind,
            title=kind,
            min_exercises=min_exercises,
            required_aspects=required_aspects,
        )


@pytest.mark.parametrize("invalid", ["pre-ingestion", "empty", "duplicate", "no-docs", "no-root"])
def test_invalid_inventory_freeze_is_atomic(
    workspace: SqliteWorkspace, tmp_path: Path, invalid: str
) -> None:
    item = TargetInventoryItem(target_id="goal", kind="goal", title="Differentiate")
    items = (item,)
    if invalid == "no-docs":
        workspace.ingest_sources(
            SourceBundle(root_sha256="present", documents=(), spans=()), _key("empty-bundle")
        )
    elif invalid != "pre-ingestion":
        bundle = _ingest_lesson(workspace, tmp_path)
        if invalid == "no-root":
            workspace.ingest_sources(bundle.model_copy(update={"root_sha256": ""}), _key("no-root"))

    if invalid == "empty":
        items = ()
    elif invalid == "duplicate":
        items = (item, item.model_copy(update={"title": "Different title"}))
    before, ops = workspace.snapshot(), workspace.list_ops()
    with pytest.raises(InvalidReferenceError):
        workspace.freeze_inventory(items, _key("invalid-freeze"))
    assert workspace.snapshot() == before and workspace.list_ops() == ops
    assert not workspace.digest().inventory_frozen


@pytest.mark.parametrize("trigger", ["upstream", "source"])
def test_quarantine_preserves_staleness_after_clear(
    workspace: SqliteWorkspace, tmp_path: Path, trigger: str
) -> None:
    bundle = _ingest_lesson(workspace, tmp_path)
    (span,) = bundle.spans
    _seed_graph(workspace)
    _ready_nodes(workspace, "ready")
    workspace.freeze_inventory(
        (TargetInventoryItem(target_id="exercise", kind="exercise", title="Exercise"),),
        _key("freeze"),
    )
    evidence = (span.span_id,) if trigger == "source" else ()
    material = _material(span_ids=evidence)
    if trigger == "source":
        material = material.model_copy(update={"node_id": "step"})
        workspace.upsert_node(
            DraftNode(
                id="isolated", kind="page", title="Notes", state="ready", source_span_ids=evidence
            ),
            _key("isolated"),
        )
    workspace.upsert_material(material, _key("material"))
    workspace.upsert_check(_check(span_ids=evidence), _key("check"))
    assert workspace.digest().inventory_covered == 1

    # A check shares its quarantine ID with its step.
    item_ids = ("exercise", "step", material.id)
    if trigger == "source":
        item_ids += ("isolated",)
    for item_id in item_ids:
        workspace.quarantine_item(item_id, "review", _key(f"quarantine-{item_id}"))
    assert workspace.digest().inventory_covered == 0
    quarantined = workspace.snapshot()
    assert all(node.state == "ready" for node in quarantined.nodes)
    assert quarantined.materials[0].state == quarantined.checks[0].state == "ready"
    if trigger == "upstream":
        workspace.upsert_node(
            _goal().model_copy(update={"title": "Changed upstream"}), _key("updated-goal")
        )
    else:
        workspace.ingest_sources(bundle.model_copy(update={"spans": ()}), _key("removed-span"))
    after_mutation = workspace.snapshot()
    assert after_mutation.quarantined_ids == tuple(sorted(item_ids))
    assert after_mutation.materials[0].state == after_mutation.checks[0].state == "stale"
    for item_id in item_ids:
        workspace.clear_quarantine(item_id, _key(f"clear-{item_id}"))
    snapshot = workspace.snapshot()
    assert snapshot.quarantined_ids == ()
    assert snapshot.nodes == after_mutation.nodes
    assert snapshot.materials == after_mutation.materials
    assert snapshot.checks == after_mutation.checks
    stale_nodes = {node.id for node in snapshot.nodes if node.state == "stale"}
    assert stale_nodes == (
        {"concept", "exercise", "step"} if trigger == "upstream" else {"isolated"}
    )


def test_digest_caps_each_id_tuple_but_preserves_counts(
    workspace: SqliteWorkspace, tmp_path: Path
) -> None:
    _ingest_lesson(workspace, tmp_path)
    _seed_graph(workspace)
    _ready_nodes(workspace, "before-digest")
    inventory = []
    for label in ("c", "b", "a"):
        step_id = f"step-{label}"
        workspace.upsert_node(
            DraftNode(id=step_id, kind="check_step", title=label, state="stale"), _key(step_id)
        )
        workspace.upsert_material(
            _material().model_copy(update={"id": label, "state": "stale"}), _key(label)
        )
        workspace.upsert_check(
            _check().model_copy(update={"step_id": step_id, "state": "stale"}),
            _key(f"check-{label}"),
        )
        workspace.quarantine_item(label, "review", _key(f"quarantine-{label}"))
        inventory.append(TargetInventoryItem(target_id=label, kind="goal", title=label))
    inventory.append(TargetInventoryItem(target_id="goal", kind="goal", title="Differentiate"))
    workspace.freeze_inventory(tuple(inventory), _key("freeze"))
    workspace.upsert_material(_material(), _key("ready-material"))
    workspace.upsert_check(_check(), _key("ready-check"))

    digest = workspace.digest(max_ids=2)
    assert (digest.inventory_total, digest.inventory_covered) == (4, 1)
    assert (digest.total_nodes, digest.stale_node_count) == (7, 3)
    assert (digest.total_materials, digest.stale_material_count) == (4, 3)
    assert (digest.total_checks, digest.stale_check_count) == (4, 3)
    assert digest.quarantined_count == 3
    assert (
        digest.inventory_missing
        == digest.stale_material_ids
        == digest.quarantined_ids
        == ("a", "b")
    )
    assert digest.stale_node_ids == digest.stale_check_ids == ("step-a", "step-b")
    assert digest.ids_truncated
    assert not workspace.digest(max_ids=3).ids_truncated
    id_fields = (
        "inventory_missing",
        "stale_node_ids",
        "stale_material_ids",
        "stale_check_ids",
        "stale_media_asset_ids",
        "quarantined_ids",
    )
    zero = workspace.digest(max_ids=0)
    assert zero.ids_truncated
    assert all(getattr(zero, field) == () for field in id_fields)
    assert zero.model_dump(exclude=set(id_fields)) == digest.model_dump(exclude=set(id_fields))
    with pytest.raises(ValueError, match="max_ids"):
        workspace.digest(max_ids=-1)


def test_digest_default_caps_ids_at_twenty_five(workspace: SqliteWorkspace) -> None:
    for index in reversed(range(26)):
        item_id = f"item-{index:02}"
        workspace.quarantine_item(item_id, "review", _key(item_id))
    digest = workspace.digest()
    assert digest.quarantined_count == 26
    assert digest.quarantined_ids == tuple(f"item-{index:02}" for index in range(25))
    assert digest.ids_truncated


@pytest.mark.parametrize("field", ["task_id", "aspect_id"])
def test_draft_check_rejects_identity_in_rule_payload(field: str) -> None:
    check = _check().model_dump()
    check["aspect_id"] = "concept"
    check["rule_payload"] = {field: check[field]}
    with pytest.raises(ValidationError, match="outside rule_payload"):
        DraftCheck.model_validate(check)


@pytest.mark.parametrize("version", [2, True, 1.0])
def test_draft_check_rejects_invalid_rule_version(version: object) -> None:
    check = _check()
    assert check.rule_version == 1
    with pytest.raises(ValidationError, match="rule_version must be integer 1"):
        DraftCheck.model_validate(check.model_dump() | {"rule_version": version})


def test_quarantine_is_not_an_item_state() -> None:
    with pytest.raises(ValidationError, match="state"):
        DraftNode.model_validate(_goal().model_dump() | {"state": "quarantined"})


def test_transitive_prereq_edit_invalidates_check_via_target_fk(
    workspace: SqliteWorkspace,
) -> None:
    workspace.upsert_node(
        DraftNode(id="prereq", kind="concept", title="Algebra", state="ready"), _key("p")
    )
    workspace.upsert_node(_goal(), _key("g"))
    workspace.upsert_node(
        DraftNode(id="exercise", kind="exercise", title="Ex", state="ready"), _key("e")
    )
    workspace.upsert_node(
        DraftNode(id="step", kind="check_step", title="Step", state="ready"), _key("s")
    )
    workspace.upsert_edge(DraftEdge(src="goal", relation="requires", dst="prereq"), _key("req"))
    workspace.upsert_node(_goal().model_copy(update={"state": "ready"}), _key("g-ready"))
    workspace.upsert_check(_check(), _key("chk"))

    receipt = workspace.upsert_node(
        DraftNode(id="prereq", kind="concept", title="Linear Algebra", state="ready"),
        _key("p-edit"),
    )
    assert receipt.stale_node_ids == ("goal", "step")
    snapshot = workspace.snapshot()
    nodes = {node.id: node for node in snapshot.nodes}
    checks = {check.step_id: check for check in snapshot.checks}
    assert nodes["goal"].state == "stale"
    assert nodes["step"].state == "stale"
    assert checks["step"].state == "stale"


@pytest.mark.parametrize(
    ("filename", "content"),
    [
        ("course.md", "# Intro\nBody line.\n"),
        ("course.md", "Body line.\n"),
        ("course.txt", "Body line.\n"),
    ],
)
def test_line_shift_reingest_preserves_ready_state(
    workspace: SqliteWorkspace, tmp_path: Path, filename: str, content: str
) -> None:
    doc = tmp_path / filename
    doc.write_text(content, encoding="utf-8")
    loader = LocalSourceLoader()
    first = loader.load(doc)
    workspace.ingest_sources(first, _key("ingest-1"))
    span_id = first.spans[0].span_id
    workspace.upsert_node(
        DraftNode(id="goal", kind="goal", title="Intro", state="ready", source_span_ids=(span_id,)),
        _key("goal"),
    )

    doc.write_text("\n\n" + content, encoding="utf-8")
    second = loader.load(doc)
    assert second.spans[0].span_id == span_id
    assert second.spans[0].locator != first.spans[0].locator
    receipt = workspace.ingest_sources(second, _key("ingest-2"))
    assert receipt.stale_node_ids == ()
    assert workspace.snapshot().nodes[0].state == "ready"
