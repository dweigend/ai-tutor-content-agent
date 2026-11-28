"""Transactional SQLite persistence for one course workspace."""

from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter, deque
from collections.abc import Callable, Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from hashlib import sha256
from math import fsum
from pathlib import Path
from threading import RLock

from pydantic import BaseModel

from ..sources.contracts import SourceBundle, SourceDocument, SourceSpan
from ._coverage import inventory_missing
from ._schema import initialize_schema
from .contracts import (
    BudgetLedgerEntry,
    BudgetSummary,
    ConcurrencyConflictError,
    DraftAlias,
    DraftCheck,
    DraftEdge,
    DraftMaterial,
    DraftMediaAsset,
    DraftNode,
    DraftPracticeFamily,
    IdempotencyConflictError,
    InvalidReferenceError,
    InventoryAlreadyFrozenError,
    JsonValue,
    MutationReceipt,
    NotFoundError,
    OpKey,
    OpRecord,
    TargetInventory,
    TargetInventoryItem,
    VerificationStamp,
    WorkspaceDigest,
    WorkspaceError,
    WorkspaceSnapshot,
    _component_order,
    draft_content_sha256,
)

type _Mutation = Callable[[], tuple[str, ...]]
type _VersionedDraft = DraftNode | DraftMaterial | DraftCheck
type _DraftReader = Callable[[], _VersionedDraft | DraftMediaAsset | None]


def _payload_sha(
    op_name: str,
    payload: JsonValue,
    order: tuple[str, ...],
    base_revision: int | None,
    expected_content_sha256: str | None,
) -> str:
    envelope = [op_name, payload, order, base_revision, expected_content_sha256]
    canonical = json.dumps(envelope, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(canonical.encode("utf-8")).hexdigest()


def _same_draft(previous: _VersionedDraft, draft: _VersionedDraft, *exclude: str) -> bool:
    return previous.model_dump(exclude={"revision", *exclude}) == draft.model_dump(
        exclude={"revision", *exclude}
    ) and (
        not isinstance(previous, DraftCheck)
        or not isinstance(draft, DraftCheck)
        or _component_order(previous) == _component_order(draft)
    )


def _revision_for(draft: _VersionedDraft, previous: _VersionedDraft | None) -> int:
    return 1 if previous is None else previous.revision + int(not _same_draft(previous, draft))


_LINE_RANGE_SUFFIX = re.compile(r"(?:^| · )L[0-9]+-L[0-9]+(?:#[0-9]+)?$")


def _semantic_locator(span: SourceSpan) -> str:
    if span.format in {"markdown", "text"}:
        return _LINE_RANGE_SUFFIX.sub("", span.locator)
    return span.locator


def _span_content(span: SourceSpan | None) -> tuple[str, ...] | None:
    if span is None:
        return None
    return (
        span.doc_id,
        span.relative_path,
        span.format,
        _semantic_locator(span),
        span.text,
        span.text_sha256,
    )


def _now() -> datetime:
    return datetime.now(UTC)


class SqliteWorkspace:
    """Persist a draft, source inventory, and operation history for one course."""

    def __init__(self, db_path: Path, course_id: str) -> None:
        """Open or initialize a workspace and check the stored course identity."""
        self._lock = RLock()
        self._db = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        try:
            self._db.execute("PRAGMA busy_timeout=5000")
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA foreign_keys=ON")
            self._db.execute("PRAGMA synchronous=NORMAL")
            initialize_schema(self._db)
            with self._transaction(write=True):
                self._db.execute(
                    "INSERT OR IGNORE INTO workspace (singleton, course_id) VALUES (1, ?)",
                    (course_id,),
                )
                if self._metadata()["course_id"] != course_id:
                    raise WorkspaceError("Workspace belongs to a different course")
        except BaseException:
            self._db.close()
            raise

    def __enter__(self) -> SqliteWorkspace:
        """Return the open workspace."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: object,
    ) -> None:
        """Close the workspace."""
        self.close()

    def close(self) -> None:
        """Close the SQLite connection."""
        with self._lock:
            self._db.close()

    @contextmanager
    def _transaction(self, *, write: bool = False) -> Generator[None]:
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            try:
                yield
                self._db.commit()
            except sqlite3.IntegrityError as exc:
                self._db.rollback()
                raise WorkspaceError(str(exc)) from exc
            except BaseException:
                self._db.rollback()
                raise

    def _metadata(self) -> sqlite3.Row:
        row = self._db.execute("SELECT * FROM workspace WHERE singleton = 1").fetchone()
        if row is None:
            raise WorkspaceError("Workspace metadata is missing")
        return row

    def _models[T: BaseModel](
        self,
        model: type[T],
        sql: str,
        params: tuple[str | int | None, ...] = (),
    ) -> tuple[T, ...]:
        return tuple(model.model_validate_json(row[0]) for row in self._db.execute(sql, params))

    def _model[T: BaseModel](
        self,
        model: type[T],
        sql: str,
        key: str,
    ) -> T | None:
        row = self._db.execute(sql, (key,)).fetchone()
        return None if row is None else model.model_validate_json(row[0])

    def _mutate(
        self,
        op_key: OpKey,
        op_name: str,
        payload: JsonValue,
        apply: _Mutation,
        result: dict[str, JsonValue],
        *,
        order: tuple[str, ...] = (),
        base_revision: int | None = None,
        expected_content_sha256: str | None = None,
        read_current_draft: _DraftReader | None = None,
    ) -> MutationReceipt:
        key = op_key.canonical
        digest = _payload_sha(op_name, payload, order, base_revision, expected_content_sha256)
        with self._transaction(write=True):
            record = self._db.execute("SELECT * FROM ops_log WHERE op_key = ?", (key,)).fetchone()
            if record is not None:
                if record["op_name"] != op_name or record["payload_sha256"] != digest:
                    raise IdempotencyConflictError(
                        f"Different operation already recorded for {key}"
                    )
                receipt = MutationReceipt.model_validate_json(record["result_json"])
                return receipt.model_copy(update={"replayed": True})
            self._check_preconditions(base_revision, expected_content_sha256, read_current_draft)
            stale = apply()
            revision = self._db.execute(
                "UPDATE workspace SET revision = revision + 1 "
                "WHERE singleton = 1 RETURNING revision"
            ).fetchone()[0]
            receipt = MutationReceipt(
                op_key=key,
                workspace_revision=revision,
                replayed=False,
                stale_node_ids=stale,
                result=result,
            )
            self._db.execute(
                """INSERT INTO ops_log
                (op_key, op_name, payload_sha256, workspace_revision, result_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)""",
                (key, op_name, digest, revision, receipt.model_dump_json(), _now().isoformat()),
            )
            return receipt

    def _check_preconditions(
        self,
        base_revision: int | None,
        expected_content_sha256: str | None,
        read_current_draft: _DraftReader | None,
    ) -> None:
        if base_revision is not None and self._metadata()["revision"] != base_revision:
            raise ConcurrencyConflictError(f"Workspace revision has changed since {base_revision}")
        if expected_content_sha256 is not None:
            assert read_current_draft is not None
            draft = read_current_draft()
            if draft is None or draft_content_sha256(draft) != expected_content_sha256:
                raise ConcurrencyConflictError("Draft content is missing or has changed")

    def _validate_nodes(self, *node_ids: str) -> None:
        for node_id in node_ids:
            if self._db.execute("SELECT 1 FROM nodes WHERE id = ?", (node_id,)).fetchone() is None:
                raise InvalidReferenceError(f"Unknown draft node: {node_id}")

    def _validate_spans(self, span_ids: tuple[str, ...]) -> None:
        for span_id in span_ids:
            if (
                self._db.execute(
                    "SELECT 1 FROM source_spans WHERE span_id = ?", (span_id,)
                ).fetchone()
                is None
            ):
                raise InvalidReferenceError(f"Unknown source span: {span_id}")

    def ingest_sources(
        self,
        bundle: SourceBundle,
        op_key: OpKey,
        *,
        base_revision: int | None = None,
    ) -> MutationReceipt:
        """Replace the active source bundle and mark affected drafts stale."""

        def apply() -> tuple[str, ...]:
            documents = {document.doc_id: document for document in bundle.documents}
            incoming: dict[str, SourceSpan] = {}
            for span in bundle.spans:
                document = documents.get(span.doc_id)
                if document is None or (span.relative_path, span.format) != (
                    document.relative_path,
                    document.format,
                ):
                    raise InvalidReferenceError(f"Invalid document for span: {span.span_id}")
                if sha256(span.text.encode("utf-8")).hexdigest() != span.text_sha256:
                    raise InvalidReferenceError(f"Invalid text hash for span: {span.span_id}")
                if span.span_id in incoming:
                    raise InvalidReferenceError(f"Duplicate source span ID: {span.span_id}")
                incoming[span.span_id] = span
            changed = {
                span.span_id
                for span in self._models(SourceSpan, "SELECT data FROM source_spans")
                if _span_content(span) != _span_content(incoming.get(span.span_id))
            }
            self._db.execute("DELETE FROM source_documents")
            self._db.executemany(
                "INSERT INTO source_documents (doc_id, relative_path, data) VALUES (?, ?, ?)",
                (
                    (doc.doc_id, doc.relative_path, doc.model_dump_json())
                    for doc in bundle.documents
                ),
            )
            self._db.executemany(
                "INSERT INTO source_spans (span_id, doc_id, ordinal, data) VALUES (?, ?, ?, ?)",
                (
                    (span.span_id, span.doc_id, index, span.model_dump_json())
                    for index, span in enumerate(bundle.spans)
                ),
            )
            self._db.execute(
                "UPDATE workspace SET source_root_sha256 = ? WHERE singleton = 1",
                (bundle.root_sha256,),
            )
            return self._invalidate_sources(changed) if changed else ()

        return self._mutate(
            op_key,
            "ingest_sources",
            bundle.model_dump(mode="json"),
            apply,
            {"source_root_sha256": bundle.root_sha256, "source_span_count": len(bundle.spans)},
            base_revision=base_revision,
        )

    def freeze_inventory(
        self,
        items: tuple[TargetInventoryItem, ...],
        op_key: OpKey,
        *,
        base_revision: int | None = None,
    ) -> MutationReceipt:
        """Pin the required targets to the current source root."""

        def apply() -> tuple[str, ...]:
            metadata = self._metadata()
            if metadata["inventory_frozen_at"] is not None:
                raise InventoryAlreadyFrozenError("Target inventory is already frozen")
            if not items:
                raise InvalidReferenceError("Target inventory requires at least one item")
            if (
                not metadata["source_root_sha256"]
                or self._db.execute("SELECT 1 FROM source_documents LIMIT 1").fetchone() is None
            ):
                raise InvalidReferenceError("Ingest source documents before freezing inventory")
            if len({item.target_id for item in items}) != len(items):
                raise InvalidReferenceError("Duplicate target ID in inventory")
            for item in items:
                self._validate_spans(item.required_source_span_ids)
            self._db.executemany(
                "INSERT INTO target_inventory (target_id, ordinal, data) VALUES (?, ?, ?)",
                (
                    (item.target_id, index, item.model_dump_json())
                    for index, item in enumerate(items)
                ),
            )
            self._db.execute(
                """UPDATE workspace SET inventory_frozen_at = ?,
                inventory_source_root_sha256 = source_root_sha256 WHERE singleton = 1""",
                (_now().isoformat(),),
            )
            return ()

        return self._mutate(
            op_key,
            "freeze_inventory",
            [item.model_dump(mode="json") for item in items],
            apply,
            {"inventory_total": len(items)},
            base_revision=base_revision,
        )

    def upsert_node(
        self,
        node: DraftNode,
        op_key: OpKey,
        *,
        base_revision: int | None = None,
        expected_content_sha256: str | None = None,
    ) -> MutationReceipt:
        """Store a node and mark its dependents stale if its content changed."""

        def apply() -> tuple[str, ...]:
            self._validate_spans(node.source_span_ids)
            previous = self._model(DraftNode, "SELECT data FROM nodes WHERE id = ?", node.id)
            saved = node.model_copy(update={"revision": _revision_for(node, previous)})
            self._db.execute(
                """INSERT INTO nodes (id, data) VALUES (?, ?)
                ON CONFLICT(id) DO UPDATE SET data = excluded.data""",
                (node.id, saved.model_dump_json()),
            )
            if previous is not None and not _same_draft(previous, node, "state"):
                self._stale_children(node.id)
                return self._stale_node_dependents(node.id)
            return ()

        return self._mutate(
            op_key,
            "upsert_node",
            node.model_dump(mode="json"),
            apply,
            {"node_id": node.id},
            base_revision=base_revision,
            expected_content_sha256=expected_content_sha256,
            read_current_draft=lambda: self._model(
                DraftNode, "SELECT data FROM nodes WHERE id = ?", node.id
            ),
        )

    def delete_node(
        self,
        node_id: str,
        op_key: OpKey,
        *,
        base_revision: int | None = None,
        expected_content_sha256: str | None = None,
    ) -> MutationReceipt:
        """Delete a node while leaving its frozen inventory entry in place."""

        def apply() -> tuple[str, ...]:
            if self._db.execute("SELECT 1 FROM nodes WHERE id = ?", (node_id,)).fetchone() is None:
                raise NotFoundError(f"Unknown draft node: {node_id}")
            stale = self._stale_node_dependents(node_id)
            self._db.execute("DELETE FROM nodes WHERE id = ?", (node_id,))
            return stale

        return self._mutate(
            op_key,
            "delete_node",
            node_id,
            apply,
            {"node_id": node_id},
            base_revision=base_revision,
            expected_content_sha256=expected_content_sha256,
            read_current_draft=lambda: self._model(
                DraftNode, "SELECT data FROM nodes WHERE id = ?", node_id
            ),
        )

    def upsert_edge(
        self,
        edge: DraftEdge,
        op_key: OpKey,
        *,
        base_revision: int | None = None,
    ) -> MutationReceipt:
        """Store an edge between existing draft nodes."""

        def apply() -> tuple[str, ...]:
            self._validate_nodes(edge.src, edge.dst)
            cursor = self._db.execute(
                "INSERT OR IGNORE INTO edges (src, relation, dst) VALUES (?, ?, ?)",
                (edge.src, edge.relation, edge.dst),
            )
            if cursor.rowcount > 0:
                return self._stale_edge_dependents(edge)
            return ()

        payload = edge.model_dump(mode="json")
        return self._mutate(
            op_key,
            "upsert_edge",
            payload,
            apply,
            payload,
            base_revision=base_revision,
        )

    def delete_edge(
        self,
        edge: DraftEdge,
        op_key: OpKey,
        *,
        base_revision: int | None = None,
    ) -> MutationReceipt:
        """Remove a draft edge."""

        def apply() -> tuple[str, ...]:
            key = (edge.src, edge.relation, edge.dst)
            if (
                self._db.execute(
                    "SELECT 1 FROM edges WHERE src = ? AND relation = ? AND dst = ?", key
                ).fetchone()
                is None
            ):
                raise NotFoundError(f"Unknown draft edge: {edge.src} {edge.relation} {edge.dst}")
            stale = self._stale_edge_dependents(edge)
            self._db.execute("DELETE FROM edges WHERE src = ? AND relation = ? AND dst = ?", key)
            return stale

        payload = edge.model_dump(mode="json")
        return self._mutate(
            op_key,
            "delete_edge",
            payload,
            apply,
            payload,
            base_revision=base_revision,
        )

    def upsert_material(
        self,
        material: DraftMaterial,
        op_key: OpKey,
        *,
        base_revision: int | None = None,
        expected_content_sha256: str | None = None,
    ) -> MutationReceipt:
        """Store draft text and mark downstream drafts stale when text changes."""

        def apply() -> tuple[str, ...]:
            self._validate_nodes(material.node_id)
            self._validate_spans(material.source_span_ids)
            previous = self._model(
                DraftMaterial,
                "SELECT data FROM materials WHERE id = ?",
                material.id,
            )
            saved = material.model_copy(update={"revision": _revision_for(material, previous)})
            self._db.execute(
                """INSERT INTO materials (id, node_id, data) VALUES (?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET node_id = excluded.node_id, data = excluded.data""",
                (material.id, material.node_id, saved.model_dump_json()),
            )
            if previous is not None and not _same_draft(previous, material, "state"):
                return self._mark_stale((previous.node_id, material.node_id))
            return ()

        return self._mutate(
            op_key,
            "upsert_material",
            material.model_dump(mode="json"),
            apply,
            {"material_id": material.id},
            base_revision=base_revision,
            expected_content_sha256=expected_content_sha256,
            read_current_draft=lambda: self._model(
                DraftMaterial, "SELECT data FROM materials WHERE id = ?", material.id
            ),
        )

    def upsert_alias(
        self,
        alias: DraftAlias,
        op_key: OpKey,
        *,
        base_revision: int | None = None,
    ) -> MutationReceipt:
        """Associate a search term with an existing draft node."""

        def apply() -> tuple[str, ...]:
            self._validate_nodes(alias.node_id)
            self._db.execute(
                "INSERT OR IGNORE INTO aliases (term, node_id) VALUES (?, ?)",
                (alias.term, alias.node_id),
            )
            return ()

        payload = alias.model_dump(mode="json")
        return self._mutate(
            op_key,
            "upsert_alias",
            payload,
            apply,
            payload,
            base_revision=base_revision,
        )

    def upsert_practice_family(
        self,
        family: DraftPracticeFamily,
        op_key: OpKey,
        *,
        base_revision: int | None = None,
    ) -> MutationReceipt:
        """Assign a practice family to an existing draft exercise."""

        def apply() -> tuple[str, ...]:
            self._validate_nodes(family.task_id)
            self._db.execute(
                """INSERT INTO practice_families (task_id, data) VALUES (?, ?)
                ON CONFLICT(task_id) DO UPDATE SET data = excluded.data""",
                (family.task_id, family.model_dump_json()),
            )
            return ()

        payload = family.model_dump(mode="json")
        return self._mutate(
            op_key,
            "upsert_practice_family",
            payload,
            apply,
            payload,
            base_revision=base_revision,
        )

    def upsert_media_asset(
        self,
        asset: DraftMediaAsset,
        op_key: OpKey,
        *,
        base_revision: int | None = None,
        expected_content_sha256: str | None = None,
    ) -> MutationReceipt:
        """Store a draft SVG asset with source references."""

        def apply() -> tuple[str, ...]:
            self._validate_spans(asset.source_span_ids)
            self._db.execute(
                """INSERT INTO media_assets (id, data) VALUES (?, ?)
                ON CONFLICT(id) DO UPDATE SET data = excluded.data""",
                (asset.id, asset.model_dump_json()),
            )
            return ()

        return self._mutate(
            op_key,
            "upsert_media_asset",
            asset.model_dump(mode="json"),
            apply,
            {"asset_id": asset.id},
            base_revision=base_revision,
            expected_content_sha256=expected_content_sha256,
            read_current_draft=lambda: self._model(
                DraftMediaAsset, "SELECT data FROM media_assets WHERE id = ?", asset.id
            ),
        )

    def upsert_check(
        self,
        check: DraftCheck,
        op_key: OpKey,
        *,
        base_revision: int | None = None,
        expected_content_sha256: str | None = None,
    ) -> MutationReceipt:
        """Store a grading rule while preserving positional component order."""

        def apply() -> tuple[str, ...]:
            self._validate_nodes(check.step_id, check.target_id, check.task_id)
            if check.aspect_id is not None:
                self._validate_nodes(check.aspect_id)
            self._validate_spans(check.source_span_ids)
            previous = self._model(
                DraftCheck,
                "SELECT data FROM checks WHERE step_id = ?",
                check.step_id,
            )
            saved = check.model_copy(update={"revision": _revision_for(check, previous)})
            self._db.execute(
                """INSERT INTO checks (step_id, target_id, task_id, aspect_id, data)
                VALUES (?, ?, ?, ?, ?) ON CONFLICT(step_id) DO UPDATE SET
                target_id = excluded.target_id, task_id = excluded.task_id,
                aspect_id = excluded.aspect_id, data = excluded.data""",
                (
                    check.step_id,
                    check.target_id,
                    check.task_id,
                    check.aspect_id,
                    saved.model_dump_json(),
                ),
            )
            if previous is not None and not _same_draft(previous, check, "state"):
                return self._mark_stale((check.step_id,))
            return ()

        return self._mutate(
            op_key,
            "upsert_check",
            check.model_dump(mode="json"),
            apply,
            {"step_id": check.step_id},
            order=_component_order(check),
            base_revision=base_revision,
            expected_content_sha256=expected_content_sha256,
            read_current_draft=lambda: self._model(
                DraftCheck, "SELECT data FROM checks WHERE step_id = ?", check.step_id
            ),
        )

    def _stale_edge_dependents(self, edge: DraftEdge) -> tuple[str, ...]:
        dependent = edge.dst if edge.relation == "contains" else edge.src
        return self._mark_stale((dependent,), include_roots=True)

    def _stale_node_dependents(self, node_id: str) -> tuple[str, ...]:
        return self._mark_stale((node_id,))

    def _dependent_nodes(self, roots: tuple[str, ...]) -> set[str]:
        visited = set(roots)
        queue = deque(sorted(visited))
        while queue:
            node_id = queue.popleft()
            dependents = self._db.execute(
                """SELECT dst FROM edges WHERE src = ? AND relation = 'contains'
                UNION
                SELECT src FROM edges WHERE dst = ?
                    AND relation IN ('requires', 'targets', 'targets_aspect', 'aspect_of')
                UNION
                SELECT step_id FROM checks WHERE target_id = ? OR task_id = ? OR aspect_id = ?
                ORDER BY 1""",
                (node_id, node_id, node_id, node_id, node_id),
            )
            for (dependent_id,) in dependents:
                if dependent_id not in visited:
                    visited.add(dependent_id)
                    queue.append(dependent_id)
        return visited

    def _flag_draft(self, table: str, column: str, item_id: str, draft: _VersionedDraft) -> None:
        updated = draft.model_copy(update={"state": "stale", "revision": draft.revision + 1})
        self._db.execute(
            f"UPDATE {table} SET data = ? WHERE {column} = ?", (updated.model_dump_json(), item_id)
        )

    def _mark_stale(
        self,
        roots: tuple[str, ...],
        *,
        include_roots: bool = False,
        exclude_node_id: str | None = None,
    ) -> tuple[str, ...]:
        dependent = self._dependent_nodes(roots)
        if not include_roots:
            dependent.difference_update(roots)
        if exclude_node_id is not None:
            dependent.discard(exclude_node_id)
        affected: list[str] = []
        for node_id in sorted(dependent):
            node = self._model(DraftNode, "SELECT data FROM nodes WHERE id = ?", node_id)
            if node is None:
                continue
            affected.append(node_id)
            if node.state != "stale":
                self._flag_draft("nodes", "id", node_id, node)
            self._stale_children(node_id)
        return tuple(affected)

    def _stale_children(self, node_id: str) -> None:
        materials = self._models(
            DraftMaterial,
            "SELECT data FROM materials WHERE node_id = ?",
            (node_id,),
        )
        for material in materials:
            if material.state != "stale":
                self._flag_draft("materials", "id", material.id, material)
        check = self._model(DraftCheck, "SELECT data FROM checks WHERE step_id = ?", node_id)
        if check is not None and check.state != "stale":
            self._flag_draft("checks", "step_id", node_id, check)

    def _invalidate_sources(self, changed: set[str]) -> tuple[str, ...]:
        invalid_nodes = tuple(
            node.id
            for node in self._models(DraftNode, "SELECT data FROM nodes")
            if changed.intersection(node.source_span_ids)
        )
        roots: set[str] = set()
        for material in self._models(DraftMaterial, "SELECT data FROM materials"):
            if changed.intersection(material.source_span_ids):
                if material.state != "stale":
                    self._flag_draft("materials", "id", material.id, material)
                roots.add(material.node_id)
        for check in self._models(DraftCheck, "SELECT data FROM checks"):
            if changed.intersection(check.source_span_ids):
                if check.state != "stale":
                    self._flag_draft("checks", "step_id", check.step_id, check)
                roots.add(check.step_id)
        for asset in self._models(DraftMediaAsset, "SELECT data FROM media_assets"):
            if asset.state != "stale" and changed.intersection(asset.source_span_ids):
                stale_asset = asset.model_copy(update={"state": "stale"})
                self._db.execute(
                    "UPDATE media_assets SET data = ? WHERE id = ?",
                    (stale_asset.model_dump_json(), asset.id),
                )
        return tuple(
            sorted(
                set(self._mark_stale(invalid_nodes, include_roots=True))
                | set(self._mark_stale(tuple(roots)))
            )
        )

    def quarantine_item(
        self,
        item_id: str,
        reason: str,
        op_key: OpKey,
        *,
        base_revision: int | None = None,
    ) -> MutationReceipt:
        """Record a quarantine marker for a draft item or pending target."""

        def apply() -> tuple[str, ...]:
            self._db.execute(
                """INSERT INTO quarantine (item_id, reason, created_at, active)
                VALUES (?, ?, ?, 1) ON CONFLICT(item_id) DO UPDATE SET
                reason = excluded.reason, created_at = excluded.created_at, active = 1""",
                (item_id, reason, _now().isoformat()),
            )
            return ()

        return self._mutate(
            op_key,
            "quarantine_item",
            {"item_id": item_id, "reason": reason},
            apply,
            {"item_id": item_id},
            base_revision=base_revision,
        )

    def clear_quarantine(
        self,
        item_id: str,
        op_key: OpKey,
        *,
        base_revision: int | None = None,
    ) -> MutationReceipt:
        """Clear an explicit quarantine marker."""

        def apply() -> tuple[str, ...]:
            cursor = self._db.execute(
                "UPDATE quarantine SET active = 0 WHERE item_id = ?", (item_id,)
            )
            if cursor.rowcount == 0:
                raise NotFoundError(f"Unknown quarantine record: {item_id}")
            return ()

        return self._mutate(
            op_key,
            "clear_quarantine",
            item_id,
            apply,
            {"item_id": item_id},
            base_revision=base_revision,
        )

    def _quarantined(self) -> set[str]:
        return {
            row[0] for row in self._db.execute("SELECT item_id FROM quarantine WHERE active = 1")
        }

    def record_verification(
        self,
        verification_id: str,
        workspace_revision: int,
        passed: bool,
        staged_dir: str,
        report_json: str,
    ) -> VerificationStamp:
        """Record the current staging attempt without changing the draft revision."""
        stamp = VerificationStamp(
            verification_id=verification_id,
            workspace_revision=workspace_revision,
            passed=passed,
            staged_dir=staged_dir,
            report_json=report_json,
            created_at=_now(),
        )
        with self._transaction(write=True):
            if workspace_revision > self._metadata()["revision"]:
                raise InvalidReferenceError(f"Unknown workspace revision: {workspace_revision}")
            recorded = self._db.execute(
                """INSERT INTO verification (verification_id, data) VALUES (?, ?)
                ON CONFLICT(verification_id) DO UPDATE SET seq = excluded.seq, data = excluded.data
                WHERE json_extract(verification.data, '$.workspace_revision') =
                    json_extract(excluded.data, '$.workspace_revision')
                AND json_extract(verification.data, '$.passed') =
                    json_extract(excluded.data, '$.passed')""",
                (verification_id, stamp.model_dump_json()),
            )
            if recorded.rowcount != 1:
                raise InvalidReferenceError("Verification ID is bound to a different result")
        return stamp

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
        """Append model usage without changing the draft revision."""
        entry = BudgetLedgerEntry(
            seq=1,
            job_id=job_id,
            run_id=run_id,
            role=role,
            model_id=model_id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            requests=requests,
            estimated_usd=estimated_usd,
            created_at=_now(),
        )
        with self._transaction(write=True):
            row = self._db.execute(
                """INSERT INTO budget_ledger
                (job_id, run_id, role, model_id, input_tokens, output_tokens, requests,
                 estimated_usd, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) RETURNING seq""",
                (
                    job_id,
                    run_id,
                    role,
                    model_id,
                    input_tokens,
                    output_tokens,
                    requests,
                    estimated_usd,
                    entry.created_at.isoformat(),
                ),
            ).fetchone()
            return entry.model_copy(update={"seq": row[0]})

    def _budget(self) -> BudgetSummary:
        rows = self._db.execute(
            """SELECT role, sum(requests), sum(input_tokens), sum(output_tokens), sum(estimated_usd)
            FROM budget_ledger GROUP BY role ORDER BY role"""
        ).fetchall()
        return BudgetSummary(
            total_requests=sum(row[1] for row in rows),
            total_input_tokens=sum(row[2] for row in rows),
            total_output_tokens=sum(row[3] for row in rows),
            total_estimated_usd=fsum(row[4] for row in rows),
            requests_by_role={row[0]: row[1] for row in rows},
        )

    def get_span(self, span_id: str) -> SourceSpan:
        """Read one source span or raise a typed error."""
        with self._transaction():
            span = self._model(
                SourceSpan, "SELECT data FROM source_spans WHERE span_id = ?", span_id
            )
            if span is None:
                raise NotFoundError(f"Unknown source span: {span_id}")
            return span

    def list_spans(
        self,
        doc_id: str | None = None,
        *,
        offset: int = 0,
        limit: int = -1,
    ) -> tuple[SourceSpan, ...]:
        """Read spans in bundle order, optionally restricted to one document."""
        with self._transaction():
            if doc_id is None:
                return self._models(
                    SourceSpan,
                    "SELECT data FROM source_spans ORDER BY ordinal LIMIT ? OFFSET ?",
                    (limit, offset),
                )
            return self._models(
                SourceSpan,
                "SELECT data FROM source_spans WHERE doc_id = ? ORDER BY ordinal LIMIT ? OFFSET ?",
                (doc_id, limit, offset),
            )

    def list_ops(self, after_seq: int = 0) -> tuple[OpRecord, ...]:
        """Read the operations written after a sequence number."""
        with self._transaction():
            rows = self._db.execute(
                "SELECT * FROM ops_log WHERE seq > ? ORDER BY seq",
                (after_seq,),
            )
            return tuple(
                OpRecord.model_validate(
                    dict(row) | {"created_at": datetime.fromisoformat(row["created_at"])}
                )
                for row in rows
            )

    def _inventory(self, metadata: sqlite3.Row) -> TargetInventory | None:
        frozen_at = metadata["inventory_frozen_at"]
        if frozen_at is None:
            return None
        return TargetInventory(
            course_id=metadata["course_id"],
            frozen_at=datetime.fromisoformat(frozen_at),
            source_root_sha256=metadata["inventory_source_root_sha256"],
            items=self._models(
                TargetInventoryItem, "SELECT data FROM target_inventory ORDER BY ordinal"
            ),
        )

    def _edges(self) -> tuple[DraftEdge, ...]:
        return tuple(
            DraftEdge.model_validate(dict(row))
            for row in self._db.execute(
                "SELECT src, relation, dst FROM edges ORDER BY src, relation, dst"
            )
        )

    def _snapshot(self) -> WorkspaceSnapshot:
        meta = self._metadata()
        return WorkspaceSnapshot(
            course_id=meta["course_id"],
            workspace_revision=meta["revision"],
            source_root_sha256=meta["source_root_sha256"],
            inventory=self._inventory(meta),
            documents=self._models(
                SourceDocument,
                "SELECT data FROM source_documents ORDER BY relative_path",
            ),
            spans=self._models(SourceSpan, "SELECT data FROM source_spans ORDER BY ordinal"),
            nodes=self._models(DraftNode, "SELECT data FROM nodes ORDER BY id"),
            edges=self._edges(),
            materials=self._models(DraftMaterial, "SELECT data FROM materials ORDER BY id"),
            aliases=tuple(
                DraftAlias.model_validate(dict(row))
                for row in self._db.execute(
                    "SELECT term, node_id FROM aliases ORDER BY term, node_id"
                )
            ),
            practice_families=self._models(
                DraftPracticeFamily,
                "SELECT data FROM practice_families ORDER BY task_id",
            ),
            media_assets=self._models(DraftMediaAsset, "SELECT data FROM media_assets ORDER BY id"),
            checks=self._models(DraftCheck, "SELECT data FROM checks ORDER BY step_id"),
            quarantined_ids=tuple(sorted(self._quarantined())),
        )

    def snapshot(self) -> WorkspaceSnapshot:
        """Read the complete draft under a consistent SQLite read transaction."""
        with self._transaction():
            return self._snapshot()

    def _draft_status(
        self, table: str, id_column: str, max_ids: int
    ) -> tuple[int, int, tuple[str, ...]]:
        stale = "json_extract(data, '$.state') = 'stale'"
        total, stale_count = self._db.execute(
            f"SELECT count(*), count(*) FILTER (WHERE {stale}) FROM {table}"
        ).fetchone()
        ids = tuple(
            row[0]
            for row in self._db.execute(
                f"SELECT {id_column} FROM {table} WHERE {stale} ORDER BY {id_column} LIMIT ?",
                (min(stale_count, max_ids),),
            )
        )
        return total, stale_count, ids

    def digest(self, *, max_ids: int = 25) -> WorkspaceDigest:
        """Summarize coverage, stale drafts, verification, and usage."""
        if max_ids < 0:
            raise ValueError("max_ids must be non-negative")
        with self._transaction():
            meta = self._metadata()
            inventory = self._inventory(meta)
            nodes = self._models(DraftNode, "SELECT data FROM nodes ORDER BY id")
            excluded = self._quarantined()
            span_ids = {row[0] for row in self._db.execute("SELECT span_id FROM source_spans")}
            missing = (
                inventory_missing(
                    inventory,
                    span_ids,
                    {node.id: node for node in nodes if node.id not in excluded},
                    self._edges(),
                )
                if inventory is not None
                else ()
            )
            total = len(inventory.items) if inventory is not None else 0
            latest = self._models(
                VerificationStamp,
                "SELECT data FROM verification ORDER BY seq DESC LIMIT 1",
            )
            stamp = latest[0] if latest else None
            stale_nodes = tuple(n.id for n in nodes if n.state == "stale")
            total_materials, stale_material_count, stale_materials = self._draft_status(
                "materials", "id", max_ids
            )
            total_checks, stale_check_count, stale_checks = self._draft_status(
                "checks", "step_id", max_ids
            )
            total_media_assets, stale_media_asset_count, stale_media_asset_ids = self._draft_status(
                "media_assets", "id", max_ids
            )
            return WorkspaceDigest(
                course_id=meta["course_id"],
                workspace_revision=meta["revision"],
                source_span_count=len(span_ids),
                inventory_frozen=inventory is not None,
                inventory_total=total,
                inventory_covered=total - len(missing),
                inventory_missing=missing[:max_ids],
                node_counts=dict(Counter(n.kind for n in nodes)),
                total_nodes=len(nodes),
                stale_node_count=len(stale_nodes),
                stale_node_ids=stale_nodes[:max_ids],
                total_materials=total_materials,
                stale_material_count=stale_material_count,
                stale_material_ids=stale_materials,
                total_checks=total_checks,
                stale_check_count=stale_check_count,
                stale_check_ids=stale_checks,
                total_media_assets=total_media_assets,
                stale_media_asset_count=stale_media_asset_count,
                stale_media_asset_ids=stale_media_asset_ids,
                quarantined_count=len(excluded),
                quarantined_ids=tuple(sorted(excluded)[:max_ids]),
                ids_truncated=max(
                    len(missing),
                    len(stale_nodes),
                    stale_material_count,
                    stale_check_count,
                    stale_media_asset_count,
                    len(excluded),
                )
                > max_ids,
                op_count=self._db.execute("SELECT count(*) FROM ops_log").fetchone()[0],
                latest_verification_id=stamp.verification_id if stamp is not None else None,
                latest_verification_passed=stamp.passed if stamp is not None else None,
                latest_verification_matches_revision=(
                    stamp is not None
                    and stamp.passed
                    and stamp.workspace_revision == meta["revision"]
                ),
                budget=self._budget(),
            )
