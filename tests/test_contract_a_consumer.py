import json
from contextlib import closing
from pathlib import Path

import pytest
from ai_tutor_core.course.grader import SqliteCheckGrader
from ai_tutor_core.course.manifest import BundleManifest
from ai_tutor_core.course.material import SqliteCourseMaterialReader
from ai_tutor_core.tutor.errors import NotFound
from ai_tutor_core.tutor.types import (
    CourseContext,
    EvidenceScope,
    EvidenceVerdict,
    HelpLevel,
    PracticeContext,
    ViewContext,
)

from ai_tutor_content_agent.bundle.compiler import ContractABundleCompiler
from ai_tutor_content_agent.sources.loader import LocalSourceLoader
from ai_tutor_content_agent.workspace.contracts import (
    DraftAlias,
    DraftCheck,
    DraftEdge,
    DraftMaterial,
    DraftMediaAsset,
    DraftNode,
    DraftPracticeFamily,
    MaterialKind,
    NodeKind,
    OpKey,
    TargetInventoryItem,
    WorkspaceSnapshot,
)
from ai_tutor_content_agent.workspace.store import SqliteWorkspace

_GOAL = "combine"
_CONCEPT = "pairs"
_PAGE = "reading"
_SVG = '<svg xmlns="http://www.w3.org/2000/svg"><circle cx="5" cy="5" r="3"/></svg>'
_NODE_ROWS: tuple[tuple[str, NodeKind, str], ...] = (
    (_GOAL, "goal", "Combine quantities"),
    (_CONCEPT, "concept", "Pair components"),
    (_PAGE, "page", "Multiplication"),
    ("choice", "exercise", "Choose an operation"),
    ("number", "exercise", "Calculate a decimal"),
    ("ordered", "exercise", "Find two components"),
    ("ordered-step", "check_step", "Calculate components"),
    ("open", "exercise", "Explain your method"),
    ("discarded", "exercise", "Optional exercise"),
)


def _key(call: str) -> OpKey:
    return OpKey(job_id="course-job", run_id="course-run", tool_call_id=call)


def _seed_graph(store: SqliteWorkspace, spans: tuple[str, ...]) -> None:
    nodes = tuple(
        DraftNode(id=id_, kind=kind, title=title, source_span_ids=spans, state="ready")
        for id_, kind, title in _NODE_ROWS
    )
    for node in nodes:
        store.upsert_node(node, _key(f"node_{node.id}"))
    edges = (
        *(
            DraftEdge(src=task, relation="targets", dst=_GOAL)
            for task in ("choice", "number", "ordered", "open", "discarded")
        ),
        DraftEdge(src="ordered", relation="contains", dst="ordered-step"),
        DraftEdge(src="ordered-step", relation="targets_aspect", dst=_CONCEPT),
        DraftEdge(src=_CONCEPT, relation="aspect_of", dst=_GOAL),
    )
    for index, edge in enumerate(edges):
        store.upsert_edge(edge, _key(f"edge_{index}"))
    for node in nodes:
        if node.id != "discarded":
            store.upsert_node(node, _key(f"ready_{node.id}"))
    store.upsert_alias(DraftAlias(term="Times rules", node_id=_PAGE), _key("alias"))
    store.upsert_practice_family(
        DraftPracticeFamily(task_id="ordered", family="component-pair"), _key("practice_family")
    )


_MATERIAL_ROWS: tuple[tuple[str, str, MaterialKind, int, str], ...] = (
    ("reading-definition", _PAGE, "definition", 0, "Combine groups by repeated addition."),
    ("choice-prompt", "choice", "prompt", 0, "Choose A for addition or B for subtraction."),
    ("number-prompt", "number", "prompt", 0, "What is one half of three?"),
    ("ordered-prompt", "ordered-step", "prompt", 0, "Multiply 4 by 5, then add 5 to the product."),
    ("ordered-hint-1", "ordered-step", "hint", 1, "Identify both operations."),
    ("ordered-hint-2", "ordered-step", "hint", 2, "Write an expression for each operation."),
    (
        "ordered-hint-3",
        "ordered-step",
        "hint",
        3,
        "Try the product first and keep the sum separate.",
    ),
    (
        "ordered-example",
        "ordered-step",
        "explanation",
        4,
        "With two and four, the product is eight and the sum is six.",
    ),
    ("open-prompt", "open", "prompt", 0, "Explain why repeated addition works."),
    ("discarded-prompt", "discarded", "prompt", 0, "Draft exercise to be omitted."),
)


def _seed_content(store: SqliteWorkspace, spans: tuple[str, ...]) -> None:
    for id_, node, kind, level, body in _MATERIAL_ROWS:
        store.upsert_material(
            DraftMaterial(
                id=id_,
                node_id=node,
                kind=kind,
                text=body,
                source_ref="course.md",
                max_help=level,
                source_span_ids=spans,
                state="ready",
            ),
            _key(f"material_{id_}"),
        )
    checks = (
        DraftCheck(
            task_id="choice",
            step_id="choice",
            target_id=_GOAL,
            rule_kind="exact_choice",
            rule_payload={"expected": "A", "options": ["A", "B"]},
            transfer_family="choice",
            source_span_ids=spans,
            state="ready",
        ),
        DraftCheck(
            task_id="number",
            step_id="number",
            target_id=_GOAL,
            rule_kind="numeric_tolerance",
            rule_payload={"expected": 1.5, "tolerance": 0.01},
            transfer_family="decimals",
            source_span_ids=spans,
            state="ready",
        ),
        DraftCheck(
            task_id="ordered",
            step_id="ordered-step",
            target_id=_GOAL,
            aspect_id=_CONCEPT,
            rule_kind="numeric_components",
            rule_payload={"components": {"product": 20, "addition": 25}},
            source_span_ids=spans,
            state="ready",
        ),
        DraftCheck(
            task_id="open",
            step_id="open",
            target_id=_GOAL,
            rule_kind="open",
            rule_payload={},
            source_span_ids=spans,
            state="ready",
        ),
        DraftCheck(
            task_id="discarded",
            step_id="discarded",
            target_id=_GOAL,
            rule_kind="open",
            rule_payload={},
            source_span_ids=spans,
        ),
    )
    for check in checks:
        store.upsert_check(check, _key(f"check_{check.step_id}"))
    store.upsert_media_asset(
        DraftMediaAsset(id="diagram", svg=_SVG, source_span_ids=spans, state="ready"), _key("media")
    )


@pytest.fixture
def course_snapshot(tmp_path: Path) -> WorkspaceSnapshot:
    sources = tmp_path / "sources"
    sources.mkdir()
    (sources / "course.md").write_text(
        "# Multiplication\n\nCombine groups by repeated addition.\n", encoding="utf-8"
    )
    source_bundle = LocalSourceLoader().load(sources)
    spans = (source_bundle.spans[-1].span_id,)
    with SqliteWorkspace(tmp_path / "workspace.sqlite", "arithmetic") as store:
        store.ingest_sources(source_bundle, _key("ingest"))
        store.freeze_inventory(
            (
                TargetInventoryItem(
                    target_id=_GOAL,
                    kind="goal",
                    title="Combine quantities",
                    required_aspects=(_CONCEPT,),
                    min_exercises=4,
                    required_source_span_ids=spans,
                ),
            ),
            _key("freeze"),
        )
        _seed_graph(store, spans)
        _seed_content(store, spans)
        store.quarantine_item("discarded", "Outside required scope", _key("quarantine"))
        return store.snapshot()


@pytest.fixture
def release(tmp_path: Path, course_snapshot: WorkspaceSnapshot) -> Path:
    snapshot = course_snapshot
    compiler = ContractABundleCompiler()
    report = compiler.verify_and_stage(
        snapshot, stage_root=tmp_path / "stage", revision="draft-3", release_revision="release-9"
    )
    assert report.passed, report.findings
    dest = tmp_path / "releases" / "arithmetic"
    published = compiler.publish_staged(report, release_dir=dest)
    assert published.workspace_revision == snapshot.workspace_revision
    return dest


def test_pinned_manifest_and_material_reader(release: Path) -> None:
    manifest = BundleManifest(release)
    course = manifest.course
    assert (course.course_id, course.revision, manifest.release_revision) == (
        "arithmetic",
        "draft-3",
        "release-9",
    )
    reader = SqliteCourseMaterialReader(release)
    assert reader.courses() == (course,)
    page = reader.material(course, ViewContext(ref=_PAGE))
    assert isinstance(page, tuple)
    assert [item.id for item in page] == ["reading-definition"]
    practice = reader.material(course, PracticeContext(ref="ordered"))
    assert isinstance(practice, tuple)
    assert {item.max_help for item in practice} == set(HelpLevel)
    assert all(item.target and item.target.goal_id == _GOAL for item in practice)
    assert reader.material(course, PracticeContext(ref="ordered-step")) == practice
    assert reader.material(course, CourseContext(), query="repeated addition") == page
    assert reader.material(course, CourseContext(), query="TIMES RULES") == page
    # The typo shares trigram features with the title but has no lexical hit.
    assert reader.material(course, CourseContext(), query="multiplicatio") == page

    candidates = {item.task_id: item for item in reader.probe_candidates(course, _GOAL)}
    assert set(candidates) == {"choice", "number", "ordered", "open"}
    assert candidates["ordered"].transfer_family == "component-pair"
    assert candidates["ordered"].aspect_ids == (_CONCEPT,)
    assert reader.media("diagram") == _SVG
    assert reader.media("unknown") is None

    with closing(manifest.verify_database("public").open()) as db:
        assert db.execute("SELECT 1 FROM nodes WHERE id = 'discarded'").fetchone() is None
        assert not db.execute("SELECT 1 FROM materials WHERE node_id = 'discarded'").fetchone()
        assert not db.execute("SELECT 1 FROM sqlite_schema WHERE name = 'checks'").fetchone()
        assert not db.execute(
            "SELECT 1 FROM sqlite_schema WHERE name = 'material_embeddings'"
        ).fetchone()
        assert (
            db.execute(
                "SELECT material_id FROM materials_fts WHERE materials_fts MATCH 'multiplicatio'"
            ).fetchall()
            == []
        )
        assert db.execute(
            "SELECT material_id FROM materials_fts WHERE materials_fts MATCH 'multiplication'"
        ).fetchall() == [("reading-definition",)]


def test_pinned_reader_can_run_without_private_database(release: Path) -> None:
    (release / "private.sqlite").unlink()

    reader = SqliteCourseMaterialReader(release)
    (course,) = reader.courses()
    page = reader.material(course, ViewContext(ref=_PAGE))
    assert isinstance(page, tuple)
    assert [item.id for item in page] == ["reading-definition"]
    assert reader.material(course, CourseContext(), query="repeated addition") == page
    practice = reader.material(course, PracticeContext(ref="ordered"))
    assert isinstance(practice, tuple)
    assert {item.max_help for item in practice} == set(HelpLevel)
    assert {item.task_id for item in reader.probe_candidates(course, _GOAL)} == {
        "choice",
        "number",
        "ordered",
        "open",
    }
    assert reader.media("diagram") == _SVG


@pytest.mark.parametrize(
    ("compartment", "adapter"),
    [("public", SqliteCourseMaterialReader), ("private", SqliteCheckGrader)],
)
def test_pinned_adapter_rejects_database_digest_mismatch(
    release: Path,
    compartment: str,
    adapter: type[SqliteCourseMaterialReader] | type[SqliteCheckGrader],
) -> None:
    with (release / f"{compartment}.sqlite").open("r+b") as database:
        byte = database.read(1)
        database.seek(0)
        database.write(bytes([byte[0] ^ 1]))

    with pytest.raises(ValueError, match=rf"Course {compartment} database SHA-256 mismatch"):
        adapter(release)


def test_pinned_grader_evaluates_all_rule_kinds(release: Path) -> None:
    manifest = BundleManifest(release)
    grader = SqliteCheckGrader(release)
    course = manifest.course

    choice = grader.check(course, "choice", "A")
    assert choice.verdict is EvidenceVerdict.VERIFIED_CORRECT
    assert choice.task_id == "choice"
    assert choice.scope is EvidenceScope.FULL
    assert grader.check(course, "choice", "B").verdict is EvidenceVerdict.VERIFIED_ERROR
    assert (
        grader.check(course, "choice", "C").verdict is EvidenceVerdict.UNVERIFIABLE_OR_ALTERNATIVE
    )

    number = grader.check(course, "number", "1,505")
    assert number.verdict is EvidenceVerdict.VERIFIED_CORRECT
    assert number.transfer_family == "decimals"
    assert grader.check(course, "number", "1.4").verdict is EvidenceVerdict.VERIFIED_ERROR

    ordered = grader.check(course, "ordered-step", "20; 25")
    assert ordered.verdict is EvidenceVerdict.VERIFIED_CORRECT
    assert ordered.scope is EvidenceScope.PARTIAL_ASPECT
    assert (ordered.task_id, ordered.goal_id, ordered.aspect_id) == ("ordered", _GOAL, _CONCEPT)
    assert ordered.transfer_family == "component-pair"
    assert ordered.checker_revision == "release-9"
    assert grader.check(course, "ordered-step", "25; 20").verdict is EvidenceVerdict.VERIFIED_ERROR
    assert (
        grader.check(course, "ordered-step", "20; 9").verdict
        is EvidenceVerdict.PARTIAL_UNDERSTANDING
    )

    open_ = grader.check(course, "open", "It combines equal groups.")
    assert open_.verdict is EvidenceVerdict.UNVERIFIABLE_OR_ALTERNATIVE
    assert open_.task_id == "open"
    assert open_.transfer_family == "open"
    reader = SqliteCourseMaterialReader(release)
    assert {
        candidate.task_id: candidate.transfer_family
        for candidate in reader.probe_candidates(course, _GOAL)
    } == {verdict.task_id: verdict.transfer_family for verdict in (choice, number, ordered, open_)}
    with pytest.raises(NotFound):
        grader.check(course, "discarded", "any text")

    with closing(manifest.verify_database("private").open()) as db:
        assert db.execute("SELECT DISTINCT rule_version FROM checks").fetchall() == [(1,)]
        assert not db.execute("SELECT 1 FROM checks WHERE step_id = 'discarded'").fetchone()
        raw = db.execute(
            "SELECT rule_payload FROM checks WHERE step_id = 'ordered-step'"
        ).fetchone()[0]
        assert tuple(json.loads(raw)["components"]) == ("product", "addition")
        raw = db.execute("SELECT rule_payload FROM checks WHERE step_id = 'open'").fetchone()[0]
        assert json.loads(raw) == {"task_id": "open"}


def test_json_component_submission_is_correct_but_public_solution_is_a_spoiler(
    release: Path, course_snapshot: WorkspaceSnapshot, tmp_path: Path
) -> None:
    submission = "[20,25]"
    course = BundleManifest(release).course
    graded = SqliteCheckGrader(release).check(course, "ordered-step", submission)
    assert graded.verdict is EvidenceVerdict.VERIFIED_CORRECT

    materials = tuple(
        material.model_copy(update={"text": f"Solution: {submission}"})
        if material.id == "ordered-prompt"
        else material
        for material in course_snapshot.materials
    )
    leaking_draft = course_snapshot.model_copy(update={"materials": materials})
    report = ContractABundleCompiler().verify_and_stage(
        leaking_draft,
        stage_root=tmp_path / "leaking-stage",
        revision="draft-4",
        release_revision="release-10",
    )
    assert not report.passed and report.staged_dir is None
    assert [(finding.code, finding.target_id) for finding in report.findings] == [
        ("spoiler", "ordered-prompt")
    ]
