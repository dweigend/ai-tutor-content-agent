import json
import os
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from threading import Event

import pytest

from ai_tutor_content_agent.bundle import compiler as bundle_compiler
from ai_tutor_content_agent.bundle.calculator import (
    ExerciseTemplateRenderer,
    evaluate_expression,
    render_exercise_template,
)
from ai_tutor_content_agent.bundle.compiler import ContractABundleCompiler
from ai_tutor_content_agent.bundle.contracts import (
    ExerciseTemplate,
    ExpressionError,
    PublishError,
    TemplateRendererPort,
    VerificationFailedError,
    VerificationReport,
)
from ai_tutor_content_agent.bundle.verifier import verify_snapshot
from ai_tutor_content_agent.sources.contracts import SourceSpan
from ai_tutor_content_agent.sources.loader import LocalSourceLoader
from ai_tutor_content_agent.workspace.contracts import (
    CheckRuleKind,
    DraftAlias,
    DraftCheck,
    DraftEdge,
    DraftMaterial,
    DraftMediaAsset,
    DraftNode,
    DraftPracticeFamily,
    JsonValue,
    OpKey,
    TargetInventory,
    TargetInventoryItem,
    WorkspaceSnapshot,
)
from ai_tutor_content_agent.workspace.store import SqliteWorkspace

_SVG_ROOT = '<svg xmlns="http://www.w3.org/2000/svg"'


@pytest.fixture
def snapshot() -> WorkspaceSnapshot:
    span = SourceSpan(
        span_id="span",
        doc_id="doc",
        relative_path="lesson.txt",
        format="text",
        locator="line 1",
        start_offset=0,
        end_offset=6,
        text="Lesson",
        text_sha256=sha256(b"Lesson").hexdigest(),
    )
    evidence = (span.span_id,)
    nodes = (
        DraftNode(id="goal", kind="goal", title="Goal", state="ready", source_span_ids=evidence),
        DraftNode(
            id="concept", kind="concept", title="Concept", state="ready", source_span_ids=evidence
        ),
        DraftNode(
            id="task", kind="exercise", title="Task", state="ready", source_span_ids=evidence
        ),
        DraftNode(
            id="step", kind="check_step", title="Step", state="ready", source_span_ids=evidence
        ),
    )
    return WorkspaceSnapshot(
        course_id="course",
        workspace_revision=7,
        source_root_sha256="source",
        documents=(),
        spans=(span,),
        inventory=TargetInventory(
            course_id="course",
            source_root_sha256="source",
            frozen_at=datetime(2026, 1, 1, tzinfo=UTC),
            items=(
                TargetInventoryItem(
                    target_id="goal",
                    kind="goal",
                    title="Goal",
                    required_aspects=("concept",),
                    min_exercises=1,
                    required_source_span_ids=evidence,
                ),
            ),
        ),
        nodes=nodes,
        edges=(
            DraftEdge(src="task", relation="targets", dst="goal"),
            DraftEdge(src="task", relation="contains", dst="step"),
            DraftEdge(src="step", relation="targets_aspect", dst="concept"),
            DraftEdge(src="concept", relation="aspect_of", dst="goal"),
        ),
        materials=(
            DraftMaterial(
                id="prompt",
                node_id="step",
                kind="prompt",
                text="Compute the product.",
                source_ref="lesson.txt",
                max_help=0,
                source_span_ids=evidence,
                state="ready",
            ),
        ),
        aliases=(DraftAlias(term="topic", node_id="goal"),),
        practice_families=(DraftPracticeFamily(task_id="task", family="product"),),
        media_assets=(
            DraftMediaAsset(
                id="asset",
                svg='<svg xmlns="http://www.w3.org/2000/svg"><circle r="1"/></svg>',
                source_span_ids=evidence,
                state="ready",
            ),
        ),
        checks=(
            DraftCheck(
                step_id="step",
                task_id="task",
                target_id="goal",
                aspect_id="concept",
                rule_kind="numeric_tolerance",
                rule_payload={"expected": 25},
                source_span_ids=evidence,
                state="ready",
            ),
        ),
        quarantined_ids=(),
    )


@pytest.mark.parametrize(
    ("expression", "answer"),
    [
        ("1 + x * 2**3", 25),
        ("-(x + 2) // +2 + 11 % 4", 0),
        ("(x + 2) / 2", 2.5),
        ("sqrt(16) + round(1.234, 2)", 5.23),
        ("max(2, min(3, 7)) + abs(-2)", 5),
        ("sin(0) + cos(0) + tan(0) + log(exp(1)) + log10(100)", 4),
        ("floor(1.2) + ceil(1.2)", 3),
    ],
)
def test_calculator(expression: str, answer: float) -> None:
    assert evaluate_expression(expression, {"x": 3}) == pytest.approx(answer)


@pytest.mark.parametrize(
    "expression",
    [
        "x.__class__",
        "x[0]",
        "__import__('math')",
        "lambda: 1",
        "[x for x in []]",
        "1 / 0",
        "1 // 0",
        "10 % 0",
        "10 ** 10000",
        "10 ** -1001",
        "10 ** 999",
        "nan",
        "inf",
        "1e999",
        "1e308 * 2",
        "True",
        "1j",
        "sqrt(-1)",
        "sqrt(x=4)",
        "round(1.5, 1.5)",
        "mystery(1)",
        "max()",
        "not 1",
        "3 << 1",
        "max(" + ",".join(["1"] * 130) + ")",
        "+" * 30 + "1",
        " " * 4096 + "1",
    ],
)
def test_restricts_expression(expression: str) -> None:
    with pytest.raises(ExpressionError):
        evaluate_expression(expression, {"x": 3})


@pytest.mark.parametrize("value", [float("nan"), float("inf"), True, 10**400])
def test_rejects_invalid_variable(value: int | float) -> None:
    with pytest.raises(ExpressionError):
        evaluate_expression("x", {"x": value})


def test_template_components_preserve_order() -> None:
    template = ExerciseTemplate(
        prompt_template="For {name}, use {{x}} = {x:.2f}.",
        variables={"x": 3, "name": "vector"},
        rule_kind="numeric_components",
        answer_expressions={"z": "x + 2", "a": "x / 2"},
        tolerance=0.01,
    )
    rendered = render_exercise_template(template)
    assert rendered.prompt == "For vector, use {x} = 3.00."
    assert rendered.rule_payload == {"components": {"z": 5.0, "a": 1.5}, "tolerance": 0.01}
    components = rendered.rule_payload["components"]
    assert isinstance(components, dict)
    assert tuple(components) == ("z", "a")


@pytest.mark.parametrize(
    ("kind", "expressions", "options", "payload"),
    [
        ("open", {}, (), {}),
        (
            "exact_choice",
            {"expected": "{choice}"},
            ("A", "B"),
            {"expected": "B", "options": ["A", "B"]},
        ),
        ("numeric_tolerance", {"expected": "4**2"}, (), {"expected": 16}),
    ],
)
def test_other_rendered_rules(
    kind: CheckRuleKind,
    expressions: dict[str, str],
    options: tuple[str, ...],
    payload: dict[str, JsonValue],
) -> None:
    assert (
        render_exercise_template(
            ExerciseTemplate(
                prompt_template="Pick or calculate.",
                variables={"choice": "B"},
                rule_kind=kind,
                answer_expressions=expressions,
                options=options,
            )
        ).rule_payload
        == payload
    )


@pytest.mark.parametrize(
    "prompt", ["{x.__class__}", "{a[0]}", "{x:{a}}", "{x:999999}", "{missing}", "{"]
)
def test_rejects_unsafe_template_fields(prompt: str) -> None:
    with pytest.raises(ExpressionError):
        render_exercise_template(
            ExerciseTemplate(
                prompt_template=prompt,
                variables={"x": 3, "a": 2},
                rule_kind="open",
                answer_expressions={},
            )
        )


@pytest.mark.parametrize(
    ("spec", "value"),
    [("٩" * 6, 7), ("９" * 6, 7), ("c", 7), ("c", 10**10), (".2f", 10**400)],
)
def test_rejects_unsafe_numeric_format_specs(spec: str, value: int) -> None:
    with pytest.raises(ExpressionError):
        render_exercise_template(
            ExerciseTemplate(
                prompt_template="{x:" + spec + "}",
                variables={"x": value},
                rule_kind="open",
                answer_expressions={},
            )
        )


@pytest.mark.parametrize(
    ("prompt", "message"),
    [
        ("a" * 8193, "^Template exceeds maximum length$"),
        ("{x}" * 20, "^Rendered template exceeds maximum length$"),
        ("{x}" * 16 + "!", "^Rendered template exceeds maximum length$"),
    ],
)
def test_rejects_oversized_templates(prompt: str, message: str) -> None:
    template = ExerciseTemplate(
        prompt_template=prompt,
        variables={"x": "a" * 1024},
        rule_kind="open",
        answer_expressions={},
    )
    with pytest.raises(ExpressionError, match=message):
        render_exercise_template(template)


@pytest.mark.parametrize(
    ("field", "update", "code"),
    [
        ("nodes", {"state": "draft"}, "item_state"),
        ("nodes", {"title": ""}, "node_title"),
        ("nodes", {"title": " Goal "}, "node_title"),
        ("materials", {"state": "stale"}, "item_state"),
        ("checks", {"state": "draft"}, "item_state"),
        ("media_assets", {"state": "stale"}, "item_state"),
        ("nodes", {"source_span_ids": ()}, "item_grounding"),
        ("materials", {"source_span_ids": ("unknown",)}, "item_grounding"),
        ("checks", {"source_span_ids": ()}, "item_grounding"),
        ("media_assets", {"source_span_ids": ()}, "item_grounding"),
        ("spans", {"text": "Changed"}, "span_hash"),
        ("materials", {"max_help": 1}, "material_help"),
        ("materials", {"kind": "hint", "max_help": 0}, "material_help"),
        ("materials", {"kind": "hint", "max_help": 4}, "material_help"),
        ("materials", {"text": " "}, "material_content"),
        ("materials", {"source_ref": ""}, "material_content"),
        ("materials", {"node_id": "unknown"}, "material_node"),
        ("aliases", {"node_id": "unknown"}, "alias_node"),
        ("aliases", {"term": ""}, "alias_term"),
        ("aliases", {"term": " topic "}, "alias_term"),
        ("practice_families", {"task_id": "goal"}, "family_task"),
        ("practice_families", {"family": ""}, "family_identifier"),
        ("practice_families", {"family": " product "}, "family_identifier"),
        ("edges", {"src": "goal"}, "self_loop"),
        ("edges", {"dst": "unknown"}, "dangling_edge"),
        ("edges", {"dst": "concept"}, "edge_kinds"),
        ("checks", {"target_id": "concept"}, "check_reference"),
        ("checks", {"step_id": "goal"}, "check_step"),
        ("checks", {"task_id": "step"}, "check_reference"),
        ("checks", {"aspect_id": "goal"}, "check_aspect"),
        ("checks", {"rule_version": 2}, "check_payload"),
        ("checks", {"transfer_family": ""}, "check_family"),
        ("checks", {"transfer_family": " product "}, "check_family"),
    ],
)
def test_record_gate(
    snapshot: WorkspaceSnapshot, field: str, update: dict[str, object], code: str
) -> None:
    first, *rest = getattr(snapshot, field)
    invalid = snapshot.model_copy(update={field: (first.model_copy(update=update), *rest)})
    assert code in {finding.code for finding in verify_snapshot(invalid)}


def test_requires_and_contains_cycles(snapshot: WorkspaceSnapshot) -> None:
    modules = (
        DraftNode(id="module_a", kind="module", title="A", state="ready"),
        DraftNode(id="module_b", kind="module", title="B", state="ready"),
    )
    invalid = snapshot.model_copy(
        update={
            "nodes": (*snapshot.nodes, *modules),
            "edges": (
                *snapshot.edges,
                DraftEdge(src="goal", relation="requires", dst="concept"),
                DraftEdge(src="concept", relation="requires", dst="goal"),
                DraftEdge(src="module_a", relation="contains", dst="module_b"),
                DraftEdge(src="module_b", relation="contains", dst="module_a"),
            ),
        }
    )
    assert {finding.code for finding in verify_snapshot(invalid)} == {
        "requires_cycle",
        "contains_cycle",
    }


def test_inventory_gate(snapshot: WorkspaceSnapshot) -> None:
    assert not verify_snapshot(snapshot)
    assert (
        verify_snapshot(snapshot.model_copy(update={"inventory": None}))[0].code
        == "inventory_unfrozen"
    )
    assert snapshot.inventory is not None
    item = snapshot.inventory.items[0].model_copy(
        update={
            "required_source_span_ids": ("missing",),
            "min_exercises": 2,
            "required_aspects": ("missing",),
        }
    )
    missing = snapshot.model_copy(
        update={
            "inventory": snapshot.inventory.model_copy(update={"items": (item,)}),
        }
    )
    assert {finding.code for finding in verify_snapshot(missing)} == {
        "inventory_evidence",
        "inventory_exercises",
        "inventory_aspects",
    }
    missing = snapshot.model_copy(update={"nodes": snapshot.nodes[1:]})
    assert "inventory_target" in {finding.code for finding in verify_snapshot(missing)}


def test_inventory_rejects_added_source_with_unchanged_evidence(tmp_path: Path) -> None:
    sources = tmp_path / "sources"
    sources.mkdir()
    (sources / "lesson.txt").write_text("A lesson about addition.", encoding="utf-8")
    loader = LocalSourceLoader()
    initial = loader.load(sources)
    evidence = (initial.spans[0].span_id,)

    def key(tool: str) -> OpKey:
        return OpKey(job_id="job", run_id="run", tool_call_id=tool)

    with SqliteWorkspace(tmp_path / "workspace.sqlite", "course") as workspace:
        workspace.ingest_sources(initial, key("ingest"))
        workspace.freeze_inventory(
            (
                TargetInventoryItem(
                    target_id="goal",
                    kind="goal",
                    title="Addition",
                    required_source_span_ids=evidence,
                    min_exercises=0,
                ),
            ),
            key("freeze"),
        )
        workspace.upsert_node(
            DraftNode(
                id="goal", kind="goal", title="Addition", state="ready", source_span_ids=evidence
            ),
            key("goal"),
        )
        assert not verify_snapshot(workspace.snapshot())
        (sources / "supplement.txt").write_text("Another lesson.", encoding="utf-8")
        workspace.ingest_sources(loader.load(sources), key("ingest-supplement"))
        updated = workspace.snapshot()

    assert set(initial.spans).issubset(updated.spans)
    report = _stage(updated, tmp_path / "stage")
    assert not report.passed
    assert [(finding.code, finding.severity) for finding in report.findings] == [
        ("inventory_source_root", "error")
    ]


def test_missing_step_structure(snapshot: WorkspaceSnapshot) -> None:
    invalid = snapshot.model_copy(update={"edges": (), "materials": (), "checks": ()})
    assert {
        "exercise_target",
        "step_parent",
        "step_prompt",
        "step_check",
    } <= {finding.code for finding in verify_snapshot(invalid)}
    invalid = snapshot.model_copy(update={"edges": snapshot.edges[3:]})
    assert {
        "check_parent",
        "check_target",
        "check_aspect",
    } <= {finding.code for finding in verify_snapshot(invalid)}


def test_single_step_exercise_needs_prompt(snapshot: WorkspaceSnapshot) -> None:
    check = snapshot.checks[0].model_copy(update={"step_id": "task", "aspect_id": None})
    assert "step_prompt" in {
        finding.code
        for finding in verify_snapshot(snapshot.model_copy(update={"checks": (check,)}))
        if finding.target_id == "task"
    }


def test_direct_check_and_aspect_cover_goal(snapshot: WorkspaceSnapshot) -> None:
    direct = snapshot.model_copy(
        update={
            "nodes": snapshot.nodes[:-1],
            "edges": (
                snapshot.edges[0],
                DraftEdge(src="task", relation="targets_aspect", dst="concept"),
                snapshot.edges[3],
            ),
            "materials": (snapshot.materials[0].model_copy(update={"node_id": "task"}),),
            "checks": (snapshot.checks[0].model_copy(update={"step_id": "task"}),),
        }
    )
    assert not verify_snapshot(direct)


@pytest.mark.parametrize("quarantine_step", [False, True])
def test_exercise_without_prompted_check_cannot_satisfy_inventory(
    snapshot: WorkspaceSnapshot, tmp_path: Path, quarantine_step: bool
) -> None:
    assert snapshot.inventory is not None
    inventory = snapshot.inventory.model_copy(
        update={"items": (snapshot.inventory.items[0].model_copy(update={"required_aspects": ()}),)}
    )
    snapshot = snapshot.model_copy(update={"inventory": inventory})
    if quarantine_step:
        incomplete = snapshot.model_copy(update={"quarantined_ids": ("step",)})
    else:
        incomplete = snapshot.model_copy(
            update={
                "nodes": snapshot.nodes[:-1],
                "edges": (snapshot.edges[0],),
                "materials": (),
                "checks": (),
            }
        )
    report = _stage(incomplete, tmp_path)
    assert not report.passed and report.staged_dir is None
    assert {(f.code, f.target_id, f.severity) for f in report.findings} == {
        ("exercise_check", "task", "error"),
        ("inventory_exercises", "goal", "error"),
    }
    assert not list(tmp_path.iterdir())


def test_check_aspect_must_be_linked_to_its_goal(snapshot: WorkspaceSnapshot) -> None:
    invalid = snapshot.model_copy(update={"edges": snapshot.edges[:-1]})
    assert ("check_aspect", "step") in {(f.code, f.target_id) for f in verify_snapshot(invalid)}


@pytest.mark.parametrize("conflict", ["practice", "checks", None])
def test_family_assignments_are_shared_per_exercise(
    snapshot: WorkspaceSnapshot, tmp_path: Path, conflict: str | None
) -> None:
    child = snapshot.checks[0].model_copy(update={"transfer_family": "child"})
    direct = snapshot.checks[0].model_copy(
        update={
            "step_id": "task",
            "aspect_id": None,
            "transfer_family": "direct" if conflict == "checks" else None,
        }
    )
    prompt = snapshot.materials[0].model_copy(update={"id": "direct-prompt", "node_id": "task"})
    draft = snapshot.model_copy(
        update={
            "checks": (child, direct),
            "materials": (*snapshot.materials, prompt),
            "practice_families": snapshot.practice_families if conflict == "practice" else (),
        }
    )
    report = _stage(draft, tmp_path)
    if conflict:
        assert not report.passed and report.staged_dir is None
        assert {(f.code, f.target_id, f.severity) for f in report.findings} == {
            ("family_conflict", "task", "error"),
        }
        return
    assert report.passed and report.staged_dir
    directory = Path(report.staged_dir)
    with closing(sqlite3.connect(directory / "public.sqlite")) as db:
        assert db.execute("SELECT family FROM practice_families").fetchall() == [("child",)]
    with closing(sqlite3.connect(directory / "private.sqlite")) as db:
        assert db.execute("SELECT DISTINCT transfer_family FROM checks").fetchall() == [("child",)]


@pytest.mark.parametrize(
    ("kind", "payload"),
    [
        ("exact_choice", {"expected": "A", "options": ["B"]}),
        ("exact_choice", {"expected": "A", "options": []}),
        ("exact_choice", {"expected": "A", "options": ["A", "A"]}),
        ("exact_choice", {"expected": "A", "options": ["A", ""]}),
        ("exact_choice", {"expected": " A "}),
        ("exact_choice", {"expected": " A ", "options": [" A ", "B"]}),
        ("exact_choice", {"expected": "A", "options": ["A", " B "]}),
        ("exact_choice", {"expected": "A", "extra": True}),
        ("exact_choice", {"expected": ""}),
        ("numeric_tolerance", {"expected": True}),
        ("numeric_tolerance", {"expected": 5, "tolerance": -1}),
        ("numeric_tolerance", {"expected": 5, "tolerance": False}),
        ("numeric_tolerance", {"expected": 1e308, "aspect_id": "concept"}),
        ("numeric_components", {"components": {}}),
        ("numeric_components", {"components": {"": 3}}),
        ("numeric_components", {"components": {" y ": 3}}),
        ("numeric_components", {"components": {"y": True}}),
        ("numeric_components", {"components": {"y": "3"}}),
        ("numeric_components", {"components": {"y": float("inf")}}),
        ("open", {"expected": "A"}),
    ],
)
def test_invalid_check_payload(
    snapshot: WorkspaceSnapshot, kind: CheckRuleKind, payload: dict[str, JsonValue]
) -> None:
    check = snapshot.checks[0].model_copy(update={"rule_kind": kind, "rule_payload": payload})
    invalid = snapshot.model_copy(update={"checks": (check,)})
    assert "check_payload" in {finding.code for finding in verify_snapshot(invalid)}


@pytest.mark.parametrize(
    "svg",
    [
        f"{_SVG_ROOT}><script/></svg>",
        f"{_SVG_ROOT}><foreignObject/></svg>",
        f'{_SVG_ROOT} onload="start()"/>',
        f'{_SVG_ROOT}><use href="java&#x09;script:start()"/></svg>',
        f'{_SVG_ROOT}><use href="data:a"/></svg>',
        f'{_SVG_ROOT}><iframe srcdoc="&lt;p>Text"/></svg>',
        f'{_SVG_ROOT}><meta http-equiv="refresh" content="0;url=https://example.org"/></svg>',
        f'{_SVG_ROOT}><object data="https://example.org"/></svg>',
        f'{_SVG_ROOT}><image href="https://example.org/graphic.svg"/></svg>',
        f'{_SVG_ROOT}><use href="https://example.org/graphic.svg#a"/></svg>',
        f'{_SVG_ROOT}><a href="#local"/></svg>',
        f"{_SVG_ROOT}><style>@import url(https://example.org/style.css)</style></svg>",
        f'{_SVG_ROOT}><path style="fill: red"/></svg>',
        f'{_SVG_ROOT}><path fill="url(https://example.org/gradient.svg#a)"/></svg>',
        f'{_SVG_ROOT}><path clip-path="url(#local) url(https://example.org/clip.svg#a)"/></svg>',
        f'{_SVG_ROOT}><path stroke="url(//#a)"/></svg>',
        f'{_SVG_ROOT}><path marker-end="url(#9marker)"/></svg>',
        f'{_SVG_ROOT}><path fill="u&#x5c;72l(https://example.org/fill.svg#a)"/></svg>',
        f'{_SVG_ROOT}><g xmlns="urn:foreign"/></svg>',
        f'{_SVG_ROOT} xmlns:xlink="http://www.w3.org/1999/xlink">'
        '<use xlink:href="/a.svg#x"/></svg>',
        f'{_SVG_ROOT}><text id="java&#x9;script:alert"/></svg>',
        f"<?custom data?>{_SVG_ROOT}/>",
        f'<?xml version="1.0"?>{_SVG_ROOT}/>',
        f'{_SVG_ROOT}><?xml-stylesheet href="test.css"?></svg>',
        f'<!DOCTYPE svg [<!ENTITY x "content">]>{_SVG_ROOT}>&x;</svg>',
        f'<!ENTITY x "content">{_SVG_ROOT}/>',
        f"{_SVG_ROOT}>",
        '<text xmlns="http://www.w3.org/2000/svg"/>',
        f"{_SVG_ROOT}><!--><img src=x onerror=alert(1)>--></svg>",
        f"{_SVG_ROOT}><desc><![CDATA[><img src=x/>]]></desc></svg>",
    ],
)
def test_unsafe_svg(snapshot: WorkspaceSnapshot, svg: str) -> None:
    asset = snapshot.media_assets[0].model_copy(update={"svg": svg})
    invalid = snapshot.model_copy(update={"media_assets": (asset,)})
    assert "unsafe_svg" in {finding.code for finding in verify_snapshot(invalid)}


def test_static_svg_supports_local_fragments(snapshot: WorkspaceSnapshot) -> None:
    svg = """<svg xmlns="http://www.w3.org/2000/svg"
        xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 5 5">
        <defs>
            <linearGradient id="light"><stop offset="0" stop-color="red"/></linearGradient>
            <linearGradient id="shade" href="#light"/>
            <path id="shape" d="M 0 0 L 5 5" stroke="url(#shade)"/>
        </defs>
        <use href="#shape"/>
        <use xlink:href="#shape" x="1"/>
    </svg>"""
    asset = snapshot.media_assets[0].model_copy(update={"svg": svg})
    assert not verify_snapshot(snapshot.model_copy(update={"media_assets": (asset,)}))


@pytest.mark.parametrize(
    ("node", "kind", "level", "content"),
    [
        ("step", "prompt", 0, "Private field: rule_payload."),
        ("goal", "explanation", 0, "Private field: rule_payload."),
        ("step", "explanation", 4, "For 5 × 5, the rule_payload uses 25."),
        ("step", "hint", 2, "Lösung: 25,0."),
        ("task", "hint", 3, "Correct answer: 2.5e1"),
        ("step", "hint", 2, "Antwort: 25"),
        ("step", "hint", 2, "Result: 25"),
        ("step", "hint", 2, "Answer = 25"),
        ("step", "hint", 2, "The answer is 25."),
        ("step", "hint", 2, "Das Resultat ist 25."),
        ("step", "hint", 2, "Richtige Antwort = 25"),
        ("step", "hint", 2, "Das Ergebnis ist 25."),
        ("step", "explanation", 4, "Compute the product. It equals 25."),
    ],
)
def test_spoilers(
    snapshot: WorkspaceSnapshot, node: str, kind: str, level: int, content: str
) -> None:
    added = snapshot.materials[0].model_copy(
        update={
            "id": "added",
            "node_id": node,
            "kind": kind,
            "max_help": level,
            "text": content,
        }
    )
    invalid = snapshot.model_copy(update={"materials": (*snapshot.materials, added)})
    assert [f.target_id for f in verify_snapshot(invalid) if f.code == "spoiler"] == ["added"]


@pytest.mark.parametrize("node_id", ["task", "step"])
def test_spoilers_in_exercise_and_check_step_titles(
    snapshot: WorkspaceSnapshot, node_id: str
) -> None:
    nodes = tuple(
        node.model_copy(update={"title": "The answer is 25."}) if node.id == node_id else node
        for node in snapshot.nodes
    )
    invalid = snapshot.model_copy(update={"nodes": nodes})
    assert [f.target_id for f in verify_snapshot(invalid) if f.code == "spoiler"] == [node_id]


def test_parallel_example_and_unrelated_numbers_are_allowed(snapshot: WorkspaceSnapshot) -> None:
    extra = (
        snapshot.materials[0].model_copy(
            update={
                "id": "example",
                "kind": "explanation",
                "max_help": 4,
                "text": "For 5 × 5, answer: 25.",
            }
        ),
        snapshot.materials[0].model_copy(
            update={
                "id": "hint",
                "kind": "hint",
                "max_help": 1,
                "text": "Example answer: 250.",
            }
        ),
    )
    assert not verify_snapshot(
        snapshot.model_copy(update={"materials": (*snapshot.materials, *extra)})
    )


@pytest.mark.parametrize("content", ["Solution: [10, 25]", "Solution: x = 10; y = 25"])
def test_spoiler_can_disclose_a_later_component(snapshot: WorkspaceSnapshot, content: str) -> None:
    hint = snapshot.materials[0].model_copy(
        update={"id": "hint", "kind": "hint", "max_help": 1, "text": content}
    )
    check = snapshot.checks[0].model_copy(
        update={
            "rule_kind": "numeric_components",
            "rule_payload": {"components": {"x": 20, "y": 25}},
        }
    )
    invalid = snapshot.model_copy(
        update={"checks": (check,), "materials": (*snapshot.materials, hint)}
    )
    assert [f.target_id for f in verify_snapshot(invalid) if f.code == "spoiler"] == ["hint"]


@pytest.mark.parametrize(
    ("rule_kind", "payload", "content", "spoiler"),
    [
        ("numeric_tolerance", {"expected": 25, "tolerance": 1}, "Antwort: 24,5", True),
        ("numeric_tolerance", {"expected": 25, "tolerance": 1}, "Answer: 26", True),
        ("numeric_tolerance", {"expected": 25, "tolerance": 1}, "Answer: 24", True),
        ("numeric_tolerance", {"expected": 25, "tolerance": 1}, "Answer: 26.01", False),
        ("numeric_tolerance", {"expected": 25, "tolerance": 1}, "Answer: 23.99", False),
        (
            "numeric_components",
            {"components": {"x": 20, "y": 25}, "tolerance": 0.1},
            "Solution: x = 10; y = 25.09",
            True,
        ),
        (
            "numeric_components",
            {"components": {"x": 20, "y": 25}, "tolerance": 0.1},
            "Solution: [19.95; 25.11]",
            True,
        ),
        (
            "numeric_components",
            {"components": {"x": 20, "y": 25}, "tolerance": 0.1},
            "Solution: x = 19.89; y = 25.11",
            False,
        ),
        (
            "numeric_components",
            {"components": {"x": 20, "y": 25}},
            "Solution: [20,25]",
            True,
        ),
        (
            "numeric_components",
            {"components": {"x": 20, "y": 25}},
            'Answer: {"a": 20, "b": 25}',
            True,
        ),
        (
            "numeric_components",
            {"components": {"x": 20.25, "y": 30}},
            "Solution: [20,25]",
            False,
        ),
    ],
)
def test_numeric_spoiler_tolerance(
    snapshot: WorkspaceSnapshot,
    rule_kind: CheckRuleKind,
    payload: dict[str, JsonValue],
    content: str,
    spoiler: bool,
) -> None:
    check = snapshot.checks[0].model_copy(update={"rule_kind": rule_kind, "rule_payload": payload})
    prompt = snapshot.materials[0].model_copy(update={"text": content})
    draft = snapshot.model_copy(update={"checks": (check,), "materials": (prompt,)})
    assert [f.target_id for f in verify_snapshot(draft) if f.code == "spoiler"] == (
        ["prompt"] if spoiler else []
    )


@pytest.mark.parametrize(
    ("field", "target"),
    [("source_ref", "prompt"), ("alias", "goal"), ("svg", "asset"), ("family", "task")],
)
def test_spoilers_in_public_metadata(
    snapshot: WorkspaceSnapshot, tmp_path: Path, field: str, target: str
) -> None:
    check = snapshot.checks[0].model_copy(update={"rule_payload": {"expected": 25, "tolerance": 1}})
    if field == "source_ref":
        material = snapshot.materials[0].model_copy(update={"source_ref": "Antwort: 24,5"})
        update = {"materials": (material,)}
    elif field == "alias":
        update = {"aliases": (DraftAlias(term="Answer: 26", node_id="goal"),)}
    elif field == "family":
        update = {"practice_families": (DraftPracticeFamily(task_id="task", family="Answer: 26"),)}
    else:
        asset = snapshot.media_assets[0].model_copy(
            update={"svg": f"{_SVG_ROOT}><text>Answer&#58; 24.5</text></svg>"}
        )
        update = {"media_assets": (asset,)}
    draft = snapshot.model_copy(update={"checks": (check,), **update})
    report = _stage(draft, tmp_path / "stage")
    assert not report.passed
    assert report.staged_dir is None
    assert [(f.code, f.target_id) for f in report.findings] == [("spoiler", target)]


@pytest.mark.parametrize(
    ("statement", "value", "error"),
    [
        ("UPDATE materials SET text = ?", "Answer: 26", "spoiler"),
        ("UPDATE materials SET source_ref = ?", "Antwort: 24,5", "spoiler"),
        (
            "UPDATE materials SET node_id = 'goal', kind = 'explanation', text = ?",
            "Private field: rule_payload",
            "spoiler",
        ),
        (
            "UPDATE materials SET kind = 'explanation', max_help = 4, text = ?",
            "Parallel example with rule_payload",
            "spoiler",
        ),
        ("UPDATE aliases SET term = ?", "Answer: 26", "spoiler"),
        ("UPDATE nodes SET title = ? WHERE id = 'task'", "Answer: 26", "spoiler"),
        (
            "UPDATE media_assets SET svg = ?",
            f"{_SVG_ROOT}><text>Answer: 26</text></svg>",
            "spoiler",
        ),
        ("UPDATE practice_families SET family = ?", "Answer: 26", "spoiler"),
        (
            "UPDATE materials_fts SET text = ? WHERE material_id = 'prompt'",
            "Answer: 26",
            "Full-text index rows do not match",
        ),
    ],
)
def test_compiler_scans_public_database_after_write(
    snapshot: WorkspaceSnapshot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    statement: str,
    value: str,
    error: str,
) -> None:
    check = snapshot.checks[0].model_copy(update={"rule_payload": {"expected": 25, "tolerance": 1}})
    draft = snapshot.model_copy(update={"checks": (check,)})
    write_public = bundle_compiler._write_public

    def write_with_spoiler(path: Path, active: WorkspaceSnapshot, families: dict[str, str]) -> None:
        write_public(path, active, families)
        with closing(sqlite3.connect(path)) as db, db:
            db.execute(statement, (value,))

    monkeypatch.setattr(bundle_compiler, "_write_public", write_with_spoiler)
    assert not verify_snapshot(draft)
    stage = tmp_path / "stage"
    with pytest.raises(VerificationFailedError, match=error):
        _stage(draft, stage)
    assert not list(stage.iterdir())


def _stage(snapshot: WorkspaceSnapshot, path: Path) -> VerificationReport:
    return ContractABundleCompiler().verify_and_stage(
        snapshot,
        stage_root=path,
        revision="draft-1",
        release_revision="release-1",
    )


def test_quarantined_records_are_excluded(snapshot: WorkspaceSnapshot, tmp_path: Path) -> None:
    extra_task = DraftNode(id="extra", kind="exercise", title="Optional")
    extra_media = DraftMediaAsset(id="other-asset", svg="unsafe")
    extra_prompt = snapshot.materials[0].model_copy(
        update={"id": "extra-prompt", "node_id": "extra"}
    )
    extra_check = snapshot.checks[0].model_copy(update={"step_id": "extra", "task_id": "extra"})
    active = snapshot.model_copy(
        update={
            "nodes": (*snapshot.nodes, extra_task),
            "edges": (*snapshot.edges, DraftEdge(src="extra", relation="targets", dst="goal")),
            "materials": (*snapshot.materials, extra_prompt),
            "checks": (*snapshot.checks, extra_check),
            "aliases": (*snapshot.aliases, DraftAlias(term="optional", node_id="extra")),
            "practice_families": (
                *snapshot.practice_families,
                DraftPracticeFamily(task_id="extra", family="optional"),
            ),
            "media_assets": (*snapshot.media_assets, extra_media),
            "quarantined_ids": ("extra", "other-asset"),
        }
    )
    report = _stage(active, tmp_path)
    assert report.passed and report.staged_dir
    with closing(sqlite3.connect(Path(report.staged_dir) / "public.sqlite")) as db:
        for table, column in (
            ("nodes", "id"),
            ("edges", "src"),
            ("materials", "node_id"),
            ("aliases", "node_id"),
            ("practice_families", "task_id"),
            ("media_assets", "id"),
        ):
            assert (
                db.execute(
                    f"SELECT 1 FROM {table} WHERE {column} IN ('extra', 'other-asset')"
                ).fetchone()
                is None
            )
    with closing(sqlite3.connect(Path(report.staged_dir) / "private.sqlite")) as db:
        assert db.execute("SELECT step_id FROM checks ORDER BY step_id").fetchall() == [("step",)]


def test_failed_verification_leaves_no_stage(snapshot: WorkspaceSnapshot, tmp_path: Path) -> None:
    root = tmp_path / "stage"
    invalid = snapshot.model_copy(update={"quarantined_ids": ("goal",)})
    report = _stage(invalid, root)
    assert not report.passed and report.staged_dir is None
    assert "inventory_target" in {f.code for f in report.findings}
    assert not root.exists()
    with pytest.raises(PublishError):
        ContractABundleCompiler().publish_staged(report, release_dir=tmp_path / "release")


@pytest.mark.parametrize("identifiers", [("", "1"), ("1", " "), (1, "1")])
def test_invalid_release_identifiers(
    snapshot: WorkspaceSnapshot,
    tmp_path: Path,
    identifiers: tuple[str, str],
) -> None:
    with pytest.raises(VerificationFailedError):
        ContractABundleCompiler().verify_and_stage(
            snapshot,
            stage_root=tmp_path,
            revision=identifiers[0],
            release_revision=identifiers[1],
        )
    assert not list(tmp_path.iterdir())


def test_stage_reuse_and_atomic_publish(snapshot: WorkspaceSnapshot, tmp_path: Path) -> None:
    report = _stage(snapshot, tmp_path / "stage")
    assert report.passed and report.staged_dir
    staged = Path(report.staged_dir)
    assert staged == tmp_path / "stage" / report.verification_id
    names = ("public.sqlite", "private.sqlite")
    original_inodes = tuple((staged / file).stat().st_ino for file in names)
    assert _stage(snapshot, tmp_path / "stage") == report
    dest = tmp_path / "releases" / "release-1"
    result = ContractABundleCompiler().publish_staged(report, release_dir=dest)
    assert result.release_dir == str(dest)
    assert result.manifest.course_id == "course"
    assert tuple((dest / file).stat().st_ino for file in names) == original_inodes
    assert not staged.exists()
    assert {file.name for file in dest.iterdir()} == {*names, "manifest.json"}
    with closing(
        sqlite3.connect(f"{(dest / names[0]).as_uri()}?mode=ro&immutable=1", uri=True)
    ) as db:
        assert not db.execute("SELECT 1 FROM sqlite_schema WHERE name = 'checks'").fetchone()
        assert db.execute(
            "SELECT material_id FROM materials_fts WHERE materials_fts MATCH 'product'"
        ).fetchall() == [("prompt",)]


def test_concurrent_publish_reserves_destination(
    snapshot: WorkspaceSnapshot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _stage(snapshot, tmp_path / "first")
    second = _stage(snapshot, tmp_path / "second")
    assert first.staged_dir and second.staged_dir
    first_dir = Path(first.staged_dir)
    dest = tmp_path / "releases" / "release"
    entered_rename = Event()
    allow_rename = Event()
    rename = os.rename

    def pause_first_rename(src: Path, dst: Path) -> None:
        if src == first_dir and dst == dest:
            entered_rename.set()
            assert allow_rename.wait(timeout=5)
        rename(src, dst)

    monkeypatch.setattr(os, "rename", pause_first_rename)
    compiler = ContractABundleCompiler()
    with ThreadPoolExecutor(max_workers=2) as pool:
        winner = pool.submit(compiler.publish_staged, first, release_dir=dest)
        try:
            assert entered_rename.wait(timeout=5)
            loser = pool.submit(compiler.publish_staged, second, release_dir=dest)
            with pytest.raises(PublishError, match="reserved"):
                loser.result(timeout=5)
        finally:
            allow_rename.set()
        published = winner.result(timeout=5)
    assert published.release_dir == str(dest)
    assert Path(second.staged_dir).is_dir()
    assert [path for path in dest.parent.iterdir() if path.is_dir()] == [dest]


def test_publish_can_retry_after_lock_holder_is_killed(
    snapshot: WorkspaceSnapshot, tmp_path: Path
) -> None:
    report = _stage(snapshot, tmp_path / "stage")
    dest = tmp_path / "release"
    lock_hash = sha256(os.fsencode(dest.name)).hexdigest()
    lock = dest.parent / f".publish-{lock_hash}.lock"
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import fcntl, os, signal, sys\n"
            "fd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT, 0o600)\n"
            "fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
            "os.kill(os.getpid(), signal.SIGKILL)\n",
            str(lock),
        ],
        check=False,
        timeout=5,
    )
    assert result.returncode == -9 and lock.is_file()
    published = ContractABundleCompiler().publish_staged(report, release_dir=dest)
    assert published.release_dir == str(dest)


@pytest.mark.parametrize(
    "mode",
    [
        "public.sqlite",
        "private.sqlite",
        "symlink",
        "missing-field",
        "non-int-version",
        "sidecar",
        "stage-link",
        "existing",
        "existing-empty",
        "existing-link",
    ],
)
def test_publish_rejects_tamper_and_existing_destinations(
    snapshot: WorkspaceSnapshot, tmp_path: Path, mode: str
) -> None:
    report = _stage(snapshot, tmp_path / "stage")
    assert report.staged_dir
    staged = Path(report.staged_dir)
    dest = tmp_path / "release"
    if mode.endswith(".sqlite"):
        (staged / mode).write_bytes(b"tampered")
    elif mode == "symlink":
        public = staged / "public.sqlite"
        external = public.rename(tmp_path / "external.sqlite")
        public.symlink_to(external)
    elif mode in {"missing-field", "non-int-version"}:
        manifest = staged / "manifest.json"
        raw = manifest.read_text()
        raw = (
            raw.replace('  "schema_version": 1,\n', "")
            if mode == "missing-field"
            else raw.replace(
                '"schema_version": 1',
                '"schema_version": true',
            )
        )
        manifest.write_text(raw)
    elif mode == "sidecar":
        (staged / "public.sqlite-wal").touch()
    elif mode == "stage-link":
        link = tmp_path / "link"
        link.symlink_to(staged)
        report = report.model_copy(update={"staged_dir": str(link)})
    elif mode == "existing-link":
        dest.symlink_to(tmp_path / "missing")
    else:
        dest.mkdir()
        if mode == "existing":
            (dest / "marker").touch()
    with pytest.raises(PublishError):
        ContractABundleCompiler().publish_staged(report, release_dir=dest)
    assert staged.is_dir()
    if not mode.startswith("existing"):
        assert not dest.exists()


def test_rehashed_database_does_not_match_verified_report(
    snapshot: WorkspaceSnapshot, tmp_path: Path
) -> None:
    report = _stage(snapshot, tmp_path / "stage")
    assert report.staged_dir
    staged = Path(report.staged_dir)
    payload = b"tampered"
    (staged / "private.sqlite").write_bytes(payload)
    manifest = staged / "manifest.json"
    data = json.loads(manifest.read_text())
    data["private_sha256"] = sha256(payload).hexdigest()
    manifest.write_text(json.dumps(data))
    dest = tmp_path / "release"
    with pytest.raises(PublishError, match="manifest hashes"):
        ContractABundleCompiler().publish_staged(report, release_dir=dest)
    assert staged.is_dir() and not dest.exists()


def test_publish_rejects_destination_inside_stage(
    snapshot: WorkspaceSnapshot, tmp_path: Path
) -> None:
    report = _stage(snapshot, tmp_path / "stage")
    assert report.staged_dir
    dest = Path(report.staged_dir) / "child" / "new-release"
    with pytest.raises(PublishError, match="outside"):
        ContractABundleCompiler().publish_staged(report, release_dir=dest)
    assert not dest.parent.exists()


def test_concurrent_staging_reuses_one_complete_bundle(
    snapshot: WorkspaceSnapshot, tmp_path: Path
) -> None:
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(_stage, snapshot, tmp_path)
        second = pool.submit(_stage, snapshot, tmp_path)
        report = first.result()
        assert second.result() == report
    assert report.staged_dir
    assert list(tmp_path.iterdir()) == [Path(report.staged_dir)]


def test_restage_replaces_corruption(snapshot: WorkspaceSnapshot, tmp_path: Path) -> None:
    report = _stage(snapshot, tmp_path / "stage")
    assert report.staged_dir
    staged = Path(report.staged_dir)
    private = staged / "private.sqlite"
    initial = private.read_bytes()
    private.write_bytes(b"damaged")
    assert _stage(snapshot, tmp_path / "stage") == report
    assert private.read_bytes() == initial
    assert list(staged.parent.iterdir()) == [staged]


def test_restage_restores_displaced_directory_if_install_fails(
    snapshot: WorkspaceSnapshot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report = _stage(snapshot, tmp_path)
    assert report.staged_dir
    destination = Path(report.staged_dir)
    private = destination / "private.sqlite"
    private.write_bytes(b"damaged")
    rename = os.rename

    def fail_install(src: Path, dst: Path) -> None:
        if src.name == "bundle" and dst == destination and not dst.exists():
            raise OSError("simulated install failure")
        rename(src, dst)

    monkeypatch.setattr(os, "rename", fail_install)
    with pytest.raises(VerificationFailedError, match="simulated install failure"):
        _stage(snapshot, tmp_path)
    assert private.read_bytes() == b"damaged"
    assert list(tmp_path.iterdir()) == [destination]


@pytest.mark.parametrize(
    ("rule_kind", "payload"),
    [
        ("numeric_tolerance", {"expected": 25, "tolerance": 1}),
        ("numeric_components", {"components": {"z": 3, "a": 5}, "tolerance": 1}),
    ],
)
def test_outer_payload_key_order_does_not_change_verification_or_private_hash(
    snapshot: WorkspaceSnapshot,
    tmp_path: Path,
    rule_kind: CheckRuleKind,
    payload: dict[str, JsonValue],
) -> None:
    first_check = snapshot.checks[0].model_copy(
        update={"rule_kind": rule_kind, "rule_payload": payload}
    )
    second_check = first_check.model_copy(update={"rule_payload": dict(reversed(payload.items()))})
    first = _stage(snapshot.model_copy(update={"checks": (first_check,)}), tmp_path / "first")
    second = _stage(snapshot.model_copy(update={"checks": (second_check,)}), tmp_path / "second")
    assert first.staged_dir and second.staged_dir
    assert first.verification_id == second.verification_id
    with closing(sqlite3.connect(Path(first.staged_dir) / "private.sqlite")) as db:
        (serialized,) = db.execute("SELECT rule_payload FROM checks").fetchone()
    assert tuple(json.loads(serialized)) == tuple(sorted([*payload, "aspect_id", "task_id"]))
    first_manifest = json.loads((Path(first.staged_dir) / "manifest.json").read_text())
    second_manifest = json.loads((Path(second.staged_dir) / "manifest.json").read_text())
    assert first_manifest["private_sha256"] == second_manifest["private_sha256"]


def test_component_order_changes_verification_and_private_hash(
    snapshot: WorkspaceSnapshot, tmp_path: Path
) -> None:
    def with_components(values: dict[str, JsonValue]) -> WorkspaceSnapshot:
        check = snapshot.checks[0].model_copy(
            update={
                "rule_kind": "numeric_components",
                "rule_payload": {"components": values},
            }
        )
        return snapshot.model_copy(update={"checks": (check,)})

    first = _stage(with_components({"z": 3, "a": 5}), tmp_path)
    second = _stage(with_components({"a": 5, "z": 3}), tmp_path)
    assert first.staged_dir and second.staged_dir
    assert first.verification_id != second.verification_id
    first_manifest = json.loads((Path(first.staged_dir) / "manifest.json").read_text())
    second_manifest = json.loads((Path(second.staged_dir) / "manifest.json").read_text())
    assert first_manifest["private_sha256"] != second_manifest["private_sha256"]


def test_exercise_targeting_two_goals_is_rejected(snapshot: WorkspaceSnapshot) -> None:
    span = snapshot.spans[0].span_id
    second_goal = DraftNode(
        id="another-goal",
        kind="goal",
        title="Second Goal",
        state="ready",
        source_span_ids=(span,),
    )
    assert snapshot.inventory is not None
    updated = snapshot.model_copy(
        update={
            "nodes": (*snapshot.nodes, second_goal),
            "edges": (
                *snapshot.edges,
                DraftEdge(src="task", relation="targets", dst="another-goal"),
            ),
            "inventory": snapshot.inventory.model_copy(
                update={
                    "items": (
                        *snapshot.inventory.items,
                        TargetInventoryItem(
                            target_id="another-goal",
                            kind="goal",
                            title="Second Goal",
                            min_exercises=1,
                        ),
                    )
                }
            ),
        }
    )
    codes = {f.code for f in verify_snapshot(updated)}
    assert "exercise_target" in codes
    assert "inventory_exercises" in codes


def test_check_step_shared_by_two_exercises_is_rejected(snapshot: WorkspaceSnapshot) -> None:
    span = snapshot.spans[0].span_id
    second_task = DraftNode(
        id="another-task",
        kind="exercise",
        title="Other Exercise",
        state="ready",
        source_span_ids=(span,),
    )
    updated = snapshot.model_copy(
        update={
            "nodes": (*snapshot.nodes, second_task),
            "edges": (
                *snapshot.edges,
                DraftEdge(src="another-task", relation="targets", dst="goal"),
                DraftEdge(src="another-task", relation="contains", dst="step"),
            ),
        }
    )
    codes = {f.code for f in verify_snapshot(updated)}
    assert "step_parent" in codes


def test_required_aspect_requires_active_check_with_aspect_id(snapshot: WorkspaceSnapshot) -> None:
    check_without_aspect = snapshot.checks[0].model_copy(update={"aspect_id": None})
    updated = snapshot.model_copy(update={"checks": (check_without_aspect,)})
    codes = {f.code for f in verify_snapshot(updated)}
    assert "inventory_aspects" in codes


@pytest.mark.parametrize(
    "svg",
    [
        '<svg><circle r="1"/></svg>',
        '<svg xmlns="http://www.w3.org/2000/svg"><circle xmlns="" r="1"/></svg>',
    ],
)
def test_svg_requires_qualified_root_and_children(snapshot: WorkspaceSnapshot, svg: str) -> None:
    asset = snapshot.media_assets[0].model_copy(update={"svg": svg})
    updated = snapshot.model_copy(update={"media_assets": (asset,)})
    codes = {f.code for f in verify_snapshot(updated)}
    assert "unsafe_svg" in codes


def test_exercise_template_renderer_conforms_to_port() -> None:
    renderer: TemplateRendererPort = ExerciseTemplateRenderer()
    rendered = renderer.render(
        ExerciseTemplate(
            prompt_template="Compute {a} + {b}.",
            variables={"a": 2, "b": 5},
            rule_kind="numeric_tolerance",
            answer_expressions={"expected": "a + b"},
        )
    )
    assert rendered.prompt == "Compute 2 + 5."
    assert rendered.rule_payload == {"expected": 7.0}


@pytest.mark.parametrize(("node_id", "max_help"), [("goal", 0), ("step", 4)])
def test_named_task_spoiler_is_blocked_across_nodes_and_help_levels(
    snapshot: WorkspaceSnapshot, node_id: str, max_help: int
) -> None:
    leaked = DraftMaterial(
        id="named-leak",
        node_id=node_id,
        kind="explanation",
        text="For exercise task, the answer is 25.",
        source_ref="lesson.txt",
        max_help=max_help,
        source_span_ids=(snapshot.spans[0].span_id,),
        state="ready",
    )
    updated = snapshot.model_copy(update={"materials": (*snapshot.materials, leaked)})
    assert "spoiler" in {f.code for f in verify_snapshot(updated)}


@pytest.mark.parametrize("text", ["Solution: (20,25)", "Solution: 20,25", "Solution: [[20,25]]"])
def test_unspaced_tuple_and_nested_json_component_spoilers_are_blocked(
    snapshot: WorkspaceSnapshot, text: str
) -> None:
    check = snapshot.checks[0].model_copy(
        update={
            "rule_kind": "numeric_components",
            "rule_payload": {"components": {"first": 20, "second": 25}},
        }
    )
    hint = DraftMaterial(
        id="tuple-leak",
        node_id="step",
        kind="hint",
        text=text,
        source_ref="lesson.txt",
        max_help=1,
        source_span_ids=(snapshot.spans[0].span_id,),
        state="ready",
    )
    updated = snapshot.model_copy(
        update={"checks": (check,), "materials": (*snapshot.materials, hint)}
    )
    assert "spoiler" in {f.code for f in verify_snapshot(updated)}


def test_material_id_disclosing_private_rule_is_blocked(snapshot: WorkspaceSnapshot) -> None:
    leaked_id = snapshot.materials[0].model_copy(update={"id": "exact_choice-hint"})
    updated = snapshot.model_copy(update={"materials": (leaked_id,)})
    assert "spoiler" in {f.code for f in verify_snapshot(updated)}


@pytest.mark.parametrize("tamper", ["symlink_dir", "symlink_file", "directory_as_file"])
def test_verify_published_uses_nofollow_regular_descriptors(
    snapshot: WorkspaceSnapshot, tmp_path: Path, tamper: str
) -> None:
    from ai_tutor_content_agent.bundle.contracts import ReleaseIntegrityError

    compiler = ContractABundleCompiler()
    report = _stage(snapshot, tmp_path / "stage")
    release = compiler.publish_staged(report, release_dir=tmp_path / "release")
    release_dir = Path(release.release_dir)

    if tamper == "symlink_dir":
        linked = tmp_path / "linked-release"
        linked.symlink_to(release_dir)
        target = release.model_copy(update={"release_dir": str(linked)})
    elif tamper == "symlink_file":
        public = release_dir / "public.sqlite"
        moved = tmp_path / "outside.sqlite"
        public.rename(moved)
        public.symlink_to(moved)
        target = release
    else:
        public = release_dir / "public.sqlite"
        public.unlink()
        public.mkdir()
        target = release

    with pytest.raises(ReleaseIntegrityError):
        compiler.verify_published(target)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="Requires POSIX FIFOs.")
def test_verify_published_rejects_fifo_without_blocking(
    snapshot: WorkspaceSnapshot, tmp_path: Path
) -> None:
    compiler = ContractABundleCompiler()
    release = compiler.publish_staged(
        _stage(snapshot, tmp_path / "stage"), release_dir=tmp_path / "release"
    )
    public = Path(release.release_dir) / "public.sqlite"
    public.unlink()
    os.mkfifo(public)

    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from ai_tutor_content_agent.bundle.compiler import ContractABundleCompiler
from ai_tutor_content_agent.bundle.contracts import PublishedRelease, ReleaseIntegrityError

try:
    ContractABundleCompiler().verify_published(PublishedRelease.model_validate_json(sys.stdin.read()))
except ReleaseIntegrityError:
    pass
else:
    raise AssertionError("The release contains a FIFO.")
""",
        ],
        input=release.model_dump_json(),
        text=True,
        timeout=5,
        check=True,
    )
