import json
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

import pytest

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
    TargetInventory,
    TargetInventoryItem,
    WorkspaceSnapshot,
)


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
        "<svg><script/></svg>",
        "<svg><foreignObject/></svg>",
        "<svg onload='start()'/>",
        "<svg><a href='java&#x09;script:start()'/></svg>",
        "<svg><image href='data:a'/></svg>",
        '<svg><iframe xmlns="http://www.w3.org/1999/xhtml" srcdoc="&lt;p>Text"/></svg>',
        '<svg><meta http-equiv="refresh" content="0;url=https://example.org"/></svg>',
        '<svg><object data="https://example.org"/></svg>',
        '<svg><image href="https://example.org/graphic.svg"/></svg>',
        '<svg><use href="https://example.org/graphic.svg#a"/></svg>',
        '<svg><a href="https://example.org"/></svg>',
        "<svg><style>@import url(https://example.org/style.css)</style></svg>",
        '<svg><path style="fill: red"/></svg>',
        '<svg><path fill="url(https://example.org/gradient.svg#a)"/></svg>',
        '<svg><path clip-path="url(#local) url(https://example.org/clip.svg#a)"/></svg>',
        '<svg><path stroke="url(//#a)"/></svg>',
        '<svg><path marker-end="url(#9marker)"/></svg>',
        '<svg><path fill="u&#x5c;72l(https://example.org/fill.svg#a)"/></svg>',
        '<svg><g xmlns="urn:foreign"/></svg>',
        '<svg xmlns:xlink="http://www.w3.org/1999/xlink"><use xlink:href="/a.svg#x"/></svg>',
        '<svg><text id="java&#x9;script:alert"/></svg>',
        "<?custom data?><svg/>",
        "<?xml version='1.0'?><svg/>",
        "<svg><?xml-stylesheet href='test.css'?></svg>",
        "<!DOCTYPE svg [<!ENTITY x 'content'>]><svg>&x;</svg>",
        "<!ENTITY x 'content'><svg/>",
        "<svg>",
        "<text/>",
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
    assert (Path(first.staged_dir) / "private.sqlite").read_bytes() != (
        Path(second.staged_dir) / "private.sqlite"
    ).read_bytes()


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
        "<svg><circle r='1'/></svg>",
        '<svg xmlns="http://www.w3.org/2000/svg"><circle xmlns="" r="1"/></svg>',
        '<svg xmlns="http://www.w3.org/2000/svg"><!--><img src=x onerror=alert(1)>--></svg>',
        '<svg xmlns="http://www.w3.org/2000/svg"><desc><![CDATA[><img src=x/>]]></desc></svg>',
    ],
)
def test_svg_rejects_unqualified_comments_and_cdata(snapshot: WorkspaceSnapshot, svg: str) -> None:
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
