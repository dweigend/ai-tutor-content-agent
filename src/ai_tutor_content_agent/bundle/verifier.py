"""Deterministic checks for the active Contract A draft."""

import json
import re
from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from graphlib import CycleError, TopologicalSorter
from hashlib import sha256
from xml.etree import ElementTree

from ..workspace.contracts import (
    DraftCheck,
    DraftEdge,
    DraftNode,
    EdgeRelation,
    TargetInventory,
    WorkspaceSnapshot,
)
from ._rules import (
    canonical_rule_payload,
    finite_number,
    nonempty_trimmed,
    valid_rule_payload,
)
from .contracts import VerificationFinding

type _Edges = set[tuple[str, EdgeRelation, str]]

_EDGE_KINDS = {
    "targets": {("exercise", "goal"), ("concept", "goal")},
    "contains": {
        ("exercise", "check_step"),
        ("module", "module"),
        ("module", "goal"),
        ("module", "concept"),
        ("module", "page"),
        ("module", "exercise"),
    },
    "targets_aspect": {("check_step", "concept"), ("exercise", "concept")},
    "aspect_of": {("concept", "goal")},
}
_HELP_LEVELS = {"prompt": {0}, "definition": {0}, "hint": {1, 2, 3}, "explanation": {0, 4}}
_SQLITE_NOCASE = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")
_PRIVATE_MARKER = re.compile(
    r"\b(?:rule_payload|rule_kind|numeric_tolerance|numeric_components|exact_choice|transfer_family)\b"
)
_ANSWER_LABEL = re.compile(
    r"\b(?:answer|solution|result|resultat|antwort|lösung|richtige\s+antwort|ergebnis)"
    r"\b(?:\s*[:=]|\s+(?:is|ist)\b)\s*"
)
_NUMBER = r"[+-]?(?:[0-9]+(?:[.,][0-9]+)?|[.,][0-9]+)(?:e[+-]?[0-9]+)?(?!\w|[.,][0-9])"
_COMPONENT = re.compile(rf"(?:[\"']?\w+[\"']?\s*[:=]\s*)?({_NUMBER})")
_COMPONENT_SEPARATOR = re.compile(r"(?:\s*[,;]\s*|\s+)")
_DECLARATION = re.compile(r"<[!?]")
_SVG_NAMESPACE = "{http://www.w3.org/2000/svg}"
_SVG_ELEMENTS = frozenset(
    "svg g defs title desc path circle ellipse rect line polyline polygon text tspan use "
    "linearGradient radialGradient stop clipPath marker".split()
)
_SVG_HREFS = {"href", "{http://www.w3.org/1999/xlink}href"}
_SVG_PAINT = {"fill", "stroke", "clip-path", "marker-start", "marker-mid", "marker-end"}
_SVG_ATTRIBUTES = (
    _SVG_HREFS
    | _SVG_PAINT
    | frozenset(
        (
            "id class transform viewBox preserveAspectRatio width height x y dx dy x1 y1 x2 y2 "
            "cx cy r rx ry d points pathLength opacity fill-opacity fill-rule stroke-opacity "
            "stroke-width stroke-linecap stroke-linejoin stroke-miterlimit stroke-dasharray "
            "stroke-dashoffset color clip-rule clipPathUnits font-family font-size font-weight "
            "font-style text-anchor dominant-baseline alignment-baseline baseline-shift "
            "letter-spacing word-spacing rotate textLength lengthAdjust gradientUnits "
            "gradientTransform spreadMethod fx fy fr offset stop-color stop-opacity "
            "markerWidth markerHeight markerUnits refX refY orient"
        ).split()
    )
)
_FRAGMENT = r"#[A-Za-z_][A-Za-z0-9_.-]*"
_LOCAL_URL = re.compile(rf"\burl\({_FRAGMENT}\)", re.IGNORECASE | re.ASCII)
_URL_FUNCTION = re.compile(r"\burl\s*\(", re.IGNORECASE)


def _error(code: str, message: str, target: str | None = None) -> VerificationFinding:
    return VerificationFinding(code=code, severity="error", message=message, target_id=target)


def valid_identifier(value: object) -> bool:
    """Check the identifier length supported by the pinned consumer."""
    return isinstance(value, str) and bool(value.strip()) and len(value) <= 128


def active_snapshot(snapshot: WorkspaceSnapshot) -> WorkspaceSnapshot:
    """Select and order records included in both verification and compilation."""
    excluded = set(snapshot.quarantined_ids)
    return snapshot.model_copy(
        update={
            "nodes": tuple(
                sorted((n for n in snapshot.nodes if n.id not in excluded), key=lambda n: n.id)
            ),
            "edges": tuple(
                sorted(
                    (e for e in snapshot.edges if excluded.isdisjoint((e.src, e.dst))),
                    key=lambda e: (e.src, e.relation, e.dst),
                )
            ),
            "materials": tuple(
                sorted(
                    (m for m in snapshot.materials if excluded.isdisjoint((m.id, m.node_id))),
                    key=lambda m: m.id,
                )
            ),
            "aliases": tuple(
                sorted(
                    (a for a in snapshot.aliases if a.node_id not in excluded),
                    key=lambda a: (a.term, a.node_id),
                )
            ),
            "practice_families": tuple(
                sorted(
                    (f for f in snapshot.practice_families if f.task_id not in excluded),
                    key=lambda f: f.task_id,
                )
            ),
            "media_assets": tuple(
                sorted(
                    (a for a in snapshot.media_assets if a.id not in excluded),
                    key=lambda a: a.id,
                )
            ),
            "checks": tuple(
                sorted(
                    (
                        c.model_copy(
                            update={"rule_payload": canonical_rule_payload(c.rule_payload)}
                        )
                        for c in snapshot.checks
                        if excluded.isdisjoint((c.step_id, c.task_id, c.target_id, c.aspect_id))
                    ),
                    key=lambda c: c.step_id,
                )
            ),
        },
    )


def _prompted_targets(
    snapshot: WorkspaceSnapshot, nodes: dict[str, DraftNode]
) -> set[tuple[str, str]]:
    prompts = {
        m.node_id
        for m in snapshot.materials
        if m.kind == "prompt" and m.max_help == 0 and m.state == "ready"
    }
    contained = {
        (edge.src, edge.dst)
        for edge in snapshot.edges
        if edge.relation == "contains"
        and edge.dst in nodes
        and nodes[edge.dst].kind == "check_step"
        and nodes[edge.dst].state == "ready"
    }
    return {
        (check.task_id, check.target_id)
        for check in snapshot.checks
        if check.state == "ready"
        and check.step_id in prompts
        and (check.step_id == check.task_id or (check.task_id, check.step_id) in contained)
    }


def _practiced_aspects(
    snapshot: WorkspaceSnapshot,
    exercise_ids: dict[str, set[str]],
    targeted_aspects: dict[str, set[str]],
) -> dict[str, set[str]]:
    practiced: dict[str, set[str]] = defaultdict(set)
    for check in snapshot.checks:
        if (
            check.state == "ready"
            and check.aspect_id is not None
            and check.task_id in exercise_ids[check.target_id]
            and (
                check.aspect_id in targeted_aspects[check.step_id]
                or check.aspect_id in targeted_aspects[check.task_id]
            )
        ):
            practiced[check.target_id].add(check.aspect_id)
    return practiced


def _inventory(
    snapshot: WorkspaceSnapshot, valid_spans: set[str], prompted_targets: set[tuple[str, str]]
) -> Iterator[VerificationFinding]:
    inventory = snapshot.inventory
    if inventory is None:
        yield _error("inventory_unfrozen", "Freeze the target inventory before release")
        return
    if inventory.course_id != snapshot.course_id:
        yield _error("inventory_course", "The frozen inventory belongs to another course")
    if inventory.source_root_sha256 != snapshot.source_root_sha256:
        yield _error(
            "inventory_source_root",
            "The active source bundle diverged from the frozen target inventory",
        )
    ready = {node.id: node for node in snapshot.nodes if node.state == "ready"}
    exercise_ids: dict[str, set[str]] = defaultdict(set)
    aspects: dict[str, set[str]] = defaultdict(set)
    targeted_aspects: dict[str, set[str]] = defaultdict(set)
    for edge in snapshot.edges:
        source, dest = ready.get(edge.src), ready.get(edge.dst)
        if source is None or dest is None:
            continue
        match edge.relation, source.kind, dest.kind:
            case "targets", "exercise", "goal":
                if (source.id, dest.id) in prompted_targets:
                    exercise_ids[dest.id].add(source.id)
            case "aspect_of", "concept", "goal":
                aspects[dest.id].add(source.id)
            case "targets_aspect", ("exercise" | "check_step"), "concept":
                targeted_aspects[source.id].add(dest.id)

    practiced_by_goal = _practiced_aspects(snapshot, exercise_ids, targeted_aspects)
    yield from _inventory_targets(
        inventory, valid_spans, ready, exercise_ids, aspects, practiced_by_goal
    )


def _inventory_targets(
    inventory: TargetInventory,
    valid_spans: set[str],
    ready: dict[str, DraftNode],
    exercise_ids: dict[str, set[str]],
    aspects: dict[str, set[str]],
    practiced_by_goal: dict[str, set[str]],
) -> Iterator[VerificationFinding]:
    for item in sorted(inventory.items, key=lambda item: item.target_id):
        node = ready.get(item.target_id)
        if node is None or node.kind != item.kind:
            yield _error(
                "inventory_target",
                "Missing ready inventory target of the required kind",
                item.target_id,
            )
            continue
        if not set(item.required_source_span_ids) <= valid_spans.intersection(node.source_span_ids):
            yield _error(
                "inventory_evidence", "Inventory target lacks required source spans", node.id
            )
        if len(exercise_ids[node.id]) < item.min_exercises:
            yield _error(
                "inventory_exercises",
                "Inventory target has too few ready, gradable exercises",
                node.id,
            )
        if not set(item.required_aspects) <= aspects[node.id] & practiced_by_goal[node.id]:
            yield _error(
                "inventory_aspects",
                "Inventory target lacks required linked and practiced aspects",
                node.id,
            )


def _edge_findings(
    edges: tuple[DraftEdge, ...], nodes: dict[str, DraftNode]
) -> Iterator[VerificationFinding]:
    for edge in edges:
        source, dest = nodes.get(edge.src), nodes.get(edge.dst)
        if source is None or dest is None:
            yield _error(
                "dangling_edge",
                f"Edge {edge.relation!r} refers to missing node {edge.dst!r}",
                edge.src,
            )
        elif source.id == dest.id:
            yield _error("self_loop", "Graph edges may not point to themselves", source.id)
        elif (
            edge.relation != "requires"
            and (source.kind, dest.kind) not in _EDGE_KINDS[edge.relation]
        ):
            yield _error(
                "edge_kinds",
                f"Invalid {edge.relation!r} edge from {source.kind} to {dest.kind}",
                source.id,
            )
    for relation in ("requires", "contains"):
        sorter = TopologicalSorter[str]()
        for edge in edges:
            if edge.relation == relation:
                sorter.add(edge.src, edge.dst)
        try:
            sorter.prepare()
        except CycleError:
            yield _error(f"{relation}_cycle", f"Graph contains a cycle in {relation!r} edges")


def _practice_structure(
    snapshot: WorkspaceSnapshot, nodes: dict[str, DraftNode], prompted: set[str]
) -> Iterator[VerificationFinding]:
    target_goals: dict[str, set[str]] = defaultdict(set)
    step_parents: dict[str, set[str]] = defaultdict(set)
    for edge in snapshot.edges:
        if edge.relation == "targets" and edge.dst in nodes and nodes[edge.dst].kind == "goal":
            target_goals[edge.src].add(edge.dst)
        if edge.relation == "contains" and edge.src in nodes and nodes[edge.src].kind == "exercise":
            step_parents[edge.dst].add(edge.src)
    check_ids = {check.step_id for check in snapshot.checks}
    prompts = {m.node_id for m in snapshot.materials if m.kind == "prompt" and m.max_help == 0}
    for node in nodes.values():
        if node.kind == "exercise" and len(target_goals[node.id]) != 1:
            yield _error("exercise_target", "Exercise must target exactly one goal", node.id)
        if node.kind == "exercise" and node.id not in prompted:
            yield _error("exercise_check", "Exercise needs a prompted grading check", node.id)
        if node.kind == "check_step" and len(step_parents[node.id]) != 1:
            yield _error("step_parent", "Check step must belong to exactly one exercise", node.id)
        if node.kind == "check_step" and node.id not in check_ids:
            yield _error("step_check", "Check step needs a grading rule", node.id)
        if (node.kind == "check_step" or node.id in check_ids) and node.id not in prompts:
            yield _error("step_prompt", "Graded step needs a level-zero prompt", node.id)


def _record_findings(snapshot: WorkspaceSnapshot, spans: set[str]) -> Iterator[VerificationFinding]:
    for item_id, record in (
        *((node.id, node) for node in snapshot.nodes),
        *((material.id, material) for material in snapshot.materials),
        *((check.step_id, check) for check in snapshot.checks),
        *((asset.id, asset) for asset in snapshot.media_assets),
    ):
        if not valid_identifier(item_id):
            yield _error("item_identifier", "Item ID must contain 1 to 128 characters", item_id)
        if record.state != "ready":
            yield _error("item_state", f"Included {type(record).__name__} must be ready", item_id)
        evidence_optional = isinstance(record, DraftNode) and record.kind == "module"
        if (not evidence_optional or record.source_span_ids) and (
            not record.source_span_ids or not spans.issuperset(record.source_span_ids)
        ):
            yield _error(
                "item_grounding",
                f"Included {type(record).__name__} lacks valid source spans",
                item_id,
            )


def _check_findings(
    check: DraftCheck, nodes: dict[str, DraftNode], edges: _Edges
) -> Iterator[VerificationFinding]:
    task, step, goal, aspect = (
        nodes.get(check.task_id),
        nodes.get(check.step_id),
        nodes.get(check.target_id),
        nodes.get(check.aspect_id) if check.aspect_id is not None else None,
    )
    if task is None or task.kind != "exercise" or goal is None or goal.kind != "goal":
        yield _error(
            "check_reference", "Check must reference an exercise and a goal", check.step_id
        )
    if step is None or (check.step_id != check.task_id and step.kind != "check_step"):
        yield _error(
            "check_step", "Check must refer to an exercise or its check step", check.step_id
        )
    if check.step_id != check.task_id and (check.task_id, "contains", check.step_id) not in edges:
        yield _error("check_parent", "Check step is not contained by its exercise", check.step_id)
    if (check.task_id, "targets", check.target_id) not in edges:
        yield _error("check_target", "Check's exercise does not target its goal", check.step_id)
    if check.aspect_id is not None and (
        aspect is None
        or aspect.kind != "concept"
        or (check.aspect_id, "aspect_of", check.target_id) not in edges
        or not any(
            (node_id, "targets_aspect", check.aspect_id) in edges
            for node_id in (check.step_id, check.task_id)
        )
    ):
        yield _error(
            "check_aspect", "Check must target an aspect linked to its goal", check.step_id
        )
    if check.transfer_family is not None and not (
        valid_identifier(check.transfer_family) and nonempty_trimmed(check.transfer_family)
    ):
        yield _error(
            "check_family",
            "Transfer family must contain 1 to 128 trimmed characters",
            check.step_id,
        )
    if (
        type(check.rule_version) is not int
        or check.rule_version != 1
        or not valid_rule_payload(check.rule_kind, check.rule_payload)
    ):
        yield _error(
            "check_payload",
            "Check payload does not match a supported version-one rule",
            check.step_id,
        )


def _safe_svg_attribute(name: str, value: str) -> bool:
    if name not in _SVG_ATTRIBUTES:
        return False
    normalized = re.sub(r"[\x00-\x20\x7f]+", "", value.casefold())
    if "javascript:" in normalized or "data:" in normalized:
        return False
    if name in _SVG_HREFS:
        return re.fullmatch(_FRAGMENT, value) is not None
    if name in _SVG_PAINT:
        # CSS escapes and comments can obscure URL tokens.
        return (
            "\\" not in value
            and "/*" not in value
            and (not _URL_FUNCTION.search(_LOCAL_URL.sub("", value)))
        )
    return True


def _safe_svg(svg: str) -> bool:
    if _DECLARATION.search(svg):
        return False
    try:
        root = ElementTree.fromstring(svg)
    except (ElementTree.ParseError, ValueError):
        return False
    if root.tag != f"{_SVG_NAMESPACE}svg":
        return False
    for element in root.iter():
        if (
            not element.tag.startswith(_SVG_NAMESPACE)
            or element.tag.removeprefix(_SVG_NAMESPACE) not in _SVG_ELEMENTS
        ):
            return False
        if not all(_safe_svg_attribute(name, value) for name, value in element.attrib.items()):
            return False
    return True


def _material_findings(
    snapshot: WorkspaceSnapshot, nodes: dict[str, DraftNode]
) -> Iterator[VerificationFinding]:
    for material in snapshot.materials:
        if material.node_id not in nodes:
            yield _error("material_node", "Material refers to a missing node", material.id)
        if not material.text.strip() or not valid_identifier(material.source_ref):
            yield _error(
                "material_content", "Material must have text and a source reference", material.id
            )
        if material.max_help not in _HELP_LEVELS[material.kind]:
            yield _error("material_help", "Material kind and help level do not match", material.id)


def _metadata_findings(
    snapshot: WorkspaceSnapshot, nodes: dict[str, DraftNode]
) -> Iterator[VerificationFinding]:
    for node in nodes.values():
        if not nonempty_trimmed(node.title):
            yield _error("node_title", "Node title must be non-empty and trimmed", node.id)
    for alias in snapshot.aliases:
        if not nonempty_trimmed(alias.term):
            yield _error("alias_term", "Alias term must be non-empty and trimmed", alias.node_id)
        if alias.node_id not in nodes:
            yield _error("alias_node", "Alias refers to a missing node", alias.node_id)


def _family_findings(
    snapshot: WorkspaceSnapshot, nodes: dict[str, DraftNode]
) -> Iterator[VerificationFinding]:
    assignments: dict[str, set[str]] = defaultdict(set)
    for family in snapshot.practice_families:
        if not (valid_identifier(family.family) and nonempty_trimmed(family.family)):
            yield _error(
                "family_identifier",
                "Practice family must contain 1 to 128 trimmed characters",
                family.task_id,
            )
        if family.task_id not in nodes or nodes[family.task_id].kind != "exercise":
            yield _error("family_task", "Practice family must refer to an exercise", family.task_id)
        assignments[family.task_id].add(family.family)
    for check in snapshot.checks:
        if check.transfer_family is not None:
            assignments[check.task_id].add(check.transfer_family)
    for task_id in sorted(assignments):
        if len(assignments[task_id]) > 1:
            yield _error("family_conflict", "Exercise has conflicting family assignments", task_id)


def _media_findings(snapshot: WorkspaceSnapshot) -> Iterator[VerificationFinding]:
    for asset in snapshot.media_assets:
        if not _safe_svg(asset.svg):
            yield _error("unsafe_svg", "Media asset is not a safe SVG", asset.id)


def _answers(check: DraftCheck) -> tuple[str | float, ...]:
    expected = check.rule_payload.get("expected")
    if check.rule_kind == "exact_choice" and isinstance(expected, str) and expected.strip():
        return (expected.casefold(),)
    components = check.rule_payload.get("components")
    if check.rule_kind == "numeric_components" and isinstance(components, dict):
        return tuple(
            float(v) for v in components.values() if isinstance(v, int | float) and finite_number(v)
        )
    if (
        check.rule_kind == "numeric_tolerance"
        and isinstance(expected, int | float)
        and finite_number(expected)
    ):
        return (float(expected),)
    return ()


def _tolerance(check: DraftCheck) -> float:
    tolerance = check.rule_payload.get("tolerance", 0)
    if isinstance(tolerance, int | float) and finite_number(tolerance):
        return float(tolerance)
    return 0.0


def _mentions(text: str, answer: str | float, tolerance: float, *, at_start: bool = False) -> bool:
    prefix = "^" if at_start else r"(?<![\w.-])"
    if isinstance(answer, str):
        return bool(re.search(prefix + re.escape(answer) + r"(?!\w|[-.][\w])", text))
    return any(
        abs(float(match.group().replace(",", ".")) - answer) <= tolerance
        for match in re.finditer(prefix + _NUMBER, text)
    )


def _json_numbers(value: object, depth: int = 0) -> Iterator[float]:
    if isinstance(value, int | float) and finite_number(value):
        yield float(value)
    elif isinstance(value, str) and re.fullmatch(_NUMBER, value.strip()):
        yield float(value.replace(",", "."))
    elif depth < 2 and isinstance(value, dict):
        for item in value.values():
            yield from _json_numbers(item, depth + 1)
    elif depth < 2 and isinstance(value, list):
        for item in value:
            yield from _json_numbers(item, depth + 1)


def _labeled_components(value: str) -> Iterator[float]:
    if value.startswith(("[", "{")):
        try:
            decoded, _ = json.JSONDecoder().raw_decode(value)
        except (ValueError, RecursionError):
            pass
        else:
            yield from _json_numbers(decoded)
            return
    # Parse a leading list or named values, including unspaced comma-separated tuples.
    cleaned = value.lstrip("[({ ")
    offset = 0
    while component := _COMPONENT.match(cleaned, offset):
        token = component[1]
        yield float(token.replace(",", "."))
        if "," in token:
            for piece in token.split(","):
                if re.fullmatch(r"[+-]?[0-9]+", piece):
                    yield float(piece)
        separator = _COMPONENT_SEPARATOR.match(cleaned, component.end())
        if separator is None:
            break
        offset = separator.end()


def _labeled_spoiler(
    text: str, answers: tuple[str | float, ...], tolerance: float, *, components: bool
) -> bool:
    for label in _ANSWER_LABEL.finditer(text):
        value = text[label.end() :].lstrip("`'\"“‘* ")
        if components:
            if any(
                abs(component - answer) <= tolerance
                for component in _labeled_components(value)
                for answer in answers
                if isinstance(answer, float)
            ):
                return True
        elif any(
            _mentions(value.lstrip("[({ "), answer, tolerance, at_start=True) for answer in answers
        ):
            return True
    return False


def public_spoiler_findings(
    checks: tuple[DraftCheck, ...],
    *,
    nodes: Iterable[tuple[str, str, str]],
    materials: Iterable[tuple[str, str, str, str, str, int]],
    aliases: Iterable[tuple[str, str]],
    media: Iterable[tuple[str, str]],
    families: Iterable[tuple[str, str]],
) -> Iterator[VerificationFinding]:
    """Scan the same public fields in a draft or a closed, compiled database."""
    exercise_nodes = set()
    node_titles: dict[str, str] = {}
    for node_id, kind, title in nodes:
        node_titles[node_id] = title
        if kind in {"exercise", "check_step"}:
            exercise_nodes.add(node_id)
        if _has_spoiler(node_id, checks) or _has_spoiler(title, checks):
            yield _spoiler("node title", node_id)
    yield from _material_spoilers(materials, exercise_nodes, node_titles, checks)
    yield from _named_spoilers("alias", aliases, checks)
    for asset_id, svg in media:
        if (
            _has_spoiler(asset_id, checks)
            or _has_spoiler(svg, checks)
            or _svg_text_has_spoiler(svg, checks)
        ):
            yield _spoiler("SVG media", asset_id)
    yield from _named_spoilers("practice family", families, checks)


def _named_spoilers(
    field: str, values: Iterable[tuple[str, str]], checks: tuple[DraftCheck, ...]
) -> Iterator[VerificationFinding]:
    for target_id, value in values:
        if _has_spoiler(value, checks):
            yield _spoiler(field, target_id)


def _spoiler(field: str, target: str) -> VerificationFinding:
    return _error("spoiler", f"Public {field} discloses a private grading rule or answer", target)


def compiled_practice_families(snapshot: WorkspaceSnapshot) -> dict[str, str]:
    """Resolve the family values exposed to the consumer for each exercise."""
    explicit = {
        check.task_id: check.transfer_family
        for check in snapshot.checks
        if check.transfer_family is not None
    }
    explicit.update((family.task_id, family.family) for family in snapshot.practice_families)
    return {
        node.id: explicit.get(node.id, node.id)
        for node in snapshot.nodes
        if node.kind == "exercise"
    }


def _names_task(text: str, check: DraftCheck, node_titles: dict[str, str]) -> bool:
    refs = {
        ref.casefold().strip()
        for ref in (
            check.task_id,
            check.step_id,
            node_titles.get(check.task_id, ""),
            node_titles.get(check.step_id, ""),
        )
        if ref.strip()
    }
    return any(re.search(rf"(?<!\w){re.escape(ref)}(?!\w)", text) for ref in refs)


def _named_task_spoiler(
    text: str, checks: tuple[DraftCheck, ...], node_titles: dict[str, str]
) -> bool:
    if not _ANSWER_LABEL.search(text):
        return False
    return any(
        _names_task(text, check, node_titles) and _has_labeled_answer(text, (check,))
        for check in checks
    )


def _material_spoilers(
    materials: Iterable[tuple[str, str, str, str, str, int]],
    exercise_nodes: set[str],
    node_titles: dict[str, str],
    checks: tuple[DraftCheck, ...],
) -> Iterator[VerificationFinding]:
    checks_by_node: dict[str, list[DraftCheck]] = defaultdict(list)
    for check in checks:
        for node_id in {check.task_id, check.step_id}:
            checks_by_node[node_id].append(check)

    rows = tuple(materials)
    prompts: dict[str, list[str]] = defaultdict(list)
    for _, node_id, kind, text, _, _ in rows:
        if kind == "prompt" and text.strip():
            prompts[node_id].append(text.casefold().strip())
    for material_id, node_id, _, text, source_ref, max_help in rows:
        text, source_ref = text.casefold(), source_ref.casefold()
        if _has_spoiler(material_id, checks):
            yield _spoiler("material id", material_id)
        elif _PRIVATE_MARKER.search(source_ref) or _has_labeled_answer(source_ref, checks):
            yield _spoiler("material source reference", material_id)
        elif _PRIVATE_MARKER.search(text) or _named_task_spoiler(text, checks, node_titles):
            yield _spoiler("material text", material_id)
        elif node_id in exercise_nodes and _exercise_material_has_spoiler(
            text, max_help, checks_by_node[node_id], prompts
        ):
            yield _spoiler("exercise material", material_id)


def _exercise_material_has_spoiler(
    text: str,
    max_help: int,
    checks: list[DraftCheck],
    prompts: dict[str, list[str]],
) -> bool:
    if max_help < 4:
        return _has_labeled_answer(text, checks)
    return _reuses_prompt_and_answer(text, checks, prompts)


def _has_spoiler(content: str, checks: Sequence[DraftCheck]) -> bool:
    text = content.casefold()
    return bool(_PRIVATE_MARKER.search(text)) or _has_labeled_answer(text, checks)


def _has_labeled_answer(text: str, checks: Sequence[DraftCheck]) -> bool:
    if not _ANSWER_LABEL.search(text):
        return False
    return any(
        _labeled_spoiler(
            text, answers, _tolerance(check), components=check.rule_kind == "numeric_components"
        )
        for check in checks
        if (answers := _answers(check))
    )


def _svg_text_has_spoiler(svg: str, checks: tuple[DraftCheck, ...]) -> bool:
    if _DECLARATION.search(svg):
        return False
    try:
        root = ElementTree.fromstring(svg)
    except (ElementTree.ParseError, ValueError):
        return False
    text_tags = {f"{_SVG_NAMESPACE}{name}" for name in ("text", "title", "desc")}
    for element in root.iter():
        if any(_has_spoiler(value, checks) for value in element.attrib.values()):
            return True
        if element.tag in text_tags and _has_spoiler("".join(element.itertext()), checks):
            return True
    return False


def _reuses_prompt_and_answer(
    text: str, checks: list[DraftCheck], prompts: dict[str, list[str]]
) -> bool:
    for check in checks:
        answers = _answers(check)
        if not answers:
            continue
        tolerance = _tolerance(check)
        for node_id in {check.task_id, check.step_id}:
            for prompt in prompts[node_id]:
                remaining = text.replace(prompt, " ")
                if remaining != text and all(
                    _mentions(remaining, answer, tolerance) for answer in answers
                ):
                    return True
    return False


def _duplicate_findings(snapshot: WorkspaceSnapshot) -> Iterator[VerificationFinding]:
    identities = (
        ("node", (n.id for n in snapshot.nodes)),
        ("edge", ((e.src, e.relation, e.dst) for e in snapshot.edges)),
        ("material", (m.id for m in snapshot.materials)),
        ("alias", ((a.term.translate(_SQLITE_NOCASE), a.node_id) for a in snapshot.aliases)),
        ("practice family", (f.task_id for f in snapshot.practice_families)),
        ("media asset", (a.id for a in snapshot.media_assets)),
        ("check", (c.step_id for c in snapshot.checks)),
    )
    for kind, keys in identities:
        ordered = tuple(keys)
        if len(set(ordered)) != len(ordered):
            yield _error("duplicate_record", f"Release has a duplicate {kind}")


def verify_active_snapshot(snapshot: WorkspaceSnapshot) -> Iterator[VerificationFinding]:
    """Verify a snapshot already filtered and ordered by active_snapshot."""
    valid_spans = set()
    for span in snapshot.spans:
        if sha256(span.text.encode("utf-8")).hexdigest() == span.text_sha256:
            valid_spans.add(span.span_id)
        else:
            yield _error("span_hash", "Source span text does not match its SHA-256", span.span_id)
    nodes = {node.id: node for node in snapshot.nodes}
    edges = {(edge.src, edge.relation, edge.dst) for edge in snapshot.edges}
    prompted_targets = _prompted_targets(snapshot, nodes)
    prompted = {task_id for task_id, _ in prompted_targets}
    yield from _duplicate_findings(snapshot)
    yield from _record_findings(snapshot, valid_spans)
    yield from _inventory(snapshot, valid_spans, prompted_targets)
    yield from _edge_findings(snapshot.edges, nodes)
    yield from _practice_structure(snapshot, nodes, prompted)
    for check in snapshot.checks:
        yield from _check_findings(check, nodes, edges)
    yield from _material_findings(snapshot, nodes)
    yield from _metadata_findings(snapshot, nodes)
    yield from _family_findings(snapshot, nodes)
    yield from _media_findings(snapshot)
    yield from public_spoiler_findings(
        snapshot.checks,
        nodes=((n.id, n.kind, n.title) for n in snapshot.nodes),
        materials=(
            (m.id, m.node_id, m.kind, m.text, m.source_ref, m.max_help) for m in snapshot.materials
        ),
        aliases=((a.node_id, a.term) for a in snapshot.aliases),
        media=((a.id, a.svg) for a in snapshot.media_assets),
        families=compiled_practice_families(snapshot).items(),
    )


def verify_snapshot(snapshot: WorkspaceSnapshot) -> tuple[VerificationFinding, ...]:
    """Verify the active draft and return findings in a stable order."""
    return tuple(verify_active_snapshot(active_snapshot(snapshot)))
