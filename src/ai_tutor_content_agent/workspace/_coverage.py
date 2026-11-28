"""Coverage calculations for the frozen target inventory."""

from collections import defaultdict

from .contracts import DraftEdge, DraftNode, TargetInventory, TargetInventoryItem


def _has_required_evidence(
    item: TargetInventoryItem, node: DraftNode | None, live_spans: set[str]
) -> bool:
    return (
        node is not None
        and node.kind == item.kind
        and set(item.required_source_span_ids) <= live_spans.intersection(node.source_span_ids)
    )


def inventory_missing(
    inventory: TargetInventory,
    live_spans: set[str],
    nodes: dict[str, DraftNode],
    edges: tuple[DraftEdge, ...],
) -> tuple[str, ...]:
    """Find missing targets from live evidence and the non-quarantined draft graph."""
    exercises: dict[str, set[str]] = defaultdict(set)
    steps: dict[str, set[str]] = defaultdict(set)
    aspects: dict[str, set[str]] = defaultdict(set)
    step_aspects: dict[str, set[str]] = defaultdict(set)
    for edge in edges:
        if edge.src not in nodes or edge.dst not in nodes:
            continue
        kinds = (nodes[edge.src].kind, nodes[edge.dst].kind)
        match edge.relation, kinds:
            case "targets", ("exercise", "goal"):
                exercises[edge.dst].add(edge.src)
            case "contains", ("exercise", "check_step"):
                steps[edge.src].add(edge.dst)
            case "aspect_of", ("concept", "goal"):
                aspects[edge.dst].add(edge.src)
            case "targets_aspect", (("exercise" | "check_step"), "concept"):
                step_aspects[edge.src].add(edge.dst)

    missing = []
    for item in inventory.items:
        if not _has_required_evidence(item, nodes.get(item.target_id), live_spans):
            missing.append(item.target_id)
            continue
        related = exercises[item.target_id]
        exercised_aspects = {
            aspect
            for task in related
            for part in {task} | steps[task]
            for aspect in step_aspects[part]
        }
        if len(related) < item.min_exercises or not set(item.required_aspects) <= (
            aspects[item.target_id] & exercised_aspects
        ):
            missing.append(item.target_id)
    return tuple(sorted(missing))
