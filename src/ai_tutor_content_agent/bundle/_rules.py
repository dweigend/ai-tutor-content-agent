"""Validation shared by template rendering and draft verification."""

from math import isfinite

from ..workspace.contracts import CheckRuleKind, JsonValue


def canonical_rule_payload(payload: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """Sort the outer keys while retaining positional component order."""
    return dict(sorted(payload.items()))


def finite_number(value: object) -> bool:
    """Recognize numeric values representable by the consumer's float parser."""
    if not isinstance(value, int | float) or type(value) not in (int, float):
        return False
    try:
        return isfinite(value)
    except OverflowError:
        return False


def nonempty_trimmed(value: object) -> bool:
    """Require text with content and no surrounding whitespace."""
    return isinstance(value, str) and bool(value) and value == value.strip()


def _valid_choice(payload: dict[str, JsonValue]) -> bool:
    expected = payload.get("expected")
    if not nonempty_trimmed(expected) or payload.keys() - {"expected", "options"}:
        return False
    if "options" not in payload:
        return True
    options = payload["options"]
    if not isinstance(options, list) or not all(nonempty_trimmed(option) for option in options):
        return False
    return expected in options and len(options) == len(set(options))


def _valid_tolerance(value: object) -> bool:
    return isinstance(value, int | float) and finite_number(value) and value >= 0


def valid_rule_payload(kind: CheckRuleKind, payload: dict[str, JsonValue]) -> bool:
    """Check a grading payload before adding task and aspect identity."""
    if kind == "open":
        return not payload
    if kind == "exact_choice":
        return _valid_choice(payload)
    if not _valid_tolerance(payload.get("tolerance", 0)):
        return False
    if kind == "numeric_tolerance":
        return payload.keys() <= {"expected", "tolerance"} and finite_number(
            payload.get("expected")
        )
    components = payload.get("components")
    return (
        kind == "numeric_components"
        and payload.keys() <= {"components", "tolerance"}
        and isinstance(components, dict)
        and bool(components)
        and all(nonempty_trimmed(key) and finite_number(value) for key, value in components.items())
    )
