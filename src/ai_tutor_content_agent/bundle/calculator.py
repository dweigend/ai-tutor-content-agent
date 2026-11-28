"""Render exercises using bounded arithmetic and simple format fields."""

import ast
import math
import operator
import re
from collections.abc import Callable, Mapping
from string import Formatter

from ..workspace.contracts import JsonValue
from ._rules import finite_number, valid_rule_payload
from .contracts import ExerciseTemplate, ExpressionError, RenderedExercise

_MAX_EXPRESSION_LENGTH = 4096
_MAX_NODES = 128
_MAX_DEPTH = 24
_MAX_FORMAT_SIZE = 4096
_MAX_TEMPLATE_LENGTH = 8192
_MAX_RENDERED_LENGTH = 16384

_BINARY: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}


def _round(value: float, digits: float = 0.0) -> float:
    if not digits.is_integer():
        raise ExpressionError("Round precision must be an integer")
    return round(value, max(-400, min(400, int(digits))))


_FUNCTIONS: dict[str, Callable[..., float]] = {
    "abs": abs,
    "round": _round,
    "min": lambda *values: min(values),
    "max": lambda *values: max(values),
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
}


def _calculate(node: ast.AST, variables: Mapping[str, int | float], depth: int) -> float:
    if depth > _MAX_DEPTH:
        raise ExpressionError("Expression is nested too deeply")

    def child(value: ast.AST) -> float:
        return _calculate(value, variables, depth + 1)

    result = _apply(node, variables, child)
    if not isinstance(result, int | float) or not finite_number(result):
        raise ExpressionError("Expression must produce a finite number")
    return float(result)


def _power(base: float, exponent: float) -> float:
    if abs(exponent) > 1000:
        raise ExpressionError("Exponent exceeds the supported range")
    return math.pow(base, exponent)


def _apply(
    node: ast.AST, variables: Mapping[str, int | float], child: Callable[[ast.AST], float]
) -> object:
    match node:
        case ast.Constant(value=value):
            return value
        case ast.Name(id=name):
            return variables[name]
        case ast.UnaryOp(op=ast.UAdd(), operand=operand):
            return child(operand)
        case ast.UnaryOp(op=ast.USub(), operand=operand):
            return -child(operand)
        case ast.BinOp(left=left, op=ast.Pow(), right=right):
            return _power(child(left), child(right))
        case ast.BinOp(left=left, op=op, right=right):
            return _BINARY[type(op)](child(left), child(right))
        case ast.Call(func=ast.Name(id=name), args=args, keywords=[]):
            return _FUNCTIONS[name](*(child(arg) for arg in args))
        case _:
            raise ExpressionError("Unsupported expression syntax")


def evaluate_expression(
    expression: str, variables: Mapping[str, int | float] | None = None
) -> float:
    """Evaluate finite arithmetic over constants, variables and whitelisted functions."""
    if len(expression) > _MAX_EXPRESSION_LENGTH:
        raise ExpressionError("Expression is too long")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        if sum(1 for _ in ast.walk(tree)) > _MAX_NODES:
            raise ExpressionError("Expression has too many syntax nodes")
        return _calculate(tree.body, variables if variables is not None else {}, 1)
    except (SyntaxError, ArithmeticError, KeyError, TypeError, ValueError, RecursionError) as error:
        raise ExpressionError("Invalid arithmetic expression") from error


def _substitute(pattern: str, variables: Mapping[str, int | float | str]) -> str:
    if len(pattern) > _MAX_TEMPLATE_LENGTH:
        raise ExpressionError("Template exceeds maximum length")
    output = []
    length = 0
    try:
        for literal, field, spec, conversion in Formatter().parse(pattern):
            length += len(literal)
            if length > _MAX_RENDERED_LENGTH:
                raise ExpressionError("Rendered template exceeds maximum length")
            output.append(literal)
            if field is None:
                continue
            spec = spec or ""
            if not field.isidentifier() or conversion is not None or "{" in spec or "}" in spec:
                raise ExpressionError("Use plain variable names and literal format specs")
            if not spec.isascii() or spec.endswith("c"):
                raise ExpressionError("Use ASCII format specs without character presentation")
            if len(spec) > 64 or any(
                int(size) > _MAX_FORMAT_SIZE for size in re.findall(r"[0-9]+", spec)
            ):
                raise ExpressionError("Format spec exceeds the supported size")
            formatted = format(variables[field], spec)
            length += len(formatted)
            if length > _MAX_RENDERED_LENGTH:
                raise ExpressionError("Rendered template exceeds maximum length")
            output.append(formatted)
    except (ArithmeticError, KeyError, ValueError) as error:
        raise ExpressionError("Invalid template field or format spec") from error
    return "".join(output)


def _answers(template: ExerciseTemplate) -> dict[str, JsonValue]:
    expressions = template.answer_expressions
    numeric = {
        name: value
        for name, value in template.variables.items()
        if finite_number(value) and isinstance(value, int | float)
    }
    payload: dict[str, JsonValue] = {}
    match template.rule_kind:
        case "open" if not expressions:
            return {}
        case "exact_choice" if expressions.keys() == {"expected"}:
            payload["expected"] = _substitute(expressions["expected"], template.variables)
            if template.options:
                payload["options"] = list(template.options)
            return payload
        case "numeric_tolerance" if expressions.keys() == {"expected"}:
            payload["expected"] = evaluate_expression(expressions["expected"], numeric)
        case "numeric_components" if expressions:
            payload["components"] = {
                name: evaluate_expression(expr, numeric) for name, expr in expressions.items()
            }
        case _:
            raise ExpressionError("Answer expressions do not match the grading rule")
    if template.tolerance != 0:
        payload["tolerance"] = template.tolerance
    return payload


def render_exercise_template(template: ExerciseTemplate) -> RenderedExercise:
    """Render plain placeholders and construct the matching Contract A rule payload."""
    prompt = _substitute(template.prompt_template, template.variables)
    payload = _answers(template)
    if not valid_rule_payload(template.rule_kind, payload):
        raise ExpressionError("Rendered answer does not match the grading rule")
    return RenderedExercise(prompt=prompt, rule_kind=template.rule_kind, rule_payload=payload)


class ExerciseTemplateRenderer:
    """Render exercise templates through the bounded expression evaluator."""

    def render(self, template: ExerciseTemplate) -> RenderedExercise:
        """Render one template into a prompt and validated Contract A payload."""
        return render_exercise_template(template)
