"""Create a one-exercise course and script the orchestrator's model calls."""

import json
from collections.abc import AsyncIterator
from pathlib import Path

from pydantic_ai.messages import ModelMessage, ModelRequest, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel

from ai_tutor_content_agent import JobRequest
from ai_tutor_content_agent.workspace.contracts import JsonValue

type ToolCalls = list[tuple[str, dict[str, JsonValue]]]


def _result(messages: list[ModelMessage], tool_name: str) -> JsonValue:
    part = next(
        part
        for message in reversed(messages)
        if isinstance(message, ModelRequest)
        for part in reversed(message.parts)
        if isinstance(part, ToolReturnPart) and part.tool_name == tool_name
    )
    return json.loads(part.model_response_str())


def _draft(span_id: str) -> ToolCalls:
    grounded: dict[str, JsonValue] = {"state": "ready", "source_span_ids": [span_id]}
    nodes: ToolCalls = [
        ("upsert_node", {"node": {**grounded, "id": node_id, "kind": kind, "title": title}})
        for node_id, kind, title in (
            ("sums", "goal", "Add whole numbers"),
            ("add", "exercise", "Add two numbers"),
        )
    ]
    materials: ToolCalls = [
        (
            "upsert_material",
            {
                "material": {
                    **grounded,
                    "id": f"add-{kind}",
                    "node_id": "add",
                    "kind": kind,
                    "text": text,
                    "max_help": level,
                    "source_ref": "lesson.md",
                }
            },
        )
        for kind, text, level in (
            ("prompt", "What is 2 + 3?", 0),
            ("hint", "Count on from the larger number.", 1),
        )
    ]
    return [
        (
            "freeze_inventory",
            {
                "items": [
                    {
                        "target_id": "sums",
                        "kind": "goal",
                        "title": "Add whole numbers",
                        "min_exercises": 1,
                        "required_source_span_ids": [span_id],
                    }
                ]
            },
        ),
        *nodes,
        ("upsert_edge", {"edge": {"src": "add", "relation": "targets", "dst": "sums"}}),
        *nodes,  # Refresh readiness after changing the graph.
        *materials,
        (
            "upsert_check",
            {
                "check": {
                    **grounded,
                    "step_id": "add",
                    "target_id": "sums",
                    "task_id": "add",
                    "rule_kind": "numeric_tolerance",
                    "rule_payload": {"expected": 5},
                }
            },
        ),
    ]


def _next_calls(turn: int, messages: list[ModelMessage]) -> ToolCalls:
    match turn:
        case 0:
            return [("ingest_sources", {})]
        case 1:
            return [("list_source_spans", {"limit": 1})]
        case 2:
            spans = _result(messages, "list_source_spans")
            assert isinstance(spans, list)
            span = spans[0]
            assert isinstance(span, dict) and isinstance(span["span_id"], str)
            return _draft(span["span_id"])
        case 3:
            return [("verify_and_stage_bundle", {})]
        case 4:
            report = _result(messages, "verify_and_stage_bundle")
            assert isinstance(report, dict) and report["passed"], report
            return [
                (
                    "finish",
                    {
                        "verification_id": report["verification_id"],
                        "workspace_revision": report["workspace_revision"],
                        "summary": "The arithmetic exercise passed verification.",
                    },
                )
            ]
        case _:
            raise AssertionError(f"Unexpected model turn {turn}")


def offline_course(root: Path) -> tuple[Path, JobRequest, FunctionModel]:
    """Write a source lesson and return a publishing request and its offline model."""
    sources = root / "sources"
    sources.mkdir()
    (sources / "lesson.md").write_text(
        "To add whole numbers, count on from the larger number. Practice with 2 + 3.\n",
        encoding="utf-8",
    )
    request = JobRequest(
        course_id="arithmetic",
        source_dir=".",
        revision="draft-1",
        release_revision="release-1",
        publish=True,
    )
    turn = 0

    async def stream(
        messages: list[ModelMessage], _info: AgentInfo
    ) -> AsyncIterator[DeltaToolCalls]:
        nonlocal turn
        calls = _next_calls(turn, messages)
        yield {
            index: DeltaToolCall(name, json.dumps(args), tool_call_id=f"turn-{turn}-{index}")
            for index, (name, args) in enumerate(calls)
        }
        turn += 1

    return sources, request, FunctionModel(stream_function=stream)
