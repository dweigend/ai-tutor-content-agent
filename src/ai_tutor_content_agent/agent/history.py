"""Compact old tool payloads and detect drafting loops."""

from collections import deque
from dataclasses import dataclass, replace

from pydantic_ai.messages import ModelMessage, ModelRequest, ToolReturnPart

_MAX_RETURN_CHARS = 160
VERIFY_TOOL_NAME = "verify_and_stage_bundle"


def _compact_return(part: ToolReturnPart) -> ToolReturnPart:
    length = len(part.model_response_str(wrap_if_error=False))
    if length <= _MAX_RETURN_CHARS:
        return part
    return replace(part, content=f"[compacted {part.tool_name} return: {length} chars]")


def compact_history(messages: list[ModelMessage], *, keep_recent: int = 8) -> list[ModelMessage]:
    """Shorten old returns while retaining every tool ID and the latest verification."""
    cutoff = len(messages) - max(0, keep_recent)
    latest_verification = next(
        (
            part
            for message in reversed(messages)
            if isinstance(message, ModelRequest)
            for part in reversed(message.parts)
            if isinstance(part, ToolReturnPart) and part.tool_name == VERIFY_TOOL_NAME
        ),
        None,
    )
    return [
        replace(
            message,
            parts=[
                _compact_return(part)
                if isinstance(part, ToolReturnPart) and part is not latest_verification
                else part
                for part in message.parts
            ],
        )
        if index < cutoff and isinstance(message, ModelRequest)
        else message
        for index, message in enumerate(messages)
    ]


@dataclass(frozen=True)
class WatchdogSignal:
    """Describe why a drafting step should stop or quarantine its target."""

    stalled: bool
    oscillating: bool
    quarantine_target_id: str | None
    reason: str | None


@dataclass(frozen=True)
class _Step:
    target: str | None
    fingerprint: str


class StallWatchdog:
    """Monitor revision progress and semantic state across recent writes."""

    def __init__(self, max_stalled_steps: int = 4, oscillation_window: int = 6) -> None:
        """Set the retry and recent history limits."""
        if max_stalled_steps < 1 or oscillation_window < 3:
            raise ValueError("The stall limit must be positive and the oscillation window >= 3")
        self._limit = max_stalled_steps
        self._recent: deque[_Step] = deque(maxlen=oscillation_window - 1)
        self._target_progress: dict[str, tuple[str, int]] = {}
        self._last_revision: int | None = None
        self._no_progress = 0

    def start(self, workspace_revision: int) -> None:
        """Set the initial revision before the first tool write."""
        if self._last_revision is None:
            self._last_revision = workspace_revision

    def record_step(
        self,
        tool_name: str,
        target_id: str | None,
        state_fingerprint: str,
        workspace_revision: int,
    ) -> WatchdogSignal:
        """Compare a completed or failed write with the recent steps."""
        if tool_name == VERIFY_TOOL_NAME:
            return WatchdogSignal(False, False, None, None)
        if self._last_revision is None or workspace_revision <= self._last_revision:
            self._no_progress += 1
        else:
            self._no_progress = 0
        self._last_revision = workspace_revision
        target_stalled = False
        if target_id is not None:
            fingerprint, count = self._target_progress.get(target_id, ("", 0))
            count = count + 1 if fingerprint == state_fingerprint else 1
            self._target_progress[target_id] = (state_fingerprint, count)
            target_stalled = count >= max(2, self._limit)
        stalled = self._no_progress >= self._limit or target_stalled
        prior = [
            item.fingerprint
            for item in self._recent
            if target_id is not None and item.target == target_id
        ]
        oscillating = bool(
            prior and prior[-1] != state_fingerprint and state_fingerprint in prior[:-1]
        )
        self._recent.append(_Step(target_id, state_fingerprint))
        reason = "target_oscillation" if oscillating else "workspace_stalled" if stalled else None
        quarantine = target_id if oscillating or target_stalled else None
        return WatchdogSignal(stalled, oscillating, quarantine, reason)
