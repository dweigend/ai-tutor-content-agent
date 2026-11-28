"""Run course jobs and deliver ordered events within one event loop."""

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from hashlib import sha256
from uuid import uuid4

from ..agent.contracts import (
    BundleIntegrityPort,
    JobCancellation,
    JobConflictError,
    JobEvent,
    JobInputError,
    JobNotFoundError,
    JobRecord,
    JobRequest,
    JobRunnerPort,
    JobStatus,
    ModelProfile,
    PaidFallbackForbiddenError,
    ProfileSummary,
    PublicBundleDescriptor,
    PublicJobRequest,
    PublishedRelease,
    RouteResolutionError,
)
from ..workspace.contracts import JsonValue

_ACTIVE = frozenset({"queued", "running"})


@dataclass
class _Job:
    record: JobRecord
    cancel_event: JobCancellation = field(default_factory=JobCancellation)
    release: PublishedRelease | None = None
    events: list[JobEvent] = field(default_factory=list)
    changed: asyncio.Condition = field(default_factory=asyncio.Condition)
    task: asyncio.Task[None] | None = None
    notification: asyncio.Task[None] | None = None

    def append(self, event: JobEvent) -> None:
        self.events.append(
            event.model_copy(update={"seq": len(self.events) + 1, "job_id": self.record.job_id})
        )
        if self.notification is None or self.notification.done():
            self.notification = asyncio.create_task(self._notify())

    async def _notify(self) -> None:
        async with self.changed:
            self.changed.notify_all()

    def transition(self, status: JobStatus, **updates: object) -> None:
        now = datetime.now(UTC)
        self.record = self.record.model_copy(
            update={"status": status, "updated_at": now, **updates}
        )
        payload: dict[str, JsonValue] = {"status": status}
        if self.record.outcome is not None:
            payload["outcome"] = self.record.outcome.model_dump(mode="json")
        self.append(
            JobEvent(
                seq=0,
                job_id=self.record.job_id,
                event_type="job_started" if status == "running" else f"job_{status}",
                timestamp=now,
                payload=payload,
            )
        )

    def on_event(self, event: JobEvent) -> None:
        if self.record.status in _ACTIVE and not self.cancel_event.is_set():
            self.append(event)

    def request_cancel(self) -> None:
        if self.task is not None and self.cancel_event.request():
            self.task.cancel()

    def task_finished(self, task: asyncio.Task[None]) -> None:
        if self.record.status in _ACTIVE and (task.cancelled() or self.cancel_event.is_set()):
            self.transition("cancelled")


class InProcessJobService:
    """Manage job and SSE state for a single server process."""

    def __init__(
        self,
        profiles: Mapping[str, ModelProfile],
        default_profile: str,
        runner: JobRunnerPort,
        *,
        integrity: BundleIntegrityPort,
        admit: Callable[[JobRequest, ModelProfile], None] | None = None,
    ) -> None:
        """Set the available profiles and the job execution port."""
        if default_profile not in profiles:
            raise ValueError("Unknown default profile")
        self._profiles = {name: profile.model_copy(deep=True) for name, profile in profiles.items()}
        self._default_profile = default_profile
        self._runner = runner
        self._integrity = integrity
        self._admit = admit
        self._jobs: dict[str, _Job] = {}
        self._idempotency: dict[str, tuple[str, _Job]] = {}
        self._bundle_reads: set[asyncio.Task[PublicBundleDescriptor]] = set()

    def list_profiles(self) -> tuple[ProfileSummary, ...]:
        """Return public profile metadata."""
        return tuple(
            ProfileSummary.model_validate(
                profile.model_dump(include=set(ProfileSummary.model_fields))
            )
            for profile in self._profiles.values()
        )

    def create_job(self, request: JobRequest, *, idempotency_key: str | None = None) -> JobRecord:
        """Queue a job and return before its task starts executing."""
        fingerprint = sha256(
            json.dumps(
                request.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest()
        if idempotency_key is not None:
            idempotency_key = idempotency_key.strip()
            if not 1 <= len(idempotency_key) <= 128:
                raise JobInputError("Idempotency-Key must contain 1 to 128 characters.")
            if idempotency_key in self._idempotency:
                original, job = self._idempotency[idempotency_key]
                if fingerprint != original:
                    raise JobConflictError(
                        "Idempotency-Key already used with a different job request"
                    )
                return job.record
        name = self._default_profile if request.profile == "default" else request.profile
        try:
            profile = self._profiles[name]
        except KeyError:
            raise JobNotFoundError("Unknown profile") from None
        if request.publish and any(
            existing.record.status in {"queued", "running"}
            and existing.record.request.publish
            and existing.record.request.course_id == request.course_id
            and existing.record.request.release_revision == request.release_revision
            for existing in self._jobs.values()
        ):
            raise JobConflictError("Release destination is already reserved by an active job")
        if self._admit is not None:
            self._admit(request, profile)
        now = datetime.now(UTC)
        job = _Job(
            JobRecord(
                job_id=uuid4().hex,
                request=PublicJobRequest.model_validate(request.model_dump(exclude={"source_dir"})),
                status="queued",
                created_at=now,
                updated_at=now,
            )
        )
        self._jobs[job.record.job_id] = job
        if idempotency_key is not None:
            self._idempotency[idempotency_key] = (fingerprint, job)
        job.transition("queued")
        queued = job.record
        job.task = asyncio.create_task(self._run(job, request, profile.model_copy(deep=True)))
        job.task.add_done_callback(job.task_finished)
        return queued

    async def _run(self, job: _Job, request: JobRequest, profile: ModelProfile) -> None:
        job.transition("running")
        try:
            result = await self._runner.run_job(
                job.record.job_id, request, profile, job.on_event, job.cancel_event
            )
            job.cancel_event.check()
            release = result.published_release
            bundle = PublicBundleDescriptor.from_release(release) if release is not None else None
        except Exception as error:
            logging.getLogger(__name__).exception(
                "Job execution failed (job_id=%s)", job.record.job_id
            )
            if not job.cancel_event.is_set():
                job.transition("failed", error=_failure_message(error))
        else:
            job.release = release
            job.transition(
                "completed" if result.outcome.kind == "finished" else "blocked",
                workspace_revision=result.outcome.workspace_revision,
                outcome=result.outcome,
                bundle=bundle,
            )

    def _job(self, job_id: str) -> _Job:
        try:
            return self._jobs[job_id]
        except KeyError:
            raise JobNotFoundError("Unknown job") from None

    def get_job(self, job_id: str) -> JobRecord:
        """Read the latest job record."""
        return self._job(job_id).record

    async def cancel_job(self, job_id: str) -> JobRecord:
        """Cancel queued or running work and record its terminal state."""
        job = self._job(job_id)
        if job.record.status not in _ACTIVE:
            raise JobConflictError("Job is already in a terminal state.")
        job.request_cancel()
        if not job.cancel_event.is_set():
            raise JobConflictError("Job has already published its release.")
        assert job.task is not None
        await asyncio.shield(asyncio.gather(job.task, return_exceptions=True))
        return job.record

    def list_events(self, job_id: str, after_seq: int = 0) -> tuple[JobEvent, ...]:
        """Read buffered events strictly after the sequence number."""
        return tuple(self._job(job_id).events[max(0, after_seq) :])

    async def subscribe_events(self, job_id: str, after_seq: int = 0) -> AsyncIterator[JobEvent]:
        """Replay buffered events, then follow live events until the job ends."""
        job = self._job(job_id)
        cursor = max(0, after_seq)
        while True:
            async with job.changed:
                await job.changed.wait_for(
                    lambda cursor=cursor: (
                        len(job.events) > cursor or job.record.status not in _ACTIVE
                    )
                )
                events = job.events[cursor:]
                terminal = job.record.status not in _ACTIVE
            for event in events:
                yield event
                cursor = event.seq
            if terminal:
                return

    async def get_bundle(self, job_id: str) -> PublicBundleDescriptor:
        """Verify the published files before returning their metadata."""
        release = self._job(job_id).release
        if release is None:
            raise JobConflictError("Job has no published release.")
        task = asyncio.create_task(asyncio.to_thread(self._integrity.verify_published, release))
        self._bundle_reads.add(task)
        task.add_done_callback(self._bundle_read_finished)
        return await asyncio.shield(task)

    def _bundle_read_finished(self, task: asyncio.Task[PublicBundleDescriptor]) -> None:
        self._bundle_reads.discard(task)
        if not task.cancelled():
            task.exception()

    async def shutdown(self) -> None:
        """Cancel jobs and wait for their tasks, notifications, and bundle reads."""
        jobs = tuple(self._jobs.values())
        for job in jobs:
            if job.record.status in _ACTIVE:
                job.request_cancel()
        tasks = [job.task for job in jobs if job.task is not None and not job.task.done()]
        await asyncio.shield(asyncio.gather(*tasks, *self._bundle_reads, return_exceptions=True))
        await asyncio.gather(*(job.notification for job in jobs if job.notification is not None))


def _failure_message(error: Exception) -> str:
    if isinstance(error, PaidFallbackForbiddenError):
        return "Paid fallback is disabled."
    if isinstance(error, RouteResolutionError):
        return "Model route is unavailable. Run probe for details."
    return "Job execution failed."
