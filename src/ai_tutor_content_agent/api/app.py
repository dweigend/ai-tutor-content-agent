"""Expose the job service over authenticated HTTP and server-sent events."""

from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Protocol, runtime_checkable

from fastapi import APIRouter, Depends, FastAPI, Header, Query
from fastapi.responses import StreamingResponse

from ..agent.contracts import (
    JobEvent,
    JobRecord,
    JobRequest,
    JobServicePort,
    ProfileSummary,
    PublicBundleDescriptor,
)
from .auth import bearer_scheme, bearer_validator
from .errors import (
    PROBLEM_MEDIA_TYPE,
    InvalidEventCursorError,
    ProblemDetails,
    install_problem_handlers,
)


@runtime_checkable
class _SupportsShutdown(Protocol):
    async def shutdown(self) -> None: ...


def _problems(*statuses: int) -> dict[int | str, dict[str, object]]:
    return {
        status: {
            "content": {
                PROBLEM_MEDIA_TYPE: {"schema": {"$ref": "#/components/schemas/ProblemDetails"}}
            }
        }
        for status in statuses
    }


def _event_cursor(last_event_id: str | None, after_seq: int) -> int:
    if last_event_id is None:
        return after_seq
    if not last_event_id.isascii() or not last_event_id.isdecimal():
        raise InvalidEventCursorError
    try:
        return int(last_event_id)
    except ValueError:
        raise InvalidEventCursorError from None


async def _frames(events: AsyncIterator[JobEvent]) -> AsyncIterator[str]:
    async for event in events:
        event_type = event.event_type.replace("\r", "").replace("\n", "")
        yield f"id: {event.seq}\nevent: {event_type}\ndata: {event.model_dump_json()}\n\n"


def create_app(service: JobServicePort, *, bearer_token: str) -> FastAPI:
    """Create the authenticated API for an injected job service."""

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None]:
        try:
            yield
        finally:
            if isinstance(service, _SupportsShutdown):
                await service.shutdown()

    app = FastAPI(title="AI Tutor Content Agent", version="1.0.0", lifespan=lifespan)
    install_problem_handlers(app, authenticate=bearer_validator(bearer_token))
    router = APIRouter(
        prefix="/v1",
        dependencies=[Depends(bearer_scheme)],
        responses=_problems(401, 422, 500),
    )

    @router.get("/profiles")
    async def profiles() -> list[ProfileSummary]:
        return list(service.list_profiles())

    @router.post("/jobs", status_code=202, responses=_problems(400, 403, 404, 409))
    async def create_job(
        request: JobRequest,
        idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
    ) -> JobRecord:
        return service.create_job(request, idempotency_key=idempotency_key)

    @router.get("/jobs/{job_id}", responses=_problems(404))
    async def job_status(job_id: str) -> JobRecord:
        return service.get_job(job_id)

    @router.get(
        "/jobs/{job_id}/events",
        response_class=StreamingResponse,
        responses={
            200: {
                "description": "Ordered server-sent events",
                "content": {
                    "text/event-stream": {
                        "schema": {"type": "string"},
                        "x-event-schema": {"$ref": "#/components/schemas/JobEvent"},
                    }
                },
            },
            **_problems(400, 404),
        },
    )
    async def job_events(
        job_id: str,
        last_event_id: Annotated[str | None, Header(alias="Last-Event-ID")] = None,
        after_seq: Annotated[int, Query(ge=0)] = 0,
    ) -> StreamingResponse:
        cursor = _event_cursor(last_event_id, after_seq)
        service.get_job(job_id)
        events = service.subscribe_events(job_id, cursor)
        return StreamingResponse(
            _frames(events),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache"},
        )

    @router.post("/jobs/{job_id}/cancel", responses=_problems(404, 409))
    async def cancel_job(job_id: str) -> JobRecord:
        return await service.cancel_job(job_id)

    @router.get("/jobs/{job_id}/bundle", responses=_problems(404, 409))
    async def bundle(job_id: str) -> PublicBundleDescriptor:
        return await service.get_bundle(job_id)

    app.include_router(router)
    _install_openapi_schema(app)
    return app


def _install_openapi_schema(app: FastAPI) -> None:
    base_openapi = app.openapi

    def openapi() -> dict[str, object]:
        schema = base_openapi()
        schemas = schema.setdefault("components", {}).setdefault("schemas", {})
        schemas["ProblemDetails"] = ProblemDetails.model_json_schema()
        event_schema = JobEvent.model_json_schema(ref_template="#/components/schemas/{model}")
        schemas.update(event_schema.pop("$defs", {}))
        schemas["JobEvent"] = event_schema
        for path, operations in schema["paths"].items():
            if path == "/v1" or path.startswith("/v1/"):
                for operation in operations.values():
                    for response in operation["responses"].values():
                        response.setdefault("headers", {})["X-Request-ID"] = {
                            "description": "Server-generated request identifier",
                            "required": True,
                            "schema": {"type": "string"},
                        }
        return schema

    app.openapi = openapi
