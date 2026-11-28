"""Create request IDs and RFC 9457 error responses."""

import logging
from collections.abc import Awaitable, Callable, Mapping
from http import HTTPStatus
from uuid import uuid4

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError, StarletteHTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from ..agent.contracts import (
    BundleIntegrityError,
    JobConflictError,
    JobInputError,
    JobNotFoundError,
    PaidFallbackForbiddenError,
)

PROBLEM_MEDIA_TYPE = "application/problem+json"


class ProblemDetails(BaseModel):
    """Describe an HTTP problem and identify the originating request."""

    model_config = ConfigDict(extra="forbid", strict=True)

    type: str
    title: str
    status: int
    detail: str
    code: str
    request_id: str


class InvalidEventCursorError(Exception):
    """Report an invalid server-sent event cursor."""


def _problem(
    request: Request,
    status: int,
    code: str,
    detail: str,
    *,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    problem = ProblemDetails(
        type="about:blank",
        title=HTTPStatus(status).phrase,
        status=status,
        detail=detail,
        code=code,
        request_id=request.state.request_id,
    )
    return JSONResponse(
        problem.model_dump(),
        status_code=status,
        media_type=PROBLEM_MEDIA_TYPE,
        headers=headers,
    )


def _unauthorized(request: Request) -> JSONResponse:
    return _problem(
        request,
        401,
        "unauthorized",
        "A valid Bearer token is required.",
        headers={"WWW-Authenticate": "Bearer"},
    )


async def _paid_fallback(request: Request, _error: Exception) -> JSONResponse:
    return _problem(request, 403, "paid_fallback_forbidden", "Paid fallback is disabled.")


async def _not_found(request: Request, _error: Exception) -> JSONResponse:
    return _problem(request, 404, "not_found", "The requested job or profile was not found.")


async def _conflict(request: Request, error: Exception) -> JSONResponse:
    return _problem(request, 409, "conflict", str(error))


async def _bundle_integrity(request: Request, _error: Exception) -> JSONResponse:
    return _problem(
        request, 409, "bundle_integrity_failed", "Published bundle integrity check failed."
    )


async def _validation(request: Request, _error: Exception) -> JSONResponse:
    return _problem(request, 422, "validation_error", "The request does not match the API schema.")


async def _job_input(request: Request, error: Exception) -> JSONResponse:
    return _problem(request, 400, "bad_request", str(error))


async def _invalid_cursor(request: Request, _error: Exception) -> JSONResponse:
    return _problem(request, 400, "bad_request", "Last-Event-ID must be a non-negative integer.")


async def _http_error(request: Request, error: Exception) -> JSONResponse:
    assert isinstance(error, StarletteHTTPException)
    status = error.status_code
    try:
        title = HTTPStatus(status).phrase
    except ValueError:
        return _problem(request, 500, "internal_error", "The request could not be completed.")
    code = {400: "bad_request", 404: "not_found"}.get(status, "http_error")
    return _problem(request, status, code, title, headers=error.headers)


def install_problem_handlers(app: FastAPI, *, authenticate: Callable[[Request], bool]) -> None:
    """Install request correlation, early Bearer auth, and sanitized error handlers."""
    app.add_exception_handler(PaidFallbackForbiddenError, _paid_fallback)
    app.add_exception_handler(JobNotFoundError, _not_found)
    app.add_exception_handler(JobConflictError, _conflict)
    app.add_exception_handler(BundleIntegrityError, _bundle_integrity)
    app.add_exception_handler(JobInputError, _job_input)
    app.add_exception_handler(RequestValidationError, _validation)
    app.add_exception_handler(InvalidEventCursorError, _invalid_cursor)
    app.add_exception_handler(StarletteHTTPException, _http_error)

    @app.middleware("http")
    async def request_id(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request.state.request_id = uuid4().hex
        path: str = request.scope["path"]
        root_path: str = request.scope.get("root_path", "")
        if path == root_path or path.startswith(f"{root_path}/"):
            path = path.removeprefix(root_path)
        try:
            if (path == "/v1" or path.startswith("/v1/")) and not authenticate(request):
                response = _unauthorized(request)
            else:
                response = await call_next(request)
        except Exception:
            logging.getLogger(__name__).exception(
                "HTTP request failed (request_id=%s)", request.state.request_id
            )
            response = _problem(
                request, 500, "internal_error", "The request could not be completed."
            )
        response.headers["X-Request-ID"] = request.state.request_id
        return response
