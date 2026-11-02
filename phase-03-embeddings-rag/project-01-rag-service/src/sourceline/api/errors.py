"""One HTTP error envelope for every non-2xx response.

Shape (docs/api-contract.md §8):

```json
{"error": {"code": "...", "message": "...", "retryable": false,
           "request_id": "req_...", "details": {}}}
```
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from sourceline.api.middleware import new_request_id
from sourceline.errors import (
    DeadlineExceededError,
    IndexNotReadyError,
    IndexProfileMismatchError,
    LockAcquisitionError,
    PersistenceError,
    SourcelineError,
    SystemReadyError,
    UpstreamDependencyError,
    UpstreamUnavailableError,
)
from sourceline.errors import (
    ValidationError as DomainValidationError,
)

LOGGER = logging.getLogger("sourceline.api.errors")


def request_id_for(request: Request) -> str:
    value = getattr(request.state, "request_id", None)
    return value if isinstance(value, str) and value else new_request_id()


def error_response(
    *,
    status_code: int,
    code: str,
    message: str,
    request: Request,
    retryable: bool = False,
    details: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    error: dict[str, Any] = {
        "code": code,
        "message": message,
        "retryable": retryable,
        "request_id": request_id_for(request),
    }
    if details:
        error["details"] = details
    response_headers = {"X-Request-ID": error["request_id"]}
    if headers:
        response_headers.update(headers)
    return JSONResponse(
        status_code=status_code,
        content={"error": error},
        headers=response_headers,
    )


def _map_domain_error(exc: SourcelineError) -> tuple[int, str, bool]:
    if isinstance(exc, IndexProfileMismatchError):
        return 503, "index_profile_mismatch", False
    if isinstance(exc, IndexNotReadyError):
        return 503, "index_not_ready", True
    if isinstance(exc, LockAcquisitionError):
        return 409, "ingest_locked", True
    if isinstance(exc, PersistenceError):
        return 503, "database_unavailable", True
    if isinstance(exc, UpstreamUnavailableError):
        return 503, "upstream_unavailable", True
    if isinstance(exc, UpstreamDependencyError):
        return 503, "upstream_unavailable", True
    if isinstance(exc, DeadlineExceededError):
        return 504, "deadline_exceeded", True
    if isinstance(exc, SystemReadyError):
        return 503, "index_not_ready", True
    if isinstance(exc, DomainValidationError):
        return 422, "validation_error", False
    return 500, "internal_error", False


def install_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(SourcelineError)
    async def handle_domain_error(
        request: Request, exc: SourcelineError
    ) -> JSONResponse:
        status_code, code, retryable = _map_domain_error(exc)
        LOGGER.warning(
            "domain_error",
            extra={
                "event": "error",
                "request_id": request_id_for(request),
                "path": request.url.path,
                "error_code": code,
            },
        )
        return error_response(
            status_code=status_code,
            code=code,
            message=exc.message,
            request=request,
            retryable=retryable,
            details=exc.details or None,
        )

    @app.exception_handler(RequestValidationError)
    async def handle_request_validation(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        fields = []
        for error in exc.errors():
            fields.append(
                {
                    "location": ".".join(str(part) for part in error.get("loc", ())),
                    "message": str(error.get("msg", "invalid value")),
                    "type": str(error.get("type", "value_error")),
                }
            )
        return error_response(
            status_code=422,
            code="validation_error",
            message="Request validation failed.",
            request=request,
            details={"fields": fields},
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        code_by_status = {
            400: "validation_error",
            401: "unauthorized",
            403: "forbidden",
            404: "not_found",
            405: "method_not_allowed",
            413: "payload_too_large",
            429: "rate_limited",
            500: "internal_error",
            501: "not_implemented",
            503: "index_not_ready",
            504: "deadline_exceeded",
        }
        code = code_by_status.get(exc.status_code, "internal_error")
        retryable = exc.status_code in {429, 503, 504}
        message = exc.detail if isinstance(exc.detail, str) else "Request failed."
        headers: dict[str, str] = {}
        if retryable:
            headers["Retry-After"] = "5"
        return error_response(
            status_code=exc.status_code,
            code=code,
            message=message,
            request=request,
            retryable=retryable,
            headers=headers,
        )

    @app.exception_handler(Exception)
    async def handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
        LOGGER.exception(
            "unhandled_exception",
            extra={
                "event": "error",
                "request_id": request_id_for(request),
                "path": request.url.path,
                "error_code": "internal_error",
            },
        )
        return error_response(
            status_code=500,
            code="internal_error",
            message="An internal error occurred. Report the request ID to the operator.",
            request=request,
        )
