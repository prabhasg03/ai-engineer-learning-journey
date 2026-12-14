"""Query route: ``POST /v1/query``.

Runs the :class:`QueryService` and returns the grounded answer with citations, usage,
timings, and an optional debug payload. Readiness and profile problems are raised as
typed domain errors so the shared envelope returns ``503``; a refusal is still a
successful ``200`` response, as the contract requires.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Header, HTTPException, Request, status
from pydantic import BaseModel, Field

from sourceline.api.deps import get_pool, get_request_id, get_settings
from sourceline.config import Settings
from sourceline.services.query import QueryService

router = APIRouter(tags=["query"])


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    filters: dict[str, Any] | None = Field(default=None)
    debug: bool = Field(default=False)


class CitationOut(BaseModel):
    marker: int | None = None
    chunk_id: str
    doc_id: str
    title: str
    heading: str
    lines: list[int]
    excerpt: str
    url: str | None = None
    score: float | None = None


class ClosestSourceOut(BaseModel):
    doc_id: str
    heading: str
    lines: list[int]
    score: float | None = None


class QueryResponse(BaseModel):
    request_id: str
    answer: str
    citations: list[CitationOut]
    abstained: bool
    abstention_reason: str | None = None
    grounded: bool
    degraded: dict[str, Any] | None = None
    closest_sources: list[ClosestSourceOut] = Field(default_factory=list)
    usage: dict[str, Any]
    timings_ms: dict[str, int]
    index: dict[str, Any]
    model: dict[str, str]
    debug: dict[str, Any] | None = None


@router.post("/v1/query", response_model=QueryResponse)
def query(
    request: Request,
    body: QueryRequest,
    x_request_id: str | None = Header(default=None, alias="X-Request-ID"),
) -> QueryResponse:
    settings: Settings = get_settings(request)
    pool = get_pool(request)
    if pool is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="database_unavailable",
        )

    service = QueryService(settings, pool=pool)
    result = service.ask(
        question=body.question,
        filters=body.filters,
        request_id=x_request_id or get_request_id(request),
        top_k=body.top_k,
        debug=body.debug,
    )

    # Debug payloads are never public in hosted mode.
    debug_allowed = body.debug and (settings.ENV != "hosted" or settings.PUBLIC_DEBUG)

    return QueryResponse(
        request_id=result.request_id,
        answer=result.answer,
        citations=[
            CitationOut(
                marker=c.get("marker"),
                chunk_id=c["chunk_id"],
                doc_id=c["doc_id"],
                title=c["title"],
                heading=c["heading"],
                lines=c["lines"],
                excerpt=c.get("excerpt", ""),
                url=c.get("url"),
                score=c.get("score"),
            )
            for c in result.citations
        ],
        abstained=result.abstained,
        abstention_reason=result.abstention_reason,
        grounded=result.grounded,
        degraded=result.degraded,
        closest_sources=[
            ClosestSourceOut(
                doc_id=source["doc_id"],
                heading=source["heading"],
                lines=source["lines"],
                score=source.get("score"),
            )
            for source in result.closest_sources
        ],
        usage=result.usage,
        timings_ms=result.timings_ms,
        index=result.index,
        model=result.model,
        debug=(
            {
                "retrieved": result.debug.retrieved,
                "deduplicated": result.debug.deduplicated,
                "dropped": result.debug.dropped,
                "order": result.debug.order,
                "prompted": result.debug.prompted,
                "used_tokens": result.debug.used_tokens,
                "budget_tokens": result.debug.budget_tokens,
            }
            if result.debug and debug_allowed
            else None
        ),
    )


@router.get("/v1/query", include_in_schema=False)
def query_get() -> dict[str, str]:
    """GET is not supported on ``/v1/query``; use POST."""
    raise HTTPException(
        status_code=status.HTTP_405_METHOD_NOT_ALLOWED,
        detail="method_not_allowed",
    )


__all__ = ["router"]
