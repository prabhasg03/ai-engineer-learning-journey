"""Query route: POST /v1/query.

Accepts a question plus optional filters, runs the QueryService, and returns the
grounded answer with citations, usage, timings, and debug info. ``?debug=1``
exposes the internal assembly debug payload (gated by admin token in hosted).
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Header, HTTPException, Query, Request, status
from pydantic import BaseModel, Field

from sourceline.api.deps import get_pool, get_request_id, get_settings
from sourceline.config import Settings
from sourceline.errors import ValidationError
from sourceline.services.query import QueryService

router = APIRouter(tags=["query"])


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    filters: dict[str, Any] | None = Field(default=None)
    debug: bool = Field(default=False)


class CitationOut(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    heading: str
    lines: list[int]
    excerpt: str
    score: float | None = None


class QueryResponse(BaseModel):
    answer: str
    citations: list[CitationOut]
    abstained: bool
    grounded: bool
    degraded: dict[str, Any] | None = None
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
        debug=body.debug,
    )

    return QueryResponse(
        answer=result.answer,
        citations=[
            CitationOut(
                chunk_id=c["chunk_id"],
                doc_id=c["doc_id"],
                title=c["title"],
                heading=c["heading"],
                lines=c["lines"],
                excerpt=c.get("excerpt", ""),
                score=c.get("score"),
            )
            for c in result.citations
        ],
        abstained=result.abstained,
        grounded=result.grounded,
        degraded=result.degraded,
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
            if result.debug and body.debug
            else None
        ),
    )


@router.get("/v1/query", include_in_schema=False)
def query_get() -> dict[str, str]:
    """GET is not supported on /v1/query; use POST."""
    raise HTTPException(
        status_code=status.HTTP_405_METHOD_NOT_ALLOWED,
        detail="method_not_allowed",
    )


__all__ = ["router"]
