"""Admin routes: reindex, run status, stats. Requires admin token."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Header, HTTPException, Query, Request, status

from sourceline.api.deps import get_pool, get_settings
from sourceline.config import Settings
from sourceline.persistence.repositories import (
    ChunkRepository,
    DocumentRepository,
    IngestRunRepository,
    IndexStateRepository,
)

router = APIRouter(tags=["admin"])


def _require_admin(settings: Settings, authorization: str | None) -> None:
    token = settings.ADMIN_TOKEN
    if not token:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="admin_not_configured")
    expected = f"Bearer {token}"
    if authorization != expected:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="unauthorized")


@router.post("/v1/admin/reindex")
def admin_reindex(
    request: Request,
    authorization: str | None = Header(default=None),
    scope: str = Query(default="changed"),
    confirm_full: bool = Query(default=False),
) -> dict[str, Any]:
    settings: Settings = get_settings(request)
    _require_admin(settings, authorization)
    pool = get_pool(request)
    if pool is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="database_unavailable")
    if scope == "full" and not confirm_full:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="confirm_full required for full scope")
    # Delegate to the ingestion service.
    from sourceline.services.ingest import IngestService

    service = IngestService(settings, pool=pool)
    report = service.run(
        root=settings.CORPUS_ROOT,
        mode=scope,
        trigger="admin",
        prune=False,
        dry_run=False,
        confirm_full=confirm_full,
    )
    return {
        "run_id": report.run_id,
        "status": report.status,
        "stats": report.to_dict(),
    }


@router.get("/v1/admin/runs/{run_id}")
def admin_run_status(
    request: Request,
    run_id: str,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    settings: Settings = get_settings(request)
    _require_admin(settings, authorization)
    pool = get_pool(request)
    if pool is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="database_unavailable")
    repo = IngestRunRepository(pool)
    row = repo.by_id(run_id)
    if not row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="not_found")
    return row


@router.get("/v1/admin/stats")
def admin_stats(request: Request, authorization: str | None = Header(default=None)) -> dict[str, Any]:
    settings: Settings = get_settings(request)
    _require_admin(settings, authorization)
    pool = get_pool(request)
    if pool is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="database_unavailable")
    index_repo = IndexStateRepository(pool)
    doc_repo = DocumentRepository(pool)
    chunk_repo = ChunkRepository(pool)
    index_row = index_repo.row()
    return {
        "index": index_row,
        "document_count": doc_repo.count(),
        "chunk_count": chunk_repo.count(),
    }


__all__ = ["router"]
