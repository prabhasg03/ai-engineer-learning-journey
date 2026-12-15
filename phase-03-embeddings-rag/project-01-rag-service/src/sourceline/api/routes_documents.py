"""Documents routes: list / detail / citation resolution."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Path, Query, Request, status

from sourceline.api.deps import get_pool
from sourceline.persistence.repositories import ChunkRepository, DocumentRepository

router = APIRouter(tags=["documents"])


@router.get("/v1/documents")
def list_documents(
    request: Request,
    phase: int | None = Query(default=None, ge=1, le=4),
    topic: int | None = Query(default=None, ge=1, le=64),
    doc_type: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
) -> dict[str, Any]:
    pool = get_pool(request)
    if pool is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="database_unavailable")
    repo = DocumentRepository(pool)
    rows = repo.by_filter(phase=phase, topic=topic, doc_type=doc_type)
    return {
        "documents": [
            {
                "doc_id": r["doc_id"],
                "title": r["title"],
                "doc_type": r["doc_type"],
                "phase": r["phase"],
                "topic": r["topic"],
                "chunk_count": r["chunk_count"],
            }
            for r in rows[:limit]
        ],
        "count": len(rows),
    }


@router.get("/v1/documents/{doc_id:path}")
def document_detail(
    request: Request,
    doc_id: str = Path(...),
) -> dict[str, Any]:
    pool = get_pool(request)
    if pool is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="database_unavailable")
    repo = DocumentRepository(pool)
    row = repo.by_id(doc_id)
    if not row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="not_found")
    chunks = ChunkRepository(pool).by_doc(doc_id)
    return {
        "doc_id": row["doc_id"],
        "title": row["title"],
        "doc_type": row["doc_type"],
        "phase": row["phase"],
        "topic": row["topic"],
        "chunk_count": row["chunk_count"],
        "chunks": [
            {
                "chunk_id": c["chunk_id"],
                "chunk_key": c["chunk_key"],
                "ordinal": c["ordinal"],
                "heading_path": c["heading_path"],
                "start_line": c["start_line"],
                "end_line": c["end_line"],
                # The chunk body is what retrieval and citations quote, so the UI can
                # preview exactly the indexed text instead of guessing from line spans.
                "content": c["content"],
            }
            for c in chunks
        ],
    }


__all__ = ["router"]
