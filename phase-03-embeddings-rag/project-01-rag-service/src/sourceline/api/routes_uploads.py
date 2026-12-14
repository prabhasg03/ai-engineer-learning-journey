"""Upload routes: ``POST`` / ``GET`` / ``DELETE /v1/uploads``.

A PDF is parsed and indexed under the reserved ``uploads/`` doc-id prefix, so the
existing query filter ``{"path_prefix": "uploads/"}`` scopes answers to uploads.

Upload and delete require the admin bearer token in ``hosted`` mode. In ``local`` and
``test`` mode they are open so the offline demo works without a key.
"""

from __future__ import annotations

from typing import Any

from fastapi import (
    APIRouter,
    File,
    Form,
    Header,
    HTTPException,
    Request,
    UploadFile,
    status,
)
from starlette.concurrency import run_in_threadpool

from sourceline.api.deps import get_pool, get_settings
from sourceline.config import Settings
from sourceline.services.uploads import UploadService

router = APIRouter(tags=["uploads"])


def _require_write_access(settings: Settings, authorization: str | None) -> None:
    if settings.ENV in {"local", "test"}:
        return
    token = settings.ADMIN_TOKEN
    if not token:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="uploads_not_configured",
        )
    if authorization != f"Bearer {token}":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="unauthorized"
        )


@router.post("/v1/uploads", status_code=status.HTTP_201_CREATED)
async def upload_pdf(
    request: Request,
    file: UploadFile = File(...),
    title: str | None = Form(default=None),
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    settings: Settings = get_settings(request)
    _require_write_access(settings, authorization)
    pool = get_pool(request)
    if pool is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="database_unavailable",
        )

    # Read one byte past the limit so an oversized file is rejected without buffering it.
    data = await file.read(settings.MAX_UPLOAD_BYTES + 1)
    if len(data) > settings.MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=(
                f"The PDF is larger than the {settings.MAX_UPLOAD_BYTES} byte limit. "
                "Split it and try again."
            ),
        )

    service = UploadService(settings, pool=pool)
    # Parsing, embedding, and the sync psycopg calls must not block the event loop.
    return await run_in_threadpool(
        service.upload, data, filename=file.filename, title=title
    )


@router.get("/v1/uploads")
def list_uploads(request: Request) -> dict[str, Any]:
    pool = get_pool(request)
    if pool is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="database_unavailable",
        )
    settings: Settings = get_settings(request)
    uploads = UploadService(settings, pool=pool).list_uploads()
    return {"uploads": uploads, "count": len(uploads)}


@router.delete("/v1/uploads/{doc_id:path}")
def delete_upload(
    request: Request,
    doc_id: str,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    settings: Settings = get_settings(request)
    _require_write_access(settings, authorization)
    pool = get_pool(request)
    if pool is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="database_unavailable",
        )
    deleted = UploadService(settings, pool=pool).delete(doc_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="not_found")
    return {"deleted": True, "doc_id": doc_id}


__all__ = ["router"]
