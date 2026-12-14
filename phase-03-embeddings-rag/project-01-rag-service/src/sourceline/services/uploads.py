"""Upload service: PDF bytes -> extracted Markdown -> indexed document.

The upload path is a thin orchestration layer over the same pipeline the corpus uses:
:func:`sourceline.domain.pdf.build_uploaded_document` turns the PDF into a Markdown
``Document`` with ``uploads/<sha>-<slug>.pdf`` as its id, and
:class:`sourceline.services.ingest.IngestService` chunks, embeds, and upserts it.

Only extracted text and metadata are persisted; the raw PDF is never written to disk.
"""

from __future__ import annotations

from typing import Any

from sourceline.config import Settings, load_config
from sourceline.domain.pdf import build_uploaded_document
from sourceline.errors import (
    IndexProfileMismatchError,
    LockAcquisitionError,
    ValidationError,
)
from sourceline.persistence.pool import create_pool
from sourceline.persistence.repositories import DocumentRepository
from sourceline.services.ingest import IngestService

MAX_EXTRACTED_CHARS = 1_000_000


def _summarise(row: dict[str, Any]) -> dict[str, Any]:
    metadata = row.get("metadata") or {}
    return {
        "doc_id": row["doc_id"],
        "title": row["title"],
        "doc_type": row["doc_type"],
        "chunk_count": row.get("chunk_count"),
        "byte_size": row.get("byte_size"),
        "indexed_at": row.get("indexed_at"),
        "filename": metadata.get("filename"),
        "pages": metadata.get("pages"),
        "extracted_chars": metadata.get("extracted_chars"),
        "sha256": metadata.get("sha256"),
    }


class UploadService:
    """Owns upload validation, indexing, listing, and deletion."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        pool: Any = None,
        ingest: IngestService | None = None,
    ) -> None:
        self.settings = settings or load_config()
        self._pool = pool or create_pool(self.settings, open_pool=True)
        self._doc_repo = DocumentRepository(self._pool)
        self._ingest = ingest or IngestService(self.settings, pool=self._pool)

    def _check_index(self) -> dict[str, Any] | None:
        """Reject uploads that would write into a mismatched or busy index."""
        state = self._ingest.index_state()
        if state is None:
            return None
        if str(state.get("profile_key")) != self.settings.PROFILE_KEY:
            raise IndexProfileMismatchError(
                "The active index uses a different embedding profile. Reindex before uploading."
            )
        if state.get("status") == "building":
            raise LockAcquisitionError(
                "A reindex is running. Try the upload again when it finishes."
            )
        return state

    def upload(
        self,
        data: bytes,
        *,
        filename: str | None,
        title: str | None = None,
    ) -> dict[str, Any]:
        """Extract, index, and describe one uploaded PDF."""
        if not data:
            raise ValidationError("The uploaded file is empty.")
        if len(data) > self.settings.MAX_UPLOAD_BYTES:
            raise ValidationError(
                f"The PDF is larger than the {self.settings.MAX_UPLOAD_BYTES} byte limit.",
                details={
                    "bytes": len(data),
                    "max_bytes": self.settings.MAX_UPLOAD_BYTES,
                },
            )
        self._check_index()

        document = build_uploaded_document(
            data,
            filename=filename,
            title=title,
            max_pages=self.settings.MAX_UPLOAD_PAGES,
            max_chars=MAX_EXTRACTED_CHARS,
        )
        plan = self._ingest.ingest_document(document)

        if plan.state == "unchanged":
            index = self._ingest.index_state() or {}
        else:
            # Keep the corpus source commit: one upload must not relabel the whole index.
            index = self._ingest.refresh_index_state() or {}

        row = self._doc_repo.by_id(document.doc_id)
        if row is None:  # pragma: no cover - ingest either writes or raises
            raise ValidationError("The uploaded document could not be stored.")
        return {
            "document": _summarise(row),
            "ingest": {
                "state": plan.state,
                "chunks_inserted": plan.chunks_inserted,
                "chunks_reused": plan.chunks_reused,
                "chunks_deleted": plan.chunks_deleted,
                "embedding_calls": plan.embedding_calls,
                "embedding_tokens": plan.embedding_tokens,
            },
            "index": {
                "status": index.get("status"),
                "document_count": index.get("document_count"),
                "chunk_count": index.get("chunk_count"),
            },
        }

    def list_uploads(self) -> list[dict[str, Any]]:
        return [_summarise(row) for row in self._doc_repo.uploads()]

    def delete(self, doc_id: str) -> bool:
        """Delete an uploaded document. Returns ``False`` when it does not exist."""
        deleted = self._ingest.delete_uploaded_document(doc_id)
        if deleted:
            self._ingest.refresh_index_state()
        return deleted


__all__ = ["MAX_EXTRACTED_CHARS", "UploadService"]
