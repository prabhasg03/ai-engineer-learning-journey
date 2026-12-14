"""Idempotent ingestion service: discover -> hash -> plan -> chunk -> embed -> upsert -> prune.

The pipeline is pure where possible and network-bound only for embedding. Every document
is written in its own transaction; a failed document leaves the previous rows intact.
Re-running on an unchanged corpus makes **zero** embedding calls.

Reference: ``docs/ingestion.md``, ``docs/data-model.md`` §4–§6.
"""

from __future__ import annotations

import hashlib
import logging
import time
import uuid
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from psycopg.types.json import Jsonb

from sourceline.config import Settings, load_config
from sourceline.domain.chunking import ChunkingConfig, build_embedding_text, chunk_documents
from sourceline.domain.corpus import Manifest, build_manifest, discover_documents
from sourceline.domain.models import Chunk, Document
from sourceline.domain.tokens import count_tokens
from sourceline.errors import PersistenceError, ValidationError
from sourceline.persistence import sql
from sourceline.persistence.pool import create_pool, pooled_connection
from sourceline.persistence.repositories import (
    ChunkRepository,
    DocumentRepository,
    IngestRunRepository,
    IndexStateRepository,
)
from sourceline.providers import build_embedding_provider
from sourceline.resilience import RetryPolicy, retry

LOGGER = logging.getLogger(__name__)


def _now() -> datetime:
    return datetime.now(UTC)


def _short_id() -> str:
    return "run_" + uuid.uuid4().hex[:16]


@dataclass
class DocPlan:
    """The planned action for one discovered document."""

    doc_id: str
    state: str  # new | changed | unchanged | deleted
    document: Document | None = None
    chunks: list[Chunk] = field(default_factory=list)
    existing_chunk_ids: list[str] = field(default_factory=list)
    reason: str = ""
    chunks_inserted: int = 0
    chunks_updated: int = 0
    chunks_deleted: int = 0
    chunks_reused: int = 0
    chunks_embedded: int = 0
    embedding_calls: int = 0
    embedding_tokens: int = 0


@dataclass
class IngestReport:
    run_id: str
    mode: str
    status: str
    profile_key: str
    source_commit: str
    documents_seen: int = 0
    documents_new: int = 0
    documents_changed: int = 0
    documents_unchanged: int = 0
    documents_deleted: int = 0
    documents_failed: int = 0
    chunks_inserted: int = 0
    chunks_updated: int = 0
    chunks_deleted: int = 0
    chunks_reused: int = 0
    chunks_embedded: int = 0
    embedding_calls: int = 0
    embedding_tokens: int = 0
    duration_ms: int = 0
    error_code: str | None = None
    error_message: str | None = None
    failures: list[dict[str, Any]] = field(default_factory=list)
    per_document: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "mode": self.mode,
            "status": self.status,
            "profile_key": self.profile_key,
            "source_commit": self.source_commit,
            "documents_seen": self.documents_seen,
            "documents_new": self.documents_new,
            "documents_changed": self.documents_changed,
            "documents_unchanged": self.documents_unchanged,
            "documents_deleted": self.documents_deleted,
            "documents_failed": self.documents_failed,
            "chunks_inserted": self.chunks_inserted,
            "chunks_updated": self.chunks_updated,
            "chunks_deleted": self.chunks_deleted,
            "chunks_reused": self.chunks_reused,
            "chunks_embedded": self.chunks_embedded,
            "embedding_calls": self.embedding_calls,
            "embedding_tokens": self.embedding_tokens,
            "duration_ms": self.duration_ms,
            "error_code": self.error_code,
            "error_message": self.error_message,
            "failures": self.failures,
            "per_document": self.per_document,
        }


class IngestService:
    """Orchestrates one ingestion run."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        pool: Any = None,
    ) -> None:
        self.settings = settings or load_config()
        self._pool = pool or create_pool(self.settings, open_pool=True)
        self._embedder = build_embedding_provider(self.settings)
        self._chunk_config = ChunkingConfig.from_settings(self.settings)
        self._doc_repo = DocumentRepository(self._pool)
        self._chunk_repo = ChunkRepository(self._pool)
        self._index_repo = IndexStateRepository(self._pool)
        self._run_repo = IngestRunRepository(self._pool)

    # ------------------------------------------------------------------
    # Plan
    # ------------------------------------------------------------------
    def plan(
        self,
        *,
        root: str | Path,
        include_meta: bool = False,
        source_commit: str | None = None,
        force: bool = False,
    ) -> tuple[list[DocPlan], Manifest]:
        """Discover the corpus and classify each document against stored state."""
        documents = discover_documents(
            root, include_meta=include_meta, source_commit=source_commit
        )
        manifest = build_manifest(
            documents,
            profile_key=self.settings.PROFILE_KEY,
            root=str(root),
            source_commit=manifest_source_commit(documents),
        )
        plans: list[DocPlan] = []
        for document in documents:
            existing = self._doc_repo.by_id(document.doc_id)
            if existing is None:
                plans.append(
                    DocPlan(
                        doc_id=document.doc_id,
                        state="new",
                        document=document,
                        reason="no stored row",
                    )
                )
                continue
            if force:
                plans.append(
                    DocPlan(
                        doc_id=document.doc_id,
                        state="changed",
                        document=document,
                        reason="full rebuild requested",
                    )
                )
                continue
            if str(existing["content_hash"]) != document.content_hash:
                plans.append(
                    DocPlan(
                        doc_id=document.doc_id,
                        state="changed",
                        document=document,
                        reason="content hash changed",
                    )
                )
                continue
            if str(existing["profile_key"]) != self.settings.PROFILE_KEY:
                plans.append(
                    DocPlan(
                        doc_id=document.doc_id,
                        state="changed",
                        document=document,
                        reason="embedding profile changed",
                    )
                )
                continue
            plan = DocPlan(
                doc_id=document.doc_id,
                state="unchanged",
                document=document,
                reason="hash and profile match",
            )
            plan.chunks_reused = int(existing.get("chunk_count") or 0)
            plans.append(plan)
        return plans, manifest

    # ------------------------------------------------------------------
    # Execute one document
    # ------------------------------------------------------------------
    def _stored_chunks(self, doc_id: str) -> dict[str, dict[str, Any]]:
        return {
            str(row["chunk_id"]): row for row in self._chunk_repo.by_doc(doc_id)
        }

    def _execute_document(self, plan: DocPlan, *, force_embed: bool = False) -> DocPlan:
        document = plan.document
        if document is None:
            return plan

        if plan.state == "unchanged" and not force_embed:
            return plan

        chunks = chunk_documents([document], self._chunk_config)[document.doc_id]
        stored = self._stored_chunks(document.doc_id)
        plan.existing_chunk_ids = list(stored)

        reusable: set[str] = set()
        keep: set[str] = set()
        embedding_texts: list[str] = []
        embedding_positions: list[int] = []

        for position, chunk in enumerate(chunks):
            keep.add(chunk.chunk_id)
            previous = stored.get(chunk.chunk_id)
            can_reuse = (
                not force_embed
                and previous is not None
                and previous.get("embedding") is not None
                and str(previous.get("profile_key")) == self.settings.PROFILE_KEY
                and int(previous.get("embedding_dimensions") or 0)
                == self.settings.EMBEDDING_DIMENSIONS
            )
            if can_reuse:
                reusable.add(chunk.chunk_id)
                continue
            embedding_texts.append(build_embedding_text(document, chunk))
            embedding_positions.append(position)

        # Embed only chunks whose content-addressed id is new (or whose profile changed).
        batch_size = max(1, self.settings.EMBED_BATCH_SIZE)
        vectors: list[list[float]] = []
        call_count = 0
        token_total = 0
        for start in range(0, len(embedding_texts), batch_size):
            batch = embedding_texts[start : start + batch_size]
            call_count += 1
            vectors.extend(self._embed_with_retry(batch))
            token_total += sum(count_tokens(text) for text in batch)

        vector_by_position = dict(zip(embedding_positions, vectors, strict=True))

        rows: list[dict[str, Any]] = []
        for position, chunk in enumerate(chunks):
            if chunk.chunk_id in reusable:
                previous = stored[chunk.chunk_id]
                embedding = previous["embedding"]
                embedding_model = str(previous["embedding_model"])
                embedding_dimensions = int(previous["embedding_dimensions"])
            else:
                embedding = vector_by_position[position]
                embedding_model = self.settings.effective_embedding_model
                embedding_dimensions = self.settings.EMBEDDING_DIMENSIONS
            rows.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "chunk_key": chunk.chunk_key,
                    "doc_id": document.doc_id,
                    "ordinal": position,
                    "heading_path": chunk.heading_path,
                    "content": chunk.content,
                    "content_hash": chunk.content_hash,
                    "token_count": chunk.token_count,
                    "char_count": chunk.char_count,
                    "start_line": chunk.start_line,
                    "end_line": chunk.end_line,
                    "embedding": embedding,
                    "embedding_model": embedding_model,
                    "embedding_dimensions": embedding_dimensions,
                    "profile_key": self.settings.PROFILE_KEY,
                    "chunker_version": self.settings.CHUNKER_VERSION,
                }
            )

        # One transaction per document. The document row is written first because chunks
        # reference it. Existing chunks are deleted before the new rows are inserted so a
        # re-order cannot collide with UNIQUE (doc_id, ordinal).
        try:
            with pooled_connection(self._pool) as connection:
                connection.execute("BEGIN")
                try:
                    connection.execute(
                        sql.DOCUMENT_UPSERT,
                        {
                            "doc_id": document.doc_id,
                            "title": document.title,
                            "doc_type": document.doc_type,
                            "phase": document.phase,
                            "topic": document.topic,
                            "source_commit": document.source_commit,
                            "content_hash": document.content_hash,
                            "byte_size": document.byte_size,
                            "word_count": document.word_count,
                            "chunk_count": len(chunks),
                            "profile_key": self.settings.PROFILE_KEY,
                            "metadata": Jsonb(dict(document.metadata)),
                        },
                    )
                    connection.execute(
                        sql.CHUNK_DELETE_DOC, {"doc_id": document.doc_id}
                    )
                    for row in rows:
                        connection.execute(sql.CHUNK_UPSERT, row)
                    connection.execute("COMMIT")
                except Exception as exc:
                    connection.rollback()
                    raise PersistenceError(
                        f"document transaction failed for {document.doc_id}: {exc}"
                    ) from exc
        except PersistenceError:
            raise

        inserted = len(chunks) - len(reusable)
        plan.chunks = chunks
        plan.embedding_calls = call_count
        plan.embedding_tokens = token_total
        plan.chunks_inserted = inserted
        plan.chunks_updated = len(reusable)
        plan.chunks_deleted = len(set(stored) - keep)
        plan.chunks_reused = len(reusable)
        plan.chunks_embedded = inserted
        return plan

    def _embed_with_retry(self, texts: list[str]) -> list[list[float]]:
        def call() -> list[list[float]]:
            return self._embedder.embed(texts)

        return retry(
            call,
            policy=RetryPolicy(max_attempts=5, base_seconds=0.4, cap_seconds=3.0),
        )

    # ------------------------------------------------------------------
    # Single-document ingestion (user uploads)
    # ------------------------------------------------------------------
    def index_state(self) -> dict[str, Any] | None:
        """The single index-state row, if the index has ever been built."""
        return self._index_repo.row()

    def ingest_document(self, document: Document) -> DocPlan:
        """Index one already-built :class:`Document` (an uploaded PDF).

        Reuses the corpus pipeline, so an identical re-upload makes zero embedding
        calls. The caller is responsible for writing the index-state row afterwards
        via :meth:`refresh_index_state`.
        """
        existing = self._doc_repo.by_id(document.doc_id)
        if existing is None:
            plan = DocPlan(
                doc_id=document.doc_id,
                state="new",
                document=document,
                reason="uploaded document",
            )
        elif str(existing["content_hash"]) != document.content_hash:
            plan = DocPlan(
                doc_id=document.doc_id,
                state="changed",
                document=document,
                reason="uploaded content changed",
            )
        elif str(existing["profile_key"]) != self.settings.PROFILE_KEY:
            plan = DocPlan(
                doc_id=document.doc_id,
                state="changed",
                document=document,
                reason="embedding profile changed",
            )
        else:
            plan = DocPlan(
                doc_id=document.doc_id,
                state="unchanged",
                document=document,
                reason="hash and profile match",
            )
            plan.chunks_reused = int(existing.get("chunk_count") or 0)
            return plan
        return self._execute_document(plan)

    def delete_uploaded_document(self, doc_id: str) -> bool:
        """Delete an uploaded document and its chunks (FK cascade).

        Only ``uploads/`` ids are accepted so the built corpus can never be removed
        through the upload API.
        """
        if not doc_id.startswith("uploads/"):
            raise ValidationError(
                "Only uploaded documents can be deleted.", details={"doc_id": doc_id}
            )
        if self._doc_repo.by_id(doc_id) is None:
            return False
        # Chunks reference documents with ON DELETE CASCADE.
        self._doc_repo.delete(doc_id)
        return True

    def refresh_index_state(
        self, *, source_commit: str | None = None
    ) -> dict[str, Any] | None:
        """Recompute document/chunk counts and readiness after an upload mutation."""
        existing = self._index_repo.row()
        if (
            existing is not None
            and str(existing.get("profile_key")) != self.settings.PROFILE_KEY
        ):
            # Never relabel an index built with another embedding profile.
            return existing
        doc_count = self._doc_repo.count()
        chunk_count = self._chunk_repo.count()
        ready = doc_count > 0 and chunk_count > 0
        previous_commit = (
            str(existing["source_commit"])
            if existing and existing.get("source_commit")
            else None
        )
        self._index_repo.upsert(
            profile_key=self.settings.PROFILE_KEY,
            embedding_model=self.settings.effective_embedding_model,
            embedding_dimensions=self.settings.EMBEDDING_DIMENSIONS,
            chunker_version=self.settings.CHUNKER_VERSION,
            status="ready" if ready else "failed",
            built_at=_now() if ready else None,
            source_commit=source_commit or previous_commit or "upload",
            document_count=doc_count,
            chunk_count=chunk_count,
        )
        return self._index_repo.row()

    # ------------------------------------------------------------------
    # Full run
    # ------------------------------------------------------------------
    def run(
        self,
        *,
        root: str | Path = "../..",
        mode: str = "changed",
        trigger: str = "cli",
        prune: bool = False,
        include_meta: bool = False,
        dry_run: bool = False,
        confirm_full: bool = False,
        source_commit: str | None = None,
    ) -> IngestReport:
        started = time.monotonic()
        if mode not in {"changed", "full"}:
            raise ValueError("mode must be 'changed' or 'full'")

        report = IngestReport(
            run_id=_short_id(),
            mode=mode,
            status="running",
            profile_key=self.settings.PROFILE_KEY,
            source_commit=source_commit or "unknown",
        )

        if mode == "full" and not confirm_full:
            report.status = "failed"
            report.error_code = "usage_error"
            report.error_message = "--confirm-full is required with --scope full"
            report.duration_ms = int((time.monotonic() - started) * 1000)
            return report

        try:
            plans, manifest = self.plan(
                root=root,
                include_meta=include_meta,
                source_commit=source_commit,
                force=(mode == "full"),
            )
            report.documents_seen = len(plans)
            report.source_commit = manifest.source_commit

            if dry_run:
                for plan in plans:
                    if plan.state == "unchanged" or plan.document is None:
                        continue
                    chunks = chunk_documents([plan.document], self._chunk_config)[
                        plan.document.doc_id
                    ]
                    report.chunks_inserted += len(chunks)
                report.status = "skipped"
                report.duration_ms = int((time.monotonic() - started) * 1000)
                self._record_run(report, mode, trigger)
                return report

            lock_connection = self._pool.getconn()
            locked = False
            try:
                row = lock_connection.execute(
                    "SELECT pg_try_advisory_lock(hashtext(%s))",
                    ("sourceline:ingest",),
                ).fetchone()
                locked = bool(row and row[0])
                if not locked:
                    report.status = "skipped"
                    report.error_code = "ingest_locked"
                    report.error_message = "another ingest is running"
                    report.duration_ms = int((time.monotonic() - started) * 1000)
                    self._record_run(report, mode, trigger)
                    return report

                self._index_repo.upsert(
                    profile_key=self.settings.PROFILE_KEY,
                    embedding_model=self.settings.effective_embedding_model,
                    embedding_dimensions=self.settings.EMBEDDING_DIMENSIONS,
                    chunker_version=self.settings.CHUNKER_VERSION,
                    status="building",
                    built_at=None,
                    source_commit=manifest.source_commit,
                    document_count=0,
                    chunk_count=0,
                )

                any_failure = False
                for plan in plans:
                    try:
                        plan = self._execute_document(
                            plan, force_embed=(mode == "full")
                        )
                        self._add_to_report(report, plan)
                    except Exception as exc:  # one document fails, others continue
                        LOGGER.exception("document failed: %s", plan.doc_id)
                        any_failure = True
                        report.documents_failed += 1
                        report.failures.append(
                            {
                                "doc_id": plan.doc_id,
                                "code": "document_failed",
                                "message": str(exc)[:300],
                            }
                        )

                if prune:
                    self._prune(plans, report)
                    any_failure = any_failure or bool(report.failures)

                if mode == "full":
                    # A full rebuild replaces the active profile; remove anything left from
                    # an older profile so readiness and counts reflect exactly this index.
                    with pooled_connection(self._pool) as connection:
                        connection.execute(
                            sql.CHUNK_DELETE_OTHER_PROFILES,
                            {"profile_key": self.settings.PROFILE_KEY},
                        )
                        connection.execute(
                            sql.DOCUMENT_DELETE_OTHER_PROFILES,
                            {"profile_key": self.settings.PROFILE_KEY},
                        )

                doc_count = self._doc_repo.count()
                chunk_count = self._chunk_repo.count()
                report.documents_seen = doc_count

                ready = doc_count > 0 and chunk_count > 0
                status = "success"
                if any_failure:
                    status = "partial" if ready else "failed"
                if not ready:
                    status = "failed"

                self._index_repo.upsert(
                    profile_key=self.settings.PROFILE_KEY,
                    embedding_model=self.settings.effective_embedding_model,
                    embedding_dimensions=self.settings.EMBEDDING_DIMENSIONS,
                    chunker_version=self.settings.CHUNKER_VERSION,
                    status="ready" if ready else "failed",
                    built_at=_now() if ready else None,
                    source_commit=manifest.source_commit,
                    document_count=doc_count,
                    chunk_count=chunk_count,
                )
                report.status = status
            finally:
                if locked:
                    try:
                        lock_connection.execute(
                            "SELECT pg_advisory_unlock(hashtext(%s))",
                            ("sourceline:ingest",),
                        )
                        lock_connection.commit()
                    except Exception:  # pragma: no cover - defensive
                        LOGGER.exception("failed to release ingest advisory lock")
                self._pool.putconn(lock_connection)

        except Exception as exc:  # noqa: BLE001 - top-level run guard
            LOGGER.exception("ingest run failed")
            report.status = "failed"
            report.error_code = (
                "persistence_error" if isinstance(exc, PersistenceError) else "run_failed"
            )
            report.error_message = str(exc)[:300]

        report.duration_ms = int((time.monotonic() - started) * 1000)
        self._record_run(report, mode, trigger)
        return report

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _add_to_report(report: IngestReport, plan: DocPlan) -> None:
        report.per_document.append(
            {
                "doc_id": plan.doc_id,
                "state": plan.state,
                "chunks_inserted": plan.chunks_inserted,
                "chunks_updated": plan.chunks_updated,
                "chunks_deleted": plan.chunks_deleted,
                "chunks_reused": plan.chunks_reused,
                "chunks_embedded": plan.chunks_embedded,
                "embedding_calls": plan.embedding_calls,
                "embedding_tokens": plan.embedding_tokens,
                "reason": plan.reason,
            }
        )
        if plan.state == "new":
            report.documents_new += 1
        elif plan.state == "changed":
            report.documents_changed += 1
        else:
            report.documents_unchanged += 1
        report.chunks_inserted += plan.chunks_inserted
        report.chunks_updated += plan.chunks_updated
        report.chunks_deleted += plan.chunks_deleted
        report.chunks_reused += plan.chunks_reused
        report.chunks_embedded += plan.chunks_embedded
        report.embedding_calls += plan.embedding_calls
        report.embedding_tokens += plan.embedding_tokens

    def _prune(self, plans: list[DocPlan], report: IngestReport) -> None:
        stored_ids = {str(row["doc_id"]) for row in self._doc_repo.all()}
        seen_ids = {plan.doc_id for plan in plans}
        for doc_id in sorted(stored_ids - seen_ids):
            try:
                self._doc_repo.delete(doc_id)
                report.documents_deleted += 1
            except Exception as exc:
                LOGGER.exception("prune failed: %s", doc_id)
                report.failures.append(
                    {
                        "doc_id": doc_id,
                        "code": "prune_failed",
                        "message": str(exc)[:300],
                    }
                )

    def _record_run(self, report: IngestReport, mode: str, trigger: str) -> None:
        try:
            self._run_repo.insert(
                {
                    "run_id": report.run_id,
                    "mode": mode,
                    "trigger": trigger,
                    "status": report.status,
                    "profile_key": report.profile_key,
                    "source_commit": report.source_commit,
                    "stats": Jsonb(report.to_dict()),
                }
            )
        except Exception:  # never let recording a run break the report
            LOGGER.exception("failed to persist ingest run record")


def manifest_source_commit(documents: Iterable[Document]) -> str:
    commits = {document.source_commit for document in documents if document.source_commit}
    return sorted(commits)[0] if commits else "unknown"


__all__ = ["IngestService", "IngestReport", "DocPlan"]
