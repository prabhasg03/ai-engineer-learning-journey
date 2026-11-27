"""Idempotent ingestion service: discover -> hash -> plan -> chunk -> embed -> upsert -> prune.

The pipeline is pure where possible and network-bound only for embedding. Every
document runs in its own transaction; a failed document leaves the previous rows
intact. Re-running on an unchanged corpus makes zero embedding calls.

Reference: docs/ingestion.md, docs/data-model.md §4-§6.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from psycopg.types.json import Jsonb

from sourceline.config import Settings, load_config
from sourceline.domain.chunking import ChunkingConfig, chunk_documents, chunking_report
from sourceline.domain.corpus import discover_documents, Manifest, build_manifest, manifest_to_json
from sourceline.domain.models import Chunk, Document
from sourceline.domain.tokens import count_tokens, ensure_embedding_limit
from sourceline.errors import (
    ChunkingError,
    CorpusError,
    PersistenceError,
    ValidationError,
)
from sourceline.persistence.pool import create_pool, pooled_connection
from sourceline.persistence import sql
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


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _short_id() -> str:
    return "run_" + hashlib.sha256(_now().isoformat().encode()).hexdigest()[:12]


@dataclass
class DocPlan:
    """The planned action for one discovered document."""

    doc_id: str
    state: str  # new | changed | unchanged | profile_changed | deleted
    document: Document | None = None
    chunks: list[Chunk] = field(default_factory=list)
    existing_chunk_ids: list[str] = field(default_factory=list)
    reason: str = ""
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
        self._pool = pool or create_pool(self.settings, open_pool=False)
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
            if str(existing["content_hash"]) != document.content_hash:
                if str(existing["profile_key"]) != self.settings.PROFILE_KEY:
                    plans.append(
                        DocPlan(
                            doc_id=document.doc_id,
                            state="profile_changed",
                            document=document,
                            reason="content and profile both changed",
                        )
                    )
                else:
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
                        state="profile_changed",
                        document=document,
                        reason="profile mismatch on unchanged content",
                    )
                )
                continue
            plans.append(
                DocPlan(
                    doc_id=document.doc_id,
                    state="unchanged",
                    document=document,
                    reason="hash and profile match",
                )
            )
        return plans, manifest

    # ------------------------------------------------------------------
    # Execute one document
    # ------------------------------------------------------------------
    def _execute_document(
        self,
        plan: DocPlan,
        *,
        prune: bool = False,
    ) -> DocPlan:
        document = plan.document
        if document is None:
            return plan

        if plan.state == "unchanged":
            plan.chunks_reused = len(plan.existing_chunk_ids)
            return plan

        # Chunk + embed (network happens before the write transaction).
        chunks = chunk_documents([document], self._chunk_config)[document.doc_id]
        # Diff against stored chunk IDs to reuse unchanged content-addressed IDs.
        stored = {c["chunk_id"]: c for c in self._chunk_repo.by_doc(document.doc_id)}
        plan.existing_chunk_ids = list(stored)

        new_chunk_ids: list[str] = []
        reused_chunk_ids: list[str] = []
        embedding_texts: list[str] = []
        embedding_text_index: list[int] = []

        for ordinal, chunk in enumerate(chunks):
            if chunk.chunk_id in stored:
                # Reuse: update only metadata/ordinal/lines, no embedding.
                reused_chunk_ids.append(chunk.chunk_id)
                continue
            new_chunk_ids.append(chunk.chunk_id)
            embedding_texts.append(
                self._embedding_text(document, chunk)
            )
            embedding_text_index.append(ordinal)

        # Embed only new chunk IDs in batches.
        batch_size = max(1, self.settings.EMBED_BATCH_SIZE)
        vectors: list[list[float]] = []
        call_count = 0
        token_total = 0
        for start in range(0, len(embedding_texts), batch_size):
            batch = embedding_texts[start : start + batch_size]
            call_count += 1
            batch_vectors = self._embed_with_retry(batch)
            vectors.extend(batch_vectors)
            token_total += sum(count_tokens(t) for t in batch)

        # Build persisted rows for new + reused chunks.
        rows: list[dict[str, Any]] = []
        new_index = 0
        for ordinal, chunk in enumerate(chunks):
            if chunk.chunk_id in reused_chunk_ids:
                rows.append(
                    {
                        "chunk_id": chunk.chunk_id,
                        "chunk_key": chunk.chunk_key,
                        "doc_id": document.doc_id,
                        "ordinal": ordinal,
                        "heading_path": chunk.heading_path,
                        "content": chunk.content,
                        "content_hash": chunk.content_hash,
                        "token_count": chunk.token_count,
                        "char_count": chunk.char_count,
                        "start_line": chunk.start_line,
                        "end_line": chunk.end_line,
                        "embedding": stored[chunk.chunk_id]["embedding"],
                        "embedding_model": stored[chunk.chunk_id]["embedding_model"],
                        "embedding_dimensions": stored[chunk.chunk_id][
                            "embedding_dimensions"
                        ],
                        "profile_key": self.settings.PROFILE_KEY,
                        "chunker_version": self.settings.CHUNKER_VERSION,
                    }
                )
                continue
            vector = vectors[new_index]
            new_index += 1
            rows.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "chunk_key": chunk.chunk_key,
                    "doc_id": document.doc_id,
                    "ordinal": ordinal,
                    "heading_path": chunk.heading_path,
                    "content": chunk.content,
                    "content_hash": chunk.content_hash,
                    "token_count": chunk.token_count,
                    "char_count": chunk.char_count,
                    "start_line": chunk.start_line,
                    "end_line": chunk.end_line,
                    "embedding": vector,
                    "embedding_model": self.settings.EMBEDDING_MODEL,
                    "embedding_dimensions": self.settings.EMBEDDING_DIMENSIONS,
                    "profile_key": self.settings.PROFILE_KEY,
                    "chunker_version": self.settings.CHUNKER_VERSION,
                }
            )

        # One transaction per document: all writes on a single connection so a
        # failure rolls the whole document back and readers see the prior version.
        try:
            with pooled_connection(self._pool) as connection:
                connection.execute("BEGIN")
                try:
                    for row in rows:
                        connection.execute(sql.CHUNK_UPSERT, row)
                    if rows:
                        keep_ids = [r["chunk_id"] for r in rows]
                        connection.execute(
                            sql.CHUNK_DELETE_STALE,
                            {"doc_id": document.doc_id, "keep": keep_ids},
                        )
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
                    connection.execute("COMMIT")
                except Exception as exc:
                    connection.rollback()
                    raise PersistenceError(
                        f"document transaction failed for {document.doc_id}: {exc}"
                    ) from exc
        except PersistenceError:
            raise

        kept_ids = {r["chunk_id"] for r in rows}
        stale_deleted = len(
            [cid for cid in plan.existing_chunk_ids if cid not in kept_ids]
        )

        plan.chunks = chunks
        plan.embedding_calls = call_count
        plan.embedding_tokens = token_total
        plan.chunks_inserted = len(new_chunk_ids)
        plan.chunks_updated = len(reused_chunk_ids)
        plan.chunks_deleted = stale_deleted
        plan.chunks_reused = len(reused_chunk_ids)
        plan.chunks_embedded = len(new_chunk_ids)
        return plan

    def _embed_with_retry(self, texts: list[str]) -> list[list[float]]:
        def call() -> list[list[float]]:
            return self._embedder.embed(texts)

        return retry(call, policy=RetryPolicy(max_attempts=5, base_seconds=0.4, cap_seconds=3.0))

    def _embedding_text(self, document: Document, chunk: Chunk) -> str:
        from sourceline.domain.chunking import build_embedding_text

        return build_embedding_text(document, chunk)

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
                root=root, include_meta=include_meta, source_commit=source_commit
            )
            report.documents_seen = len(plans)
            report.source_commit = manifest.source_commit

            if dry_run:
                report.status = "skipped"
                report.duration_ms = int((time.monotonic() - started) * 1000)
                return report

            advisory_key = "sourceline:ingest"
            with pooled_connection(self._pool) as connection:
                connection.execute(
                    "SELECT pg_try_advisory_lock(hashtext(%s)) AS locked",
                    (advisory_key,),
                )
                locked = bool(connection.fetchone()[0])
                connection.commit()
                if not locked:
                    report.status = "skipped"
                    report.error_code = "ingest_locked"
                    report.error_message = "another ingest is running"
                    report.duration_ms = int((time.monotonic() - started) * 1000)
                    return report

            try:
                # Mark building for full rebuilds only.
                if mode == "full":
                    self._index_repo.upsert(
                        profile_key=self.settings.PROFILE_KEY,
                        embedding_model=self.settings.EMBEDDING_MODEL,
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
                    if plan.state == "deleted":
                        continue
                    try:
                        plan = self._execute_document(plan, prune=prune)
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
                    except Exception as exc:  # one document fails, others continue
                        LOGGER.exception("document failed: %s", plan.doc_id)
                        any_failure = True
                        report.documents_failed += 1
                        report.failures.append(
                            {
                                "doc_id": plan.doc_id,
                                "code": "document_failed",
                                "message": str(exc)[:200],
                            }
                        )
                        continue

                    if plan.state == "new":
                        report.documents_new += 1
                    elif plan.state == "changed":
                        report.documents_changed += 1
                    elif plan.state == "profile_changed":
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

                # Deletes (prune).
                if prune:
                    stored_ids = {
                        row["doc_id"] for row in self._doc_repo.all()
                    }
                    seen_ids = {p.document.doc_id for p in plans if p.document}
                    for doc_id in sorted(stored_ids - seen_ids):
                        try:
                            self._doc_repo.delete(doc_id)
                            report.documents_deleted += 1
                        except Exception as exc:
                            LOGGER.exception("prune failed: %s", doc_id)
                            any_failure = True
                            report.failures.append(
                                {"doc_id": doc_id, "code": "prune_failed", "message": str(exc)[:200]}
                            )

                # Counts + invariants.
                doc_count = self._doc_repo.count()
                chunk_count = self._chunk_repo.count()
                report.documents_seen = doc_count

                status = "success"
                if any_failure:
                    status = "partial" if (report.chunks_inserted or report.chunks_updated) else "failed"

                self._index_repo.upsert(
                    profile_key=self.settings.PROFILE_KEY,
                    embedding_model=self.settings.EMBEDDING_MODEL,
                    embedding_dimensions=self.settings.EMBEDDING_DIMENSIONS,
                    chunker_version=self.settings.CHUNKER_VERSION,
                    status=status,
                    built_at=_now(),
                    source_commit=manifest.source_commit,
                    document_count=doc_count,
                    chunk_count=chunk_count,
                )
                report.status = status

            finally:
                pass  # advisory lock released by session end

        except PersistenceError as exc:
            report.status = "failed"
            report.error_code = "persistence_error"
            report.error_message = str(exc)[:200]
        except Exception as exc:  # noqa: BLE001 - top-level run guard
            LOGGER.exception("ingest run failed")
            report.status = "failed"
            report.error_code = "run_failed"
            report.error_message = str(exc)[:200]

        report.duration_ms = int((time.monotonic() - started) * 1000)

        # Persist the run record.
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

        return report


def manifest_source_commit(documents: Iterable[Document]) -> str:
    commits = {d.source_commit for d in documents if d.source_commit}
    return sorted(commits)[0] if commits else "unknown"


__all__ = ["IngestService", "IngestReport", "DocPlan"]
