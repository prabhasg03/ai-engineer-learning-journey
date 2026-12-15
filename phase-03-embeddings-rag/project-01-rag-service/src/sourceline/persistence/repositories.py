"""Persistence repositories: hand-written SQL through psycopg 3, no ORM.

Each repository method opens its own connection from the pool (or uses a supplied
one) and commits/rolls back explicitly. Read methods never hold write locks.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from psycopg.types.json import Jsonb

from sourceline.persistence import sql
from sourceline.persistence.pool import pooled_connection


def _now_utc() -> datetime:
    return datetime.now(UTC)


def _json(value: Any) -> Jsonb:
    return Jsonb(value) if value is not None else Jsonb({})


def _row_to_dict(cursor: Any, row: Any) -> dict[str, Any]:
    columns = [desc.name for desc in cursor.description] if cursor.description else []
    return dict(zip(columns, row))


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------

class DocumentRepository:
    def __init__(self, pool: Any) -> None:
        self._pool = pool

    def upsert(self, document: Mapping[str, Any]) -> None:
        with pooled_connection(self._pool) as connection:
            connection.execute(sql.DOCUMENT_UPSERT, dict(document))
            connection.commit()

    def delete(self, doc_id: str) -> None:
        with pooled_connection(self._pool) as connection:
            connection.execute(sql.DOCUMENT_DELETE, {"doc_id": doc_id})
            connection.commit()

    def by_id(self, doc_id: str) -> dict[str, Any] | None:
        with pooled_connection(self._pool) as connection:
            cursor = connection.execute(sql.DOCUMENT_BY_ID, {"doc_id": doc_id})
            row = cursor.fetchone()
            return _row_to_dict(cursor, row) if row else None

    def all(self) -> list[dict[str, Any]]:
        with pooled_connection(self._pool) as connection:
            cursor = connection.execute(sql.DOCUMENTS_ALL)
            return [_row_to_dict(cursor, row) for row in cursor.fetchall()]

    def by_filter(
        self,
        *,
        phase: int | None = None,
        topic: int | None = None,
        doc_type: str | None = None,
        path_prefix: str | None = None,
    ) -> list[dict[str, Any]]:
        with pooled_connection(self._pool) as connection:
            cursor = connection.execute(
                sql.DOCUMENTS_BY_FILTER,
                {
                    "phase": phase,
                    "topic": topic,
                    "doc_type": doc_type,
                    "path_prefix": path_prefix,
                },
            )
            return [_row_to_dict(cursor, row) for row in cursor.fetchall()]

    def count(self) -> int:
        with pooled_connection(self._pool) as connection:
            cursor = connection.execute(sql.DOCUMENT_COUNT)
            row = cursor.fetchone()
            return int(row[0]) if row else 0

    def uploads(self) -> list[dict[str, Any]]:
        """Every user-uploaded PDF, newest first."""
        with pooled_connection(self._pool) as connection:
            cursor = connection.execute(sql.DOCUMENTS_UPLOADS)
            return [_row_to_dict(cursor, row) for row in cursor.fetchall()]


# ---------------------------------------------------------------------------
# Chunks
# ---------------------------------------------------------------------------

class ChunkRepository:
    def __init__(self, pool: Any) -> None:
        self._pool = pool

    def upsert(self, chunk: Mapping[str, Any]) -> None:
        with pooled_connection(self._pool) as connection:
            connection.execute(sql.CHUNK_UPSERT, dict(chunk))
            connection.commit()

    def upsert_many(self, chunks: Iterable[Mapping[str, Any]]) -> None:
        chunks = list(chunks)
        if not chunks:
            return
        with pooled_connection(self._pool) as connection:
            for chunk in chunks:
                connection.execute(sql.CHUNK_UPSERT, dict(chunk))
            connection.commit()

    def by_doc(self, doc_id: str) -> list[dict[str, Any]]:
        with pooled_connection(self._pool) as connection:
            cursor = connection.execute(sql.CHUNKS_BY_DOC, {"doc_id": doc_id})
            return [_row_to_dict(cursor, row) for row in cursor.fetchall()]

    def opening_for_filter(
        self,
        profile_key: str,
        *,
        phase: int | None = None,
        topic: int | None = None,
        doc_type: str | None = None,
        path_prefix: str | None = None,
        limit: int = 3,
    ) -> list[dict[str, Any]]:
        """First chunks of the filtered documents, in document order."""
        with pooled_connection(self._pool) as connection:
            cursor = connection.execute(
                sql.CHUNKS_OPENING_FOR_FILTER,
                {
                    "profile_key": profile_key,
                    "phase": phase,
                    "topic": topic,
                    "doc_type": doc_type,
                    "path_prefix": path_prefix,
                    "limit": limit,
                },
            )
            return [_row_to_dict(cursor, row) for row in cursor.fetchall()]

    def delete_stale(self, doc_id: str, keep_chunk_ids: Sequence[str]) -> int:
        with pooled_connection(self._pool) as connection:
            cursor = connection.execute(
                sql.CHUNK_DELETE_STALE,
                {"doc_id": doc_id, "keep": list(keep_chunk_ids)},
            )
            connection.commit()
            return cursor.rowcount or 0

    def resolve(self, chunk_ids: Sequence[str], preserve_order: bool = True) -> list[dict[str, Any]]:
        ids = list(chunk_ids)
        if not ids:
            return []
        with pooled_connection(self._pool) as connection:
            if preserve_order:
                cursor = connection.execute(
                    sql.CHUNK_RESOLVE, {"ids": ids}
                )
            else:
                cursor = connection.execute(
                    sql.CHUNKS_BY_IDS, {"ids": ids}
                )
            return [_row_to_dict(cursor, row) for row in cursor.fetchall()]

    def count(self) -> int:
        with pooled_connection(self._pool) as connection:
            cursor = connection.execute(sql.CHUNK_COUNT)
            row = cursor.fetchone()
            return int(row[0]) if row else 0

    def by_profile(self, profile_key: str) -> list[dict[str, Any]]:
        with pooled_connection(self._pool) as connection:
            cursor = connection.execute(
                "SELECT * FROM chunks WHERE profile_key = %(profile_key)s ORDER BY doc_id, ordinal",
                {"profile_key": profile_key},
            )
            return [_row_to_dict(cursor, row) for row in cursor.fetchall()]


# ---------------------------------------------------------------------------
# Index state
# ---------------------------------------------------------------------------

class IndexStateRepository:
    def __init__(self, pool: Any) -> None:
        self._pool = pool

    def row(self) -> dict[str, Any] | None:
        with pooled_connection(self._pool) as connection:
            cursor = connection.execute(sql.INDEX_STATE_ROW)
            row = cursor.fetchone()
            return _row_to_dict(cursor, row) if row else None

    def upsert(
        self,
        *,
        profile_key: str,
        embedding_model: str,
        embedding_dimensions: int,
        chunker_version: str,
        status: str,
        built_at: datetime | None,
        source_commit: str | None,
        document_count: int,
        chunk_count: int,
    ) -> None:
        with pooled_connection(self._pool) as connection:
            connection.execute(
                sql.INDEX_STATE_UPSERT,
                {
                    "profile_key": profile_key,
                    "embedding_model": embedding_model,
                    "embedding_dimensions": embedding_dimensions,
                    "chunker_version": chunker_version,
                    "status": status,
                    "built_at": built_at,
                    "source_commit": source_commit,
                    "document_count": document_count,
                    "chunk_count": chunk_count,
                },
            )
            connection.commit()


# ---------------------------------------------------------------------------
# Ingest runs
# ---------------------------------------------------------------------------

class IngestRunRepository:
    def __init__(self, pool: Any) -> None:
        self._pool = pool

    def insert(self, run: Mapping[str, Any]) -> str:
        with pooled_connection(self._pool) as connection:
            cursor = connection.execute(sql.INGEST_RUN_INSERT, dict(run))
            row = cursor.fetchone()
            connection.commit()
            return str(row[0]) if row else str(run.get("run_id"))

    def update(self, run_id: str, **fields: Any) -> None:
        fields = dict(fields)
        fields["run_id"] = run_id
        with pooled_connection(self._pool) as connection:
            connection.execute(sql.INGEST_RUN_UPDATE, fields)
            connection.commit()

    def by_id(self, run_id: str) -> dict[str, Any] | None:
        with pooled_connection(self._pool) as connection:
            cursor = connection.execute(sql.INGEST_RUN_BY_ID, {"run_id": run_id})
            row = cursor.fetchone()
            return _row_to_dict(cursor, row) if row else None


# ---------------------------------------------------------------------------
# Query logs
# ---------------------------------------------------------------------------

class QueryLogRepository:
    def __init__(self, pool: Any) -> None:
        self._pool = pool

    def insert(self, entry: Mapping[str, Any]) -> int:
        with pooled_connection(self._pool) as connection:
            cursor = connection.execute(sql.QUERY_LOG_INSERT, dict(entry))
            row = cursor.fetchone()
            connection.commit()
            return int(row[0]) if row else 0


# ---------------------------------------------------------------------------
# Idempotency keys
# ---------------------------------------------------------------------------

class IdempotencyRepository:
    def __init__(self, pool: Any) -> None:
        self._pool = pool

    def lookup(self, key: str) -> dict[str, Any] | None:
        with pooled_connection(self._pool) as connection:
            cursor = connection.execute(sql.IDEMPOTENCY_LOOKUP, {"key": key})
            row = cursor.fetchone()
            return _row_to_dict(cursor, row) if row else None

    def insert(self, entry: Mapping[str, Any]) -> None:
        with pooled_connection(self._pool) as connection:
            connection.execute(sql.IDEMPOTENCY_INSERT, dict(entry))
            connection.commit()

    def expire(self) -> int:
        with pooled_connection(self._pool) as connection:
            cursor = connection.execute(sql.IDEMPOTENCY_EXPIRE)
            connection.commit()
            return cursor.rowcount or 0


__all__ = [
    "DocumentRepository",
    "ChunkRepository",
    "IndexStateRepository",
    "IngestRunRepository",
    "QueryLogRepository",
    "IdempotencyRepository",
]
