"""Liveness, readiness, and aggregate stats routes.

Health is dependency-free. Readiness is deliberately conservative: a missing or unbuilt index returns
`503` with a machine-readable reason until ingestion has produced a verified `ready` row.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from sourceline import __version__
from sourceline.config import Settings
from sourceline.persistence.migrations import discover_migrations

router = APIRouter(tags=["health"])


def _iso(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        moment = value if value.tzinfo is not None else value.replace(tzinfo=UTC)
        rendered: str = moment.astimezone(UTC).isoformat()
        return rendered.replace("+00:00", "Z")
    return str(value)


def _expected_migration() -> str | None:
    try:
        migrations = discover_migrations()
    except Exception:
        return None
    return migrations[-1].version if migrations else None


def _provider_checks(settings: Settings) -> dict[str, Any]:
    configured = (
        settings.use_local_providers
        or bool(settings.OPENAI_API_KEY)
        or settings.is_test
    )
    return {
        "embedding": {
            "configured": configured,
            "model": settings.effective_embedding_model,
        },
        "chat": {
            "configured": configured,
            "model": settings.effective_chat_model,
        },
        "mode": settings.provider_label,
    }


def _empty_index_check() -> dict[str, Any]:
    return {
        "status": "empty",
        "profile": None,
        "document_count": 0,
        "chunk_count": 0,
        "built_at": None,
        "age_seconds": 0,
        "stale": False,
        "source_commit": None,
    }


def probe_readiness(
    pool: Any,
    settings: Settings,
) -> tuple[int, dict[str, Any], dict[str, str]]:
    """Return ``(status_code, body, headers)`` for ``GET /v1/ready``."""
    checks: dict[str, Any] = {
        "database": {"status": "fail", "latency_ms": 0},
        "pgvector": {"status": "fail", "version": None},
        "migrations": {"status": "fail", "current": None},
        "index": _empty_index_check(),
        "providers": _provider_checks(settings),
    }

    if pool is None:
        return (
            503,
            {
                "status": "not_ready",
                "reason": "database_unavailable",
                "checks": checks,
            },
            {"Retry-After": "5"},
        )

    started = time.perf_counter()
    try:
        with pool.connection(timeout=3.0) as connection:
            connection.execute("SELECT 1")
            checks["database"] = {
                "status": "ok",
                "latency_ms": max(0, round((time.perf_counter() - started) * 1000)),
            }

            vector_row = connection.execute(
                "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
            ).fetchone()
            vector_version = str(vector_row[0]) if vector_row else None
            checks["pgvector"] = {
                "status": "ok" if vector_version else "fail",
                "version": vector_version,
            }

            try:
                migration_row = connection.execute(
                    "SELECT version FROM schema_migrations ORDER BY version DESC LIMIT 1"
                ).fetchone()
                current_migration = str(migration_row[0]) if migration_row else None
            except Exception:
                current_migration = None
            expected_migration = _expected_migration()
            migrations_ok = (
                current_migration is not None
                and expected_migration is not None
                and current_migration == expected_migration
            )
            checks["migrations"] = {
                "status": "ok" if migrations_ok else "fail",
                "current": current_migration,
            }

            try:
                row = connection.execute(
                    """
                    SELECT profile_key, embedding_model, embedding_dimensions,
                           chunker_version, status, built_at, source_commit,
                           document_count, chunk_count
                    FROM index_state
                    WHERE singleton = true
                    """
                ).fetchone()
            except Exception:
                row = None

            if row is None:
                index_check = _empty_index_check()
            else:
                (
                    profile_key,
                    _embedding_model,
                    _embedding_dimensions,
                    _chunker_version,
                    index_status,
                    built_at,
                    source_commit,
                    document_count,
                    chunk_count,
                ) = row
                age_seconds = 0
                stale = False
                if built_at is not None:
                    moment = built_at
                    if isinstance(moment, datetime) and moment.tzinfo is None:
                        moment = moment.replace(tzinfo=UTC)
                    if isinstance(moment, datetime):
                        age_seconds = max(
                            0, int((datetime.now(UTC) - moment).total_seconds())
                        )
                    if settings.MAX_INDEX_AGE_SECONDS is not None:
                        stale = age_seconds > settings.MAX_INDEX_AGE_SECONDS
                if settings.EXPECTED_COMMIT and source_commit:
                    stale = stale or source_commit != settings.EXPECTED_COMMIT
                index_check = {
                    "status": "ok"
                    if index_status == "ready"
                    else ("building" if index_status == "building" else "failed"),
                    "profile": str(profile_key),
                    "document_count": int(document_count),
                    "chunk_count": int(chunk_count),
                    "built_at": _iso(built_at),
                    "age_seconds": age_seconds,
                    "stale": stale,
                    "source_commit": str(source_commit) if source_commit else None,
                }
                if str(profile_key) != settings.PROFILE_KEY:
                    index_check["status"] = "mismatch"
            checks["index"] = index_check
    except Exception:
        checks["database"] = {
            "status": "fail",
            "latency_ms": max(0, round((time.perf_counter() - started) * 1000)),
        }
        return (
            503,
            {
                "status": "not_ready",
                "reason": "database_unavailable",
                "checks": checks,
            },
            {"Retry-After": "5"},
        )

    index_status = checks["index"]["status"]
    blocking_reason: str | None = None
    if checks["pgvector"]["status"] != "ok":
        blocking_reason = "pgvector_missing"
    elif checks["migrations"]["status"] != "ok":
        blocking_reason = "migrations_missing"
    elif index_status == "mismatch":
        blocking_reason = "index_profile_mismatch"
    elif index_status != "ok":
        blocking_reason = "index_not_ready"

    if blocking_reason is not None:
        headers = (
            {} if blocking_reason == "index_profile_mismatch" else {"Retry-After": "5"}
        )
        return (
            503,
            {
                "status": "not_ready",
                "reason": blocking_reason,
                "checks": checks,
            },
            headers,
        )

    providers = checks["providers"]
    degraded = bool(checks["index"]["stale"]) or not (
        providers["embedding"]["configured"] and providers["chat"]["configured"]
    )
    return (
        200,
        {
            "status": "degraded" if degraded else "ready",
            "reason": "stale_index" if checks["index"]["stale"] else None,
            "checks": checks,
        },
        {},
    )


@router.get("/v1/health")
def health(request: Request) -> dict[str, Any]:
    started_at = getattr(request.app.state, "started_at", None)
    uptime_seconds = (
        0 if started_at is None else max(0, int(time.monotonic() - started_at))
    )
    return {
        "status": "ok",
        "service": "sourceline",
        "version": __version__,
        "uptime_seconds": uptime_seconds,
    }


@router.get("/v1/ready")
def ready(request: Request) -> JSONResponse:
    settings: Settings = request.app.state.settings
    pool = getattr(request.app.state, "pool", None)
    status_code, body, headers = probe_readiness(pool, settings)
    response = JSONResponse(status_code=status_code, content=body, headers=headers)
    response.headers["X-Request-ID"] = getattr(
        request.state, "request_id", "req_" + "0" * 32
    )
    return response


@router.get("/v1/stats")
def stats(request: Request) -> JSONResponse:
    """Small public summary used by the demo UI."""
    settings: Settings = request.app.state.settings
    pool = getattr(request.app.state, "pool", None)
    if pool is None:
        return JSONResponse(
            status_code=503,
            content={"error": {"code": "database_unavailable"}},
        )
    try:
        with pool.connection(timeout=3.0) as connection:
            document_row = connection.execute(
                "SELECT count(*) FROM documents"
            ).fetchone()
            chunk_row = connection.execute("SELECT count(*) FROM chunks").fetchone()
            index_row = connection.execute(
                "SELECT profile_key, status, built_at, source_commit "
                "FROM index_state WHERE singleton = true"
            ).fetchone()
    except Exception:
        return JSONResponse(
            status_code=503,
            content={"error": {"code": "database_unavailable"}},
        )
    return JSONResponse(
        status_code=200,
        content={
            "document_count": int(document_row[0]) if document_row else 0,
            "chunk_count": int(chunk_row[0]) if chunk_row else 0,
            "index": {
                "profile": str(index_row[0]) if index_row else None,
                "status": str(index_row[1]) if index_row else None,
                "built_at": _iso(index_row[2]) if index_row else None,
                "source_commit": str(index_row[3]) if index_row and index_row[3] else None,
            },
            "providers": _provider_checks(settings),
        },
    )
