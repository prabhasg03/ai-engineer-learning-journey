from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import psycopg
import pytest

from sourceline.errors import MigrationChecksumError
from sourceline.persistence.migrations import (
    DEFAULT_MIGRATIONS_DIR,
    apply_migrations,
)

pytestmark = [pytest.mark.integration]

DATABASE_URL = os.environ.get("SOURCELINE_TEST_DATABASE_URL") or os.environ.get(
    "SOURCELINE_DATABASE_URL"
)


def _replace_database(url: str, name: str) -> str:
    parts = urlsplit(url)
    return urlunsplit(parts._replace(path=f"/{name}"))


@pytest.fixture(scope="module")
def admin_url() -> str:
    if not DATABASE_URL:
        pytest.skip(
            "Set SOURCELINE_TEST_DATABASE_URL to a PostgreSQL URL with pgvector to run "
            "migration integration tests."
        )
    return DATABASE_URL


@pytest.fixture
def temp_database(admin_url: str):
    name = f"sourceline_test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(admin_url, autocommit=True) as connection:
        connection.execute(f'CREATE DATABASE "{name}"')
    url = _replace_database(admin_url, name)
    try:
        yield url
    finally:
        with psycopg.connect(admin_url, autocommit=True) as connection:
            connection.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


def test_fresh_apply_reapply_and_schema(temp_database: str):
    with psycopg.connect(temp_database, autocommit=True) as connection:
        first = apply_migrations(connection)
        assert first.applied == ("001_init", "002_indexes", "003_seed_index_state")
        assert first.skipped == ()
        assert first.current == "003_seed_index_state"

        second = apply_migrations(connection)
        assert second.applied == ()
        assert second.skipped == ("001_init", "002_indexes", "003_seed_index_state")
        assert second.current == "003_seed_index_state"

        count = connection.execute("SELECT count(*) FROM index_state").fetchone()
        assert count is not None and count[0] == 1

        extension = connection.execute(
            "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
        ).fetchone()
        assert extension is not None

        indexes = {
            row[0]
            for row in connection.execute(
                "SELECT indexname FROM pg_indexes WHERE tablename = 'chunks'"
            ).fetchall()
        }
        assert "chunks_embedding_hnsw" in indexes
        assert "chunks_content_fts" in indexes


def test_dry_run_reports_pending_without_applying(temp_database: str):
    with psycopg.connect(temp_database, autocommit=True) as connection:
        report = apply_migrations(connection, dry_run=True)
        assert report.applied == ()
        assert report.pending == ("001_init", "002_indexes", "003_seed_index_state")
        assert report.current is None
        rows = connection.execute("SELECT count(*) FROM schema_migrations").fetchone()
        assert rows is not None and rows[0] == 0


def test_checksum_mismatch_fails_closed(temp_database: str, tmp_path: Path):
    migrations = tmp_path / "migrations"
    shutil.copytree(DEFAULT_MIGRATIONS_DIR, migrations)
    with psycopg.connect(temp_database, autocommit=True) as connection:
        apply_migrations(connection, migrations)
        target = migrations / "001_init.sql"
        target.write_text(
            target.read_text(encoding="utf-8") + "\n-- edited\n", encoding="utf-8"
        )
        with pytest.raises(MigrationChecksumError):
            apply_migrations(connection, migrations)


def test_missing_local_migration_fails_closed(temp_database: str, tmp_path: Path):
    migrations = tmp_path / "migrations"
    shutil.copytree(DEFAULT_MIGRATIONS_DIR, migrations)
    with psycopg.connect(temp_database, autocommit=True) as connection:
        apply_migrations(connection, migrations)
        (migrations / "003_seed_index_state.sql").unlink()
        with pytest.raises(MigrationChecksumError):
            apply_migrations(connection, migrations)


def test_advisory_lock_key_is_shared(temp_database: str):
    with psycopg.connect(temp_database, autocommit=True) as first:
        with psycopg.connect(temp_database, autocommit=True) as second:
            locked = first.execute(
                "SELECT pg_try_advisory_lock(hashtext('sourceline:migrate'))"
            ).fetchone()
            assert locked is not None and locked[0] is True
            blocked = second.execute(
                "SELECT pg_try_advisory_lock(hashtext('sourceline:migrate'))"
            ).fetchone()
            assert blocked is not None and blocked[0] is False
            first.execute("SELECT pg_advisory_unlock(hashtext('sourceline:migrate'))")
