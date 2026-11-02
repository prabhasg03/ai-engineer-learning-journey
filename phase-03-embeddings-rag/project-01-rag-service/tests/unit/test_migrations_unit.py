from __future__ import annotations

from pathlib import Path

import pytest

from sourceline.errors import PersistenceError
from sourceline.persistence.migrations import (
    checksum_for_text,
    discover_migrations,
)


def test_repository_migrations_are_discovered_in_order():
    migrations = discover_migrations()
    assert [migration.version for migration in migrations] == [
        "001_init",
        "002_indexes",
        "003_seed_index_state",
    ]
    assert all(len(migration.checksum) == 64 for migration in migrations)


def test_checksum_ignores_line_ending_style():
    lf = "CREATE TABLE t (id int);\n"
    crlf = "CREATE TABLE t (id int);\r\n"
    assert checksum_for_text(lf) == checksum_for_text(crlf)


def test_invalid_migration_filename_is_rejected(tmp_path: Path):
    (tmp_path / "one.sql").write_text("SELECT 1;", encoding="utf-8")
    with pytest.raises(PersistenceError):
        discover_migrations(tmp_path)


def test_missing_migration_directory_is_rejected(tmp_path: Path):
    with pytest.raises(PersistenceError):
        discover_migrations(tmp_path / "missing")


def test_empty_migration_directory_is_rejected(tmp_path: Path):
    with pytest.raises(PersistenceError):
        discover_migrations(tmp_path)
