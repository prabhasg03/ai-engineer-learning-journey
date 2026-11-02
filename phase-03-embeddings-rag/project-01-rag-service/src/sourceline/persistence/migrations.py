"""Checksummed, forward-only migration runner.

Contract (docs/data-model.md §2.1):

* each ``db/migrations/*.sql`` file is applied in lexical order;
* the SHA-256 of the file is stored in ``schema_migrations``;
* re-applying is a no-op;
* an already-applied file whose checksum changed fails closed;
* a PostgreSQL advisory lock prevents two containers migrating concurrently.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from sourceline.errors import MigrationChecksumError, PersistenceError

LOGGER = logging.getLogger(__name__)

DEFAULT_MIGRATIONS_DIR = Path(__file__).resolve().parents[3] / "db" / "migrations"
MIGRATION_FILENAME = re.compile(r"^(?P<version>[0-9]{3}_[a-z0-9_]+)\.sql$")

LEDGER_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version     text PRIMARY KEY,
    checksum    text NOT NULL,
    applied_at  timestamptz NOT NULL DEFAULT now()
)
"""


class CursorLike(Protocol):
    def fetchone(self) -> Any: ...

    def fetchall(self) -> list[Any]: ...


class ConnectionLike(Protocol):
    # Deliberately permissive: psycopg's overloads accept str/bytes/SQL/Composed and a wider params
    # union. The runner only uses the common subset (one query, optional params).
    def execute(self, query: Any, params: Any = None) -> CursorLike: ...

    def commit(self) -> None: ...

    def rollback(self) -> None: ...


@dataclass(frozen=True, slots=True)
class Migration:
    version: str
    path: Path
    sql: str
    checksum: str


@dataclass(frozen=True, slots=True)
class MigrationReport:
    applied: tuple[str, ...]
    skipped: tuple[str, ...]
    pending: tuple[str, ...]
    current: str | None
    dry_run: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "applied": list(self.applied),
            "skipped": list(self.skipped),
            "pending": list(self.pending),
            "current": self.current,
            "dry_run": self.dry_run,
        }


def _normalized_sql(path: Path) -> str:
    """Read a migration as UTF-8 with LF endings, independent of checkout platform."""
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise PersistenceError(
            f"Migration {path.name} is not valid UTF-8: {exc}"
        ) from exc
    return text.replace("\r\n", "\n").replace("\r", "\n")


def checksum_for_text(sql: str) -> str:
    normalized = sql.replace("\r\n", "\n").replace("\r", "\n")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def discover_migrations(migrations_dir: str | Path | None = None) -> list[Migration]:
    """Return migrations in deterministic lexical order."""
    directory = (
        Path(migrations_dir) if migrations_dir is not None else DEFAULT_MIGRATIONS_DIR
    )
    if not directory.is_dir():
        raise PersistenceError(f"Migration directory does not exist: {directory}")

    migrations: list[Migration] = []
    seen: set[str] = set()
    for path in sorted(directory.glob("*.sql"), key=lambda item: item.name):
        match = MIGRATION_FILENAME.match(path.name)
        if not match:
            raise PersistenceError(
                f"Invalid migration filename {path.name!r}; expected NNN_lower_snake.sql"
            )
        version = match.group("version")
        if version in seen:
            raise PersistenceError(f"Duplicate migration version: {version}")
        seen.add(version)
        sql = _normalized_sql(path)
        migrations.append(
            Migration(
                version=version,
                path=path,
                sql=sql,
                checksum=checksum_for_text(sql),
            )
        )

    if not migrations:
        raise PersistenceError(f"No .sql migrations found in {directory}")
    return migrations


def applied_versions(connection: ConnectionLike) -> dict[str, str]:
    """Return ``version -> checksum`` from the ledger (empty when the table is absent)."""
    cursor = connection.execute(
        """
        SELECT version, checksum
        FROM schema_migrations
        ORDER BY version
        """
    )
    return {str(row[0]): str(row[1]) for row in cursor.fetchall()}


def current_version(connection: ConnectionLike) -> str | None:
    versions = sorted(applied_versions(connection))
    return versions[-1] if versions else None


def _verify_known_migrations(
    migrations: Iterable[Migration], applied: dict[str, str]
) -> None:
    local = {migration.version: migration.checksum for migration in migrations}
    for version, checksum in applied.items():
        if version not in local:
            raise MigrationChecksumError(
                f"Database has applied migration {version!r}, but it is missing locally. "
                "Refusing to run with a divergent schema."
            )
        if local[version] != checksum:
            raise MigrationChecksumError(
                f"Checksum mismatch for migration {version!r}: database has {checksum}, "
                f"local file has {local[version]}. Restore the original file or add a new "
                "forward migration; do not edit an applied migration."
            )


def apply_migrations(
    connection: ConnectionLike,
    migrations_dir: str | Path | None = None,
    *,
    dry_run: bool = False,
    lock_key: str = "sourceline:migrate",
) -> MigrationReport:
    """Apply pending migrations on an already-open connection.

    The caller owns the connection. The function takes a session-scoped advisory lock, so the same
    connection must remain open for the duration of the call.
    """
    migrations = discover_migrations(migrations_dir)
    connection.execute(LEDGER_SQL)
    connection.commit()

    connection.execute("SELECT pg_advisory_lock(hashtext(%s))", (lock_key,))
    try:
        applied = applied_versions(connection)
        _verify_known_migrations(migrations, applied)

        pending = [m for m in migrations if m.version not in applied]
        skipped = [m.version for m in migrations if m.version in applied]

        if dry_run:
            return MigrationReport(
                applied=(),
                skipped=tuple(skipped),
                pending=tuple(m.version for m in pending),
                current=skipped[-1] if skipped else None,
                dry_run=True,
            )

        completed: list[str] = []
        for migration in pending:
            LOGGER.info("Applying migration %s", migration.version)
            try:
                connection.execute(migration.sql)
                connection.execute(
                    "INSERT INTO schema_migrations (version, checksum) VALUES (%s, %s)",
                    (migration.version, migration.checksum),
                )
                connection.commit()
            except Exception:
                connection.rollback()
                LOGGER.exception("Migration %s failed", migration.version)
                raise
            completed.append(migration.version)

        all_applied = list(applied) + completed
        return MigrationReport(
            applied=tuple(completed),
            skipped=tuple(skipped),
            pending=(),
            current=sorted(all_applied)[-1] if all_applied else None,
            dry_run=False,
        )
    finally:
        connection.execute("SELECT pg_advisory_unlock(hashtext(%s))", (lock_key,))
        connection.commit()
