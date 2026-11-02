"""CLI: ``python -m sourceline.migrate``.

Applies the forward-only SQL migrations to ``SOURCELINE_DATABASE_URL``. The command is safe to run
from Docker Compose (``docker compose run --rm api python -m sourceline.migrate``) and from a local
Python environment.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import psycopg
from psycopg_pool import ConnectionPool

from sourceline.config import load_config
from sourceline.errors import SourcelineError
from sourceline.persistence.migrations import (
    DEFAULT_MIGRATIONS_DIR,
    apply_migrations,
    discover_migrations,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m sourceline.migrate",
        description="Apply Sourceline database migrations.",
    )
    parser.add_argument(
        "--database-url",
        default=None,
        help="Override SOURCELINE_DATABASE_URL for this invocation.",
    )
    parser.add_argument(
        "--migrations-dir",
        default=None,
        help=f"Directory containing NNN_*.sql files (default: {DEFAULT_MIGRATIONS_DIR}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report pending migrations without applying them.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the machine-readable report (default when run non-interactively).",
    )
    return parser


def _safe_error(exc: BaseException) -> str:
    """Never echo a connection string that may contain a password."""
    if isinstance(exc, psycopg.OperationalError):
        return "database connection failed; check SOURCELINE_DATABASE_URL and that PostgreSQL is up"
    return str(exc)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        settings = load_config()
        database_url = args.database_url or settings.DATABASE_URL
        migrations_dir = (
            Path(args.migrations_dir) if args.migrations_dir else DEFAULT_MIGRATIONS_DIR
        )

        # Fail before opening a connection if the migration tree itself is invalid.
        discover_migrations(migrations_dir)

        pool = ConnectionPool(
            conninfo=database_url,
            min_size=1,
            max_size=1,
            open=False,
            kwargs={"autocommit": True},
            name="sourceline-migrate",
        )
        try:
            pool.open(wait=True, timeout=15)
            with pool.connection() as connection:
                report = apply_migrations(
                    connection, migrations_dir, dry_run=args.dry_run
                )
        finally:
            pool.close()

        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
        return 0
    except (SourcelineError, psycopg.Error) as exc:
        print(f"migration failed: {_safe_error(exc)}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("migration interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
