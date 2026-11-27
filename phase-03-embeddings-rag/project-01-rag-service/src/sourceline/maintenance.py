"""Maintenance CLI: retention, idempotency expiry, invariant checks.

Safe to run repeatedly; not on the request path. Reference: docs/data-model.md §6.4.
"""

from __future__ import annotations

import argparse
import sys
from datetime import timedelta

from sourceline.config import load_config
from sourceline.persistence.pool import create_pool
from sourceline.persistence.repositories import IdempotencyRepository


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m sourceline.maintenance",
        description="Run Sourceline maintenance tasks.",
    )
    parser.add_argument(
        "--retain-query-logs-days",
        type=int,
        default=30,
        help="Retention window for query_logs (days).",
    )
    parser.add_argument(
        "--retain-ingest-runs-days",
        type=int,
        default=90,
        help="Retention window for ingest_runs (days).",
    )
    parser.add_argument(
        "--expire-idempotency",
        action="store_true",
        default=True,
        help="Delete expired idempotency keys.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        settings = load_config()
        pool = create_pool(settings, open_pool=False)

        from sourceline.persistence import sql
        from sourceline.persistence.pool import pooled_connection

        with pooled_connection(pool) as connection:
            connection.execute(
                sql.RETENTION_QUERY_LOGS,
                {"interval": f"{args.retain_query_logs_days} days"},
            )
            connection.execute(
                sql.RETENTION_INGEST_RUNS,
                {"interval": f"{args.retain_ingest_runs_days} days"},
            )
            connection.commit()

        if args.expire_idempotency:
            repo = IdempotencyRepository(pool)
            expired = repo.expire()
            print(f"expired idempotency keys: {expired}")

        print("maintenance complete")
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"maintenance failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
