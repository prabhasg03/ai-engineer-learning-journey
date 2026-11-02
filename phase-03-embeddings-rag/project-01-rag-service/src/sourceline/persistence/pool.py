"""PostgreSQL connection-pool lifecycle.

One process, one pool. The pool is opened lazily so ``/v1/health`` can answer even when the database
is down; readiness is the surface that reports the dependency failure.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager

from psycopg_pool import ConnectionPool

from sourceline.config import Settings

LOGGER = logging.getLogger(__name__)


def create_pool(settings: Settings, *, open_pool: bool = False) -> ConnectionPool:
    """Create the process pool without opening network connections unless asked."""
    pool = ConnectionPool(
        conninfo=settings.DATABASE_URL,
        min_size=settings.DB_POOL_MIN,
        max_size=settings.DB_POOL_MAX,
        open=False,
        kwargs={"autocommit": True},
        name="sourceline",
    )
    if open_pool:
        pool.open(wait=False)
    return pool


def open_pool(pool: ConnectionPool, *, wait: bool = False) -> None:
    """Open a pool. ``wait=False`` keeps startup independent of database availability."""
    if pool.closed:
        pool.open(wait=wait)


def close_pool(pool: ConnectionPool | None) -> None:
    if pool is not None and not pool.closed:
        pool.close()


@contextmanager
def pooled_connection(pool: ConnectionPool) -> Iterator[object]:
    """Yield a pooled connection and return it even when the caller raises."""
    with pool.connection() as connection:
        yield connection
