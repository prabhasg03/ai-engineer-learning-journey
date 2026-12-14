"""FastAPI application factory.

One process, one pool, no dependency-injection framework. The factory accepts an explicit pool for
tests; production creates and owns one pool from settings.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from psycopg_pool import ConnectionPool

from sourceline import __version__
from sourceline.api.errors import install_exception_handlers
from sourceline.api.middleware import RequestIDMiddleware
from sourceline.api.routes_admin import router as admin_router
from sourceline.api.routes_documents import router as documents_router
from sourceline.api.routes_health import router as health_router
from sourceline.api.routes_query import router as query_router
from sourceline.api.routes_uploads import router as uploads_router
from sourceline.config import Settings, get_settings
from sourceline.observability.logging import configure_logging
from sourceline.persistence.pool import close_pool, create_pool

PROJECT_ROOT = Path(__file__).resolve().parents[3]
STATIC_DIR = PROJECT_ROOT / "static"


def create_app(
    settings: Settings | None = None,
    *,
    pool: ConnectionPool | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.LOG_LEVEL, settings.LOG_FORMAT)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.settings = settings
        app.state.started_at = time.monotonic()
        owns_pool = False
        if pool is not None:
            app.state.pool = pool
        elif not settings.is_test:
            app.state.pool = create_pool(settings, open_pool=True)
            owns_pool = True
        else:
            app.state.pool = None
        try:
            yield
        finally:
            if owns_pool:
                close_pool(app.state.pool)

    app = FastAPI(
        title="Sourceline",
        description="Grounded answers with verifiable citations over a technical corpus.",
        version=__version__,
        docs_url="/docs",
        redoc_url=None,
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )
    # Set eagerly so routes can read state in tests that do not enter the lifespan context.
    app.state.settings = settings
    app.state.pool = pool
    app.state.started_at = time.monotonic()

    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.cors_origins),
            allow_credentials=False,
            allow_methods=["GET", "POST", "DELETE"],
            allow_headers=[
                "Authorization",
                "Content-Type",
                "Idempotency-Key",
                "X-Request-ID",
            ],
        )
    # Added last so it is the outermost middleware and stamps every response.
    app.add_middleware(RequestIDMiddleware)

    install_exception_handlers(app)
    app.include_router(health_router)
    app.include_router(query_router)
    app.include_router(documents_router)
    app.include_router(uploads_router)
    app.include_router(admin_router)

    if STATIC_DIR.joinpath("index.html").is_file():
        app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")

    return app
