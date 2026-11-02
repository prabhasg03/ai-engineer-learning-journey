"""Shared fixtures.

Unit and contract tests are offline. Integration tests that need PostgreSQL skip with a clear
message when ``SOURCELINE_TEST_DATABASE_URL`` (or ``SOURCELINE_DATABASE_URL``) is absent.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from sourceline.api.app import create_app
from sourceline.config import Settings


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        ENV="test",
        DATABASE_URL="postgresql://sourceline:sourceline@127.0.0.1:5432/sourceline_test",
        ADMIN_TOKEN="test-admin-token",
        OPENAI_API_KEY="",
        DB_POOL_MIN=1,
        DB_POOL_MAX=2,
    )


@pytest.fixture
def api_client(settings: Settings) -> Iterator[TestClient]:
    app = create_app(settings, pool=None)
    with TestClient(app) as client:
        yield client
