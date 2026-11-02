"""Shared fixtures.

Unit and contract tests are offline. Integration tests that need PostgreSQL skip with a clear
message when ``SOURCELINE_TEST_DATABASE_URL`` (or ``SOURCELINE_DATABASE_URL``) is absent.
"""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from sourceline.api.app import create_app
from sourceline.config import Settings
from sourceline.domain.chunking import ChunkingConfig
from sourceline.domain.corpus import discover_documents

TESTS_DIR = Path(__file__).resolve().parent
FIXTURE_CORPUS = TESTS_DIR / "fixtures" / "corpus"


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


@pytest.fixture
def corpus_root(tmp_path: Path) -> Path:
    destination = tmp_path / "corpus"
    shutil.copytree(FIXTURE_CORPUS, destination)
    return destination


@pytest.fixture
def fixture_documents(corpus_root: Path):
    return discover_documents(corpus_root, source_commit="testcommit")


@pytest.fixture
def small_chunk_config() -> ChunkingConfig:
    return ChunkingConfig(
        target_chars=220,
        overlap_chars=40,
        max_chars=320,
        min_chars=80,
    )
