"""Contract tests for upload access control (offline; no database required).

The TestClient is used *without* its context manager so the app lifespan does not try to
open a database pool. Every route here needs only settings, so the auth checks and the
``database_unavailable`` branches are covered without PostgreSQL.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from sourceline.api.app import create_app
from sourceline.config import Settings


def _client(settings: Settings, **updates) -> TestClient:
    return TestClient(create_app(settings.model_copy(update=updates), pool=None))


def test_hosted_upload_requires_bearer_token(settings: Settings) -> None:
    response = _client(settings, ENV="hosted").post(
        "/v1/uploads",
        files={"file": ("notes.pdf", b"%PDF-1.4", "application/pdf")},
    )
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthorized"


def test_hosted_upload_rejects_wrong_token(settings: Settings) -> None:
    response = _client(settings, ENV="hosted").post(
        "/v1/uploads",
        files={"file": ("notes.pdf", b"%PDF-1.4", "application/pdf")},
        headers={"Authorization": "Bearer wrong-token"},
    )
    assert response.status_code == 401


def test_hosted_upload_with_token_needs_database(settings: Settings) -> None:
    response = _client(settings, ENV="hosted").post(
        "/v1/uploads",
        files={"file": ("notes.pdf", b"%PDF-1.4", "application/pdf")},
        headers={"Authorization": "Bearer test-admin-token"},
    )
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "index_not_ready"


def test_local_upload_is_open_but_needs_database(settings: Settings) -> None:
    response = _client(settings, ENV="local").post(
        "/v1/uploads",
        files={"file": ("notes.pdf", b"%PDF-1.4", "application/pdf")},
    )
    assert response.status_code == 503


def test_upload_list_needs_database(settings: Settings) -> None:
    response = _client(settings).get("/v1/uploads")
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "index_not_ready"


def test_upload_delete_requires_token_in_hosted_mode(settings: Settings) -> None:
    response = _client(settings, ENV="hosted").delete(
        "/v1/uploads/uploads/abc-report.pdf"
    )
    assert response.status_code == 401
