from __future__ import annotations

import re

from fastapi.testclient import TestClient

REQUEST_ID = re.compile(r"^req_[a-f0-9]{32}$")


def test_health_is_dependency_free(api_client: TestClient):
    response = api_client.get("/v1/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["service"] == "sourceline"
    assert body["version"] == "1.0.0"
    assert body["uptime_seconds"] >= 0
    assert set(body) == {"status", "service", "version", "uptime_seconds"}


def test_ready_without_database_returns_machine_reason(api_client: TestClient):
    response = api_client.get("/v1/ready")
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "not_ready"
    assert body["reason"] == "database_unavailable"
    assert body["checks"]["database"]["status"] == "fail"
    assert body["checks"]["providers"]["embedding"]["model"] == "text-embedding-3-small"
    assert response.headers["Retry-After"] == "5"


def test_valid_request_id_is_echoed(api_client: TestClient):
    request_id = "req_" + "a" * 32
    response = api_client.get("/v1/health", headers={"X-Request-ID": request_id})
    assert response.headers["X-Request-ID"] == request_id


def test_invalid_request_id_is_replaced(api_client: TestClient):
    response = api_client.get(
        "/v1/health", headers={"X-Request-ID": "not-a-request-id"}
    )
    assert response.headers["X-Request-ID"] != "not-a-request-id"
    assert REQUEST_ID.fullmatch(response.headers["X-Request-ID"])


def test_request_id_is_generated_when_absent(api_client: TestClient):
    response = api_client.get("/v1/health")
    assert REQUEST_ID.fullmatch(response.headers["X-Request-ID"])


def test_unknown_route_uses_error_envelope(api_client: TestClient):
    response = api_client.get("/v1/does-not-exist")
    assert response.status_code == 404
    body = response.json()["error"]
    assert body["code"] == "not_found"
    assert body["retryable"] is False
    assert REQUEST_ID.fullmatch(body["request_id"])
    assert response.headers["X-Request-ID"] == body["request_id"]


def test_openapi_exposes_health_and_ready(api_client: TestClient):
    response = api_client.get("/openapi.json")
    assert response.status_code == 200
    paths = response.json()["paths"]
    assert "/v1/health" in paths
    assert "/v1/ready" in paths
