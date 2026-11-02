"""Request-scoped dependencies for the API layer."""

from __future__ import annotations

from typing import Any

from fastapi import Request

from sourceline.api.middleware import new_request_id
from sourceline.config import Settings


def get_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def get_pool(request: Request) -> Any:
    return getattr(request.app.state, "pool", None)


def get_request_id(request: Request) -> str:
    value = getattr(request.state, "request_id", None)
    return value if isinstance(value, str) and value else new_request_id()
