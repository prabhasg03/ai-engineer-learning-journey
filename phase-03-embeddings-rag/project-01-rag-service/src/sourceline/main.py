"""ASGI entry point: ``uvicorn sourceline.main:app``."""

from sourceline.api.app import create_app

app = create_app()
