"""OpenAI-compatible embedding and chat provider.

One adapter for OpenAI, Azure OpenAI, and Ollama-compatible endpoints. The SDK's
own retries are disabled; the internal resilience layer owns backoff. All network
calls go through httpx with explicit timeouts.

Reference: docs/ingestion.md §4, docs/retrieval-and-answering.md §2-§6.
"""

from __future__ import annotations

from typing import Any

import httpx

from sourceline.config import Settings
from sourceline.providers.base import ChatProvider, EmbeddingProvider
from sourceline.resilience.classify import classify_http
from sourceline.resilience.errors import ClassifiedError

_JSON_HEADERS = {"Content-Type": "application/json"}


class OpenAICompatibleEmbeddingProvider:
    """Embedding provider backed by an OpenAI-compatible /embeddings endpoint."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._model = settings.EMBEDDING_MODEL
        self._dimensions = settings.EMBEDDING_DIMENSIONS
        self._base_url = settings.OPENAI_BASE_URL.rstrip("/")
        self._api_key = settings.OPENAI_API_KEY
        self._timeout = settings.EMBED_TIMEOUT_SECONDS

    @property
    def model(self) -> str:
        return self._model

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        payload: dict[str, Any] = {
            "model": self._model,
            "input": texts,
            "encoding_format": "float",
        }
        if self._dimensions:
            payload["dimensions"] = self._dimensions
        headers = dict(_JSON_HEADERS)
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        try:
            response = httpx.post(
                f"{self._base_url}/embeddings",
                headers=headers,
                json=payload,
                timeout=self._timeout,
            )
        except httpx.HTTPError as exc:
            raise ClassifiedError(
                f"embedding request failed: {exc}",
                kind="transient",
                retryable=True,
            ) from exc
        if response.status_code >= 400:
            raise classify_http(
                response.status_code, body=response.text, headers=dict(response.headers)
            )
        data = response.json()
        vectors: list[list[float]] = []
        for item in data.get("data", []):
            vector = item.get("embedding")
            if not isinstance(vector, list) or not vector:
                raise ClassifiedError(
                    "embedding provider returned an empty vector",
                    kind="bad_request",
                    retryable=False,
                )
            vectors.append([float(v) for v in vector])
        if len(vectors) != len(texts):
            raise ClassifiedError(
                f"embedding count mismatch: {len(vectors)} for {len(texts)} texts",
                kind="bad_request",
                retryable=False,
            )
        return vectors


class OpenAICompatibleChatProvider:
    """Chat provider backed by an OpenAI-compatible /chat/completions endpoint."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._model = settings.CHAT_MODEL
        self._base_url = settings.OPENAI_BASE_URL.rstrip("/")
        self._api_key = settings.OPENAI_API_KEY
        self._timeout = settings.CHAT_TIMEOUT_SECONDS
        self._temperature = settings.CHAT_TEMPERATURE
        self._max_output_tokens = settings.CHAT_MAX_OUTPUT_TOKENS

    @property
    def model(self) -> str:
        return self._model

    def complete_json(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.0,
        max_output_tokens: int = 500,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature or self._temperature,
            "max_tokens": max_output_tokens or self._max_output_tokens,
        }
        headers = dict(_JSON_HEADERS)
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        try:
            response = httpx.post(
                f"{self._base_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=self._timeout,
            )
        except httpx.HTTPError as exc:
            raise ClassifiedError(
                f"chat request failed: {exc}",
                kind="transient",
                retryable=True,
            ) from exc
        if response.status_code >= 400:
            raise classify_http(
                response.status_code, body=response.text, headers=dict(response.headers)
            )
        data = response.json()
        choices = data.get("choices")
        if not choices:
            raise ClassifiedError(
                "chat provider returned no choices",
                kind="bad_request",
                retryable=False,
            )
        message = choices[0].get("message", {})
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ClassifiedError(
                "chat provider returned empty content",
                kind="bad_request",
                retryable=False,
            )
        import json

        try:
            return json.loads(content)
        except json.JSONDecodeError as exc:
            raise ClassifiedError(
                f"chat provider returned invalid JSON: {exc}",
                kind="bad_request",
                retryable=True,
            ) from exc


__all__ = ["OpenAICompatibleEmbeddingProvider", "OpenAICompatibleChatProvider"]
