"""Provider protocols: embedding and chat.

Providers are structural protocols so the service depends on behaviour, not a
concrete SDK. The OpenAI SDK's retries are disabled; the internal resilience
layer owns backoff. Adapters are synchronous wrappers around httpx/psycopg-style
calls so the async API layer can run them in a thread pool.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Embed one or more texts into vectors."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one vector per text, in order.

        Raises :class:`sourceline.resilience.errors.ClassifiedError` (or a
        subclass) on failure so the caller can retry via the resilience layer.
        """
        ...

    @property
    def model(self) -> str:  # noqa: D401 - protocol property
        """Embedding model name (echoed in responses)."""

    @property
    def dimensions(self) -> int:  # noqa: D401 - protocol property
        """Vector dimensionality."""


@runtime_checkable
class ChatProvider(Protocol):
    """Chat completion returning a structured JSON object."""

    def complete_json(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.0,
        max_output_tokens: int = 500,
    ) -> dict[str, Any]:
        """Return the parsed JSON object from the model.

        Raises :class:`sourceline.resilience.errors.ClassifiedError` on failure.
        """
        ...

    @property
    def model(self) -> str:  # noqa: D401 - protocol property
        """Chat model name (echoed in responses)."""


@runtime_checkable
class Tokenizer(Protocol):
    """Token counter used for budgets; any ``encode(text) -> list[int]`` object."""

    def encode(self, text: str) -> list[int]:  # noqa: D401 - protocol method
        ...

    def decode(self, tokens: list[int]) -> str:  # noqa: D401 - protocol method
        ...


__all__ = ["EmbeddingProvider", "ChatProvider", "Tokenizer"]
