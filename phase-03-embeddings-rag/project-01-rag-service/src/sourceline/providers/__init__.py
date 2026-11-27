"""Provider registry and factory functions.

Selects the fake provider in tests (``SOURCELINE_ENV=test`` without real keys) and
the OpenAI-compatible provider otherwise.
"""

from __future__ import annotations

from typing import Any

from sourceline.config import Settings
from sourceline.providers.base import ChatProvider, EmbeddingProvider
from sourceline.providers.fake import FakeChatProvider, FakeEmbeddingProvider
from sourceline.providers.openai_compatible import (
    OpenAICompatibleChatProvider,
    OpenAICompatibleEmbeddingProvider,
)


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    if settings.is_test and not settings.OPENAI_API_KEY:
        return FakeEmbeddingProvider(
            dimensions=settings.EMBEDDING_DIMENSIONS, model=settings.EMBEDDING_MODEL
        )
    return OpenAICompatibleEmbeddingProvider(settings)


def build_chat_provider(settings: Settings) -> ChatProvider:
    if settings.is_test and not settings.OPENAI_API_KEY:
        return FakeChatProvider(model=settings.CHAT_MODEL)
    return OpenAICompatibleChatProvider(settings)


__all__ = [
    "build_chat_provider",
    "build_embedding_provider",
    "ChatProvider",
    "EmbeddingProvider",
    "FakeChatProvider",
    "FakeEmbeddingProvider",
    "OpenAICompatibleChatProvider",
    "OpenAICompatibleEmbeddingProvider",
]

# Backwards-compatible aliases imported lazily to avoid hard dependency on httpx
# in offline unit tests that never reach the real provider.
try:  # pragma: no cover - real-provider path
    from sourceline.providers.openai_compatible import (  # noqa: F401
        OpenAICompatibleChatProvider,
        OpenAICompatibleEmbeddingProvider,
    )
except Exception:  # pragma: no cover
    pass
