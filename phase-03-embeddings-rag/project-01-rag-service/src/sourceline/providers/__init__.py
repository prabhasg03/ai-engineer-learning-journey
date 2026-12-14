"""Provider registry and factory functions.

Selection order:

1. ``ENV=test`` without a key → deterministic **fake** providers (fixed knowledge base,
   used by the offline test suite).
2. Local/demo mode (``PROVIDER_MODE=local``, or ``auto`` without a key) → deterministic
   **local** providers that work over the real corpus with no network.
3. Otherwise → the **OpenAI-compatible** adapter (OpenAI, Azure OpenAI, Ollama, vLLM…).
"""

from __future__ import annotations

from sourceline.config import Settings
from sourceline.providers.base import ChatProvider, EmbeddingProvider
from sourceline.providers.fake import FakeChatProvider, FakeEmbeddingProvider
from sourceline.providers.local import (
    LOCAL_CHAT_MODEL,
    LOCAL_EMBEDDING_MODEL,
    LocalChatProvider,
    LocalEmbeddingProvider,
)
from sourceline.providers.openai_compatible import (
    OpenAICompatibleChatProvider,
    OpenAICompatibleEmbeddingProvider,
)


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    if settings.is_test and not settings.OPENAI_API_KEY:
        return FakeEmbeddingProvider(
            dimensions=settings.EMBEDDING_DIMENSIONS, model=settings.EMBEDDING_MODEL
        )
    if settings.use_local_providers:
        return LocalEmbeddingProvider(settings)
    return OpenAICompatibleEmbeddingProvider(settings)


def build_chat_provider(settings: Settings) -> ChatProvider:
    if settings.is_test and not settings.OPENAI_API_KEY:
        return FakeChatProvider(model=settings.CHAT_MODEL)
    if settings.use_local_providers:
        return LocalChatProvider(settings, max_words=settings.MAX_WORDS)
    return OpenAICompatibleChatProvider(settings)


__all__ = [
    "build_chat_provider",
    "build_embedding_provider",
    "ChatProvider",
    "EmbeddingProvider",
    "FakeChatProvider",
    "FakeEmbeddingProvider",
    "LOCAL_CHAT_MODEL",
    "LOCAL_EMBEDDING_MODEL",
    "LocalChatProvider",
    "LocalEmbeddingProvider",
    "OpenAICompatibleChatProvider",
    "OpenAICompatibleEmbeddingProvider",
]
