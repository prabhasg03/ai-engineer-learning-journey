"""Deterministic fake providers for offline tests.

The fake embedder returns stable, content-derived vectors (hash-based) so the
same text always yields the same vector. It counts every call so integration
tests can assert zero embedding calls on an unchanged corpus.

The fake chat returns deterministic answers from a small built-in knowledge base
so retrieval/answering/citation flows can be tested end-to-end without a real
model.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

from sourceline.providers.base import ChatProvider, EmbeddingProvider


def _stable_vector(text: str, dimensions: int = 1536) -> list[float]:
    """Deterministic pseudo-random vector derived from text (not semantic)."""
    vector = [0.0] * dimensions
    for index, char in enumerate(text):
        seed = f"{text}\x1f{index}"
        digest = hashlib.sha256(seed.encode("utf-8")).digest()
        value = int.from_bytes(digest[:4], "big") / 0xFFFFFFFF
        vector[index % dimensions] += value - 0.5
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]


class FakeEmbeddingProvider:
    """Deterministic embedder with call counting."""

    def __init__(self, dimensions: int = 1536, model: str = "fake-embedding-small") -> None:
        self.dimensions = dimensions
        self._model = model
        self.call_count = 0
        self.texts: list[list[str]] = []

    @property
    def model(self) -> str:
        return self._model

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.call_count += 1
        self.texts.append(list(texts))
        return [_stable_vector(text, self.dimensions) for text in texts]


def _chat_knowledge_base() -> dict[str, str]:
    """Tiny deterministic Q&A so the fake chat can answer fixture questions."""
    return {
        "how does hnsw trade recall for speed": (
            "HNSW builds a multi-layer graph. Upper layers contain sparse long-range "
            "links; lower layers contain dense short-range links. A search enters at "
            "the top layer and descends, keeping a candidate list of size ef_search. "
            "Larger ef_search improves recall at the cost of latency. [1]"
        ),
        "what is the embedding model": "text-embedding-3-small at 1536 dimensions. [1]",
        "what is the chunker version": "markdown-h2-v1. [1]",
        "what is the context budget": "6,000 tokens total, with a 700-token answer reserve. [1]",
    }


class FakeChatProvider:
    """Deterministic chat that answers from a built-in KB or abstains."""

    def __init__(self, model: str = "fake-chat-mini") -> None:
        self._model = model
        self.call_count = 0
        self.requests: list[dict[str, Any]] = []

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
        self.call_count += 1
        self.requests.append(
            {
                "system": system,
                "user": user,
                "temperature": temperature,
                "max_output_tokens": max_output_tokens,
            }
        )
        question = self._extract_question(user)
        kb = _chat_knowledge_base()
        answer = None
        for key, value in kb.items():
            if key in question.lower():
                answer = value
                break
        if answer is None:
            return {
                "answer": "I don't have enough evidence in the corpus to answer that.",
                "abstained": True,
                "abstention_reason": "insufficient_evidence",
                "used_markers": [],
            }
        return {
            "answer": answer,
            "abstained": False,
            "abstention_reason": None,
            "used_markers": [1],
        }

    @staticmethod
    def _extract_question(user: str) -> str:
        marker = "<question>"
        if marker in user:
            after = user.split(marker, 1)[1]
            return after.split("</question>", 1)[0].strip()
        return user.lower()


__all__ = ["FakeEmbeddingProvider", "FakeChatProvider", "_stable_vector"]
