"""Deterministic, dependency-free providers for the offline demo.

These are **not** a replacement for a real embedding model or LLM. They exist so the
one-command local demo works without an API key, using the real corpus and the real
retrieval/answer pipeline:

* :class:`LocalEmbeddingProvider` hashes unigrams and bigrams into a fixed-size vector
  (a signed hashing trick). Cosine similarity therefore tracks lexical overlap. It is
  deterministic across processes, machines, and Python versions because it uses
  ``hashlib`` rather than the salted built-in ``hash()``.
* :class:`LocalChatProvider` is extractive: it selects the sentences in the supplied
  evidence that best overlap the question and appends the marker of the block they came
  from. The output is grounded by construction and is labelled as a degraded local
  provider in the API response.

Both providers are honest about their limits: retrieval is lexical, answers are quotes,
and the UI shows a "local demo" badge.
"""

from __future__ import annotations

import hashlib
import html
import logging
import math
import re
from collections import Counter
from typing import Any

from sourceline.config import Settings
from sourceline.domain.citations import split_sentences
from sourceline.providers.base import ChatProvider, EmbeddingProvider

LOGGER = logging.getLogger(__name__)

LOCAL_EMBEDDING_MODEL = "local-hash-v1"
LOCAL_CHAT_MODEL = "local-extractive-v1"

_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_+.-]*")
_MARKER_RE = re.compile(r"\[\d{1,2}\]")
_BLOCK_RE = re.compile(
    r"^\[(?P<marker>\d{1,2})\]\s+(?P<title>.*?)\s+—\s+(?P<doc_id>\S+)\s+"
    r"\(lines (?P<start>\d+)-(?P<end>\d+)\)[^\n]*\n+"
    r"<evidence>\n(?P<content>.*?)\n</evidence>",
    re.MULTILINE | re.DOTALL,
)
_QUESTION_RE = re.compile(r"<question>\n?(.*?)\n?</question>", re.DOTALL)

# Deliberately small: enough to remove the worst noise without an NLP dependency.
STOPWORDS = frozenset(
    """
    a about above after again against all am an and any are as at be because been before
    being below between both but by can could did do does doing down during each few for
    from further had has have having he her here hers herself him himself his how i if in
    into is it its itself just me more most my myself no nor not now of off on once only
    or other our ours ourselves out over own same she should so some such than that the
    their theirs them themselves then there these they this those through to too under
    until up very was we were what when where which while who whom why will with would
    you your yours yourself yourselves use used using does explain describe tell give
    """.split()
)


def _stem(token: str) -> str:
    """A tiny, deterministic suffix stripper.

    It is intentionally conservative: it improves unigram overlap between
    "chunks/chunking/chunked" without pretending to be a linguistic stemmer.
    """
    if len(token) <= 4 or not token.isalpha():
        return token
    for suffix, replacement in (
        ("ies", "y"),
        ("ing", ""),
        ("ed", ""),
        ("es", ""),
        ("s", ""),
    ):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)] + replacement
    return token


def content_terms(text: str) -> list[str]:
    """Lower-case content tokens, stopwords removed, lightly stemmed."""
    terms: list[str] = []
    for raw in _WORD_RE.findall(text):
        token = raw.lower().strip(".-+")
        if len(token) < 2 or token in STOPWORDS:
            continue
        terms.append(_stem(token))
    return terms


def _features(text: str) -> dict[str, float]:
    terms = content_terms(text)
    counts = Counter(terms)
    features: dict[str, float] = {}
    for term, count in counts.items():
        features[term] = 1.0 + math.log(count)
    # Adjacent pairs capture a little phrase structure ("vector search").
    for first, second in zip(terms, terms[1:], strict=False):
        key = f"{first}_{second}"
        features[key] = features.get(key, 0.0) + 0.6
    return features


def _hash_index(token: str, dimensions: int) -> tuple[int, float]:
    index_digest = hashlib.blake2b(
        b"i:" + token.encode("utf-8"), digest_size=8
    ).digest()
    sign_digest = hashlib.blake2b(
        b"s:" + token.encode("utf-8"), digest_size=8
    ).digest()
    index = int.from_bytes(index_digest, "big") % dimensions
    sign = 1.0 if sign_digest[0] & 1 else -1.0
    return index, sign


def embed_text(text: str, dimensions: int) -> list[float]:
    """Deterministic signed hashing-trick embedding, L2 normalised."""
    vector = [0.0] * dimensions
    features = _features(text)
    if not features:
        # Never return a zero vector: queries treat that as an error. Hash the raw text.
        index, sign = _hash_index(text or "empty", dimensions)
        vector[index] = sign
        return vector
    for token, weight in features.items():
        index, sign = _hash_index(token, dimensions)
        vector[index] += sign * weight
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        index, sign = _hash_index(text, dimensions)
        vector[index] = sign
        return vector
    return [value / norm for value in vector]


class LocalEmbeddingProvider(EmbeddingProvider):
    """Hashing-trick embedder used by the offline demo."""

    def __init__(self, settings: Settings) -> None:
        self._dimensions = settings.EMBEDDING_DIMENSIONS
        if self._dimensions <= 0:
            raise ValueError("EMBEDDING_DIMENSIONS must be positive")
        self.call_count = 0
        self.texts: list[list[str]] = []

    @property
    def model(self) -> str:
        return LOCAL_EMBEDDING_MODEL

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.call_count += 1
        self.texts.append(list(texts))
        return [embed_text(text, self._dimensions) for text in texts]


def _clean_evidence(text: str) -> str:
    """Turn Markdown-ish evidence into readable prose for sentence selection."""
    text = html.unescape(text)
    text = _MARKER_RE.sub(" ", text)
    # Drop fenced code markers but keep the code text: it often holds the answer.
    text = re.sub(r"^\s*```[A-Za-z0-9_-]*\s*$", " ", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*\|?[\s:-]*\|[\s|:-]*$", " ", text, flags=re.MULTILINE)
    text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s{0,3}[-*+]\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s{0,3}\d+\.\s+", "", text, flags=re.MULTILINE)
    text = text.replace("`", "").replace("**", "").replace("__", "")
    text = re.sub(r"\|", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def _sanitise_sentence(sentence: str) -> str:
    sentence = _MARKER_RE.sub(" ", sentence)
    sentence = re.sub(r"\s+", " ", sentence).strip()
    sentence = sentence.strip("-*+>|`# ")
    # The answer text is plain prose; keep it short enough to read.
    if len(sentence) > 360:
        sentence = sentence[:357].rstrip() + "..."
    return sentence


def _parse_context(user: str) -> tuple[str, list[dict[str, Any]]]:
    question_match = _QUESTION_RE.search(user)
    question = question_match.group(1).strip() if question_match else ""
    blocks: list[dict[str, Any]] = []
    for match in _BLOCK_RE.finditer(user):
        blocks.append(
            {
                "marker": int(match.group("marker")),
                "title": match.group("title").strip(),
                "doc_id": match.group("doc_id").strip(),
                "start": int(match.group("start")),
                "end": int(match.group("end")),
                "content": match.group("content"),
            }
        )
    return question, blocks


def synthesise_extractive_answer(
    user_message: str,
    *,
    max_words: int = 150,
    max_sentences: int = 3,
    minimum_overlap: int = 1,
) -> dict[str, Any]:
    """Select the best-overlapping cited sentences from the prompt's evidence.

    Shared by :class:`LocalChatProvider` and the query service's extractive
    fallback so both produce identical, validator-friendly output.
    """
    question, blocks = _parse_context(user_message)
    if not blocks:
        return _abstain("insufficient_evidence")

    query_terms = content_terms(question)
    query_set = set(query_terms)
    query_phrase = " ".join(query_terms)
    if not query_set:
        return _abstain("insufficient_evidence")

    candidates: list[tuple[float, int, int, str]] = []
    for order, block in enumerate(blocks):
        cleaned = _clean_evidence(block["content"])
        for sentence in split_sentences(cleaned):
            sentence = _sanitise_sentence(sentence)
            words = sentence.split()
            if len(words) < 5 or len(words) > 90:
                continue
            sentence_terms = content_terms(sentence)
            sentence_set = set(sentence_terms)
            overlap = query_set & sentence_set
            if len(overlap) < minimum_overlap:
                continue
            score = float(len(overlap))
            if query_phrase and query_phrase in " ".join(sentence_terms):
                score += 3.0
            # Prefer focused sentences: the same overlap in fewer words is stronger.
            score += 0.75 * len(overlap) / math.sqrt(max(1, len(sentence_set)))
            candidates.append((score, block["marker"], order, sentence))

    if not candidates:
        return _abstain("insufficient_evidence")

    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))

    chosen: list[tuple[int, str]] = []
    used_markers: set[int] = set()
    used_text: set[str] = set()
    for _score, marker, _order, sentence in candidates:
        if marker in used_markers:
            continue
        key = sentence.lower()[:120]
        if key in used_text:
            continue
        used_markers.add(marker)
        used_text.add(key)
        chosen.append((marker, sentence))
        if len(chosen) >= max_sentences:
            break

    if not chosen:
        return _abstain("insufficient_evidence")

    parts: list[str] = []
    words_used = 0
    for marker, sentence in chosen:
        sentence = sentence.rstrip(" .;:!?")
        if not sentence:
            continue
        sentence_words = sentence.split()
        if parts and words_used + len(sentence_words) > max_words:
            break
        parts.append(f"{sentence} [{marker}].")
        words_used += len(sentence_words)

    if not parts:
        return _abstain("insufficient_evidence")

    return {
        "answer": " ".join(parts),
        "abstained": False,
        "abstention_reason": None,
        "used_markers": sorted(used_markers),
    }


def _abstain(reason: str) -> dict[str, Any]:
    return {
        "answer": "I don't have enough evidence in the corpus to answer that.",
        "abstained": True,
        "abstention_reason": reason,
        "used_markers": [],
    }


class LocalChatProvider(ChatProvider):
    """Extractive answerer used by the offline demo."""

    def __init__(self, settings: Settings | None = None, *, max_words: int = 150) -> None:
        self._max_words = max_words
        self.call_count = 0
        self.requests: list[dict[str, Any]] = []

    @property
    def model(self) -> str:
        return LOCAL_CHAT_MODEL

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
        return synthesise_extractive_answer(user, max_words=self._max_words)


__all__ = [
    "LOCAL_CHAT_MODEL",
    "LOCAL_EMBEDDING_MODEL",
    "LocalChatProvider",
    "LocalEmbeddingProvider",
    "content_terms",
    "embed_text",
    "synthesise_extractive_answer",
]
