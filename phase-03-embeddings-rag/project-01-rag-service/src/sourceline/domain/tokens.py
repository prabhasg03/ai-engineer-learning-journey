"""Token counting and deterministic budget arithmetic.

The tokenizer is pinned by ``SOURCELINE_TOKENIZER_ENCODING`` (default ``o200k_base``). Budgets are
arithmetic, not estimates: a block is included only when its measured token count fits.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache

import tiktoken

from sourceline.config import (
    INSTRUCTIONS_BUDGET_TOKENS,
    OVERHEAD_BUDGET_TOKENS,
    QUESTION_BUDGET_TOKENS,
    Settings,
)
from sourceline.errors import ValidationError

DEFAULT_ENCODING = "o200k_base"
EMBEDDING_TOKEN_LIMIT = 8191


@lru_cache(maxsize=8)
def get_encoding(encoding_name: str = DEFAULT_ENCODING) -> tiktoken.Encoding:
    try:
        return tiktoken.get_encoding(encoding_name)
    except Exception as exc:  # pragma: no cover - depends on installed tokenizer data
        raise ValidationError(
            f"Tokenizer encoding {encoding_name!r} is not available: {exc}"
        ) from exc


def count_tokens(text: str, encoding_name: str = DEFAULT_ENCODING) -> int:
    if not isinstance(text, str):
        raise ValidationError("Token counting requires a string.")
    return len(get_encoding(encoding_name).encode(text))


def truncate_tokens(
    text: str, max_tokens: int, encoding_name: str = DEFAULT_ENCODING
) -> str:
    if max_tokens < 0:
        raise ValidationError("max_tokens must be >= 0.")
    encoding = get_encoding(encoding_name)
    return encoding.decode(encoding.encode(text)[:max_tokens])


def ensure_embedding_limit(
    text: str,
    *,
    encoding_name: str = DEFAULT_ENCODING,
    limit: int = EMBEDDING_TOKEN_LIMIT,
) -> int:
    """Return the token count or fail closed if a chunk would be silently truncated by the model."""
    tokens = count_tokens(text, encoding_name)
    if tokens > limit:
        raise ValidationError(
            f"Chunk is {tokens} tokens, above the embedding limit of {limit}."
        )
    return tokens


@dataclass(frozen=True, slots=True)
class TokenBudget:
    total: int
    answer_reserve: int
    instructions: int = INSTRUCTIONS_BUDGET_TOKENS
    question: int = QUESTION_BUDGET_TOKENS
    overhead: int = OVERHEAD_BUDGET_TOKENS

    def __post_init__(self) -> None:
        for name, value in (
            ("total", self.total),
            ("answer_reserve", self.answer_reserve),
            ("instructions", self.instructions),
            ("question", self.question),
            ("overhead", self.overhead),
        ):
            if value < 0:
                raise ValidationError(f"Token budget component {name} must be >= 0.")
        if self.instructions + self.question + self.overhead >= self.total:
            raise ValidationError(
                "Fixed prompt overhead leaves no room in the context budget."
            )

    @classmethod
    def from_settings(cls, settings: Settings) -> TokenBudget:
        return cls(
            total=settings.CONTEXT_BUDGET_TOKENS,
            answer_reserve=settings.ANSWER_RESERVE_TOKENS,
            instructions=INSTRUCTIONS_BUDGET_TOKENS,
            question=QUESTION_BUDGET_TOKENS,
            overhead=OVERHEAD_BUDGET_TOKENS,
        )

    @property
    def evidence_budget(self) -> int:
        return (
            self.total
            - self.answer_reserve
            - self.instructions
            - self.question
            - self.overhead
        )

    def remaining_for_evidence(
        self,
        *,
        actual_instructions: int | None = None,
        actual_question: int | None = None,
    ) -> int:
        instructions = (
            self.instructions if actual_instructions is None else actual_instructions
        )
        question = self.question if actual_question is None else actual_question
        remaining = (
            self.total - self.answer_reserve - self.overhead - instructions - question
        )
        return max(0, remaining)

    def fits(self, text: str, encoding_name: str = DEFAULT_ENCODING) -> bool:
        return count_tokens(text, encoding_name) <= self.evidence_budget


@dataclass(frozen=True, slots=True)
class PackedBlocks:
    selected: tuple[tuple[str, str], ...]
    skipped: tuple[tuple[str, str], ...]
    used_tokens: int
    budget_tokens: int

    @property
    def abstained(self) -> bool:
        return not self.selected


def pack_blocks(
    blocks: Iterable[tuple[str, str]],
    *,
    budget: TokenBudget | None = None,
    budget_tokens: int | None = None,
    encoding_name: str = DEFAULT_ENCODING,
) -> PackedBlocks:
    """Greedily include evidence blocks in order until the next block would not fit.

    A block is never truncated. If the first block does not fit, the result is empty and the caller
    must abstain rather than send a partial prompt.
    """
    if budget is None and budget_tokens is None:
        raise ValidationError("A TokenBudget or budget_tokens is required.")
    available = (
        budget.evidence_budget if budget is not None else int(budget_tokens or 0)
    )
    if available < 0:
        raise ValidationError("Evidence budget must be >= 0.")

    selected: list[tuple[str, str]] = []
    skipped: list[tuple[str, str]] = []
    used = 0
    for block_id, text in blocks:
        tokens = count_tokens(text, encoding_name)
        if used + tokens <= available:
            selected.append((block_id, text))
            used += tokens
        else:
            skipped.append((block_id, text))
    return PackedBlocks(
        selected=tuple(selected),
        skipped=tuple(skipped),
        used_tokens=used,
        budget_tokens=available,
    )


def sum_tokens(texts: Sequence[str], encoding_name: str = DEFAULT_ENCODING) -> int:
    return sum(count_tokens(text, encoding_name) for text in texts)
