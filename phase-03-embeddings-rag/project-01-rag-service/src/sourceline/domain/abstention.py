"""Abstention policy: pre-generation and post-generation reasons.

The abstention answer is fixed so the service never fabricates a refusal.
Reference: docs/retrieval-and-answering.md §7.4.
"""

from __future__ import annotations

from dataclasses import dataclass

ABSTENTION_ANSWER = (
    "I don't have enough evidence in the corpus to answer that."
)

# Pre-generation reasons: no LLM call is made.
NO_CANDIDATES = "no_relevant_evidence"
TOP_SCORE_BELOW_FLOOR = "no_relevant_evidence"
NO_BLOCK_FITS_BUDGET = "no_relevant_evidence"

# Index/readiness reasons (503 paths, not a refusal).
INDEX_NOT_READY = "index_not_ready"
INDEX_PROFILE_MISMATCH = "index_profile_mismatch"

# Post-generation reasons (LLM call was made).
MODEL_ABSTENTION = "insufficient_evidence"
INVALID_MODEL_OUTPUT = "invalid_model_output"
UNGROUND_ANSWER = "ungrounded_answer"


@dataclass(frozen=True)
class Abstention:
    reason: str
    llm_called: bool
    closest_sources: tuple[dict[str, object], ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "abstained": True,
            "abstention_reason": self.reason,
            "answer": ABSTENTION_ANSWER,
            "grounded": False,
            "closest_sources": list(self.closest_sources),
        }


def pre_abstain(
    reason: str,
    *,
    closest_sources: tuple[dict[str, object], ...] = (),
) -> Abstention:
    """Abstain before generation (no LLM call)."""
    return Abstention(reason=reason, llm_called=False, closest_sources=closest_sources)


def post_abstain(
    reason: str,
    *,
    closest_sources: tuple[dict[str, object], ...] = (),
) -> Abstention:
    """Abstain after generation (an LLM call was made)."""
    return Abstention(reason=reason, llm_called=True, closest_sources=closest_sources)


__all__ = [
    "Abstention",
    "ABSTENTION_ANSWER",
    "NO_CANDIDATES",
    "TOP_SCORE_BELOW_FLOOR",
    "NO_BLOCK_FITS_BUDGET",
    "INDEX_NOT_READY",
    "INDEX_PROFILE_MISMATCH",
    "MODEL_ABSTENTION",
    "INVALID_MODEL_OUTPUT",
    "UNGROUND_ANSWER",
    "pre_abstain",
    "post_abstain",
]
