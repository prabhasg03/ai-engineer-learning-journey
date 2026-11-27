"""Schema and grounding helpers for the query response.

Validates the structured model output against the expected shape and cross-checks
used_markers against the markers found in the answer text.

Reference: docs/retrieval-and-answering.md §6.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sourceline.domain.citations import extract_markers


@dataclass
class ModelOutput:
    answer: str
    abstained: bool
    abstention_reason: str | None
    used_markers: list[int]


def parse_model_output(raw: Any) -> ModelOutput:
    """Parse and validate the model's JSON object.

    Unknown fields are ignored; missing/wrong types raise ValueError.
    """
    if not isinstance(raw, dict):
        raise ValueError("model output must be a JSON object")
    answer = raw.get("answer")
    if not isinstance(answer, str):
        raise ValueError("model output.answer must be a string")
    abstained = raw.get("abstained")
    if not isinstance(abstained, bool):
        raise ValueError("model output.abstained must be a boolean")
    abstention_reason = raw.get("abstention_reason")
    if abstention_reason is not None and not isinstance(abstention_reason, str):
        raise ValueError("model output.abstention_reason must be a string or null")
    used_markers = raw.get("used_markers", [])
    if not isinstance(used_markers, list) or not all(
        isinstance(m, int) for m in used_markers
    ):
        raise ValueError("model output.used_markers must be an array of integers")
    return ModelOutput(
        answer=answer,
        abstained=abstained,
        abstention_reason=abstention_reason,
        used_markers=list(used_markers),
    )


def markers_match_output(output: ModelOutput) -> tuple[bool, str | None]:
    """Cross-check used_markers against markers actually present in the answer.

    Returns (match, detail). The answer's own markers are authoritative; a
    mismatch is recorded but does not fail the answer alone.
    """
    found = extract_markers(output.answer)
    used = set(output.used_markers)
    found_set = set(found)
    extra = sorted(used - found_set)
    missing = sorted(found_set - used)
    if extra or missing:
        detail = f"used_markers={sorted(used)} found_in_answer={sorted(found_set)}"
        return False, detail
    return True, None


__all__ = ["ModelOutput", "parse_model_output", "markers_match_output"]
