"""Citation validation: marker parsing, sentence coverage, truth table.

Deterministic checks that turn a model answer into a grounded/not-grounded
verdict. Syntactic + heuristic: proves markers exist and sentences carry them;
does not prove semantic entailment (that is measured in eval).

Reference: docs/retrieval-and-answering.md §7.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_MARKER_RE = re.compile(r"\[(\d{1,2})\]")
_ABSTENTION_PHRASES = (
    "i don't have enough evidence",
    "i do not have enough evidence",
    "not enough evidence in the corpus",
)

# A factual sentence is a non-empty sentence with at least this many words.
_MIN_FACTUAL_WORDS = 4


@dataclass
class CitationValidation:
    """Result of validating an answer's citation markers."""

    valid: bool
    markers_found: list[int]
    invalid_markers: list[int]
    factual_sentences: int
    cited_factual_sentences: int
    sentence_coverage: float
    grounded: bool
    reasons: list[str]


def extract_markers(answer: str) -> list[int]:
    """Return marker integers found in the answer, in order of appearance."""
    return [int(match.group(1)) for match in _MARKER_RE.finditer(answer)]


def _split_sentences(text: str) -> list[str]:
    """Split into sentences while protecting fenced/inline code and abbreviations."""
    # Protect inline code spans and fenced blocks so punctuation inside them
    # does not end a sentence.
    protected: list[str] = []
    placeholder = "\x00SENT\x00"
    code_fence = re.compile(r"```[\s\S]*?```", re.MULTILINE)
    inline_code = re.compile(r"`[^`\n]*`")
    parts = code_fence.split(text)
    for index, part in enumerate(parts):
        if index % 2 == 1:
            protected.append(part)
            continue
        part = inline_code.sub(lambda _m: placeholder, part)
        protected.append(part)
    interleaved = "".join(protected)
    # Mask initials ("M. Shamila") and common abbreviations so the dots inside them
    # are not mistaken for sentence boundaries.
    dot = "\x00DOT\x00"
    interleaved = re.sub(r"\b([A-Z])\.(?=\s+[A-Z])", rf"\1{dot}", interleaved)
    interleaved = re.sub(
        r"\b(Mr|Mrs|Ms|Dr|Prof|Sr|Jr|vs|etc|Inc|Ltd|Corp|St|Ave|Dept|Univ|Fig|No"
        r"|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.",
        rf"\1{dot}",
        interleaved,
        flags=re.IGNORECASE,
    )
    # Split on sentence-ending punctuation followed by whitespace/capital.
    raw = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(])", interleaved)
    sentences = [s.replace(dot, ".").strip() for s in raw if s.strip()]
    return sentences


def split_sentences(text: str) -> list[str]:
    """Public sentence splitter shared by validation and the local answerer.

    Keeping one implementation means the local extractive provider produces
    sentences that the citation validator splits exactly the same way.
    """
    return _split_sentences(text)


def _is_factual(sentence: str) -> bool:
    if len(sentence.split()) < _MIN_FACTUAL_WORDS:
        return False
    lowered = sentence.lower().strip()
    if any(phrase in lowered for phrase in _ABSTENTION_PHRASES):
        return False
    # Skip headings (short, no trailing period) and pure label bullets.
    if lowered.endswith((":",)) and len(sentence.split()) < 8:
        return False
    return True


def validate_citations(
    *,
    answer: str,
    n_blocks: int,
    abstained: bool,
    abstention_reason: str | None = None,
) -> CitationValidation:
    """Run the citation truth table (docs/retrieval-and-answering.md §7.1)."""
    markers_found = extract_markers(answer)
    invalid_markers = [m for m in markers_found if m < 1 or m > n_blocks]

    reasons: list[str] = []
    if invalid_markers:
        reasons.append(f"invalid markers: {invalid_markers}")

    sentences = _split_sentences(answer)
    factual = [s for s in sentences if _is_factual(s)]
    cited = 0
    for sentence in factual:
        sentence_markers = extract_markers(sentence)
        if any(1 <= m <= n_blocks for m in sentence_markers):
            cited += 1

    factual_count = len(factual)
    coverage = (cited / factual_count) if factual_count else 1.0
    if coverage < 1.0 and factual_count:
        reasons.append(f"sentence coverage {coverage:.2f} < 1.0")

    citation_valid = not invalid_markers
    if not abstained and factual_count and citation_valid is False:
        reasons.append("answered but citations invalid")

    # Truth table:
    # invalid marker + not abstained -> not grounded -> repair/abstain
    # coverage < 1.0 + not abstained -> not grounded -> repair/abstain
    # abstained -> grounded=false (reason preserved), outcome is abstained
    grounded = (
        (not abstained)
        and citation_valid
        and coverage == 1.0
        and factual_count > 0
    )

    return CitationValidation(
        valid=citation_valid,
        markers_found=markers_found,
        invalid_markers=invalid_markers,
        factual_sentences=factual_count,
        cited_factual_sentences=cited,
        sentence_coverage=coverage,
        grounded=grounded,
        reasons=reasons,
    )


__all__ = ["validate_citations", "CitationValidation", "extract_markers", "split_sentences"]
