"""Topic 29 - comparing chunking strategies on the same corpus.

This module is an offline chunking laboratory. It implements the four
families the topic compares:

- ``fixed_chunks``      - character windows, optionally overlapping
- ``recursive_chunks``  - separator hierarchy: paragraph -> line -> sentence
                          -> word -> hard character split
- ``semantic_chunks``   - sentence windows embedded and split where adjacent
                          windows are least similar
- ``structural_chunks`` - Markdown headings, tables, and fenced code blocks

The point is not to crown a permanent winner. The point is to run the same
queries against every strategy with the same retrieval function, then look at
both retrieval hit-rate and the damage the boundaries cause. Only the chunker
changes; the BM25 retriever below is deliberately held constant.

Everything is deterministic, offline, and dependency-free. The embedder used
for *semantic boundary detection* is a hand-written hashing encoder (word
unigrams + bigrams). It is a stand-in for a real embedding model: it proves
the mechanics of the semantic splitter, not the quality of a provider model.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

CHARS_PER_TOKEN = 4
_WORD_RE = re.compile(r"[A-Za-z0-9_]+(?:[-'][A-Za-z0-9_]+)*")
_ABBREV_RE = re.compile(
    r"\b(?:Dr|Mr|Mrs|Ms|St|Sr|Jr|vs|etc|e\.g|i\.e|U\.S|approx|No)\.$",
    re.IGNORECASE,
)

STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "if", "then", "of", "to", "in",
        "on", "at", "by", "for", "with", "from", "as", "is", "are", "was",
        "were", "be", "been", "being", "do", "does", "did", "have", "has",
        "had", "i", "you", "it", "we", "they", "he", "she", "my", "our",
        "your", "their", "this", "that", "these", "those", "what", "which",
        "who", "how", "many", "much", "can", "could", "should", "would",
        "will", "not", "no", "there", "here", "when", "where", "why",
    }
)


def estimate_tokens(text: str) -> int:
    """The same chars/4 estimate used throughout the course."""
    return math.ceil(len(text) / CHARS_PER_TOKEN) if text else 0


def tokenize(text: str) -> list[str]:
    return [match.group(0).lower() for match in _WORD_RE.finditer(text)]


def content_terms(text: str) -> list[str]:
    return [token for token in tokenize(text) if token not in STOPWORDS]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError("vectors must have the same dimension")
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


# ---------------------------------------------------------------------------
# Chunk model and text segmentation
# ---------------------------------------------------------------------------


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    start: int
    end: int
    strategy: str
    metadata: dict = field(default_factory=dict)

    @property
    def token_estimate(self) -> int:
        return estimate_tokens(self.text)


def sentence_spans(text: str) -> list[tuple[int, int, str]]:
    """Split at real sentence ends while preserving exact character offsets.

    This is intentionally the same kind of boundary detector used in Topic 24:
    abbreviation dots do not split, runs like ``!!!`` count once, and trailing
    whitespace belongs to the sentence before it so the pieces concatenate
    back to the original.
    """
    spans: list[tuple[int, int, str]] = []
    start = 0
    i = 0
    n = len(text)
    while i < n:
        if text[i] in ".!?":
            j = i + 1
            while j < n and text[j] in ".!?":
                j += 1
            if j >= n or text[j].isspace():
                prefix = text[start:j]
                if not _ABBREV_RE.search(prefix):
                    k = j
                    while k < n and text[k].isspace():
                        k += 1
                    spans.append((start, k, text[start:k]))
                    start = k
                    i = k
                    continue
            i = j
            continue
        i += 1
    if start < n:
        spans.append((start, n, text[start:]))
    return spans


def mid_sentence_cuts(chunks: Sequence[Chunk], text: str) -> int:
    """Count boundaries that cut through running prose.

    Structural boundaries are legitimate even when they are not sentence
    ends: a heading, a paragraph break, and the edge of a table/code block are
    all author-chosen boundaries. The pathological case is a window that ends
    in the middle of a line with no punctuation. This diagnostic deliberately
    keeps the distinction visible instead of pretending every heading is a
    sentence failure.
    """
    cuts = 0
    for chunk in chunks:
        end = chunk.end
        if end >= len(text):
            continue
        before = text[end - 1] if end else ""
        after = text[end] if end < len(text) else ""
        if before in "\n\r" or after in "\n\r":
            continue
        trimmed = text[:end].rstrip()
        if trimmed.endswith((".", "!", "?")) and (
            end >= len(text) or after.isspace() or after.isupper()
        ):
            continue
        if before in ".!?" and (not after or after.isspace()):
            continue
        cuts += 1
    return cuts


def _is_table_line(line: str) -> bool:
    return line.lstrip().startswith("|")


def _is_fence(line: str) -> bool:
    stripped = line.lstrip()
    return stripped.startswith("```") or stripped.startswith("~~~")


def table_cuts(chunks: Sequence[Chunk]) -> int:
    """Count chunks that begin or end in the middle of a Markdown table."""
    count = 0
    for chunk in chunks:
        lines = [line for line in chunk.text.splitlines() if line.strip()]
        if not lines:
            continue
        if _is_table_line(lines[0]) or _is_table_line(lines[-1]):
            # A chunk is suspicious only when it does not include the table
            # header. If the first two lines are a header and separator, the
            # chunk can be a complete table.
            table_lines = [line for line in lines if _is_table_line(line)]
            if len(table_lines) >= 2 and "---" not in table_lines[1] and "---" not in table_lines[0]:
                count += 1
    return count


def broken_fences(chunks: Sequence[Chunk]) -> int:
    return sum(1 for chunk in chunks if chunk.text.count("```") % 2 != 0)


def _make_chunks(
    text: str,
    pieces: Sequence[str],
    doc_id: str,
    strategy: str,
    metadata: Callable[[int, str], dict] | None = None,
) -> list[Chunk]:
    """Locate contiguous pieces in `text` and build chunks.

    The chunkers below keep their pieces in document order. This helper finds
    each piece from a moving cursor, so offsets stay tied to the original text
    even when a splitter removes or re-adds whitespace.
    """
    chunks: list[Chunk] = []
    cursor = 0
    for index, piece in enumerate(pieces):
        if not piece:
            continue
        start = text.find(piece, cursor)
        if start < 0:
            start = text.find(piece)
        if start < 0:
            start = cursor
        end = start + len(piece)
        cursor = max(cursor, end)
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}:{strategy}:{index:02d}",
                doc_id=doc_id,
                text=piece,
                start=start,
                end=end,
                strategy=strategy,
                metadata=metadata(index, piece) if metadata else {},
            )
        )
    return chunks


# ---------------------------------------------------------------------------
# 1. Fixed windows
# ---------------------------------------------------------------------------


def fixed_chunks(
    text: str,
    doc_id: str = "doc",
    max_chars: int = 1200,
    overlap_chars: int = 0,
) -> list[Chunk]:
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("overlap_chars must satisfy 0 <= overlap < max_chars")
    if not text:
        return []
    chunks: list[Chunk] = []
    step = max_chars - overlap_chars
    start = 0
    index = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}:fixed:{index:02d}",
                doc_id=doc_id,
                text=text[start:end],
                start=start,
                end=end,
                strategy="fixed",
                metadata={"max_chars": max_chars, "overlap_chars": overlap_chars},
            )
        )
        index += 1
        if end == len(text):
            break
        start += step
    return chunks


# ---------------------------------------------------------------------------
# 2. Recursive separator splitting
# ---------------------------------------------------------------------------

DEFAULT_SEPARATORS = ("\n\n", "\n", ". ", "! ", "? ", "; ", " ", "")


def _recursive_split(text: str, max_chars: int, separators: Sequence[str]) -> list[str]:
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    for index, separator in enumerate(separators):
        if separator and separator in text:
            pieces = text.split(separator)
            units = [
                piece + (separator if position < len(pieces) - 1 else "")
                for position, piece in enumerate(pieces)
            ]
            result: list[str] = []
            remaining = separators[index + 1 :]
            for unit in units:
                if not unit:
                    continue
                if len(unit) <= max_chars:
                    result.append(unit)
                else:
                    result.extend(_recursive_split(unit, max_chars, remaining))
            return result
    return [text[index : index + max_chars] for index in range(0, len(text), max_chars)]


def _merge_pieces(pieces: Sequence[str], max_chars: int) -> list[str]:
    """Greedily merge adjacent leaves while they fit; never exceed the cap."""
    merged: list[str] = []
    buffer = ""
    for piece in pieces:
        if not piece:
            continue
        if not buffer:
            buffer = piece
        elif len(buffer) + len(piece) <= max_chars:
            buffer += piece
        else:
            merged.append(buffer)
            buffer = piece
    if buffer:
        merged.append(buffer)
    return merged


def recursive_chunks(
    text: str,
    doc_id: str = "doc",
    max_chars: int = 1200,
    separators: Sequence[str] = DEFAULT_SEPARATORS,
) -> list[Chunk]:
    """Split on the coarsest separator that gets under the budget, then merge.

    Separator order is the whole design: blank line (paragraph), newline,
    sentence punctuation, semicolon, word boundary, and finally a character
    hard split. This preserves as much natural structure as the budget allows.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    pieces = _merge_pieces(_recursive_split(text, max_chars, separators), max_chars)
    return _make_chunks(
        text,
        pieces,
        doc_id,
        "recursive",
        lambda index, piece: {
            "max_chars": max_chars,
            "hard_split": len(piece) > max_chars,
        },
    )


# ---------------------------------------------------------------------------
# 3. Semantic chunks
# ---------------------------------------------------------------------------


class HashingEncoder:
    """Deterministic signed feature hashing over words and bigrams.

    This is an offline stand-in for a provider embedding model. It is useful
    for exercising the semantic splitter's mechanics: sentence windows that
    share vocabulary land near each other; a topic shift moves away.
    """

    def __init__(self, dimensions: int = 256) -> None:
        if dimensions <= 0:
            raise ValueError("dimensions must be positive")
        self.dimensions = dimensions

    @staticmethod
    def _stable_int(value: str) -> int:
        return int.from_bytes(hashlib.sha256(value.encode("utf-8")).digest()[:8], "big")

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        terms = content_terms(text)
        features = list(terms)
        features += [f"{a}_{b}" for a, b in zip(terms, terms[1:])]
        for feature in features:
            index = self._stable_int("f:" + feature) % self.dimensions
            sign = 1.0 if self._stable_int("s:" + feature) % 2 == 0 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector] if norm else vector


def _mean_vectors(vectors: Sequence[Sequence[float]]) -> list[float]:
    if not vectors:
        return []
    return [sum(values) / len(vectors) for values in zip(*vectors)]


def _percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * fraction))))
    return ordered[position]


def semantic_chunks(
    text: str,
    doc_id: str = "doc",
    encoder: HashingEncoder | None = None,
    max_chars: int = 1200,
    breakpoint_percentile: float = 0.75,
    window: int = 2,
) -> list[Chunk]:
    """Split where the topic changes, using sentence-window similarity.

    The algorithm is the one described in the Pinecone semantic-chunking
    tutorial: embed sentence groups, compare each group with its neighbour,
    and cut at the largest distribution gaps. A percentile makes the number
    of cuts a parameter rather than a magic threshold. A max-chars guard is
    still required: semantic similarity cannot be allowed to produce a chunk
    that exceeds the embedding model's input window.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if not 0.0 <= breakpoint_percentile <= 1.0:
        raise ValueError("breakpoint_percentile must be in [0, 1]")
    if window < 1:
        raise ValueError("window must be >= 1")
    encoder = encoder or HashingEncoder()
    spans = sentence_spans(text)
    if len(spans) <= 2:
        pieces: list[str] = []
        for _, _, sentence in spans:
            if len(sentence) <= max_chars:
                pieces.append(sentence)
            else:
                pieces.extend(
                    sentence[offset : offset + max_chars]
                    for offset in range(0, len(sentence), max_chars)
                )
        return _make_chunks(
            text,
            pieces or [text],
            doc_id,
            "semantic",
            lambda _index, piece: {
                "breakpoints": 0,
                "max_chars": max_chars,
                "hard_split": len(piece) >= max_chars
                and not piece.rstrip().endswith((".", "!", "?")),
            },
        )

    vectors = [encoder.embed(span[2]) for span in spans]
    distances: list[float] = []
    for index in range(1, len(spans)):
        left = _mean_vectors(vectors[max(0, index - window) : index])
        right = _mean_vectors(vectors[index : min(len(vectors), index + window)])
        distances.append(1.0 - cosine(left, right))
    threshold = _percentile(distances, breakpoint_percentile)
    # If every distance is zero (repeated text), no semantic breakpoint is
    # better than cutting at an arbitrary sentence.
    breakpoints = {
        index + 1
        for index, distance in enumerate(distances)
        if distgreater_zero(distance) and distance >= threshold
    }

    pieces: list[str] = []
    current: list[str] = []
    current_len = 0
    for index, (_, _, sentence) in enumerate(spans):
        if len(sentence) > max_chars:
            if current:
                pieces.append("".join(current))
                current = []
                current_len = 0
            for offset in range(0, len(sentence), max_chars):
                pieces.append(sentence[offset : offset + max_chars])
            continue
        if current and (index in breakpoints or current_len + len(sentence) > max_chars):
            pieces.append("".join(current))
            current = []
            current_len = 0
        current.append(sentence)
        current_len += len(sentence)
    if current:
        pieces.append("".join(current))

    return _make_chunks(
        text,
        pieces,
        doc_id,
        "semantic",
        lambda _index, piece: {
            "breakpoints": len(breakpoints),
            "threshold": round(threshold, 6),
            "max_chars": max_chars,
            "hard_split": len(piece) > max_chars,
        },
    )


def distgreater_zero(value: float) -> bool:
    """Tiny named helper keeps the breakpoint comprehension readable."""
    return value > 1e-12


# ---------------------------------------------------------------------------
# 4. Structural / Markdown chunks
# ---------------------------------------------------------------------------

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass(frozen=True)
class _Section:
    start: int
    end: int
    heading: str
    heading_path: str
    body: str


def _sections(text: str) -> list[_Section]:
    """Split Markdown at headings outside fences; retain heading paths."""
    lines = text.splitlines(keepends=True)
    starts: list[int] = []
    offsets: list[int] = []
    offset = 0
    inside_fence = False
    fence_marker = ""
    for line in lines:
        starts.append(offset)
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            marker = stripped[:3]
            if not inside_fence:
                inside_fence, fence_marker = True, marker
            elif marker == fence_marker:
                inside_fence = False
        offsets.append(offset + len(line))
        offset += len(line)

    section_starts: list[tuple[int, int, str]] = []
    if not lines:
        return []
    current_path: list[str] = []
    first_heading_found = False
    for line_index, line in enumerate(lines):
        heading = _HEADING_RE.match(line.rstrip("\r\n"))
        # We need to know whether this heading is inside a fence. Re-scan is
        # cheap for the sizes in this lab and avoids a second parser.
        if heading and not _line_inside_fence(lines, line_index):
            first_heading_found = True
            level = len(heading.group(1))
            title = heading.group(2).strip()
            current_path = current_path[: level - 1] + [title]
            section_starts.append((line_index, starts[line_index], " > ".join(current_path)))
    if not first_heading_found:
        return [
            _Section(
                start=0,
                end=len(text),
                heading="",
                heading_path="(untitled)",
                body=text,
            )
        ]

    sections: list[_Section] = []
    for position, (line_index, start, path) in enumerate(section_starts):
        next_start = (
            section_starts[position + 1][1] if position + 1 < len(section_starts) else len(text)
        )
        heading_line = lines[line_index]
        body_start = start + len(heading_line)
        sections.append(
            _Section(
                start=start,
                end=next_start,
                heading=heading_line,
                heading_path=path,
                body=text[body_start:next_start],
            )
        )
    # Content before the first heading (if any) is its own section.
    if section_starts and section_starts[0][1] > 0:
        prefix = text[: section_starts[0][1]]
        if prefix.strip():
            sections.insert(
                0,
                _Section(start=0, end=section_starts[0][1], heading="", heading_path="(top)", body=prefix),
            )
    return sections


def _line_inside_fence(lines: Sequence[str], target: int) -> bool:
    inside = False
    marker = ""
    for index, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            current = stripped[:3]
            if not inside:
                inside, marker = True, current
            elif current == marker:
                inside = False
        if index == target:
            return inside
    return inside


def _blocks(body: str, base_offset: int) -> list[tuple[int, int, str, str]]:
    """Split a section body into prose, table, and fenced-code blocks."""
    lines = body.splitlines(keepends=True)
    blocks: list[tuple[int, int, str, str]] = []
    index = 0
    offset = base_offset
    while index < len(lines):
        line = lines[index]
        start = offset
        if not line.strip():
            offset += len(line)
            index += 1
            continue
        if _is_fence(line):
            marker = line.strip()[:3]
            piece = [line]
            offset += len(line)
            index += 1
            while index < len(lines):
                piece.append(lines[index])
                offset += len(lines[index])
                if lines[index].strip().startswith(marker):
                    index += 1
                    break
                index += 1
            blocks.append((start, offset, "".join(piece), "code"))
            continue
        if _is_table_line(line):
            piece = [line]
            offset += len(line)
            index += 1
            while index < len(lines) and (
                _is_table_line(lines[index]) or not lines[index].strip()
            ):
                piece.append(lines[index])
                offset += len(lines[index])
                index += 1
            blocks.append((start, offset, "".join(piece).rstrip() + "\n", "table"))
            continue
        piece = [line]
        offset += len(line)
        index += 1
        while index < len(lines) and lines[index].strip() and not _is_fence(lines[index]) and not _is_table_line(lines[index]):
            piece.append(lines[index])
            offset += len(lines[index])
            index += 1
        blocks.append((start, offset, "".join(piece), "prose"))
    return blocks


def _kind_for(blocks: Sequence[tuple[int, int, str, str]]) -> str:
    kinds = {block[3] for block in blocks}
    if "table" in kinds and "code" in kinds:
        return "mixed"
    if "table" in kinds:
        return "table"
    if "code" in kinds:
        return "code"
    return "prose"


def structural_chunks(
    text: str,
    doc_id: str = "doc",
    max_chars: int = 1200,
) -> list[Chunk]:
    """Markdown-aware chunking: headings, complete tables, complete fences.

    A heading starts a section. Small sections stay whole. A large section is
    packed from its natural blocks; prose may recurse at sentence/word
    boundaries, but a table or fenced code block is never cut. The heading
    path is attached as metadata to every chunk in the section.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if not text:
        return []

    chunks: list[Chunk] = []
    for section in _sections(text):
        blocks = _blocks(section.body, section.start + len(section.heading))
        if not blocks:
            if section.heading.strip():
                piece = section.heading
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc_id}:structural:{len(chunks):02d}",
                        doc_id=doc_id,
                        text=piece,
                        start=section.start,
                        end=section.end,
                        strategy="structural",
                        metadata={
                            "heading_path": section.heading_path,
                            "kind": "prose",
                        },
                    )
                )
            continue

        # Pack blocks greedily. A table/code block is atomic even when it is
        # over budget; that is an intentional oversize exception, not a cut.
        group: list[tuple[int, int, str, str]] = []
        group_len = len(section.heading)

        def flush() -> None:
            nonlocal group, group_len
            if not group:
                return
            first_start = min(block[0] for block in group)
            last_end = max(block[1] for block in group)
            prefix = section.heading if first_start >= section.start + len(section.heading) else ""
            # Include the heading in the first chunk of each section so the
            # retrieved text is self-describing; later chunks rely on
            # metadata and the section boundary.
            if not chunks or chunks[-1].metadata.get("heading_path") != section.heading_path:
                prefix = section.heading
            body = "".join(block[2] for block in group)
            piece = prefix + body if prefix and not body.startswith(prefix) else body
            chunk_text = piece
            if not chunk_text.strip():
                group, group_len = [], 0
                return
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}:structural:{len(chunks):02d}",
                    doc_id=doc_id,
                    text=chunk_text,
                    start=section.start if prefix else first_start,
                    end=last_end,
                    strategy="structural",
                    metadata={
                        "heading_path": section.heading_path,
                        "kind": _kind_for(group),
                        "oversize": len(body) > max_chars,
                    },
                )
            )
            group, group_len = [], 0

        for block in blocks:
            block_start, block_end, block_text, block_kind = block
            if not block_text.strip():
                continue
            if block_kind in {"table", "code"}:
                if group:
                    flush()
                group = [block]
                group_len = len(block_text)
                flush()
                continue
            if group and group_len + len(block_text) > max_chars:
                flush()
            if len(block_text) > max_chars:
                if group:
                    flush()
                pieces = _merge_pieces(
                    _recursive_split(block_text, max_chars, DEFAULT_SEPARATORS),
                    max_chars,
                )
                for piece in pieces:
                    start = block_start + block_text.find(piece)
                    chunks.append(
                        Chunk(
                            chunk_id=f"{doc_id}:structural:{len(chunks):02d}",
                            doc_id=doc_id,
                            text=piece,
                            start=start,
                            end=start + len(piece),
                            strategy="structural",
                            metadata={
                                "heading_path": section.heading_path,
                                "kind": "prose",
                                "hard_split": True,
                            },
                        )
                    )
                continue
            group.append(block)
            group_len += len(block_text)
        flush()
    return chunks


# ---------------------------------------------------------------------------
# Retrieval held constant: BM25
# ---------------------------------------------------------------------------


class BM25:
    """A small Okapi BM25 implementation used for fair chunking comparisons."""

    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self.term_frequencies: list[dict[str, int]] = []
        self.lengths: list[int] = []
        self.df: dict[str, int] = {}
        for chunk in self.chunks:
            terms = content_terms(chunk.text)
            counts: dict[str, int] = {}
            for term in terms:
                counts[term] = counts.get(term, 0) + 1
            self.term_frequencies.append(counts)
            self.lengths.append(len(terms))
            for term in counts:
                self.df[term] = self.df.get(term, 0) + 1
        self.avgdl = sum(self.lengths) / len(self.lengths) if self.lengths else 0.0
        self.idf = {
            term: math.log(1.0 + (len(self.chunks) - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in self.df.items()
        }

    def score(self, query: str, index: int) -> float:
        terms = content_terms(query)
        if not terms or not self.chunks or self.avgdl == 0:
            return 0.0
        counts = self.term_frequencies[index]
        length = self.lengths[index]
        score = 0.0
        for term in terms:
            frequency = counts.get(term, 0)
            if not frequency:
                continue
            denominator = frequency + self.k1 * (1.0 - self.b + self.b * length / self.avgdl)
            score += self.idf.get(term, 0.0) * frequency * (self.k1 + 1.0) / denominator
        return score

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        scored = [
            (chunk, self.score(query, index))
            for index, chunk in enumerate(self.chunks)
        ]
        scored.sort(key=lambda item: (-item[1], item[0].chunk_id))
        return [(chunk, score) for chunk, score in scored[:k] if score > 0.0]


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Query:
    query_id: str
    text: str
    doc_id: str
    required_terms: tuple[str, ...]
    kind: str = "factoid"


@dataclass
class QueryOutcome:
    query_id: str
    rank: int | None
    hit: bool
    top_chunk: str | None
    top_score: float


@dataclass
class EvalResult:
    strategy: str
    size: int
    chunk_count: int
    avg_tokens: float
    p95_tokens: int
    hit_rate: float
    mrr: float
    mid_sentence_cuts: int
    table_cuts: int
    broken_fences: int
    outcomes: list[QueryOutcome]

    def row(self) -> str:
        return (
            f"{self.strategy:<11} {self.size:>5} {self.chunk_count:>6} "
            f"{self.avg_tokens:>7.1f} {self.p95_tokens:>6} {self.hit_rate:>8.3f} "
            f"{self.mrr:>6.3f} {self.mid_sentence_cuts:>7} {self.table_cuts:>5} "
            f"{self.broken_fences:>6}"
        )


def _contains_required(chunk: Chunk, query: Query) -> bool:
    if chunk.doc_id != query.doc_id:
        return False
    lowered = chunk.text.lower()
    return all(term.lower() in lowered for term in query.required_terms)


def evaluate(
    docs: dict[str, str],
    queries: Sequence[Query],
    strategy: str,
    size: int,
    encoder: HashingEncoder | None = None,
    k: int = 5,
) -> EvalResult:
    chunks: list[Chunk] = []
    for doc_id, text in docs.items():
        if strategy == "fixed":
            chunks.extend(fixed_chunks(text, doc_id, max_chars=size))
        elif strategy == "recursive":
            chunks.extend(recursive_chunks(text, doc_id, max_chars=size))
        elif strategy == "semantic":
            chunks.extend(semantic_chunks(text, doc_id, encoder=encoder, max_chars=size))
        elif strategy == "structural":
            chunks.extend(structural_chunks(text, doc_id, max_chars=size))
        else:
            raise ValueError(f"unknown strategy {strategy!r}")

    index = BM25(chunks)
    outcomes: list[QueryOutcome] = []
    hits = 0
    reciprocal_rank = 0.0
    for query in queries:
        results = index.search(query.text, k=k)
        rank: int | None = None
        for position, (chunk, _score) in enumerate(results, start=1):
            if _contains_required(chunk, query):
                rank = position
                break
        if rank is not None:
            hits += 1
            reciprocal_rank += 1.0 / rank
        outcomes.append(
            QueryOutcome(
                query_id=query.query_id,
                rank=rank,
                hit=rank is not None,
                top_chunk=results[0][0].chunk_id if results else None,
                top_score=results[0][1] if results else 0.0,
            )
        )
    sizes = [len(chunk.text) for chunk in chunks]
    tokens = sorted(chunk.token_estimate for chunk in chunks)
    p95 = tokens[min(len(tokens) - 1, int(round(0.95 * (len(tokens) - 1))))] if tokens else 0
    return EvalResult(
        strategy=strategy,
        size=size,
        chunk_count=len(chunks),
        avg_tokens=(sum(tokens) / len(tokens)) if tokens else 0.0,
        p95_tokens=p95,
        hit_rate=hits / len(queries) if queries else 0.0,
        mrr=reciprocal_rank / len(queries) if queries else 0.0,
        mid_sentence_cuts=sum(mid_sentence_cuts([c], docs[c.doc_id]) for c in chunks),
        table_cuts=table_cuts(chunks),
        broken_fences=broken_fences(chunks),
        outcomes=outcomes,
    )


def sweep(
    docs: dict[str, str],
    queries: Sequence[Query],
    sizes: Sequence[int] = (300, 600, 1200),
    strategies: Sequence[str] = ("fixed", "recursive", "semantic", "structural"),
) -> list[EvalResult]:
    encoder = HashingEncoder()
    results: list[EvalResult] = []
    for strategy in strategies:
        for size in sizes:
            results.append(evaluate(docs, queries, strategy, size, encoder=encoder))
    return results


# ---------------------------------------------------------------------------
# Sample corpus and query set
# ---------------------------------------------------------------------------

SAMPLE_DOCS: dict[str, str] = {
    "returns": """# Returns Handbook

## Standard return window

Standard returns are accepted within 30 days of delivery. The item must be unused and in its original packaging. Refunds go back to the original payment method within five business days after inspection at the returns center.

## Exclusions and special products

Sale items are final sale. Gift cards cannot be returned. Electronics follow the product-specific windows in the table below.

| Product | Window | Requirement |
|---|---|---|
| Laptops | 14 days | Charger included |
| Phones | 7 days | Activation lock removed |
| Headphones | 30 days | Hygiene seal intact |

The table is authoritative when a product row conflicts with the general 30-day rule.

## Damaged shipments

Report shipping damage within 48 hours of delivery. Photograph the box, the label, and the damaged item before opening the inner packaging. Carriers deny claims when photos do not show the original shipping label.

## International returns

International orders may be returned within 30 days, but the customer pays return shipping unless the item arrived damaged or the wrong item was shipped. Customs fees, import duties, and local taxes are not refundable. The returns center must receive the parcel within 14 days after the return label is issued. International returns require a commercial invoice inside the parcel.

## Exchanges

An exchange is processed as a return followed by a new order. The replacement item is not reserved until the returned item passes inspection. Customers who need a replacement quickly should place a new order and let the original return proceed in parallel. Price differences are charged or refunded at the time the replacement order is created.

## Refund timing

After inspection, the refund is issued to the original payment method. Card refunds appear within five to ten business days, depending on the issuer. Store credit is available immediately and does not expire. Bank transfers can take three additional business days because the finance team batches them on Tuesdays and Fridays.
""",
    "warranty": """# Limited Warranty

## Coverage period

The standard warranty covers manufacturing defects for 12 months from the delivery date. Batteries and consumable parts are covered for 6 months.

## What is excluded

Accidental damage, water damage, and normal wear are excluded. Repairs by an unauthorized technician void the warranty.

## How to claim

Open a support ticket with the order number and a description of the defect. A technician may request diagnostic logs before approving a replacement.

## Service options

The customer chooses repair, replacement, or a refund when the claim is approved. Repairs are completed by an authorized service partner within 10 business days after the device arrives. Replacements ship with the remaining warranty period, not a new 12-month term.

## Transferability

The warranty follows the device, not the original buyer. A gift recipient can use the original order number as proof of purchase. Refurbished devices carry a separate 90-day warranty. Proof of purchase is required for every claim.

## Warranty table

| Component | Coverage | Notes |
|---|---|---|
| Battery | 6 months | Capacity below 80 percent qualifies |
| Display | 12 months | Accidental cracks excluded |
| Charger | 90 days | Cable fraying is covered |

The table is a summary; the coverage period section controls if the two disagree.
""",
    "billing": """# Billing and Refunds

## Refund timing

A refund is issued after the warehouse finishes inspection. Card refunds appear within five to ten business days, depending on the issuer. Store credit is available immediately.

## Failed payments

When a card payment fails, the system retries three times over seven days. The account is suspended only after the final retry fails. Customers can update the payment method at any time.

## Invoices

Invoices are generated on the first day of each month. The invoice number uses the format INV-YYYY-NNNN.

## Dunning timeline

A failed payment enters a seven-day dunning window. The system retries on day one, day three, and day seven. The account remains active during the window. If the final retry fails, the account is suspended and the workspace becomes read-only. A successful payment restores access immediately.

## Tax and credit notes

Tax is calculated from the billing address at the time the invoice is issued. A credit note is generated when a refund changes the taxable amount. Customers should use the credit note, not the original invoice, when filing expenses. Tax identifiers are masked in support logs.

## Payment methods

The workspace can store one primary card and one backup card. When the primary card fails, the backup card is charged automatically. Removing the backup card does not cancel an in-flight retry. Finance recommends updating both cards before the expiration month.
""",
    "api": """# API Reference

## Error codes

| Code | Meaning | Retry? |
|---|---|---|
| ERR_42P01 | relation does not exist | no |
| ERR_429 | rate limit exceeded | yes, after Retry-After |
| ERR_503 | service unavailable | yes, with backoff |

## Idempotency

Write requests accept an Idempotency-Key header. Reusing the same key with the same body returns the original response instead of creating a duplicate.

## Rate limits

The public API allows 600 requests per minute per token. A rate-limited response uses HTTP 429 and includes a Retry-After header. Clients must honour both the seconds form and the HTTP-date form. Retries should use exponential backoff with jitter, and a client should stop after five attempts.

## Pagination

List endpoints use cursor pagination. The response contains a next_cursor value; clients must treat it as opaque and must not construct it. Page size defaults to 50 and is capped at 200. A cursor expires after 24 hours. Deleted records are omitted from later pages.

## Webhooks

Webhook deliveries are signed with HMAC-SHA256. The signature header contains a timestamp and a digest. Consumers should reject events older than five minutes to reduce replay risk. A failed delivery is retried six times with exponential backoff over 24 hours. Endpoints must be idempotent because the same event can be delivered more than once.

## Authentication

Requests use a bearer token. Tokens are scoped to a workspace and expire after 90 days. A revoked token returns HTTP 401. Service accounts can have multiple active tokens, which allows rotation without downtime. Never put a token in a URL query string.
""",
}

SAMPLE_QUERIES: tuple[Query, ...] = (
    Query(
        "q-standard-window",
        "How long do customers have to return a standard item?",
        "returns",
        ("30 days", "original packaging"),
    ),
    Query(
        "q-phone-window",
        "What is the return window and requirement for phones?",
        "returns",
        ("phones", "7 days", "activation lock"),
    ),
    Query(
        "q-exclusions",
        "Which items are excluded from the standard return policy?",
        "returns",
        ("sale items", "gift cards"),
    ),
    Query(
        "q-damage",
        "What should a customer do after a damaged shipment?",
        "returns",
        ("48 hours", "photograph", "shipping label"),
    ),
    Query(
        "q-battery",
        "How long is the warranty on batteries?",
        "warranty",
        ("batteries", "6 months"),
    ),
    Query(
        "q-refund",
        "When does a card refund appear after inspection?",
        "billing",
        ("five to ten business days", "inspection"),
    ),
    Query(
        "q-error",
        "Which error code means a relation does not exist?",
        "api",
        ("ERR_42P01", "relation does not exist"),
    ),
    Query(
        "q-idempotency",
        "How do I avoid creating a duplicate write request?",
        "api",
        ("Idempotency-Key", "duplicate"),
        "conceptual",
    ),
)


# ---------------------------------------------------------------------------
# Strategy choice and demo
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CorpusProfile:
    has_headings: bool
    has_tables: bool
    has_code: bool
    avg_doc_chars: float
    query_kind: str = "mixed"


def profile_corpus(docs: dict[str, str]) -> CorpusProfile:
    joined = "\n".join(docs.values())
    return CorpusProfile(
        has_headings=bool(re.search(r"^#{1,6}\s+", joined, re.MULTILINE)),
        has_tables=any(_is_table_line(line) for line in joined.splitlines()),
        has_code="```" in joined or "~~~" in joined,
        avg_doc_chars=sum(len(text) for text in docs.values()) / len(docs) if docs else 0.0,
    )


def recommend_chunking(profile: CorpusProfile) -> tuple[str, str]:
    """Return (strategy, reason), including the conditions that flip it."""
    if profile.has_tables or profile.has_code:
        return (
            "structural",
            "Tables/code need atomic boundaries; heading paths preserve citation context.",
        )
    if profile.query_kind == "broad-synthesis":
        return (
            "structural",
            "Broad questions need larger, section-level context, not sentence shards.",
        )
    if profile.has_headings:
        return (
            "recursive",
            "Headings exist but no tables/code; recursive paragraph/sentence packing is cheaper.",
        )
    return (
        "semantic",
        "Unstructured prose with vocabulary drift benefits from embedding-based boundaries; verify with a real model.",
    )


def print_results(results: Sequence[EvalResult]) -> None:
    print("strategy     size chunks avg_tok p95  hit@5    MRR   mid-cut table fence")
    for result in results:
        print(result.row())


def _demo() -> None:
    print("Topic 29 - chunking strategies compared on the same corpus")
    print(f"documents={len(SAMPLE_DOCS)} characters={sum(map(len, SAMPLE_DOCS.values()))}"
          f" (~{sum(estimate_tokens(text) for text in SAMPLE_DOCS.values())} tokens)")
    print()
    results = sweep(SAMPLE_DOCS, SAMPLE_QUERIES)
    print_results(results)
    print()
    best = sorted(results, key=lambda result: (-result.hit_rate, -result.mrr, result.chunk_count))[0]
    print(f"best by hit-rate/MRR on this fixture: {best.strategy} @ {best.size} chars")
    print()
    print("per-query ranks at the best setting:")
    for outcome in best.outcomes:
        print(f"  {outcome.query_id:<18} rank={outcome.rank} hit={outcome.hit} top={outcome.top_chunk}")
    print()
    profile = profile_corpus(SAMPLE_DOCS)
    strategy, reason = recommend_chunking(profile)
    print(f"recommendation: {strategy} - {reason}")
    print("flip conditions:")
    print("  - query mix shifts from factoid to broad synthesis -> larger structural/page chunks")
    print("  - corpus becomes unstructured prose -> test semantic or recursive")
    print("  - table/code content appears -> structural; fixed windows will sever it")
    print("  - embedding window shrinks -> re-run the size sweep; a semantic chunk can still overflow")


if __name__ == "__main__":
    _demo()
