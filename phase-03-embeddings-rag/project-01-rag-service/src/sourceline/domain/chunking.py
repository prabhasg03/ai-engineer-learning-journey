"""Structural Markdown chunker.

The contract is in ``docs/ingestion.md`` §3:

* split at H2, then H3/H4, then blank-line paragraphs;
* pack to ~1,200 characters, cap at 1,800, overlap at most 150 characters (whole lines only);
* never split a fenced code block or a table unless the unit is oversized and flagged;
* every chunk's ``content`` is the exact source slice ``[start_line, end_line]``;
* chunk IDs are content-addressed and stable across unrelated edits.

The chunker is pure and deterministic. It never calls a tokenizer over the network and never writes
to the database.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from sourceline.config import Settings
from sourceline.domain.models import Chunk, Document
from sourceline.domain.tokens import count_tokens, ensure_embedding_limit
from sourceline.errors import ChunkingError

FENCE_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})")
HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
SLUG_RE = re.compile(r"[^a-z0-9]+")

# The verification contract (`docs/ingestion.md` §6) rejects any chunk above this unless it is
# flagged oversized. 1,800 characters is normally below it, but dense code/tables can tokenize
# higher, so the token count is the binding check.
MAX_CHUNK_TOKENS = 450


@dataclass(frozen=True, slots=True)
class ChunkingConfig:
    chunker_version: str = "markdown-h2-v1"
    target_chars: int = 1200
    overlap_chars: int = 150
    max_chars: int = 1800
    min_chars: int = 300
    tokenizer_encoding: str = "o200k_base"

    def __post_init__(self) -> None:
        if self.target_chars < 1:
            raise ChunkingError("target_chars must be positive.")
        if not 0 <= self.overlap_chars < self.target_chars:
            raise ChunkingError(
                "overlap_chars must be >= 0 and smaller than target_chars."
            )
        if self.target_chars > self.max_chars:
            raise ChunkingError("target_chars must not exceed max_chars.")
        if self.min_chars < 0:
            raise ChunkingError("min_chars must be >= 0.")

    @classmethod
    def from_settings(cls, settings: Settings) -> ChunkingConfig:
        return cls(
            chunker_version=settings.CHUNKER_VERSION,
            target_chars=settings.CHUNK_TARGET_CHARS,
            overlap_chars=settings.CHUNK_OVERLAP_CHARS,
            max_chars=settings.CHUNK_MAX_CHARS,
            tokenizer_encoding=settings.TOKENIZER_ENCODING,
        )


@dataclass(slots=True)
class _Section:
    level: int
    title: str | None
    heading_line: int | None
    body_start: int
    body_end: int
    heading_path: tuple[str, ...]
    parent: _Section | None = None
    children: list[_Section] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class _Segment:
    start_line: int
    end_line: int
    heading_path: tuple[str, ...]

    @property
    def parent_path(self) -> tuple[str, ...]:
        return self.heading_path[:-1]


@dataclass(frozen=True, slots=True)
class _Unit:
    start_line: int
    end_line: int
    heading_path: tuple[str, ...]
    from_split: bool
    metadata: dict[str, Any]

    @property
    def parent_path(self) -> tuple[str, ...]:
        return self.heading_path[:-1]


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
def parse_headings(lines: Sequence[str]) -> list[tuple[int, int, str]]:
    """Return ``(line, level, title)`` for ATX headings outside fenced code."""
    headings: list[tuple[int, int, str]] = []
    fence_char: str | None = None
    fence_length = 0
    for number, line in enumerate(lines, start=1):
        match = FENCE_RE.match(line)
        if fence_char is None:
            if match:
                marker = match.group(1)
                fence_char = marker[0]
                fence_length = len(marker)
                continue
            heading = HEADING_RE.match(line)
            if heading:
                headings.append(
                    (number, len(heading.group(1)), heading.group(2).strip())
                )
        else:
            if (
                match
                and match.group(1)[0] == fence_char
                and len(match.group(1)) >= fence_length
            ):
                fence_char = None
                fence_length = 0
    return headings


def _parse_sections(lines: Sequence[str]) -> tuple[_Section, list[_Section]]:
    headings = parse_headings(lines)
    line_count = len(lines)
    root = _Section(
        level=0,
        title=None,
        heading_line=None,
        body_start=1,
        body_end=line_count,
        heading_path=(),
    )
    if not headings:
        return root, []

    root.body_end = headings[0][0] - 1
    stack: list[_Section] = [root]
    sections: list[_Section] = []
    last: _Section = root
    for line_number, level, title in headings:
        if last is not root:
            last.body_end = line_number - 1
        while len(stack) > 1 and stack[-1].level >= level:
            stack.pop()
        parent = stack[-1]
        heading_path = parent.heading_path + (title,)
        section = _Section(
            level=level,
            title=title,
            heading_line=line_number,
            body_start=line_number + 1,
            body_end=line_count,
            heading_path=heading_path,
            parent=parent,
        )
        parent.children.append(section)
        sections.append(section)
        stack.append(section)
        last = section
    last.body_end = line_count
    return root, sections


def _preorder(root: _Section) -> Iterable[_Section]:
    yield root
    for child in root.children:
        yield from _preorder(child)


def _full_end(section: _Section) -> int:
    """End line of a section including all descendants."""
    end = section.body_end
    for child in section.children:
        end = max(end, _full_end(child))
    return end


def _trim(lines: Sequence[str], start: int, end: int) -> tuple[int, int]:
    while start <= end and not lines[start - 1].strip():
        start += 1
    while end >= start and not lines[end - 1].strip():
        end -= 1
    return start, end


def _text(lines: Sequence[str], start: int, end: int) -> str:
    if start > end:
        return ""
    return "\n".join(lines[start - 1 : end])


def _length(lines: Sequence[str], start: int, end: int) -> int:
    return len(_text(lines, start, end))


# ---------------------------------------------------------------------------
# Atomic spans
# ---------------------------------------------------------------------------
def _code_spans(lines: Sequence[str]) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    index = 1
    total = len(lines)
    while index <= total:
        match = FENCE_RE.match(lines[index - 1])
        if not match:
            index += 1
            continue
        marker = match.group(1)
        char = marker[0]
        length = len(marker)
        end = index + 1
        while end <= total:
            closing = FENCE_RE.match(lines[end - 1])
            if (
                closing
                and closing.group(1)[0] == char
                and len(closing.group(1)) >= length
            ):
                break
            end += 1
        spans.append((index, min(end, total)))
        index = min(end, total) + 1
    return spans


def _table_spans(
    lines: Sequence[str], code_spans: Sequence[tuple[int, int]]
) -> list[tuple[int, int]]:
    in_code: set[int] = set()
    for start, end in code_spans:
        in_code.update(range(start, end + 1))

    spans: list[tuple[int, int]] = []
    index = 1
    total = len(lines)
    while index <= total:
        if index in in_code or "|" not in lines[index - 1]:
            index += 1
            continue
        if index + 1 > total or index + 1 in in_code:
            index += 1
            continue
        if not _is_table_separator(lines[index]):
            index += 1
            continue
        end = index + 2
        while (
            end <= total
            and end not in in_code
            and lines[end - 1].strip()
            and "|" in lines[end - 1]
        ):
            end += 1
        spans.append((index, end - 1))
        index = end
    return spans


def _is_table_separator(line: str) -> bool:
    stripped = line.strip()
    if "-" not in stripped or "|" not in stripped:
        return False
    return bool(re.fullmatch(r"\|?[\s:|-]+\|?", stripped))


def _blocks(
    lines: Sequence[str],
    start: int,
    end: int,
    spans: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    span_at = {span_start: span_end for span_start, span_end in spans}
    blocks: list[tuple[int, int]] = []
    index = start
    while index <= end:
        if index in span_at:
            span_end = min(span_at[index], end)
            blocks.append((index, span_end))
            index = span_end + 1
            continue
        if not lines[index - 1].strip():
            index += 1
            continue
        block_end = index
        while (
            block_end <= end
            and lines[block_end - 1].strip()
            and (block_end not in span_at or block_end == index)
        ):
            if block_end > index:
                heading = HEADING_RE.match(lines[block_end - 1])
                if heading and len(heading.group(1)) >= 3:
                    break
            block_end += 1
        blocks.append((index, block_end - 1))
        index = block_end
    return blocks


def _hard_split(
    lines: Sequence[str], start: int, end: int, max_chars: int
) -> list[tuple[int, int]]:
    parts: list[tuple[int, int]] = []
    part_start = start
    part_end = start
    while part_end <= end:
        candidate = _length(lines, part_start, part_end)
        if candidate > max_chars and part_end > part_start:
            parts.append((part_start, part_end - 1))
            part_start = part_end
            continue
        part_end += 1
    if part_start <= end:
        parts.append((part_start, end))
    return parts


def _split_atomic(
    lines: Sequence[str],
    start: int,
    end: int,
    max_chars: int,
    *,
    prefer_blank_lines: bool,
) -> list[tuple[int, int]]:
    if prefer_blank_lines:
        cuts: list[tuple[int, int]] = []
        block_start = start
        for line_number in range(start, end + 1):
            if not lines[line_number - 1].strip():
                if block_start <= line_number - 1:
                    cuts.append((block_start, line_number - 1))
                block_start = line_number + 1
        if block_start <= end:
            cuts.append((block_start, end))
        if cuts:
            parts: list[tuple[int, int]] = []
            for cut_start, cut_end in cuts:
                if _length(lines, cut_start, cut_end) > max_chars:
                    parts.extend(_hard_split(lines, cut_start, cut_end, max_chars))
                else:
                    parts.append((cut_start, cut_end))
            return parts
    return _hard_split(lines, start, end, max_chars)


# ---------------------------------------------------------------------------
# Overlap and merging
# ---------------------------------------------------------------------------
def _inside_span(line: int, spans: Sequence[tuple[int, int]]) -> bool:
    return any(start <= line <= end for start, end in spans)


def _overlap_start(
    lines: Sequence[str],
    previous_start: int,
    previous_end: int,
    current_start: int,
    overlap_chars: int,
    spans: Sequence[tuple[int, int]],
) -> int:
    if overlap_chars <= 0 or previous_end >= current_start:
        return current_start
    if _inside_span(previous_end, spans) or _inside_span(current_start, spans):
        return current_start

    total = 0
    candidate = previous_end + 1
    for line_number in range(previous_end, previous_start - 1, -1):
        addition = len(lines[line_number - 1]) + (1 if total else 0)
        if total + addition > overlap_chars:
            break
        total += addition
        candidate = line_number
    if candidate > previous_end:
        return current_start
    if not any(
        lines[line_number - 1].strip()
        for line_number in range(candidate, previous_end + 1)
    ):
        return current_start
    return candidate


def _spans_intersect(spans: Sequence[tuple[int, int]], start: int, end: int) -> bool:
    return any(
        not (span_end < start or span_start > end) for span_start, span_end in spans
    )


def _merge_units(
    lines: Sequence[str],
    units: list[_Unit],
    config: ChunkingConfig,
    spans: Sequence[tuple[int, int]],
) -> list[_Unit]:
    merged: list[_Unit] = []
    for unit in units:
        if merged:
            previous = merged[-1]
            same_parent = previous.parent_path == unit.parent_path
            previous_small = (
                _length(lines, previous.start_line, previous.end_line)
                < config.min_chars
            )
            unit_small = (
                _length(lines, unit.start_line, unit.end_line) < config.min_chars
            )
            combined = _length(lines, previous.start_line, unit.end_line)
            boundary_clear = not _spans_intersect(
                spans, previous.end_line, unit.start_line
            )
            if (
                not previous.from_split
                and not unit.from_split
                and same_parent
                and (previous_small or unit_small)
                and combined <= config.max_chars
                and boundary_clear
            ):
                merged[-1] = _Unit(
                    start_line=previous.start_line,
                    end_line=unit.end_line,
                    heading_path=previous.heading_path,
                    from_split=False,
                    metadata=dict(previous.metadata),
                )
                continue
        merged.append(unit)

    if len(merged) >= 2:
        last = merged[-1]
        previous = merged[-2]
        if (
            not last.from_split
            and not previous.from_split
            and last.parent_path == previous.parent_path
            and _length(lines, last.start_line, last.end_line) < config.min_chars
            and _length(lines, previous.start_line, last.end_line) <= config.max_chars
            and not _spans_intersect(spans, previous.end_line, last.start_line)
        ):
            merged[-2] = _Unit(
                start_line=previous.start_line,
                end_line=last.end_line,
                heading_path=previous.heading_path,
                from_split=False,
                metadata=dict(previous.metadata),
            )
            merged.pop()
    return merged


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def slugify(value: str) -> str:
    slug = SLUG_RE.sub("-", value.lower()).strip("-")
    return slug or "section"


def _segments(lines: Sequence[str], document: Document) -> list[_Segment]:
    """Build primary chunks at H2 boundaries.

    An H2 section (including its H3/H4 children) is the unit that is packed. Only an oversized H2 is
    split at H3/H4 and then paragraph boundaries. This matches the ~1,200-character target and the
    blueprint's expected 300–380 chunks for the curriculum corpus.
    """
    root, sections = _parse_sections(lines)
    if not sections:
        start, end = _trim(lines, 1, len(lines))
        if start <= end:
            return [_Segment(start, end, (document.title,))]
        return []

    candidates: list[tuple[int, int, tuple[str, ...], int | None]] = []
    first_heading = min(
        section.heading_line for section in sections if section.heading_line is not None
    )
    start, end = _trim(lines, 1, first_heading - 1)
    if start <= end:
        candidates.append((start, end, (document.title,), None))

    h1s = [section for section in sections if section.level == 1]
    h2s = [section for section in sections if section.level == 2]

    if h2s:
        for h1 in h1s:
            if h1.children:
                intro_end = (h1.children[0].heading_line or h1.body_start) - 1
                heading_line = None
            else:
                intro_end = _full_end(h1)
                heading_line = h1.heading_line
            candidates.append((h1.body_start, intro_end, h1.heading_path, heading_line))
        for h2 in h2s:
            candidates.append(
                (h2.body_start, _full_end(h2), h2.heading_path, h2.heading_line)
            )
    elif h1s:
        for h1 in h1s:
            candidates.append(
                (h1.body_start, _full_end(h1), h1.heading_path, h1.heading_line)
            )
    else:
        for section in sections:
            if section.parent is root:
                candidates.append(
                    (
                        section.body_start,
                        _full_end(section),
                        section.heading_path,
                        section.heading_line,
                    )
                )

    candidates.sort(key=lambda item: item[0])
    segments: list[_Segment] = []
    pending_heading_lines: list[int] = []
    for start_line, end_line, heading_path, heading_line in candidates:
        start_line, end_line = _trim(lines, start_line, end_line)
        if start_line > end_line:
            if heading_line is not None:
                pending_heading_lines.append(heading_line)
            continue
        if pending_heading_lines:
            start_line = min(start_line, min(pending_heading_lines))
            pending_heading_lines.clear()
        segments.append(
            _Segment(
                start_line=start_line,
                end_line=end_line,
                heading_path=heading_path or (document.title,),
            )
        )
    return segments


def _units_for_segment(
    lines: Sequence[str],
    segment: _Segment,
    config: ChunkingConfig,
    code_spans: Sequence[tuple[int, int]],
    table_spans: Sequence[tuple[int, int]],
) -> list[_Unit]:
    atomic = [
        span
        for span in (*code_spans, *table_spans)
        if span[0] >= segment.start_line and span[1] <= segment.end_line
    ]
    if _length(lines, segment.start_line, segment.end_line) <= config.max_chars:
        return [
            _Unit(
                start_line=segment.start_line,
                end_line=segment.end_line,
                heading_path=segment.heading_path,
                from_split=False,
                metadata={},
            )
        ]

    blocks = _blocks(lines, segment.start_line, segment.end_line, atomic)
    expanded: list[tuple[int, int, dict[str, Any]]] = []
    for block_start, block_end in blocks:
        if _length(lines, block_start, block_end) <= config.max_chars:
            expanded.append((block_start, block_end, {}))
            continue
        is_code = any(
            code_start <= block_start <= code_end for code_start, code_end in code_spans
        )
        parts = _split_atomic(
            lines,
            block_start,
            block_end,
            config.max_chars,
            prefer_blank_lines=is_code,
        )
        for part_start, part_end in parts:
            expanded.append(
                (
                    part_start,
                    part_end,
                    {"oversized": True, "part_of_code": is_code},
                )
            )

    packed: list[tuple[int, int, dict[str, Any]]] = []
    current: list[tuple[int, int, dict[str, Any]]] = []
    for block in expanded:
        if not current:
            current = [block]
            continue
        # The target is soft and the hard cap is binding: adding the next whole block is allowed
        # anywhere up to `max_chars`. Stopping exactly at `target_chars` would leave many
        # under-filled chunks whenever two adjacent blocks are ~700 characters each.
        if _length(lines, current[0][0], block[1]) <= config.max_chars:
            current.append(block)
        else:
            packed.append((current[0][0], current[-1][1], _merge_metadata(current)))
            current = [block]
    if current:
        packed.append((current[0][0], current[-1][1], _merge_metadata(current)))

    units: list[_Unit] = []
    for index, (part_start, part_end, metadata) in enumerate(packed):
        if index > 0:
            previous_start, previous_end, _ = packed[index - 1]
            original_start = part_start
            overlap_start = _overlap_start(
                lines,
                previous_start,
                previous_end,
                part_start,
                config.overlap_chars,
                atomic,
            )
            if overlap_start < part_start:
                overlap_chars = _length(lines, overlap_start, original_start - 1)
                part_start = overlap_start
                metadata = {**metadata, "overlap_chars": overlap_chars}
        if _length(lines, part_start, part_end) > config.max_chars:
            metadata = {**metadata, "oversized": True}
        units.append(
            _Unit(
                start_line=part_start,
                end_line=part_end,
                heading_path=segment.heading_path,
                from_split=True,
                metadata=metadata,
            )
        )
    return units


def _merge_metadata(
    blocks: Sequence[tuple[int, int, dict[str, Any]]],
) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for _start, _end, metadata in blocks:
        for key, value in metadata.items():
            if key == "oversized":
                merged[key] = bool(merged.get(key)) or bool(value)
            elif key == "part_of_code":
                merged[key] = bool(merged.get(key)) or bool(value)
            else:
                merged[key] = value
    return merged


def chunk_document(
    document: Document,
    config: ChunkingConfig | None = None,
) -> list[Chunk]:
    """Chunk one document into content-addressed, line-exact pieces."""
    config = config or ChunkingConfig()
    lines = document.content.split("\n")
    segments = _segments(lines, document)
    code_spans = _code_spans(lines)
    table_spans = _table_spans(lines, code_spans)
    atomic = [*code_spans, *table_spans]

    units: list[_Unit] = []
    for segment in segments:
        units.extend(
            _units_for_segment(lines, segment, config, code_spans, table_spans)
        )
    units = _merge_units(lines, units, config, atomic)

    chunks: list[Chunk] = []
    occurrences: dict[tuple[str, str], int] = {}
    ordinal = 0
    for unit in units:
        content = _text(lines, unit.start_line, unit.end_line)
        if not content.strip():
            continue
        heading_path = " > ".join(unit.heading_path) or document.title
        key = (heading_path, content)
        occurrence = occurrences.get(key, 0)
        occurrences[key] = occurrence + 1
        chunk_id = (
            "c_"
            + hashlib.sha256(
                f"{document.doc_id}\x1f{heading_path}\x1f{content}\x1f{occurrence}".encode()
            ).hexdigest()[:24]
        )
        token_count = count_tokens(content, config.tokenizer_encoding)
        if token_count == 0:
            continue
        ensure_embedding_limit(content, encoding_name=config.tokenizer_encoding)
        metadata = dict(unit.metadata)
        if token_count > MAX_CHUNK_TOKENS:
            metadata["oversized"] = True
            metadata.setdefault("oversized_reason", "token_count")
        expected = "\n".join(lines[unit.start_line - 1 : unit.end_line])
        if content != expected:
            raise ChunkingError(
                f"Line slice mismatch for {document.doc_id} "
                f"[{unit.start_line},{unit.end_line}]"
            )
        chunks.append(
            Chunk(
                chunk_id=chunk_id,
                chunk_key=f"{slugify(unit.heading_path[-1] if unit.heading_path else document.title)}#{ordinal}",
                doc_id=document.doc_id,
                ordinal=ordinal,
                heading_path=heading_path,
                content=content,
                content_hash=hashlib.sha256(content.encode("utf-8")).hexdigest(),
                token_count=token_count,
                char_count=len(content),
                start_line=unit.start_line,
                end_line=unit.end_line,
                metadata=metadata,
            )
        )
        ordinal += 1
    return chunks


def chunk_documents(
    documents: Iterable[Document],
    config: ChunkingConfig | None = None,
) -> dict[str, list[Chunk]]:
    resolved = config or ChunkingConfig()
    return {
        document.doc_id: chunk_document(document, resolved) for document in documents
    }


def build_embedding_text(document: Document, chunk: Chunk) -> str:
    """Breadcrumb + content, used only as the embedding input."""
    prefix = chunk.heading_path or document.title
    if document.phase is not None:
        prefix = f"Phase {document.phase} > {prefix}"
    return f"{prefix}\n\n{chunk.content}"


def _percentile(values: Sequence[int], fraction: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * fraction)))
    return ordered[index]


def chunking_report(
    documents: Iterable[Document], config: ChunkingConfig | None = None
) -> dict[str, Any]:
    resolved = config or ChunkingConfig()
    document_list = list(documents)
    per_document = chunk_documents(document_list, resolved)
    chunks = [chunk for group in per_document.values() for chunk in group]
    token_counts = [chunk.token_count for chunk in chunks]
    return {
        "documents": len(document_list),
        "chunks": len(chunks),
        "words": sum(document.word_count for document in document_list),
        "characters": sum(chunk.char_count for chunk in chunks),
        "oversized": sum(1 for chunk in chunks if chunk.oversized),
        "p50_tokens": _percentile(token_counts, 0.50),
        "p95_tokens": _percentile(token_counts, 0.95),
        "max_tokens": max(token_counts, default=0),
    }
