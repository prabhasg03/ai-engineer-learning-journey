"""Pure domain models shared by discovery, chunking, ingestion, and retrieval.

These dataclasses contain no database or HTTP behaviour. Persistence maps them to rows explicitly.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class Document:
    """A normalised Markdown document discovered from the corpus."""

    doc_id: str
    title: str
    doc_type: str
    phase: int | None
    topic: int | None
    content_hash: str
    byte_size: int
    word_count: int
    line_count: int
    content: str = field(repr=False)
    source_commit: str = "unknown"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def manifest_entry(self) -> dict[str, Any]:
        """The document object used by ``corpus/manifest.schema.json``."""
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "phase": self.phase,
            "topic": self.topic,
            "doc_type": self.doc_type,
            "content_hash": self.content_hash,
            "byte_size": self.byte_size,
            "word_count": self.word_count,
            "line_count": self.line_count,
        }


@dataclass(frozen=True, slots=True)
class Chunk:
    """A structural slice of a document, before embedding."""

    chunk_id: str
    chunk_key: str
    doc_id: str
    ordinal: int
    heading_path: str
    content: str = field(repr=False)
    content_hash: str
    token_count: int
    char_count: int
    start_line: int
    end_line: int
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def oversized(self) -> bool:
        return bool(self.metadata.get("oversized", False))


@dataclass(frozen=True, slots=True)
class Manifest:
    """Deterministic corpus inventory at a commit and embedding profile."""

    schema_version: int
    generated_at: str
    source_commit: str
    profile_key: str
    root: str
    documents: tuple[Document, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "generated_at": self.generated_at,
            "source_commit": self.source_commit,
            "profile_key": self.profile_key,
            "root": self.root,
            "documents": [document.manifest_entry() for document in self.documents],
        }
