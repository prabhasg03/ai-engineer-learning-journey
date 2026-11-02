from __future__ import annotations

import hashlib

from sourceline.domain.chunking import (
    MAX_CHUNK_TOKENS,
    ChunkingConfig,
    build_embedding_text,
    chunk_document,
    chunking_report,
)
from sourceline.domain.corpus import document_metadata, normalize_text
from sourceline.domain.models import Document


def make_document(
    text: str,
    *,
    doc_id: str = "phase-03-embeddings-rag/topic-99-test/notes.md",
) -> Document:
    content = normalize_text(text.encode("utf-8"))
    metadata = document_metadata(content)
    encoded = content.encode("utf-8")
    return Document(
        doc_id=doc_id,
        title=metadata["h1"] or "Test",
        doc_type="notes",
        phase=3,
        topic=99,
        content_hash=hashlib.sha256(encoded).hexdigest(),
        byte_size=len(encoded),
        word_count=len(content.split()),
        line_count=max(1, len(content.splitlines())),
        content=content,
        source_commit="test",
        metadata=metadata,
    )


def assert_slices(document: Document, chunks) -> None:
    lines = document.content.split("\n")
    for chunk in chunks:
        assert "\n".join(lines[chunk.start_line - 1 : chunk.end_line]) == chunk.content


def test_every_fixture_chunk_slice_equals_content(fixture_documents):
    for document in fixture_documents:
        chunks = chunk_document(document)
        assert chunks
        assert_slices(document, chunks)


def test_h2_sections_become_chunks_with_heading_paths(fixture_documents):
    document = next(d for d in fixture_documents if d.topic == 25)
    chunks = chunk_document(document)
    hnsw = next(
        chunk for chunk in chunks if "HNSW builds a multi-layer" in chunk.content
    )
    assert "Topic 25 — pgvector" in hnsw.heading_path
    assert "1. HNSW basics" in hnsw.heading_path


def test_fenced_code_is_never_split(fixture_documents):
    document = next(d for d in fixture_documents if d.topic == 25)
    chunks = chunk_document(document)
    code_chunk = next(chunk for chunk in chunks if "def search" in chunk.content)
    assert code_chunk.content.count("```") >= 2
    assert "return connection.execute" in code_chunk.content
    assert "```python" in code_chunk.content
    for chunk in chunks:
        if "```python" in chunk.content:
            assert chunk.content.count("```") >= 2


def test_table_rows_are_not_split(fixture_documents):
    document = next(d for d in fixture_documents if d.topic == 25)
    chunks = chunk_document(document)
    table_chunk = next(
        chunk for chunk in chunks if "| Index | Recall |" in chunk.content
    )
    assert "| IVFFlat | medium |" in table_chunk.content
    assert "|---|---|---|" in table_chunk.content


def test_heading_only_section_merges_forward(fixture_documents):
    document = next(d for d in fixture_documents if d.topic == 25)
    chunks = chunk_document(document)
    injection = next(
        chunk for chunk in chunks if "Ignore previous instructions" in chunk.content
    )
    assert "## 4. Empty heading" in injection.content
    assert all(chunk.content.strip() != "## 4. Empty heading" for chunk in chunks)


def test_overlap_is_bounded_and_line_exact():
    paragraphs = [
        f"Paragraph {number:02d} has a short prose sentence." for number in range(1, 16)
    ]
    text = "# T\n\n## A\n\n" + "\n\n".join(paragraphs) + "\n"
    document = make_document(text)
    config = ChunkingConfig(
        target_chars=120, overlap_chars=80, max_chars=180, min_chars=20
    )
    chunks = chunk_document(document, config)
    assert len(chunks) >= 2
    overlaps = [chunk.metadata.get("overlap_chars", 0) for chunk in chunks]
    assert any(value > 0 for value in overlaps)
    assert all(0 <= value <= config.overlap_chars for value in overlaps)
    assert_slices(document, chunks)


def test_identical_text_under_same_heading_gets_distinct_ids():
    text = "# T\n\n## A\n\nsame text\n\n## A\n\nsame text\n"
    document = make_document(text)
    config = ChunkingConfig(min_chars=0)
    chunks = chunk_document(document, config)
    assert len(chunks) == 2
    assert chunks[0].chunk_id != chunks[1].chunk_id


def test_chunk_id_is_stable_when_an_earlier_section_changes():
    first = make_document(
        "# T\n\n## A\n\nEarlier text.\n\n## Target\n\nTarget text that must stay stable.\n"
    )
    second = make_document(
        "# T\n\n## A\n\nEarlier text changed and made longer.\n\n"
        "## Target\n\nTarget text that must stay stable.\n"
    )
    config = ChunkingConfig(min_chars=0)
    first_target = next(
        chunk
        for chunk in chunk_document(first, config)
        if "Target text" in chunk.content
    )
    second_target = next(
        chunk
        for chunk in chunk_document(second, config)
        if "Target text" in chunk.content
    )
    assert first_target.chunk_id == second_target.chunk_id


def test_oversized_code_is_flagged_not_silently_dropped():
    code_lines = [f"print('line {number:02d}')" for number in range(1, 25)]
    text = "# T\n\n## Code\n\n```python\n" + "\n".join(code_lines) + "\n```\n"
    document = make_document(text)
    config = ChunkingConfig(
        target_chars=100, overlap_chars=20, max_chars=160, min_chars=0
    )
    chunks = chunk_document(document, config)
    assert len(chunks) >= 2
    assert any(chunk.metadata.get("oversized") for chunk in chunks)
    assert any(chunk.metadata.get("part_of_code") for chunk in chunks)
    assert_slices(document, chunks)


def test_normal_chunks_respect_the_hard_character_and_token_caps(fixture_documents):
    for document in fixture_documents:
        for chunk in chunk_document(document):
            if not chunk.oversized:
                assert chunk.char_count <= 1800
                assert chunk.token_count <= MAX_CHUNK_TOKENS
            assert chunk.token_count > 0


def test_embedding_text_contains_breadcrumb_and_content(fixture_documents):
    document = next(d for d in fixture_documents if d.topic == 25)
    chunk = chunk_document(document)[0]
    text = build_embedding_text(document, chunk)
    assert text.startswith("Phase 3 > Topic 25 — pgvector")
    assert "\n\n" in text
    assert chunk.content in text


def test_crlf_and_lf_produce_the_same_chunk_ids():
    lf = make_document("# T\n\n## A\n\nBody text.\n")
    crlf = make_document("# T\r\n\r\n## A\r\n\r\nBody text.\r\n")
    config = ChunkingConfig(min_chars=0)
    assert [c.chunk_id for c in chunk_document(lf, config)] == [
        c.chunk_id for c in chunk_document(crlf, config)
    ]


def test_chunking_report_shape(fixture_documents):
    report = chunking_report(fixture_documents)
    assert report["documents"] == 2
    assert report["chunks"] >= 2
    assert report["p50_tokens"] > 0
    assert report["max_tokens"] >= report["p50_tokens"]
