from __future__ import annotations

import copy
from pathlib import Path

import pytest

from sourceline.domain.corpus import (
    build_manifest,
    discover_documents,
    document_metadata,
    manifest_to_json,
    normalize_text,
    validate_manifest,
)
from sourceline.errors import ManifestValidationError

PROFILE = "markdown-h2-v1|1200|150|text-embedding-3-small|1536"


def write(path: Path, text: str, *, newline: str = "\n") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = text.replace("\n", newline).encode("utf-8")
    path.write_bytes(data)


def test_fixture_discovery_is_deterministic(fixture_documents):
    assert len(fixture_documents) == 2
    ids = [document.doc_id for document in fixture_documents]
    assert ids == sorted(ids, key=lambda value: value.encode("utf-8"))
    assert ids[0].startswith("phase-02-llm-apis/")
    assert ids[1].startswith("phase-03-embeddings-rag/")


def test_document_metadata_and_types(fixture_documents):
    pgvector = next(
        document
        for document in fixture_documents
        if document.doc_id.endswith("topic-25-pgvector/notes.md")
    )
    assert pgvector.title == "Topic 25 — pgvector"
    assert pgvector.phase == 3
    assert pgvector.topic == 25
    assert pgvector.doc_type == "notes"
    assert pgvector.metadata["has_code"] is True
    assert pgvector.metadata["has_table"] is True
    assert pgvector.metadata["h2_count"] >= 3
    assert pgvector.word_count > 0
    assert pgvector.line_count >= 1


def test_normalisation_is_crlf_bom_and_trailing_space_stable():
    raw = b"\xef\xbb\xbf# Title\r\n\r\nBody with trailing spaces   \r\n"
    assert normalize_text(raw) == "# Title\n\nBody with trailing spaces\n"


def test_hash_is_stable_across_line_endings(tmp_path: Path):
    relative = "phase-01-llm-fundamentals/topic-01-test/notes.md"
    lf_root = tmp_path / "lf"
    crlf_root = tmp_path / "crlf"
    write(lf_root / relative, "# Title\n\nBody\n", newline="\n")
    write(crlf_root / relative, "# Title\n\nBody\n", newline="\r\n")

    lf_doc = discover_documents(lf_root, source_commit="x")[0]
    crlf_doc = discover_documents(crlf_root, source_commit="x")[0]
    assert lf_doc.content_hash == crlf_doc.content_hash
    assert lf_doc.line_count == crlf_doc.line_count
    assert lf_doc.content == crlf_doc.content


def test_discovery_includes_only_allowed_markdown(tmp_path: Path):
    base = tmp_path / "repo"
    write(base / "phase-01-llm-fundamentals/topic-01-test/notes.md", "# Allowed\n")
    write(
        base / "phase-01-llm-fundamentals/topic-01-test/.pytest_cache/README.md",
        "# Cache\n",
    )
    write(base / "phase-01-llm-fundamentals/topic-01-test/.hidden.md", "# Hidden\n")
    write(
        base / "phase-01-llm-fundamentals/topic-01-test/implementation/code.md",
        "# Code\n",
    )
    write(
        base / "phase-01-llm-fundamentals/project-01-rag-service/notes.md",
        "# Project\n",
    )
    write(base / "phase-01-llm-fundamentals/topic-01-test/notes.txt", "not markdown")
    write(base / "README.md", "# Root\n")
    write(base / "SYLLABUS.md", "# Syllabus\n")

    without_meta = discover_documents(base, source_commit="x")
    assert [document.doc_id for document in without_meta] == [
        "phase-01-llm-fundamentals/topic-01-test/notes.md"
    ]

    with_meta = discover_documents(base, include_meta=True, source_commit="x")
    assert {document.doc_id for document in with_meta} == {
        "README.md",
        "SYLLABUS.md",
        "phase-01-llm-fundamentals/topic-01-test/notes.md",
    }
    assert next(d for d in with_meta if d.doc_id == "README.md").doc_type == "meta"


def test_document_metadata_detects_fence_even_when_heading_scanner_skips_it():
    text = "# T\n\n```python\nprint('x')\n```\n\n## A\n"
    metadata = document_metadata(text)
    assert metadata["has_code"] is True
    assert metadata["h1"] == "T"
    assert metadata["h2_count"] == 1


def test_manifest_round_trip_and_validation(fixture_documents):
    manifest = build_manifest(
        fixture_documents,
        profile_key=PROFILE,
        root=".",
        source_commit="abc123",
        generated_at="2026-01-01T00:00:00Z",
    )
    payload = manifest.to_dict()
    validate_manifest(payload)
    first = manifest_to_json(manifest)
    second = manifest_to_json(manifest)
    assert first == second
    assert first.endswith("\n")
    assert '"schema_version": 1' in first


def test_manifest_rejects_bad_hash(fixture_documents):
    manifest = build_manifest(
        fixture_documents,
        profile_key=PROFILE,
        root=".",
        source_commit="abc123",
        generated_at="2026-01-01T00:00:00Z",
    )
    payload = copy.deepcopy(manifest.to_dict())
    payload["documents"][0]["content_hash"] = "0" * 63
    with pytest.raises(ManifestValidationError):
        validate_manifest(payload)


def test_manifest_rejects_traversal_and_duplicates(fixture_documents):
    manifest = build_manifest(
        fixture_documents,
        profile_key=PROFILE,
        root=".",
        source_commit="abc123",
        generated_at="2026-01-01T00:00:00Z",
    )
    traversal = copy.deepcopy(manifest.to_dict())
    traversal["documents"][0]["doc_id"] = "../evil.md"
    with pytest.raises(ManifestValidationError):
        validate_manifest(traversal)

    duplicate = copy.deepcopy(manifest.to_dict())
    duplicate["documents"][1]["doc_id"] = duplicate["documents"][0]["doc_id"]
    with pytest.raises(ManifestValidationError):
        validate_manifest(duplicate)


def test_manifest_rejects_unknown_fields(fixture_documents):
    manifest = build_manifest(
        fixture_documents,
        profile_key=PROFILE,
        root=".",
        source_commit="abc123",
        generated_at="2026-01-01T00:00:00Z",
    )
    payload = copy.deepcopy(manifest.to_dict())
    payload["documents"][0]["surprise"] = True
    with pytest.raises(ManifestValidationError):
        validate_manifest(payload)


def test_manifest_rejects_bad_profile():
    with pytest.raises(ManifestValidationError):
        build_manifest(
            [],
            profile_key="wrong",
            root=".",
            source_commit="abc",
            generated_at="2026-01-01T00:00:00Z",
        )
