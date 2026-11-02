"""Tests for Topic 29 - empirical comparison of chunking strategies."""

from __future__ import annotations

import math

from chunking_lab import (
    SAMPLE_DOCS,
    SAMPLE_QUERIES,
    BM25,
    HashingEncoder,
    Query,
    broken_fences,
    cosine,
    evaluate,
    fixed_chunks,
    mid_sentence_cuts,
    profile_corpus,
    recommend_chunking,
    recursive_chunks,
    semantic_chunks,
    sentence_spans,
    structural_chunks,
    sweep,
    table_cuts,
)


def test_sentence_spans_cover_text_exactly_once():
    text = "Dr. Smith arrived. Really?! Yes.\n\nNew paragraph."
    spans = sentence_spans(text)
    assert "".join(piece for _, _, piece in spans) == text
    assert len(spans) == 4  # Dr. is not a boundary


def test_fixed_tiles_text_without_overlap():
    text = "abcdefghij" * 20
    chunks = fixed_chunks(text, max_chars=30)
    assert "".join(chunk.text for chunk in chunks) == text
    assert all(len(chunk.text) <= 30 for chunk in chunks)


def test_fixed_overlap_repeats_the_expected_tail():
    text = "x" * 500
    chunks = fixed_chunks(text, max_chars=100, overlap_chars=20)
    assert all(next_chunk.start == current.start + 80 for current, next_chunk in zip(chunks, chunks[1:]))
    assert chunks[1].text[:20] == chunks[0].text[-20:]


def test_fixed_rejects_bad_parameters():
    for kwargs in ({"max_chars": 0}, {"max_chars": 10, "overlap_chars": 10}, {"max_chars": 10, "overlap_chars": -1}):
        try:
            fixed_chunks("abc", **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {kwargs}")


def test_recursive_preserves_all_characters_and_budget():
    text = SAMPLE_DOCS["returns"]
    chunks = recursive_chunks(text, "returns", max_chars=300)
    assert "".join(chunk.text for chunk in chunks) == text
    assert all(len(chunk.text) <= 300 for chunk in chunks)


def test_recursive_uses_paragraph_boundaries_before_hard_splits():
    text = "First paragraph. " * 20 + "\n\n" + "Second paragraph. " * 20
    chunks = recursive_chunks(text, "doc", max_chars=160)
    assert any(chunk.text.startswith("Second paragraph") for chunk in chunks)
    assert all(len(chunk.text) <= 160 for chunk in chunks)


def test_structural_carries_heading_paths_and_keeps_table_whole():
    chunks = structural_chunks(SAMPLE_DOCS["returns"], "returns", max_chars=300)
    table_chunks = [chunk for chunk in chunks if "| Product |" in chunk.text]
    assert table_chunks
    assert any("| Phones | 7 days" in chunk.text for chunk in table_chunks)
    assert all(chunk.metadata["heading_path"] == "Returns Handbook > Exclusions and special products" for chunk in table_chunks)
    assert any("Standard return window" in chunk.metadata["heading_path"] for chunk in chunks)


def test_structural_never_breaks_a_fence():
    doc = """# Code

```python
def add(a, b):
    return a + b
```

Tail prose.
"""
    chunks = structural_chunks(doc, "code", max_chars=20)
    assert any("```python" in chunk.text for chunk in chunks)
    assert all(chunk.text.count("```") % 2 == 0 for chunk in chunks)
    assert broken_fences(chunks) == 0


def test_structural_can_flag_an_oversize_table_without_cutting_it():
    doc = "# Table\n\n| A | B |\n|---|---|\n" + "| one | two |\n" * 30
    chunks = structural_chunks(doc, "table", max_chars=80)
    table = [chunk for chunk in chunks if "| A |" in chunk.text]
    assert table
    assert table[0].metadata["oversize"] is True
    assert "| one | two |" in table[0].text


def test_semantic_boundaries_are_sentence_safe_on_prose():
    text = (
        "The return window is thirty days. Items must be unused. "
        "The warranty covers batteries for six months. Batteries degrade over time. "
        "Shipping damage must be reported within forty eight hours. Photograph the box."
    )
    chunks = semantic_chunks(text, "prose", encoder=HashingEncoder(64), max_chars=120)
    assert mid_sentence_cuts(chunks, text) == 0
    assert all(chunk.text for chunk in chunks)


def test_semantic_respects_max_chars_even_for_a_long_sentence():
    text = "word " * 200
    chunks = semantic_chunks(text, "long", encoder=HashingEncoder(64), max_chars=80)
    assert all(len(chunk.text) <= 80 for chunk in chunks)
    assert any(chunk.metadata["hard_split"] for chunk in chunks)


def test_semantic_ignores_structure_which_is_why_tables_need_structural_chunking():
    # A semantic splitter is allowed to cut a Markdown table: its only signal
    # is sentence-window similarity, not table syntax.
    chunks = semantic_chunks(SAMPLE_DOCS["api"], "api", encoder=HashingEncoder(64), max_chars=120)
    assert any("| Code |" in chunk.text for chunk in chunks)


def test_mid_sentence_cut_diagnostic_distinguishes_windows_from_paragraph_breaks():
    text = "A sentence that should stay whole. Another sentence follows.\n\nNext paragraph."
    fixed = fixed_chunks(text, "doc", max_chars=20)
    structural = structural_chunks("# Heading\n\n" + text, "doc", max_chars=200)
    assert mid_sentence_cuts(fixed, text) > 0
    assert mid_sentence_cuts(structural, "# Heading\n\n" + text) == 0


def test_bm25_ranks_an_exact_code_query():
    chunks = []
    for doc_id, text in SAMPLE_DOCS.items():
        chunks.extend(structural_chunks(text, doc_id, max_chars=600))
    index = BM25(chunks)
    results = index.search("Which error code means a relation does not exist?", 5)
    assert results
    assert "ERR_42P01" in results[0][0].text


def test_evaluate_reports_hit_rate_mrr_and_diagnostics():
    result = evaluate(SAMPLE_DOCS, SAMPLE_QUERIES, "structural", 300)
    assert 0.0 <= result.hit_rate <= 1.0
    assert 0.0 <= result.mrr <= 1.0
    assert result.chunk_count > 0
    assert result.mid_sentence_cuts == 0
    assert len(result.outcomes) == len(SAMPLE_QUERIES)


def test_small_fixed_windows_lose_hit_rate_to_structure_aware_chunks():
    fixed = evaluate(SAMPLE_DOCS, SAMPLE_QUERIES, "fixed", 300)
    structural = evaluate(SAMPLE_DOCS, SAMPLE_QUERIES, "structural", 300)
    assert fixed.hit_rate < structural.hit_rate
    assert fixed.mid_sentence_cuts > structural.mid_sentence_cuts


def test_sweep_covers_strategy_by_size_grid():
    results = sweep(SAMPLE_DOCS, SAMPLE_QUERIES, sizes=(300, 600), strategies=("fixed", "structural"))
    assert len(results) == 4
    assert {(result.strategy, result.size) for result in results} == {
        ("fixed", 300),
        ("fixed", 600),
        ("structural", 300),
        ("structural", 600),
    }


def test_corpus_profile_and_flip_conditions():
    profile = profile_corpus(SAMPLE_DOCS)
    assert profile.has_headings and profile.has_tables
    strategy, reason = recommend_chunking(profile)
    assert strategy == "structural"
    assert "table" in reason.lower()

    unstructured = profile_corpus({"plain": "No headings or tables here. Just prose."})
    assert not unstructured.has_headings
    strategy, reason = recommend_chunking(unstructured)
    assert strategy == "semantic"
    assert "embedding" in reason.lower()


def test_cosine_is_bounded_and_dimension_safe():
    assert math.isclose(cosine([1.0, 0.0], [1.0, 0.0]), 1.0)
    assert math.isclose(cosine([1.0, 0.0], [0.0, 1.0]), 0.0)
    try:
        cosine([1.0], [1.0, 0.0])
    except ValueError:
        pass
    else:
        raise AssertionError("dimension mismatch must raise")


def test_empty_inputs_are_safe():
    assert fixed_chunks("") == []
    assert recursive_chunks("") == []
    assert structural_chunks("") == []
    assert semantic_chunks("") == []
    assert table_cuts([]) == 0
