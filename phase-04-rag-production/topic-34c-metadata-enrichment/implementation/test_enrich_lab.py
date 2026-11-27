"""Tests for Topic 34c - metadata enrichment lab."""

from __future__ import annotations

import json

import pytest

import enrich_lab as lab


@pytest.fixture(scope="module")
def documents() -> list[lab.Document]:
    return lab.build_corpus()


@pytest.fixture(scope="module")
def chunks(documents: list[lab.Document]) -> list[lab.Chunk]:
    return lab.enrich_corpus(documents)


@pytest.fixture(scope="module")
def queries() -> list[lab.EvalQuery]:
    return lab.build_queries()


@pytest.fixture(scope="module")
def result() -> dict[str, object]:
    return lab.run_lab()


# ---------------------------------------------------------------------------
# Corpus and enrichment
# ---------------------------------------------------------------------------


def test_corpus_shape(documents: list[lab.Document]) -> None:
    assert len(documents) == 5
    assert {doc.tenant for doc in documents} == {"acme", "globex", "initech"}
    assert {doc.doc_type for doc in documents} == {"policy", "runbook", "ticket"}
    assert sum(len(doc.sections) for doc in documents) == 20


def test_source_uri_is_stable(documents: list[lab.Document]) -> None:
    doc = next(item for item in documents if item.doc_id == "acme-policy")
    assert doc.source_uri().startswith("memory://acme/")


def test_every_chunk_has_required_metadata(chunks: list[lab.Chunk]) -> None:
    for chunk in chunks:
        assert not lab.validate_metadata(chunk.metadata)
        assert chunk.metadata["chunk_id"] == chunk.chunk_id
        assert chunk.metadata["doc_id"] == chunk.doc_id
        assert chunk.metadata["tenant"] == chunk.tenant
        assert chunk.metadata["text_hash"] == lab.text_hash(chunk.body)
        assert chunk.metadata["token_count"] == len(chunk.body.split())
        assert json.dumps(chunk.metadata)  # serializable


def test_chunk_ids_are_unique(chunks: list[lab.Chunk]) -> None:
    ids = [chunk.chunk_id for chunk in chunks]
    assert len(ids) == len(set(ids))


def test_validation_rejects_missing_and_bad_fields(chunks: list[lab.Chunk]) -> None:
    broken = dict(chunks[0].metadata)
    broken.pop("tenant")
    assert "tenant is required" in lab.validate_metadata(broken)

    broken = dict(chunks[0].metadata)
    broken["doc_type"] = "memo"
    assert any("doc_type" in error for error in lab.validate_metadata(broken))

    broken = dict(chunks[0].metadata)
    broken["effective"] = "2025-13-40"
    assert any("effective" in error for error in lab.validate_metadata(broken))

    broken = dict(chunks[0].metadata)
    broken["roles"] = []
    assert any("roles" in error for error in lab.validate_metadata(broken))

    broken = dict(chunks[0].metadata)
    broken["text_hash"] = "xyz"
    assert any("text_hash" in error for error in lab.validate_metadata(broken))


def test_validation_rejects_bad_tenant_and_index(chunks: list[lab.Chunk]) -> None:
    broken = dict(chunks[0].metadata)
    broken["tenant"] = "ACME!"
    assert any("tenant" in error for error in lab.validate_metadata(broken))

    broken = dict(chunks[0].metadata)
    broken["chunk_index"] = -1
    assert any("chunk_index" in error for error in lab.validate_metadata(broken))


# ---------------------------------------------------------------------------
# Context generation
# ---------------------------------------------------------------------------


def test_key_terms_extracts_entities() -> None:
    assert lab.key_terms("The limit is 15 minutes.") == ["15 minutes"]
    assert lab.key_terms("It stays in Frankfurt.") == ["Frankfurt"]
    assert lab.key_terms("Use AES-256 for SEV1.") == ["AES-256", "SEV1"]


def test_build_context_contains_title_section_and_terms(
    documents: list[lab.Document],
) -> None:
    doc = next(item for item in documents if item.doc_id == "acme-policy")
    section = doc.sections[1]
    context = lab.build_context(doc, section, section.body)
    assert doc.title in context
    assert "SEV2 Response" in context
    assert "60 minutes" in context
    assert "Related sections" not in context


def test_sibling_context_is_optional(documents: list[lab.Document]) -> None:
    doc = next(item for item in documents if item.doc_id == "acme-policy")
    section = doc.sections[3]  # Escalation
    plain = lab.build_context(doc, section, section.body)
    enriched = lab.build_context(doc, section, section.body, include_siblings=True)
    assert "Related sections" not in plain
    assert "SEV1 Response" in enriched
    assert "SEV2 Response" in enriched
    assert lab.sibling_headings(doc, section) == [
        "SEV1 Response",
        "SEV2 Response",
    ]


def test_context_is_deterministic(documents: list[lab.Document]) -> None:
    doc = documents[0]
    section = doc.sections[0]
    assert lab.build_context(doc, section, section.body) == lab.build_context(
        doc, section, section.body
    )


# ---------------------------------------------------------------------------
# Text variants
# ---------------------------------------------------------------------------


def test_text_variants_have_expected_content(chunks: list[lab.Chunk]) -> None:
    chunk = next(item for item in chunks if item.chunk_id == "acme-policy#01")
    raw = chunk.text("raw")
    structured = chunk.text("structured")
    contextual = chunk.text("contextual")
    assert raw == "The limit is 60 minutes."
    assert structured.startswith("[ACME Incident and Data Policy > Incident Severity > SEV2 Response]")
    assert structured.endswith(raw)
    assert chunk.context in contextual
    assert contextual.endswith(raw)
    assert len(tokenize := lab.tokenize(contextual)) > len(lab.tokenize(raw))


def test_unknown_text_variant_raises(chunks: list[lab.Chunk]) -> None:
    with pytest.raises(ValueError):
        chunks[0].text("embedding")


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------


def test_allowed_checks_tenant_role_date_and_type(chunks: list[lab.Chunk]) -> None:
    chunk = next(item for item in chunks if item.chunk_id == "acme-policy-old#00")
    allowed = lab.QueryContext("acme", ("support",), lab.date(2023, 6, 1), "policy")
    assert lab.allowed(chunk, allowed)
    assert not lab.allowed(chunk, lab.QueryContext("acme", ("support",), lab.date(2025, 6, 1)))
    assert not lab.allowed(chunk, lab.QueryContext("globex", ("support",), lab.date(2023, 6, 1)))
    assert not lab.allowed(chunk, lab.QueryContext("acme", ("guest",), lab.date(2023, 6, 1)))
    assert not lab.allowed(chunk, lab.QueryContext("acme", ("support",), lab.date(2023, 6, 1), "ticket"))


def test_scope_violation_names(chunks: list[lab.Chunk]) -> None:
    context = lab.QueryContext("acme", ("support",), lab.date(2025, 6, 1))
    assert lab.scope_violation(chunks[0], context) == ""
    globex = next(item for item in chunks if item.tenant == "globex")
    assert lab.scope_violation(globex, context) == "tenant leak"
    old = next(item for item in chunks if item.chunk_id == "acme-policy-old#00")
    assert lab.scope_violation(old, context) == "superseded"
    future = next(item for item in chunks if item.chunk_id == "acme-policy#00")
    early = lab.QueryContext("acme", ("support",), lab.date(2024, 1, 1))
    assert lab.scope_violation(future, early) == "not yet effective"


def test_filter_candidates_counts(chunks: list[lab.Chunk], queries: list[lab.EvalQuery]) -> None:
    by_name = {query.name: query for query in queries}
    assert len(lab.filter_candidates(chunks, by_name["sev1-limit"].context)) == 10
    assert len(lab.filter_candidates(chunks, by_name["audit-globex"].context)) == 3
    assert len(lab.filter_candidates(chunks, by_name["sev1-old"].context)) == 2
    assert len(lab.filter_candidates(chunks, by_name["privileged-initech"].context)) == 2
    assert len(lab.filter_candidates(chunks, by_name["backup-encryption"].context)) == 13


def test_filter_prevents_tenant_leak(chunks: list[lab.Chunk], queries: list[lab.EvalQuery]) -> None:
    query = next(item for item in queries if item.name == "audit-globex")
    pool = lab.filter_candidates(chunks, query.context)
    assert all(chunks[index].tenant == "globex" for index in pool)
    assert any("3 years" in chunks[index].body for index in pool)


def test_filter_respects_effective_dates(chunks: list[lab.Chunk], queries: list[lab.EvalQuery]) -> None:
    old_query = next(item for item in queries if item.name == "sev1-old")
    pool = lab.filter_candidates(chunks, old_query.context)
    assert {chunks[index].doc_id for index in pool} == {"acme-policy-old"}
    assert any("2 hours" in chunks[index].body for index in pool)


def test_unanswerable_query_has_no_candidates(chunks: list[lab.Chunk]) -> None:
    query = lab.unanswerable_query()
    assert lab.filter_candidates(chunks, query.context) == []


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------


def test_bm25_ranks_the_right_chunk(chunks: list[lab.Chunk]) -> None:
    index = lab.BM25([chunk.text("raw") for chunk in chunks])
    ranking = index.rank("audit logs kept 7 years")
    assert chunks[ranking[0]].body == "They are kept for 7 years."


def test_pre_filter_has_no_scope_violations(
    chunks: list[lab.Chunk], queries: list[lab.EvalQuery]
) -> None:
    for variant in ("raw", "structured", "contextual"):
        result = lab.evaluate_strategy(
            chunks, queries, name=variant, variant=variant, strategy="pre"
        )
        assert result.scope_violations == 0
        assert result.leaks == 0
        assert 2.8 < result.avg_returned <= 3.0


def test_unfiltered_retrieval_leaks(
    chunks: list[lab.Chunk], queries: list[lab.EvalQuery]
) -> None:
    result = lab.evaluate_strategy(
        chunks, queries, name="unfiltered", variant="raw", strategy="unfiltered"
    )
    assert result.scope_violations > 0
    assert result.leaks > 0
    assert result.future > 0


def test_post_filter_loses_recall(
    chunks: list[lab.Chunk], queries: list[lab.EvalQuery]
) -> None:
    post = lab.evaluate_strategy(chunks, queries, name="post", strategy="post")
    pre = lab.evaluate_strategy(
        chunks, queries, name="pre", variant="contextual", strategy="pre"
    )
    assert post.correct < pre.correct
    assert post.avg_returned < 3.0
    assert post.scope_violations == 0


def test_overscan_recovers_some_recall(
    chunks: list[lab.Chunk], queries: list[lab.EvalQuery]
) -> None:
    post = lab.evaluate_strategy(chunks, queries, name="post", strategy="post")
    overscan = lab.evaluate_strategy(chunks, queries, name="overscan", strategy="overscan")
    pre = lab.evaluate_strategy(chunks, queries, name="pre", variant="raw", strategy="pre")
    assert post.correct <= overscan.correct <= pre.correct


def test_context_variants_beat_raw(
    chunks: list[lab.Chunk], queries: list[lab.EvalQuery]
) -> None:
    raw = lab.evaluate_strategy(chunks, queries, name="raw", variant="raw", strategy="pre")
    structured = lab.evaluate_strategy(
        chunks, queries, name="structured", variant="structured", strategy="pre"
    )
    contextual = lab.evaluate_strategy(
        chunks, queries, name="contextual", variant="contextual", strategy="pre"
    )
    assert raw.correct < structured.correct
    assert structured.correct == contextual.correct == len(queries)
    assert structured.mrr == pytest.approx(contextual.mrr)


def test_sibling_context_pollutes_ranking(
    documents: list[lab.Document], queries: list[lab.EvalQuery]
) -> None:
    plain = lab.enrich_corpus(documents)
    siblings = lab.enrich_corpus(documents, include_siblings=True)
    plain_result = lab.evaluate_strategy(
        plain, queries, name="plain", variant="contextual", strategy="pre"
    )
    sibling_result = lab.evaluate_strategy(
        siblings, queries, name="siblings", variant="contextual", strategy="pre"
    )
    assert sibling_result.correct == plain_result.correct
    assert sibling_result.mrr < plain_result.mrr


def test_mrr_counts_first_correct_rank(
    chunks: list[lab.Chunk], queries: list[lab.EvalQuery]
) -> None:
    result = lab.evaluate_strategy(
        chunks, queries, name="pre", variant="structured", strategy="pre"
    )
    ranks = [row["rank"] for row in result.rows]
    expected = sum((1 / rank for rank in ranks if rank), start=0.0) / len(queries)
    assert result.mrr == pytest.approx(expected)


# ---------------------------------------------------------------------------
# Cost model
# ---------------------------------------------------------------------------


def test_enrichment_cost_is_positive_and_cache_saves() -> None:
    cost = lab.enrichment_cost(chunks=1000, doc_tokens=2000, chunk_tokens=10, context_tokens=20)
    assert cost.dollars > 0
    assert cost.dollars_cached < cost.dollars
    assert cost.context_tokens_total == 20_000
    assert cost.overhead_ratio > 1.0


def test_enrichment_cost_scales_with_chunks() -> None:
    small = lab.enrichment_cost(chunks=1000)
    large = lab.enrichment_cost(chunks=2000)
    assert large.dollars == pytest.approx(small.dollars * 2)
    assert large.context_tokens_total == small.context_tokens_total * 2


# ---------------------------------------------------------------------------
# End-to-end lab
# ---------------------------------------------------------------------------


def test_run_lab_metadata_and_context(result: dict[str, object]) -> None:
    assert result["valid"] == result["chunks"]
    assert len(result["chunks"]) == 20  # type: ignore[arg-type]
    assert result["missing_pool"] == []
    assert result["missing_answers"] == 0
    body = result["body_tokens"]
    context = result["context_tokens"]
    assert lab._mean(context) > lab._mean(body)  # type: ignore[arg-type]


def test_run_lab_strategy_table(result: dict[str, object]) -> None:
    strategies = {strategy.name: strategy for strategy in result["strategies"]}  # type: ignore[union-attr]
    assert strategies["unfiltered"].scope_violations > 0
    assert strategies["post-filter"].scope_violations == 0
    assert strategies["pre-filter structured"].correct == 14
    assert strategies["pre-filter contextual"].correct == 14
    assert (
        strategies["pre-filter context+sibs"].mrr
        < strategies["pre-filter contextual"].mrr
    )


def test_run_lab_filter_rows_and_cost(result: dict[str, object]) -> None:
    rows = result["filter_rows"]
    assert len(rows) == 14  # type: ignore[arg-type]
    assert all(row["answers"] >= 1 for row in rows)  # type: ignore[union-attr]
    cost = result["cost"]
    assert cost.dollars > cost.dollars_cached  # type: ignore[attr-defined]
