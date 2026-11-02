"""Tests for Topic 30 - BM25, dense retrieval, and rank/score fusion."""

from __future__ import annotations

import math

import pytest

from hybrid_search import (
    BM25Index,
    CONCEPTS,
    DenseEncoder,
    DenseSearcher,
    Doc,
    FusedHit,
    HybridSearcher,
    SAMPLE_DOCS,
    SAMPLE_QUERIES,
    evaluate,
    minmax_normalise,
    query_type,
    reciprocal_rank_fusion,
    recommend_retriever,
    weighted_score_fusion,
)


# -- BM25 -------------------------------------------------------------------


def test_bm25_idf_is_always_positive_and_rarer_terms_score_higher():
    docs = (
        Doc("a", "alpha", "rare term here"),
        Doc("b", "beta", "common term here"),
        Doc("c", "gamma", "common term here"),
        Doc("d", "delta", "common term here"),
    )
    index = BM25Index(docs)
    assert all(value > 0 for value in index.idf.values())
    assert index.idf["rare"] > index.idf["common"]
    assert index.search("rare", 4)[0].doc_id == "a"


def test_bm25_term_frequency_saturates():
    docs = (
        Doc("one", "t", "needle"),
        Doc("many", "t", "needle needle needle needle needle"),
        Doc("noise", "t", "hay hay hay"),
    )
    index = BM25Index(docs, k1=1.5, b=0.0)
    one = index.score("needle", 0)
    many = index.score("needle", 1)
    assert many > one
    # k1 bounds the gain: five occurrences must not be five times one.
    assert many < 5 * one


def test_bm25_length_normalisation_penalises_long_documents():
    docs = (
        Doc("short", "t", "needle"),
        Doc("long", "t", "needle " + "filler " * 50),
    )
    with_norm = BM25Index(docs, k1=1.5, b=0.75)
    without_norm = BM25Index(docs, k1=1.5, b=0.0)
    assert with_norm.score("needle", 0) > with_norm.score("needle", 1)
    assert math.isclose(without_norm.score("needle", 0), without_norm.score("needle", 1))


def test_bm25_rejects_bad_parameters():
    docs = (Doc("a", "t", "x"),)
    with pytest.raises(ValueError):
        BM25Index(docs, k1=-1)
    with pytest.raises(ValueError):
        BM25Index(docs, b=1.5)
    with pytest.raises(ValueError):
        BM25Index(docs).search("x", 0)


def test_bm25_returns_nothing_when_no_query_term_matches():
    index = BM25Index((Doc("a", "t", "alpha beta"),))
    assert index.search("gamma", 5) == []


# -- Dense stand-in ---------------------------------------------------------


def test_dense_encoder_bridges_synonyms_through_concepts():
    encoder = DenseEncoder(128)
    query = encoder.embed("pause the client")
    target = encoder.embed("the client is throttled")
    unrelated = encoder.embed("invoice tax renewal")
    assert sum(a * b for a, b in zip(query, target)) > sum(
        a * b for a, b in zip(query, unrelated)
    )


def test_dense_encoder_collapses_distinct_identifiers():
    """Two different codes are near-identical to the stand-in encoder.

    This is the modelled failure: an embedding model does not preserve the
    exact characters of ``ERR_42P01`` and ``INV-2026-0042`` as separate
    signals. BM25 does.
    """
    encoder = DenseEncoder(256)
    first = encoder.embed("ERR_42P01")
    second = encoder.embed("INV-2026-0042")
    dot = sum(a * b for a, b in zip(first, second))
    assert dot > 0.99


def test_dense_searcher_ranks_shared_features_above_unrelated_text():
    docs = (Doc("a", "t", "alpha beta"), Doc("b", "t", "gamma delta"))
    searcher = DenseSearcher(docs, DenseEncoder(2048))
    hits = searcher.search("alpha", 5)
    assert hits and hits[0].doc_id == "a"
    # A query made only of stopwords has no features at all, so every cosine
    # is zero and the searcher returns nothing.
    assert searcher.search("the and of", 5) == []


# -- RRF --------------------------------------------------------------------


def test_rrf_matches_the_formula_exactly():
    fused = reciprocal_rank_fusion([["a", "b"], ["b", "a"]], k=60)
    scores = {hit.doc_id: hit.score for hit in fused}
    assert math.isclose(scores["a"], 1 / 61 + 1 / 62)
    assert math.isclose(scores["b"], 1 / 62 + 1 / 61)
    # Equal scores fall back to doc id, deterministically.
    assert [hit.doc_id for hit in fused] == ["a", "b"]


def test_rrf_rewards_consensus_over_a_single_first_place():
    # A document at rank 2 in both lists (2/62) beats a document that is
    # first in one list (1/61) and absent from the other.
    fused = reciprocal_rank_fusion([["single", "consensus"], ["other", "consensus"]], k=60)
    assert fused[0].doc_id == "consensus"
    assert math.isclose(fused[0].score, 2 / 62)
    assert math.isclose(next(h.score for h in fused if h.doc_id == "single"), 1 / 61)


def test_rrf_k_damps_the_value_of_rank_one():
    rankings = [["a", "b", "c"]]
    small_k = {hit.doc_id: hit.score for hit in reciprocal_rank_fusion(rankings, k=0)}
    large_k = {hit.doc_id: hit.score for hit in reciprocal_rank_fusion(rankings, k=60)}
    assert small_k["a"] / small_k["c"] > large_k["a"] / large_k["c"]


def test_rrf_weights_and_limit():
    fused = reciprocal_rank_fusion([["a"], ["b"]], k=60, weights=[2.0, 1.0])
    assert fused[0].doc_id == "a"
    assert math.isclose(fused[0].score, 2 / 61)
    assert len(reciprocal_rank_fusion([["a", "b", "c"]], k=60, limit=2)) == 2


def test_rrf_ignores_duplicate_ids_inside_one_ranking():
    fused = reciprocal_rank_fusion([["a", "a", "b"]], k=60)
    assert math.isclose(next(hit.score for hit in fused if hit.doc_id == "a"), 1 / 61)


def test_rrf_validates_inputs():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], k=-1)
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"], ["b"]], weights=[1.0])
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], weights=[-1.0])


def test_fused_hit_requires_provenance():
    with pytest.raises(ValueError):
        FusedHit(doc_id="a", score=1.0, ranks={})


# -- Score fusion -----------------------------------------------------------


def test_minmax_normalise_maps_the_window_to_zero_and_one():
    searcher = DenseSearcher(
        (Doc("a", "t", "alpha beta"), Doc("b", "t", "alpha alpha alpha")),
        DenseEncoder(256),
    )
    hits = searcher.search("alpha", 5)
    assert len(hits) == 2
    normalised = minmax_normalise(hits)
    assert max(normalised.values()) == pytest.approx(1.0)
    assert min(normalised.values()) == pytest.approx(0.0)


def test_minmax_normalise_handles_a_single_hit_and_empty_list():
    hits = DenseSearcher((Doc("a", "t", "alpha"),), DenseEncoder(32)).search("alpha", 5)
    assert minmax_normalise(hits) == {"a": 1.0}
    assert minmax_normalise([]) == {}


def test_weighted_score_fusion_uses_magnitude_not_only_rank():
    """A high score at rank 2 can beat a weak rank 1 after normalisation.

    This is the difference from RRF: fusion still sees the *size* of the gap
    between neighbouring scores, not just their order. It is also why the
    result depends on the candidate window.
    """
    from hybrid_search import SearchHit

    lexical = [
        SearchHit("a", 10.0, 1, "bm25"),
        SearchHit("b", 5.0, 2, "bm25"),
        SearchHit("c", 1.0, 3, "bm25"),
    ]
    semantic = [
        SearchHit("b", 0.99, 1, "dense"),
        SearchHit("a", 0.98, 2, "dense"),
        SearchHit("c", 0.05, 3, "dense"),
    ]
    fused = dict(weighted_score_fusion([lexical, semantic], [1.0, 1.0]))
    assert fused["a"] > fused["b"]


def test_weighted_score_fusion_validates_weights():
    with pytest.raises(ValueError):
        weighted_score_fusion([[]], [1.0, 2.0])
    with pytest.raises(ValueError):
        weighted_score_fusion([[]], [-1.0])


# -- Query typing -----------------------------------------------------------


def test_query_types_are_classified_by_surface_form():
    assert query_type('"exact phrase"') == "exact_phrase"
    assert query_type("ERR_42P01") == "identifier"
    assert query_type("INV-2026-0042") == "identifier"
    assert query_type("429") == "identifier"
    assert query_type("0.8") == "identifier"
    assert query_type("SAML") == "identifier"
    assert query_type("hnsw memory") == "keyword"
    assert query_type("How do I choose an index for a large corpus?") == "natural_language"


def test_recommendation_routes_identifiers_to_bm25_and_language_to_fusion():
    assert recommend_retriever("identifier") == "bm25"
    assert recommend_retriever("exact_phrase") == "bm25"
    assert recommend_retriever("keyword") == "bm25"
    assert recommend_retriever("natural_language") == "hybrid-rrf"


# -- Combined searcher and evaluation --------------------------------------


def test_hybrid_returns_only_known_doc_ids_and_stable_ranks():
    searcher = HybridSearcher(SAMPLE_DOCS)
    for retriever in ("bm25", "dense", "hybrid-rrf", "hybrid-score", "routed"):
        hits = searcher.search("How do I rotate an encryption key?", retriever, 5)
        assert [hit.rank for hit in hits] == list(range(1, len(hits) + 1))
        assert all(hit.doc_id in {doc.doc_id for doc in SAMPLE_DOCS} for hit in hits)


def test_hybrid_rrf_union_can_rank_a_doc_neither_retriever_put_first():
    searcher = HybridSearcher(SAMPLE_DOCS)
    query = next(q for q in SAMPLE_QUERIES if q.query_id == "p-pause")
    hybrid = searcher.search(query.text, "hybrid-rrf", 5)
    assert hybrid[0].doc_id == query.expected_doc


def test_routed_uses_bm25_for_identifiers_and_fusion_for_language():
    searcher = HybridSearcher(SAMPLE_DOCS)
    identifier = searcher.search("ERR_42P01", "routed", 5)
    lexical = searcher.search("ERR_42P01", "bm25", 5)
    assert [hit.doc_id for hit in identifier] == [hit.doc_id for hit in lexical]

    question = "Which index approach suits a machine with little working storage?"
    routed = searcher.search(question, "routed", 5)
    fused = searcher.search(question, "hybrid-rrf", 5)
    assert [hit.doc_id for hit in routed] == [hit.doc_id for hit in fused]


def test_unknown_retriever_is_an_error():
    with pytest.raises(ValueError):
        HybridSearcher(SAMPLE_DOCS).search("x", "magic", 5)


def test_evaluate_reports_family_breakdown():
    result = evaluate(HybridSearcher(SAMPLE_DOCS), SAMPLE_QUERIES, "hybrid-rrf")
    families = result.by_family()
    assert set(families) == {"identifier", "paraphrase"}
    assert families["identifier"][0] == pytest.approx(1.0)
    assert families["paraphrase"][0] == pytest.approx(1.0)
    assert len(result.per_query) == len(SAMPLE_QUERIES)


def test_measured_fixture_claims_hold():
    """The three claims the notes make, asserted against the fixture.

    These are properties of this corpus and this deterministic stand-in, not
    universal facts about production embedding models. Encoding them as tests
    means a future fixture edit cannot silently break the lesson.
    """
    searcher = HybridSearcher(SAMPLE_DOCS)
    bm25 = evaluate(searcher, SAMPLE_QUERIES, "bm25").by_family()
    dense = evaluate(searcher, SAMPLE_QUERIES, "dense").by_family()
    rrf = evaluate(searcher, SAMPLE_QUERIES, "hybrid-rrf")

    assert bm25["identifier"][1] > dense["identifier"][1]
    assert dense["paraphrase"][1] > bm25["paraphrase"][1]
    assert rrf.mrr > evaluate(searcher, SAMPLE_QUERIES, "bm25").mrr
    assert rrf.mrr > evaluate(searcher, SAMPLE_QUERIES, "dense").mrr


def test_search_is_deterministic():
    first = HybridSearcher(SAMPLE_DOCS).search("pause the client", "hybrid-rrf", 5)
    second = HybridSearcher(SAMPLE_DOCS).search("pause the client", "hybrid-rrf", 5)
    assert [(hit.doc_id, hit.score) for hit in first] == [
        (hit.doc_id, hit.score) for hit in second
    ]


def test_concepts_are_well_formed():
    # Every concept key is lowercase, because tokenisation lowercases.
    assert all(key == key.lower() for key in CONCEPTS)
    assert all(value == value.lower() for value in CONCEPTS.values())
