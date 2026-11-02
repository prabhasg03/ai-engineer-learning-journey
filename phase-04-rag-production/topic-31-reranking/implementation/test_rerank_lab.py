"""Tests for Topic 31 - bi-encoder recall, cross-encoder reranking, latency."""

from __future__ import annotations

import math

import pytest

from rerank_lab import (
    SAMPLE_CHUNKS,
    SAMPLE_QUERIES,
    BiEncoder,
    BiEncoderIndex,
    Chunk,
    CrossEncoder,
    Deployment,
    HostedReranker,
    LatencyModel,
    Query,
    break_even_queries,
    cohere_rerank_request,
    dcg,
    evaluate_bi_encoder,
    evaluate_full_rerank,
    evaluate_funnel,
    evaluate_oracle,
    first_answer_rank,
    mixedbread_rerank_request,
    ndcg_at_k,
    parse_cohere_rerank_response,
    parse_mixedbread_rerank_response,
    recall_of_answers,
    rerank_decision,
    retrieve_then_rerank,
    sweep_candidate_k,
)


# -- Bi-encoder -------------------------------------------------------------


def test_bi_encoder_is_deterministic_and_normalised():
    encoder = BiEncoder(128)
    first = encoder.encode("rotate the signing certificate")
    second = encoder.encode("rotate the signing certificate")
    assert first == second
    assert math.isclose(math.sqrt(sum(value * value for value in first)), 1.0)


def test_bi_encoder_matches_related_text_more_than_unrelated_text():
    encoder = BiEncoder(512)
    query = encoder.encode("webhook retry backoff")
    related = encoder.encode("failed webhook deliveries are retried with backoff")
    unrelated = encoder.encode("invoice tax refund credit")
    dot = lambda a, b: sum(x * y for x, y in zip(a, b))
    assert dot(query, related) > dot(query, unrelated)


def test_bi_encoder_collapses_exact_codes():
    encoder = BiEncoder(256)
    first = encoder.encode("ERR_42P01")
    second = encoder.encode("ERR_42P02")
    dot = sum(x * y for x, y in zip(first, second))
    assert dot > 0.99  # the stand-in cannot tell the codes apart


def test_bi_encoder_rejects_bad_dimensions():
    with pytest.raises(ValueError):
        BiEncoder(0)


def test_bi_encoder_index_returns_ranked_hits():
    index = BiEncoderIndex(SAMPLE_CHUNKS)
    hits = index.search("How long are audit logs retained?", 5)
    assert [hit.rank for hit in hits] == [1, 2, 3, 4, 5]
    assert hits[0].doc_id == "audit-log"
    with pytest.raises(ValueError):
        index.search("x", 0)


# -- Cross-encoder features -------------------------------------------------


def test_cross_encoder_exact_code_overrides_a_nearby_distractor():
    chunks = (
        Chunk("right", "PostgreSQL", "ERR_42P01 means the relation does not exist."),
        Chunk("wrong", "MySQL", "ERR_42P02 is a different code and does not apply here."),
    )
    encoder = CrossEncoder(chunks)
    ranked = encoder.rerank("ERR_42P01", chunks, 2)
    assert ranked[0].doc_id == "right"

    # Ablate the exact-token feature: the margin between the right and wrong
    # document must shrink, because the only remaining signal is coverage.
    ablated = CrossEncoder(chunks, weights={"exact": 0.0})
    full_margin = encoder.raw_score("ERR_42P01", chunks[0]) - encoder.raw_score(
        "ERR_42P01", chunks[1]
    )
    ablated_margin = ablated.raw_score("ERR_42P01", chunks[0]) - ablated.raw_score(
        "ERR_42P01", chunks[1]
    )
    assert full_margin > ablated_margin > 0
    assert ablated.features("ERR_42P01", chunks[1])["exact"] < 0


def test_cross_encoder_negation_flips_the_plan_choice():
    index = BiEncoderIndex(SAMPLE_CHUNKS)
    query = "Which plan does not include SSO?"
    with_negation = CrossEncoder(SAMPLE_CHUNKS)
    without_negation = CrossEncoder(SAMPLE_CHUNKS, weights={"negation": 0.0})

    first = with_negation.rerank(query, index.chunks, 3)
    second = without_negation.rerank(query, index.chunks, 3)
    assert first[0].doc_id == "plan-basic"
    assert second[0].doc_id == "plan-pro"
    # The feature itself is large and positive on the denying document.
    by_id = {chunk.chunk_id: chunk for chunk in SAMPLE_CHUNKS}
    assert with_negation.features(query, by_id["plan-basic"])["negation"] > 0
    assert with_negation.features(query, by_id["plan-pro"])["negation"] < 0


def test_cross_encoder_proximity_rewards_a_tight_phrase():
    chunks = (
        Chunk("tight", "Tight", "rotate the signing certificate before it expires"),
        Chunk("scattered", "Scattered", "rotate a key; the signing team says the certificate may expire"),
    )
    encoder = CrossEncoder(chunks)
    query = "rotate the signing certificate before it expires"
    assert encoder.features(query, chunks[0])["proximity"] > encoder.features(query, chunks[1])["proximity"]
    assert encoder.rerank(query, chunks, 1)[0].doc_id == "tight"


def test_cross_encoder_rejects_unknown_feature_weights():
    with pytest.raises(ValueError):
        CrossEncoder(SAMPLE_CHUNKS, weights={"magic": 1.0})


# -- NDCG and rank metrics --------------------------------------------------


def test_dcg_uses_exponential_gain_and_log_discount():
    assert math.isclose(dcg([2, 1]), 3 + 1 / math.log2(3))


def test_ndcg_is_one_for_the_ideal_order_and_lower_for_a_swapped_order():
    relevance = {"a": 2, "b": 1}
    assert math.isclose(ndcg_at_k(["a", "b"], relevance, 2), 1.0)
    swapped = ndcg_at_k(["b", "a"], relevance, 2)
    assert 0.0 < swapped < 1.0


def test_ndcg_handles_an_empty_ideal_list_and_bad_k():
    assert ndcg_at_k(["a"], {}, 5) == 0.0
    with pytest.raises(ValueError):
        ndcg_at_k(["a"], {"a": 2}, 0)


def test_first_answer_rank_ignores_partial_relevance():
    relevance = {"partial": 1, "answer": 2}
    assert first_answer_rank(["partial", "answer"], relevance) == 2
    assert first_answer_rank(["partial"], relevance) is None


def test_recall_of_answers_requires_grade_two():
    assert recall_of_answers(["partial"], {"partial": 1, "answer": 2}) is False
    assert recall_of_answers(["answer"], {"answer": 2}) is True


# -- The funnel -------------------------------------------------------------


def test_funnel_fixes_the_code_query_that_the_bi_encoder_misses():
    index = BiEncoderIndex(SAMPLE_CHUNKS)
    encoder = CrossEncoder(SAMPLE_CHUNKS)
    query = next(item for item in SAMPLE_QUERIES if item.query_id == "code-42p01")

    before = index.search(query.text, 5)
    assert first_answer_rank([hit.doc_id for hit in before], query.relevance) is None
    after = retrieve_then_rerank(index, encoder, query.text, 12, 5)
    assert first_answer_rank([hit.doc_id for hit in after], query.relevance) == 1


def test_candidate_recall_is_the_ceiling():
    index = BiEncoderIndex(SAMPLE_CHUNKS)
    encoder = CrossEncoder(SAMPLE_CHUNKS)
    narrow = evaluate_funnel(index, encoder, SAMPLE_QUERIES, 5, 5)
    wide = evaluate_funnel(index, encoder, SAMPLE_QUERIES, 12, 5)
    assert narrow.candidate_recall < wide.candidate_recall
    assert wide.candidate_recall == pytest.approx(1.0)
    # Reranking cannot fix a query whose answer was never a candidate.
    missed = [row for row in narrow.per_query if not row.candidate_recall]
    assert missed
    assert all(row.mrr == 0.0 for row in missed)


def test_funnel_beats_the_bi_encoder_on_the_measured_fixture():
    index = BiEncoderIndex(SAMPLE_CHUNKS)
    encoder = CrossEncoder(SAMPLE_CHUNKS)
    before = evaluate_bi_encoder(index, SAMPLE_QUERIES, 5)
    after = evaluate_funnel(index, encoder, SAMPLE_QUERIES, 12, 5)
    assert after.ndcg_at_k > before.ndcg_at_k
    assert after.mrr > before.mrr
    assert after.hit_rate > before.hit_rate


def test_full_rerank_is_at_least_as_good_as_the_narrow_funnel():
    index = BiEncoderIndex(SAMPLE_CHUNKS)
    encoder = CrossEncoder(SAMPLE_CHUNKS)
    funnel = evaluate_funnel(index, encoder, SAMPLE_QUERIES, 12, 5)
    full = evaluate_full_rerank(index, encoder, SAMPLE_QUERIES, 5)
    assert full.candidate_recall == 1.0
    assert full.ndcg_at_k >= funnel.ndcg_at_k


def test_oracle_is_the_upper_bound():
    oracle = evaluate_oracle(SAMPLE_QUERIES, 5)
    assert oracle.ndcg_at_k == pytest.approx(1.0)
    assert oracle.mrr == pytest.approx(1.0)
    assert oracle.hit_rate == pytest.approx(1.0)


def test_candidate_sweep_is_monotonic_in_recall():
    index = BiEncoderIndex(SAMPLE_CHUNKS)
    encoder = CrossEncoder(SAMPLE_CHUNKS)
    rows = sweep_candidate_k(index, encoder, SAMPLE_QUERIES, (1, 3, 5, 8, 12), 5)
    recalls = [recall for _k, recall, _ndcg, _mean in rows]
    assert recalls == sorted(recalls)
    assert rows[-1][1] == pytest.approx(1.0)


def test_funnel_validates_k():
    index = BiEncoderIndex(SAMPLE_CHUNKS)
    encoder = CrossEncoder(SAMPLE_CHUNKS)
    with pytest.raises(ValueError):
        retrieve_then_rerank(index, encoder, "x", 0, 5)
    with pytest.raises(ValueError):
        retrieve_then_rerank(index, encoder, "x", 5, 0)


# -- Latency and economics --------------------------------------------------


def test_latency_is_additive_and_linear_in_candidates():
    model = LatencyModel()
    assert model.funnel_ms(0) == pytest.approx(model.bi_encoder_ms() + model.rerank_fixed_ms)
    delta = model.funnel_ms(20) - model.funnel_ms(10)
    assert delta == pytest.approx(10 * model.rerank_ms_per_candidate)
    with pytest.raises(ValueError):
        model.funnel_ms(-1)


def test_network_latency_is_part_of_the_hosted_total():
    local = LatencyModel()
    hosted = LatencyModel(network_ms=85.0)
    assert hosted.funnel_ms(12) - local.funnel_ms(12) == pytest.approx(85.0)


def test_deployment_monthly_cost_and_break_even():
    hosted = Deployment("hosted", 0.0, 2.0, 85.0, True)
    self_hosted = Deployment("self", 1460.0, 0.02, 15.0, False)
    assert hosted.monthly_cost(100_000) == pytest.approx(200.0)
    assert self_hosted.monthly_cost(100_000) == pytest.approx(1462.0)
    assert break_even_queries(hosted, self_hosted) == pytest.approx(737_373.74, abs=0.1)
    with pytest.raises(ValueError):
        hosted.monthly_cost(-1)


def test_break_even_returns_none_for_parallel_cost_lines():
    first = Deployment("a", 10.0, 2.0, 1.0, False)
    second = Deployment("b", 20.0, 2.0, 1.0, False)
    assert break_even_queries(first, second) is None


def test_rerank_decision_has_an_explicit_branch_for_each_failure():
    base = dict(
        ndcg_before=0.80,
        ndcg_after=0.90,
        added_latency_ms=10.0,
        latency_budget_ms=100.0,
        monthly_queries=100_000,
        cost_per_1k_usd=0.02,
    )
    assert rerank_decision(**base)["verdict"] == "rerank"
    assert rerank_decision(**{**base, "candidate_recall": 0.9})["verdict"].startswith("fix first-stage")
    assert rerank_decision(**{**base, "ndcg_after": 0.805})["verdict"].startswith("gain too small")
    assert rerank_decision(**{**base, "added_latency_ms": 150.0})["verdict"].startswith("over latency")


# -- Hosted adapters --------------------------------------------------------


def test_cohere_request_and_response_round_trip():
    payload = cohere_rerank_request("q", ["a", "b"], top_n=2)
    assert payload == {
        "model": "rerank-v5.0-pro",
        "query": "q",
        "documents": ["a", "b"],
        "top_n": 2,
    }
    response = {
        "results": [
            {"index": 1, "relevance_score": 0.2},
            {"index": 0, "relevance_score": 0.9},
        ]
    }
    assert parse_cohere_rerank_response(response) == [(0, 0.9), (1, 0.2)]
    with pytest.raises(ValueError):
        cohere_rerank_request("q", ["a"], top_n=0)


def test_mixedbread_request_and_response_round_trip():
    payload = mixedbread_rerank_request("q", ["a", "b"])
    assert payload["model"] == "mixedbread-ai/mxbai-rerank-base-v2"
    assert payload["input"] == ["a", "b"]
    assert parse_mixedbread_rerank_response(
        {"data": [{"index": 1, "score": 0.1}, {"index": 0, "score": 0.8}]}
    ) == [(0, 0.8), (1, 0.1)]
    with pytest.raises(ValueError):
        parse_mixedbread_rerank_response({"data": [{"index": 0}]})


def test_hosted_reranker_uses_the_injected_transport_and_guards_indices():
    seen: list[dict] = []

    def transport(payload: dict) -> dict:
        seen.append(payload)
        return {"data": [{"index": 1, "score": 0.9}, {"index": 0, "score": 0.4}]}

    reranker = HostedReranker(
        build_request=mixedbread_rerank_request,
        parse_response=parse_mixedbread_rerank_response,
        transport=transport,
        model="mixedbread-ai/mxbai-rerank-base-v2",
        top_n=2,
    )
    rows = reranker.rerank("q", ["first", "second"])
    assert rows == [(1, 0.9, "second"), (0, 0.4, "first")]
    assert seen[0]["query"] == "q"

    bad = HostedReranker(
        build_request=mixedbread_rerank_request,
        parse_response=parse_mixedbread_rerank_response,
        transport=lambda payload: {"data": [{"index": 7, "score": 0.9}]},
        model="m",
    )
    with pytest.raises(ValueError):
        bad.rerank("q", ["only-one"])
