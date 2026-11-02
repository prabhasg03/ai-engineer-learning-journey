"""Tests for Topic 32 - standalone rewrites, expansion, HyDE, and the guards.

The tests are split by mechanism, then by measurement:

1. coreference and standalone-ification
2. PII scrubbing
3. drift and the rewrite/expansion guards
4. multi-query expansion
5. HyDE and its "probe, never evidence" contract
6. the policy that decides when not to rewrite
7. latency admission
8. the measured fixture claims

Every assertion is deterministic and offline. The measured block is a
regression test for *this fixture*: if the corpus, the stand-in encoder, or the
fusion depth changes, those numbers are allowed to move, but the lesson they
encode (raw turns fail, standalone fixes follow-ups, expansion fixes vocabulary
mismatch, HyDE hurts exact anchors, the guarded composition recovers) must
still hold.
"""

from __future__ import annotations

import pytest

from query_rewrite import (
    DEFAULT_COSTS,
    SAMPLE_DOCS,
    SAMPLE_QUERIES,
    Budget,
    GuardConfig,
    RetrievalStack,
    RewritePlan,
    StageCost,
    TemplateHypothesisGenerator,
    Turn,
    baseline_search,
    build_generation_context,
    content_terms,
    drift_score,
    evaluate,
    expand_query,
    full_pipeline_search,
    guard_expansion,
    guard_rewrite,
    guarded_expansions,
    guarded_hypothesis,
    head_phrase,
    hyde_search,
    make_standalone,
    multi_query_search,
    plan_rewrite,
    resolve_coreference,
    scrub_pii,
    standalone_search,
    tokenize,
    with_deadline,
)


@pytest.fixture(scope="module")
def stack() -> RetrievalStack:
    return RetrievalStack(SAMPLE_DOCS)


def query_by_id(query_id: str):
    return next(item for item in SAMPLE_QUERIES if item.query_id == query_id)


# ---------------------------------------------------------------------------
# 1. Tokenisation, head phrases, and coreference
# ---------------------------------------------------------------------------


def test_tokenize_keeps_identifiers_whole():
    assert tokenize("ERR_42P01 and hnsw.ef_search") == ["err_42p01", "and", "hnsw.ef_search"]


def test_content_terms_drop_question_scaffolding():
    assert content_terms("How do I rotate the signing certificate?") == [
        "rotate",
        "signing",
        "certificate",
    ]


def test_head_phrase_prefers_the_topic_before_the_verb():
    # "which X should I use" puts the topic before the question verb.
    assert head_phrase("Which pgvector index uses less memory for a large corpus?") == (
        "pgvector index uses less memory"
    )


def test_head_phrase_prefers_the_topic_after_the_verb():
    # "how do I rotate X" puts the topic after the question verb.
    assert head_phrase("How do I rotate the signing certificate for SAML SSO?") == (
        "signing certificate"
    )


def test_head_phrase_ignores_adverbs_and_question_verbs():
    assert head_phrase("How often are backups taken?") == "backups"
    assert head_phrase("What happens when a webhook delivery fails?") == "webhook delivery"


def test_resolve_coreference_prefixes_the_antecedent_for_a_pronoun():
    standalone, antecedent = resolve_coreference(
        "How long does it take?",
        (Turn("How do I rotate the signing certificate for SAML SSO?"),),
    )
    assert antecedent == "signing certificate"
    assert "signing certificate" in standalone
    assert standalone.endswith("How long does it take?")


def test_resolve_coreference_prefixes_an_elliptical_fragment():
    # No pronoun, but the fragment is too short to retrieve on its own.
    standalone, antecedent = resolve_coreference(
        "And the cost?",
        (Turn("Which pgvector index uses less memory for a large corpus?"),),
    )
    assert antecedent == "pgvector index uses less memory"
    assert standalone.startswith("pgvector index uses less memory")


def test_resolve_coreference_leaves_a_self_contained_turn_alone():
    follow_up = "How do I rotate the signing certificate for SAML SSO without downtime?"
    standalone, _antecedent = resolve_coreference(
        follow_up,
        (Turn("Which pgvector index uses less memory?"),),
    )
    assert standalone == follow_up


def test_resolve_coreference_without_history_is_identity():
    standalone, antecedent = resolve_coreference("How long does it take?", ())
    assert standalone == "How long does it take?"
    assert antecedent == ""


def test_make_standalone_reports_redactions_and_the_used_rewrite():
    query = next(
        item for item in SAMPLE_QUERIES if item.query_id == "c-cert"
    )
    decision = make_standalone(query)
    assert decision.accepted
    assert decision.used == decision.rewritten
    assert "signing certificate" in decision.used


# ---------------------------------------------------------------------------
# 2. PII scrubbing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dirty", "kind"),
    [
        ("my email is ada@example.com", "EMAIL"),
        ("call me on +1 415-555-0142", "PHONE"),
        ("my ssn is 123-45-6789", "SSN"),
        ("my card is 4111 1111 1111 1111", "CARD"),
        ("the host is 10.0.0.7", "IP"),
    ],
)
def test_scrub_pii_redacts_each_supported_kind(dirty: str, kind: str):
    clean, kinds = scrub_pii(dirty)
    assert kind in kinds
    assert f"[{kind}]" in clean
    assert dirty.split()[-1] not in clean


def test_scrub_pii_redacts_multiple_kinds_without_logging_values():
    clean, kinds = scrub_pii(
        "My email is ada@example.com and my card is 4111 1111 1111 1111, why is login failing?"
    )
    assert kinds == ("EMAIL", "CARD")
    assert "ada@example.com" not in clean
    assert "4111" not in clean
    assert "why is login failing?" in clean


def test_scrub_pii_is_a_noop_on_clean_text():
    text = "why is the refund policy different for annual plans?"
    assert scrub_pii(text) == (text, ())


# ---------------------------------------------------------------------------
# 3. Drift and the two guards
# ---------------------------------------------------------------------------


def test_drift_is_zero_for_an_identity_rewrite():
    assert drift_score("ERR_42P01", "ERR_42P01") == 0.0
    assert drift_score("rotate the signing certificate", "rotate the signing certificate") == 0.0


def test_drift_is_maximal_for_unrelated_plain_text():
    # Renormalisation matters: with no identifiers, a vacuous code_recall of
    # 1.0 must not give the rewrite a free 0.30 of "preserved".
    assert drift_score(
        "how do I rotate the signing certificate",
        "billing invoice refund policy",
    ) == 1.0


def test_drift_weights_a_dropped_identifier_heavily():
    # Half the terms survive, but the code does not, and the bigram is gone.
    assert drift_score("ERR_42P01 error", "error documentation") > 0.7


def test_guard_rejects_an_identifier_loss():
    decision = guard_rewrite("ERR_42P01 means missing table", "a database error means a missing table")
    assert not decision.accepted
    assert "dropped identifier" in decision.reason
    assert decision.used == "ERR_42P01 means missing table"


def test_guard_rejects_a_negation_loss():
    decision = guard_rewrite("Which plan does not include SSO?", "Which plan includes SSO?")
    assert not decision.accepted
    assert "negation" in decision.reason


def test_guard_rejects_an_unrelated_rewrite():
    decision = guard_rewrite(
        "how do I rotate the signing certificate",
        "billing invoice refund policy",
    )
    assert not decision.accepted
    assert "anchor terms" in decision.reason or "drift" in decision.reason


def test_guard_rejects_empty_and_oversize_rewrites():
    assert not guard_rewrite("q", "   ").accepted
    assert "empty" in guard_rewrite("q", "   ").reason
    oversize = guard_rewrite("q", "x" * 500)
    assert not oversize.accepted
    assert "exceeds" in oversize.reason


def test_guard_accepts_a_faithful_rewrite():
    decision = guard_rewrite(
        "how do I rotate the signing certificate",
        "rotate the signing certificate before it expires",
    )
    assert decision.accepted
    assert decision.drift < 0.4


def test_guard_config_validates_its_bounds():
    with pytest.raises(ValueError):
        GuardConfig(max_query_chars=0)
    with pytest.raises(ValueError):
        GuardConfig(max_drift=1.5)
    with pytest.raises(ValueError):
        GuardConfig(max_expansion_drift=-0.1)
    with pytest.raises(ValueError):
        GuardConfig(min_anchor_coverage=1.1)


# ---------------------------------------------------------------------------
# 4. Multi-query expansion
# ---------------------------------------------------------------------------


def test_expand_query_returns_distinct_variants():
    original = "client keeps getting rejected when it calls the API too often"
    variants = expand_query(original, 3)
    assert len(variants) == 3
    assert len({variant.lower() for variant in variants}) == 3
    assert original.lower() not in {variant.lower() for variant in variants}


def test_expand_query_honours_n():
    original = "client keeps getting rejected when it calls the API too often"
    assert expand_query(original, 0) == []
    assert len(expand_query(original, 1)) == 1
    assert len(expand_query(original, 2)) == 2


def test_expansion_moves_one_phrase_and_keeps_the_anchors():
    # If every synonym is applied at once, the variant loses all original
    # vocabulary and is indistinguishable from a topic change.
    original = "client keeps getting rejected when it calls the API too often"
    for variant in expand_query(original, 3):
        assert "client" in variant.lower()
        assert "api" in variant.lower()


def test_expansion_guard_is_relaxed_where_the_rewrite_guard_is_strict():
    # The query below is a legitimate paraphrase: it replaces the user's
    # vocabulary with the corpus's. Judged as a *replacement* it keeps too few
    # anchors; judged as an *addition* it is fine, because the original query
    # still contributes its own ranked list.
    original = "how do I avoid paying twice for the same request"
    candidate = "prevent duplicate charges for the same request"

    strict = guard_rewrite(original, candidate)
    relaxed = guard_expansion(original, candidate)

    assert not strict.accepted
    assert "anchor terms" in strict.reason
    assert relaxed.accepted
    assert relaxed.drift < GuardConfig().max_expansion_drift


def test_expansion_guard_still_rejects_identifier_and_negation_loss():
    dropped_code = guard_expansion("ERR_42P01 missing table", "database error documentation")
    assert not dropped_code.accepted
    assert "identifier" in dropped_code.reason

    dropped_negation = guard_expansion(
        "Which plan does not include SSO?",
        "documentation for plan include sso",
    )
    assert not dropped_negation.accepted
    assert "negation" in dropped_negation.reason


def test_guarded_expansions_filters_every_rejection():
    accepted, decisions = guarded_expansions("Which plan does not include SSO?", 3)
    assert decisions
    assert accepted == []
    assert all(not decision.accepted for decision in decisions)


# ---------------------------------------------------------------------------
# 5. HyDE
# ---------------------------------------------------------------------------


def test_template_hypothesis_is_answer_shaped():
    passage = TemplateHypothesisGenerator()(
        "client keeps getting rejected when it calls the API too often"
    )
    assert "429" in passage or "rate limit" in passage
    assert "?" not in passage
    assert len(passage.split()) > 20


def test_template_hypothesis_echoes_an_unknown_query_instead_of_inventing():
    passage = TemplateHypothesisGenerator()("zorblax fluxgate")
    assert passage == "zorblax fluxgate is described in the documentation."


def test_template_hypothesis_is_deterministic_and_counts_calls():
    generator = TemplateHypothesisGenerator()
    first = generator("how do I avoid paying twice for the same request")
    second = generator("how do I avoid paying twice for the same request")
    assert first == second
    assert generator.calls == 2


def test_hypothesis_guard_rejects_a_dropped_identifier():
    passage, decision = guarded_hypothesis(
        "ERR_42P01 missing table",
        generate=lambda _query: "A database error usually means a migration did not run.",
    )
    assert passage is None
    assert not decision.accepted
    assert "identifier" in decision.reason


def test_hypothesis_guard_rejects_a_dropped_negation():
    passage, decision = guarded_hypothesis(
        "Which plan does not include SSO?",
        generate=lambda _query: "The plan includes SAML SSO and SCIM provisioning.",
    )
    assert passage is None
    assert not decision.accepted
    assert "negation" in decision.reason


def test_generation_context_never_includes_the_hypothesis():
    payload = build_generation_context(
        "how do I rotate the certificate",
        [SAMPLE_DOCS[0]],
        hypothetical="SECRET HYPOTHETICAL TEXT",
    )
    assert [passage["doc_id"] for passage in payload["passages"]] == ["cert-rotation"]
    assert payload["hypothesis_used_for_retrieval_only"] is True
    assert "SECRET HYPOTHETICAL TEXT" not in repr(payload)


# ---------------------------------------------------------------------------
# 6. Rewrite policy: when not to rewrite
# ---------------------------------------------------------------------------


def test_plan_declines_negation():
    plan = plan_rewrite("Which plan does not include SSO?")
    assert plan == RewritePlan(False, False, "negation: paraphrases may flip polarity")


def test_plan_declines_identifier_only_queries():
    assert plan_rewrite("ERR_42P01").expand is False
    assert "identifier" in plan_rewrite("ERR_42P01").reason


def test_plan_declines_short_keyword_queries():
    plan = plan_rewrite("hnsw.ef_search")
    assert plan.expand is False
    assert "keyword" in plan.reason


def test_plan_allows_natural_language_queries():
    plan = plan_rewrite("client keeps getting rejected when it calls the API too often")
    assert plan.expand is True
    assert plan.hyde is True


def test_multi_query_policy_declines_expansion_for_an_identifier(
    stack: RetrievalStack,
) -> None:
    _hits, used = multi_query_search(stack)(query_by_id("x-code"))
    assert used == "ERR_42P01"
    assert " | " not in used


def test_hyde_respects_the_policy_by_default(stack: RetrievalStack) -> None:
    _hits, used = hyde_search(stack)(query_by_id("x-code"))
    assert used == "ERR_42P01"
    assert "<hyde>" not in used


def test_hyde_ignore_policy_demonstrates_the_failure(stack: RetrievalStack) -> None:
    _hits, used = hyde_search(stack, ignore_policy=True)(query_by_id("x-code"))
    assert "<hyde>" in used


# ---------------------------------------------------------------------------
# 7. Latency admission
# ---------------------------------------------------------------------------


def test_budget_totals_and_admission():
    budget = Budget(p95_ms=800.0)
    assert budget.total("standalone_rewrite", "retrieval") == 444.0
    assert budget.fits("standalone_rewrite", "retrieval")
    assert not budget.fits("standalone_rewrite", "multi_query", "retrieval")


def test_budget_rejects_a_nonpositive_deadline():
    with pytest.raises(ValueError):
        Budget(p95_ms=0.0)


def test_stage_cost_rejects_an_inverted_percentile():
    with pytest.raises(ValueError):
        StageCost("bad", 100.0, 50.0)


def test_with_deadline_calls_the_generator_when_it_fits():
    calls: list[str] = []

    def generate(query: str) -> str:
        calls.append(query)
        return "generated"

    text, used = with_deadline(generate, "raw query", Budget(p95_ms=1100.0))
    assert (text, used) == ("generated", True)
    assert calls == ["raw query"]


def test_with_deadline_falls_back_without_calling_when_over_budget():
    calls: list[str] = []

    def generate(query: str) -> str:
        calls.append(query)
        return "generated"

    text, used = with_deadline(generate, "raw query", Budget(p95_ms=300.0))
    assert (text, used) == ("raw query", False)
    assert calls == []
    assert DEFAULT_COSTS["hyde_generate"].p95_ms > 300.0


# ---------------------------------------------------------------------------
# 8. Measured claims on this fixture
# ---------------------------------------------------------------------------


def _results(stack: RetrievalStack):
    pipelines = [
        ("baseline", baseline_search(stack)),
        ("standalone", standalone_search(stack)),
        ("multi", multi_query_search(stack, 3)),
        ("hyde", hyde_search(stack, ignore_policy=True)),
        ("full", full_pipeline_search(stack, n_expansions=3)),
    ]
    return {name: evaluate(stack, SAMPLE_QUERIES, search, name, 5) for name, search in pipelines}


def test_retrieval_stack_is_deterministic(stack: RetrievalStack):
    first = [(hit.doc_id, hit.rank) for hit in stack.search("ERR_42P01", 5)]
    second = [(hit.doc_id, hit.rank) for hit in stack.search("ERR_42P01", 5)]
    assert first == second


def test_exact_code_query_survives_fusion_at_rank_one(stack: RetrievalStack):
    # Regression guard: a shallow dense candidate list used to hide the
    # document that BM25 ranked first, producing a spurious alphabetical tie.
    hits = stack.search("ERR_42P01", 5)
    assert hits[0].doc_id == "postgres-errors"


def test_baseline_is_weak_on_conversational_and_underspecified_turns(stack: RetrievalStack):
    baseline = _results(stack)["baseline"]
    families = baseline.by_family()
    assert baseline.hit_rate == pytest.approx(0.4)
    assert baseline.mrr == pytest.approx(0.35)
    assert families["conversational"][0] == pytest.approx(0.25)
    assert families["underspecified"][0] == pytest.approx(0.0)


def test_standalone_fixes_conversational_queries(stack: RetrievalStack):
    results = _results(stack)
    baseline = results["baseline"].by_family()
    standalone = results["standalone"].by_family()
    assert standalone["conversational"][0] == pytest.approx(1.0)
    assert standalone["conversational"][1] > baseline["conversational"][1]
    assert results["standalone"].hit_rate > results["baseline"].hit_rate


def test_expansion_fixes_the_vocabulary_mismatch(stack: RetrievalStack):
    results = _results(stack)
    standalone = results["standalone"].by_family()
    multi = results["multi"].by_family()
    assert standalone["underspecified"][0] == pytest.approx(0.0)
    assert multi["underspecified"][0] == pytest.approx(1.0)
    assert results["multi"].hit_rate == pytest.approx(1.0)


def test_hyde_loses_the_exact_code_query(stack: RetrievalStack):
    rank_by_id = {
        query_id: rank
        for query_id, _family, rank, _used in _results(stack)["hyde"].per_query
    }
    assert rank_by_id["x-code"] is None
    assert rank_by_id["x-negation"] == 2


def test_hyde_hurts_the_adversarial_family(stack: RetrievalStack):
    hyde = _results(stack)["hyde"].by_family()
    assert hyde["adversarial"][0] == pytest.approx(2 / 3)
    assert hyde["adversarial"][1] == pytest.approx(0.5)


def test_full_pipeline_restores_adversarial_queries(stack: RetrievalStack):
    results = _results(stack)
    full = results["full"].by_family()
    assert full["adversarial"][0] == pytest.approx(1.0)
    assert full["adversarial"][1] == pytest.approx(1.0)

    rank_by_id = {
        query_id: rank
        for query_id, _family, rank, _used in results["full"].per_query
    }
    assert rank_by_id["x-code"] == 1
    assert rank_by_id["x-negation"] == 1


def test_full_pipeline_dominates_the_simpler_pipelines(stack: RetrievalStack):
    results = _results(stack)
    assert results["full"].hit_rate == pytest.approx(1.0)
    assert results["full"].mrr >= max(
        result.mrr for name, result in results.items() if name != "full"
    ) - 1e-9
    assert results["full"].mrr == pytest.approx(0.95)
