"""Tests for Topic 34f - Self-RAG lab."""

from __future__ import annotations

import pytest

import selfrag_lab as lab


@pytest.fixture(scope="module")
def corpus() -> list[lab.Chunk]:
    return lab.build_corpus()


@pytest.fixture(scope="module")
def queries() -> list[lab.EvalQuery]:
    return lab.build_queries()


@pytest.fixture(scope="module")
def by_name(queries: list[lab.EvalQuery]) -> dict[str, lab.EvalQuery]:
    return {query.name: query for query in queries}


@pytest.fixture(scope="module")
def result() -> dict[str, object]:
    return lab.run_lab()


# ---------------------------------------------------------------------------
# Corpus and text utilities
# ---------------------------------------------------------------------------


def test_corpus_shape(corpus: list[lab.Chunk]) -> None:
    assert len(corpus) == 9
    assert {chunk.doc_id for chunk in corpus} == {
        "acme-policy",
        "acme-runbook",
        "acme-security",
    }
    assert {chunk.heading for chunk in corpus} >= {"SEV1 Response", "Access Review"}


def test_chunk_ids_are_unique(corpus: list[lab.Chunk]) -> None:
    ids = [chunk.chunk_id for chunk in corpus]
    assert len(ids) == len(set(ids))
    assert "acme-policy::sev1-response" in ids
    assert "acme-security::access-review" in ids


def test_chunk_token_count_and_index_text(corpus: list[lab.Chunk]) -> None:
    chunk = next(item for item in corpus if item.chunk_id == "acme-runbook::backups")
    assert chunk.tokens == len(chunk.text.split()) == 25
    assert chunk.index_text.startswith("Backups. Backups are encrypted with AES-256")


def test_tokenize_and_content_terms() -> None:
    assert lab.tokenize("SEV1: 15 minutes!") == ["sev1", "15", "minutes"]
    assert lab.content_terms("What is the SEV1 response target?") == [
        "sev1",
        "response",
        "target",
    ]
    assert lab.content_terms("the of and") == []


def test_stem_normalizes_domain_plurals() -> None:
    assert lab.stem("requirements") == "require"
    assert lab.stem("requirement") == "require"
    assert lab.stem("retention") == "retain"
    assert lab.stem("retained") == "retain"
    assert lab.stem("approval") == "approve"
    assert lab.stem("policies") == "policy"
    assert lab.stem("access") == "access"


def test_stem_set_deduplicates_but_has_a_known_gap() -> None:
    # "logs" and "log" collapse, but the suffix stripper turns "logging" into
    # "logg", so the two forms do not meet. This is exactly the kind of small
    # vocabulary gap a real embedding model would absorb and a stemmer will not.
    assert lab.stem_set(["logs", "log"]) == {"log"}
    assert lab.stem_set(["logging"]) == {"logg"}


def test_split_sentences() -> None:
    assert lab.split_sentences("One. Two? Three!") == ["One.", "Two?", "Three!"]
    assert lab.split_sentences("   ") == []


def test_bm25_ranks_the_obvious_chunk(corpus: list[lab.Chunk]) -> None:
    assert lab.retrieve(corpus, "SEV1 response target", 1)[0][0].chunk_id == (
        "acme-policy::sev1-response"
    )
    assert lab.retrieve(corpus, "backup recovery point objective", 1)[0][0].chunk_id == (
        "acme-runbook::backups"
    )
    assert lab.retrieve(corpus, "audit logs retained", 1)[0][0].chunk_id == (
        "acme-policy::data-retention"
    )


def test_bm25_scores_are_positive_and_sorted(corpus: list[lab.Chunk]) -> None:
    hits = lab.retrieve(corpus, "privileged access MFA", 3)
    scores = [score for _, score in hits]
    assert len(hits) == 3
    assert scores == sorted(scores, reverse=True)
    assert scores[0] > 0


# ---------------------------------------------------------------------------
# Reflection token proxies
# ---------------------------------------------------------------------------


def test_entity_terms_extracts_acronyms_and_numbers() -> None:
    assert lab.entity_terms("What is the SEV1 response target?") == {"sev1"}
    assert lab.entity_terms("Do privileged sessions require MFA?") == {"mfa"}
    assert lab.entity_terms("What is the GDPR transfer mechanism?") == {"gdpr"}
    assert lab.entity_terms("How many hours?") == set()


def test_is_relevant_accepts_the_matching_severity(corpus: list[lab.Chunk]) -> None:
    by_id = {chunk.chunk_id: chunk for chunk in corpus}
    assert lab.is_relevant(
        "What is the SEV1 response target?", by_id["acme-policy::sev1-response"]
    ) == "relevant"


def test_is_relevant_entity_guard_blocks_the_sibling(corpus: list[lab.Chunk]) -> None:
    """Both chunks share "response target"; only one mentions SEV1."""
    by_id = {chunk.chunk_id: chunk for chunk in corpus}
    assert lab.is_relevant(
        "What is the SEV1 response target?", by_id["acme-policy::sev2-response"]
    ) == "irrelevant"
    assert lab.is_relevant(
        "What is the SEV2 response target?", by_id["acme-policy::sev1-response"]
    ) == "irrelevant"


def test_is_relevant_has_a_partial_band(corpus: list[lab.Chunk]) -> None:
    by_id = {chunk.chunk_id: chunk for chunk in corpus}
    label = lab.is_relevant("audit quarterly review", by_id["acme-policy::data-retention"])
    assert label == "partial"


def test_is_relevant_returns_a_known_label(corpus: list[lab.Chunk]) -> None:
    for chunk in corpus:
        assert lab.is_relevant("audit quarterly review", chunk) in {
            "relevant",
            "partial",
            "irrelevant",
        }


def test_best_sentence_picks_the_fact(corpus: list[lab.Chunk]) -> None:
    by_id = {chunk.chunk_id: chunk for chunk in corpus}
    assert lab.best_sentence(
        "What is the SEV1 response target?", by_id["acme-policy::sev1-response"]
    ) == "The response target is 15 minutes."
    assert lab.best_sentence(
        "What is the backup recovery point objective?", by_id["acme-runbook::backups"]
    ) == "The recovery point objective is 4 hours."


def test_broad_query_detection(by_name: dict[str, lab.EvalQuery]) -> None:
    assert lab.broad_query(by_name["access"].query)
    assert not lab.broad_query(by_name["sev1"].query)


def test_candidate_from_evidence_is_extractive(
    corpus: list[lab.Chunk], by_name: dict[str, lab.EvalQuery]
) -> None:
    hits = [chunk for chunk, _ in lab.retrieve(corpus, by_name["sev1"].query, 1)]
    candidate = lab.candidate_from_evidence(by_name["sev1"].query, hits)
    assert candidate.source == "evidence"
    assert candidate.grounded
    assert candidate.text == "The response target is 15 minutes."


def test_broad_candidate_stays_under_budget(
    corpus: list[lab.Chunk], by_name: dict[str, lab.EvalQuery]
) -> None:
    hits = [chunk for chunk, _ in lab.retrieve(corpus, by_name["access"].query, 3)]
    candidate = lab.candidate_from_evidence(by_name["access"].query, hits)
    assert len(candidate.text.split()) <= 120
    assert "Managers approve" in candidate.text
    assert "MFA" in candidate.text


def test_candidate_without_hits_is_empty(by_name: dict[str, lab.EvalQuery]) -> None:
    candidate = lab.candidate_from_evidence(by_name["sev1"].query, [])
    assert candidate.source == "none"
    assert candidate.text == ""
    assert not candidate.grounded
    assert candidate.chunk_ids == ()


def test_support_full_partial_none(corpus: list[lab.Chunk]) -> None:
    chunk = next(item for item in corpus if item.chunk_id == "acme-policy::data-retention")
    full = lab.Candidate(
        "Audit logs are kept for 7 years.", "evidence", (chunk.chunk_id,), True
    )
    partial = lab.Candidate(
        "Audit logs are kept for 7 years. A claim not in the chunk.",
        "evidence",
        (chunk.chunk_id,),
        True,
    )
    missing = lab.Candidate(
        "Something else entirely.", "evidence", (chunk.chunk_id,), True
    )
    assert lab.support(full, chunk.text) == "full"
    assert lab.support(partial, chunk.text) == "partial"
    assert lab.support(missing, chunk.text) == "none"


def test_support_parametric_requires_matching_evidence(corpus: list[lab.Chunk]) -> None:
    chunk = next(item for item in corpus if item.chunk_id == "acme-policy::data-retention")
    candidate = lab.Candidate("Standard Contractual Clauses", "parametric", (), False)
    assert lab.support(candidate, chunk.text) == "none"
    assert lab.support(candidate, "We use Standard Contractual Clauses.") == "full"


def test_utility_matches_the_answer_shape() -> None:
    factual = lab.Candidate("Audit logs are kept for 7 years.", "evidence", (), True)
    vague = lab.Candidate("Audit logs.", "evidence", (), True)
    yes_no = lab.Candidate("All privileged sessions require MFA.", "evidence", (), True)
    assert lab.utility("How long are audit logs retained?", factual) == 5
    assert lab.utility("How long are audit logs retained?", vague) == 2
    assert lab.utility("Do privileged sessions require MFA?", yes_no) == 5
    assert lab.utility("What are the access requirements?", factual) == 4
    assert lab.utility("Anything", lab.Candidate("", "none", (), False)) == 1


def test_critique_rejected_rule() -> None:
    assert lab.Critique("yes", (), "partial", 5).rejected
    assert lab.Critique("yes", (), "none", 5).rejected
    assert lab.Critique("yes", (), "full", 2).rejected
    assert not lab.Critique("yes", (), "full", 3).rejected


# ---------------------------------------------------------------------------
# Decide to retrieve
# ---------------------------------------------------------------------------


def test_needs_retrieval_matches_the_query_kind(
    queries: list[lab.EvalQuery],
) -> None:
    for query in queries:
        expected = query.kind != "no-retrieval"
        assert lab.needs_retrieval(query.query) is expected, query.name


def test_needs_retrieval_saves_four_calls(queries: list[lab.EvalQuery]) -> None:
    skipped = [query.name for query in queries if not lab.needs_retrieval(query.query)]
    assert skipped == ["math", "capital", "rag-def", "greeting"]


def test_parametric_answers(by_name: dict[str, lab.EvalQuery]) -> None:
    assert lab.parametric_answer(by_name["math"].query) == ("51", 5)
    assert lab.parametric_answer(by_name["capital"].query) == ("Paris", 5)
    assert lab.parametric_answer(by_name["rag-def"].query) == (
        "Retrieval-Augmented Generation",
        5,
    )
    assert lab.parametric_answer(by_name["greeting"].query) == ("Hello", 5)
    assert lab.parametric_answer(by_name["gdpr"].query) == (
        "Standard Contractual Clauses",
        4,
    )


def test_parametric_answer_is_absent_for_corpus_questions(
    by_name: dict[str, lab.EvalQuery],
) -> None:
    for name in ("sev1", "sev2", "backup", "mfa", "audit", "customer", "access", "ceo"):
        assert lab.parametric_answer(by_name[name].query) is None


def test_rewrite_customer_notice_adds_domain_terms() -> None:
    rewritten = lab.rewrite_query("How quickly must we tell customers about an outage?")
    assert rewritten != "How quickly must we tell customers about an outage?"
    for term in ("within", "hours", "notify", "notice", "customer", "incident"):
        assert term in rewritten


def test_rewrite_gdpr_only_normalizes_the_plural() -> None:
    rewritten = lab.rewrite_query(
        "What is the GDPR data transfer mechanism for EU customers?"
    )
    assert rewritten.endswith("eu customer")
    assert "gdpr" in rewritten


def test_rewrite_leaves_unknown_queries_alone() -> None:
    assert lab.rewrite_query("What is the CEO home address?") == (
        "What is the CEO home address?"
    )
    assert lab.rewrite_query("What are the access requirements?") == (
        "What are the access requirements?"
    )


def test_rewrite_is_deterministic() -> None:
    query = "How quickly must we tell customers about an outage?"
    assert lab.rewrite_query(query) == lab.rewrite_query(query)


def test_answer_ok_requires_every_fact() -> None:
    assert lab.answer_ok("Customer notice is sent within 72 hours.", ("72 hours",))
    assert not lab.answer_ok("Customer notice is sent within 72 hours.", ("72 hours", "MFA"))
    assert not lab.answer_ok("anything", ())


# ---------------------------------------------------------------------------
# Baseline pipeline
# ---------------------------------------------------------------------------


def test_baseline_retrieves_every_time(result: dict[str, object]) -> None:
    baseline = result["baseline"]
    assert all(item.retrieval_calls == 1 for item in baseline)
    assert result["base_retrieval"] == 13


def test_baseline_answers_easy_corpus_questions(
    result: dict[str, object],
) -> None:
    by_name = {item.query.name: item for item in result["baseline"]}
    for name in ("sev1", "sev2", "backup", "mfa", "audit"):
        item = by_name[name]
        assert item.answer_ok
        assert item.grounded
        assert item.action == "answer"


def test_baseline_is_grounded_on_only_six_answers(
    result: dict[str, object],
) -> None:
    assert result["base_grounded"] == 6
    assert result["base_unsupported"] == 5


def test_baseline_misses_the_weak_and_unanswerable_queries(
    result: dict[str, object],
) -> None:
    by_name = {item.query.name: item for item in result["baseline"]}
    for name in ("customer", "ceo"):
        item = by_name[name]
        assert not item.answer_ok
        assert item.action == "no-answer"
        assert item.answer == "I don't know."


def test_baseline_answers_gdpr_without_grounding(result: dict[str, object]) -> None:
    item = next(item for item in result["baseline"] if item.query.name == "gdpr")
    assert item.answer_ok
    assert not item.grounded
    assert item.answer == "Standard Contractual Clauses"


def test_baseline_never_abstains(result: dict[str, object]) -> None:
    assert not any(item.abstained for item in result["baseline"])


# ---------------------------------------------------------------------------
# Self-RAG pipeline
# ---------------------------------------------------------------------------


def test_self_rag_skips_retrieval_for_parametric_questions(
    result: dict[str, object],
) -> None:
    by_name = {item.query.name: item for item in result["self_rag"]}
    for name in ("math", "capital", "rag-def", "greeting"):
        item = by_name[name]
        assert item.action == "answer_parametric"
        assert item.retrieval_calls == 0
        assert item.context_tokens == 0
        assert item.answer_ok
        assert not item.grounded


def test_self_rag_answers_with_short_evidence_spans(
    result: dict[str, object],
) -> None:
    by_name = {item.query.name: item for item in result["self_rag"]}
    for name in ("sev1", "sev2", "backup", "mfa", "audit"):
        item = by_name[name]
        assert item.action == "answer_evidence"
        assert item.grounded
        assert item.context_tokens < 30


def test_self_rag_rewrites_the_customer_query(
    result: dict[str, object],
) -> None:
    item = next(item for item in result["self_rag"] if item.query.name == "customer")
    assert item.action == "answer_evidence"
    assert item.retrieval_calls == 2
    assert item.answer_ok
    assert item.grounded
    actions = [step.action for step in item.steps]
    assert actions.count("retrieve") == 1
    assert actions.count("rewrite") == 1
    assert any("notify" in step.detail for step in item.steps if step.action == "rewrite")
    assert any("[IsSup]=full" in step.detail for step in item.steps)


def test_self_rag_broad_query_combines_chunks(
    result: dict[str, object],
) -> None:
    item = next(item for item in result["self_rag"] if item.query.name == "access")
    assert item.action == "answer_evidence"
    assert item.answer_ok
    assert "MFA" in item.answer
    assert "Managers approve" in item.answer
    assert item.context_tokens <= 120


def test_self_rag_abstains_on_gdpr_despite_a_correct_parametric_answer(
    result: dict[str, object],
) -> None:
    """The parametric answer is correct but no passage supports it."""
    item = next(item for item in result["self_rag"] if item.query.name == "gdpr")
    assert item.action == "abstain"
    assert item.abstained
    assert not item.answer_ok
    assert item.critique is not None
    assert item.critique.support == "none"
    assert any(
        "parametric fallback" in step.detail and "Standard Contractual Clauses" in step.detail
        for step in item.steps
    )
    assert any("no retrieved evidence" in step.detail for step in item.steps)


def test_self_rag_abstains_on_unanswerable_query(
    result: dict[str, object],
) -> None:
    item = next(item for item in result["self_rag"] if item.query.name == "ceo")
    assert item.action == "abstain"
    assert item.abstained
    assert item.context_tokens == 0
    assert item.critique is not None
    assert item.critique.utility == 1


def test_self_rag_flips_are_the_two_abstentions(result: dict[str, object]) -> None:
    assert sorted(item.query.name for item in result["flips"]) == ["ceo", "gdpr"]


def test_self_rag_is_never_wrong(result: dict[str, object]) -> None:
    assert result["rag_wrong"] == 0
    assert not any(
        not item.answer_ok and not item.abstained for item in result["self_rag"]
    )


# ---------------------------------------------------------------------------
# Aggregate measurements
# ---------------------------------------------------------------------------


def test_correctness_is_flat_but_grounding_improves(result: dict[str, object]) -> None:
    assert result["base_correct"] == 11
    assert result["rag_correct"] == 11
    assert result["base_grounded"] == 6
    assert result["rag_grounded"] == 7
    assert result["base_unsupported"] == 5
    assert result["rag_unsupported"] == 4


def test_self_rag_uses_fewer_retrievals_and_tokens(result: dict[str, object]) -> None:
    assert result["base_retrieval"] == 13
    assert result["rag_retrieval"] == 11
    assert result["base_tokens"] == 887
    assert result["rag_tokens"] == 206
    assert result["rag_tokens"] < result["base_tokens"] * 0.25


def test_self_rag_is_cheaper_but_slower(result: dict[str, object]) -> None:
    assert result["rag_cost"] < result["base_cost"]
    assert result["rag_ms"] > result["base_ms"]
    assert result["base_cost"] == pytest.approx(0.002424)
    assert result["rag_cost"] == pytest.approx(0.001592)


def test_cost_per_correct_answer_drops(result: dict[str, object]) -> None:
    base_per_correct = result["base_cost"] / result["base_correct"]
    rag_per_correct = result["rag_cost"] / result["rag_correct"]
    assert rag_per_correct < base_per_correct


def test_cost_model_charges_every_retrieval_pass(
    result: dict[str, object],
) -> None:
    gdpr = next(item for item in result["self_rag"] if item.query.name == "gdpr")
    assert gdpr.retrieval_calls == 2
    cost = lab.estimate_cost(gdpr)
    assert cost.retrieval == pytest.approx(2 * lab.RETRIEVAL_COST)
    assert cost.rewrite == pytest.approx(lab.REWRITE_COST)


def test_cost_model_charges_critique_per_chunk() -> None:
    result = lab.PipelineResult(
        "test",
        lab.EvalQuery("x", "x", ("x",), "retrieval"),
        "answer",
        "x",
        True,
        True,
        False,
        0,
        100,
        None,
        [
            lab.Step(
                "critique",
                "[IsRel] a=relevant, b=irrelevant, c=partial",
            )
        ],
    )
    cost = lab.estimate_cost(result)
    assert cost.critique == pytest.approx(3 * lab.CRITIQUE_COST_PER_CHUNK)
    assert cost.generation == pytest.approx(100 / 1000 * lab.GEN_COST_PER_1K)


def test_run_lab_returns_every_section(result: dict[str, object]) -> None:
    for key in (
        "chunks",
        "queries",
        "baseline",
        "self_rag",
        "base_correct",
        "base_grounded",
        "base_unsupported",
        "base_wrong",
        "rag_correct",
        "rag_grounded",
        "rag_unsupported",
        "rag_wrong",
        "rag_abstain",
        "base_retrieval",
        "rag_retrieval",
        "base_tokens",
        "rag_tokens",
        "base_cost",
        "rag_cost",
        "base_ms",
        "rag_ms",
        "flips",
    ):
        assert key in result
    assert len(result["baseline"]) == len(result["self_rag"]) == 13
