"""Tests for Topic 34e - Corrective RAG lab."""

from __future__ import annotations

import pytest

import crag_lab as lab


@pytest.fixture(scope="module")
def corpus() -> tuple[list[lab.Chunk], list[lab.Chunk]]:
    return lab.build_corpus()


@pytest.fixture(scope="module")
def queries() -> list[lab.EvalQuery]:
    return lab.build_queries()


@pytest.fixture(scope="module")
def result() -> dict[str, object]:
    return lab.run_lab()


# ---------------------------------------------------------------------------
# Corpus and text utilities
# ---------------------------------------------------------------------------


def test_corpus_shape(corpus: tuple[list[lab.Chunk], list[lab.Chunk]]) -> None:
    internal, web = corpus
    assert len(internal) == 9
    assert len(web) == 3
    assert {chunk.source for chunk in internal} == {"internal"}
    assert {chunk.source for chunk in web} == {"web"}


def test_chunk_ids_are_unique(corpus: tuple[list[lab.Chunk], list[lab.Chunk]]) -> None:
    internal, web = corpus
    ids = [chunk.chunk_id for chunk in internal + web]
    assert len(ids) == len(set(ids))
    assert "acme-policy::incident-severity" in ids
    assert "web-gdpr::transfer-mechanisms" in ids


def test_tokenize_and_content_terms() -> None:
    assert lab.tokenize("SEV1: 15 minutes!") == ["sev1", "15", "minutes"]
    assert lab.content_terms("What is the SEV1 response target?") == [
        "sev1",
        "response",
        "target",
    ]


def test_stem_handles_plurals_and_suffixes() -> None:
    assert lab.stem("policies") == "policy"
    assert lab.stem("reviewed") == "review"
    assert lab.stem("approval") == "approve"
    assert lab.stem("keys") == "key"
    assert lab.stem("access") == "access"


def test_split_sentences() -> None:
    assert lab.split_sentences("One. Two? Three!") == ["One.", "Two?", "Three!"]
    assert lab.split_sentences("   ") == []


# ---------------------------------------------------------------------------
# Retrieval and grading
# ---------------------------------------------------------------------------


def test_bm25_ranks_easy_queries(corpus: tuple[list[lab.Chunk], list[lab.Chunk]]) -> None:
    internal, _ = corpus
    assert lab.retrieve(internal, "SEV1 response target", 1)[0][0].chunk_id == (
        "acme-policy::incident-severity"
    )
    assert lab.retrieve(internal, "backup recovery point objective", 1)[0][0].chunk_id == (
        "acme-runbook::backups"
    )
    assert lab.retrieve(internal, "audit logs retained", 1)[0][0].chunk_id == (
        "acme-policy::data-retention"
    )


def test_grade_correct_ambiguous_incorrect(
    corpus: tuple[list[lab.Chunk], list[lab.Chunk]],
) -> None:
    internal, _ = corpus
    sev1 = next(chunk for chunk in internal if chunk.chunk_id == "acme-policy::incident-severity")
    vendor = next(chunk for chunk in internal if chunk.chunk_id == "acme-policy::vendor-approval")
    backups = next(chunk for chunk in internal if chunk.chunk_id == "acme-runbook::backups")

    assert lab.grade_chunk(sev1, "What is the SEV1 response target?", 5.0).label == "correct"
    assert lab.grade_chunk(vendor, "What is the SEV1 response target?", 0.1).label == "incorrect"
    assert lab.grade_chunk(vendor, "vendor review requirements", 1.0).label in {
        "correct",
        "ambiguous",
    }
    assert lab.grade_chunk(backups, "backup recovery point objective", 4.0).label == "correct"


def test_grade_is_bounded(corpus: tuple[list[lab.Chunk], list[lab.Chunk]]) -> None:
    internal, _ = corpus
    for chunk in internal:
        grade = lab.grade_chunk(chunk, "backup recovery point objective", 1.0)
        assert 0.0 <= grade.coverage <= 1.0
        assert grade.phrase_hits >= 0
        assert grade.label in {"correct", "ambiguous", "incorrect"}


def test_grade_all_returns_one_grade_per_hit(
    corpus: tuple[list[lab.Chunk], list[lab.Chunk]],
) -> None:
    internal, _ = corpus
    hits = lab.retrieve(internal, "privileged access MFA", 3)
    grades = lab.grade_all(hits, "privileged access MFA")
    assert len(grades) == len(hits) == 3
    assert all(grade.chunk is hit[0] for grade, hit in zip(grades, hits))


# ---------------------------------------------------------------------------
# Corrective actions
# ---------------------------------------------------------------------------


def test_rewrite_customer_notice_adds_domain_terms() -> None:
    rewritten = lab.rewrite_query("How quickly must we tell customers about an outage?")
    assert rewritten != "How quickly must we tell customers about an outage?"
    for term in ("within", "hours", "notify", "customer", "incident"):
        assert term in rewritten


def test_rewrite_gdpr_adds_transfer_terms() -> None:
    rewritten = lab.rewrite_query("What is the GDPR data transfer mechanism for EU customers?")
    for term in ("data", "protection", "cross-border", "clauses", "adequacy"):
        assert term in rewritten


def test_rewrite_unanswerable_is_unchanged() -> None:
    query = "What is the CEO home address?"
    assert lab.rewrite_query(query) == query


def test_rewrite_is_deterministic() -> None:
    query = "What are the access requirements?"
    assert lab.rewrite_query(query) == lab.rewrite_query(query)


def test_refine_keeps_the_answer_and_drops_noise(
    corpus: tuple[list[lab.Chunk], list[lab.Chunk]],
) -> None:
    internal, _ = corpus
    sev1 = next(chunk for chunk in internal if chunk.chunk_id == "acme-policy::incident-severity")
    text, tokens, relevant = lab.refine([sev1], "What is the SEV1 response target?")
    assert "15 minutes" in text
    assert tokens < sev1.tokens
    assert relevant > 0


def test_refine_returns_empty_without_overlap(
    corpus: tuple[list[lab.Chunk], list[lab.Chunk]],
) -> None:
    internal, _ = corpus
    backups = next(chunk for chunk in internal if chunk.chunk_id == "acme-runbook::backups")
    text, tokens, relevant = lab.refine([backups], "CEO home address")
    assert text == ""
    assert tokens == 0
    assert relevant == 0


def test_refine_respects_token_budget(
    corpus: tuple[list[lab.Chunk], list[lab.Chunk]],
) -> None:
    internal, _ = corpus
    text, tokens, _ = lab.refine(internal, "backup access review incident", token_budget=20)
    assert tokens <= 20


def test_sufficiency_gate() -> None:
    assert lab.sufficiency("customer notice is sent within 72 hours", "customer notice hours")
    assert not lab.sufficiency("backup keys rotate", "customer notice 72 hours")


# ---------------------------------------------------------------------------
# Pipelines
# ---------------------------------------------------------------------------


def test_plain_pipeline_answers_easy_queries(
    corpus: tuple[list[lab.Chunk], list[lab.Chunk]], queries: list[lab.EvalQuery]
) -> None:
    internal, _ = corpus
    by_name = {query.name: query for query in queries}
    for name in ("sev1-target", "backup-rpo", "vendor-soc2", "audit-retention", "mfa"):
        result = lab.plain_pipeline(by_name[name], internal)
        assert result.answer_ok
        assert result.action == "retrieve"
        assert not result.abstained


def test_plain_pipeline_misses_the_weak_tail(
    corpus: tuple[list[lab.Chunk], list[lab.Chunk]], queries: list[lab.EvalQuery]
) -> None:
    internal, _ = corpus
    by_name = {query.name: query for query in queries}
    for name in ("customer-notice", "gdpr-transfer", "soc2-gaps", "unanswerable"):
        result = lab.plain_pipeline(by_name[name], internal)
        assert not result.answer_ok
        assert not result.abstained


def test_corrective_rewrites_customer_notice(
    corpus: tuple[list[lab.Chunk], list[lab.Chunk]], queries: list[lab.EvalQuery]
) -> None:
    internal, web = corpus
    query = next(item for item in queries if item.name == "customer-notice")
    result = lab.corrective_pipeline(query, internal, web)
    assert result.action == "rewrite_internal"
    assert result.answer_ok
    assert result.rewrites == 1
    assert not result.used_web
    assert any(step.action == "rewrite" for step in result.steps)


def test_corrective_can_regress_when_the_grader_is_overconfident(
    corpus: tuple[list[lab.Chunk], list[lab.Chunk]], queries: list[lab.EvalQuery]
) -> None:
    """The access query needs two chunks; one chunk covers every query term.

    The grader sees full coverage and labels that chunk correct, so the
    pipeline stops early and returns MFA without the manager-approval half of
    the answer. This is the lab's deliberate non-monotonic case.
    """
    internal, web = corpus
    query = next(item for item in queries if item.name == "access-requirements")
    result = lab.corrective_pipeline(query, internal, web)
    assert result.action == "use_internal"
    assert not result.answer_ok
    assert "MFA" in result.context
    assert "Managers approve" not in result.context


def test_corrective_uses_web_for_out_of_corpus(
    corpus: tuple[list[lab.Chunk], list[lab.Chunk]], queries: list[lab.EvalQuery]
) -> None:
    internal, web = corpus
    for name, fact in (
        ("gdpr-transfer", "Standard Contractual Clauses"),
        ("soc2-gaps", "bridge letters"),
    ):
        query = next(item for item in queries if item.name == name)
        result = lab.corrective_pipeline(query, internal, web)
        assert result.action == "web_fallback"
        assert result.used_web
        assert result.answer_ok
        assert fact in result.context


def test_corrective_abstains_when_nothing_matches(
    corpus: tuple[list[lab.Chunk], list[lab.Chunk]], queries: list[lab.EvalQuery]
) -> None:
    internal, web = corpus
    query = next(item for item in queries if item.name == "unanswerable")
    result = lab.corrective_pipeline(query, internal, web)
    assert result.action == "abstain"
    assert result.abstained
    assert not result.answer_ok
    assert result.context == ""


def test_corrective_easy_queries_stay_internal(
    corpus: tuple[list[lab.Chunk], list[lab.Chunk]], queries: list[lab.EvalQuery]
) -> None:
    internal, web = corpus
    for name in ("sev1-target", "backup-rpo", "vendor-soc2", "mfa"):
        query = next(item for item in queries if item.name == name)
        result = lab.corrective_pipeline(query, internal, web)
        assert result.action == "use_internal"
        assert not result.used_web
        assert result.answer_ok


# ---------------------------------------------------------------------------
# Aggregate measurements
# ---------------------------------------------------------------------------


def test_plain_and_corrective_totals(result: dict[str, object]) -> None:
    assert result["plain_correct"] == 8
    assert result["corrective_correct"] == 10
    assert result["corrective_abstain"] == 1


def test_corrective_returns_less_context(result: dict[str, object]) -> None:
    assert result["corrective_tokens"] < result["plain_tokens"]
    plain_avg = result["plain_tokens"] / len(result["queries"])
    corr_avg = result["corrective_tokens"] / len(result["queries"])
    assert corr_avg < plain_avg * 0.5


def test_corrective_improves_evidence_precision(result: dict[str, object]) -> None:
    plain = result["plain"]
    corrective = result["corrective"]
    plain_precision = sum(item.precision for item in plain) / len(plain)
    corr_precision = sum(item.precision for item in corrective) / len(corrective)
    assert corr_precision > plain_precision


def test_corrective_fixes_the_weak_tail(result: dict[str, object]) -> None:
    assert result["plain_weak_correct"] == 1
    assert result["corrective_weak_correct"] == 3


def test_cost_model_is_positive_and_corrective_costs_more(result: dict[str, object]) -> None:
    assert result["plain_cost"] > 0
    assert result["corrective_cost"] > result["plain_cost"]
    assert result["corrective_ms"] > result["plain_ms"]
    assert result["corrective_weak_cost"] > result["plain_weak_cost"]


def test_grade_counts_are_populated(result: dict[str, object]) -> None:
    counts = result["grade_counts"]
    assert counts["correct"] > 0
    assert counts["incorrect"] > 0
    assert counts["ambiguous"] > 0
    assert sum(counts.values()) == len(
        [grade for item in result["corrective"] for grade in item.grades]
    )


def test_required_token_count() -> None:
    context = "SEV1 incidents page the primary. The response target is 15 minutes."
    assert lab.required_token_count(context, ("15 minutes",)) == 6
    assert lab.required_token_count(context, ("60 minutes",)) == 0
    assert lab.required_token_count("", ("15 minutes",)) == 0


def test_run_lab_returns_every_section(result: dict[str, object]) -> None:
    for key in (
        "internal",
        "web",
        "queries",
        "plain",
        "corrective",
        "plain_correct",
        "corrective_correct",
        "corrective_abstain",
        "plain_tokens",
        "corrective_tokens",
        "plain_cost",
        "corrective_cost",
        "grade_counts",
    ):
        assert key in result
