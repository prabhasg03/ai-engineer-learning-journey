"""Tests for Topic 34 - span validity, support, faithfulness, abstention."""

from __future__ import annotations

import pytest

from citation_lab import (
    CLAIMS,
    DOCS,
    AnswerAudit,
    Citation,
    Claim,
    Doc,
    ParametricMemory,
    audit_answer,
    audit_claim,
    check_citation,
    decide,
    entity_terms,
    find_counter_evidence,
    numbers,
    render_answer,
    support_score,
    threshold_sweep,
)


# -- Spans and offsets ------------------------------------------------------


def test_span_of_and_slice_round_trip():
    doc = DOCS["returns"]
    span = doc.span_of("Phones have a 7 day return window")
    assert doc.slice(span.start, span.end) == span.text
    assert span.text in doc.text


def test_slice_rejects_out_of_bounds_and_empty_spans():
    doc = DOCS["returns"]
    with pytest.raises(ValueError):
        doc.slice(-1, 5)
    with pytest.raises(ValueError):
        doc.slice(5, 5)
    with pytest.raises(ValueError):
        doc.slice(0, len(doc.text) + 1)


def test_sentences_have_offsets_that_match_the_text():
    for doc in DOCS.values():
        for sentence in doc.sentences():
            assert doc.slice(sentence.start, sentence.end) == sentence.text
            assert sentence.text.strip() == sentence.text


def test_valid_citation_checks_span_quote_and_support():
    claim = CLAIMS[0]
    check = check_citation(claim.text, claim.citations[0], DOCS)
    assert check.span_ok
    assert check.quote_ok
    assert check.support.supported
    assert check.valid


def test_fabricated_quote_is_not_in_the_source():
    citation = Citation("security", 0, 43, "Audit logs are retained forever.")
    check = check_citation(CLAIMS[4].text, citation, DOCS)
    assert not check.span_ok
    assert not check.quote_ok
    assert not check.valid


def test_real_quote_with_wrong_offsets_fails_span_verification():
    citation = Citation("security", 0, 43, "Audit logs are retained for 400 days.")
    check = check_citation(CLAIMS[4].text, citation, DOCS)
    assert not check.span_ok
    assert check.quote_ok
    assert not check.valid


def test_missing_document_is_a_failed_citation():
    citation = Citation("nope", 0, 4, "text")
    check = check_citation("some claim", citation, DOCS)
    assert not check.span_ok
    assert not check.quote_ok
    assert not check.valid


# -- Support proxy ----------------------------------------------------------


def test_supported_claim_has_high_coverage():
    support = support_score(
        "Standard returns are accepted within 30 days.",
        "Standard returns are accepted within 30 days in original packaging.",
    )
    assert support.label == "SUPPORTS"
    assert support.score >= 0.9
    assert support.coverage == 1.0


def test_number_swap_is_a_contradiction():
    support = support_score(
        "Refunds are issued within 10 business days.",
        "Refunds are issued to the original payment method within 5 business days.",
    )
    assert support.label == "CONTRADICTS"
    assert support.score <= 0.25
    assert "number conflict" in " ".join(support.reasons)


def test_negation_flip_is_a_contradiction():
    support = support_score(
        "SSO is not available on the Enterprise plan.",
        "SSO via SAML is available on the Enterprise plan.",
    )
    assert support.label == "CONTRADICTS"
    assert "negation" in " ".join(support.reasons)


def test_universal_claim_against_a_restrictive_span_is_a_contradiction():
    support = support_score(
        "SSO is available on every plan.",
        "SSO via SAML is available on the Enterprise plan only.",
    )
    assert support.label == "CONTRADICTS"
    assert "universal" in " ".join(support.reasons)


def test_unrelated_span_is_neutral_not_supported():
    support = support_score(
        "The battery warranty is 6 months.",
        "Refunds are issued to the original payment method within 5 business days.",
    )
    assert support.label == "NEUTRAL"
    assert support.score < 0.6


def test_entity_and_number_helpers():
    assert {"sso", "enterprise"} <= entity_terms("SSO is available on the Enterprise plan")
    assert "days" not in entity_terms("within 30 days")
    assert numbers("within 30 days and 5 hours") == {"30", "5"}


# -- Claim audit ------------------------------------------------------------


def test_claim_audit_classifies_each_failure_mode():
    labels = {claim.claim_id: audit_claim(claim, DOCS).label for claim in CLAIMS}
    assert labels["c-supported"] == "SUPPORTS"
    assert labels["c-phone"] == "SUPPORTS"
    assert labels["c-number"] == "CONTRADICTS"
    assert labels["c-negation"] == "CONTRADICTS"
    assert labels["c-fabricated"] == "NEUTRAL"
    assert labels["c-wrong-doc"] == "NEUTRAL"
    assert labels["c-weak"] == "NEUTRAL"


def test_cherry_picking_is_caught_by_counter_evidence():
    item = audit_claim(CLAIMS[6], DOCS)
    assert item.label == "SUPPORTS"
    assert not item.supported  # supported by the cited span, but not grounded
    assert item.counter_evidence
    assert any("Phones" in span.text for span in item.counter_evidence)


def test_find_counter_evidence_returns_nothing_for_a_clean_claim():
    claim = CLAIMS[0]
    assert find_counter_evidence(claim.text, claim.citations[0], DOCS) == []


def test_post_hoc_citation_survives_evidence_removal():
    memory = ParametricMemory({"Enterprise invoices are net 30."})
    item = audit_claim(CLAIMS[7], DOCS, memory)
    assert item.label == "SUPPORTS"
    assert item.faithful is False
    assert "post-hoc" in " ".join(item.reasons)


def test_evidence_dependent_claim_is_faithful():
    memory = ParametricMemory({"Enterprise invoices are net 30."})
    item = audit_claim(CLAIMS[0], DOCS, memory)
    assert item.label == "SUPPORTS"
    assert item.faithful is True


def test_memory_matching_is_case_insensitive():
    memory = ParametricMemory({"ENTERPRISE INVOICES ARE NET 30."})
    assert memory.would_generate("Enterprise invoices are net 30.")


# -- Answer-level metrics ---------------------------------------------------


def test_answer_audit_reports_precision_recall_and_faithfulness():
    memory = ParametricMemory({"Enterprise invoices are net 30."})
    audit = audit_answer(CLAIMS, DOCS, memory)
    assert isinstance(audit, AnswerAudit)
    assert 0.0 < audit.citation_precision < 1.0
    assert 0.0 < audit.citation_recall < 1.0
    assert 0.0 < audit.faithfulness_rate < 1.0
    assert not audit.grounded
    assert audit.counts()["CONTRADICTS"] >= 2


def test_a_fully_supported_answer_is_grounded():
    claims = (CLAIMS[0], CLAIMS[1])
    audit = audit_answer(claims, DOCS, ParametricMemory())
    assert audit.citation_precision == 1.0
    assert audit.citation_recall == 1.0
    assert audit.faithfulness_rate == 1.0
    assert audit.grounded


def test_an_empty_answer_is_not_grounded():
    audit = audit_answer((), DOCS)
    assert audit.citation_precision == 0.0
    assert audit.citation_recall == 0.0
    assert not audit.grounded


def test_claim_with_no_citations_is_unsupported():
    claim = Claim("c-nocite", "Standard returns are accepted within 30 days.", (), "NEUTRAL")
    audit = audit_answer((claim,), DOCS)
    assert audit.claims[0].label == "NEUTRAL"
    assert audit.citation_precision == 0.0


# -- Abstention -------------------------------------------------------------


def test_abstains_when_evidence_is_weak():
    audit = audit_answer((CLAIMS[8],), DOCS)
    decision = decide(audit)
    assert decision.action == "ABSTAIN"
    assert "no supported claim" in decision.reason


def test_answers_when_a_claim_is_supported_and_faithful():
    audit = audit_answer((CLAIMS[0],), DOCS, ParametricMemory())
    decision = decide(audit)
    assert decision.action == "ANSWER"
    assert decision.kept_claims == ("c-supported",)


def test_partial_when_one_of_two_claims_is_unsupported():
    audit = audit_answer((CLAIMS[0], CLAIMS[8]), DOCS, ParametricMemory())
    decision = decide(audit)
    assert decision.action == "PARTIAL"
    assert decision.kept_claims == ("c-supported",)


def test_post_hoc_claim_is_not_kept_even_when_supported():
    memory = ParametricMemory({"Enterprise invoices are net 30."})
    audit = audit_answer((CLAIMS[7],), DOCS, memory)
    decision = decide(audit)
    assert decision.action == "ABSTAIN"
    assert decision.kept_claims == ()


def test_threshold_sweep_is_monotonic_in_abstention():
    rows = threshold_sweep(CLAIMS, DOCS, ParametricMemory({"Enterprise invoices are net 30."}))
    assert len(rows) == 7
    abstain = [row[3] for row in rows]
    assert abstain == sorted(abstain)
    assert all(0.0 <= row[4] <= 1.0 for row in rows)


def test_decide_rejects_nothing_but_reports_empty_claims():
    audit = audit_answer((), DOCS)
    decision = decide(audit)
    assert decision.action == "ABSTAIN"
    assert decision.reason == "no claims"


# -- Rendering --------------------------------------------------------------


def test_render_answer_emits_markers_and_span_references():
    rendered = render_answer((CLAIMS[0], CLAIMS[1]), DOCS)
    assert "[1]" in rendered
    assert "[2]" in rendered
    assert "returns:" in rendered
    assert CLAIMS[0].citations[0].quoted_text in rendered


def test_render_handles_no_citations():
    claim = Claim("c-empty", "A claim with no evidence.", (), "NEUTRAL")
    rendered = render_answer((claim,), DOCS)
    assert "A claim with no evidence." in rendered
