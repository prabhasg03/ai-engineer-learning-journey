"""Tests for Topic 36 - Compaction, tool-result clearing, and context resets lab."""

from __future__ import annotations

import pytest

import compaction_lab as lab


@pytest.fixture(scope="module")
def turns_a() -> list[lab.Turn]:
    return lab.build_task_a_turns()


@pytest.fixture(scope="module")
def turns_b() -> list[lab.Turn]:
    return lab.build_task_b_turns()


@pytest.fixture(scope="module")
def facts_a() -> list[lab.Fact]:
    return lab.build_facts("A")


@pytest.fixture(scope="module")
def result() -> dict[str, object]:
    return lab.run_lab()


def _turn(turns: list[lab.Turn], turn_id: int) -> lab.Turn:
    return next(turn for turn in turns if turn.turn_id == turn_id)


# ---------------------------------------------------------------------------
# Transcript and token accounting
# ---------------------------------------------------------------------------


def test_token_counting_proxy_and_accounting(turns_a: list[lab.Turn]) -> None:
    assert lab.count_tokens("") == 0
    assert lab.count_tokens("   ") == 0
    assert lab.count_tokens("abcd") == 1
    assert lab.count_tokens("abcde") == 2
    assert lab.turn_tokens(turns_a[0]) == lab.count_tokens(turns_a[0].text) + lab.MESSAGE_OVERHEAD_TOKENS
    assert lab.total_tokens(turns_a) == sum(lab.turn_tokens(turn) for turn in turns_a)
    assert lab.utilization(600, 1200) == 0.5
    assert lab.utilization(900, 1200) == 0.75


def test_transcript_has_expected_ingredients(
    turns_a: list[lab.Turn], turns_b: list[lab.Turn]
) -> None:
    assert len(turns_a) == 19
    assert len(turns_b) == 6
    assert {turn.role for turn in turns_a} == {"user", "assistant", "tool"}
    tool_turns_a = [turn for turn in turns_a if turn.tool_call is not None]
    assert len(tool_turns_a) == 7
    assert sum(1 for turn in tool_turns_a if turn.tool_call.refetchable) == 5
    assert sum(1 for turn in tool_turns_a if not turn.tool_call.refetchable) == 2
    tool_turns_all = tool_turns_a + [turn for turn in turns_b if turn.tool_call is not None]
    assert len(tool_turns_all) == 8
    assert sum(1 for turn in tool_turns_all if turn.tool_call.refetchable) == 6
    call_ids = [turn.tool_call.call_id for turn in tool_turns_all]
    assert len(call_ids) == len(set(call_ids))
    # Bulky payloads are real: several tool results are hundreds of tokens.
    assert lab.turn_tokens(_turn(turns_a, 3)) > 300
    assert lab.turn_tokens(_turn(turns_a, 12)) > 350
    # Chatter exists in older turns, not only in the recent tail.
    assert "One moment please" in _turn(turns_a, 2).text


# ---------------------------------------------------------------------------
# Compaction
# ---------------------------------------------------------------------------


def test_tuned_compaction_reduces_tokens_and_keeps_all_facts(
    turns_a: list[lab.Turn], facts_a: list[lab.Fact]
) -> None:
    tuned = lab.compact(turns_a, "tuned")
    assert tuned.compacted_tokens < tuned.original_tokens * 0.5
    assert tuned.compacted_tokens == tuned.summary_tokens + tuned.kept_tokens
    assert tuned.dropped_tokens == tuned.original_tokens - tuned.compacted_tokens
    assert lab.fact_recall(tuned.context_text(), facts_a) == (13, 13)
    assert tuned.hallucinated_claims == 0
    assert tuned.precision == 1.0


def test_recall_first_summary_beats_naive_on_key_facts(
    turns_a: list[lab.Turn], facts_a: list[lab.Fact]
) -> None:
    naive = lab.compact(turns_a, "naive")
    tuned = lab.compact(turns_a, "tuned")
    naive_survived, total = lab.fact_recall(naive.context_text(), facts_a)
    tuned_survived, _ = lab.fact_recall(tuned.context_text(), facts_a)
    assert total == 13
    assert naive_survived <= 4
    assert tuned_survived == 13
    assert tuned_survived > naive_survived
    # The naive summary is shorter but drops every ID, amount, constraint, decision.
    assert naive.compacted_tokens < tuned.compacted_tokens
    assert "ACCT-90412" not in naive.context_text()
    assert "$1,840.00" not in naive.context_text()
    assert "ACCT-90412" in tuned.context_text()
    assert "$1,840.00" in tuned.context_text()
    assert "$2,500" in tuned.context_text()


def test_compaction_is_lossy_by_design(turns_a: list[lab.Turn]) -> None:
    tuned = lab.compact(turns_a, "tuned")
    context = tuned.context_text()
    # Older chatter is dropped; the recent turns' chatter is kept verbatim.
    assert "One moment please" not in context
    assert "Thanks for your patience today" in context
    assert "Details were not retained" not in tuned.summary
    assert tuned.dropped_tokens > 0
    assert tuned.reduction > 0.8
    assert tuned.older_turns == 15


def test_compaction_keeps_recent_turns_verbatim(turns_a: list[lab.Turn]) -> None:
    tuned = lab.compact(turns_a, "tuned", keep_recent=4)
    assert tuned.kept_recent == tuple(turns_a[-4:])
    assert [turn.turn_id for turn in tuned.kept_recent] == [16, 17, 18, 19]
    assert "Still need to confirm the refund settlement date" in tuned.context_text()
    assert "[goal]" in tuned.summary
    assert "[id] TKT-88231" in tuned.summary


def test_hallucination_detector_and_invalid_compaction(turns_a: list[lab.Turn]) -> None:
    fabricated = "SUMMARY\n[decision] Refund approved for $9,999.00."
    assert lab.hallucinated_claim_count(fabricated, turns_a) == 1
    fake_id = "SUMMARY\n[decision] Ticket ZZ-00000 approved."
    assert lab.hallucinated_claim_count(fake_id, turns_a) == 1
    tuned = lab.compact(turns_a, "tuned")
    assert lab.hallucinated_claim_count(tuned.summary, turns_a[:-4]) == 0
    with pytest.raises(ValueError, match="unknown summary variant"):
        lab.compact(turns_a, "magic")
    with pytest.raises(ValueError, match="keep_recent"):
        lab.compact(turns_a, "tuned", keep_recent=len(turns_a))


# ---------------------------------------------------------------------------
# Tool-result clearing and re-fetch
# ---------------------------------------------------------------------------


def test_clearing_replaces_result_with_pointer_and_keeps_call_record(
    turns_a: list[lab.Turn],
) -> None:
    clearing = lab.clear_tool_results(turns_a, keep_last=2)
    assert "tc-002" in clearing.cleared_call_ids
    cleared = next(
        turn for turn in clearing.turns if turn.tool_call and turn.tool_call.call_id == "tc-002"
    )
    original = _turn(turns_a, 5)
    assert cleared.cleared is True
    assert cleared.text.startswith("[cleared tool_result")
    assert "call_id=tc-002" in cleared.text
    assert "tool=get_invoice" in cleared.text
    assert 'args={"invoice_id":"INV-2026-0317"}' in cleared.text
    assert "at=2026-03-18T09:08:40Z" in cleared.text
    assert "ref=refetch://tools/get_invoice?invoice_id=INV-2026-0317" in cleared.text
    # The record that the call happened survives: same ToolCall object.
    assert cleared.tool_call == original.tool_call
    assert cleared.turn_id == 5
    assert lab.turn_tokens(cleared) < lab.turn_tokens(original)


def test_clearing_saves_tokens_and_keeps_recent_refetchable(
    turns_a: list[lab.Turn],
) -> None:
    clearing = lab.clear_tool_results(turns_a, keep_last=2)
    assert clearing.cleared_call_ids == ("tc-001", "tc-002", "tc-003", "tc-005")
    assert clearing.kept_recent_call_ids == ("tc-007",)
    assert clearing.saved_tokens == clearing.original_tokens - clearing.cleared_tokens
    assert clearing.saved_tokens > 1000
    assert clearing.reduction > 0.5
    kept = next(
        turn for turn in clearing.turns if turn.tool_call and turn.tool_call.call_id == "tc-007"
    )
    assert kept.text == _turn(turns_a, 15).text
    assert kept.cleared is False


def test_clearing_protects_non_refetchable_results(turns_a: list[lab.Turn]) -> None:
    clearing = lab.clear_tool_results(turns_a, keep_last=2)
    assert clearing.protected_call_ids == ("tc-004", "tc-006")
    for call_id in clearing.protected_call_ids:
        after = next(
            turn for turn in clearing.turns if turn.tool_call and turn.tool_call.call_id == call_id
        )
        original = next(
            turn for turn in turns_a if turn.tool_call and turn.tool_call.call_id == call_id
        )
        assert after.cleared is False
        assert after.text == original.text
    confirm = next(
        turn
        for turn in clearing.turns
        if turn.tool_call and turn.tool_call.call_id == "tc-004"
    )
    assert "One-time confirmation" in confirm.text
    assert "APR-77Q2" in confirm.text


def test_refetch_restores_payload_and_refuses_non_refetchable(
    turns_a: list[lab.Turn],
) -> None:
    clearing = lab.clear_tool_results(turns_a, keep_last=2)
    store = lab.ToolStore.from_turns(turns_a)
    cleared = next(
        turn for turn in clearing.turns if turn.tool_call and turn.tool_call.call_id == "tc-002"
    )
    original = _turn(turns_a, 5)
    payload = lab.refetch_tool(store, cleared)
    assert payload == original.text
    assert "INV-2026-0317-L2" in payload
    assert "1840.00" in payload
    restored = lab.restore_cleared_turn(store, cleared)
    assert restored.text == original.text
    assert restored.cleared is False
    assert lab.turn_tokens(restored) == lab.turn_tokens(original)
    assert lab.turn_tokens(restored) > lab.turn_tokens(cleared)
    assert store.fetch_count == 2
    non_refetchable = _turn(turns_a, 10)
    with pytest.raises(lab.NotRefetchableError):
        lab.refetch_tool(store, non_refetchable)
    with pytest.raises(ValueError):
        lab.restore_cleared_turn(store, original)  # not cleared


def test_clearing_is_idempotent_and_staleness_is_rule_based(
    turns_a: list[lab.Turn],
) -> None:
    first = lab.clear_tool_results(turns_a, keep_last=2)
    second = lab.clear_tool_results(first.turns, keep_last=2)
    assert second.cleared_call_ids == ()
    assert second.already_cleared_call_ids == first.cleared_call_ids
    assert second.cleared_tokens == first.cleared_tokens
    assert second.saved_tokens == 0
    index = {turn.turn_id: i for i, turn in enumerate(turns_a)}
    assert lab.is_stale_tool_result(turns_a, index[3]) is True  # tc-001, old, refetchable
    assert lab.is_stale_tool_result(turns_a, index[15]) is False  # tc-007, most recent tool
    assert lab.is_stale_tool_result(turns_a, index[10]) is False  # tc-004, not refetchable


# ---------------------------------------------------------------------------
# Structured notes / agentic memory
# ---------------------------------------------------------------------------


def test_note_store_lives_outside_window_and_searches() -> None:
    store = lab.NoteStore()
    for note in lab.build_notes():
        store.write(note)
    assert len(store.notes()) == 4
    assert store.store_tokens() > 100
    hits = store.search("refund settlement", k=2)
    assert hits[0][0].note_id == "note-refund"
    assert hits[0][1] >= 2
    with pytest.raises(ValueError, match="duplicate note id"):
        store.write(lab.build_notes()[0])


def test_notes_pull_only_relevant_notes_and_gate_irrelevant_queries() -> None:
    store = lab.NoteStore()
    for note in lab.build_notes():
        store.write(note)
    for probe in lab.note_probes():
        pull = store.pull(probe.query, k=1)
        assert len(pull.pulled) == 1
        assert pull.pulled[0].note_id == probe.expected_note
        text = lab.pulled_text(pull).lower()
        assert all(fact.lower() in text for fact in probe.expected_facts)
        assert pull.tokens == lab.note_tokens(pull.pulled[0])
        assert len(pull.skipped_note_ids) == 3
    irrelevant = store.pull("What should we order for lunch?", k=1)
    assert irrelevant.pulled == ()
    assert irrelevant.scores == ()
    assert irrelevant.tokens == 0
    assert len(irrelevant.skipped_note_ids) == 4
    assert lab.note_probe_hits(store, lab.note_probes()) == (8, 8)


def test_notes_persist_across_context_reset() -> None:
    store = lab.NoteStore()
    for note in lab.build_notes():
        store.write(note)
    probes = lab.note_probes()
    # After a hard reset the window is empty and the notes still live outside it.
    empty_store = lab.NoteStore()
    assert lab.note_probe_hits(empty_store, probes) == (0, 8)
    assert lab.note_probe_hits(store, probes) == (8, 8)
    pull = store.pull("refund settlement status", k=1)
    assert "$1,840.00" in lab.pulled_text(pull)
    # Pulling a note costs window tokens only when it is actually pulled.
    assert 0 < pull.tokens < store.store_tokens()
    assert lab.note_tokens(pull.pulled[0]) == pull.tokens


# ---------------------------------------------------------------------------
# Reset, handoff, context anxiety
# ---------------------------------------------------------------------------


def test_handoff_contains_all_required_fields(
    turns_a: list[lab.Turn], facts_a: list[lab.Fact]
) -> None:
    handoff = lab.build_handoff(turns_a)
    fields = handoff.fields()
    assert set(fields) == set(lab.HANDOFF_FIELDS)
    assert handoff.missing_fields() == ()
    assert len(handoff.goal) == 1
    assert len(handoff.constraints) == 2
    assert len(handoff.decisions) == 2
    assert len(handoff.open_tasks) == 2
    assert len(handoff.artifacts) == 5
    assert len(handoff.user_preferences) == 1
    for artifact in ("TKT-88231", "ACCT-90412", "INV-2026-0317", "RF-5521"):
        assert artifact in handoff.artifacts
    text = handoff.render()
    for header in ("goal:", "constraints:", "decisions:", "open_tasks:", "artifacts:", "user_preferences:"):
        assert header in text
    assert lab.fact_recall(text, facts_a) == (13, 13)


def test_reset_handoff_and_tuned_compaction_keep_facts_thin_handoff_does_not(
    turns_a: list[lab.Turn], facts_a: list[lab.Fact]
) -> None:
    handoff = lab.build_handoff(turns_a)
    text = handoff.render()
    handoff_tokens = lab.count_tokens(text) + lab.MESSAGE_OVERHEAD_TOKENS
    tuned = lab.compact(turns_a, "tuned")
    thin = lab.thin_handoff_text(handoff)
    assert lab.fact_recall(text, facts_a) == (13, 13)
    assert lab.fact_recall(thin, facts_a) == (1, 13)
    assert handoff_tokens < lab.total_tokens(turns_a)
    assert handoff_tokens < tuned.compacted_tokens
    assert lab.count_tokens(thin) + lab.MESSAGE_OVERHEAD_TOKENS < 100


def test_context_anxiety_flags_thin_summaries_and_clears_with_handoff(
    turns_a: list[lab.Turn], facts_a: list[lab.Fact]
) -> None:
    naive = lab.compact(turns_a, "naive")
    tuned = lab.compact(turns_a, "tuned")
    handoff = lab.build_handoff(turns_a)
    naive_report = lab.anxiety_report(naive.context_text())
    assert naive_report.reasks == 1
    assert naive_report.contradictions == 1
    assert naive_report.preference_violations == 0
    assert naive_report.total_events == 2
    assert naive_report.wasted_tokens > 0
    thin_report = lab.anxiety_report(lab.thin_handoff_text(handoff))
    assert thin_report.total_events == 3
    assert thin_report.preference_violations == 1
    assert thin_report.wasted_tokens > naive_report.wasted_tokens
    assert lab.anxiety_report(tuned.context_text()).total_events == 0
    assert lab.anxiety_report(handoff.render()).total_events == 0
    raw = "\n".join(turn.text for turn in turns_a)
    assert lab.fact_recall(raw, facts_a) == (13, 13)
    assert lab.anxiety_report(raw).total_events == 0


# ---------------------------------------------------------------------------
# Policy chooser
# ---------------------------------------------------------------------------


def test_policy_chooser_maps_each_symptom() -> None:
    expected = {
        "whole-window growth": "compaction",
        "bulky re-fetchable tool results": "clearing",
        "cross-session persistence": "notes",
        "stale failed attempts": "clearing",
        "task boundary": "reset",
        "sustained growth across tasks": "hybrid",
    }
    table = lab.policy_table()
    assert len(table) == len(expected) == 6
    assert {choice.symptom for choice in table} == set(expected)
    for symptom, primitive in expected.items():
        choice = lab.choose_primitive(symptom)
        assert choice.symptom == symptom
        assert choice.primitive == primitive
        assert choice.primitive in lab.PRIMITIVES
        assert len(choice.rationale) > 40
    assert lab.choose_primitive("Memory").primitive == "notes"
    assert lab.choose_primitive("  Task   Boundary ").primitive == "reset"
    assert lab.choose_primitive("bulky tool results").primitive == "clearing"


def test_policy_chooser_rejects_unknown_symptom() -> None:
    with pytest.raises(ValueError, match="unknown symptom"):
        lab.choose_primitive("slow database queries")


# ---------------------------------------------------------------------------
# Hybrid run and lab results
# ---------------------------------------------------------------------------


def test_hybrid_stays_under_budget_while_no_policy_overflows(
    result: dict[str, object]
) -> None:
    none_run: lab.HybridRun = result["run_none"]
    hybrid_run: lab.HybridRun = result["run_hybrid"]
    config: lab.HybridConfig = result["config"]
    assert len(none_run.steps) == len(hybrid_run.steps) == 25
    assert none_run.overflow_steps == 19
    assert none_run.max_tokens == result["raw_total_tokens"] == 2746
    assert none_run.max_utilization > 2.0
    assert none_run.final_tokens == none_run.max_tokens
    assert hybrid_run.overflow_steps == 0
    assert hybrid_run.max_tokens <= config.window_budget
    assert hybrid_run.max_utilization <= config.compact_threshold
    assert hybrid_run.final_tokens < hybrid_run.max_tokens
    assert all(not step.over_budget for step in hybrid_run.steps)


def test_hybrid_uses_all_three_primitives_and_retains_facts(
    result: dict[str, object]
) -> None:
    none_run: lab.HybridRun = result["run_none"]
    hybrid_run: lab.HybridRun = result["run_hybrid"]
    assert none_run.compactions == 0
    assert none_run.resets == 0
    assert none_run.cleared_results == 0
    assert hybrid_run.compactions == 2
    assert hybrid_run.resets == 1
    assert hybrid_run.cleared_results == 4
    assert hybrid_run.boundary_tokens_before_reset == 744
    assert hybrid_run.handoff_tokens == 253
    assert hybrid_run.boundary_tokens_before_reset > hybrid_run.handoff_tokens
    assert result["none_facts_survived"] == 18
    assert result["hybrid_facts_survived"] == 18
    events = [event for step in hybrid_run.steps for event in step.events]
    assert any(event.startswith("clear:") for event in events)
    assert any(event.startswith("compact:") for event in events)
    assert any(event.startswith("reset:") for event in events)
    reset_step = next(step for step in hybrid_run.steps if step.turn_id == 20)
    assert reset_step.events == ("reset:prev=744,handoff=253",)
    assert reset_step.tokens == 308


def test_headline_numbers_match_recorded_output(result: dict[str, object]) -> None:
    assert result["raw_a_tokens"] == 2362
    assert result["raw_total_tokens"] == 2746
    assert result["naive_recall"] == (4, 13)
    assert result["tuned_recall"] == (13, 13)
    naive: lab.CompactionResult = result["naive"]
    tuned: lab.CompactionResult = result["tuned"]
    assert naive.compacted_tokens == 180
    assert tuned.compacted_tokens == 283
    assert result["chatter_present_tuned"] is False
    assert result["recent_chatter_present"] is True
    clearing: lab.ClearingResult = result["clearing"]
    assert clearing.original_tokens == 2362
    assert clearing.cleared_tokens == 1065
    assert clearing.saved_tokens == 1297
    refetch: dict[str, object] = result["refetch"]
    assert refetch["exact"] is True
    assert refetch["placeholder_tokens"] == 47
    assert refetch["restored_tokens"] == 304
    assert refetch["non_refetchable_refused"] is True
    assert result["note_probe_hits"] == (8, 8)
    assert result["note_pulled_tokens"] == 162
    assert result["handoff_tokens"] == 253
    none_run: lab.HybridRun = result["run_none"]
    hybrid_run: lab.HybridRun = result["run_hybrid"]
    assert none_run.max_tokens == 2746
    assert hybrid_run.max_tokens == 888
    assert hybrid_run.final_tokens == 637


def test_run_lab_returns_every_section(result: dict[str, object]) -> None:
    for key in (
        "turns_a",
        "turns_b",
        "facts_a",
        "facts_b",
        "raw_a_tokens",
        "raw_total_tokens",
        "budget",
        "threshold",
        "naive",
        "tuned",
        "naive_recall",
        "tuned_recall",
        "by_kind",
        "lost_naive",
        "clearing",
        "tool_rows",
        "refetch",
        "note_store",
        "note_pull_rows",
        "irrelevant_pull",
        "note_probe_hits",
        "handoff",
        "handoff_tokens",
        "thin_handoff_tokens",
        "reset_rows",
        "policy",
        "config",
        "run_none",
        "run_hybrid",
        "none_facts_survived",
        "hybrid_facts_survived",
    ):
        assert key in result
