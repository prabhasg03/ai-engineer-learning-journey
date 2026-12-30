"""Tests for Topic 35 - Context budget lab (prompt -> context engineering)."""

from __future__ import annotations

import math

import pytest

import context_budget_lab as lab


@pytest.fixture(scope="module")
def queries() -> list[lab.Query]:
    return lab.build_queries()


@pytest.fixture(scope="module")
def stuffed_windows(queries: list[lab.Query]) -> list[lab.Window]:
    return [lab.build_stuffed_window(query) for query in queries]


@pytest.fixture(scope="module")
def curated_windows(queries: list[lab.Query]) -> list[lab.Window]:
    return [lab.build_curated_window(query) for query in queries]


@pytest.fixture(scope="module")
def result() -> dict[str, object]:
    return lab.run_lab()


# ---------------------------------------------------------------------------
# Tokens and cost math
# ---------------------------------------------------------------------------


def test_tokenizer_keeps_dates_and_drops_punctuation() -> None:
    tokens = lab.tokenize("Contract renews on 2026-11-01, at $0.40 (2.1 million).")
    assert "2026-11-01" in tokens
    assert "2.1" in tokens
    assert "0.40" in tokens
    assert "renews" in tokens
    assert "," not in tokens
    assert "2026-11-01," not in tokens


def test_cost_and_latency_math() -> None:
    text = "The previous key remains valid for 24 hours after rotation."
    assert lab.count_tokens(text) == len(lab.tokenize(text)) == 10
    assert math.isclose(lab.input_cost(1000), 0.003, rel_tol=0, abs_tol=1e-12)
    assert math.isclose(lab.input_cost(4897), 4.897 * 0.003, rel_tol=0, abs_tol=1e-12)
    assert lab.input_cost(0) == 0.0
    assert math.isclose(lab.output_cost(), 0.00036, rel_tol=0, abs_tol=1e-12)
    assert math.isclose(lab.total_cost(1000), 0.00336, rel_tol=0, abs_tol=1e-12)
    assert lab.total_cost(1000) == lab.input_cost(1000) + lab.output_cost()
    expected_latency = 80.0 + 1.0 * 120.0 + 24 * 12.0
    assert math.isclose(
        lab.estimate_latency_ms(1000), expected_latency, rel_tol=0, abs_tol=1e-9
    )
    assert lab.estimate_latency_ms(2000) > lab.estimate_latency_ms(1000)


# ---------------------------------------------------------------------------
# Attention model and window inventory
# ---------------------------------------------------------------------------


def test_attention_recall_out_of_range_is_zero() -> None:
    assert lab.attention_recall(0, 0, 3) == 0.0
    assert lab.attention_recall(100, -1, 3) == 0.0
    assert lab.attention_recall(100, 99, 3) == 0.0
    assert lab.attention_recall(100, 10, 0) == 0.0


def test_attention_is_symmetric_at_primacy_and_recency() -> None:
    total = 4096
    size = 6
    primacy = lab.attention_recall(total, 0, size)
    recency = lab.attention_recall(total, total - size, size)
    assert math.isclose(primacy, recency, rel_tol=1e-12)


def test_attention_is_higher_at_edges_than_middle() -> None:
    total = 4096
    size = 6
    edge = lab.attention_recall(total, 0, size)
    middle = lab.attention_recall(total, total // 2, size)
    assert edge > middle
    assert edge > 2.0 * middle


def test_attention_dilutes_as_fillers_grow() -> None:
    size = 6
    probabilities = []
    for total in (512, 1024, 2048, 4096, 8192):
        start = min(total // 2, total - size)
        probabilities.append(lab.attention_recall(total, start, size))
    assert all(
        probabilities[index] > probabilities[index + 1]
        for index in range(len(probabilities) - 1)
    )


def test_budget_lines_sum_to_window_total(stuffed_windows: list[lab.Window], curated_windows: list[lab.Window]) -> None:
    for window in stuffed_windows + curated_windows:
        lines = lab.budget_lines(window)
        assert sum(line.tokens for line in lines) == window.total_tokens
        assert math.isclose(sum(line.budget_share for line in lines), 1.0, abs_tol=1e-12)
        assert math.isclose(
            sum(line.cost_usd for line in lines),
            lab.input_cost(window.total_tokens),
            abs_tol=1e-12,
        )
        assert [line.component for line in lines] == list(lab.COMPONENT_NAMES)


def test_window_total_tokens_matches_rendered_tokens(stuffed_windows: list[lab.Window], curated_windows: list[lab.Window]) -> None:
    for window in stuffed_windows + curated_windows:
        assert window.total_tokens == len(window.tokens())
        assert window.total_tokens <= lab.WINDOW_BUDGET
        assert window.components[0].name == "system_prompt"
        assert window.components[-1].name == "question"


def test_every_needle_is_present_in_both_windows(queries: list[lab.Query], stuffed_windows: list[lab.Window], curated_windows: list[lab.Window]) -> None:
    for query, stuffed, curated in zip(queries, stuffed_windows, curated_windows):
        stuffed_tokens = stuffed.tokens()
        curated_tokens = curated.tokens()
        for needle in query.needles:
            assert lab.find_span(stuffed_tokens, needle.text) >= 0
            assert lab.find_span(curated_tokens, needle.text) >= 0


# ---------------------------------------------------------------------------
# Context rot curve and position effects
# ---------------------------------------------------------------------------


def test_rot_curve_recall_is_non_increasing(result: dict[str, object]) -> None:
    curve = result["rot_curve"]
    assert len(curve) == len(lab.ROT_FILLS)
    for previous, current in zip(curve, curve[1:]):
        assert current.recalled_depths <= previous.recalled_depths
        assert current.middle_attention < previous.middle_attention
    assert curve[0].recalled_depths == curve[0].total_depths == len(lab.DEPTHS)


def test_rot_curve_high_fill_still_rots_below_hard_limit(result: dict[str, object]) -> None:
    curve = result["rot_curve"]
    by_fill = {point.fill_tokens: point for point in curve}
    assert curve[-1].fill_tokens == lab.WINDOW_BUDGET
    assert curve[-1].recalled_depths < curve[0].recalled_depths
    assert curve[-1].middle_attention < 0.15
    assert by_fill[6144].recalled_depths < by_fill[2048].recalled_depths
    assert by_fill[6144].fill_tokens < lab.WINDOW_BUDGET
    assert all(point.fill_tokens <= lab.WINDOW_BUDGET for point in curve)


def test_position_table_primacy_recency_and_u_shape(result: dict[str, object]) -> None:
    table = result["position_table"]
    assert len(table) == len(lab.DEPTHS)
    by_depth = {round(point.depth, 2): point for point in table}
    for edge in (0.05, 0.10, 0.90, 0.95):
        assert by_depth[edge].recalled
        assert by_depth[edge].attention > by_depth[0.50].attention
    for middle in (0.30, 0.40, 0.50, 0.60, 0.70):
        assert not by_depth[middle].recalled
    assert result["edge_mean_attention"] > result["middle_mean_attention"]
    attention = {depth: point.attention for depth, point in by_depth.items()}
    assert attention[0.05] > attention[0.20] > attention[0.40] > attention[0.50]
    assert attention[0.95] > attention[0.80] > attention[0.60] > attention[0.50]
    assert math.isclose(attention[0.05], attention[0.95], rel_tol=1e-2)


# ---------------------------------------------------------------------------
# Curated versus stuffed comparison
# ---------------------------------------------------------------------------


def test_queries_are_ten_with_unique_names_and_valid_sources(queries: list[lab.Query]) -> None:
    assert len(queries) == 10
    assert len({query.name for query in queries}) == 10
    for query in queries:
        assert query.needles
        for tool in query.relevant_tools:
            assert tool in lab.TOOLS_BY_NAME
        for doc_id in query.relevant_docs:
            assert doc_id in lab.DOCS_BY_ID
        for call_id in query.relevant_results:
            assert call_id in lab.RESULTS_BY_ID


def test_curated_beats_stuffed_on_correctness(result: dict[str, object]) -> None:
    assert result["stuffed_correct"] == 3
    assert result["curated_correct"] == 10
    assert result["curated_correct"] > result["stuffed_correct"]
    assert result["curated_correctness"] == 1.0
    assert result["stuffed_correctness"] < 0.5


def test_curated_uses_fewer_tokens_on_every_query(result: dict[str, object]) -> None:
    stuffed = result["results"]["stuffed"]
    curated = result["results"]["curated"]
    assert len(stuffed) == len(curated) == 10
    for baseline, trimmed in zip(stuffed, curated):
        assert trimmed.tokens < baseline.tokens
        assert trimmed.budget_ok and baseline.budget_ok
        assert trimmed.fill_pct < baseline.fill_pct
    assert result["curated_total_tokens"] < result["stuffed_total_tokens"]
    assert result["curated_avg_tokens"] < result["stuffed_avg_tokens"] / 10


def test_curated_is_cheaper_and_faster(result: dict[str, object]) -> None:
    assert result["curated_total_cost"] < result["stuffed_total_cost"] / 5
    assert result["curated_avg_cost"] < result["stuffed_avg_cost"]
    assert result["curated_avg_latency_ms"] < result["stuffed_avg_latency_ms"]
    stuffed_summary = result["summary"]["stuffed"]
    curated_summary = result["summary"]["curated"]
    assert curated_summary["cost_per_correct"] < stuffed_summary["cost_per_correct"]


def test_query_result_cost_and_attention_fields(result: dict[str, object]) -> None:
    for mode in ("stuffed", "curated"):
        for query_result in result["results"][mode]:
            assert math.isclose(
                query_result.cost_usd,
                query_result.input_cost_usd + query_result.output_cost_usd,
                abs_tol=1e-12,
            )
            assert math.isclose(
                query_result.input_cost_usd,
                lab.input_cost(query_result.tokens),
                abs_tol=1e-12,
            )
            assert query_result.correct == all(
                recall.recalled for recall in query_result.needle_recalls
            )
            for recall in query_result.needle_recalls:
                assert recall.found
                assert recall.recalled == (
                    recall.attention >= lab.RECALL_THRESHOLD
                )
                assert 0.0 <= recall.attention <= 1.0


def test_curated_recalls_every_needle_and_stuffed_misses_documents(result: dict[str, object]) -> None:
    for query_result in result["results"]["curated"]:
        assert query_result.correct
        assert all(recall.attention >= 0.5 for recall in query_result.needle_recalls)
    missed = [
        query_result.name
        for query_result in result["results"]["stuffed"]
        if not query_result.correct
    ]
    assert len(missed) == 7
    assert "rate-limit" in missed
    assert "sla-credit-window" in missed
    assert "dpa-signed" in missed
    answered = [
        query_result.name
        for query_result in result["results"]["stuffed"]
        if query_result.correct
    ]
    assert answered == ["renewal-date", "usage-overage", "open-ticket"]
    for query_result in result["results"]["stuffed"]:
        if query_result.correct:
            assert query_result.answer != ""
        else:
            assert query_result.answer.startswith("insufficient evidence; missed:")


# ---------------------------------------------------------------------------
# Curated window shape, levers, and layer stack
# ---------------------------------------------------------------------------


def test_curated_window_is_smaller_in_every_component(queries: list[lab.Query], stuffed_windows: list[lab.Window], curated_windows: list[lab.Window]) -> None:
    for stuffed, curated in zip(stuffed_windows, curated_windows):
        for name in lab.COMPONENT_NAMES:
            assert curated.component(name).tokens <= stuffed.component(name).tokens
        assert curated.component("system_prompt").tokens < stuffed.component("system_prompt").tokens
        assert curated.component("tool_schemas").tokens < stuffed.component("tool_schemas").tokens
        assert curated.component("message_history").tokens < stuffed.component("message_history").tokens
        assert curated.component("retrieved_docs").tokens < stuffed.component("retrieved_docs").tokens


def test_compacted_history_keeps_pinned_facts() -> None:
    compact = lab.render_history_compacted()
    assert "180 active users out of 250 seats" in compact
    assert "DPA addendum was signed on 2026-10-02" in compact
    assert "proj-ingest-7" not in compact  # stale detail dropped
    assert lab.count_tokens(compact) < lab.count_tokens(lab.render_history_full())


def test_lever_savings_reconcile_with_totals(result: dict[str, object]) -> None:
    levers = result["levers"]
    assert [row.component for row in levers] == list(lab.COMPONENT_NAMES)
    assert sum(row.saved_tokens for row in levers) == (
        result["stuffed_total_tokens"] - result["curated_total_tokens"]
    )
    assert sum(row.stuffed_tokens for row in levers) == result["stuffed_total_tokens"]
    assert sum(row.curated_tokens for row in levers) == result["curated_total_tokens"]
    for row in levers:
        assert row.saved_tokens >= 0
        assert row.stuffed_tokens - row.curated_tokens == row.saved_tokens
    question_row = next(row for row in levers if row.component == "question")
    assert question_row.saved_tokens == 0


def test_layer_stack_is_ordered_prompt_context_harness_loop(result: dict[str, object]) -> None:
    layers = result["layer_stack"]
    assert [layer.name for layer in layers] == ["prompt", "context", "harness", "loop"]
    assert [layer.order for layer in layers] == [1, 2, 3, 4]
    for layer in layers:
        assert layer.owner and layer.scope and layer.artifact
        assert layer.failure_if_ignored
    assert len({layer.owner for layer in layers}) == 4


# ---------------------------------------------------------------------------
# run_lab consistency and ASCII output
# ---------------------------------------------------------------------------


def test_run_lab_returns_consistent_counts(result: dict[str, object]) -> None:
    queries = result["queries"]
    assert len(queries) == 10
    for mode in ("stuffed", "curated"):
        results = result["results"][mode]
        summary = result["summary"][mode]
        assert len(results) == len(queries)
        assert int(summary["correct"]) == sum(1 for item in results if item.correct)
        assert int(summary["total_tokens"]) == sum(item.tokens for item in results)
        assert math.isclose(
            summary["total_cost"], sum(item.cost_usd for item in results), abs_tol=1e-12
        )
        assert result[f"{mode}_correct"] == int(summary["correct"])
        assert result[f"{mode}_total_tokens"] == int(summary["total_tokens"])
    assert result["curated_total_tokens"] == sum(
        item.tokens for item in result["results"]["curated"]
    )
    assert result["stuffed_avg_tokens"] == pytest.approx(
        result["stuffed_total_tokens"] / len(queries)
    )
    stuffed_window = result["example_stuffed_window"]
    curated_window = result["example_curated_window"]
    assert sum(line.tokens for line in result["stuffed_inventory"]) == stuffed_window.total_tokens
    assert sum(line.tokens for line in result["curated_inventory"]) == curated_window.total_tokens
    assert curated_window.total_tokens < stuffed_window.total_tokens
    assert result["budget"] == lab.WINDOW_BUDGET
    assert stuffed_window.total_tokens < lab.WINDOW_BUDGET


def test_printed_output_is_ascii(capsys: pytest.CaptureFixture[str]) -> None:
    lab.run_lab()
    captured = capsys.readouterr()
    assert captured.out
    assert all(ord(char) < 128 for char in captured.out)
    assert "TOPIC 35 - CONTEXT BUDGET LAB" in captured.out
    assert "1. Scenario and window budget" in captured.out
    assert "8. Layer-stack map: prompt -> context -> harness -> loop" in captured.out
