"""Tests for Topic 37 - Just-in-time retrieval and progressive disclosure lab."""

from __future__ import annotations

import pytest

import jit_retrieval_lab as lab


@pytest.fixture(scope="module")
def workspace() -> lab.Workspace:
    return lab.build_base_workspace()


@pytest.fixture(scope="module")
def questions() -> list[lab.Question]:
    return lab.build_questions()


@pytest.fixture(scope="module")
def result() -> dict[str, object]:
    return lab.run_lab()


@pytest.fixture(scope="module")
def jit_runs(
    workspace: lab.Workspace, questions: list[lab.Question]
) -> list[lab.AgentRun]:
    return lab.run_jit_all(workspace, questions)


# ---------------------------------------------------------------------------
# Metadata and progressive disclosure levels
# ---------------------------------------------------------------------------


def test_metadata_record_contains_path_kind_size_updated_summary(
    workspace: lab.Workspace,
) -> None:
    doc = workspace.by_path["logs/gateway-2026-11.log"]
    l0 = lab.metadata_line(doc, "L0")
    l1 = lab.metadata_line(doc, "L1")
    assert "logs/gateway-2026-11.log" in l0
    assert "size_tok=2223" in l0
    assert "updated=2026-11-16" in l0
    assert "summary=" not in l0
    assert "summary=" in l1
    assert 'summary="Gateway access log for November 2026 (large)"' in l1
    assert lab.count_tokens(l1) > lab.count_tokens(l0)


def test_metadata_level_l2_is_payload_not_a_listing_level() -> None:
    with pytest.raises(ValueError):
        lab.metadata_line(lab.build_anchor_docs()[0], "L2")
    with pytest.raises(ValueError):
        lab.metadata_line(lab.build_anchor_docs()[0], "L9")


def test_disclosure_levels_metadata_much_smaller_than_payload(
    workspace: lab.Workspace,
) -> None:
    levels = lab.disclosure_levels(workspace)
    assert levels["docs"] == 12
    assert levels["L0"] == 130
    assert levels["L1"] == 231
    assert levels["L2"] == 5114
    assert levels["L0"] < levels["L1"] < levels["L2"]
    # metadata is a few percent of the payload
    assert levels["L0"] / levels["L2"] < 0.05
    assert levels["L1"] / levels["L2"] < 0.10


# ---------------------------------------------------------------------------
# Tools: list_dir, search, grep, head, read_section
# ---------------------------------------------------------------------------


def test_list_dir_returns_metadata_only_not_payloads(
    workspace: lab.Workspace,
) -> None:
    listing = lab.list_dir(workspace, prefix="logs/", level="L1")
    assert len(listing.entries) == 1
    entry = listing.entries[0]
    assert entry.path == "logs/gateway-2026-11.log"
    assert entry.size_tokens == 2223
    assert entry.updated == "2026-11-16"
    assert entry.summary is not None and "Gateway access log" in entry.summary
    # Payload strings from the file must not leak into metadata output.
    assert "retry_budget_ms=2500" not in listing.text
    assert "request completed" not in listing.text
    assert "req-0097" not in listing.text
    assert listing.tokens == lab.count_tokens(listing.text)
    assert listing.tokens < 60


def test_list_dir_level_l0_has_no_summary_and_prefix_filters(
    workspace: lab.Workspace,
) -> None:
    l0 = lab.list_dir(workspace, prefix="config/", level="L0")
    assert {entry.path for entry in l0.entries} == {
        "config/feature_flags.yaml",
        "config/retention.json",
    }
    assert all(entry.summary is None for entry in l0.entries)
    assert "summary=" not in l0.text
    l1 = lab.list_dir(workspace, prefix="config/", level="L1")
    assert all(entry.summary is not None for entry in l1.entries)
    assert l1.tokens > l0.tokens
    with pytest.raises(ValueError):
        lab.list_dir(workspace, level="L2")


def test_search_returns_pointers_and_short_snippets_not_full_docs(
    workspace: lab.Workspace,
) -> None:
    result = lab.search(workspace, "What is the gateway retry_budget_ms?", k=3)
    assert len(result.hits) == 3
    top = result.hits[0]
    assert top.path == "logs/gateway-2026-11.log"
    assert top.line == 71
    assert top.pointer == "logs/gateway-2026-11.log:71"
    assert top.version == workspace.by_path[top.path].version
    assert "retry_budget_ms=2500" in top.snippet
    assert len(top.snippet.split()) <= lab.SNIPPET_WORDS
    # Snippets, not payloads: unrelated lines of the file are absent.
    assert "status=503" not in result.text
    assert "request_id=req-0002" not in result.text
    assert len(result.text.splitlines()) == 4  # header + 3 hits
    assert result.tokens == lab.count_tokens(result.text)
    assert result.tokens < 100


def test_search_k_and_empty_result(workspace: lab.Workspace) -> None:
    one = lab.search(workspace, "retry_budget_ms", k=1)
    assert len(one.hits) == 1
    none = lab.search(workspace, "xylophone_quasar_zzz", k=3)
    assert none.hits == ()
    assert "NO_HITS" in none.text
    # Every caller is logged as a tool call with its output token count.
    assert workspace.calls[-1].name == "search"


def test_grep_returns_file_line_pointers_and_respects_max_hits(
    workspace: lab.Workspace,
) -> None:
    exact = lab.grep(workspace, "retry_budget_ms")
    assert len(exact.hits) == 1
    hit = exact.hits[0]
    assert hit.pointer == "logs/gateway-2026-11.log:71"
    assert "logs/gateway-2026-11.log:71" in exact.text
    assert "retry_budget_ms=2500" in hit.excerpt
    assert "req-0097" in hit.excerpt
    assert len(hit.excerpt.split()) <= lab.GREP_EXCERPT_WORDS
    capped = lab.grep(workspace, "gateway", max_hits=3)
    assert capped.total_matches > 3
    assert len(capped.hits) == 3
    assert capped.truncated is True
    assert "more matches (truncated)" in capped.text
    scoped = lab.grep(workspace, "2500", prefix="docs/")
    assert scoped.total_matches == 0


def test_read_section_respects_offset_and_limit_with_pointer_metadata(
    workspace: lab.Workspace,
) -> None:
    doc = workspace.by_path["logs/gateway-2026-11.log"]
    res = lab.read_section(workspace, doc.path, offset=69, limit=5)
    assert res.ok is True and res.error is None
    assert res.offset == 69 and res.limit == 5
    assert res.end_line == 73
    assert res.total_lines == 90
    assert res.lines == doc.lines[68:73]
    assert res.truncated is True
    assert res.next_offset == 74
    assert res.version == doc.version
    assert res.payload_tokens == sum(lab.count_tokens(l) for l in res.lines)
    assert res.payload_tokens < res.tokens
    assert res.tokens < res.total_tokens // 5  # one slice, not the 2223-token doc
    assert "tokens_shown=" in res.text and "next_offset=74" in res.text
    assert "71: " in res.text and "retry_budget_ms=2500" in res.text
    # The rest of the file was not returned.
    assert "req-0002" not in res.text


def test_read_section_clamps_bounds_and_handles_tail(
    workspace: lab.Workspace,
) -> None:
    doc = workspace.by_path["config/retention.json"]
    first = lab.read_section(workspace, doc.path, offset=0, limit=2)
    assert first.offset == 1 and first.end_line == 2
    assert first.lines == doc.lines[:2]
    tail = lab.read_section(workspace, doc.path, offset=5, limit=50)
    assert tail.end_line == 6
    assert tail.next_offset is None
    assert tail.truncated is True  # offset > 1
    past = lab.read_section(workspace, doc.path, offset=100, limit=5)
    assert past.ok is True and past.lines == ()
    assert past.next_offset is None


def test_read_section_missing_path_returns_error(workspace: lab.Workspace) -> None:
    res = lab.read_section(workspace, "no/such/file.md", 1, 5)
    assert res.ok is False
    assert res.error == "not_found"
    assert "error=not_found" in res.text
    assert res.lines == ()


def test_read_section_detects_stale_pointer() -> None:
    old = lab.make_doc("docs/note.md", "md", "2026-11-01", "note", ["alpha beta", "gamma"])
    ws = lab.Workspace([old])
    res = lab.read_section(ws, "docs/note.md", 1, 5, version=old.version)
    assert res.ok is True
    # The file changes under the pointer: same path, new version.
    new = lab.make_doc(
        "docs/note.md", "md", "2026-11-02", "note", ["alpha beta", "gamma", "delta"]
    )
    ws2 = lab.Workspace([new])
    stale = lab.read_section(ws2, "docs/note.md", 1, 5, version=old.version)
    assert stale.ok is False
    assert stale.error == "stale_pointer"
    assert "reread=search_again" in stale.text
    assert stale.lines == ()
    fresh = lab.read_section(ws2, "docs/note.md", 1, 5, version=new.version)
    assert fresh.ok is True and len(fresh.lines) == 3


def test_head_and_expand_pointer_wrap_read_section(
    workspace: lab.Workspace,
) -> None:
    head = lab.head(workspace, "logs/gateway-2026-11.log", n=3)
    assert head.offset == 1 and len(head.lines) == 3
    assert head.next_offset == 4 and head.truncated is True
    hit = lab.search(workspace, "retry_budget_ms", k=1).hits[0]
    expanded = lab.expand_pointer(workspace, hit.pointer)
    assert expanded.offset == 69 and expanded.limit == 5
    assert expanded.end_line == 73
    assert any("retry_budget_ms=2500" in line for line in expanded.lines)
    assert lab.parse_pointer(hit.pointer) == ("logs/gateway-2026-11.log", 71)
    with pytest.raises(ValueError):
        lab.parse_pointer("not-a-pointer")


# ---------------------------------------------------------------------------
# JIT policy: calls, answers, tokens
# ---------------------------------------------------------------------------


def test_jit_tool_call_counts_per_question(jit_runs: list[lab.AgentRun]) -> None:
    by_name = {run.name: run for run in jit_runs}
    single = by_name["gateway-retry"]
    assert single.tool_calls == 2
    assert single.round_trips == 3  # search + read + final answer turn
    assert single.call_names == ("search", "read_section")
    multi = by_name["multi-retry-tokens"]
    assert multi.tool_calls == 4
    assert multi.round_trips == 5
    assert multi.call_names == ("search", "read_section", "search", "read_section")
    assert sum(run.tool_calls for run in jit_runs) == 28
    assert sum(run.round_trips for run in jit_runs) == 40


def test_jit_answers_every_question_with_evidence_and_pointer(
    jit_runs: list[lab.AgentRun], questions: list[lab.Question]
) -> None:
    assert len(jit_runs) == 12
    for run, question in zip(jit_runs, questions):
        assert run.answer_ok, f"{run.name}: {run.answer!r}"
        assert run.evidence_hit, run.name
        assert run.pointer_ok, f"{run.name}: {run.pointers!r}"
        gold = tuple(f"{path}:{line}" for path, line in question.gold_lines)
        assert run.pointers == gold
        for fact in question.required:
            assert fact.lower() in run.answer.lower()


def test_jit_reads_much_fewer_context_tokens_than_stuff(
    result: dict[str, object], jit_runs: list[lab.AgentRun]
) -> None:
    stuff_total = result["stuff_tokens_total"]
    jit_total = result["jit_tokens_total"]
    assert isinstance(stuff_total, int) and isinstance(jit_total, int)
    assert jit_total == sum(run.context_tokens for run in jit_runs)
    assert jit_total == 1821
    assert stuff_total == 12 * 2397
    assert stuff_total / jit_total > 10.0
    # even the most expensive JIT question reads a small fraction of a stuffed window
    largest = max(run.context_tokens for run in jit_runs)
    assert largest < 2397 / 5
    assert all(run.context_tokens < 2397 for run in jit_runs)


def test_gateway_large_payload_answered_from_slice(
    jit_runs: list[lab.AgentRun], workspace: lab.Workspace
) -> None:
    run = next(r for r in jit_runs if r.name == "gateway-retry")
    assert run.answer == (
        "2026-11-16T04:07:55Z WARN gateway retry_budget_ms=2500 "
        "exhausted attempts=3 route=/v1/checkout request_id=req-0097"
    )
    assert run.pointers == ("logs/gateway-2026-11.log:71",)
    doc = workspace.by_path["logs/gateway-2026-11.log"]
    assert doc.size_tokens == 2223
    assert run.context_tokens < doc.size_tokens // 5


# ---------------------------------------------------------------------------
# STUFF: truncation and failure when corpus exceeds budget
# ---------------------------------------------------------------------------


def test_stuff_truncates_when_corpus_exceeds_budget(
    result: dict[str, object],
) -> None:
    ctx = result["stuff_context"]
    assert isinstance(ctx, lab.StuffContext)
    assert ctx.total_corpus_tokens == 5114
    assert ctx.budget == 2400
    assert ctx.tokens <= ctx.budget
    assert ctx.total_corpus_tokens > ctx.budget
    assert len(ctx.full_paths) == 7
    assert ctx.partial_paths == ("logs/gateway-2026-11.log",)
    assert len(ctx.omitted_paths) == 4
    assert "exports/usage-2026-10.csv" in ctx.omitted_paths
    assert "builds/ci-run-8841.txt" in ctx.omitted_paths
    assert "tables/latency-budget.csv" in ctx.omitted_paths
    # The truncated context lost the evidence lines.
    assert "team_atlas,ledger_batch,184000" not in ctx.text
    assert "max_error_rate=0.02" not in ctx.text
    assert "checkout,ledger,250" not in ctx.text


def test_stuff_correctness_and_truncation_rate(
    result: dict[str, object], questions: list[lab.Question]
) -> None:
    stuff_runs = result["stuff_runs"]
    assert isinstance(stuff_runs, list)
    assert result["stuff_correct"] == 8
    assert result["jit_correct"] == 12
    assert result["jit_evidence"] == 12
    assert result["jit_pointer"] == 12
    assert result["stuff_truncation_rate"] == pytest.approx(4 / 12)
    missed = {run.name for run in stuff_runs if not run.answer_ok}
    assert missed == {
        "latency-budget",
        "usage-requests",
        "ci-canary",
        "multi-usage-freeze",
    }
    truncated = {run.name for run in stuff_runs if not run.evidence_hit}
    assert truncated == missed
    # Questions whose evidence fits in the budget are still answered.
    by_name = {run.name: run for run in stuff_runs}
    assert by_name["gateway-retry"].answer_ok is True
    assert by_name["multi-retry-tokens"].answer_ok is True
    for run in stuff_runs:
        assert run.context_tokens == 2397
        assert run.tool_calls == 0
        assert run.round_trips == 1
        assert run.pointers == ()
    assert len(questions) == 12


# ---------------------------------------------------------------------------
# Small corpus and latency: stuffing still wins
# ---------------------------------------------------------------------------


def test_small_corpus_and_latency_critical_case_stuffing_wins(
    result: dict[str, object],
) -> None:
    small = result["small_corpus"]
    assert isinstance(small, dict)
    assert small["size"] == 5 and small["probes"] == 4
    assert small["corpus_tokens"] == 2313
    assert small["corpus_tokens"] <= small["budget"]
    assert small["stuff_correct"] == 4 and small["jit_correct"] == 4
    assert small["stuff_truncation_rate"] == 0.0
    # JIT still uses fewer tokens, but stuffing has one round trip and lower latency.
    assert small["jit_tokens_avg"] < small["stuff_loaded_tokens"] / 5
    assert small["jit_calls_avg"] == 2.0
    assert small["jit_round_trips_avg"] == 3.0
    assert small["stuff_latency_ms"] < small["jit_latency_ms"]
    assert small["faster"] == "STUFF"
    assert small["stuff_latency_ms"] <= lab.SLO_MS
    assert small["jit_latency_ms"] > lab.SLO_MS
    assert small["stuff_cost_avg"] > small["jit_cost_avg"]


def test_latency_critical_slo_stuffing_passes_jit_fails(
    result: dict[str, object],
) -> None:
    assert result["stuff_latency_avg"] <= lab.SLO_MS
    assert result["jit_latency_avg"] > lab.SLO_MS
    assert result["stuff_tokens_total"] > result["jit_tokens_total"] * 10
    assert result["jit_round_trips_avg"] > 3.0


# ---------------------------------------------------------------------------
# Sweeps, latency model, cost model
# ---------------------------------------------------------------------------


def test_corpus_size_sweep_grows_and_jit_stays_correct(
    result: dict[str, object],
) -> None:
    sweep = result["sweep"]
    assert isinstance(sweep, list)
    assert [row["size"] for row in sweep] == [5, 20, 100, 500]
    corpus_tokens = [row["corpus_tokens"] for row in sweep]
    assert corpus_tokens == sorted(corpus_tokens)
    assert len(set(corpus_tokens)) == 4
    assert corpus_tokens[0] == 2313 and corpus_tokens[-1] == 62576
    for row in sweep:
        assert row["jit_correct"] == row["probes"]
        assert row["stuff_loaded_tokens"] <= row["budget"]
        assert row["faster"] == "STUFF"  # at the default 450 ms round trip
    by_size = {row["size"]: row for row in sweep}
    assert by_size[5]["stuff_correct"] == 4 and by_size[5]["stuff_truncation_rate"] == 0.0
    assert by_size[20]["stuff_truncation_rate"] == pytest.approx(0.5)
    assert by_size[20]["stuff_correct"] == 6
    for size in (100, 500):
        assert by_size[size]["stuff_truncation_rate"] == 1.0
        assert by_size[size]["stuff_correct"] == 0
        assert by_size[size]["jit_correct"] == 12
    # JIT average tokens stay flat as the corpus grows 100x.
    assert by_size[20]["jit_tokens_avg"] == by_size[500]["jit_tokens_avg"]
    assert by_size[20]["jit_tokens_avg"] < 200


def test_latency_sweep_and_breakeven_round_trip(
    result: dict[str, object],
) -> None:
    rows = result["latency_sweep"]
    assert isinstance(rows, list)
    assert [row["rt_ms"] for row in rows] == [25.0, 100.0, 250.0, 450.0, 900.0, 1800.0]
    assert rows[0]["winner"] == "JIT"
    assert all(row["winner"] == "STUFF" for row in rows[1:])
    assert rows[0]["jit_ms"] < rows[0]["stuff_ms"]
    assert rows[3]["stuff_ms"] < rows[3]["jit_ms"]
    breakeven = result["breakeven_rt_ms"]
    assert isinstance(breakeven, float)
    assert 25.0 < breakeven < 100.0
    assert breakeven < lab.ROUND_TRIP_MS
    # Stuffing latency is one round trip plus a fixed token cost.
    assert rows[3]["stuff_ms"] - rows[0]["stuff_ms"] == pytest.approx(425.0)
    assert result["stuff_latency_avg"] == pytest.approx(rows[3]["stuff_ms"])
    assert result["jit_latency_avg"] == pytest.approx(rows[3]["jit_ms"])


def test_cost_model_math_and_cost_per_correct(
    result: dict[str, object],
) -> None:
    est = lab.estimate(context_tokens=1000, tool_calls=2, round_trips=3)
    expected_cost = (
        (120 + 1000) / 1000 * 0.003 + 2 * 0.0002 + 40 / 1000 * 0.015
    )
    expected_non_rt = (120 + 1000) * 0.08 + 40 * 8.0 + 2 * 15.0
    assert est.input_tokens == 1120
    assert est.cost_usd == pytest.approx(expected_cost)
    assert est.latency_non_rt_ms == pytest.approx(expected_non_rt)
    assert est.latency_ms == pytest.approx(3 * 450.0 + expected_non_rt)
    # Round trips are the only term that scales with the latency constant.
    faster_rt = lab.estimate(1000, 2, 3, round_trip_ms=100.0)
    assert faster_rt.cost_usd == pytest.approx(est.cost_usd)
    assert est.latency_ms - faster_rt.latency_ms == pytest.approx(3 * 350.0)

    stuff_total = result["stuff_cost_total"]
    jit_total = result["jit_cost_total"]
    assert isinstance(stuff_total, float) and isinstance(jit_total, float)
    assert stuff_total == pytest.approx(12 * 0.0081508, rel=1e-3)
    assert jit_total == pytest.approx(sum(r.cost_usd for r in result["jit_runs"]))
    assert jit_total < stuff_total / 3
    stuff_per_correct = stuff_total / result["stuff_correct"]
    jit_per_correct = jit_total / result["jit_correct"]
    assert jit_per_correct < stuff_per_correct / 5
    assert result["jit_calls_total"] == 28


# ---------------------------------------------------------------------------
# Expansion chain and run_lab consistency
# ---------------------------------------------------------------------------


def test_pointer_expansion_chain_is_cheaper_than_reading_payload(
    result: dict[str, object],
) -> None:
    chain = result["chain"]
    listing = chain["listing"]
    found = chain["search"]
    read = chain["read"]
    assert listing.tokens == 19
    assert found.tokens == 41
    assert read.tokens == 149
    assert chain["tokens"] == listing.tokens + found.tokens + read.tokens == 209
    assert chain["payload_tokens"] == 2223
    assert chain["payload_tokens"] / chain["tokens"] > 10.0
    assert read.payload_tokens == 118
    assert "retry_budget_ms=2500" in read.text


def test_run_lab_is_consistent_and_returns_measured_results(
    result: dict[str, object], capsys: pytest.CaptureFixture[str]
) -> None:
    for key in (
        "workspace",
        "questions",
        "stuff_runs",
        "jit_runs",
        "sweep",
        "latency_sweep",
        "levels_base",
        "levels_large",
        "chain",
        "small_corpus",
    ):
        assert key in result
    second = lab.run_lab()
    captured = capsys.readouterr().out
    for key in (
        "stuff_correct",
        "jit_correct",
        "stuff_truncation_rate",
        "stuff_tokens_total",
        "jit_tokens_total",
        "jit_calls_total",
        "breakeven_rt_ms",
    ):
        assert result[key] == second[key], key
    assert result["call_counts"] == second["call_counts"] == {
        "search": 14,
        "read_section": 14,
    }
    assert [row["jit_correct"] for row in result["sweep"]] == [
        row["jit_correct"] for row in second["sweep"]
    ]
    # Output is ASCII-only and printed as numbered sections.
    assert all(ord(ch) < 128 for ch in captured)
    for number in range(1, 12):
        assert f"\n{number}. " in captured
    assert "TOPIC 37 - JUST-IN-TIME RETRIEVAL" in captured
    assert "Bridge to agentic RAG (topic 43)" in captured


def test_large_workspace_metadata_levels_and_tool_outputs_ascii(
    result: dict[str, object],
) -> None:
    large = result["levels_large"]
    assert large["docs"] == 500
    assert large["L0"] == 5498
    assert large["L1"] == 9991
    assert large["L2"] == 62576
    assert large["L0"] < large["L1"] < large["L2"]
    # 500-doc metadata listing (L1) is far smaller than the 500 payloads.
    assert large["L1"] / large["L2"] < 0.20
    for item in result["demo"].values():
        assert all(ord(ch) < 128 for ch in item.text)