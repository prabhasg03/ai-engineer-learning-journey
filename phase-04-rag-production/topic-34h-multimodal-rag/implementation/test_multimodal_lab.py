"""Tests for Topic 34h - Multimodal RAG lab."""

from __future__ import annotations

import pytest

import multimodal_lab as lab


@pytest.fixture(scope="module")
def regions() -> list[lab.Region]:
    return lab.build_document()


@pytest.fixture(scope="module")
def queries() -> list[lab.EvalQuery]:
    return lab.build_queries()


@pytest.fixture(scope="module")
def index(regions: list[lab.Region]) -> lab.Index:
    return lab.build_index(regions)


@pytest.fixture(scope="module")
def result() -> dict[str, object]:
    return lab.run_lab()


# ---------------------------------------------------------------------------
# Document and regions
# ---------------------------------------------------------------------------


def test_document_has_five_regions(regions: list[lab.Region]) -> None:
    assert len(regions) == 5
    assert [region.region_id for region in regions] == [
        "p1-scope",
        "p1-growth",
        "p1-costs",
        "p2-chart",
        "p3-table",
    ]


def test_region_pages(regions: list[lab.Region]) -> None:
    assert regions[0].page == 1
    assert regions[3].page == 2
    assert regions[4].page == 3


def test_region_kinds(regions: list[lab.Region]) -> None:
    assert regions[0].kind == "text"
    assert regions[1].kind == "text"
    assert regions[2].kind == "text"
    assert regions[3].kind == "chart"
    assert regions[4].kind == "table"


def test_text_regions_have_no_visual_tokens(regions: list[lab.Region]) -> None:
    for region in regions[:3]:
        assert region.structural_tokens == ()
        assert len(region.structural_tokens) == 0


def test_chart_region_has_series(regions: list[lab.Region]) -> None:
    chart = regions[3]
    assert chart.kind == "chart"
    assert chart.data["series"] == (("Q1", 31), ("Q2", 38), ("Q3", 48), ("Q4", 42))


def test_table_region_has_rows(regions: list[lab.Region]) -> None:
    table = regions[4]
    assert table.kind == "table"
    assert table.data["rows"] == (
        ("Engineering", 22),
        ("Sales", 15),
        ("Support", 9),
        ("G&A", 6),
    )


# ---------------------------------------------------------------------------
# Rendering and reading
# ---------------------------------------------------------------------------


def test_render_chart_format() -> None:
    canvas = lab.render_chart("Revenue by quarter (USD millions)", (("Q1", 31), ("Q2", 38)))
    assert canvas.startswith("Revenue by quarter (USD millions)")
    assert canvas.splitlines()[1] == "Q1 | " + "#" * 31 + " 31"


def test_render_table_pads_labels() -> None:
    canvas = lab.render_table("Operating costs", (("Engineering", 22), ("G&A", 6)))
    lines = canvas.splitlines()
    assert lines[1].startswith("Engineering | 22")
    assert "G&A         |  6" in lines


def test_read_chart_returns_series_and_tokens() -> None:
    canvas = lab.render_chart("Revenue by quarter (USD millions)", (("Q1", 31), ("Q2", 38)))
    data, tokens, anchors = lab.read_chart(canvas)
    assert data["series"] == (("Q1", 31), ("Q2", 38))
    assert "chart" in tokens
    assert "figure" in tokens
    assert "max" in tokens
    assert "min" in tokens
    assert "total" in tokens


def test_read_chart_validates_bar_length() -> None:
    canvas = "Revenue by quarter\nQ1 | ### 31\n"
    with pytest.raises(ValueError, match="bar length"):
        lab.read_chart(canvas)


def test_read_table_returns_rows_and_tokens() -> None:
    canvas = lab.render_table("Operating costs", (("Engineering", 22), ("Sales", 15)))
    data, tokens, anchors = lab.read_table(canvas)
    assert data["rows"] == (("Engineering", 22), ("Sales", 15))
    assert "table" in tokens
    assert "max" in tokens
    assert "min" in tokens
    assert "total" in tokens
    assert "share" in tokens


# ---------------------------------------------------------------------------
# Patches
# ---------------------------------------------------------------------------


def test_patches_grid_dimensions(regions: list[lab.Region]) -> None:
    chart = regions[3]
    patches = lab.build_patches(chart.canvas, chart.anchors)
    assert len(patches) == lab.PATCH_ROWS * lab.PATCH_COLS


def test_patches_have_structural_tokens(regions: list[lab.Region]) -> None:
    chart = regions[3]
    patches = lab.build_patches(chart.canvas, chart.anchors)
    total_tokens = set()
    for patch in patches:
        total_tokens.update(patch.tokens)
    assert "max" in total_tokens or "min" in total_tokens or "total" in total_tokens


def test_index_builds_patches_for_visual_regions(index: lab.Index) -> None:
    assert "p2-chart" in index.patches
    assert "p3-table" in index.patches
    assert len(index.patches["p2-chart"]) == lab.PATCH_ROWS * lab.PATCH_COLS


def test_index_builds_text_docs(index: lab.Index) -> None:
    assert "p1-scope" in index.text_docs
    assert "p2-chart" in index.text_docs


def test_index_builds_idf(index: lab.Index) -> None:
    assert "max" in index.text_idf or "revenue" in index.text_idf


# ---------------------------------------------------------------------------
# Canonical terms
# ---------------------------------------------------------------------------


def test_canonical_terms_remove_stopwords() -> None:
    terms = lab.canonical_terms("the revenue grew in Q3")
    assert "revenue" in terms
    assert "delta" in terms  # grew maps to delta
    assert "q3" in terms
    assert "the" not in terms
    assert "in" not in terms


def test_canonical_terms_synonyms() -> None:
    assert lab.canonical_terms("highest revenue") == ["max", "revenue"]


# ---------------------------------------------------------------------------
# BM25 / text search
# ---------------------------------------------------------------------------


def test_text_search_returns_top_k(index: lab.Index) -> None:
    results = lab.text_search(index, "What period does the report cover?", k=3)
    assert 1 <= len(results) <= 3
    assert results[0].region.region_id == "p1-scope"


def test_text_search_finds_caption(index: lab.Index) -> None:
    results = lab.text_search(index, "Figure 1 quarterly revenue", k=3)
    ids = [item.region.region_id for item in results]
    assert "p2-chart" in ids


def test_bm25_score_positive_for_overlap() -> None:
    score = lab.bm25_score(
        ["revenue", "quarter"],
        ["revenue", "quarter", "revenue"],
        {"revenue": 1.0, "quarter": 1.0},
        3.0,
    )
    assert score > 0.0


def test_bm25_score_zero_for_no_overlap() -> None:
    score = lab.bm25_score(
        ["revenue"],
        ["operating", "costs"],
        {"revenue": 1.0},
        2.0,
    )
    assert score == 0.0


# ---------------------------------------------------------------------------
# Visual / MaxSim search
# ---------------------------------------------------------------------------


def test_maxsim_zero_for_empty_patches() -> None:
    assert lab.maxsim(["revenue"], []) == 0.0


def test_maxsim_counts_matching_terms() -> None:
    patches = [lab.Patch(0, 0, frozenset({"revenue", "max"}), 1, 0, 0, 0, 0)]
    assert lab.maxsim(["revenue"], patches) == 1.0
    assert lab.maxsim(["revenue", "max"], patches) == 2.0
    assert lab.maxsim(["revenue", "missing"], patches) == 1.0


def test_visual_search_only_indexes_chart_and_table(index: lab.Index) -> None:
    results = lab.visual_search(index, "revenue peak", k=3)
    for item in results:
        assert item.region.kind in ("chart", "table")


def test_visual_search_reads_chart_data(index: lab.Index) -> None:
    results = lab.visual_search(index, "In which quarter did revenue peak?", k=3)
    assert results[0].region.region_id == "p2-chart"
    assert results[0].score > 0.0


def test_visual_search_reads_table_data(index: lab.Index) -> None:
    results = lab.visual_search(index, "Which operating cost category is the largest?", k=3)
    assert results[0].region.region_id == "p3-table"


# ---------------------------------------------------------------------------
# Early fusion
# ---------------------------------------------------------------------------


def test_early_search_one_score_per_region(index: lab.Index) -> None:
    results = lab.early_search(index, "revenue peak", k=3)
    assert len(results) == 3
    assert results[0].region.region_id == "p2-chart"


def test_early_search_finds_text_scope(index: lab.Index) -> None:
    results = lab.early_search(index, "What period does the report cover?", k=3)
    assert results[0].region.region_id == "p1-scope"


# ---------------------------------------------------------------------------
# Late fusion / RRF
# ---------------------------------------------------------------------------


def test_reciprocal_rank_fusion_merges_rankings() -> None:
    region_a = lab.Region("a", 1, "text", (0, 0, 10, 10), "x", "x")
    region_b = lab.Region("b", 1, "text", (0, 0, 10, 10), "y", "y")
    ranking_a = [lab.Retrieved(region_a, 1.0, 1)]
    ranking_b = [lab.Retrieved(region_b, 1.0, 1)]
    fused = lab.reciprocal_rank_fusion([ranking_a, ranking_b], k=60)
    assert len(fused) == 2
    assert fused[0].region.region_id in ("a", "b")


def test_late_search_includes_both_modes(index: lab.Index) -> None:
    results = lab.late_search(index, "revenue peak", k=3)
    ids = [item.region.region_id for item in results]
    assert "p2-chart" in ids


def test_late_search_answers_mixed(index: lab.Index) -> None:
    queries = lab.build_queries()
    mixed = next(query for query in queries if query.name == "mixed")
    results = lab.late_search(index, mixed.query, k=3)
    ids = [item.region.region_id for item in results]
    assert "p2-chart" in ids
    assert "p1-scope" in ids


# ---------------------------------------------------------------------------
# Answering
# ---------------------------------------------------------------------------


def test_answer_chart_peak(regions: list[lab.Region]) -> None:
    chart = regions[3]
    assert lab.answer_chart(chart, "In which quarter did revenue peak?") == "Q3"


def test_answer_chart_value(regions: list[lab.Region]) -> None:
    chart = regions[3]
    assert lab.answer_chart(chart, "What was revenue in Q3?") == "48"


def test_answer_chart_delta(regions: list[lab.Region]) -> None:
    chart = regions[3]
    assert lab.answer_chart(chart, "How much did revenue grow from Q2 to Q3?") == "10"


def test_answer_table_largest(regions: list[lab.Region]) -> None:
    table = regions[4]
    assert lab.answer_table(table, "Which operating cost category is the largest?") == "Engineering"


def test_answer_table_total(regions: list[lab.Region]) -> None:
    table = regions[4]
    assert lab.answer_table(table, "What is the total operating cost?") == "52"


def test_answer_table_share(regions: list[lab.Region]) -> None:
    table = regions[4]
    assert lab.answer_table(table, "What share of operating costs is Engineering?") == "42%"


def test_answer_table_lowest(regions: list[lab.Region]) -> None:
    table = regions[4]
    assert lab.answer_table(table, "Which operating cost category is the smallest?") == "G&A"


def test_answer_text_scope(regions: list[lab.Region]) -> None:
    scope = regions[0]
    assert "fiscal year 2025" in lab.answer_text(scope, "What period does the report cover?")


def test_text_only_cannot_read_chart(regions: list[lab.Region]) -> None:
    chart = regions[3]
    answer = lab.answer_from(chart, "What was revenue in Q3?", text_only=True)
    assert answer == "Figure 1. Quarterly revenue."


def test_visual_only_reads_chart(regions: list[lab.Region]) -> None:
    chart = regions[3]
    answer = lab.answer_from(chart, "What was revenue in Q3?", visual_only=True)
    assert answer == "48"


def test_answer_mixed_combines_visual_and_text(regions: list[lab.Region]) -> None:
    mixed_answer = lab.answer_mixed(regions, "Which quarter had the highest revenue, and what period does the report cover?")
    assert "Q3" in mixed_answer
    assert "fiscal year 2025" in mixed_answer


# ---------------------------------------------------------------------------
# Citations
# ---------------------------------------------------------------------------


def test_build_citation_chart_peak(regions: list[lab.Region]) -> None:
    chart = regions[3]
    citation = lab.build_citation(chart, "In which quarter did revenue peak?")
    assert citation.region_id == "p2-chart"
    assert citation.page == 2
    assert citation.kind == "chart"
    assert citation.evidence_terms == ("Q3", "48")


def test_build_citation_table_total(regions: list[lab.Region]) -> None:
    table = regions[4]
    citation = lab.build_citation(table, "What is the total operating cost?")
    assert citation.region_id == "p3-table"
    assert citation.page == 3
    assert citation.kind == "table"
    assert "52" in citation.evidence_terms


def test_validate_citation_true_for_gold_region(regions: list[lab.Region]) -> None:
    chart = regions[3]
    citation = lab.build_citation(chart, "In which quarter did revenue peak?")
    assert lab.validate_citation(citation, chart)


def test_validate_citation_false_for_wrong_region(regions: list[lab.Region]) -> None:
    chart = regions[3]
    scope = regions[0]
    citation = lab.build_citation(chart, "In which quarter did revenue peak?")
    assert not lab.validate_citation(citation, scope)


# ---------------------------------------------------------------------------
# Query execution aggregates
# ---------------------------------------------------------------------------


def test_run_query_text_mode(index: lab.Index, queries: list[lab.EvalQuery]) -> None:
    for query in queries:
        answer = lab.run_query(index, query, "text")
        assert answer.mode == "text"
        assert isinstance(answer.answer_ok, bool)
        assert isinstance(answer.citation_ok, bool)


def test_run_query_visual_mode(index: lab.Index, queries: list[lab.EvalQuery]) -> None:
    for query in queries:
        answer = lab.run_query(index, query, "visual")
        assert answer.mode == "visual"


def test_run_query_early_mode(index: lab.Index, queries: list[lab.EvalQuery]) -> None:
    for query in queries:
        answer = lab.run_query(index, query, "early")
        assert answer.mode == "early"


def test_run_query_late_mode(index: lab.Index, queries: list[lab.EvalQuery]) -> None:
    for query in queries:
        answer = lab.run_query(index, query, "late")
        assert answer.mode == "late"


def test_run_query_unknown_mode_raises(index: lab.Index, queries: list[lab.EvalQuery]) -> None:
    with pytest.raises(ValueError, match="unknown mode"):
        lab.run_query(index, queries[0], "bogus")


def test_aggregates_match_lab_counts(result: dict[str, object]) -> None:
    assert result["text_correct"] == 2
    assert result["visual_correct"] == 7
    assert result["early_correct"] == 9
    assert result["late_correct"] == 10


def test_late_fusion_hit1_perfect(result: dict[str, object]) -> None:
    assert result["late_hit1"] == 10


def test_mixed_question_answered_by_late(result: dict[str, object]) -> None:
    answers = result["results"]["late"]
    mixed = next(answer for answer in answers if answer.name == "mixed")
    assert mixed.answer_ok
    assert "Q3" in mixed.answer
    assert "fiscal year 2025" in mixed.answer
    assert mixed.citation_ok


# ---------------------------------------------------------------------------
# Retrieval hits
# ---------------------------------------------------------------------------


def test_retrieval_hit_true_when_gold_in_top_k() -> None:
    region = lab.Region("gold", 1, "text", (0, 0, 10, 10), "x", "x")
    answer = lab.Answer(
        name="q", query="x", mode="text", answer="x", answer_ok=True,
        retrieved=("gold", "other"), citation=None, citation_ok=False,
        context_tokens=1, visual_tokens=0,
    )
    assert lab.retrieval_hit(answer, ("gold",), k=1)


def test_retrieval_hit_false_when_gold_not_in_top_k() -> None:
    region = lab.Region("gold", 1, "text", (0, 0, 10, 10), "x", "x")
    answer = lab.Answer(
        name="q", query="x", mode="text", answer="x", answer_ok=True,
        retrieved=("other", "also"), citation=None, citation_ok=False,
        context_tokens=1, visual_tokens=0,
    )
    assert not lab.retrieval_hit(answer, ("gold",), k=1)


# ---------------------------------------------------------------------------
# Cost model
# ---------------------------------------------------------------------------


def test_ingest_cost_text_mode(regions: list[lab.Region]) -> None:
    cost = lab.ingest_cost(regions, 3, "text")
    assert cost.ingest_ms == 5 * 5.0
    assert cost.ingest == 5 * 0.00001


def test_ingest_cost_visual_mode(regions: list[lab.Region]) -> None:
    cost = lab.ingest_cost(regions, 3, "visual")
    assert cost.ingest == 3 * 0.0005
    assert cost.ingest_ms == 3 * 300.0


def test_ingest_cost_early_mode(regions: list[lab.Region]) -> None:
    cost = lab.ingest_cost(regions, 3, "early")
    visual_regions = 2
    expected = 5 * 0.00001 + 3 * 0.0005 + visual_regions * 0.0001
    assert abs(cost.ingest - expected) < 1e-12


def test_query_cost_includes_generation(regions: list[lab.Region]) -> None:
    answer = lab.Answer(
        name="q", query="x", mode="text", answer="x", answer_ok=True,
        retrieved=("p1-scope",), citation=None, citation_ok=False,
        context_tokens=1000, visual_tokens=0,
    )
    cost = lab.query_cost(answer, len(regions), "text")
    assert cost.query_ms > 0
    assert cost.query > 0


def test_cost_modes_all_recorded(result: dict[str, object]) -> None:
    costs = result["costs"]
    assert set(costs) == {"text", "visual", "early", "late"}
    for mode in ("text", "visual", "early", "late"):
        assert costs[mode].ingest_ms >= 0
        assert costs[mode].query_ms >= 0

