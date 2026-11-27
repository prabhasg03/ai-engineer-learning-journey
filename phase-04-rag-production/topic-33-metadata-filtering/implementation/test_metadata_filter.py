"""Tests for Topic 33 - predicate semantics, filter placement, and cost math."""

from __future__ import annotations

from datetime import date

import pytest

from metadata_filter import (
    CHUNKS,
    QUERIES,
    All,
    Any_,
    FilteredIndex,
    Not,
    Predicate,
    binomial_tail,
    candidate_budget,
    compile_sql,
    expected_survivors,
    matches,
    paradedb_sql,
    pgvector_sql,
    recommend_strategy,
    rls_sql,
)


SAMPLE = {
    "tenant": "acme",
    "published": date(2025, 3, 1),
    "groups": ["eng", "legal"],
    "sensitivity": "internal",
    "section": "Returns > EU",
}


# -- Predicate semantics ----------------------------------------------------


def test_eq_and_missing_field_follow_sql_null_semantics():
    assert Predicate("tenant", "eq", "acme").matches(SAMPLE)
    assert not Predicate("tenant", "eq", "globex").matches(SAMPLE)
    # A missing field is unknown, not unequal. Both eq and ne return no row.
    assert not Predicate("missing", "eq", "x").matches(SAMPLE)
    assert not Predicate("missing", "ne", "x").matches(SAMPLE)


def test_exists_is_the_only_operator_that_can_match_a_missing_field():
    assert Predicate("missing", "exists", False).matches(SAMPLE)
    assert not Predicate("missing", "exists", True).matches(SAMPLE)
    assert Predicate("tenant", "exists", True).matches(SAMPLE)


def test_in_and_not_in_are_set_membership_on_a_scalar_field():
    assert Predicate("tenant", "in", ["acme", "globex"]).matches(SAMPLE)
    assert not Predicate("tenant", "in", ["initech"]).matches(SAMPLE)
    assert Predicate("tenant", "not_in", ["initech"]).matches(SAMPLE)


def test_date_comparison_accepts_iso_strings_on_either_side():
    assert Predicate("published", "gte", "2025-01-01").matches(SAMPLE)
    assert Predicate("published", "lt", date(2025, 4, 1)).matches(SAMPLE)
    assert not Predicate("published", "gt", date(2025, 3, 1)).matches(SAMPLE)


def test_array_operators_has_and_overlaps():
    assert Predicate("groups", "has", "legal").matches(SAMPLE)
    assert not Predicate("groups", "has", "finance").matches(SAMPLE)
    assert Predicate("groups", "overlaps", ["finance", "legal"]).matches(SAMPLE)
    assert not Predicate("groups", "overlaps", ["finance"]).matches(SAMPLE)


def test_string_operators_contains_and_prefix_are_case_insensitive():
    assert Predicate("section", "contains", "returns").matches(SAMPLE)
    assert Predicate("section", "prefix", "returns").matches(SAMPLE)
    assert not Predicate("section", "prefix", "eu").matches(SAMPLE)


def test_boolean_combinators():
    flt = All(Predicate("tenant", "eq", "acme"), Not(Predicate("sensitivity", "eq", "confidential")))
    assert flt.matches(SAMPLE)
    assert Any_(Predicate("tenant", "eq", "globex"), Predicate("tenant", "eq", "acme")).matches(SAMPLE)
    assert not All(Predicate("tenant", "eq", "acme"), Predicate("sensitivity", "eq", "public")).matches(SAMPLE)


def test_invalid_predicates_are_rejected_early():
    with pytest.raises(ValueError):
        Predicate("tenant; drop table", "eq", "acme")
    with pytest.raises(ValueError):
        Predicate("tenant", "like", "acme")
    with pytest.raises(ValueError):
        Predicate("tenant", "in", "acme")
    with pytest.raises(ValueError):
        Predicate("published", "gt", ["2025-01-01"])
    with pytest.raises(ValueError):
        Predicate("tenant", "exists", "yes")
    with pytest.raises(ValueError):
        All()
    with pytest.raises(ValueError):
        Any_()


# -- SQL compilation --------------------------------------------------------


def test_compile_sql_parameterises_every_value():
    hostile = "acme' OR 1=1 --"
    where, params = compile_sql(
        All(
            Predicate("tenant", "eq", hostile),
            Predicate("published", "gte", date(2026, 1, 1)),
            Predicate("groups", "overlaps", ["eng"]),
            Not(Predicate("sensitivity", "eq", "confidential")),
        ),
        {"tenant": "tenant_id"},
    )
    assert "tenant_id = %s" in where
    assert "OR 1=1" not in where
    assert hostile in params
    assert "published >= %s" in where
    assert "groups && %s" in where
    assert where.count("NOT") == 1


def test_compile_sql_supports_jsonb_metadata_columns():
    where, params = compile_sql(Predicate("tenant", "eq", "acme"), {"tenant": "metadata->>'tenant'"})
    assert where == "metadata->>'tenant' = %s"
    assert params == ["acme"]


def test_exists_compiles_without_a_parameter():
    where, params = compile_sql(Predicate("deleted_at", "exists", False))
    assert where == "deleted_at IS NULL"
    assert params == []


# -- Search placement -------------------------------------------------------


@pytest.fixture(scope="module")
def index() -> FilteredIndex:
    return FilteredIndex(CHUNKS)


def test_exact_search_finds_the_expected_target(index):
    for query in QUERIES:
        assert query.target_id in index.exact(query.text, query.flt, 5)


def test_pre_filter_never_crosses_the_tenant_boundary(index):
    flt = Predicate("tenant", "eq", "acme")
    result = index.search("returns and refunds", flt, k=5, mode="pre", noise=0.0)
    assert result.scope_ok
    assert all(index.by_id[cid].tenant == "acme" for cid in result.ids)


def test_post_filter_underfills_a_selective_query(index):
    flt = Predicate("tenant", "eq", "initech")
    result = index.search("cursor pagination removes offset", flt, k=3, mode="post", noise=0.12)
    assert result.returned < 3
    assert result.scanned == 3
    assert result.scope_ok


def test_overscan_recovers_more_rows_than_post_filter(index):
    flt = Predicate("tenant", "eq", "initech")
    post = index.search("cursor pagination removes offset", flt, k=3, mode="post", overscan=8, noise=0.12)
    wide = index.search("cursor pagination removes offset", flt, k=3, mode="overscan", overscan=8, noise=0.12)
    assert wide.returned >= post.returned
    assert wide.scanned == 24


def test_filtered_traversal_stops_at_k_and_respects_the_budget(index):
    flt = Predicate("tenant", "eq", "acme")
    result = index.search("returns and refunds", flt, k=5, mode="filtered", budget=500, noise=0.12)
    assert result.returned == 5
    assert result.scanned <= 500
    assert result.recall >= 0.6


def test_filtered_traversal_can_exhaust_its_budget_before_k(index):
    flt = Predicate("tenant", "eq", "initech")
    result = index.search("returns and refunds", flt, k=5, mode="filtered", budget=2, noise=0.12)
    assert result.scanned == 2
    assert result.returned <= 2


def test_zero_noise_pre_filter_matches_exact_recall(index):
    for query in QUERIES:
        result = index.search(query.text, query.flt, k=5, mode="pre", noise=0.0)
        assert result.recall == 1.0
        assert result.returned == min(5, result.eligible)


def test_search_requires_a_tenant_guard(index):
    with pytest.raises(ValueError, match="tenant"):
        index.search("anything", Predicate("region", "eq", "us"), k=5)


def test_an_or_filter_is_only_guarded_when_every_branch_is(index):
    guarded = Any_(Predicate("tenant", "eq", "acme"), Predicate("tenant", "eq", "globex"))
    assert index.search("returns", guarded, k=3).scope_ok
    with pytest.raises(ValueError):
        index.search("returns", Any_(Predicate("tenant", "eq", "acme"), Predicate("region", "eq", "us")))


def test_unscoped_post_filter_demonstrates_the_leak(index):
    ids = index.leaky_post_filter("returns and refunds", k=5)
    tenants = {index.by_id[cid].tenant for cid in ids}
    assert len(tenants) > 1


def test_empty_filter_result_is_empty_not_an_error(index):
    flt = All(Predicate("tenant", "eq", "acme"), Predicate("lang", "eq", "fr"))
    result = index.search("returns", flt, k=5, mode="filtered")
    assert result.ids == ()
    assert result.eligible == 0
    assert result.recall == 0.0


def test_bad_search_parameters(index):
    flt = Predicate("tenant", "eq", "acme")
    with pytest.raises(ValueError):
        index.search("x", flt, k=0)
    with pytest.raises(ValueError):
        index.search("x", flt, mode="magic")
    with pytest.raises(ValueError):
        index.search("x", flt, overscan=0)
    with pytest.raises(ValueError):
        index.search("x", flt, budget=0)


# -- Cost arithmetic --------------------------------------------------------


def test_expected_survivors_is_linear_in_selectivity():
    assert expected_survivors(10, 0.5) == 5.0
    assert expected_survivors(10, 0.01) == pytest.approx(0.1)
    with pytest.raises(ValueError):
        expected_survivors(0, 0.5)
    with pytest.raises(ValueError):
        expected_survivors(10, 1.5)


def test_binomial_tail_matches_hand_computation():
    assert binomial_tail(10, 1, 0.5) == pytest.approx(1 - 0.5**10)
    assert binomial_tail(3, 4, 0.5) == 0.0
    assert binomial_tail(10, 0, 0.5) == 1.0
    with pytest.raises(ValueError):
        binomial_tail(10, 1, 2.0)


def test_candidate_budget_grows_as_selectivity_falls():
    budgets = [candidate_budget(10, s) for s in (0.5, 0.2, 0.1, 0.05, 0.01)]
    assert budgets == sorted(budgets)
    assert budgets[-1] > budgets[0]
    # The 95% budget must actually deliver the requested confidence.
    for s, n in zip((0.5, 0.2, 0.1, 0.05, 0.01), budgets):
        assert binomial_tail(n, 10, s) >= 0.95


def test_candidate_budget_rejects_impossible_inputs():
    with pytest.raises(ValueError):
        candidate_budget(0, 0.5)
    with pytest.raises(ValueError):
        candidate_budget(10, 0.0)
    with pytest.raises(ValueError):
        candidate_budget(10, 0.5, confidence=0.4)


def test_recommendation_prefers_native_filter_aware_index():
    rec = recommend_strategy(0.05, k=10, index_supports_filter=True)
    assert rec.strategy == "filtered-ann"
    assert rec.candidates >= 10
    assert "filter-aware" in rec.reason


def test_recommendation_falls_back_to_prefilter_for_tiny_selectivity():
    rec = recommend_strategy(0.02, k=10, index_supports_filter=False)
    assert rec.strategy == "pre-filter"
    with pytest.raises(ValueError):
        recommend_strategy(0.0)


# -- Production SQL ---------------------------------------------------------


def test_pgvector_sql_uses_iterative_scan_and_typed_columns():
    sql = pgvector_sql()
    assert "hnsw.iterative_scan" in sql
    assert "tenant_id = $1" in sql
    assert "deleted_at IS NULL" in sql


def test_paradedb_sql_uses_label_overlap_and_bm25_operator():
    sql = paradedb_sql()
    assert "labels && ARRAY[1, 3]" in sql
    assert "||| $3" in sql


def test_rls_sql_forces_row_level_security():
    sql = rls_sql()
    assert "FORCE ROW LEVEL SECURITY" in sql
    assert "current_setting('app.tenant_id'" in sql
