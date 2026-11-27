"""Tests for Topic 34d - parent-child retrieval lab."""

from __future__ import annotations

import pytest

import parent_child_lab as lab


@pytest.fixture(scope="module")
def documents() -> list[lab.Document]:
    return lab.build_corpus()


@pytest.fixture(scope="module")
def parents(documents: list[lab.Document]) -> list[lab.Parent]:
    return lab.build_parents(documents)


@pytest.fixture(scope="module")
def children(parents: list[lab.Parent]) -> list[lab.Child]:
    return lab.build_children(parents)


@pytest.fixture(scope="module")
def queries() -> list[lab.EvalQuery]:
    return lab.build_queries()


@pytest.fixture(scope="module")
def result() -> dict[str, object]:
    return lab.run_lab()


# ---------------------------------------------------------------------------
# Corpus and hierarchy construction
# ---------------------------------------------------------------------------


def test_corpus_shape(documents: list[lab.Document]) -> None:
    assert len(documents) == 3
    assert {doc.doc_id for doc in documents} == {
        "acme-policy",
        "acme-runbook",
        "ops-manual",
    }
    assert sum(len(doc.sections) for doc in documents) == 8


def test_slugify_is_stable() -> None:
    assert lab.slugify("SEV1 Response") == "sev1-response"
    assert lab.slugify("On-Call Handoff") == "on-call-handoff"
    assert lab.slugify("Data Retention!") == "data-retention"


def test_split_sentences_keeps_abbreviations_whole() -> None:
    parts = lab.split_sentences("One. Two? Three!")
    assert parts == ["One.", "Two?", "Three!"]
    assert lab.split_sentences("   ") == []


def test_parent_ids_are_unique_and_stable(parents: list[lab.Parent]) -> None:
    ids = [parent.parent_id for parent in parents]
    assert len(ids) == len(set(ids))
    assert "acme-policy::sev1-response" in ids
    assert "ops-manual::platform-operations" in ids


def test_every_child_maps_to_a_real_parent(
    parents: list[lab.Parent], children: list[lab.Child]
) -> None:
    parent_ids = {parent.parent_id for parent in parents}
    assert len(children) == 49
    assert len({child.child_id for child in children}) == len(children)
    for child in children:
        assert child.parent_id in parent_ids
        assert child.child_id.startswith(child.parent_id + "#c")
        assert child.text


def test_children_partition_parent_text(parents: list[lab.Parent], children: list[lab.Child]) -> None:
    by_parent: dict[str, list[lab.Child]] = {}
    for child in children:
        by_parent.setdefault(child.parent_id, []).append(child)
    for parent in parents:
        ordered = sorted(by_parent[parent.parent_id], key=lambda child: child.index)
        assert [child.index for child in ordered] == list(range(len(ordered)))
        rebuilt = " ".join(child.text for child in ordered)
        assert rebuilt == parent.text


def test_child_index_text_adds_the_section_heading(children: list[lab.Child]) -> None:
    child = next(item for item in children if item.parent_id == "acme-policy::sev1-response")
    assert child.index_text.startswith("SEV1 Response. ")
    assert child.text in child.index_text
    assert child.tokens < len(child.index_text.split())


# ---------------------------------------------------------------------------
# Flat chunking
# ---------------------------------------------------------------------------


def test_flat_chunks_stay_inside_one_document(documents: list[lab.Document]) -> None:
    chunks = lab.build_flat_chunks(documents, max_chars=180)
    longest_sentence = max(
        len(sentence)
        for doc in documents
        for section in doc.sections
        for sentence in lab.split_sentences(section.body)
    )
    for chunk in chunks:
        assert chunk.doc_id in {doc.doc_id for doc in documents}
        assert chunk.parent_ids
        # A single sentence is atomic, so it may exceed the packing budget.
        assert len(chunk.text) <= max(180, longest_sentence)


def test_smaller_flat_chunks_produce_more_chunks(documents: list[lab.Document]) -> None:
    small = lab.build_flat_chunks(documents, max_chars=120)
    large = lab.build_flat_chunks(documents, max_chars=600)
    assert len(small) > len(large)
    assert len(small) == 37
    assert len(large) == 12


def test_flat_prefix_is_index_only(documents: list[lab.Document]) -> None:
    plain = lab.build_flat_chunks(documents, max_chars=180)
    prefixed = lab.build_flat_chunks(documents, max_chars=180, with_prefix=True)
    assert plain[0].index_text == plain[0].text
    assert prefixed[0].prefix
    assert prefixed[0].prefix in prefixed[0].index_text
    assert prefixed[0].text == plain[0].text


def test_flat_chunks_can_span_sections(documents: list[lab.Document]) -> None:
    chunks = lab.build_flat_chunks(documents, max_chars=600)
    assert any(len(chunk.parent_ids) > 1 for chunk in chunks)


# ---------------------------------------------------------------------------
# BM25 and retrieval
# ---------------------------------------------------------------------------


def test_bm25_ranks_the_matching_child(children: list[lab.Child]) -> None:
    index = lab.BM25([child.index_text for child in children])
    ranking = index.rank("AES-256 backup encryption")
    top = children[ranking[0]]
    assert top.parent_id == "acme-runbook::backups"
    assert "AES-256" in top.text


def test_search_children_returns_child_and_ranking(children: list[lab.Child]) -> None:
    child, score, ranking = lab.search_children(children, "monthly restore drills")
    assert child.parent_id == "acme-runbook::backups"
    assert score > 0
    assert len(ranking) == len(children)


def test_search_flat_returns_a_chunk(documents: list[lab.Document]) -> None:
    chunks = lab.build_flat_chunks(documents, max_chars=180)
    chunk, score = lab.search_flat(chunks, "SEV2 escalation Director of SRE")
    assert chunk.doc_id == "acme-policy"
    assert "Director of SRE" in chunk.text
    assert score > 0


def test_parent_child_lookup_expands_the_right_child(
    parents: list[lab.Parent], children: list[lab.Child]
) -> None:
    parent, child, total = lab.search_parent_child(
        children, parents, "What are the backup encryption requirements?"
    )
    assert parent.parent_id == "acme-runbook::backups"
    assert child.parent_id == parent.parent_id
    assert total == len(children)


def test_parent_child_uses_max_not_sum(
    parents: list[lab.Parent], children: list[lab.Child]
) -> None:
    parent, child, _ = lab.search_parent_child(
        children, parents, "What are the SEV1 response requirements?", child_k=3
    )
    index = lab.BM25([item.index_text for item in children])
    ranking = index.rank("What are the SEV1 response requirements?")
    scores = {
        children[position].parent_id: index.score(
            "What are the SEV1 response requirements?", position
        )
        for position in ranking[:3]
    }
    assert parent.parent_id == max(scores, key=lambda key: (scores[key], key))
    assert child.parent_id == parent.parent_id


def test_truncated_parent_keeps_the_first_tokens(parents: list[lab.Parent]) -> None:
    ops = next(item for item in parents if item.parent_id == "ops-manual::platform-operations")
    text = lab.truncated_text(ops, token_limit=20)
    assert len(text.split()) == 20
    assert text == " ".join(ops.text.split()[:20])


def test_parent_only_index_hides_the_buried_answer(parents: list[lab.Parent]) -> None:
    ops = next(item for item in parents if item.parent_id == "ops-manual::platform-operations")
    assert ops.tokens > 512
    assert "Platform Lead" in ops.text
    assert "Platform Lead" not in lab.truncated_text(ops, 512)


# ---------------------------------------------------------------------------
# Query set and coverage
# ---------------------------------------------------------------------------


def test_query_set_is_well_formed(queries: list[lab.EvalQuery], parents: list[lab.Parent]) -> None:
    parent_ids = {parent.parent_id for parent in parents}
    assert len(queries) == 9
    assert len({query.name for query in queries}) == len(queries)
    for query in queries:
        assert query.expected_parent in parent_ids
        assert query.required


def test_coverage_counts_required_facts() -> None:
    assert lab.coverage("15 minutes and 10 minutes", ("15 minutes", "10 minutes")) == 1.0
    assert lab.coverage("15 minutes", ("15 minutes", "10 minutes")) == 0.5
    assert lab.coverage("nothing", ("15 minutes",)) == 0.0


def test_evaluate_variant_aggregates_rows(
    queries: list[lab.EvalQuery], documents: list[lab.Document]
) -> None:
    chunks = lab.build_flat_chunks(documents, max_chars=600)

    def retriever(query: str):
        chunk, _ = lab.search_flat(chunks, query)
        return chunk.text, chunk.parent_ids, chunk.chunk_id

    result = lab.evaluate_variant("flat", queries, retriever)
    assert len(result.rows) == len(queries)
    assert result.complete <= len(queries)
    assert 0.0 <= result.coverage <= 1.0
    assert result.total_tokens == sum(int(row["tokens"]) for row in result.rows)
    assert result.avg_tokens == pytest.approx(result.total_tokens / len(queries))


def test_tokens_per_complete_is_infinite_without_complete_answers(
    queries: list[lab.EvalQuery],
) -> None:
    def retriever(query: str):
        return "nothing useful", (), "none"

    result = lab.evaluate_variant("empty", queries, retriever)
    assert result.complete == 0
    assert result.tokens_per_complete == float("inf")


# ---------------------------------------------------------------------------
# Measured outcomes
# ---------------------------------------------------------------------------


def test_child_to_parent_is_the_only_complete_variant(result: dict[str, object]) -> None:
    variants = {variant.name: variant for variant in result["variants"]}
    best = variants["child -> parent"]
    assert best.complete == 9
    assert best.coverage == pytest.approx(1.0)
    assert best.section_hit == 9
    for name, variant in variants.items():
        if name != "child -> parent":
            assert variant.complete < best.complete


def test_small_flat_chunks_lose_multi_fact_answers(result: dict[str, object]) -> None:
    variants = {variant.name: variant for variant in result["variants"]}
    assert variants["flat 120"].complete == 1
    assert variants["flat 180"].complete == 3
    assert variants["flat 300"].complete == 4
    assert variants["flat 600"].complete == 7


def test_parent_only_truncation_loses_completeness(result: dict[str, object]) -> None:
    variants = {variant.name: variant for variant in result["variants"]}
    parent_only = variants["parent only (512-token window)"]
    assert parent_only.complete == 6
    assert parent_only.coverage == pytest.approx(0.759, abs=0.001)


def test_child_only_matches_the_section_but_not_the_answer(result: dict[str, object]) -> None:
    variants = {variant.name: variant for variant in result["variants"]}
    child_only = variants["child only"]
    assert child_only.section_hit == 9
    assert child_only.complete == 1
    assert child_only.avg_tokens < 10


def test_heading_prefix_is_required_for_short_children(
    result: dict[str, object],
) -> None:
    variants = {variant.name: variant for variant in result["variants"]}
    bare = variants["child bare -> parent"]
    headed = variants["child -> parent"]
    assert bare.complete == 6
    assert bare.coverage < headed.coverage
    assert bare.avg_tokens > headed.avg_tokens


def test_child_to_parent_is_more_token_efficient_than_flat_600(
    result: dict[str, object],
) -> None:
    variants = {variant.name: variant for variant in result["variants"]}
    child_parent = variants["child -> parent"]
    flat_600 = variants["flat 600"]
    assert child_parent.complete > flat_600.complete
    assert child_parent.tokens_per_complete < flat_600.tokens_per_complete


def test_contextual_prefix_does_not_fix_flat_chunk_completeness(
    result: dict[str, object],
) -> None:
    variants = {variant.name: variant for variant in result["variants"]}
    assert variants["flat 180 + prefix"].complete == variants["flat 180"].complete
    assert variants["flat 180 + prefix"].section_hit > variants["flat 180"].section_hit


# ---------------------------------------------------------------------------
# Worked examples
# ---------------------------------------------------------------------------


def test_sev1_worked_example(result: dict[str, object]) -> None:
    assert result["missing_flat"] == ["20 minutes", "5 business days"]
    assert result["missing_child"] == ["10 minutes", "20 minutes", "5 business days"]
    assert result["missing_parent"] == []
    assert result["example_parent"].parent_id == "acme-policy::sev1-response"


def test_buried_fact_example(result: dict[str, object]) -> None:
    assert result["buried_in_window"] is False
    assert result["buried_parent_only"].parent_id == "acme-policy::data-retention"
    assert lab.coverage(
        result["buried_parent_only"].text,
        ("30 days", "one percent", "Platform Lead"),
    ) < 1.0
    assert result["buried_parent_child"].parent_id == "ops-manual::platform-operations"
    assert result["buried_missing"] == []


# ---------------------------------------------------------------------------
# Index shape and lookup
# ---------------------------------------------------------------------------


def test_index_stats_match_the_corpus(
    parents: list[lab.Parent], children: list[lab.Child], documents: list[lab.Document]
) -> None:
    flat = {size: lab.build_flat_chunks(documents, max_chars=size) for size in (120, 180, 300, 600)}
    stats = lab.build_index_stats(parents, children, flat)
    assert stats.parents == 8
    assert stats.children == 49
    assert stats.parent_tokens == 811
    assert stats.child_tokens == 811
    assert stats.parent_child_bytes == stats.parent_bytes + stats.child_bytes + stats.mapping_bytes
    assert stats.flat_counts[120] == 37
    assert stats.flat_counts[600] == 12


def test_hierarchy_stores_parents_once(
    parents: list[lab.Parent], children: list[lab.Child], documents: list[lab.Document]
) -> None:
    flat = {size: lab.build_flat_chunks(documents, max_chars=size) for size in (120, 180, 300, 600)}
    stats = lab.build_index_stats(parents, children, flat)
    assert stats.parent_child_bytes > stats.flat_bytes[180]
    assert stats.parent_child_bytes / stats.flat_bytes[180] > 2.0
    assert stats.mapping_bytes > 0


def test_lookup_benchmark_is_positive(parents: list[lab.Parent]) -> None:
    assert lab.benchmark_lookup(parents, iterations=1000) > 0


def test_run_lab_returns_every_section(result: dict[str, object]) -> None:
    for key in (
        "documents",
        "parents",
        "children",
        "flat_by_size",
        "queries",
        "variants",
        "stats",
        "ops_parent",
        "buried_parent_only",
        "buried_parent_child",
    ):
        assert key in result
    assert len(result["flat_by_size"]) == 4
