"""Tests for Topic 34g - Graph RAG lab."""

from __future__ import annotations

import pytest

import graphrag_lab as lab


@pytest.fixture(scope="module")
def documents() -> list[lab.Document]:
    return lab.build_corpus()


@pytest.fixture(scope="module")
def chunks(documents: list[lab.Document]) -> list[lab.Chunk]:
    return lab.build_chunks(documents)


@pytest.fixture(scope="module")
def gazetteer() -> lab.Gazetteer:
    return lab.Gazetteer(lab.build_entities())


@pytest.fixture(scope="module")
def graph(chunks: list[lab.Chunk], gazetteer: lab.Gazetteer) -> lab.Graph:
    return lab.build_graph(chunks, gazetteer)


@pytest.fixture(scope="module")
def communities(graph: lab.Graph) -> list[lab.Community]:
    return lab.greedy_communities(graph)


@pytest.fixture(scope="module")
def queries() -> list[lab.EvalQuery]:
    return lab.build_queries()


@pytest.fixture(scope="module")
def by_name(queries: list[lab.EvalQuery]) -> dict[str, lab.EvalQuery]:
    return {query.name: query for query in queries}


@pytest.fixture(scope="module")
def result() -> dict[str, object]:
    return lab.run_lab()


def chunk_with(chunks: list[lab.Chunk], text: str) -> lab.Chunk:
    return next(chunk for chunk in chunks if chunk.text == text)


# ---------------------------------------------------------------------------
# Corpus and gazetteer
# ---------------------------------------------------------------------------


def test_corpus_shape(documents: list[lab.Document], chunks: list[lab.Chunk]) -> None:
    assert len(documents) == 14
    assert len(chunks) == 52
    assert len({chunk.chunk_id for chunk in chunks}) == 52
    assert chunks[0].chunk_id == "svc-payments#0"


def test_gazetteer_has_every_entity(gazetteer: lab.Gazetteer) -> None:
    assert len(gazetteer.specs) == 24
    assert gazetteer.type_of("Payments API") == "Service"
    assert gazetteer.type_of("Ledger database") == "System"
    assert gazetteer.type_of("Data Platform team") == "Team"
    assert gazetteer.type_of("PCI policy") == "Policy"
    assert gazetteer.type_of("audit logs") == "DataAsset"
    assert gazetteer.type_of("Nobody") == "Unknown"


def test_gazetteer_resolves_aliases(gazetteer: lab.Gazetteer) -> None:
    assert gazetteer.link("the ledger stores audit trail rows") == [
        "Ledger database",
        "audit logs",
    ]
    assert gazetteer.link("Dana and Priya are on call") == ["Dana Ruiz", "Priya Nair"]
    assert gazetteer.link("no entities here") == []


def test_gazetteer_mentions_do_not_overlap(gazetteer: lab.Gazetteer) -> None:
    mentions = gazetteer.find("The Data Platform team owns the Ledger database.")
    assert [mention.name for mention in mentions] == [
        "Data Platform team",
        "Ledger database",
    ]
    for left, right in zip(mentions, mentions[1:]):
        assert left.end <= right.start


def test_tokenize_and_stem() -> None:
    assert lab.tokenize("Incident 1042: latency!") == ["incident", "1042", "latency"]
    assert lab.content_terms("What is the RPO of the Ledger?") == ["rpo", "ledger"]
    assert lab.stem("policies") == "policy"
    assert lab.stem("requirements") == "require"


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------


def test_extract_passive_ownership(
    chunks: list[lab.Chunk], gazetteer: lab.Gazetteer
) -> None:
    chunk = chunk_with(chunks, "Payments API is a service owned by the Payments team.")
    edges = lab.extract_triples(chunk, gazetteer)
    assert ("Payments API", "owned_by", "Payments team") in {
        (edge.subject, edge.relation, edge.object) for edge in edges
    }


def test_extract_active_ownership_is_reversed(
    chunks: list[lab.Chunk], gazetteer: lab.Gazetteer
) -> None:
    chunk = chunk_with(chunks, "The Payments team owns Payments API.")
    edges = lab.extract_triples(chunk, gazetteer)
    assert [(edge.subject, edge.relation, edge.object) for edge in edges] == [
        ("Payments API", "owned_by", "Payments team")
    ]


def test_extract_reporting_and_leadership(
    chunks: list[lab.Chunk], gazetteer: lab.Gazetteer
) -> None:
    led = chunk_with(chunks, "The Data Platform team is led by Sam Okafor.")
    reports = chunk_with(chunks, "Sam Okafor reports to Marcus Webb.")
    assert [
        (edge.subject, edge.relation, edge.object)
        for edge in lab.extract_triples(led, gazetteer)
    ] == [("Data Platform team", "led_by", "Sam Okafor")]
    assert [
        (edge.subject, edge.relation, edge.object)
        for edge in lab.extract_triples(reports, gazetteer)
    ] == [("Sam Okafor", "reports_to", "Marcus Webb")]


def test_extract_root_cause_from_both_phrasings(
    chunks: list[lab.Chunk], gazetteer: lab.Gazetteer
) -> None:
    first = chunk_with(
        chunks, "The root cause of Incident 1042 was the Ledger database."
    )
    second = chunk_with(
        chunks, "A missing index in the Ledger database caused Incident 1042."
    )
    for chunk in (first, second):
        edges = lab.extract_triples(chunk, gazetteer)
        assert ("Incident 1042", "root_cause", "Ledger database") in {
            (edge.subject, edge.relation, edge.object) for edge in edges
        }


def test_extract_attributes(
    chunks: list[lab.Chunk], gazetteer: lab.Gazetteer
) -> None:
    rpo = chunk_with(
        chunks,
        "The Ledger database has a recovery point objective of 4 hours.",
    )
    requirement = chunk_with(
        chunks, "The PCI policy requires tokenization of card data."
    )
    kind = chunk_with(
        chunks, "Incident 1042 was a latency regression in Payments API."
    )
    assert lab.extract_attributes(rpo, gazetteer) == [
        ("Ledger database", "rpo", "4 hours")
    ]
    assert lab.extract_attributes(requirement, gazetteer) == [
        ("PCI policy", "requirement", "tokenization of card data")
    ]
    assert lab.extract_attributes(kind, gazetteer) == [
        ("Incident 1042", "kind", "a latency regression in Payments API")
    ]


def test_extract_attributes_ignores_unrelated_sentences(
    chunks: list[lab.Chunk], gazetteer: lab.Gazetteer
) -> None:
    chunk = chunk_with(chunks, "The Ledger database stores audit logs.")
    assert lab.extract_attributes(chunk, gazetteer) == []


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------


def test_graph_shape(graph: lab.Graph) -> None:
    assert len(graph.nodes) == 23
    assert len(graph.edges) == 36
    assert graph.degree("Ledger database") == 7
    assert graph.degree("audit logs") == 1


def test_graph_is_symmetric(graph: lab.Graph) -> None:
    for edge in graph.edges:
        assert edge in graph.adj[edge.subject]
        assert edge in graph.adj[edge.object]


def test_graph_dedupes_edges(graph: lab.Graph) -> None:
    edge = graph.edges[0]
    assert graph.add_edge(edge) is False
    assert len(graph.edges) == 36


def test_graph_attribute_first_wins(graph: lab.Graph) -> None:
    assert graph.attributes["Incident 1042"]["kind"] == (
        "a latency regression in Payments API"
    )
    graph.add_attribute("Incident 1042", "kind", "overwritten")
    assert graph.attributes["Incident 1042"]["kind"] == (
        "a latency regression in Payments API"
    )


def test_graph_has_all_types(graph: lab.Graph) -> None:
    types = {graph.type_of(node) for node in graph.nodes}
    assert types == {
        "Service",
        "System",
        "Team",
        "Person",
        "Policy",
        "Incident",
        "DataAsset",
    }


def test_graph_edges_are_sorted(graph: lab.Graph) -> None:
    keys = [(edge.subject, edge.relation, edge.object) for edge in graph.edges]
    assert keys == sorted(keys)


def test_graph_does_not_contain_orphan_gazetteer_entries(graph: lab.Graph) -> None:
    """`application logs` is in the gazetteer but never in a relation.

    A gazetteer entry only becomes a graph node when an extracted edge or
    attribute mentions it. That is a useful reminder: the graph is a view over
    extracted facts, not a copy of the entity list.
    """
    assert "application logs" not in graph.nodes
    assert "application logs" in graph.gazetteer.by_name


# ---------------------------------------------------------------------------
# BM25 baseline
# ---------------------------------------------------------------------------


def test_bm25_answers_single_fact_questions(
    chunks: list[lab.Chunk], by_name: dict[str, lab.EvalQuery]
) -> None:
    assert lab.bm25_search(chunks, by_name["sh-rpo"]).answer_ok
    assert lab.bm25_search(chunks, by_name["sh-oncall"]).answer_ok
    assert lab.bm25_search(chunks, by_name["sh-replication"]).answer_ok


def test_bm25_misses_multi_hop_questions(
    chunks: list[lab.Chunk], by_name: dict[str, lab.EvalQuery]
) -> None:
    for name in (
        "mh-audit-team",
        "mh-ledger-lead",
        "mh-payments-policy",
        "mh-incident-team",
        "mh-report-chain",
        "mh-audit-trail",
    ):
        assert not lab.bm25_search(chunks, by_name[name]).answer_ok


def test_bm25_misses_attribute_question(
    chunks: list[lab.Chunk], by_name: dict[str, lab.EvalQuery]
) -> None:
    result = lab.bm25_search(chunks, by_name["sh-pci"])
    assert not result.answer_ok
    assert result.answer == "The PCI policy applies to Payments API."


def test_bm25_larger_k_improves_recall(
    chunks: list[lab.Chunk], by_name: dict[str, lab.EvalQuery]
) -> None:
    query = by_name["mh-rpo-team"]
    small = lab.bm25_search(chunks, query, k=3)
    large = lab.bm25_search(chunks, query, k=6)
    assert not small.answer_ok_k
    assert large.answer_ok_k
    assert large.context_tokens > small.context_tokens


def test_bm25_reports_both_top1_and_context(
    chunks: list[lab.Chunk], by_name: dict[str, lab.EvalQuery]
) -> None:
    result = lab.bm25_search(chunks, by_name["mh-rpo-team"], k=6)
    assert not result.answer_ok
    assert result.answer_ok_k
    assert result.mode == "bm25"


# ---------------------------------------------------------------------------
# Query analysis
# ---------------------------------------------------------------------------


def test_relation_cues(by_name: dict[str, lab.EvalQuery]) -> None:
    assert lab.relation_cues(by_name["mh-audit-team"].query) == {
        "owned_by",
        "stores",
    }
    assert lab.relation_cues(by_name["mh-report-chain"].query) == {
        "led_by",
        "reports_to",
    }
    assert lab.relation_cues(by_name["mh-audit-trail"].query) == {
        "owned_by",
        "stores",
    }


def test_expected_type(by_name: dict[str, lab.EvalQuery]) -> None:
    assert lab.expected_type(by_name["mh-audit-team"].query) == "Team"
    assert lab.expected_type(by_name["mh-ledger-lead"].query) == "Person"
    assert lab.expected_type(by_name["mh-payments-policy"].query) == "Policy"
    assert lab.expected_type(by_name["sh-rpo"].query) == "Value"
    assert lab.expected_type(by_name["sh-pci"].query) == "Value"


def test_attribute_query(by_name: dict[str, lab.EvalQuery]) -> None:
    assert lab.attribute_query(by_name["sh-rpo"].query) == ("rpo", None)
    assert lab.attribute_query(by_name["mh-rpo-team"].query) == ("rpo", "4")
    assert lab.attribute_query(by_name["sh-pci"].query) == ("requirement", None)
    assert lab.attribute_query(by_name["mh-audit-team"].query) is None


# ---------------------------------------------------------------------------
# Local search
# ---------------------------------------------------------------------------


def test_enumerate_paths_respects_depth_and_cycles(graph: lab.Graph) -> None:
    paths = lab.enumerate_paths(graph, "audit logs", max_hops=2)
    assert paths
    assert max(len(path.edges) for path in paths) == 2
    for path in paths:
        assert len(set(path.nodes)) == len(path.nodes)


def test_path_score_prefers_the_expected_type(
    graph: lab.Graph, by_name: dict[str, lab.EvalQuery]
) -> None:
    query = by_name["mh-audit-team"]
    cues = lab.relation_cues(query.query)
    good = lab.Path(
        ("audit logs", "Ledger database", "Data Platform team"),
        (
            lab.Edge("Ledger database", "stores", "audit logs", "d", "s"),
            lab.Edge("Ledger database", "owned_by", "Data Platform team", "d", "s"),
        ),
    )
    detour = lab.Path(
        ("audit logs", "Ledger database", "Audit policy", "Compliance team"),
        (
            lab.Edge("Ledger database", "stores", "audit logs", "d", "s"),
            lab.Edge("Audit policy", "applies_to", "Ledger database", "d", "s"),
            lab.Edge("Audit policy", "owned_by", "Compliance team", "d", "s"),
        ),
    )
    good_score = lab.path_score(graph, good, query.query, "Team", cues)
    detour_score = lab.path_score(graph, detour, query.query, "Team", cues)
    assert good_score > detour_score


def test_local_search_two_hop_ownership(
    graph: lab.Graph, by_name: dict[str, lab.EvalQuery]
) -> None:
    result = lab.local_search(graph, by_name["mh-audit-team"])
    assert result.answer == "Data Platform team"
    assert result.answer_ok
    assert result.hops == 2
    assert result.seeds == ("audit logs",)
    assert result.facts == (
        "Ledger database stores audit logs.",
        "Ledger database owned by Data Platform team.",
    )


def test_local_search_reporting_chain(
    graph: lab.Graph, by_name: dict[str, lab.EvalQuery]
) -> None:
    result = lab.local_search(graph, by_name["mh-report-chain"])
    assert result.answer == "Marcus Webb"
    assert result.answer_ok
    assert [edge.relation for edge in result.paths[0].edges] == [
        "led_by",
        "reports_to",
    ]


def test_local_search_incident_root_cause(
    graph: lab.Graph, by_name: dict[str, lab.EvalQuery]
) -> None:
    result = lab.local_search(graph, by_name["mh-incident-team"])
    assert result.answer == "Data Platform team"
    assert result.answer_ok
    assert [edge.relation for edge in result.paths[0].edges] == [
        "root_cause",
        "owned_by",
    ]


def test_local_search_uses_attribute_as_filter(
    graph: lab.Graph, by_name: dict[str, lab.EvalQuery]
) -> None:
    result = lab.local_search(graph, by_name["mh-rpo-team"])
    assert result.answer == "Data Platform team"
    assert result.answer_ok
    assert result.seeds == ("Ledger database",)
    assert result.hops == 1


def test_local_search_returns_attribute_values(
    graph: lab.Graph, by_name: dict[str, lab.EvalQuery]
) -> None:
    rpo = lab.local_search(graph, by_name["sh-rpo"])
    pci = lab.local_search(graph, by_name["sh-pci"])
    assert rpo.action == "attribute"
    assert rpo.answer == "4 hours"
    assert rpo.hops == 0
    assert pci.action == "attribute"
    assert pci.answer == "tokenization of card data"
    assert pci.seeds == ("PCI policy",)


def test_local_search_alias_linking(
    graph: lab.Graph, by_name: dict[str, lab.EvalQuery]
) -> None:
    result = lab.local_search(graph, by_name["mh-audit-trail"])
    assert result.answer == "Data Platform team"
    assert result.answer_ok
    assert "audit logs" in result.seeds


def test_local_search_fails_when_the_edge_was_never_extracted(
    graph: lab.Graph,
    chunks: list[lab.Chunk],
    by_name: dict[str, lab.EvalQuery],
) -> None:
    """The corpus says the Ledger is replicated to the EU, but there is no
    `replicated_to` cue, so the graph has no edge. BM25 finds the sentence;
    the graph does not. This is the extraction-gap failure mode.
    """
    query = by_name["sh-replication"]
    assert lab.bm25_search(chunks, query).answer_ok
    result = lab.local_search(graph, query)
    assert not result.answer_ok
    assert result.answer != "EU region"


def test_local_search_without_a_seed_returns_no_path(
    graph: lab.Graph,
) -> None:
    query = lab.EvalQuery("x", "What is the airspeed of a swallow?", ("x",), "single-hop")
    result = lab.local_search(graph, query)
    assert result.action == "no_path"
    assert not result.answer_ok
    assert result.context_tokens == 0


def test_local_search_is_deterministic(
    graph: lab.Graph, by_name: dict[str, lab.EvalQuery]
) -> None:
    query = by_name["mh-payments-policy"]
    first = lab.local_search(graph, query)
    second = lab.local_search(graph, query)
    assert first.answer == second.answer
    assert first.facts == second.facts


# ---------------------------------------------------------------------------
# Communities and global search
# ---------------------------------------------------------------------------


def test_communities_partition_the_graph(
    graph: lab.Graph, communities: list[lab.Community]
) -> None:
    assert len(communities) == 3
    members = [member for community in communities for member in community.members]
    assert len(members) == len(graph.nodes) == 23
    assert len(set(members)) == 23
    assert {community.community_id for community in communities} == {0, 1, 2}


def test_community_summaries(communities: list[lab.Community]) -> None:
    assert [community.tokens for community in communities] == [99, 81, 98]
    assert sum(community.tokens for community in communities) == 278
    for community in communities:
        assert community.summary.startswith(f"Community {community.community_id}")
        assert "Key facts:" in community.summary


def test_global_search_synthesises_incident_risks(
    graph: lab.Graph,
    communities: list[lab.Community],
    by_name: dict[str, lab.EvalQuery],
) -> None:
    result = lab.global_search(graph, communities, by_name["gl-risks"])
    assert result.answer_ok
    assert "latency regression" in result.answer
    assert "stale embedding" in result.answer
    assert result.map_tokens == 278


def test_global_search_synthesises_ownership(
    graph: lab.Graph,
    communities: list[lab.Community],
    by_name: dict[str, lab.EvalQuery],
) -> None:
    result = lab.global_search(graph, communities, by_name["gl-ownership"])
    assert result.answer_ok
    assert "Payments team" in result.answer
    assert "Discovery team" in result.answer


def test_global_search_synthesises_policies(
    graph: lab.Graph,
    communities: list[lab.Community],
    by_name: dict[str, lab.EvalQuery],
) -> None:
    result = lab.global_search(graph, communities, by_name["gl-policies"])
    assert result.answer_ok
    assert "PCI policy" in result.answer
    assert "Audit policy" in result.answer


def test_global_search_respects_the_token_budget(
    graph: lab.Graph,
    communities: list[lab.Community],
    by_name: dict[str, lab.EvalQuery],
) -> None:
    result = lab.global_search(graph, communities, by_name["gl-risks"], budget=40)
    assert result.context_tokens <= 40


def test_global_search_on_a_local_question_is_expensive(
    graph: lab.Graph,
    communities: list[lab.Community],
    by_name: dict[str, lab.EvalQuery],
) -> None:
    query = by_name["mh-audit-team"]
    local = lab.local_search(graph, query)
    glob = lab.global_search(graph, communities, query)
    assert glob.answer_ok
    assert glob.map_tokens == 278
    assert local.context_tokens < glob.context_tokens


def test_global_search_is_deterministic(
    graph: lab.Graph,
    communities: list[lab.Community],
    by_name: dict[str, lab.EvalQuery],
) -> None:
    query = by_name["gl-policies"]
    first = lab.global_search(graph, communities, query)
    second = lab.global_search(graph, communities, query)
    assert first.answer == second.answer


# ---------------------------------------------------------------------------
# Hybrid router and aggregates
# ---------------------------------------------------------------------------


def test_hybrid_routes_by_query_kind(
    graph: lab.Graph,
    communities: list[lab.Community],
    queries: list[lab.EvalQuery],
) -> None:
    for query in queries:
        result = lab.hybrid_search(graph, communities, query)
        expected = "global" if query.kind == "global" else "local"
        assert result.mode == expected, query.name


def test_aggregate_correctness(result: dict[str, object]) -> None:
    assert result["base_correct"] == 3
    assert result["base_correct_k"] == 3
    assert result["base_correct_k6"] == 6
    assert result["local_correct"] == 12
    assert result["global_correct"] == 3
    assert result["hybrid_correct"] == 15
    assert len(result["queries"]) == 16


def test_graph_beats_bm25_on_multi_hop(result: dict[str, object]) -> None:
    queries = result["queries"]
    local = result["local"]
    names = {query.name for query in queries if query.kind == "multi-hop"}
    local_ok = sum(
        1 for item in local if item.name in names and item.answer_ok
    )
    assert local_ok == 9


def test_hybrid_uses_fewer_tokens_than_bm25(result: dict[str, object]) -> None:
    assert result["base_tokens"] == 403
    assert result["hybrid_tokens"] == 340
    assert result["hybrid_tokens"] < result["base_tokens"]


def test_graph_costs_more_and_is_slower(result: dict[str, object]) -> None:
    assert result["hybrid_cost"] > result["base_cost"]
    assert result["hybrid_ms"] > result["base_ms"]
    assert result["base_cost"] == pytest.approx(0.001606)
    assert result["hybrid_cost"] == pytest.approx(0.00668)


def test_ingest_cost(result: dict[str, object]) -> None:
    ingest = result["ingest"]
    assert ingest.ingest == pytest.approx(0.0119)
    assert ingest.ingest_ms == pytest.approx(3720.0)
    assert result["community_count"] == 3


def test_global_map_token_total(result: dict[str, object]) -> None:
    assert result["global_map_tokens"] == 834


def test_run_lab_returns_every_section(result: dict[str, object]) -> None:
    for key in (
        "documents",
        "chunks",
        "graph",
        "communities",
        "queries",
        "baseline",
        "local",
        "global",
        "hybrid",
        "base_correct",
        "base_correct_k",
        "base_correct_k6",
        "local_correct",
        "global_correct",
        "hybrid_correct",
        "base_tokens",
        "hybrid_tokens",
        "global_map_tokens",
        "base_cost",
        "hybrid_cost",
        "base_ms",
        "hybrid_ms",
        "ingest",
        "node_count",
        "edge_count",
        "community_count",
    ):
        assert key in result
