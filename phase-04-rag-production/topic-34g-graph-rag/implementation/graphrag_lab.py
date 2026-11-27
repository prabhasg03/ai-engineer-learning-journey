"""Topic 34g - Graph RAG lab.

Build a small entity-relation graph from a document set, then answer two kinds
of question:

* local search  - anchor on an entity, walk relations, answer a multi-hop fact;
* global search - summarise communities, map-reduce over the summaries, answer
  a synthesis question that no single passage contains.

The baseline is BM25 over sentence chunks.  The lab measures where the graph
wins (multi-hop chains, alias-heavy paraphrases, global synthesis) and where it
loses (build cost, extra moving parts, single-fact questions that BM25 already
answers).

Everything is offline and deterministic.  Extraction is a gazetteer plus cue
phrases, not an LLM; community detection is greedy modularity; summaries are
templates.  The point is the retrieval architecture, not the extraction model.

Run:

    python graphrag_lab.py

ASCII-only output.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    sentences: tuple[str, ...]


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    position: int
    text: str

    @property
    def tokens(self) -> int:
        return len(self.text.split())


@dataclass(frozen=True)
class EntitySpec:
    name: str
    type: str
    aliases: tuple[str, ...]


@dataclass(frozen=True)
class Mention:
    start: int
    end: int
    name: str
    type: str


@dataclass(frozen=True)
class Edge:
    subject: str
    relation: str
    object: str
    doc_id: str
    sentence: str

    def other(self, node: str) -> str:
        return self.object if node == self.subject else self.subject

    def render(self) -> str:
        return f"{self.subject} {self.relation.replace('_', ' ')} {self.object}."


@dataclass(frozen=True)
class Path:
    nodes: tuple[str, ...]
    edges: tuple[Edge, ...]


@dataclass(frozen=True)
class Community:
    community_id: int
    members: tuple[str, ...]
    edges: tuple[Edge, ...]
    summary: str
    attribute_facts: tuple[str, ...] = ()

    @property
    def tokens(self) -> int:
        return len(self.summary.split())


@dataclass(frozen=True)
class EvalQuery:
    name: str
    query: str
    required: tuple[str, ...]
    kind: str  # single-hop | multi-hop | global


@dataclass
class SearchResult:
    name: str
    query: str
    mode: str
    action: str
    answer: str
    answer_ok: bool
    answer_ok_k: bool
    required: tuple[str, ...]
    context_tokens: int
    map_tokens: int
    hops: int
    seeds: tuple[str, ...] = ()
    facts: tuple[str, ...] = ()
    paths: tuple[Path, ...] = ()


# ---------------------------------------------------------------------------
# Corpus
# ---------------------------------------------------------------------------


def build_corpus() -> list[Document]:
    return [
        Document(
            "svc-payments",
            "Payments API",
            (
                "Payments API is a service owned by the Payments team.",
                "Payments API depends on the Ledger database.",
                "Payments API is governed by the PCI policy.",
                "Payments API handles card data.",
            ),
        ),
        Document(
            "svc-billing",
            "Billing Worker",
            (
                "Billing Worker is a service owned by the Payments team.",
                "Billing Worker depends on the Ledger database.",
                "Billing Worker depends on the Invoice queue.",
                "Billing Worker is governed by the PCI policy.",
            ),
        ),
        Document(
            "svc-search",
            "Search API",
            (
                "Search API is a service owned by the Discovery team.",
                "Search API depends on the Vector store.",
                "Search API is governed by the Data Retention policy.",
                "Search API returns results from the Vector store.",
            ),
        ),
        Document(
            "sys-ledger",
            "Ledger database",
            (
                "The Ledger database is a system owned by the Data Platform team.",
                "The Ledger database stores audit logs.",
                "The Ledger database has a recovery point objective of 4 hours.",
                "The Ledger database is governed by the Audit policy.",
                "The Ledger database is replicated to the EU region.",
            ),
        ),
        Document(
            "sys-vector",
            "Vector store",
            (
                "The Vector store is a system owned by the Discovery team.",
                "The Vector store stores embeddings.",
                "The Vector store is governed by the Data Retention policy.",
            ),
        ),
        Document(
            "sys-invoice",
            "Invoice queue",
            (
                "The Invoice queue is a system owned by the Payments team.",
                "The Invoice queue stores invoice events.",
            ),
        ),
        Document(
            "team-payments",
            "Payments team",
            (
                "The Payments team is led by Dana Ruiz.",
                "The Payments team owns Payments API.",
                "The Payments team owns Billing Worker.",
                "The Payments team owns the Invoice queue.",
                "Dana Ruiz is on call for Payments API this week.",
            ),
        ),
        Document(
            "team-discovery",
            "Discovery team",
            (
                "The Discovery team is led by Priya Nair.",
                "The Discovery team owns Search API.",
                "The Discovery team owns the Vector store.",
                "Priya Nair is on call for Search API this week.",
            ),
        ),
        Document(
            "team-data-platform",
            "Data Platform team",
            (
                "The Data Platform team is led by Sam Okafor.",
                "The Data Platform team owns the Ledger database.",
                "Sam Okafor reports to Marcus Webb.",
            ),
        ),
        Document(
            "policy-pci",
            "PCI policy",
            (
                "The PCI policy requires tokenization of card data.",
                "The PCI policy applies to Payments API.",
                "The PCI policy applies to Billing Worker.",
                "The PCI policy is owned by the Security team.",
            ),
        ),
        Document(
            "policy-audit",
            "Audit policy",
            (
                "The Audit policy requires 7-year retention of audit logs.",
                "The Audit policy applies to the Ledger database.",
                "The Audit policy is owned by the Compliance team.",
            ),
        ),
        Document(
            "policy-retention",
            "Data Retention policy",
            (
                "The Data Retention policy requires 90-day retention of application logs.",
                "The Data Retention policy applies to Search API.",
                "The Data Retention policy applies to the Vector store.",
            ),
        ),
        Document(
            "incident-1042",
            "Incident 1042",
            (
                "Incident 1042 was a latency regression in Payments API.",
                "The root cause of Incident 1042 was the Ledger database.",
                "A missing index in the Ledger database caused Incident 1042.",
                "Incident 1042 was mitigated by Dana Ruiz.",
            ),
        ),
        Document(
            "incident-1043",
            "Incident 1043",
            (
                "Incident 1043 was a stale embedding issue in Search API.",
                "The root cause of Incident 1043 was the Vector store.",
                "A failed reindex in the Vector store caused Incident 1043.",
                "Incident 1043 was mitigated by Priya Nair.",
            ),
        ),
    ]


def build_chunks(documents: list[Document]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for document in documents:
        for position, sentence in enumerate(document.sentences):
            chunks.append(
                Chunk(
                    chunk_id=f"{document.doc_id}#{position}",
                    doc_id=document.doc_id,
                    position=position,
                    text=sentence,
                )
            )
    return chunks


# ---------------------------------------------------------------------------
# Entity gazetteer
# ---------------------------------------------------------------------------


def build_entities() -> tuple[EntitySpec, ...]:
    return (
        EntitySpec("Payments API", "Service", ("payments api",)),
        EntitySpec("Billing Worker", "Service", ("billing worker",)),
        EntitySpec("Search API", "Service", ("search api",)),
        EntitySpec("Ledger database", "System", ("ledger database", "ledger")),
        EntitySpec("Vector store", "System", ("vector store", "vector index")),
        EntitySpec("Invoice queue", "System", ("invoice queue",)),
        EntitySpec("Payments team", "Team", ("payments team",)),
        EntitySpec("Discovery team", "Team", ("discovery team",)),
        EntitySpec("Data Platform team", "Team", ("data platform team", "data platform")),
        EntitySpec("Security team", "Team", ("security team",)),
        EntitySpec("Compliance team", "Team", ("compliance team",)),
        EntitySpec("Dana Ruiz", "Person", ("dana ruiz", "dana")),
        EntitySpec("Priya Nair", "Person", ("priya nair", "priya")),
        EntitySpec("Sam Okafor", "Person", ("sam okafor", "sam")),
        EntitySpec("Marcus Webb", "Person", ("marcus webb", "marcus")),
        EntitySpec("PCI policy", "Policy", ("pci policy", "pci")),
        EntitySpec("Audit policy", "Policy", ("audit policy",)),
        EntitySpec(
            "Data Retention policy",
            "Policy",
            ("data retention policy", "retention policy"),
        ),
        EntitySpec("Incident 1042", "Incident", ("incident 1042",)),
        EntitySpec("Incident 1043", "Incident", ("incident 1043",)),
        EntitySpec("audit logs", "DataAsset", ("audit logs", "audit log", "audit trail")),
        EntitySpec(
            "application logs",
            "DataAsset",
            ("application logs", "application log"),
        ),
        EntitySpec("embeddings", "DataAsset", ("embeddings", "embedding")),
        EntitySpec("card data", "DataAsset", ("card data",)),
    )


class Gazetteer:
    def __init__(self, specs: tuple[EntitySpec, ...]) -> None:
        self.specs = specs
        self.by_name = {spec.name: spec for spec in specs}
        self.alias_to_name: dict[str, str] = {}
        for spec in specs:
            for alias in spec.aliases:
                self.alias_to_name[alias] = spec.name
        aliases = sorted(self.alias_to_name, key=lambda alias: (-len(alias), alias))
        pattern = "|".join(re.escape(alias) for alias in aliases)
        self._regex = re.compile(rf"\b({pattern})\b", re.IGNORECASE)

    def type_of(self, name: str) -> str:
        spec = self.by_name.get(name)
        return spec.type if spec else "Unknown"

    def find(self, text: str) -> list[Mention]:
        mentions: list[Mention] = []
        last_end = -1
        for match in self._regex.finditer(text):
            if match.start() < last_end:
                continue
            alias = match.group(1).lower()
            name = self.alias_to_name[alias]
            mentions.append(
                Mention(match.start(), match.end(), name, self.type_of(name))
            )
            last_end = match.end()
        return mentions

    def link(self, text: str) -> list[str]:
        seen: list[str] = []
        for mention in self.find(text):
            if mention.name not in seen:
                seen.append(mention.name)
        return seen


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

# (phrase, relation, reversed)
# reversed=False: the entity before the phrase is the subject.
# reversed=True : the entity before the phrase is the object.
CUES: tuple[tuple[str, str, bool], ...] = (
    (" owned by ", "owned_by", False),
    (" owns ", "owned_by", True),
    (" led by ", "led_by", False),
    (" leads ", "led_by", True),
    (" reports to ", "reports_to", False),
    (" depends on ", "depends_on", False),
    (" stores ", "stores", False),
    (" governed by ", "governed_by", False),
    (" governs ", "governed_by", True),
    (" applies to ", "applies_to", False),
    (" on call for ", "on_call_for", False),
    (" mitigated by ", "mitigated_by", False),
    (" handles ", "handles", False),
    (" returns results from ", "reads_from", False),
)


def _nearest_before(mentions: list[Mention], position: int) -> Mention | None:
    candidates = [mention for mention in mentions if mention.end <= position]
    return candidates[-1] if candidates else None


def _nearest_after(mentions: list[Mention], position: int) -> Mention | None:
    candidates = [mention for mention in mentions if mention.start >= position]
    return candidates[0] if candidates else None


def extract_triples(chunk: Chunk, gazetteer: Gazetteer) -> list[Edge]:
    text = chunk.text
    mentions = gazetteer.find(text)
    edges: list[Edge] = []

    for phrase, relation, reversed_order in CUES:
        position = text.find(phrase)
        if position < 0:
            continue
        left = _nearest_before(mentions, position)
        right = _nearest_after(mentions, position + len(phrase))
        if left is None or right is None or left.name == right.name:
            continue
        if reversed_order:
            subject, obj = right.name, left.name
        else:
            subject, obj = left.name, right.name
        edges.append(Edge(subject, relation, obj, chunk.doc_id, text))

    # Root-cause patterns are structured enough to special-case.
    match = re.search(
        r"root cause of (?P<incident>incident \d+) was (?:the )?(?P<system>[a-z0-9 ]+?)\.",
        text,
        re.IGNORECASE,
    )
    if match:
        incident = _canonical(gazetteer, match.group("incident"))
        system = _canonical(gazetteer, match.group("system"))
        if incident and system:
            edges.append(Edge(incident, "root_cause", system, chunk.doc_id, text))

    match = re.search(
        r"in (?:the )?(?P<system>[a-z0-9 ]+?) caused (?P<incident>incident \d+)\.",
        text,
        re.IGNORECASE,
    )
    if match:
        incident = _canonical(gazetteer, match.group("incident"))
        system = _canonical(gazetteer, match.group("system"))
        if incident and system:
            edges.append(Edge(incident, "root_cause", system, chunk.doc_id, text))

    return edges


def _canonical(gazetteer: Gazetteer, text: str) -> str | None:
    linked = gazetteer.link(text)
    return linked[0] if linked else None


def extract_attributes(
    chunk: Chunk, gazetteer: Gazetteer
) -> list[tuple[str, str, str]]:
    text = chunk.text
    mentions = gazetteer.find(text)
    attributes: list[tuple[str, str, str]] = []

    cue = " has a recovery point objective of "
    position = text.find(cue)
    if position >= 0:
        subject = _nearest_before(mentions, position)
        value = text[position + len(cue) :].strip().rstrip(".")
        if subject and value:
            attributes.append((subject.name, "rpo", value))

    cue = " requires "
    position = text.find(cue)
    if position >= 0:
        subject = _nearest_before(mentions, position)
        value = text[position + len(cue) :].strip().rstrip(".")
        if subject and value:
            attributes.append((subject.name, "requirement", value))

    match = re.match(r"(?P<subject>Incident \d+) was (?P<value>.+)\.$", text)
    if match:
        subject = _canonical(gazetteer, match.group("subject"))
        if subject:
            attributes.append((subject, "kind", match.group("value").strip()))

    return attributes


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------


class Graph:
    def __init__(self, gazetteer: Gazetteer) -> None:
        self.gazetteer = gazetteer
        self.edges: list[Edge] = []
        self.adj: dict[str, list[Edge]] = defaultdict(list)
        self.attributes: dict[str, dict[str, str]] = defaultdict(dict)
        self.nodes: set[str] = set()

    def add_edge(self, edge: Edge) -> bool:
        key = (edge.subject, edge.relation, edge.object)
        for existing in self.edges:
            if (existing.subject, existing.relation, existing.object) == key:
                return False
        self.edges.append(edge)
        self.adj[edge.subject].append(edge)
        self.adj[edge.object].append(edge)
        self.nodes.add(edge.subject)
        self.nodes.add(edge.object)
        return True

    def add_attribute(self, node: str, name: str, value: str) -> None:
        if name in self.attributes[node]:
            # Keep the first fact: "Incident 1042 was a latency regression"
            # should not be overwritten by "Incident 1042 was mitigated by".
            return
        self.attributes[node][name] = value
        self.nodes.add(node)

    def sort(self) -> None:
        self.edges.sort(key=lambda e: (e.subject, e.relation, e.object))
        for node in self.adj:
            self.adj[node].sort(key=lambda e: (e.relation, e.other(node)))

    def degree(self, node: str) -> int:
        return len(self.adj[node])

    def neighbours(self, node: str) -> list[str]:
        return [edge.other(node) for edge in self.adj[node]]

    def type_of(self, node: str) -> str:
        return self.gazetteer.type_of(node)


def build_graph(chunks: list[Chunk], gazetteer: Gazetteer) -> Graph:
    graph = Graph(gazetteer)
    for chunk in chunks:
        for edge in extract_triples(chunk, gazetteer):
            graph.add_edge(edge)
        for node, name, value in extract_attributes(chunk, gazetteer):
            graph.add_attribute(node, name, value)
    graph.sort()
    return graph


# ---------------------------------------------------------------------------
# BM25 baseline
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "a an the is are was were be been being of to in on for and or with by from "
    "as at it its this that these those what which who whom how when where why "
    "do does did must should can could we our you your they their".split()
)


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def content_terms(text: str) -> list[str]:
    return [term for term in tokenize(text) if term not in _STOP]


def stem(term: str) -> str:
    if term in ("retention", "retained"):
        return "retain"
    if term in ("requirement", "requirements"):
        return "require"
    if term == "approval":
        return "approve"
    if len(term) > 4 and term.endswith("ies"):
        return term[:-3] + "y"
    if len(term) > 5 and term.endswith("ing"):
        return term[:-3]
    if len(term) > 4 and term.endswith("ed"):
        return term[:-2]
    if len(term) > 3 and term.endswith("s") and not term.endswith("ss"):
        return term[:-1]
    return term


class BM25:
    def __init__(self, texts: list[str]) -> None:
        self.tokens = [tokenize(text) for text in texts]
        self.avgdl = sum(len(tokens) for tokens in self.tokens) / max(1, len(self.tokens))
        self.df: Counter[str] = Counter()
        for tokens in self.tokens:
            self.df.update(set(tokens))
        self.N = len(texts)

    def score(self, query: str, index: int) -> float:
        tf = Counter(self.tokens[index])
        dl = len(self.tokens[index])
        total = 0.0
        for term in tokenize(query):
            if term not in tf:
                continue
            idf = math.log(1 + (self.N - self.df[term] + 0.5) / (self.df[term] + 0.5))
            total += (
                idf
                * tf[term]
                * 2.5
                / (tf[term] + 1.5 * (0.25 + 0.75 * dl / self.avgdl))
            )
        return total

    def rank(self, query: str) -> list[int]:
        return sorted(range(self.N), key=lambda i: (-self.score(query, i), i))


def bm25_search(
    chunks: list[Chunk], query: EvalQuery, k: int = 3
) -> SearchResult:
    index = BM25([chunk.text for chunk in chunks])
    ranking = index.rank(query.query)[:k]
    hits = [chunks[position] for position in ranking]
    top1 = hits[0].text if hits else ""
    context = " ".join(hit.text for hit in hits)
    low_context = context.lower()
    return SearchResult(
        name=query.name,
        query=query.query,
        mode="bm25",
        action="answer",
        answer=top1,
        answer_ok=all(fact.lower() in top1.lower() for fact in query.required),
        answer_ok_k=all(fact.lower() in low_context for fact in query.required),
        required=query.required,
        context_tokens=len(context.split()),
        map_tokens=0,
        hops=0,
        facts=tuple(hit.text for hit in hits),
    )


# ---------------------------------------------------------------------------
# Query analysis
# ---------------------------------------------------------------------------

_CUE_TO_RELATION = (
    ("own", "owned_by"),
    ("led by", "led_by"),
    ("leader", "led_by"),
    ("leads", "led_by"),
    ("report", "reports_to"),
    ("depend", "depends_on"),
    ("store", "stores"),
    ("govern", "governed_by"),
    ("applies to", "applies_to"),
    ("apply to", "applies_to"),
    ("mitigat", "mitigated_by"),
    ("on call", "on_call_for"),
    ("root cause", "root_cause"),
    ("caused", "root_cause"),
    ("accountable", "owned_by"),
    ("handle", "handles"),
)


def relation_cues(query: str) -> set[str]:
    low = query.lower()
    return {relation for cue, relation in _CUE_TO_RELATION if cue in low}


def expected_type(query: str) -> str | None:
    low = query.lower()
    if low.startswith("who") or " who " in low:
        return "Person"
    if "which team" in low or "what team" in low:
        return "Team"
    if "which policy" in low or "what policy" in low:
        return "Policy"
    if "which service" in low:
        return "Service"
    if "which system" in low:
        return "System"
    if "recovery point objective" in low or " rpo" in low:
        return "Value"
    if "require" in low:
        return "Value"
    return None


def attribute_query(query: str) -> tuple[str, str | None] | None:
    low = query.lower()
    if "recovery point objective" in low or " rpo" in low:
        numbers = re.findall(r"\d+", low)
        return ("rpo", numbers[0] if numbers else None)
    if "require" in low:
        return ("requirement", None)
    if "what was incident" in low or "what kind" in low:
        return ("kind", None)
    return None


# ---------------------------------------------------------------------------
# Local search
# ---------------------------------------------------------------------------


def enumerate_paths(
    graph: Graph, start: str, max_hops: int = 3, limit: int = 2000
) -> list[Path]:
    results: list[Path] = []

    def walk(node: str, nodes: tuple[str, ...], edges: tuple[Edge, ...]) -> None:
        if edges:
            results.append(Path(nodes, edges))
            if len(results) >= limit:
                return
        if len(edges) >= max_hops:
            return
        for edge in graph.adj[node]:
            other = edge.other(node)
            if other in nodes:
                continue
            walk(other, nodes + (other,), edges + (edge,))
            if len(results) >= limit:
                return

    walk(start, (start,), ())
    return results


def path_score(
    graph: Graph,
    path: Path,
    query: str,
    expected: str | None,
    cues: set[str],
) -> float:
    terminal = path.nodes[-1]
    score = 0.0
    if expected and expected != "Value":
        if graph.type_of(terminal) == expected:
            score += 100.0
        else:
            score -= 40.0
    for edge in path.edges:
        if edge.relation in cues:
            score += 20.0
    path_relations = {edge.relation for edge in path.edges}
    if cues:
        extra = path_relations - cues
        score -= 30.0 * len(extra)
        if not extra:
            # Every relation on the path was asked for by the query.  This is
            # what keeps a three-hop detour through an unrelated policy from
            # beating the direct two-hop chain.
            score += 60.0
    query_terms = {stem(term) for term in content_terms(query)}
    for node in path.nodes:
        node_terms = {stem(term) for term in content_terms(node)}
        score += 4.0 * len(query_terms & node_terms)
    score -= 2.0 * len(path.edges)
    return score


def local_search(graph: Graph, query: EvalQuery, max_hops: int = 3) -> SearchResult:
    seeds = graph.gazetteer.link(query.query)
    expected = expected_type(query.query)
    cues = relation_cues(query.query)

    attribute = attribute_query(query.query)
    attribute_matches: list[tuple[str, str]] = []
    if attribute is not None:
        name, wanted = attribute
        for node, attributes in graph.attributes.items():
            if name not in attributes:
                continue
            value = attributes[name]
            if wanted is not None and not re.search(rf"\b{re.escape(wanted)}\b", value):
                continue
            attribute_matches.append((node, value))
        attribute_matches.sort()

    if attribute is not None and expected == "Value":
        # Prefer the entity the query names; otherwise take the first match.
        chosen: tuple[str, str] | None = None
        for node, value in attribute_matches:
            if node in seeds:
                chosen = (node, value)
                break
        if chosen is None and attribute_matches:
            chosen = attribute_matches[0]
        if chosen is not None:
            node, value = chosen
            name = attribute[0]
            fact = f"{node} {name} is {value}."
            return SearchResult(
                name=query.name,
                query=query.query,
                mode="local",
                action="attribute",
                answer=value,
                answer_ok=all(fact_ in value for fact_ in query.required),
                answer_ok_k=all(fact_ in value for fact_ in query.required),
                required=query.required,
                context_tokens=len(fact.split()),
                map_tokens=0,
                hops=0,
                seeds=(node,),
                facts=(fact,),
            )

    if attribute is not None and expected != "Value":
        # The attribute is a filter, not the answer: "which team owns the
        # system with a 4-hour RPO" starts at the system that has that RPO.
        for node, _ in attribute_matches:
            if node not in seeds:
                seeds.append(node)

    candidates: list[tuple[float, Path]] = []
    for seed in seeds:
        for path in enumerate_paths(graph, seed, max_hops=max_hops):
            candidates.append((path_score(graph, path, query.query, expected, cues), path))
    if not candidates:
        return SearchResult(
            name=query.name,
            query=query.query,
            mode="local",
            action="no_path",
            answer="",
            answer_ok=False,
            answer_ok_k=False,
            required=query.required,
            context_tokens=0,
            map_tokens=0,
            hops=0,
            seeds=tuple(seeds),
        )

    candidates.sort(
        key=lambda item: (-item[0], len(item[1].edges), item[1].nodes[-1])
    )
    best_score, best = candidates[0]
    facts = tuple(edge.render() for edge in best.edges)
    answer = best.nodes[-1]
    context = " ".join(facts)
    return SearchResult(
        name=query.name,
        query=query.query,
        mode="local",
        action="path",
        answer=answer,
        answer_ok=all(fact.lower() in answer.lower() for fact in query.required),
        answer_ok_k=all(fact.lower() in context.lower() for fact in query.required),
        required=query.required,
        context_tokens=len(context.split()),
        map_tokens=0,
        hops=len(best.edges),
        seeds=tuple(seeds),
        facts=facts,
        paths=(best,),
    )


# ---------------------------------------------------------------------------
# Communities and global search
# ---------------------------------------------------------------------------


def greedy_communities(graph: Graph) -> list[Community]:
    """Clauset-Newman-Moore greedy modularity, deterministic tie-break."""
    nodes = sorted(graph.nodes)
    community_of = {node: node for node in nodes}
    members: dict[str, set[str]] = {node: {node} for node in nodes}

    def edge_counts() -> tuple[dict[tuple[str, str], int], dict[str, int]]:
        between: dict[tuple[str, str], int] = defaultdict(int)
        degree: dict[str, int] = defaultdict(int)
        for edge in graph.edges:
            a = community_of[edge.subject]
            b = community_of[edge.object]
            degree[a] += 1
            degree[b] += 1
            if a == b:
                continue
            key = tuple(sorted((a, b)))
            between[key] += 1
        return between, degree

    m = len(graph.edges)
    if m == 0:
        return []

    while True:
        between, degree = edge_counts()
        best_gain = 0.0
        best_pair: tuple[str, str] | None = None
        for (a, b), count in sorted(between.items()):
            gain = count / m - (degree[a] * degree[b]) / (2 * m * m)
            if gain > best_gain + 1e-12:
                best_gain = gain
                best_pair = (a, b)
        if best_pair is None:
            break
        a, b = best_pair
        keep, drop = sorted((a, b))
        for node in members[drop]:
            community_of[node] = keep
        members[keep] |= members.pop(drop)

    grouped: dict[str, list[str]] = defaultdict(list)
    for node in nodes:
        grouped[community_of[node]].append(node)

    communities: list[Community] = []
    for index, key in enumerate(sorted(grouped)):
        member_list = tuple(sorted(grouped[key]))
        member_set = set(member_list)
        internal = tuple(
            edge
            for edge in graph.edges
            if edge.subject in member_set and edge.object in member_set
        )
        attribute_facts = tuple(
            f"{node} {name} is {value}."
            for node in member_list
            for name, value in sorted(graph.attributes.get(node, {}).items())
        )
        summary = summarise_community(index, member_list, internal, attribute_facts)
        communities.append(
            Community(index, member_list, internal, summary, attribute_facts)
        )
    return communities


def summarise_community(
    community_id: int,
    members: tuple[str, ...],
    edges: tuple[Edge, ...],
    attribute_facts: tuple[str, ...] = (),
) -> str:
    head = f"Community {community_id} covers {', '.join(members[:6])}."
    if len(members) > 6:
        head += f" It also includes {len(members) - 6} more entities."
    facts = " ".join(edge.render() for edge in edges[:8])
    text = f"{head} Key facts: {facts}"
    if attribute_facts:
        text += " Attributes: " + " ".join(attribute_facts[:3])
    return text


def global_search(
    graph: Graph, communities: list[Community], query: EvalQuery, budget: int = 100
) -> SearchResult:
    query_terms = {stem(term) for term in content_terms(query.query)}

    scored: list[tuple[float, Community]] = []
    for community in communities:
        summary_terms = {stem(term) for term in tokenize(community.summary)}
        score = len(query_terms & summary_terms)
        scored.append((score, community))
    scored.sort(key=lambda item: (-item[0], item[1].community_id))

    map_tokens = sum(community.tokens for community in communities)

    facts: list[tuple[float, str]] = []
    for score, community in scored:
        rendered = [edge.render() for edge in community.edges]
        rendered.extend(community.attribute_facts)
        for fact in rendered:
            edge_terms = {stem(term) for term in content_terms(fact)}
            overlap = len(query_terms & edge_terms)
            if overlap == 0:
                continue
            facts.append((overlap + score * 0.1, fact))
    facts.sort(key=lambda item: (-item[0], item[1]))

    picked: list[str] = []
    used = 0
    for _, fact in facts:
        cost = len(fact.split())
        if picked and used + cost > budget:
            continue
        picked.append(fact)
        used += cost
        if used >= budget:
            break

    answer = " ".join(picked)
    return SearchResult(
        name=query.name,
        query=query.query,
        mode="global",
        action="map_reduce",
        answer=answer,
        answer_ok=all(fact.lower() in answer.lower() for fact in query.required),
        answer_ok_k=all(fact.lower() in answer.lower() for fact in query.required),
        required=query.required,
        context_tokens=len(answer.split()),
        map_tokens=map_tokens,
        hops=0,
        facts=tuple(picked),
    )


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------


def hybrid_search(
    graph: Graph, communities: list[Community], query: EvalQuery
) -> SearchResult:
    if query.kind == "global":
        return global_search(graph, communities, query)
    return local_search(graph, query)


# ---------------------------------------------------------------------------
# Cost model
# ---------------------------------------------------------------------------

EXTRACT_COST_PER_SENTENCE = 0.0002
EXTRACT_MS_PER_SENTENCE = 60.0
SUMMARY_COST_PER_COMMUNITY = 0.0005
SUMMARY_MS_PER_COMMUNITY = 200.0
BM25_QUERY_COST = 0.00005
BM25_MS = 8.0
LOCAL_GEN_COST = 0.0003
LOCAL_GEN_MS = 150.0
GLOBAL_MAP_COST_PER_COMMUNITY = 0.0001
GLOBAL_MAP_MS_PER_COMMUNITY = 40.0
GLOBAL_REDUCE_COST = 0.0004
GLOBAL_REDUCE_MS = 180.0
GEN_COST_PER_1K = 0.002
GEN_MS_PER_TOKEN = 0.02


@dataclass
class Cost:
    ingest: float = 0.0
    ingest_ms: float = 0.0
    query: float = 0.0
    query_ms: float = 0.0

    @property
    def total(self) -> float:
        return self.ingest + self.query


def ingest_cost(sentences: int, communities: int) -> Cost:
    cost = Cost()
    cost.ingest = (
        sentences * EXTRACT_COST_PER_SENTENCE
        + communities * SUMMARY_COST_PER_COMMUNITY
    )
    cost.ingest_ms = (
        sentences * EXTRACT_MS_PER_SENTENCE
        + communities * SUMMARY_MS_PER_COMMUNITY
    )
    return cost


def query_cost(result: SearchResult, communities: int) -> Cost:
    cost = Cost()
    generation = result.context_tokens / 1000 * GEN_COST_PER_1K
    generation_ms = result.context_tokens * GEN_MS_PER_TOKEN
    if result.mode == "bm25":
        cost.query = BM25_QUERY_COST + generation
        cost.query_ms = BM25_MS + generation_ms
    elif result.mode == "local":
        cost.query = LOCAL_GEN_COST + generation
        cost.query_ms = LOCAL_GEN_MS + generation_ms
    else:
        cost.query = (
            communities * GLOBAL_MAP_COST_PER_COMMUNITY
            + GLOBAL_REDUCE_COST
            + generation
        )
        cost.query_ms = (
            communities * GLOBAL_MAP_MS_PER_COMMUNITY
            + GLOBAL_REDUCE_MS
            + generation_ms
        )
    return cost


# ---------------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------------


def build_queries() -> list[EvalQuery]:
    return [
        EvalQuery(
            "mh-audit-team",
            "Which team owns the system that stores audit logs?",
            ("Data Platform team",),
            "multi-hop",
        ),
        EvalQuery(
            "mh-ledger-lead",
            "Who leads the team that owns the Ledger database?",
            ("Sam Okafor",),
            "multi-hop",
        ),
        EvalQuery(
            "mh-payments-policy",
            "Which policy governs the service owned by the Payments team?",
            ("PCI policy",),
            "multi-hop",
        ),
        EvalQuery(
            "mh-rpo-team",
            "Which team owns the system with a 4-hour recovery point objective?",
            ("Data Platform team",),
            "multi-hop",
        ),
        EvalQuery(
            "mh-incident-team",
            "Which team owns the system that caused Incident 1042?",
            ("Data Platform team",),
            "multi-hop",
        ),
        EvalQuery(
            "mh-billing-lead",
            "Who leads the team that owns Billing Worker?",
            ("Dana Ruiz",),
            "multi-hop",
        ),
        EvalQuery(
            "mh-audit-policy-owner",
            "Which team owns the policy that applies to the Ledger database?",
            ("Compliance team",),
            "multi-hop",
        ),
        EvalQuery(
            "mh-report-chain",
            "Who does the leader of the Data Platform team report to?",
            ("Marcus Webb",),
            "multi-hop",
        ),
        EvalQuery(
            "mh-audit-trail",
            "Which team is accountable for the ledger that stores the audit trail?",
            ("Data Platform team",),
            "multi-hop",
        ),
        EvalQuery(
            "sh-rpo",
            "What is the recovery point objective of the Ledger database?",
            ("4 hours",),
            "single-hop",
        ),
        EvalQuery(
            "sh-pci",
            "What does the PCI policy require?",
            ("tokenization",),
            "single-hop",
        ),
        EvalQuery(
            "sh-oncall",
            "Who is on call for Payments API?",
            ("Dana Ruiz",),
            "single-hop",
        ),
        EvalQuery(
            "sh-replication",
            "Where is the Ledger database replicated?",
            ("EU region",),
            "single-hop",
        ),
        EvalQuery(
            "gl-risks",
            "What are the main operational risks across the incidents?",
            ("latency regression", "stale embedding"),
            "global",
        ),
        EvalQuery(
            "gl-ownership",
            "How is ownership distributed across the teams?",
            ("Payments team", "Discovery team"),
            "global",
        ),
        EvalQuery(
            "gl-policies",
            "Which policies govern customer data?",
            ("PCI policy", "Audit policy"),
            "global",
        ),
    ]


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _status(result: SearchResult) -> str:
    return "OK" if result.answer_ok else "MISS"


def run_lab() -> dict[str, object]:
    documents = build_corpus()
    chunks = build_chunks(documents)
    gazetteer = Gazetteer(build_entities())
    graph = build_graph(chunks, gazetteer)
    communities = greedy_communities(graph)
    queries = build_queries()

    baseline = [bm25_search(chunks, query) for query in queries]
    baseline6 = [bm25_search(chunks, query, k=6) for query in queries]
    local = [local_search(graph, query) for query in queries]
    glob = [global_search(graph, communities, query) for query in queries]
    hybrid = [hybrid_search(graph, communities, query) for query in queries]

    def correct(results: list[SearchResult]) -> int:
        return sum(1 for result in results if result.answer_ok)

    def correct_k(results: list[SearchResult]) -> int:
        return sum(1 for result in results if result.answer_ok_k)

    by_kind: dict[str, list[EvalQuery]] = defaultdict(list)
    for query in queries:
        by_kind[query.kind].append(query)

    def kind_correct(results: list[SearchResult], kind: str) -> tuple[int, int]:
        names = {query.name for query in by_kind[kind]}
        selected = [result for result in results if result.name in names]
        return sum(1 for result in selected if result.answer_ok), len(selected)

    base_tokens = sum(result.context_tokens for result in baseline)
    local_tokens = sum(result.context_tokens for result in local)
    global_tokens = sum(result.context_tokens for result in glob)
    hybrid_tokens = sum(result.context_tokens for result in hybrid)
    global_map_tokens = sum(
        result.map_tokens
        for result, query in zip(glob, queries)
        if query.kind == "global"
    )

    base_cost = sum(query_cost(result, len(communities)).query for result in baseline)
    hybrid_cost = sum(
        query_cost(result, len(communities)).query for result in hybrid
    )
    base_ms = sum(query_cost(result, len(communities)).query_ms for result in baseline)
    hybrid_ms = sum(
        query_cost(result, len(communities)).query_ms for result in hybrid
    )
    build = ingest_cost(len(chunks), len(communities))

    types = Counter(graph.type_of(node) for node in sorted(graph.nodes))
    degrees = [graph.degree(node) for node in sorted(graph.nodes)]
    covered = len({edge.sentence for edge in graph.edges})

    print("=" * 78)
    print("TOPIC 34g - GRAPH RAG LAB")
    print("=" * 78)
    print()

    print("1. Corpus and graph")
    print(f"   documents:  {len(documents)}")
    print(f"   sentences:  {len(chunks)}")
    print(f"   entities:   {len(graph.nodes)}")
    print(f"   edges:      {len(graph.edges)}")
    print(f"   coverage:   {covered}/{len(chunks)} sentences produced a triple")
    print(f"   avg degree: {sum(degrees) / len(degrees):.1f}")
    print(f"   max degree: {max(degrees)}")
    print(f"   types:      {dict(sorted(types.items()))}")
    print()

    print("2. Extracted triples (sample)")
    for edge in graph.edges[:12]:
        print(f"   ({edge.subject}, {edge.relation}, {edge.object})")
    print(f"   ... {len(graph.edges)} total")
    print()

    print("3. Communities")
    for community in communities:
        print(
            f"   community {community.community_id}: "
            f"{len(community.members)} entities, "
            f"{len(community.edges)} edges, {community.tokens} tokens"
        )
        print(f"      {community.summary[:150]}")
    print()

    print("4. BM25 baseline (top-1 answer)")
    for result in baseline:
        print(
            f"   {result.name:<20} {_status(result):<5} "
            f"tok={result.context_tokens:>4}  {result.answer[:60]}"
        )
    print(
        f"   correct top-1: {correct(baseline)}/{len(queries)}, "
        f"top-3 context: {correct_k(baseline)}/{len(queries)}, "
        f"top-6 context: {correct_k(baseline6)}/{len(queries)}"
    )
    print()

    print("5. Graph local search")
    for result, query in zip(local, queries):
        if query.kind == "global":
            continue
        print(
            f"   {result.name:<20} {_status(result):<5} hops={result.hops} "
            f"tok={result.context_tokens:>4}  {result.answer[:60]}"
        )
    print(
        f"   correct: {kind_correct(local, 'single-hop')[0] + kind_correct(local, 'multi-hop')[0]}"
        f"/{kind_correct(local, 'single-hop')[1] + kind_correct(local, 'multi-hop')[1]}"
    )
    print()

    print("6. Graph global search")
    for result, query in zip(glob, queries):
        if query.kind != "global":
            continue
        print(
            f"   {result.name:<20} {_status(result):<5} "
            f"map={result.map_tokens:>4} tok={result.context_tokens:>4}"
        )
        print(f"      {result.answer[:150]}")
    print(
        f"   correct: {kind_correct(glob, 'global')[0]}/{kind_correct(glob, 'global')[1]}"
    )
    print()

    print("7. Hybrid router (local for local, global for global)")
    for result in hybrid:
        print(
            f"   {result.name:<20} {result.mode:<6} {_status(result):<5} "
            f"tok={result.context_tokens:>4}"
        )
    print(f"   correct: {correct(hybrid)}/{len(queries)}")
    print()

    print("8. By query kind")
    print(
        "   kind        bm25-top1  bm25-top3  graph-local  graph-global  hybrid"
    )
    for kind in ("single-hop", "multi-hop", "global"):
        total = len(by_kind[kind])
        base_ok = kind_correct(baseline, kind)[0]
        base_k_ok = sum(
            1
            for result in baseline
            if result.name in {query.name for query in by_kind[kind]}
            and result.answer_ok_k
        )
        local_ok = kind_correct(local, kind)[0]
        glob_ok = kind_correct(glob, kind)[0]
        hybrid_ok = kind_correct(hybrid, kind)[0]
        print(
            f"   {kind:<11} {base_ok:>6}/{total}  {base_k_ok:>6}/{total}  "
            f"{local_ok:>9}/{total}  {glob_ok:>10}/{total}  {hybrid_ok:>6}/{total}"
        )
    print(
        "   note: graph-global is run on every kind as an ablation; it answers"
    )
    print(
        "   local questions too, but it reads every community summary each time."
    )
    print()

    print("9. Multi-hop traces")
    for name in ("mh-audit-team", "mh-report-chain", "mh-audit-trail"):
        result = next(item for item in local if item.name == name)
        print(f"   [{name}] seeds={result.seeds} hops={result.hops}")
        for fact in result.facts:
            print(f"      {fact}")
        print(f"      -> {result.answer}")
    print()

    print("10. Cost and latency")
    print(
        f"   ingest:  ${build.ingest:.4f} one-time, {build.ingest_ms:.0f} ms "
        f"({len(chunks)} sentences, {len(communities)} communities)"
    )
    print(
        f"   bm25:    ${base_cost:.4f} for {len(queries)} queries, "
        f"{base_tokens / len(queries):.1f} tokens/query, "
        f"{base_ms / len(queries):.0f} ms/query"
    )
    print(
        f"   hybrid:  ${hybrid_cost:.4f} for {len(queries)} queries, "
        f"{hybrid_tokens / len(queries):.1f} tokens/query, "
        f"{hybrid_ms / len(queries):.0f} ms/query"
    )
    print(
        f"   global map reads {global_map_tokens} summary tokens for "
        f"{kind_correct(glob, 'global')[1]} global queries"
    )
    for volume in (100, 1000, 10000):
        amortised = build.ingest / volume
        print(
            f"   amortised at {volume:>6} queries: ${amortised:.6f}/query "
            f"ingest + ${hybrid_cost / len(queries):.6f}/query answer"
        )
    print()

    print("11. Ablations")
    local_queries = [query for query in queries if query.kind != "global"]
    global_queries = [query for query in queries if query.kind == "global"]
    one_hop = [
        local_search(graph, query, max_hops=1) for query in local_queries
    ]
    local_on_global = [local_search(graph, query) for query in global_queries]
    print(
        f"   local 1-hop:      "
        f"{sum(1 for result in one_hop if result.answer_ok)}/{len(local_queries)} "
        f"local queries (multi-hop chains need depth 2+)"
    )
    print(
        f"   local on global:  "
        f"{sum(1 for result in local_on_global if result.answer_ok)}"
        f"/{len(global_queries)} (global questions have no entity seed)"
    )
    print(
        f"   bm25 top-6:       {correct_k(baseline6)}/{len(queries)} "
        f"(more recall, more context, still no synthesis)"
    )
    print()

    print("12. When graphs win and lose")
    print("   win:  multi-hop chains, ownership and hierarchy, alias-heavy")
    print("         paraphrases, global synthesis over communities")
    print("   lose: single-fact lookup (BM25 is already right and cheaper),")
    print("         tiny corpora (build cost dominates), fast-changing data")
    print("         (the graph needs re-extraction), extraction errors")
    print("         (a missing edge breaks the chain silently)")
    print()
    print("=" * 78)

    return {
        "documents": documents,
        "chunks": chunks,
        "graph": graph,
        "communities": communities,
        "queries": queries,
        "baseline": baseline,
        "local": local,
        "global": glob,
        "hybrid": hybrid,
        "base_correct": correct(baseline),
        "base_correct_k": correct_k(baseline),
        "base_correct_k6": correct_k(baseline6),
        "local_correct": sum(
            1
            for result, query in zip(local, queries)
            if query.kind != "global" and result.answer_ok
        ),
        "global_correct": kind_correct(glob, "global")[0],
        "hybrid_correct": correct(hybrid),
        "base_tokens": base_tokens,
        "hybrid_tokens": hybrid_tokens,
        "global_map_tokens": global_map_tokens,
        "base_cost": base_cost,
        "hybrid_cost": hybrid_cost,
        "base_ms": base_ms,
        "hybrid_ms": hybrid_ms,
        "ingest": build,
        "node_count": len(graph.nodes),
        "edge_count": len(graph.edges),
        "community_count": len(communities),
    }


def main() -> None:
    run_lab()


if __name__ == "__main__":
    main()
