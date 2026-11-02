"""Topic 30 - hybrid search: BM25 + dense retrieval + rank fusion.

This module is a complete, offline hybrid-search laboratory:

- ``BM25Index``       - a real Okapi BM25 implementation over a tiny corpus;
- ``DenseSearcher``   - a deterministic stand-in for a provider embedding
                        model, exposing the exact failure mode this topic is
                        about: opaque identifiers collapse into a generic
                        "identifier" feature;
- ``reciprocal_rank_fusion`` - RRF, the scale-free rank fusion used by
                        ParadeDB/pgvector and Elasticsearch;
- ``weighted_score_fusion`` - the calibrated alternative (convex combination),
                        with min-max normalisation shown explicitly;
- ``HybridSearcher``  - one object that exposes every retriever and can
                        explain a query's ranks.

No network, no model download, no Postgres required. The exact hit-rate
numbers are properties of this fixture and this stand-in encoder; they are
not claims about OpenAI, Cohere, or any production embedding model.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+(?:[-./][A-Za-z0-9_]+)*")
# A "code-like" token is anything carrying a digit: ERR_42P01, INV-2026-0042,
# 429, 0.8, p99, SHA256. Note that this test runs on lowercased tokens, so an
# uppercase-acronym test would never fire; digits are the durable signal.
_CODE_RE = re.compile(r"\d")
_IDENTIFIER_PART_RE = re.compile(r"[a-z_]+|\d+(?:\.\d+)?")

STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "if", "then", "of", "to", "in",
        "on", "at", "by", "for", "with", "from", "as", "is", "are", "was",
        "were", "be", "been", "being", "do", "does", "did", "have", "has",
        "had", "i", "you", "it", "we", "they", "he", "she", "my", "our",
        "your", "their", "this", "that", "these", "those", "what", "which",
        "who", "how", "many", "much", "can", "could", "should", "would",
        "will", "not", "no", "there", "here", "when", "where", "why",
    }
)


def tokenize(text: str) -> list[str]:
    return [match.group(0).lower() for match in _TOKEN_RE.finditer(text)]


def content_terms(text: str) -> list[str]:
    return [token for token in tokenize(text) if token not in STOPWORDS]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError("vectors must have the same dimension")
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


@dataclass(frozen=True)
class Doc:
    doc_id: str
    title: str
    text: str
    tags: tuple[str, ...] = ()

    @property
    def searchable(self) -> str:
        return f"{self.title}\n{self.text}"


@dataclass(frozen=True)
class SearchHit:
    doc_id: str
    score: float
    rank: int
    retriever: str


@dataclass(frozen=True)
class FusedHit:
    doc_id: str
    score: float
    ranks: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # frozen dataclass + dict is fine; we never mutate the dict after
        # construction. Keeping it explicit makes the rank provenance clear.
        if not self.ranks:
            raise ValueError("a fused hit must carry at least one contributing rank")


# ---------------------------------------------------------------------------
# BM25
# ---------------------------------------------------------------------------


class BM25Index:
    """Okapi BM25 with the usual k1/b parameters.

    ``idf = ln(1 + (N - df + 0.5) / (df + 0.5))`` is the always-positive
    variant. The score is the sum over query terms of:

        idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))

    The three signals the ParadeDB article names are all present: term
    frequency (with saturation), inverse document frequency (global rarity),
    and document-length normalisation.
    """

    def __init__(self, docs: Sequence[Doc], k1: float = 1.5, b: float = 0.75) -> None:
        if k1 < 0 or not 0.0 <= b <= 1.0:
            raise ValueError("k1 must be >= 0 and b must be in [0, 1]")
        self.docs = list(docs)
        self.k1 = k1
        self.b = b
        self.term_counts: list[dict[str, int]] = []
        self.lengths: list[int] = []
        self.df: dict[str, int] = {}
        for doc in self.docs:
            terms = content_terms(doc.searchable)
            counts: dict[str, int] = {}
            for term in terms:
                counts[term] = counts.get(term, 0) + 1
            self.term_counts.append(counts)
            self.lengths.append(len(terms))
            for term in counts:
                self.df[term] = self.df.get(term, 0) + 1
        self.avgdl = sum(self.lengths) / len(self.lengths) if self.lengths else 0.0
        self.idf = {
            term: math.log(1.0 + (len(self.docs) - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in self.df.items()
        }

    def score(self, query: str, doc_index: int) -> float:
        terms = content_terms(query)
        if not terms or not self.docs or self.avgdl == 0.0:
            return 0.0
        counts = self.term_counts[doc_index]
        length = self.lengths[doc_index]
        total = 0.0
        for term in terms:
            frequency = counts.get(term, 0)
            if frequency == 0:
                continue
            denominator = frequency + self.k1 * (1.0 - self.b + self.b * length / self.avgdl)
            total += self.idf.get(term, 0.0) * frequency * (self.k1 + 1.0) / denominator
        return total

    def search(self, query: str, limit: int = 5) -> list[SearchHit]:
        if limit <= 0:
            raise ValueError("limit must be positive")
        scored = [
            (doc, self.score(query, index))
            for index, doc in enumerate(self.docs)
        ]
        scored.sort(key=lambda item: (-item[1], item[0].doc_id))
        hits = [
            SearchHit(doc.doc_id, score, rank, "bm25")
            for rank, (doc, score) in enumerate(scored, start=1)
            if score > 0.0
        ]
        return hits[:limit]


# ---------------------------------------------------------------------------
# Dense stand-in
# ---------------------------------------------------------------------------

CONCEPTS: dict[str, str] = {
    # Money and billing
    "refund": "money_return", "refunds": "money_return",
    "reimburse": "money_return", "reimbursement": "money_return",
    "credit": "money_return", "credits": "money_return",
    "invoice": "billing", "invoices": "billing", "billing": "billing",
    "charge": "billing", "charges": "billing", "fee": "billing",
    "fees": "billing", "vat": "billing", "tax": "billing",
    "payment": "billing", "payments": "billing", "renewal": "billing",
    # Memory, size, and vector indexes
    "memory": "memory", "ram": "memory", "storage": "memory",
    "less": "scarce", "tight": "scarce", "little": "scarce",
    "limited": "scarce", "scarce": "scarce", "small": "scarce", "low": "scarce",
    "more": "abundant", "large": "abundant", "plenty": "abundant",
    "generous": "abundant", "high": "abundant",
    "vector": "vector", "vectors": "vector",
    "embedding": "vector", "embeddings": "vector",
    "index": "index", "indices": "index",
    "hnsw": "graph_index", "graph": "graph_index",
    "multilayer": "graph_index", "incremental": "graph_index",
    "ivfflat": "cluster_index", "cluster": "cluster_index",
    "clusters": "cluster_index", "kmeans": "cluster_index",
    "probes": "cluster_index", "lists": "cluster_index",
    "halfvec": "vector_type", "dimension": "vector_type",
    "dimensions": "vector_type", "quantization": "vector_type",
    # Errors and exact codes
    "error": "error", "errors": "error", "err": "error",
    "code": "error", "codes": "error", "sqlstate": "error",
    # Throttling, retries, failure, resilience
    "throttle": "throttle", "throttled": "throttle", "throttling": "throttle",
    "pause": "throttle", "paused": "throttle", "slowdown": "throttle",
    "hold": "throttle",
    "retry": "retry", "retries": "retry", "retried": "retry",
    "backoff": "retry", "jitter": "retry", "wait": "retry", "again": "retry",
    "fail": "failure", "failed": "failure", "failing": "failure",
    "failure": "failure", "failures": "failure", "broken": "failure",
    "collapse": "failure", "collapsing": "failure", "crash": "failure",
    "crashed": "failure",
    "breaker": "circuit", "circuit": "circuit", "shield": "circuit",
    "shields": "circuit", "protect": "circuit", "protects": "circuit",
    "protection": "circuit", "hammered": "circuit", "hammering": "circuit",
    "isolate": "circuit", "isolated": "circuit",
    "dependency": "dependency", "dependencies": "dependency",
    "downstream": "dependency", "provider": "dependency", "upstream": "dependency",
    # Auth and provisioning
    "sso": "auth", "saml": "auth", "okta": "auth", "login": "auth",
    "signin": "auth", "authentication": "auth", "authenticate": "auth",
    "mfa": "auth",
    "scim": "provisioning", "provisioning": "provisioning",
    "provision": "provisioning", "sync": "provisioning", "synced": "provisioning",
    # Operations
    "latency": "performance", "p99": "performance",
    "performance": "performance", "speed": "performance", "fast": "performance",
    "slo": "reliability", "budget": "reliability", "burn": "reliability",
    "reliability": "reliability", "objective": "reliability",
    "availability": "reliability",
    "encryption": "security", "encrypted": "security", "encrypt": "security",
    "tls": "security", "aes": "security", "kms": "security",
    "security": "security", "certificate": "security",
    # Events, pagination, writes
    "webhook": "events", "webhooks": "events", "event": "events",
    "events": "events", "callback": "events", "callbacks": "events",
    "replay": "events", "replayed": "events",
    "signature": "events", "signed": "events",
    "cursor": "pagination", "pagination": "pagination", "page": "pagination",
    "pages": "pagination", "traverse": "pagination", "walk": "pagination",
    "collection": "pagination",
    "write": "write", "writes": "write", "submission": "write",
    "submit": "write", "request": "write", "requests": "write",
    "payload": "write",
    "duplicate": "duplicate", "duplicates": "duplicate", "two": "duplicate",
    "twice": "duplicate", "second": "duplicate", "entries": "duplicate",
    "entry": "duplicate",
    "idempotency": "idempotent", "idempotent": "idempotent", "safe": "idempotent",
    "safely": "idempotent", "repeat": "idempotent", "repeated": "idempotent",
    "stale": "stale", "old": "stale", "older": "stale", "outdated": "stale",
    "expired": "stale", "expires": "stale", "expiration": "stale",
    "omitted": "omitted", "skip": "omitted", "skipping": "omitted",
    "deleted": "omitted", "purge": "omitted",
    "record": "records", "records": "records", "rows": "records",
    # Generic helpers used by the paraphrase queries
    "option": "choice", "approach": "choice", "mechanism": "choice",
    "method": "choice", "strategy": "choice",
    "test": "evaluate", "benchmark": "evaluate", "try": "evaluate",
    "compare": "evaluate", "measure": "evaluate",
    "customer": "customer", "customers": "customer", "client": "customer",
    "clients": "customer", "consumer": "customer", "consumers": "customer",
    "user": "customer", "users": "customer",
    "token": "token", "tokens": "token", "bearer": "token",
    "credential": "token", "credentials": "token",
    "rate": "rate", "limits": "rate", "limit": "rate",
    "incident": "incident", "postmortem": "incident", "oncall": "incident",
    "bridge": "incident", "pages": "incident",
    "account": "account", "workspace": "account",
    "support": "support", "ticket": "support", "tickets": "support",
    "configure": "configure", "config": "configure",
    "configuration": "configure", "setup": "configure",
}


class DenseEncoder:
    """A small semantic stand-in with an explicit vocabulary blind spot.

    It is *not* a neural embedding model. It maps known domain terms to concept
    dimensions, keeps ordinary words as hashed features, and deliberately
    collapses opaque identifier tokens (``ERR_42P01``, ``INV-2026-0042``,
    ``PG-15.4``) to one ``<identifier>`` feature. That last decision models the
    real failure mode: dense models can be fuzzy about exact codes, versions,
    SKUs, and names. BM25 is the complement.
    """

    def __init__(self, dimensions: int = 256) -> None:
        if dimensions <= 0:
            raise ValueError("dimensions must be positive")
        self.dimensions = dimensions
        self.calls = 0

    @staticmethod
    def _stable_int(value: str) -> int:
        return int.from_bytes(hashlib.sha256(value.encode("utf-8")).digest()[:8], "big")

    def _features(self, text: str) -> list[str]:
        terms = content_terms(text)
        features: list[str] = []
        for term in terms:
            concept = CONCEPTS.get(term)
            if concept:
                features.append("c:" + concept)
            elif _CODE_RE.search(term):
                features.append("c:<identifier>")
                # Keep an error-code-ish prefix as a weak signal, but not the
                # exact digits. This is the "PostgreSQL 15.4 vs 14.2" problem.
                for part in _IDENTIFIER_PART_RE.findall(term):
                    if part.isalpha() and part in CONCEPTS:
                        features.append("c:" + CONCEPTS[part])
            else:
                features.append("w:" + term)
        for left, right in zip(terms, terms[1:]):
            phrase = f"{left}_{right}"
            if phrase in CONCEPTS:
                features.append("c:" + CONCEPTS[phrase])
            else:
                features.append("b:" + phrase)
        return features

    def embed(self, text: str) -> list[float]:
        self.calls += 1
        vector = [0.0] * self.dimensions
        for feature in self._features(text):
            index = self._stable_int("f:" + feature) % self.dimensions
            sign = 1.0 if self._stable_int("s:" + feature) % 2 == 0 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector] if norm else vector


class DenseSearcher:
    def __init__(self, docs: Sequence[Doc], encoder: DenseEncoder | None = None) -> None:
        self.docs = list(docs)
        self.encoder = encoder or DenseEncoder()
        self.vectors = [self.encoder.embed(doc.searchable) for doc in self.docs]

    def search(self, query: str, limit: int = 5) -> list[SearchHit]:
        if limit <= 0:
            raise ValueError("limit must be positive")
        query_vector = self.encoder.embed(query)
        scored = [
            (doc, cosine(query_vector, vector))
            for doc, vector in zip(self.docs, self.vectors)
        ]
        scored.sort(key=lambda item: (-item[1], item[0].doc_id))
        hits = [
            SearchHit(doc.doc_id, score, rank, "dense")
            for rank, (doc, score) in enumerate(scored, start=1)
            if score > 0.0
        ]
        return hits[:limit]


# ---------------------------------------------------------------------------
# Fusion
# ---------------------------------------------------------------------------


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]],
    k: int = 60,
    weights: Sequence[float] | None = None,
    limit: int | None = None,
) -> list[FusedHit]:
    """Fuse ranked ID lists with RRF.

    ``score(d) = sum_i weight_i / (k + rank_i(d))``

    RRF only uses ranks, so no score normalisation is required. ``k`` damps
    the advantage of being first: with k=60, rank 1 contributes 1/61 and rank
    10 contributes 1/70, which keeps a single retriever from dominating too
    aggressively.
    """
    if k < 0:
        raise ValueError("k must be >= 0")
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("weights must match the number of rankings")
    if any(weight < 0 for weight in weights):
        raise ValueError("weights must be non-negative")
    scores: dict[str, float] = {}
    provenance: dict[str, dict[str, int]] = {}
    for list_index, (ranking, weight) in enumerate(zip(rankings, weights)):
        seen: set[str] = set()
        for rank, doc_id in enumerate(ranking, start=1):
            if doc_id in seen:
                continue
            seen.add(doc_id)
            scores[doc_id] = scores.get(doc_id, 0.0) + weight / (k + rank)
            provenance.setdefault(doc_id, {})[f"list_{list_index}"] = rank
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    if limit is not None:
        ordered = ordered[:limit]
    return [
        FusedHit(doc_id=doc_id, score=score, ranks=provenance[doc_id])
        for doc_id, score in ordered
    ]


def minmax_normalise(hits: Sequence[SearchHit]) -> dict[str, float]:
    """Min-max normalise scores inside one retriever's candidate window.

    This is the fragile part of convex combination: the normalisation depends
    on the candidate set, so a different LIMIT changes every score. RRF avoids
    this entirely.
    """
    if not hits:
        return {}
    values = [hit.score for hit in hits]
    low, high = min(values), max(values)
    if math.isclose(high, low):
        return {hit.doc_id: 1.0 for hit in hits}
    return {hit.doc_id: (hit.score - low) / (high - low) for hit in hits}


def weighted_score_fusion(
    hit_lists: Sequence[Sequence[SearchHit]],
    weights: Sequence[float],
    limit: int | None = None,
) -> list[tuple[str, float]]:
    """Convex combination after per-list min-max normalisation.

    Use this only when you can calibrate weights on labelled queries. Unlike
    RRF it uses score magnitude, which can help when the score scale is
    meaningful, but it is sensitive to outliers and candidate-window size.
    """
    if len(hit_lists) != len(weights):
        raise ValueError("one weight per hit list is required")
    if any(weight < 0 for weight in weights):
        raise ValueError("weights must be non-negative")
    scores: dict[str, float] = {}
    for hits, weight in zip(hit_lists, weights):
        for doc_id, value in minmax_normalise(hits).items():
            scores[doc_id] = scores.get(doc_id, 0.0) + weight * value
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return ordered[:limit] if limit is not None else ordered


# ---------------------------------------------------------------------------
# Query typing and the combined searcher
# ---------------------------------------------------------------------------


def query_type(query: str) -> str:
    """Classify the *surface form* of a query, not its topic.

    The heuristic is deliberately simple and explainable: an exact phrase,
    a token containing a digit (``ERR_42P01``, ``429``, ``0.8``, ``p99``),
    a short keyword bag, or natural language. This is the routing signal that
    decides whether lexical matching is likely to carry the query.
    """
    stripped = query.strip()
    if stripped.startswith('"') and stripped.endswith('"'):
        return "exact_phrase"
    if re.search(r"[A-Za-z_]+[-_/]?\d|\b\d+(?:\.\d+)?\b|\b[A-Z]{2,}\b", stripped):
        return "identifier"
    if len(content_terms(query)) <= 3:
        return "keyword"
    return "natural_language"


def recommend_retriever(kind: str) -> str:
    # An identifier query is where pure dense retrieval most often loses: the
    # exact token is the answer and embeddings blur it. Natural language is
    # where lexical matching most often loses. Everything else can use fusion.
    if kind in {"identifier", "exact_phrase", "keyword"}:
        return "bm25"
    return "hybrid-rrf"


@dataclass
class HybridSearcher:
    docs: Sequence[Doc]
    rrf_k: int = 60
    candidate_k: int = 8

    def __post_init__(self) -> None:
        self.bm25 = BM25Index(self.docs)
        self.dense = DenseSearcher(self.docs)

    def search(
        self,
        query: str,
        retriever: str = "hybrid",
        limit: int = 5,
        weights: tuple[float, float] = (1.0, 1.0),
    ) -> list[SearchHit]:
        if retriever == "bm25":
            return self.bm25.search(query, limit)
        if retriever == "dense":
            return self.dense.search(query, limit)
        if retriever == "routed":
            # Route on the query's surface form, then dispatch explicitly.
            # This is a *policy*, not a learned model: it is the cheapest
            # defence against the two named blind spots.
            chosen = recommend_retriever(query_type(query))
            if chosen == "bm25":
                return self.bm25.search(query, limit)
            retriever = "hybrid-rrf"
        if retriever == "hybrid":
            retriever = "hybrid-rrf"
        if retriever == "hybrid-rrf":
            lexical = self.bm25.search(query, self.candidate_k)
            semantic = self.dense.search(query, self.candidate_k)
            fused = reciprocal_rank_fusion(
                [[hit.doc_id for hit in lexical], [hit.doc_id for hit in semantic]],
                k=self.rrf_k,
                weights=list(weights),
                limit=limit,
            )
            return [SearchHit(hit.doc_id, hit.score, rank, "hybrid-rrf") for rank, hit in enumerate(fused, start=1)]
        if retriever == "hybrid-score":
            lexical = self.bm25.search(query, self.candidate_k)
            semantic = self.dense.search(query, self.candidate_k)
            fused = weighted_score_fusion([lexical, semantic], list(weights), limit=limit)
            return [SearchHit(doc_id, score, rank, "hybrid-score") for rank, (doc_id, score) in enumerate(fused, start=1)]
        raise ValueError(f"unknown retriever {retriever!r}")

    def explain(self, query: str, limit: int = 5) -> dict:
        lexical = self.bm25.search(query, limit)
        semantic = self.dense.search(query, limit)
        hybrid = self.search(query, "hybrid-rrf", limit)
        return {
            "query": query,
            "query_type": query_type(query),
            "recommended": recommend_retriever(query_type(query)),
            "bm25": [(hit.doc_id, round(hit.score, 4)) for hit in lexical],
            "dense": [(hit.doc_id, round(hit.score, 4)) for hit in semantic],
            "hybrid": [(hit.doc_id, round(hit.score, 4)) for hit in hybrid],
        }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvalQuery:
    query_id: str
    text: str
    expected_doc: str
    kind: str
    family: str = "identifier"


@dataclass
class EvalResult:
    retriever: str
    hit_rate: float
    mrr: float
    per_query: list[tuple[str, int | None, str, str]]

    def row(self) -> str:
        return f"{self.retriever:<14} hit@5={self.hit_rate:.3f}  MRR={self.mrr:.3f}"

    def by_family(self) -> dict[str, tuple[float, float]]:
        """Return family -> (hit_rate, MRR).

        Aggregate MRR hides the whole point of hybrid search: one retriever
        can be perfect on identifiers and useless on paraphrases. Reporting
        the two families separately is the measurement that makes the choice
        defensible.
        """
        grouped: dict[str, list[tuple[int | None, str]]] = {}
        for _query_id, rank, _kind, family in self.per_query:
            grouped.setdefault(family, []).append((rank, family))
        out: dict[str, tuple[float, float]] = {}
        for family, rows in grouped.items():
            hits = sum(1 for rank, _ in rows if rank is not None)
            rr = sum(1.0 / rank for rank, _ in rows if rank is not None)
            out[family] = (hits / len(rows), rr / len(rows))
        return out


def evaluate(searcher: HybridSearcher, queries: Sequence[EvalQuery], retriever: str, k: int = 5) -> EvalResult:
    hits = 0
    rr = 0.0
    per_query: list[tuple[str, int | None, str, str]] = []
    for query in queries:
        results = searcher.search(query.text, retriever=retriever, limit=k)
        rank = next((hit.rank for hit in results if hit.doc_id == query.expected_doc), None)
        if rank is not None:
            hits += 1
            rr += 1.0 / rank
        per_query.append((query.query_id, rank, query.kind, query.family))
    return EvalResult(retriever, hits / len(queries), rr / len(queries), per_query)


# ---------------------------------------------------------------------------
# Corpus and query set
# ---------------------------------------------------------------------------

SAMPLE_DOCS: tuple[Doc, ...] = (
    Doc(
        "pgvector-hnsw",
        "pgvector HNSW index",
        "HNSW builds a multilayer graph. It has no training step and supports incremental inserts. "
        "The runtime knob is hnsw.ef_search. The index is fast but memory-hungry; a large vector "
        "workload may need more RAM than IVFFlat. pgvector 0.8 supports halfvec, which halves "
        "storage for high-dimensional vectors.",
        ("pgvector", "index", "hnsw"),
    ),
    Doc(
        "pgvector-ivfflat",
        "pgvector IVFFlat index",
        "IVFFlat clusters vectors with k-means and probes only the nearest lists. Build it after "
        "the table has data, set lists to roughly rows/1000, and start probes at sqrt(lists). "
        "It uses less memory than HNSW and is cheap to rebuild, but default probes can silently "
        "reduce recall. This is the option to test when memory is tight.",
        ("pgvector", "index", "ivfflat"),
    ),
    Doc(
        "postgres-errors",
        "PostgreSQL error codes",
        "SQLSTATE ERR_42P01 means relation does not exist. It usually means a missing table, a "
        "search_path problem, or a migration that did not run. ERR_429 is an application-level "
        "rate limit, not a PostgreSQL SQLSTATE. Use pg_stat_statements to find slow queries.",
        ("postgres", "errors", "sqlstate"),
    ),
    Doc(
        "billing",
        "Invoice INV-2026-0042",
        "Invoice INV-2026-0042 covers the March platform fee and the annual support renewal. "
        "VAT is calculated from the billing address. A credit note is issued if a refund changes "
        "the taxable amount. The invoice number format is INV-YYYY-NNNN.",
        ("billing", "invoice"),
    ),
    Doc(
        "sso",
        "SAML SSO with Okta",
        "Configure SAML SSO in Okta by creating an enterprise application, exchanging metadata, "
        "and mapping the email and groups claims. SCIM provisioning keeps users in sync. Rotate "
        "the signing certificate before it expires and keep a break-glass admin account.",
        ("auth", "sso", "okta"),
    ),
    Doc(
        "security",
        "Security baseline",
        "Data at rest uses AES-256 encryption. Data in transit uses TLS 1.3. Keys rotate every "
        "90 days in the managed KMS. SOC 2 Type II evidence is collected continuously. Access "
        "reviews run quarterly and privileged access requires hardware MFA.",
        ("security", "encryption"),
    ),
    Doc(
        "sre",
        "SLO and error budget",
        "The checkout SLO is 99.9 percent availability measured over 30 days. The error budget "
        "is the allowed failure time. A burn-rate alert pages the on-call engineer when the "
        "budget is being consumed too quickly. p99 latency has its own objective.",
        ("sre", "slo"),
    ),
    Doc(
        "rate-limits",
        "Rate limits and Retry-After",
        "HTTP 429 means the client is being throttled. The response may include Retry-After in "
        "seconds or as an HTTP-date. Clients should wait, then retry with exponential backoff "
        "and jitter. A token bucket enforces the limit per API token. Cap retries and honour "
        "the server's wait time.",
        ("api", "rate-limit"),
    ),
    Doc(
        "webhooks",
        "Webhook delivery",
        "Webhook requests are signed with HMAC-SHA256. Consumers should reject events older than "
        "five minutes to reduce replay risk. Delivery retries six times over 24 hours. Endpoints "
        "must be idempotent because the same event can arrive more than once.",
        ("api", "webhooks"),
    ),
    Doc(
        "idempotency",
        "Idempotency keys",
        "Write requests accept an Idempotency-Key header. Reuse the same key with the same body "
        "to get the original response instead of creating a duplicate record. Generate the key "
        "before the first attempt, not inside the retry loop. Keys expire after 24 hours.",
        ("api", "idempotency"),
    ),
    Doc(
        "resilience",
        "Circuit breaker",
        "A circuit breaker stops calls to a failing dependency after a threshold of failures. "
        "It opens for a cooldown, then allows one half-open trial. This protects the caller "
        "from being hammered by timeouts and gives the dependency room to recover.",
        ("reliability", "circuit-breaker"),
    ),
    Doc(
        "pagination",
        "Cursor pagination",
        "List endpoints use an opaque next_cursor. Clients must not construct or parse the cursor. "
        "Page size defaults to 50 and is capped at 200. A cursor expires after 24 hours. Deleted "
        "records are omitted from later pages.",
        ("api", "pagination"),
    ),
    # --- Distractors -------------------------------------------------------
    # These are plausible documents that share vocabulary with several queries.
    # They are what make top-5 a real competition instead of a one-document
    # lookup, and they punish naive "the query word appears somewhere" ranking.
    Doc(
        "api-overview",
        "API gateway overview",
        "Every API request passes through authentication, rate limiting, and audit logging. "
        "A request must carry a bearer token. The gateway records the latency of each call and "
        "forwards it to the observability pipeline. Client libraries handle pagination "
        "automatically.",
        ("api", "overview"),
    ),
    Doc(
        "data-retention",
        "Data retention policy",
        "Records are retained for 30 days in hot storage and seven years in cold storage. "
        "Deleting a record is a soft delete; a background job purges it later. Customers can "
        "request an export of their data. Storage cost is reviewed every quarter.",
        ("policy", "retention"),
    ),
    Doc(
        "support-onboarding",
        "Customer onboarding",
        "New customers open a support ticket during onboarding. A support engineer configures "
        "the workspace, verifies the billing address, and enables SSO. Tickets are answered "
        "within one business day. Customers can request a call from the account team.",
        ("support", "onboarding"),
    ),
    Doc(
        "incident-response",
        "Incident response",
        "When a dependency fails, the incident commander opens a bridge and pages the on-call "
        "engineer. The team checks dashboards, rolls back the change, and writes a postmortem. "
        "A failing service is isolated with a feature flag until the dependency recovers. "
        "Timeouts and retries are reviewed after every incident.",
        ("reliability", "incident"),
    ),
)

SAMPLE_QUERIES: tuple[EvalQuery, ...] = (
    # Identifier family: the exact token is the answer. BM25 should dominate.
    EvalQuery("i-err", "ERR_42P01", "postgres-errors", "identifier", "identifier"),
    EvalQuery("i-invoice", "INV-2026-0042", "billing", "identifier", "identifier"),
    EvalQuery("i-429", "429", "rate-limits", "identifier", "identifier"),
    EvalQuery("i-hmac", "HMAC-SHA256", "webhooks", "identifier", "identifier"),
    EvalQuery("i-halfvec", "pgvector 0.8 halfvec", "pgvector-hnsw", "identifier", "identifier"),
    EvalQuery("i-sso", "SAML Okta SCIM", "sso", "identifier", "identifier"),
    # Paraphrase family: the query shares little or no vocabulary with the
    # answer. Dense retrieval should dominate; BM25 should struggle.
    EvalQuery(
        "p-memory",
        "Which index approach suits a machine with little working storage?",
        "pgvector-ivfflat",
        "natural_language",
        "paraphrase",
    ),
    EvalQuery(
        "p-pause",
        "What should clients do when a service tells them to pause?",
        "rate-limits",
        "natural_language",
        "paraphrase",
    ),
    EvalQuery(
        "p-repeat",
        "How can a repeated write request avoid creating two entries?",
        "idempotency",
        "natural_language",
        "paraphrase",
    ),
    EvalQuery(
        "p-shield",
        "What mechanism shields a caller when a dependency keeps collapsing?",
        "resilience",
        "natural_language",
        "paraphrase",
    ),
    EvalQuery(
        "p-replay",
        "How can I stop an outdated callback from being reused?",
        "webhooks",
        "natural_language",
        "paraphrase",
    ),
    EvalQuery(
        "p-walk",
        "How should a consumer traverse a long collection without skipping rows?",
        "pagination",
        "natural_language",
        "paraphrase",
    ),
)


def demo() -> None:
    searcher = HybridSearcher(SAMPLE_DOCS)
    retrievers = ("bm25", "dense", "hybrid-rrf", "hybrid-score", "routed")
    results = {name: evaluate(searcher, SAMPLE_QUERIES, name) for name in retrievers}

    print("Topic 30 - hybrid search on a shared corpus")
    print(f"documents={len(SAMPLE_DOCS)} queries={len(SAMPLE_QUERIES)} "
          f"(6 identifier, 6 paraphrase)")
    print()
    print("overall (top-5):")
    for name in retrievers:
        print("  " + results[name].row())
    print()
    print("by query family (this is the table that justifies fusion):")
    print(f"  {'retriever':<14} {'identifier hit':>15} {'identifier MRR':>15} "
          f"{'paraphrase hit':>15} {'paraphrase MRR':>15}")
    for name in retrievers:
        families = results[name].by_family()
        ident = families.get("identifier", (0.0, 0.0))
        para = families.get("paraphrase", (0.0, 0.0))
        print(f"  {name:<14} {ident[0]:>15.3f} {ident[1]:>15.3f} "
              f"{para[0]:>15.3f} {para[1]:>15.3f}")
    print()
    print("per-query rank (lower is better; '-' = not in top 5):")
    print(f"  {'query':<12} {'family':<11} {'bm25':>5} {'dense':>6} {'rrf':>5} {'score':>6}")
    for query in SAMPLE_QUERIES:
        cells = []
        for name in ("bm25", "dense", "hybrid-rrf", "hybrid-score"):
            rank = next(
                (rank for qid, rank, _kind, _family in results[name].per_query if qid == query.query_id),
                None,
            )
            cells.append(f"{str(rank) if rank is not None else '-':>5}")
        print(f"  {query.query_id:<12} {query.family:<11} " + " ".join(cells))
    print()
    print("why hybrid: the two blind spots, with evidence")
    for query_id in ("i-429", "p-pause", "p-memory"):
        query = next(item for item in SAMPLE_QUERIES if item.query_id == query_id)
        print()
        print(f"  query {query.query_id}: {query.text}")
        for key, value in searcher.explain(query.text, limit=3).items():
            print(f"    {key}: {value}")
    print()
    print("query routing (a policy, not a model):")
    for kind in ("identifier", "exact_phrase", "keyword", "natural_language"):
        print(f"  {kind:<18} -> {recommend_retriever(kind)}")


if __name__ == "__main__":
    demo()
