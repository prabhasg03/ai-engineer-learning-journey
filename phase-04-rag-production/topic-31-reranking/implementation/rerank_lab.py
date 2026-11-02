"""Topic 31 - reranking: retrieve wide, rerank narrow, and do the latency math.

The module has four parts:

1. ``BiEncoderIndex`` - a deterministic stand-in for the first stage. It
   encodes the query and each document *independently* into one vector and
   compares them with cosine. That is exactly why it is cheap and exactly why
   it cannot model interactions: it never sees the query and the document
   together, so negation, word order, and the difference between ``ERR_42P01``
   and ``ERR_42P02`` are invisible to it.

2. ``CrossEncoder`` - a hand-written joint scorer. It reads the pair and
   computes interaction features: IDF-weighted coverage, the longest contiguous
   phrase, the tightest window containing the query terms, exact code/number
   matches, and negation scope. A real cross-encoder learns these interactions
   with attention; this one makes the mechanics inspectable and testable.

3. ``evaluate_funnel`` - retrieve ``first_stage_k`` candidates, rerank them,
   keep ``final_k``. Reports NDCG@k with graded relevance, MRR, hit-rate, and
   candidate recall. Candidate recall is the ceiling: reranking cannot recover
   a document the first stage never returned.

4. ``LatencyModel`` / ``Deployment`` - the cost of the funnel. Cross-encoder
   work is linear in candidates * pair tokens, while a bi-encoder query is one
   encode plus an ANN lookup. The model makes the trade-off explicit instead of
   hand-waving "reranking is fast".

Everything is offline and deterministic. The measured numbers are properties
of this fixture and these stand-ins, not claims about Cohere or Mixedbread.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping, Sequence

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+(?:[-./][A-Za-z0-9_]+)*")
_CODE_RE = re.compile(r"\d")

STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "if", "then", "of", "to", "in",
        "on", "at", "by", "for", "with", "from", "as", "is", "are", "was",
        "were", "be", "been", "being", "do", "does", "did", "have", "has",
        "had", "i", "you", "it", "we", "they", "he", "she", "my", "our",
        "your", "their", "this", "that", "these", "those", "what", "which",
        "who", "how", "many", "much", "can", "could", "should", "would",
        "will", "not", "no", "there", "here", "when", "where", "why", "does",
        "doesn", "isn", "aren", "don", "during", "before", "after", "all",
        "any", "each", "more", "most", "other", "some", "such", "than", "too",
        "very", "just", "also", "into", "over", "under", "again", "once",
    }
)

NEGATION_CUES = frozenset(
    {"not", "no", "never", "without", "exclude", "excludes", "excluding", "none"}
)
AFFIRMATION_CUES = frozenset(
    {
        "include", "includes", "included", "including", "support", "supports",
        "supported", "available", "part", "allow", "allows", "enabled",
    }
)
NEGATED_VERBS = frozenset(
    {"include", "includes", "have", "has", "support", "supports", "allow", "allows", "work", "works"}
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


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    title: str
    text: str
    tags: tuple[str, ...] = ()

    @property
    def searchable(self) -> str:
        return f"{self.title}\n{self.text}"


@dataclass(frozen=True)
class Query:
    query_id: str
    text: str
    relevance: Mapping[str, int]
    family: str = "lookup"

    @property
    def answer_ids(self) -> set[str]:
        return {doc_id for doc_id, grade in self.relevance.items() if grade >= 2}


@dataclass(frozen=True)
class SearchHit:
    doc_id: str
    score: float
    rank: int
    stage: str


@dataclass
class FunnelResult:
    query_id: str
    candidate_ids: list[str]
    ranked_ids: list[str]
    candidate_recall: bool
    ndcg: float
    mrr: float
    hit: bool


@dataclass
class EvalResult:
    method: str
    ndcg_at_k: float
    mrr: float
    hit_rate: float
    candidate_recall: float
    per_query: list[FunnelResult]

    def row(self) -> str:
        return (
            f"{self.method:<18} NDCG@5={self.ndcg_at_k:.3f}  MRR={self.mrr:.3f}  "
            f"hit@5={self.hit_rate:.3f}  candidate-recall={self.candidate_recall:.3f}"
        )


# ---------------------------------------------------------------------------
# 1. First stage: independent bi-encoder
# ---------------------------------------------------------------------------

CONCEPTS: dict[str, str] = {
    # plans and billing
    "plan": "plan", "plans": "plan", "pricing": "plan", "tier": "plan",
    "price": "plan", "cost": "plan", "subscription": "plan",
    "invoice": "billing", "invoices": "billing", "billing": "billing",
    "charge": "billing", "charges": "billing", "payment": "billing",
    "refund": "billing", "credit": "billing", "fee": "billing",
    # auth
    "sso": "auth", "saml": "auth", "okta": "auth", "login": "auth",
    "authentication": "auth", "scim": "provisioning", "provisioning": "provisioning",
    "certificate": "certificate", "cert": "certificate",
    "rotate": "rotate", "rotation": "rotate", "expires": "expire", "expire": "expire",
    # data
    "audit": "audit", "log": "log", "logs": "log",
    "backup": "backup", "backups": "backup", "recovery": "recovery",
    "export": "export", "s3": "export", "bucket": "export",
    "data": "data", "customer": "customer", "customers": "customer",
    "encryption": "security", "encrypt": "security", "encrypted": "security",
    "aes": "security", "tls": "security", "kms": "security", "mfa": "security",
    # infrastructure
    "region": "region", "eu": "eu", "frankfurt": "eu", "us": "us", "virginia": "us",
    "deploy": "deploy", "deployment": "deploy", "drain": "drain", "draining": "drain",
    "request": "request", "requests": "request",
    "sandbox": "sandbox", "isolated": "isolated", "isolation": "isolated",
    "production": "production",
    # support and SLO
    "sla": "sla", "uptime": "sla", "support": "support", "enterprise": "enterprise",
    "incident": "incident", "severity": "incident",
    # retrieval and API mechanics
    "vector": "vector", "vectors": "vector", "embedding": "vector",
    "index": "index", "indices": "index",
    "memory": "memory", "ram": "memory",
    "less": "scarce", "lower": "scarce", "small": "scarce",
    "hnsw": "graph_index", "ivfflat": "cluster_index", "cluster": "cluster_index",
    "pagination": "pagination", "cursor": "pagination", "page": "pagination",
    "pages": "pagination", "page_size": "pagination",
    "webhook": "events", "webhooks": "events", "event": "events",
    "retry": "retry", "retries": "retry", "backoff": "retry",
    "rate": "rate", "throttle": "rate", "throttled": "rate", "429": "rate",
    "idempotency": "idempotent", "idempotent": "idempotent", "duplicate": "idempotent",
    "error": "error", "sqlstate": "error", "relation": "error", "table": "error",
}


class BiEncoder:
    """Signed feature hashing over concepts and words.

    It sees one text at a time. There is no attention from query tokens to
    document tokens, so it cannot represent "not", word order, or an exact
    character sequence. That is the bi-encoder contract.
    """

    def __init__(self, dimensions: int = 512) -> None:
        if dimensions <= 0:
            raise ValueError("dimensions must be positive")
        self.dimensions = dimensions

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
                # Exact codes collapse into one anonymous feature.
                features.append("c:<code>")
            else:
                features.append("w:" + term)
        features += [f"b:{a}_{b}" for a, b in zip(terms, terms[1:])]
        return features

    def encode(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for feature in self._features(text):
            index = self._stable_int("f:" + feature) % self.dimensions
            sign = 1.0 if self._stable_int("s:" + feature) % 2 == 0 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector] if norm else vector


class BiEncoderIndex:
    def __init__(self, chunks: Sequence[Chunk], encoder: BiEncoder | None = None) -> None:
        self.chunks = list(chunks)
        self.encoder = encoder or BiEncoder()
        self.vectors = [self.encoder.encode(chunk.searchable) for chunk in self.chunks]

    def search(self, query: str, limit: int = 10) -> list[SearchHit]:
        if limit <= 0:
            raise ValueError("limit must be positive")
        query_vector = self.encoder.encode(query)
        scored = [
            (chunk, cosine(query_vector, vector))
            for chunk, vector in zip(self.chunks, self.vectors)
        ]
        scored.sort(key=lambda item: (-item[1], item[0].chunk_id))
        return [
            SearchHit(chunk.chunk_id, score, rank, "bi-encoder")
            for rank, (chunk, score) in enumerate(scored[:limit], start=1)
            if score > 0.0
        ]


# ---------------------------------------------------------------------------
# 2. Second stage: joint cross-encoder
# ---------------------------------------------------------------------------


def _longest_run(query_terms: Sequence[str], doc_terms: Sequence[str]) -> int:
    best = 0
    for i in range(len(query_terms)):
        for j in range(len(doc_terms)):
            length = 0
            while (
                i + length < len(query_terms)
                and j + length < len(doc_terms)
                and query_terms[i + length] == doc_terms[j + length]
            ):
                length += 1
            best = max(best, length)
    return best


def _tightest_window(query_terms: Sequence[str], doc_terms: Sequence[str]) -> tuple[int, int]:
    """Return (span, covered) for the tightest doc window covering query terms."""
    wanted = list(dict.fromkeys(query_terms))
    if not wanted or not doc_terms:
        return 0, 0
    wanted_set = set(wanted)
    best_span: int | None = None
    for start in range(len(doc_terms)):
        seen: set[str] = set()
        for end in range(start, len(doc_terms)):
            if doc_terms[end] in wanted_set:
                seen.add(doc_terms[end])
            if len(seen) == len(wanted_set):
                span = end - start + 1
                if best_span is None or span < best_span:
                    best_span = span
                break
    if best_span is None:
        covered = len(wanted_set & set(doc_terms))
        return len(doc_terms), covered
    return best_span, len(wanted_set)


def _negated_terms(query: str) -> set[str]:
    tokens = tokenize(query)
    negated: set[str] = set()
    for index, token in enumerate(tokens):
        if token in NEGATION_CUES:
            for following in tokens[index + 1 : index + 5]:
                if (
                    following not in STOPWORDS
                    and following not in NEGATION_CUES
                    and following not in NEGATED_VERBS
                ):
                    negated.add(following)
    return negated


def _negation_signal(query: str, doc_terms: Sequence[str]) -> float:
    """+1 when the document denies the negated property, -1 when it affirms it.

    This is a hand-written approximation of the interaction a cross-encoder
    learns. The point is the *shape*: the feature only exists because the pair
    is read together.
    """
    negated = _negated_terms(query)
    if not negated:
        return 0.0
    total = 0.0
    for term in negated:
        positions = [index for index, token in enumerate(doc_terms) if token == term]
        if not positions:
            continue
        local = 0.0
        for position in positions:
            window = doc_terms[max(0, position - 3) : position + 6]
            if any(token in NEGATION_CUES for token in window):
                local += 1.0
            elif any(token in AFFIRMATION_CUES for token in window):
                local -= 1.0
        total += local / len(positions)
    return total / len(negated)


class CrossEncoder:
    """A joint query-document scorer with inspectable features.

    ``weights`` lets you ablate a feature: set ``exact`` or ``negation`` to
    zero and watch the metric move. A real cross-encoder replaces these weights
    with learned attention; the feature names are still the right diagnostic
    vocabulary.
    """

    DEFAULT_WEIGHTS: Mapping[str, float] = {
        "coverage": 2.2,
        "phrase": 1.6,
        "proximity": 1.1,
        "exact": 2.8,
        "negation": 1.8,
        "title": 0.9,
        "density": 0.2,
    }

    def __init__(
        self,
        chunks: Sequence[Chunk],
        weights: Mapping[str, float] | None = None,
        midpoint: float = 2.6,
    ) -> None:
        self.chunks = list(chunks)
        self.weights = dict(self.DEFAULT_WEIGHTS)
        if weights:
            unknown = set(weights) - set(self.weights)
            if unknown:
                raise ValueError(f"unknown feature weights: {sorted(unknown)}")
            self.weights.update(weights)
        self.midpoint = midpoint
        self.df: dict[str, int] = {}
        self.doc_terms: dict[str, list[str]] = {}
        self.doc_lengths: list[int] = []
        for chunk in self.chunks:
            terms = content_terms(chunk.searchable)
            self.doc_terms[chunk.chunk_id] = terms
            self.doc_lengths.append(len(terms))
            for term in set(terms):
                self.df[term] = self.df.get(term, 0) + 1
        self.avgdl = sum(self.doc_lengths) / len(self.doc_lengths) if self.doc_lengths else 0.0
        # Smoothed IDF: a query term absent from the corpus still gets a finite
        # weight, but it cannot contribute coverage because it is not present.
        self.idf = {
            term: math.log(1.0 + (len(self.chunks) + 1.0) / (frequency + 0.5))
            for term, frequency in self.df.items()
        }

    def _idf(self, term: str) -> float:
        return self.idf.get(term, math.log(1.0 + (len(self.chunks) + 1.0) / 0.5))

    def features(self, query: str, chunk: Chunk) -> dict[str, float]:
        query_terms = content_terms(query)
        doc_terms = self.doc_terms[chunk.chunk_id]
        doc_set = set(doc_terms)
        title_terms = set(content_terms(chunk.title))

        denominator = sum(self._idf(term) for term in dict.fromkeys(query_terms)) or 1.0
        covered = sum(
            self._idf(term)
            for term in dict.fromkeys(query_terms)
            if term in doc_set
        )
        coverage = covered / denominator

        run = _longest_run(query_terms, doc_terms)
        phrase = run / len(query_terms) if query_terms else 0.0

        span, window_covered = _tightest_window(query_terms, doc_terms)
        if query_terms and window_covered:
            slack = max(0, span - len(query_terms))
            proximity = (window_covered / len(query_terms)) / (1.0 + slack)
        else:
            proximity = 0.0

        query_codes = {term for term in tokenize(query) if _CODE_RE.search(term)}
        if query_codes:
            doc_codes = {term for term in doc_terms if _CODE_RE.search(term)}
            matches = len(query_codes & doc_codes)
            exact = (matches - 0.5 * (len(query_codes) - matches)) / len(query_codes)
        else:
            exact = 0.0

        negation = _negation_signal(query, tokenize(chunk.searchable))
        title = len(set(query_terms) & title_terms) / len(set(query_terms)) if query_terms else 0.0
        density = coverage / math.sqrt(len(doc_terms) + 1) if doc_terms else 0.0

        return {
            "coverage": coverage,
            "phrase": phrase,
            "proximity": proximity,
            "exact": exact,
            "negation": negation,
            "title": title,
            "density": density,
        }

    def raw_score(self, query: str, chunk: Chunk) -> float:
        features = self.features(query, chunk)
        return sum(self.weights[name] * value for name, value in features.items())

    def score(self, query: str, chunk: Chunk) -> float:
        raw = self.raw_score(query, chunk)
        # Squash to (0, 1) so the output resembles a hosted relevance score.
        return 1.0 / (1.0 + math.exp(-(raw - self.midpoint)))

    def rerank(self, query: str, chunks: Sequence[Chunk], limit: int = 5) -> list[SearchHit]:
        if limit <= 0:
            raise ValueError("limit must be positive")
        scored = [(chunk, self.score(query, chunk)) for chunk in chunks]
        scored.sort(key=lambda item: (-item[1], item[0].chunk_id))
        return [
            SearchHit(chunk.chunk_id, score, rank, "cross-encoder")
            for rank, (chunk, score) in enumerate(scored[:limit], start=1)
        ]


# ---------------------------------------------------------------------------
# 3. The funnel and its metrics
# ---------------------------------------------------------------------------


def retrieve_then_rerank(
    index: BiEncoderIndex,
    reranker: CrossEncoder,
    query: str,
    first_stage_k: int = 12,
    final_k: int = 5,
) -> list[SearchHit]:
    if first_stage_k <= 0 or final_k <= 0:
        raise ValueError("first_stage_k and final_k must be positive")
    candidates = index.search(query, first_stage_k)
    by_id = {chunk.chunk_id: chunk for chunk in index.chunks}
    chunks = [by_id[hit.doc_id] for hit in candidates]
    return reranker.rerank(query, chunks, final_k)


def dcg(grades: Sequence[int]) -> float:
    return sum((2**grade - 1) / math.log2(index + 2) for index, grade in enumerate(grades))


def ndcg_at_k(ranked_ids: Sequence[str], relevance: Mapping[str, int], k: int = 5) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    actual = [relevance.get(doc_id, 0) for doc_id in ranked_ids[:k]]
    ideal = sorted(relevance.values(), reverse=True)[:k]
    ideal_score = dcg(ideal)
    return dcg(actual) / ideal_score if ideal_score else 0.0


def first_answer_rank(ranked_ids: Sequence[str], relevance: Mapping[str, int]) -> int | None:
    for rank, doc_id in enumerate(ranked_ids, start=1):
        if relevance.get(doc_id, 0) >= 2:
            return rank
    return None


def recall_of_answers(candidate_ids: Sequence[str], relevance: Mapping[str, int]) -> bool:
    return any(relevance.get(doc_id, 0) >= 2 for doc_id in candidate_ids)


def evaluate_funnel(
    index: BiEncoderIndex,
    reranker: CrossEncoder,
    queries: Sequence[Query],
    first_stage_k: int = 12,
    final_k: int = 5,
) -> EvalResult:
    rows: list[FunnelResult] = []
    for query in queries:
        candidates = index.search(query.text, first_stage_k)
        candidate_ids = [hit.doc_id for hit in candidates]
        by_id = {chunk.chunk_id: chunk for chunk in index.chunks}
        reranked = reranker.rerank(
            query.text,
            [by_id[doc_id] for doc_id in candidate_ids],
            final_k,
        )
        ranked_ids = [hit.doc_id for hit in reranked]
        rank = first_answer_rank(ranked_ids, query.relevance)
        rows.append(
            FunnelResult(
                query_id=query.query_id,
                candidate_ids=candidate_ids,
                ranked_ids=ranked_ids,
                candidate_recall=recall_of_answers(candidate_ids, query.relevance),
                ndcg=ndcg_at_k(ranked_ids, query.relevance, final_k),
                mrr=1.0 / rank if rank else 0.0,
                hit=rank is not None,
            )
        )
    count = len(rows) or 1
    return EvalResult(
        method=f"funnel k={first_stage_k}",
        ndcg_at_k=sum(row.ndcg for row in rows) / count,
        mrr=sum(row.mrr for row in rows) / count,
        hit_rate=sum(1 for row in rows if row.hit) / count,
        candidate_recall=sum(1 for row in rows if row.candidate_recall) / count,
        per_query=rows,
    )


def evaluate_bi_encoder(
    index: BiEncoderIndex,
    queries: Sequence[Query],
    k: int = 5,
) -> EvalResult:
    rows: list[FunnelResult] = []
    for query in queries:
        hits = index.search(query.text, k)
        ranked_ids = [hit.doc_id for hit in hits]
        rank = first_answer_rank(ranked_ids, query.relevance)
        rows.append(
            FunnelResult(
                query_id=query.query_id,
                candidate_ids=ranked_ids,
                ranked_ids=ranked_ids,
                candidate_recall=recall_of_answers(ranked_ids, query.relevance),
                ndcg=ndcg_at_k(ranked_ids, query.relevance, k),
                mrr=1.0 / rank if rank else 0.0,
                hit=rank is not None,
            )
        )
    count = len(rows) or 1
    return EvalResult(
        method="bi-encoder only",
        ndcg_at_k=sum(row.ndcg for row in rows) / count,
        mrr=sum(row.mrr for row in rows) / count,
        hit_rate=sum(1 for row in rows if row.hit) / count,
        candidate_recall=sum(1 for row in rows if row.candidate_recall) / count,
        per_query=rows,
    )


def evaluate_full_rerank(
    index: BiEncoderIndex,
    reranker: CrossEncoder,
    queries: Sequence[Query],
    final_k: int = 5,
) -> EvalResult:
    """Rerank every document. This is the reranker's quality ceiling.

    It is *not* a deployable strategy: it costs one cross-encoder pass per
    document, not per candidate. It is useful as an ablation because it removes
    first-stage recall from the measurement.
    """
    rows: list[FunnelResult] = []
    for query in queries:
        hits = reranker.rerank(query.text, index.chunks, final_k)
        ranked_ids = [hit.doc_id for hit in hits]
        rank = first_answer_rank(ranked_ids, query.relevance)
        rows.append(
            FunnelResult(
                query_id=query.query_id,
                candidate_ids=[chunk.chunk_id for chunk in index.chunks],
                ranked_ids=ranked_ids,
                candidate_recall=True,
                ndcg=ndcg_at_k(ranked_ids, query.relevance, final_k),
                mrr=1.0 / rank if rank else 0.0,
                hit=rank is not None,
            )
        )
    count = len(rows) or 1
    return EvalResult(
        method="full rerank",
        ndcg_at_k=sum(row.ndcg for row in rows) / count,
        mrr=sum(row.mrr for row in rows) / count,
        hit_rate=sum(1 for row in rows if row.hit) / count,
        candidate_recall=1.0,
        per_query=rows,
    )


def evaluate_oracle(queries: Sequence[Query], k: int = 5) -> EvalResult:
    """Sort by the gold label. The unreachable upper bound."""
    rows: list[FunnelResult] = []
    for query in queries:
        ranked = sorted(
            query.relevance,
            key=lambda doc_id: (-query.relevance[doc_id], doc_id),
        )[:k]
        rows.append(
            FunnelResult(
                query_id=query.query_id,
                candidate_ids=ranked,
                ranked_ids=ranked,
                candidate_recall=True,
                ndcg=ndcg_at_k(ranked, query.relevance, k),
                mrr=1.0 / 1 if query.relevance[ranked[0]] >= 2 else 0.0,
                hit=query.relevance[ranked[0]] >= 2,
            )
        )
    count = len(rows) or 1
    return EvalResult(
        method="oracle",
        ndcg_at_k=sum(row.ndcg for row in rows) / count,
        mrr=sum(row.mrr for row in rows) / count,
        hit_rate=sum(1 for row in rows if row.hit) / count,
        candidate_recall=1.0,
        per_query=rows,
    )


def sweep_candidate_k(
    index: BiEncoderIndex,
    reranker: CrossEncoder,
    queries: Sequence[Query],
    candidate_ks: Sequence[int] = (1, 3, 5, 8, 12, 21),
    final_k: int = 5,
) -> list[tuple[int, float, float, float]]:
    """Return (candidate_k, candidate_recall, NDCG@final_k, mean candidates)."""
    rows: list[tuple[int, float, float, float]] = []
    for candidate_k in candidate_ks:
        result = evaluate_funnel(index, reranker, queries, candidate_k, final_k)
        rows.append(
            (
                candidate_k,
                result.candidate_recall,
                result.ndcg_at_k,
                sum(len(row.candidate_ids) for row in result.per_query) / len(queries),
            )
        )
    return rows


# ---------------------------------------------------------------------------
# 4. Latency and deployment economics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LatencyModel:
    """A deliberately simple additive model.

    The cross-encoder term is linear in ``candidates`` because every candidate
    is a separate (query, document) forward pass. Real systems batch those
    passes, so ``rerank_ms_per_candidate`` should be a measured amortised
    number from *your* batch size and hardware, not a constant copied from a
    benchmark.

    Anchor for the default: Mixedbread reports 0.67 s per query for
    mxbai-rerank-base-v2 on NFCorpus with an A100. If that run reranks the
    full NFCorpus candidate set (~3.6k documents), it is about 0.18 ms per
    pair. This is an illustrative anchor, not a guarantee for 12 candidates.
    """

    query_encode_ms: float = 1.5
    ann_search_ms: float = 6.0
    fetch_ms: float = 1.0
    rerank_fixed_ms: float = 4.0
    rerank_ms_per_candidate: float = 0.18
    network_ms: float = 0.0

    def bi_encoder_ms(self) -> float:
        return self.query_encode_ms + self.ann_search_ms + self.fetch_ms + self.network_ms

    def funnel_ms(self, candidates: int) -> float:
        if candidates < 0:
            raise ValueError("candidates must be non-negative")
        return (
            self.bi_encoder_ms()
            + self.rerank_fixed_ms
            + candidates * self.rerank_ms_per_candidate
        )

    def table(self, candidate_ks: Sequence[int]) -> list[tuple[int, float, float]]:
        base = self.bi_encoder_ms()
        return [(k, base, self.funnel_ms(k)) for k in candidate_ks]


@dataclass(frozen=True)
class Deployment:
    name: str
    fixed_monthly_usd: float
    per_1k_queries_usd: float
    added_latency_ms: float
    data_leaves_boundary: bool

    def monthly_cost(self, queries: int) -> float:
        if queries < 0:
            raise ValueError("queries must be non-negative")
        return self.fixed_monthly_usd + (queries / 1000.0) * self.per_1k_queries_usd


def break_even_queries(first: Deployment, second: Deployment) -> float | None:
    """Monthly query volume where the two deployments cost the same."""
    fixed_delta = first.fixed_monthly_usd - second.fixed_monthly_usd
    variable_delta = second.per_1k_queries_usd - first.per_1k_queries_usd
    if math.isclose(variable_delta, 0.0):
        return None
    volume = fixed_delta / variable_delta * 1000.0
    return volume if volume >= 0 else None


def rerank_decision(
    ndcg_before: float,
    ndcg_after: float,
    added_latency_ms: float,
    latency_budget_ms: float,
    monthly_queries: int,
    cost_per_1k_usd: float,
    candidate_recall: float = 1.0,
    minimum_gain: float = 0.02,
) -> dict:
    """The decision rule, written down so it can be argued with.

    Reranking earns its place when the first stage already recalls the answer,
    the quality gain clears a threshold you set in advance, and the added
    latency fits the budget. Otherwise the money is better spent on retrieval,
    chunking, or query rewriting.
    """
    gain = ndcg_after - ndcg_before
    monthly_cost = monthly_queries / 1000.0 * cost_per_1k_usd
    if candidate_recall < 1.0:
        verdict = "fix first-stage recall first"
    elif gain < minimum_gain:
        verdict = "gain too small to justify the cost"
    elif added_latency_ms > latency_budget_ms:
        verdict = "over latency budget; shrink candidate_k or use a smaller model"
    else:
        verdict = "rerank"
    return {
        "ndcg_gain": round(gain, 4),
        "candidate_recall": candidate_recall,
        "added_latency_ms": added_latency_ms,
        "within_budget": added_latency_ms <= latency_budget_ms,
        "monthly_cost_usd": round(monthly_cost, 2),
        "verdict": verdict,
    }


# ---------------------------------------------------------------------------
# 5. Hosted reranker adapters (payloads only; no network in tests)
# ---------------------------------------------------------------------------


def cohere_rerank_request(
    query: str,
    documents: Sequence[str],
    model: str = "rerank-v5.0-pro",
    top_n: int | None = None,
) -> dict:
    payload = {"model": model, "query": query, "documents": list(documents)}
    if top_n is not None:
        if top_n <= 0:
            raise ValueError("top_n must be positive")
        payload["top_n"] = top_n
    return payload


def parse_cohere_rerank_response(response: Mapping) -> list[tuple[int, float]]:
    rows = [
        (int(item["index"]), float(item["relevance_score"]))
        for item in response.get("results", [])
    ]
    return sorted(rows, key=lambda row: (-row[1], row[0]))


def mixedbread_rerank_request(
    query: str,
    documents: Sequence[str],
    model: str = "mixedbread-ai/mxbai-rerank-base-v2",
    top_n: int | None = None,
) -> dict:
    """Build a Mixedbread rerank request.

    The API returns scores for every input, so ``top_n`` is applied client-side
    by ``HostedReranker`` rather than sent in the payload.
    """
    return {"model": model, "query": query, "input": list(documents)}


def parse_mixedbread_rerank_response(response: Mapping) -> list[tuple[int, float]]:
    rows = response.get("data") or response.get("results") or []
    parsed = []
    for item in rows:
        score = item.get("score", item.get("relevance_score"))
        if score is None:
            raise ValueError(f"rerank item has no score: {item!r}")
        parsed.append((int(item["index"]), float(score)))
    return sorted(parsed, key=lambda row: (-row[1], row[0]))


@dataclass
class HostedReranker:
    """A tiny transport seam around a hosted rerank API.

    ``transport`` receives the JSON payload and returns the decoded JSON. Tests
    inject a fake; production injects an HTTP client with auth, retries, and a
    timeout. Keeping payload construction and parsing pure means the contract
    can be tested without a key or a network.
    """

    build_request: Callable[..., dict]
    parse_response: Callable[[Mapping], list[tuple[int, float]]]
    transport: Callable[[Mapping], Mapping]
    model: str
    top_n: int | None = None

    def rerank(self, query: str, documents: Sequence[str]) -> list[tuple[int, float, str]]:
        payload = self.build_request(query, documents, model=self.model, top_n=self.top_n)
        response = self.transport(payload)
        parsed = self.parse_response(response)
        # Guard against a provider returning an index outside the input list.
        for index, _score in parsed:
            if not 0 <= index < len(documents):
                raise ValueError(f"provider returned out-of-range index {index}")
        if self.top_n is not None:
            parsed = parsed[: self.top_n]
        return [(index, score, documents[index]) for index, score in parsed]


# ---------------------------------------------------------------------------
# Corpus and graded queries
# ---------------------------------------------------------------------------

SAMPLE_CHUNKS: tuple[Chunk, ...] = (
    Chunk(
        "plan-basic",
        "Basic plan",
        "The Basic plan costs $19 per month and includes email support and 10 GB of storage. "
        "SSO is not part of the Basic plan; teams that need SAML or SCIM must upgrade to Pro. "
        "API access is limited to 1,000 requests per day.",
        ("plan",),
    ),
    Chunk(
        "plan-pro",
        "Pro plan",
        "The Pro plan costs $99 per month and includes SSO with SAML, SCIM, and Okta integration, "
        "audit logs, and 1 TB of storage. It also includes priority support and 100,000 API "
        "requests per day.",
        ("plan",),
    ),
    Chunk(
        "sso-setup",
        "Configure SAML SSO",
        "To configure SAML SSO, create an enterprise application in Okta, exchange metadata, "
        "and map the email and groups claims. Rotate the signing certificate before it expires. "
        "SCIM provisioning keeps users in sync.",
        ("auth",),
    ),
    Chunk(
        "pg-error",
        "PostgreSQL error codes",
        "SQLSTATE ERR_42P01 means the relation does not exist. It usually indicates a missing "
        "table, a wrong search_path, or a migration that did not run. Check pg_stat_statements "
        "for slow queries.",
        ("errors",),
    ),
    Chunk(
        "mysql-error",
        "MySQL error 1146",
        "MySQL error 1146 means the table does not exist. Check the selected database and run "
        "SHOW TABLES. This is not a PostgreSQL SQLSTATE, so use the MySQL manual rather than "
        "the PostgreSQL error list.",
        ("errors",),
    ),
    Chunk(
        "audit-log",
        "Audit logs",
        "Audit logs record every authentication and permission change. Audit logs are retained "
        "for 90 days in the compliance workspace and can be exported to S3. Access to audit logs "
        "requires the admin role.",
        ("compliance",),
    ),
    Chunk(
        "webhook-retry",
        "Webhook delivery retries",
        "Failed webhook deliveries are retried six times over 24 hours with exponential backoff. "
        "A delivery is marked failed after the final attempt. Endpoints must be idempotent because "
        "the same event can arrive more than once.",
        ("api",),
    ),
    Chunk(
        "rate-limit",
        "Rate limits",
        "The API allows 600 requests per minute per token. A throttled response returns HTTP 429 "
        "with Retry-After. Clients should wait, then retry with exponential backoff and jitter.",
        ("api",),
    ),
    Chunk(
        "ivfflat",
        "IVFFlat index",
        "IVFFlat clusters vectors with k-means and probes only the nearest lists. It uses less "
        "memory than HNSW and is cheap to rebuild, but default probes can silently reduce recall. "
        "Build it after the table has data.",
        ("pgvector",),
    ),
    Chunk(
        "hnsw",
        "HNSW index",
        "HNSW builds a multilayer graph with no training step. It is fast and supports incremental "
        "inserts, but it is memory-hungry. Raise hnsw.ef_search to trade latency for recall.",
        ("pgvector",),
    ),
    Chunk(
        "cert-rotation",
        "Rotate the signing certificate",
        "Rotate the signing certificate before it expires. Upload the new certificate, wait for "
        "propagation, then remove the old one. A rotation without overlap breaks active SSO "
        "sessions.",
        ("auth",),
    ),
    Chunk(
        "encryption",
        "Encryption baseline",
        "Data at rest uses AES-256 encryption. Data in transit uses TLS 1.3. Keys rotate every "
        "90 days in the managed KMS. Hardware MFA is required for privileged access.",
        ("security",),
    ),
    Chunk(
        "deploy-drain",
        "Deploy draining",
        "During a deploy, the load balancer stops sending new requests to a draining instance. "
        "In-flight requests finish within a 30-second grace period. The instance is terminated "
        "after the drain completes.",
        ("ops",),
    ),
    Chunk(
        "idempotency",
        "Idempotency keys",
        "Write requests accept an Idempotency-Key header. Reuse the same key with the same body "
        "to get the original response instead of creating a duplicate charge. Generate the key "
        "before the first attempt.",
        ("api",),
    ),
    Chunk(
        "sandbox",
        "Sandbox isolation",
        "The sandbox is isolated from production data. Sandbox API keys cannot read production "
        "records. Test data is reset every seven days, and webhooks in the sandbox are not "
        "delivered to production endpoints.",
        ("security",),
    ),
    Chunk(
        "enterprise-sla",
        "Enterprise support SLA",
        "Enterprise support has a 99.95 percent uptime SLA and a one-hour response target for "
        "severity-one incidents. The SLA credit is calculated from monthly downtime. Support is "
        "available 24/7.",
        ("support",),
    ),
    Chunk(
        "backup",
        "Backup retention",
        "Backups are taken every six hours and retained for 35 days. Point-in-time recovery covers "
        "the last seven days. Backups are encrypted and stored in a separate region.",
        ("ops",),
    ),
    Chunk(
        "pagination",
        "Cursor pagination",
        "List endpoints use cursor pagination. Page size defaults to 50 and is capped at 200. "
        "The next_cursor is opaque and expires after 24 hours. Deleted records are omitted from "
        "later pages.",
        ("api",),
    ),
    Chunk(
        "export-s3",
        "Export to S3",
        "Audit logs and invoices can be exported to S3. Create an export job, choose a date range, "
        "and provide a bucket with the required write policy. Exports are encrypted with SSE-KMS.",
        ("compliance",),
    ),
    Chunk(
        "eu-region",
        "EU region",
        "The EU region stores customer data in Frankfurt. Data does not leave the EU region unless "
        "an administrator enables cross-region replication. The EU region supports the same API "
        "as the US region.",
        ("regions",),
    ),
    Chunk(
        "us-region",
        "US region",
        "The US region stores customer data in Virginia. Cross-region replication can copy data to "
        "the EU region. The US region is the default for new workspaces.",
        ("regions",),
    ),
)

SAMPLE_QUERIES: tuple[Query, ...] = (
    Query("neg-sso", "Which plan does not include SSO?", {"plan-basic": 2, "sso-setup": 1, "plan-pro": 0}, "negation"),
    Query("code-42p01", "ERR_42P01", {"pg-error": 2, "mysql-error": 0}, "identifier"),
    Query("audit-retention", "How long are audit logs retained?", {"audit-log": 2, "backup": 1}, "lookup"),
    Query("webhook-retry", "What is the retry limit for failed webhook deliveries?", {"webhook-retry": 2, "rate-limit": 1}, "lookup"),
    Query("ivfflat-memory", "Which vector index uses less memory, HNSW or IVFFlat?", {"ivfflat": 2, "hnsw": 1}, "comparison"),
    Query("cert-rotation", "How do I rotate the signing certificate before it expires?", {"cert-rotation": 2, "sso-setup": 1}, "procedure"),
    Query("inflight-deploy", "What happens to in-flight requests during a deploy?", {"deploy-drain": 2, "enterprise-sla": 1}, "procedure"),
    Query("duplicate-charge", "How do I prevent a duplicate charge when retrying a payment?", {"idempotency": 2, "rate-limit": 1}, "procedure"),
    Query("sandbox-isolation", "Is the sandbox isolated from production data?", {"sandbox": 2, "encryption": 1}, "yes-no"),
    Query("enterprise-sla", "What is the uptime SLA for enterprise support?", {"enterprise-sla": 2, "plan-pro": 1}, "lookup"),
    Query("backup-days", "How many days are backups retained?", {"backup": 2, "audit-log": 1}, "lookup"),
    Query("page-size", "What is the maximum page size for a list endpoint?", {"pagination": 2, "export-s3": 1}, "lookup"),
    Query("export-s3", "Can I export audit logs to S3?", {"export-s3": 2, "audit-log": 1}, "yes-no"),
    Query("eu-region", "Which region keeps customer data in the EU?", {"eu-region": 2, "us-region": 1}, "lookup"),
)


def demo() -> None:
    index = BiEncoderIndex(SAMPLE_CHUNKS)
    reranker = CrossEncoder(SAMPLE_CHUNKS)
    first_stage_k = 12
    final_k = 5

    print("Topic 31 - retrieve wide, rerank narrow")
    print(f"documents={len(SAMPLE_CHUNKS)} queries={len(SAMPLE_QUERIES)} "
          f"first_stage_k={first_stage_k} final_k={final_k}")
    print()
    print("quality (graded NDCG, answer = grade 2):")
    results = [
        evaluate_bi_encoder(index, SAMPLE_QUERIES, final_k),
        evaluate_funnel(index, reranker, SAMPLE_QUERIES, first_stage_k, final_k),
        evaluate_full_rerank(index, reranker, SAMPLE_QUERIES, final_k),
        evaluate_oracle(SAMPLE_QUERIES, final_k),
    ]
    for result in results:
        print("  " + result.row())
    print()
    print("per-query answer rank (grade-2 document; '-' = not returned):")
    before = {row.query_id: row for row in results[0].per_query}
    after = {row.query_id: row for row in results[1].per_query}
    print(f"  {'query':<20} {'bi-encoder':>10} {'funnel':>7} {'delta':>7}")
    for query in SAMPLE_QUERIES:
        b = first_answer_rank(before[query.query_id].ranked_ids, query.relevance)
        a = first_answer_rank(after[query.query_id].ranked_ids, query.relevance)
        delta = "-" if b is None or a is None else f"{b - a:+d}"
        print(f"  {query.query_id:<20} {str(b) if b else '-':>10} {str(a) if a else '-':>7} {delta:>7}")
    print()
    print("candidate sweep (candidate recall is the ceiling; latency is modeled):")
    latency = LatencyModel()
    print(f"  {'k':>3} {'recall':>7} {'NDCG@5':>7} {'mean cand':>10} {'latency ms':>11}")
    for k, recall, ndcg, mean_candidates in sweep_candidate_k(
        index, reranker, SAMPLE_QUERIES, (1, 3, 5, 8, 12, 21), final_k
    ):
        print(f"  {k:>3} {recall:>7.3f} {ndcg:>7.3f} {mean_candidates:>10.1f} "
              f"{latency.funnel_ms(k):>11.1f}")
    print()
    print("latency model (self-hosted, no network):")
    print(f"  bi-encoder only: {latency.bi_encoder_ms():.1f} ms")
    for k in (5, 12, 25, 50, 100):
        print(f"  rerank {k:>3} candidates: {latency.funnel_ms(k):>6.1f} ms "
              f"(+{latency.funnel_ms(k) - latency.bi_encoder_ms():.1f} ms over retrieval)")
    hosted = LatencyModel(network_ms=85.0)
    print(f"  hosted rerank 12: {hosted.funnel_ms(12):.1f} ms "
          f"(network/queue is {hosted.network_ms:.0f} ms of it)")
    print()
    print("deployment economics (illustrative numbers, replace with your invoice):")
    managed = Deployment("hosted API", fixed_monthly_usd=0.0, per_1k_queries_usd=2.0,
                         added_latency_ms=85.0, data_leaves_boundary=True)
    self_hosted = Deployment("self-hosted GPU", fixed_monthly_usd=1460.0,
                             per_1k_queries_usd=0.02, added_latency_ms=15.0,
                             data_leaves_boundary=False)
    for volume in (10_000, 100_000, 1_000_000):
        print(f"  {volume:>9,} queries/month: {managed.name}=${managed.monthly_cost(volume):,.0f}  "
              f"{self_hosted.name}=${self_hosted.monthly_cost(volume):,.0f}")
    print(f"  break-even: {break_even_queries(managed, self_hosted):,.0f} queries/month")
    print()
    print("decision check:")
    bi = results[0]
    funnel = results[1]
    decision = rerank_decision(
        ndcg_before=bi.ndcg_at_k,
        ndcg_after=funnel.ndcg_at_k,
        added_latency_ms=latency.funnel_ms(first_stage_k) - latency.bi_encoder_ms(),
        latency_budget_ms=100.0,
        monthly_queries=1_000_000,
        cost_per_1k_usd=0.02,
        candidate_recall=funnel.candidate_recall,
    )
    for key, value in decision.items():
        print(f"  {key}: {value}")
    print()
    print("hosted request shapes (no network call is made here):")
    print("  cohere:", cohere_rerank_request("Which plan includes SSO?", ["doc a", "doc b"], top_n=2))
    print("  mixedbread:", mixedbread_rerank_request("Which plan includes SSO?", ["doc a", "doc b"]))


if __name__ == "__main__":
    demo()
