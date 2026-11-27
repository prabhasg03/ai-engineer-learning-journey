"""Topic 34d - parent-child retrieval.

Small children are indexed for matching precision; large parents are stored once
and returned for answer completeness.  This lab builds both levels, compares them
with flat chunks of several sizes and with a contextual-prefix baseline, and
measures completeness, token cost, index shape, and lookup cost.

The corpus is synthetic but deliberately shaped:

* multi-fact sections where a small flat chunk truncates the answer;
* one long section whose answer sits beyond a 512-token embedding window, so a
  parent-only index misses it while a child index finds it and expands to the
  full parent.

Run:

    python parent_child_lab.py

ASCII-only output.
"""

from __future__ import annotations

import hashlib
import math
import re
import statistics
import time
from collections import Counter
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Domain records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Section:
    heading: str
    body: str


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    sections: tuple[Section, ...]


@dataclass
class Parent:
    parent_id: str
    doc_id: str
    heading: str
    text: str

    @property
    def tokens(self) -> int:
        return len(self.text.split())

    @property
    def chars(self) -> int:
        return len(self.text)


@dataclass
class Child:
    child_id: str
    parent_id: str
    doc_id: str
    index: int
    text: str
    heading: str = ""

    @property
    def tokens(self) -> int:
        return len(self.text.split())

    @property
    def index_text(self) -> str:
        """Text that is embedded/indexed: section heading plus the sentence.

        The heading restores just enough context for short sentences to match
        broad queries ("what are the backup requirements") without paying for a
        full contextual prefix on every child.
        """
        return f"{self.heading}. {self.text}" if self.heading else self.text


@dataclass
class FlatChunk:
    chunk_id: str
    doc_id: str
    text: str
    parent_ids: tuple[str, ...]
    prefix: str = ""

    @property
    def tokens(self) -> int:
        return len(self.text.split())

    @property
    def index_text(self) -> str:
        return f"{self.prefix}\n{self.text}" if self.prefix else self.text


@dataclass
class VariantResult:
    name: str
    complete: int
    coverage: float
    section_hit: int
    total_tokens: int
    avg_tokens: float
    tokens_per_complete: float
    rows: list[dict[str, object]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Corpus
# ---------------------------------------------------------------------------

_FILLER = [
    (
        f"Operational check {index:02d} covers dashboard freshness, capacity "
        "headroom, runbook hygiene, alert routing, and on-call rotation for the "
        "platform group, and the duty engineer records the result in the weekly "
        "operations review."
    )
    for index in range(1, 19)
]


def build_corpus() -> list[Document]:
    policy_sections = (
        Section(
            "SEV1 Response",
            "SEV1 incidents page the primary on-call immediately. The response "
            "target is 15 minutes. The incident commander must open a bridge "
            "within 10 minutes. If the service is customer-facing, support must "
            "be notified within 20 minutes. The postmortem is due within 5 "
            "business days.",
        ),
        Section(
            "SEV2 Response",
            "SEV2 incidents page the secondary on-call. The response target is "
            "60 minutes. The escalation contact is the Director of SRE. A bridge "
            "is optional unless the incident is customer-facing.",
        ),
        Section(
            "Data Retention",
            "Audit logs are kept for 7 years. Application logs are kept for 90 "
            "days. Debug logs are kept for 30 days. Access logs are kept for 1 "
            "year. Legal holds override every retention period and require "
            "approval by the General Counsel.",
        ),
        Section(
            "Vendor Approval",
            "New vendors require a security review before onboarding. The review "
            "covers SOC 2 evidence, data residency, and subprocessors. High-risk "
            "vendors also require a penetration test. Contracts must include a "
            "30-day termination clause.",
        ),
    )
    runbook_sections = (
        Section(
            "Backups",
            "Backups are encrypted with AES-256 at rest. Full backups run "
            "nightly and restore drills run monthly. The recovery point "
            "objective is 4 hours. The recovery time objective is 1 hour. "
            "Backup keys rotate every 90 days.",
        ),
        Section(
            "Privileged Access",
            "Privileged access is reviewed quarterly by the security team. "
            "Temporary exceptions expire after 30 days. All privileged sessions "
            "require MFA and are recorded.",
        ),
        Section(
            "On-Call Handoff",
            "Handoff happens every Monday at 09:00 UTC. The outgoing engineer "
            "updates the runbook and files open incidents. The incoming engineer "
            "acknowledges the pager within 5 minutes.",
        ),
    )
    ops_body = " ".join(_FILLER) + (
        " Debug logs are kept for 30 days and are sampled at one percent. The "
        "debug retention exception requires approval by the Platform Lead."
    )
    ops_sections = (Section("Platform Operations", ops_body),)
    return [
        Document(
            "acme-policy",
            "ACME Platform Policy",
            policy_sections,
        ),
        Document(
            "acme-runbook",
            "ACME SRE Runbook",
            runbook_sections,
        ),
        Document(
            "ops-manual",
            "ACME Platform Operations Manual",
            ops_sections,
        ),
    ]


# ---------------------------------------------------------------------------
# Hierarchy construction
# ---------------------------------------------------------------------------


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [part.strip() for part in parts if part.strip()]


def build_parents(documents: list[Document]) -> list[Parent]:
    parents: list[Parent] = []
    for document in documents:
        for section in document.sections:
            parents.append(
                Parent(
                    parent_id=f"{document.doc_id}::{slugify(section.heading)}",
                    doc_id=document.doc_id,
                    heading=section.heading,
                    text=section.body.strip(),
                )
            )
    return parents


def build_children(parents: list[Parent]) -> list[Child]:
    children: list[Child] = []
    for parent in parents:
        for index, sentence in enumerate(split_sentences(parent.text)):
            children.append(
                Child(
                    child_id=f"{parent.parent_id}#c{index:02d}",
                    parent_id=parent.parent_id,
                    doc_id=parent.doc_id,
                    index=index,
                    text=sentence,
                    heading=parent.heading,
                )
            )
    return children


def build_flat_chunks(
    documents: list[Document], max_chars: int = 180, with_prefix: bool = False
) -> list[FlatChunk]:
    """Pack whole sentences into fixed-size chunks, crossing section boundaries."""
    chunks: list[FlatChunk] = []
    for document in documents:
        current: list[str] = []
        current_parents: list[str] = []
        current_headings: list[str] = []
        length = 0
        chunk_index = 0

        def flush() -> None:
            nonlocal current, current_parents, current_headings, length, chunk_index
            if not current:
                return
            prefix = ""
            if with_prefix:
                prefix = (
                    f"[{document.title} > " + "; ".join(current_headings) + "]"
                )
            chunks.append(
                FlatChunk(
                    chunk_id=f"{document.doc_id}#flat{chunk_index:02d}",
                    doc_id=document.doc_id,
                    text=" ".join(current),
                    parent_ids=tuple(dict.fromkeys(current_parents)),
                    prefix=prefix,
                )
            )
            chunk_index += 1
            current = []
            current_parents = []
            current_headings = []
            length = 0

        for section in document.sections:
            parent_id = f"{document.doc_id}::{slugify(section.heading)}"
            for sentence in split_sentences(section.body):
                extra = len(sentence) + (1 if current else 0)
                if current and length + extra > max_chars:
                    flush()
                current.append(sentence)
                current_parents.append(parent_id)
                if section.heading not in current_headings:
                    current_headings.append(section.heading)
                length += extra
        flush()
    return chunks


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = list(docs)
        self.tokens = [tokenize(doc) for doc in self.docs]
        self.avgdl = (
            sum(len(tokens) for tokens in self.tokens) / max(1, len(self.tokens))
        )
        self.df: Counter[str] = Counter()
        for tokens in self.tokens:
            self.df.update(set(tokens))
        self.N = len(self.docs)
        self.k1 = k1
        self.b = b

    def score(self, query: str, index: int) -> float:
        terms = tokenize(query)
        tf = Counter(self.tokens[index])
        dl = len(self.tokens[index])
        total = 0.0
        for term in terms:
            if term not in tf:
                continue
            idf = math.log(
                1 + (self.N - self.df[term] + 0.5) / (self.df[term] + 0.5)
            )
            denom = tf[term] + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            total += idf * tf[term] * (self.k1 + 1) / denom
        return total

    def rank(self, query: str) -> list[int]:
        return sorted(
            range(self.N), key=lambda index: (-self.score(query, index), index)
        )


def search_flat(chunks: list[FlatChunk], query: str) -> tuple[FlatChunk, float]:
    index = BM25([chunk.index_text for chunk in chunks])
    ranking = index.rank(query)
    best = ranking[0]
    return chunks[best], index.score(query, best)


def search_children(
    children: list[Child], query: str
) -> tuple[Child, float, list[int]]:
    index = BM25([child.index_text for child in children])
    ranking = index.rank(query)
    best = ranking[0]
    return children[best], index.score(query, best), ranking


def search_parent_child(
    children: list[Child],
    parents: list[Parent],
    query: str,
    child_k: int = 3,
    index_with_heading: bool = True,
) -> tuple[Parent, Child, int]:
    """Index children, dedupe their parents, return the best parent.

    Scores are aggregated with max, so the parent of the best child wins and a
    second child from the same parent cannot inflate the parent's rank.

    ``index_with_heading=False`` is the ablation: index the bare sentence and
    lose the section terms that short children need for broad queries.
    """
    texts = [
        child.index_text if index_with_heading else child.text for child in children
    ]
    index = BM25(texts)
    ranking = index.rank(query)
    by_id = {parent.parent_id: parent for parent in parents}
    scores: dict[str, float] = {}
    first_child: dict[str, Child] = {}
    for position in ranking[:child_k]:
        child = children[position]
        score = index.score(query, position)
        if score > scores.get(child.parent_id, -1.0):
            scores[child.parent_id] = score
            first_child[child.parent_id] = child
    best_parent_id = max(scores, key=lambda key: (scores[key], key))
    return by_id[best_parent_id], first_child[best_parent_id], len(ranking)


def truncated_text(parent: Parent, token_limit: int = 512) -> str:
    words = parent.text.split()
    return " ".join(words[:token_limit])


def search_parents(
    parents: list[Parent], query: str, token_limit: int = 512
) -> tuple[Parent, float]:
    """Parent-only baseline with a simulated embedding window.

    The parent store keeps the full text, but the index only sees the first
    ``token_limit`` tokens.  This is what happens when a dense model truncates a
    long parent before embedding it.
    """
    index = BM25([truncated_text(parent, token_limit) for parent in parents])
    ranking = index.rank(query)
    best = ranking[0]
    return parents[best], index.score(query, best)


# ---------------------------------------------------------------------------
# Queries and evaluation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvalQuery:
    name: str
    query: str
    expected_parent: str
    required: tuple[str, ...]


def build_queries() -> list[EvalQuery]:
    return [
        EvalQuery(
            "sev1-requirements",
            "What are the SEV1 response requirements?",
            "acme-policy::sev1-response",
            ("15 minutes", "10 minutes", "20 minutes", "5 business days"),
        ),
        EvalQuery(
            "sev2-escalation",
            "What is the SEV2 escalation path?",
            "acme-policy::sev2-response",
            ("60 minutes", "Director of SRE", "secondary on-call"),
        ),
        EvalQuery(
            "log-retention",
            "What is the log retention policy?",
            "acme-policy::data-retention",
            ("7 years", "90 days", "30 days", "1 year", "General Counsel"),
        ),
        EvalQuery(
            "vendor-approval",
            "What does vendor approval require?",
            "acme-policy::vendor-approval",
            ("SOC 2", "penetration test", "30-day termination"),
        ),
        EvalQuery(
            "backup-policy",
            "What are the backup encryption and restore requirements?",
            "acme-runbook::backups",
            ("AES-256", "monthly", "4 hours", "1 hour"),
        ),
        EvalQuery(
            "privileged-access",
            "What are the privileged access requirements?",
            "acme-runbook::privileged-access",
            ("quarterly", "30 days", "MFA"),
        ),
        EvalQuery(
            "oncall-handoff",
            "When is on-call handoff and what must the engineers do?",
            "acme-runbook::on-call-handoff",
            ("Monday at 09:00 UTC", "5 minutes"),
        ),
        EvalQuery(
            "bridge-requirement",
            "When must the incident commander open a bridge?",
            "acme-policy::sev1-response",
            ("10 minutes",),
        ),
        EvalQuery(
            "debug-retention",
            "Who approves the debug log retention exception?",
            "ops-manual::platform-operations",
            ("30 days", "one percent", "Platform Lead"),
        ),
    ]


def coverage(text: str, required: tuple[str, ...]) -> float:
    low = text.lower()
    return sum(1 for fact in required if fact.lower() in low) / len(required)


def evaluate_variant(
    name: str,
    queries: list[EvalQuery],
    retriever,
) -> VariantResult:
    rows: list[dict[str, object]] = []
    complete = 0
    coverage_total = 0.0
    hits = 0
    total_tokens = 0
    for query in queries:
        text, parent_ids, returned_id = retriever(query.query)
        fact_coverage = coverage(text, query.required)
        is_complete = fact_coverage == 1.0
        if is_complete:
            complete += 1
        coverage_total += fact_coverage
        if query.expected_parent in parent_ids:
            hits += 1
        tokens = len(text.split())
        total_tokens += tokens
        rows.append(
            {
                "query": query.name,
                "returned": returned_id,
                "complete": is_complete,
                "coverage": fact_coverage,
                "tokens": tokens,
            }
        )
    return VariantResult(
        name=name,
        complete=complete,
        coverage=coverage_total / len(queries),
        section_hit=hits,
        total_tokens=total_tokens,
        avg_tokens=total_tokens / len(queries),
        tokens_per_complete=total_tokens / complete if complete else float("inf"),
        rows=rows,
    )


# ---------------------------------------------------------------------------
# Index shape and lookup cost
# ---------------------------------------------------------------------------


@dataclass
class IndexStats:
    parents: int
    children: int
    parent_tokens: int
    child_tokens: int
    parent_bytes: int
    child_bytes: int
    mapping_bytes: int
    parent_child_bytes: int
    flat_counts: dict[int, int]
    flat_bytes: dict[int, int]
    lookup_ns: float


def mapping_size(children: list[Child], parents: list[Parent]) -> int:
    """Approximate bytes for child_id -> parent_id plus the parent table keys."""
    child_map = sum(
        len(child.child_id.encode()) + len(child.parent_id.encode()) + 16
        for child in children
    )
    parent_keys = sum(len(parent.parent_id.encode()) + 8 for parent in parents)
    return child_map + parent_keys


def benchmark_lookup(parents: list[Parent], iterations: int = 200_000) -> float:
    by_id = {parent.parent_id: parent for parent in parents}
    keys = list(by_id)
    total = 0
    start = time.perf_counter()
    for index in range(iterations):
        total += len(by_id[keys[index % len(keys)]].text)
    elapsed = time.perf_counter() - start
    if total == 0:
        raise AssertionError("lookup benchmark did nothing")
    return elapsed / iterations * 1e9


def build_index_stats(
    parents: list[Parent],
    children: list[Child],
    flat_by_size: dict[int, list[FlatChunk]],
) -> IndexStats:
    parent_bytes = sum(len(parent.text.encode()) for parent in parents)
    child_bytes = sum(len(child.text.encode()) for child in children)
    map_bytes = mapping_size(children, parents)
    return IndexStats(
        parents=len(parents),
        children=len(children),
        parent_tokens=sum(parent.tokens for parent in parents),
        child_tokens=sum(child.tokens for child in children),
        parent_bytes=parent_bytes,
        child_bytes=child_bytes,
        mapping_bytes=map_bytes,
        parent_child_bytes=parent_bytes + child_bytes + map_bytes,
        flat_counts={size: len(chunks) for size, chunks in flat_by_size.items()},
        flat_bytes={
            size: sum(len(chunk.text.encode()) for chunk in chunks)
            for size, chunks in flat_by_size.items()
        },
        lookup_ns=benchmark_lookup(parents),
    )


# ---------------------------------------------------------------------------
# Lab report
# ---------------------------------------------------------------------------

HIERARCHY_WINS = [
    "the answer needs several facts that live in different child chunks",
    "the question is broad: 'what are the requirements', 'what is the policy'",
    "the parent fits in the answer context budget",
    "child matching is more precise than embedding a long, multi-topic parent",
    "the parent is longer than the embedding model's window, so parent-only truncates",
]

HIERARCHY_LOSES = [
    "the answer is a single fact that fits in one small chunk",
    "latency and storage are tight and parent fetches cross a network boundary",
    "parents are huge and multiple parents are needed; the context budget explodes",
    "the document has no reliable section structure, so parents are arbitrary",
    "child chunks are so small that they lose the terms the query uses (34c prefix helps)",
]


def _fmt_tokens(value: float) -> str:
    return "inf" if value == float("inf") else f"{value:.1f}"


def run_lab() -> dict[str, object]:
    documents = build_corpus()
    parents = build_parents(documents)
    children = build_children(parents)
    parent_by_id = {parent.parent_id: parent for parent in parents}

    flat_sizes = (120, 180, 300, 600)
    flat_by_size = {
        size: build_flat_chunks(documents, max_chars=size) for size in flat_sizes
    }
    flat_prefix = build_flat_chunks(documents, max_chars=180, with_prefix=True)

    queries = build_queries()

    def flat_retriever(size: int):
        chunks = flat_by_size[size]

        def retrieve(query: str):
            chunk, _ = search_flat(chunks, query)
            return chunk.text, chunk.parent_ids, chunk.chunk_id

        return retrieve

    def flat_prefix_retriever(query: str):
        chunk, _ = search_flat(flat_prefix, query)
        return chunk.text, chunk.parent_ids, chunk.chunk_id

    def child_retriever(query: str):
        child, _, _ = search_children(children, query)
        return child.text, (child.parent_id,), child.child_id

    def parent_child_retriever(query: str):
        parent, _, _ = search_parent_child(children, parents, query)
        return parent.text, (parent.parent_id,), parent.parent_id

    def parent_child_bare_retriever(query: str):
        parent, _, _ = search_parent_child(
            children, parents, query, index_with_heading=False
        )
        return parent.text, (parent.parent_id,), parent.parent_id

    def parent_only_retriever(query: str):
        parent, _ = search_parents(parents, query, token_limit=512)
        return parent.text, (parent.parent_id,), parent.parent_id

    variants = [
        evaluate_variant(f"flat {size}", queries, flat_retriever(size))
        for size in flat_sizes
    ]
    variants += [
        evaluate_variant("flat 180 + prefix", queries, flat_prefix_retriever),
        evaluate_variant("child only", queries, child_retriever),
        evaluate_variant(
            "parent only (512-token window)", queries, parent_only_retriever
        ),
        evaluate_variant("child bare -> parent", queries, parent_child_bare_retriever),
        evaluate_variant("child -> parent", queries, parent_child_retriever),
    ]

    stats = build_index_stats(parents, children, flat_by_size)

    # Worked example: a flat chunk that truncates a four-fact answer.
    example_query = queries[0]
    example_flat, _ = search_flat(flat_by_size[180], example_query.query)
    example_child, _, _ = search_children(children, example_query.query)
    example_parent, _, _ = search_parent_child(children, parents, example_query.query)
    missing_flat = [
        fact
        for fact in example_query.required
        if fact.lower() not in example_flat.text.lower()
    ]
    missing_child = [
        fact
        for fact in example_query.required
        if fact.lower() not in example_child.text.lower()
    ]
    missing_parent = [
        fact
        for fact in example_query.required
        if fact.lower() not in example_parent.text.lower()
    ]

    # Buried fact: the long parent exceeds the 512-token window.
    buried = next(query for query in queries if query.name == "debug-retention")
    ops = parent_by_id["ops-manual::platform-operations"]
    buried_parent_only, _ = search_parents(parents, buried.query, token_limit=512)
    buried_parent_child, _, _ = search_parent_child(children, parents, buried.query)
    buried_in_window = "Platform Lead" in truncated_text(ops, 512)

    print("=" * 78)
    print("TOPIC 34d - PARENT-CHILD RETRIEVAL LAB")
    print("=" * 78)
    print()

    print("1. Corpus and hierarchy")
    print(f"   documents: {len(documents)}")
    print(f"   parents (sections): {len(parents)}")
    print(f"   children (sentences): {len(children)}")
    print(f"   flat chunks: {stats.flat_counts}")
    print(
        f"   parent tokens: {stats.parent_tokens}, child tokens: "
        f"{stats.child_tokens}"
    )
    print(
        f"   tokens per parent: mean "
        f"{statistics.mean(parent.tokens for parent in parents):.1f}, "
        f"max {max(parent.tokens for parent in parents)}"
    )
    print(
        f"   tokens per child: mean "
        f"{statistics.mean(child.tokens for child in children):.1f}, "
        f"max {max(child.tokens for child in children)}"
    )
    print()

    print("2. Index shape and storage")
    print(f"   child vectors: {stats.children} (one per child)")
    print(f"   parent records: {stats.parents} (stored once, not embedded)")
    print(
        f"   flat vectors: "
        f"{', '.join(f'{size}->{count}' for size, count in stats.flat_counts.items())}"
    )
    print(f"   parent text bytes: {stats.parent_bytes:,}")
    print(f"   child text bytes:  {stats.child_bytes:,}")
    print(f"   mapping bytes:     {stats.mapping_bytes:,}")
    print(f"   hierarchy total:   {stats.parent_child_bytes:,}")
    print(
        f"   flat 180 bytes:    {stats.flat_bytes[180]:,} "
        f"(text stored once, no parent copy)"
    )
    print(
        f"   storage overhead vs flat 180: "
        f"{stats.parent_child_bytes / stats.flat_bytes[180]:.2f}x"
    )
    print()

    print("3. Child -> parent lookup cost")
    print(f"   in-process dict: {stats.lookup_ns:.0f} ns/lookup")
    print("   postgres primary key: ~0.5 ms (assumption, not measured)")
    print("   object-store GET: ~30 ms (assumption, not measured)")
    print("   the lookup is cheap; the parent fetch can dominate")
    print()

    print("4. Completeness and token cost")
    print(
        f"   {'variant':<30} {'complete':>8} {'coverage':>8} {'section':>8} "
        f"{'avg tok':>7} {'tok/complete':>12}"
    )
    for variant in variants:
        print(
            f"   {variant.name:<30} {variant.complete:>4}/{len(queries):<3} "
            f"{variant.coverage:>8.3f} {variant.section_hit:>4}/{len(queries):<3} "
            f"{variant.avg_tokens:>7.1f} "
            f"{_fmt_tokens(variant.tokens_per_complete):>12}"
        )
    print()

    print("5. Worked example: SEV1 requirements (4 required facts)")
    print(f"   flat 180 top chunk: {example_flat.text!r}")
    print(f"      missing: {missing_flat}")
    print(f"   child top chunk:    {example_child.text!r}")
    print(f"      indexed as:      {example_child.index_text!r}")
    print(f"      missing: {missing_child}")
    print(f"   parent returned:    {example_parent.parent_id}")
    print(f"      missing: {missing_parent}")
    print(
        f"   tokens: flat {len(example_flat.text.split())}, "
        f"child {len(example_child.text.split())}, "
        f"parent {len(example_parent.text.split())}"
    )
    print()

    print("6. Buried fact beyond the parent embedding window")
    print(f"   parent tokens: {ops.tokens}")
    print(f"   answer inside first 512 tokens: {buried_in_window}")
    print(
        f"   parent-only top: {buried_parent_only.parent_id} "
        f"(complete: {'yes' if coverage(buried_parent_only.text, buried.required) == 1.0 else 'no'})"
    )
    print(
        f"   parent-only missing facts: "
        f"{[fact for fact in buried.required if fact.lower() not in buried_parent_only.text.lower()]}"
    )
    print(
        f"   child->parent top: {buried_parent_child.parent_id} "
        f"(complete: {'yes' if coverage(buried_parent_child.text, buried.required) == 1.0 else 'no'})"
    )
    print(
        f"   child->parent missing facts: "
        f"{[fact for fact in buried.required if fact.lower() not in buried_parent_child.text.lower()]}"
    )
    print()

    print("7. When hierarchy wins")
    for reason in HIERARCHY_WINS:
        print(f"   - {reason}")
    print()
    print("8. When hierarchy loses")
    for reason in HIERARCHY_LOSES:
        print(f"   - {reason}")
    print()

    print("9. What parent-child does not fix")
    print("   - a wrong child match expands to the wrong parent")
    print("   - child chunks can still be lexically incomplete (34c)")
    print("   - parents can exceed the answer context budget")
    print("   - stale parent mappings survive document version changes")
    print("   - multi-parent answers need several parent fetches")
    print("   - it does not recover documents that were never ingested")
    print()
    print("=" * 78)

    return {
        "documents": documents,
        "parents": parents,
        "children": children,
        "flat_by_size": flat_by_size,
        "flat_prefix": flat_prefix,
        "queries": queries,
        "variants": variants,
        "stats": stats,
        "example_flat": example_flat,
        "example_child": example_child,
        "example_parent": example_parent,
        "missing_flat": missing_flat,
        "missing_child": missing_child,
        "missing_parent": missing_parent,
        "ops_parent": ops,
        "buried_in_window": buried_in_window,
        "buried_parent_only": buried_parent_only,
        "buried_parent_child": buried_parent_child,
        "buried_missing": [
            fact
            for fact in buried.required
            if fact.lower() not in buried_parent_child.text.lower()
        ],
    }


def main() -> None:
    run_lab()


if __name__ == "__main__":
    main()
