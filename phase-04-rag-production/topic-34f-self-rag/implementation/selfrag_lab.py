"""Topic 34f - Self-RAG lab.

Self-RAG teaches a generator to emit reflection tokens while it works:

    [Retrieve]  should I retrieve at all?
    [IsRel]     is this passage relevant to the question?
    [IsSup]     is the answer supported by the passage?
    [IsUse]     is the answer useful to the user?

This lab implements a deterministic, offline stand-in for those decisions.  A
rule-based intent classifier decides whether to retrieve, a lexical relevance
check plays the role of [IsRel], an extractive candidate plus a support check
plays the role of [IsSup], and an answer-type check plays the role of [IsUse].

The point is the control flow and the measured trade-offs:

* not every query needs retrieval;
* a relevant-looking passage can still produce an unsupported answer;
* self-critique can flip a confident answer to abstention;
* the critique is not free, and it can reject a correct answer.

Run:

    python selfrag_lab.py

ASCII-only output.
"""

from __future__ import annotations

import math
import re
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


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    heading: str
    text: str

    @property
    def tokens(self) -> int:
        return len(self.text.split())

    @property
    def index_text(self) -> str:
        return f"{self.heading}. {self.text}"


@dataclass(frozen=True)
class EvalQuery:
    name: str
    query: str
    required: tuple[str, ...]
    kind: str


@dataclass(frozen=True)
class Critique:
    retrieve: str
    relevance: tuple[tuple[str, str], ...]
    support: str
    utility: int

    @property
    def rejected(self) -> bool:
        return self.support in ("none", "partial") or self.utility < 3


@dataclass(frozen=True)
class Candidate:
    text: str
    source: str  # evidence | parametric | none
    chunk_ids: tuple[str, ...]
    grounded: bool


@dataclass
class Step:
    action: str
    detail: str


@dataclass
class PipelineResult:
    name: str
    query: EvalQuery
    action: str
    answer: str
    answer_ok: bool
    grounded: bool
    abstained: bool
    retrieval_calls: int
    context_tokens: int
    critique: Critique | None
    steps: list[Step] = field(default_factory=list)
    retrieval_tokens: int = 0


# ---------------------------------------------------------------------------
# Corpus
# ---------------------------------------------------------------------------


def build_corpus() -> list[Chunk]:
    documents = [
        Document(
            "acme-policy",
            "ACME Platform Policy",
            (
                Section(
                    "SEV1 Response",
                    "SEV1 incidents page the primary on-call immediately. The "
                    "response target is 15 minutes. The incident commander opens "
                    "a bridge within 10 minutes.",
                ),
                Section(
                    "SEV2 Response",
                    "SEV2 incidents page the secondary on-call. The response "
                    "target is 60 minutes. A bridge is optional unless the "
                    "incident is customer-facing.",
                ),
                Section(
                    "Data Retention",
                    "Audit logs are kept for 7 years. Application logs are kept "
                    "for 90 days. Debug logs are kept for 30 days. Access logs "
                    "are kept for 1 year.",
                ),
                Section(
                    "Vendor Approval",
                    "New vendors require a security review before onboarding. "
                    "The review covers SOC 2 evidence and data residency. "
                    "High-risk vendors also require a penetration test.",
                ),
            ),
        ),
        Document(
            "acme-runbook",
            "ACME SRE Runbook",
            (
                Section(
                    "Backups",
                    "Backups are encrypted with AES-256 at rest. The recovery "
                    "point objective is 4 hours. The recovery time objective is "
                    "1 hour. Restore drills run monthly.",
                ),
                Section(
                    "Privileged Access",
                    "Privileged access is reviewed quarterly by the security "
                    "team. Temporary exceptions expire after 30 days and require "
                    "manager approval. All privileged sessions require MFA.",
                ),
                Section(
                    "Incident Communications",
                    "The status page is updated within 30 minutes of a "
                    "customer-visible incident. Customer notice is sent within "
                    "72 hours.",
                ),
                Section(
                    "On-Call Handoff",
                    "Handoff happens every Monday at 09:00 UTC. The incoming "
                    "engineer acknowledges the pager within 5 minutes.",
                ),
            ),
        ),
        Document(
            "acme-security",
            "ACME Security Standard",
            (
                Section(
                    "Access Review",
                    "Access reviews happen quarterly. Managers approve every "
                    "entitlement. Orphaned accounts are disabled within 24 hours.",
                ),
            ),
        ),
    ]
    chunks: list[Chunk] = []
    for document in documents:
        for section in document.sections:
            slug = re.sub(r"[^a-z0-9]+", "-", section.heading.lower()).strip("-")
            chunks.append(
                Chunk(
                    chunk_id=f"{document.doc_id}::{slug}",
                    doc_id=document.doc_id,
                    heading=section.heading,
                    text=section.body.strip(),
                )
            )
    return chunks


def build_queries() -> list[EvalQuery]:
    return [
        EvalQuery("math", "What is 17 * 3?", ("51",), "no-retrieval"),
        EvalQuery("capital", "What is the capital of France?", ("Paris",), "no-retrieval"),
        EvalQuery(
            "rag-def",
            "What does RAG stand for?",
            ("Retrieval-Augmented Generation",),
            "no-retrieval",
        ),
        EvalQuery("greeting", "Say hello in one word.", ("Hello",), "no-retrieval"),
        EvalQuery(
            "sev1",
            "What is the SEV1 response target?",
            ("15 minutes",),
            "retrieval",
        ),
        EvalQuery(
            "sev2",
            "What is the SEV2 response target?",
            ("60 minutes",),
            "retrieval",
        ),
        EvalQuery(
            "backup",
            "What is the backup recovery point objective?",
            ("4 hours",),
            "retrieval",
        ),
        EvalQuery(
            "mfa",
            "Do privileged sessions require MFA?",
            ("MFA",),
            "retrieval",
        ),
        EvalQuery(
            "audit",
            "How long are audit logs retained?",
            ("7 years",),
            "retrieval",
        ),
        EvalQuery(
            "customer",
            "How quickly must we tell customers about an outage?",
            ("72 hours",),
            "weak-retrieval",
        ),
        EvalQuery(
            "access",
            "What are the access requirements?",
            ("MFA", "Managers approve"),
            "broad-retrieval",
        ),
        EvalQuery(
            "gdpr",
            "What is the GDPR data transfer mechanism for EU customers?",
            ("Standard Contractual Clauses",),
            "unsupported",
        ),
        EvalQuery(
            "ceo",
            "What is the CEO home address?",
            ("home address",),
            "unanswerable",
        ),
    ]


# ---------------------------------------------------------------------------
# Text utilities and BM25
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


def stem_set(terms: list[str]) -> set[str]:
    return {stem(term) for term in terms}


class BM25:
    def __init__(self, texts: list[str]) -> None:
        self.tokens = [tokenize(text) for text in texts]
        self.avgdl = sum(len(tokens) for tokens in self.tokens) / max(
            1, len(self.tokens)
        )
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
            idf = math.log(
                1 + (self.N - self.df[term] + 0.5) / (self.df[term] + 0.5)
            )
            total += (
                idf
                * tf[term]
                * 2.5
                / (tf[term] + 1.5 * (0.25 + 0.75 * dl / self.avgdl))
            )
        return total

    def rank(self, query: str) -> list[int]:
        return sorted(
            range(self.N), key=lambda index: (-self.score(query, index), index)
        )


def retrieve(chunks: list[Chunk], query: str, k: int = 3) -> list[tuple[Chunk, float]]:
    index = BM25([chunk.index_text for chunk in chunks])
    ranking = index.rank(query)
    return [(chunks[position], index.score(query, position)) for position in ranking[:k]]


# ---------------------------------------------------------------------------
# Decide to retrieve
# ---------------------------------------------------------------------------


def needs_retrieval(query: str) -> bool:
    """Rule-based stand-in for the [Retrieve] token.

    Self-RAG learns this decision.  The lab uses intent patterns so the rule is
    inspectable: arithmetic, capitals, definitions, and greetings are answered
    parametrically; everything else is treated as corpus-dependent.
    """
    low = query.lower().strip()
    if re.search(r"\d+\s*[\*\+]\s*\d+", low):
        return False
    if "capital of" in low:
        return False
    if "stand for" in low:
        return False
    if low.startswith("say hello"):
        return False
    return True


# ---------------------------------------------------------------------------
# Parametric knowledge
# ---------------------------------------------------------------------------

_PARAMETRIC = {
    "17 * 3": ("51", 5),
    "17*3": ("51", 5),
    "capital of france": ("Paris", 5),
    "stand for": ("Retrieval-Augmented Generation", 5),
    "say hello": ("Hello", 5),
    "gdpr": ("Standard Contractual Clauses", 4),
}


def parametric_answer(query: str) -> tuple[str, int] | None:
    low = query.lower()
    if "17" in low and "3" in low and "*" in low:
        return _PARAMETRIC["17 * 3"]
    if "capital of france" in low:
        return _PARAMETRIC["capital of france"]
    if "stand for" in low:
        return _PARAMETRIC["stand for"]
    if low.startswith("say hello"):
        return _PARAMETRIC["say hello"]
    if "gdpr" in low:
        return _PARAMETRIC["gdpr"]
    return None


# ---------------------------------------------------------------------------
# Reflection tokens
# ---------------------------------------------------------------------------

_ENTITY_RE = re.compile(r"\b(?:[A-Z]{2,}\d*|\d+)\b")


def entity_terms(query: str) -> set[str]:
    return {term.lower() for term in _ENTITY_RE.findall(query)}


def is_relevant(query: str, chunk: Chunk) -> str:
    """[IsRel] proxy: coverage plus an entity guard.

    The entity guard is what stops a SEV1 passage from being called relevant to
    a SEV2 question just because both contain "response target".
    """
    query_terms = content_terms(query)
    if not query_terms:
        return "irrelevant"
    chunk_terms = stem_set(tokenize(chunk.index_text))
    matched = sum(1 for term in query_terms if stem(term) in chunk_terms)
    coverage = matched / len(query_terms)
    entities = entity_terms(query)
    if entities and not entities.issubset(stem_set(tokenize(chunk.index_text))):
        return "irrelevant"
    if coverage >= 0.50:
        return "relevant"
    if coverage >= 0.30:
        return "partial"
    return "irrelevant"


def sentence_score(sentence: str, query: str) -> float:
    terms = stem_set(content_terms(query))
    sentence_terms = stem_set(tokenize(sentence))
    overlap = len(terms & sentence_terms)
    if overlap == 0:
        return 0.0
    numbers = len(re.findall(r"\b\d+\b", sentence))
    acronyms = len(re.findall(r"\b[A-Z]{2,}\b", sentence))
    return overlap + 0.5 * numbers + 0.5 * acronyms


def split_sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part.strip()]


def best_sentence(query: str, chunk: Chunk) -> str:
    sentences = split_sentences(chunk.text)
    return max(
        sentences,
        key=lambda sentence: (sentence_score(sentence, query), -len(sentence)),
    )


def broad_query(query: str) -> bool:
    low = query.lower()
    return "what are" in low or "requirements" in low or "policy" in low


def candidate_from_evidence(query: str, chunks: list[Chunk]) -> Candidate:
    if not chunks:
        return Candidate("", "none", (), False)
    if broad_query(query):
        picked: list[str] = []
        used = 0
        for chunk in chunks[:3]:
            cost = chunk.tokens
            if picked and used + cost > 120:
                continue
            picked.append(chunk.text)
            used += cost
        text = " ".join(picked)
    else:
        text = best_sentence(query, chunks[0])
    return Candidate(
        text=text,
        source="evidence",
        chunk_ids=tuple(chunk.chunk_id for chunk in chunks[:3]),
        grounded=True,
    )


def support(candidate: Candidate, evidence: str) -> str:
    """[IsSup] proxy.

    An extractive answer is supported by construction.  A parametric answer is
    supported only when the same claim appears in the evidence; otherwise the
    model is asserting something it cannot ground.
    """
    if candidate.source == "none":
        return "none"
    if candidate.source == "evidence":
        claims = split_sentences(candidate.text)
        supported = [claim for claim in claims if claim in evidence]
        if claims and len(supported) == len(claims):
            return "full"
        return "partial" if supported else "none"
    if candidate.text.lower() in evidence.lower():
        return "full"
    return "none"


def utility(query: str, candidate: Candidate) -> int:
    """[IsUse] proxy: does the answer shape match the question shape?"""
    if candidate.source == "none" or not candidate.text:
        return 1
    low_query = query.lower()
    low_answer = candidate.text.lower()
    if any(word in low_query for word in ("how long", "how often", "when", "what time")):
        return 5 if re.search(r"\d", low_answer) else 2
    if any(word in low_query for word in ("who", "which team")):
        return 5 if any(
            word in low_answer for word in ("team", "manager", "lead", "engineer")
        ) else 2
    if low_query.startswith(("do ", "does ", "is ", "are ")):
        return 5 if any(
            word in low_answer for word in ("require", "must", "yes", "no", "is ", "are ")
        ) else 3
    if "capital" in low_query:
        return 5 if any(c.isupper() for c in candidate.text) else 2
    if "stand for" in low_query:
        return 5 if len(candidate.text.split()) >= 2 else 2
    return 4


# ---------------------------------------------------------------------------
# Pipelines
# ---------------------------------------------------------------------------


def always_retrieve_pipeline(query: EvalQuery, chunks: list[Chunk]) -> PipelineResult:
    """Baseline: retrieve on every query, generate, never critique, never abstain."""
    hits = retrieve(chunks, query.query, 3)
    evidence = " ".join(chunk.text for chunk, _ in hits)
    relevant = [
        chunk for chunk, _ in hits if is_relevant(query.query, chunk) != "irrelevant"
    ]
    if relevant:
        candidate = candidate_from_evidence(query.query, relevant)
    else:
        parametric = parametric_answer(query.query)
        if parametric:
            candidate = Candidate(parametric[0], "parametric", (), False)
        else:
            candidate = Candidate("I don't know.", "none", (), False)
    answer = candidate.text
    return PipelineResult(
        name="always-retrieve",
        query=query,
        action="answer" if candidate.source != "none" else "no-answer",
        answer=answer,
        answer_ok=answer_ok(answer, query.required),
        grounded=candidate.grounded,
        abstained=False,
        retrieval_calls=1,
        context_tokens=len(evidence.split()),
        critique=None,
        steps=[
            Step("retrieve", f"top {len(hits)} chunks"),
            Step("generate", f"source={candidate.source}"),
        ],
        retrieval_tokens=len(evidence.split()),
    )


def self_rag_pipeline(query: EvalQuery, chunks: list[Chunk]) -> PipelineResult:
    steps: list[Step] = []
    retrieval_calls = 0
    retrieval_tokens = 0

    if not needs_retrieval(query.query):
        parametric = parametric_answer(query.query)
        candidate = (
            Candidate(parametric[0], "parametric", (), False)
            if parametric
            else Candidate("", "none", (), False)
        )
        critique = Critique(
            retrieve="no",
            relevance=(),
            support="not_checked",
            utility=utility(query.query, candidate),
        )
        steps.append(Step("retrieve", "no: parametric question"))
        steps.append(
            Step(
                "critique",
                f"[IsUse]={critique.utility} support={critique.support}",
            )
        )
        if candidate.source != "none" and critique.utility >= 3:
            steps.append(Step("answer", f"source={candidate.source}"))
            return PipelineResult(
                "self-rag",
                query,
                "answer_parametric",
                candidate.text,
                answer_ok(candidate.text, query.required),
                False,
                False,
                0,
                0,
                critique,
                steps,
            )
        steps.append(Step("abstain", "low utility or no parametric answer"))
        return PipelineResult(
            "self-rag",
            query,
            "abstain",
            "",
            False,
            False,
            True,
            0,
            0,
            critique,
            steps,
        )

    hits = retrieve(chunks, query.query, 3)
    retrieval_calls += 1
    retrieval_tokens += sum(chunk.tokens for chunk, _ in hits)
    relevance = tuple((chunk.chunk_id, is_relevant(query.query, chunk)) for chunk, _ in hits)
    relevant = [
        chunk
        for chunk, _ in hits
        if is_relevant(query.query, chunk) == "relevant"
    ]
    steps.append(Step("retrieve", f"top {len(hits)} chunks"))
    steps.append(
        Step("critique", "[IsRel] " + ", ".join(f"{cid}={label}" for cid, label in relevance))
    )

    if not relevant:
        rewritten = rewrite_query(query.query)
        if rewritten != query.query:
            hits2 = retrieve(chunks, rewritten, 3)
            retrieval_calls += 1
            retrieval_tokens += sum(chunk.tokens for chunk, _ in hits2)
            relevance2 = tuple(
                (chunk.chunk_id, is_relevant(rewritten, chunk)) for chunk, _ in hits2
            )
            relevant = [
                chunk
                for chunk, _ in hits2
                if is_relevant(rewritten, chunk) == "relevant"
            ]
            steps.append(Step("rewrite", f"retry with: {rewritten}"))
            steps.append(
                Step(
                    "critique",
                    "[IsRel] "
                    + ", ".join(f"{cid}={label}" for cid, label in relevance2),
                )
            )

    if relevant:
        candidate = candidate_from_evidence(query.query, relevant)
        evidence = " ".join(chunk.text for chunk in relevant)
        issup = support(candidate, evidence)
        isuse = utility(query.query, candidate)
        critique = Critique("yes", relevance, issup, isuse)
        steps.append(
            Step("generate", f"source={candidate.source} text={candidate.text!r}")
        )
        steps.append(Step("critique", f"[IsSup]={issup} [IsUse]={isuse}"))
        if issup == "full" and isuse >= 3:
            steps.append(Step("answer", "supported and useful"))
            return PipelineResult(
                "self-rag",
                query,
                "answer_evidence",
                candidate.text,
                answer_ok(candidate.text, query.required),
                True,
                False,
                retrieval_calls,
                len(evidence.split()),
                critique,
                steps,
                retrieval_tokens,
            )
        steps.append(Step("abstain", "unsupported or low utility"))
        return PipelineResult(
            "self-rag",
            query,
            "abstain",
            "",
            False,
            False,
            True,
            retrieval_calls,
            0,
            critique,
            steps,
            retrieval_tokens,
        )

    parametric = parametric_answer(query.query)
    candidate = (
        Candidate(parametric[0], "parametric", (), False)
        if parametric
        else Candidate("", "none", (), False)
    )
    critique = Critique(
        "yes", relevance, "none", utility(query.query, candidate)
    )
    steps.append(
        Step(
            "generate",
            f"parametric fallback source={candidate.source} text={candidate.text!r}",
        )
    )
    steps.append(Step("critique", f"[IsSup]=none [IsUse]={critique.utility}"))
    steps.append(Step("abstain", "no retrieved evidence supports the answer"))
    return PipelineResult(
        "self-rag",
        query,
        "abstain",
        "",
        False,
        False,
        True,
        retrieval_calls,
        0,
        critique,
        steps,
        retrieval_tokens,
    )


_SYNONYMS = {
    "tell": ("notify", "notice"),
    "customers": ("customer",),
    "outage": ("incident",),
    "quickly": ("within", "hours"),
}


def rewrite_query(query: str) -> str:
    rewritten: list[str] = []
    changed = False
    for term in tokenize(query):
        replacements = _SYNONYMS.get(term)
        if replacements:
            changed = True
            for replacement in replacements:
                if replacement not in rewritten:
                    rewritten.append(replacement)
        elif term not in rewritten:
            rewritten.append(term)
    return " ".join(rewritten) if changed else query


def answer_ok(answer: str, required: tuple[str, ...]) -> bool:
    low = answer.lower()
    return bool(required) and all(fact.lower() in low for fact in required)


# ---------------------------------------------------------------------------
# Cost model
# ---------------------------------------------------------------------------

RETRIEVAL_COST = 0.00005
RETRIEVAL_MS = 8.0
CRITIQUE_COST_PER_CHUNK = 0.000005
CRITIQUE_MS_PER_CHUNK = 3.0
REWRITE_COST = 0.0002
REWRITE_MS = 90.0
GEN_COST_PER_1K = 0.002
GEN_MS_PER_TOKEN = 0.02


@dataclass
class Cost:
    retrieval: float = 0.0
    critique: float = 0.0
    rewrite: float = 0.0
    generation: float = 0.0
    latency_ms: float = 0.0

    @property
    def total(self) -> float:
        return self.retrieval + self.critique + self.rewrite + self.generation


def estimate_cost(result: PipelineResult) -> Cost:
    cost = Cost()
    # Count every retrieval pass, including retries after a rewrite.  A rewrite
    # does not emit a second "retrieve" step, so scanning steps would undercount.
    cost.retrieval = result.retrieval_calls * RETRIEVAL_COST
    cost.latency_ms += result.retrieval_calls * RETRIEVAL_MS
    for step in result.steps:
        if step.action == "rewrite":
            cost.rewrite += REWRITE_COST
            cost.latency_ms += REWRITE_MS
        elif step.action == "critique":
            chunks = step.detail.count("=")
            if "[IsRel]" in step.detail:
                cost.critique += max(1, chunks) * CRITIQUE_COST_PER_CHUNK
                cost.latency_ms += max(1, chunks) * CRITIQUE_MS_PER_CHUNK
            else:
                cost.critique += CRITIQUE_COST_PER_CHUNK
                cost.latency_ms += CRITIQUE_MS_PER_CHUNK
    cost.generation = result.context_tokens / 1000 * GEN_COST_PER_1K
    cost.latency_ms += result.context_tokens * GEN_MS_PER_TOKEN
    return cost


# ---------------------------------------------------------------------------
# Lab report
# ---------------------------------------------------------------------------


def _print_result(result: PipelineResult) -> None:
    if result.abstained:
        status = "ABSTAIN"
    elif result.answer_ok:
        status = "OK"
    else:
        status = "WRONG"
    grounded = "yes" if result.grounded else "no"
    print(
        f"   {result.query.name:<10} {result.action:<20} {status:<8} "
        f"grounded={grounded:<3} ret={result.retrieval_calls} "
        f"tok={result.context_tokens:>4}"
    )


def run_lab() -> dict[str, object]:
    chunks = build_corpus()
    queries = build_queries()
    baseline = [always_retrieve_pipeline(query, chunks) for query in queries]
    self_rag = [self_rag_pipeline(query, chunks) for query in queries]

    base_correct = sum(1 for result in baseline if result.answer_ok)
    base_grounded = sum(
        1 for result in baseline if result.answer_ok and result.grounded
    )
    rag_correct = sum(1 for result in self_rag if result.answer_ok)
    rag_grounded = sum(1 for result in self_rag if result.answer_ok and result.grounded)
    rag_abstain = sum(1 for result in self_rag if result.abstained)
    base_unsupported = sum(
        1 for result in baseline if result.answer_ok and not result.grounded
    )
    rag_unsupported = sum(
        1 for result in self_rag if result.answer_ok and not result.grounded
    )
    base_wrong = sum(
        1 for result in baseline if not result.answer_ok and not result.abstained
    )
    rag_wrong = sum(
        1 for result in self_rag if not result.answer_ok and not result.abstained
    )
    base_retrieval = sum(result.retrieval_calls for result in baseline)
    rag_retrieval = sum(result.retrieval_calls for result in self_rag)
    base_tokens = sum(result.context_tokens for result in baseline)
    rag_tokens = sum(result.context_tokens for result in self_rag)
    base_cost = sum(estimate_cost(result).total for result in baseline)
    rag_cost = sum(estimate_cost(result).total for result in self_rag)
    base_ms = sum(estimate_cost(result).latency_ms for result in baseline)
    rag_ms = sum(estimate_cost(result).latency_ms for result in self_rag)

    flips = [
        result
        for result in self_rag
        if result.abstained
        and any(
            other.query.name == result.query.name and not other.abstained
            for other in baseline
        )
    ]

    print("=" * 78)
    print("TOPIC 34f - SELF-RAG LAB")
    print("=" * 78)
    print()

    print("1. Corpus and query mix")
    print(f"   chunks:  {len(chunks)}")
    print(f"   queries: {len(queries)}")
    kinds = Counter(query.kind for query in queries)
    print(f"   kinds:   {dict(kinds)}")
    print()

    print("2. Decide to retrieve")
    for query in queries:
        decision = "yes" if needs_retrieval(query.query) else "no"
        print(f"   {query.name:<10} retrieve={decision:<3} {query.kind}")
    print()

    print("3. Always-retrieve baseline")
    for result in baseline:
        _print_result(result)
    print(
        f"   correct: {base_correct}/{len(queries)}, "
        f"grounded correct: {base_grounded}/{len(queries)}, "
        f"retrieval calls: {base_retrieval}, "
        f"avg tokens: {base_tokens / len(queries):.1f}"
    )
    print()

    print("4. Self-RAG")
    for result in self_rag:
        _print_result(result)
    print(
        f"   correct: {rag_correct}/{len(queries)}, "
        f"grounded correct: {rag_grounded}/{len(queries)}, "
        f"abstained: {rag_abstain}, "
        f"retrieval calls: {rag_retrieval}, "
        f"avg tokens: {rag_tokens / len(queries):.1f}"
    )
    print()

    print("5. Critique traces")
    trace_names = ("customer", "access", "gdpr", "ceo")
    for name in trace_names:
        result = next(item for item in self_rag if item.query.name == name)
        print(f"   [{name}] {result.action}")
        for step in result.steps:
            print(f"      {step.action:<9} {step.detail}")
    print()

    print("6. Delta")
    print(
        f"   correct:          {base_correct}/{len(queries)} -> "
        f"{rag_correct}/{len(queries)}"
    )
    print(
        f"   grounded correct: {base_grounded}/{len(queries)} -> "
        f"{rag_grounded}/{len(queries)}"
    )
    print(
        f"   unsupported:      {base_unsupported}/{len(queries)} -> "
        f"{rag_unsupported}/{len(queries)}"
    )
    print(
        f"   wrong:            {base_wrong}/{len(queries)} -> "
        f"{rag_wrong}/{len(queries)}"
    )
    print(
        f"   abstained:        {0}/{len(queries)} -> "
        f"{rag_abstain}/{len(queries)}"
    )
    print(
        f"   retrieval calls:  {base_retrieval} -> {rag_retrieval}"
    )
    print(
        f"   context tokens:   {base_tokens / len(queries):.1f} -> "
        f"{rag_tokens / len(queries):.1f} per query"
    )
    print()

    print("7. Cost and latency")
    print(
        f"   always-retrieve: ${base_cost:.4f} total, "
        f"${base_cost / max(1, base_correct):.4f}/correct, "
        f"{base_ms / len(queries):.0f} ms/query"
    )
    print(
        f"   self-rag:        ${rag_cost:.4f} total, "
        f"${rag_cost / max(1, rag_correct):.4f}/correct, "
        f"{rag_ms / len(queries):.0f} ms/query"
    )
    print()

    print("8. When self-critique flips an answer to abstention")
    print("   - the model knows a fact but no retrieved passage supports it")
    print("   - the question has no answer in the corpus")
    print("   - the passage is relevant but the answer shape does not match")
    print("   - the answer would be useful but is only partially supported")
    print("   The flip is the point: an unsupported true answer is still a")
    print("   grounding failure, and a confident wrong answer is worse.")
    print()

    print("9. What Self-RAG does not fix")
    print("   - a retrieval corpus that is missing the needed document")
    print("   - a critique model that shares the generator's blind spots")
    print("   - a query that is ambiguous about what the user wants")
    print("   - multi-hop answers that need several passages and a plan")
    print("   - latency-sensitive products that cannot afford extra tokens")
    print()
    print("=" * 78)

    return {
        "chunks": chunks,
        "queries": queries,
        "baseline": baseline,
        "self_rag": self_rag,
        "base_correct": base_correct,
        "base_grounded": base_grounded,
        "base_unsupported": base_unsupported,
        "base_wrong": base_wrong,
        "rag_correct": rag_correct,
        "rag_grounded": rag_grounded,
        "rag_unsupported": rag_unsupported,
        "rag_wrong": rag_wrong,
        "rag_abstain": rag_abstain,
        "base_retrieval": base_retrieval,
        "rag_retrieval": rag_retrieval,
        "base_tokens": base_tokens,
        "rag_tokens": rag_tokens,
        "base_cost": base_cost,
        "rag_cost": rag_cost,
        "base_ms": base_ms,
        "rag_ms": rag_ms,
        "flips": flips,
    }


def main() -> None:
    run_lab()


if __name__ == "__main__":
    main()
