"""Topic 34e - Corrective RAG (CRAG) lab.

A plain RAG pipeline retrieves top-k chunks and hands them to generation.  A
corrective pipeline adds a grade gate:

    retrieve -> grade each chunk -> correct / ambiguous / incorrect
             -> use, refine, rewrite and re-retrieve, or fall back to web

This lab implements that loop offline and deterministically.  Retrieval is BM25,
the grader is a lexical relevance proxy, the rewriter is a synonym expander, and
"web search" is a second small corpus.  None of these is a model call; the point
is to isolate the control flow and measure what the gate buys and costs.

The corpus is deliberately mixed:

* easy queries that plain retrieval already answers;
* vocabulary-mismatch queries where the user's words do not match the document;
* an out-of-corpus query that needs the web fallback;
* an ambiguous query that needs evidence from two internal chunks;
* an unanswerable query that should end in abstention.

Run:

    python crag_lab.py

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
    source: str = "internal"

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
    expected_chunk: str
    kind: str


@dataclass(frozen=True)
class Grade:
    chunk: Chunk
    score: float
    coverage: float
    phrase_hits: int
    label: str


@dataclass
class Step:
    action: str
    detail: str
    chunks: tuple[Chunk, ...] = ()
    tokens: int = 0


@dataclass
class PipelineResult:
    name: str
    query: EvalQuery
    action: str
    context: str
    context_tokens: int
    answer_ok: bool
    abstained: bool
    used_web: bool
    rewrites: int
    grades: list[Grade] = field(default_factory=list)
    steps: list[Step] = field(default_factory=list)
    relevant_tokens: int = 0

    @property
    def precision(self) -> float:
        if self.context_tokens == 0:
            return 0.0
        return self.relevant_tokens / self.context_tokens


# ---------------------------------------------------------------------------
# Corpus
# ---------------------------------------------------------------------------


def _chunks(documents: list[Document], source: str) -> list[Chunk]:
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
                    source=source,
                )
            )
    return chunks


def build_internal_documents() -> list[Document]:
    return [
        Document(
            "acme-policy",
            "ACME Platform Policy",
            (
                Section(
                    "Incident Severity",
                    "SEV1 incidents page the primary on-call immediately. The "
                    "response target is 15 minutes. The incident commander opens "
                    "a bridge within 10 minutes. SEV2 incidents page the "
                    "secondary on-call and the response target is 60 minutes.",
                ),
                Section(
                    "Data Retention",
                    "Audit logs are kept for 7 years. Application logs are kept "
                    "for 90 days. Debug logs are kept for 30 days. Access logs "
                    "are kept for 1 year. Legal holds override every retention "
                    "period.",
                ),
                Section(
                    "Vendor Approval",
                    "New vendors require a security review before onboarding. "
                    "The review covers SOC 2 evidence, data residency, and "
                    "subprocessors. High-risk vendors also require a penetration "
                    "test. Contracts must include a 30-day termination clause.",
                ),
            ),
        ),
        Document(
            "acme-runbook",
            "ACME SRE Runbook",
            (
                Section(
                    "Backups",
                    "Backups are encrypted with AES-256 at rest. Full backups run "
                    "nightly and restore drills run monthly. The recovery point "
                    "objective is 4 hours. The recovery time objective is 1 hour. "
                    "Backup keys rotate every 90 days.",
                ),
                Section(
                    "Privileged Access",
                    "Privileged access is reviewed quarterly by the security "
                    "team. Temporary exceptions expire after 30 days and require "
                    "manager approval. All privileged sessions require MFA and "
                    "are recorded.",
                ),
                Section(
                    "On-Call Handoff",
                    "Handoff happens every Monday at 09:00 UTC. The outgoing "
                    "engineer updates the runbook and files open incidents. The "
                    "incoming engineer acknowledges the pager within 5 minutes.",
                ),
            ),
        ),
        Document(
            "acme-security",
            "ACME Security Standard",
            (
                Section(
                    "Encryption",
                    "Data is encrypted with TLS 1.3 in transit and AES-256 at "
                    "rest. KMS keys rotate every 90 days. Customer-managed keys "
                    "are available for enterprise accounts.",
                ),
                Section(
                    "Access Review",
                    "Access reviews happen quarterly. Managers approve every "
                    "entitlement. Orphaned accounts are disabled within 24 hours.",
                ),
                Section(
                    "Incident Communications",
                    "The status page is updated within 30 minutes of a "
                    "customer-visible incident. Customer notice is sent within 72 "
                    "hours. The communications lead owns the incident channel.",
                ),
            ),
        ),
    ]


def build_web_documents() -> list[Document]:
    return [
        Document(
            "web-gdpr",
            "EU Data Transfer Guide",
            (
                Section(
                    "Transfer Mechanisms",
                    "Cross-border transfers from the EU rely on Standard "
                    "Contractual Clauses or an adequacy decision. The data "
                    "protection officer maintains the transfer register.",
                ),
            ),
        ),
        Document(
            "web-soc2",
            "SOC 2 Evidence Guide",
            (
                Section(
                    "Evidence",
                    "A SOC 2 report covers security, availability, and "
                    "confidentiality controls. Vendors provide the report under "
                    "NDA and bridge letters for gaps.",
                ),
            ),
        ),
        Document(
            "web-identity",
            "Identity Review Guide",
            (
                Section(
                    "Reviews",
                    "Quarterly access reviews compare entitlements with the "
                    "role catalog. Managers attest to each entitlement.",
                ),
            ),
        ),
    ]


def build_corpus() -> tuple[list[Chunk], list[Chunk]]:
    internal = _chunks(build_internal_documents(), "internal")
    web = _chunks(build_web_documents(), "web")
    return internal, web


# ---------------------------------------------------------------------------
# Text utilities and BM25
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "a an the is are was were be been being of to in on for and or with by from "
    "as at it its this that these those what which who whom how when where why "
    "do does did must should can could we our you your they their".split()
)

_SYNONYMS = {
    "tell": ("notify", "notice"),
    "notify": ("notice", "tell"),
    "customers": ("customer",),
    "customer": ("customers",),
    "outage": ("incident",),
    "incident": ("outage",),
    "quickly": ("within", "hours"),
    "fast": ("within", "minutes"),
    "gdpr": ("data", "protection", "transfer", "eu"),
    "transfer": ("cross-border", "mechanism"),
    "mechanism": ("clauses", "adequacy"),
    "soc": ("soc2",),
    "gaps": ("bridge", "letters"),
    "gap": ("bridge", "letter"),
    "vendor": ("vendors",),
    "vendors": ("vendor",),
    "access": ("entitlement", "review"),
    "requirements": ("review", "approve"),
    "keys": ("kms", "rotate"),
    "rotate": ("rotation", "kms"),
    "approves": ("approval", "manager"),
    "approval": ("approve", "manager"),
    "team": ("security", "managers"),
    "last": ("expire", "days"),
}


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def content_terms(text: str) -> list[str]:
    return [term for term in tokenize(text) if term not in _STOP]


def stem(term: str) -> str:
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
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.tokens = [tokenize(text) for text in texts]
        self.avgdl = sum(len(tokens) for tokens in self.tokens) / max(
            1, len(self.tokens)
        )
        self.df: Counter[str] = Counter()
        for tokens in self.tokens:
            self.df.update(set(tokens))
        self.N = len(texts)
        self.k1 = k1
        self.b = b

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
            denom = tf[term] + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            total += idf * tf[term] * (self.k1 + 1) / denom
        return total

    def rank(self, query: str) -> list[int]:
        return sorted(
            range(self.N), key=lambda index: (-self.score(query, index), index)
        )


def retrieve(
    chunks: list[Chunk], query: str, k: int = 3
) -> list[tuple[Chunk, float]]:
    index = BM25([chunk.index_text for chunk in chunks])
    ranking = index.rank(query)
    return [(chunks[position], index.score(query, position)) for position in ranking[:k]]


# ---------------------------------------------------------------------------
# Relevance grading
# ---------------------------------------------------------------------------


def grade_chunk(chunk: Chunk, query: str, score: float) -> Grade:
    """Lexical proxy for a relevance grader.

    A real CRAG grader is a small cross-encoder or an LLM prompt that returns
    correct / ambiguous / incorrect.  This proxy uses the same three labels and
    the same decision boundary shape:

    * coverage: fraction of query content terms present in the chunk;
    * phrase hits: adjacent query bigrams present in the chunk;
    * score: BM25, used only for ordering and tie-breaking.

    It is intentionally imperfect.  The lab's point is the control flow, not a
    claim that lexical overlap equals relevance.
    """
    query_terms = content_terms(query)
    if not query_terms:
        return Grade(chunk, score, 0.0, 0, "incorrect")
    chunk_terms = stem_set(tokenize(chunk.index_text))
    matched = sum(1 for term in query_terms if stem(term) in chunk_terms)
    coverage = matched / len(query_terms)

    words = tokenize(chunk.index_text)
    normalized = " " + " ".join(words) + " "
    query_words = tokenize(query)
    phrase_hits = 0
    for left, right in zip(query_words, query_words[1:]):
        if f" {left} {right} " in normalized:
            phrase_hits += 1

    if coverage >= 0.60 or (coverage >= 0.50 and phrase_hits >= 1):
        label = "correct"
    elif coverage >= 0.25:
        label = "ambiguous"
    else:
        label = "incorrect"
    return Grade(chunk, score, coverage, phrase_hits, label)


def grade_all(
    hits: list[tuple[Chunk, float]], query: str
) -> list[Grade]:
    return [grade_chunk(chunk, query, score) for chunk, score in hits]


# ---------------------------------------------------------------------------
# Corrective actions
# ---------------------------------------------------------------------------


def rewrite_query(query: str) -> str:
    """Deterministic synonym substitution.

    A real rewriter is an LLM prompt or a learned query expansion model.  This
    stand-in replaces known terms with domain alternatives, then deduplicates.
    It is deliberately conservative: it never invents an answer, only another
    way to ask the question.  Replacing rather than appending keeps the
    rewritten query's term count stable, which matters because the grader
    measures coverage against that query.
    """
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


def split_sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part.strip()]


def sentence_score(sentence: str, query: str) -> float:
    terms = stem_set(content_terms(query))
    sentence_terms = stem_set(tokenize(sentence))
    overlap = len(terms & sentence_terms)
    if overlap == 0:
        return 0.0
    numbers = len(re.findall(r"\b\d+\b", sentence))
    acronyms = len(re.findall(r"\b[A-Z]{2,}\b", sentence))
    return overlap + 0.5 * numbers + 0.5 * acronyms


def refine(
    chunks: list[Chunk], query: str, token_budget: int = 120
) -> tuple[str, int, int]:
    """Decompose retrieved chunks into sentences, keep the relevant strips.

    This is CRAG's "decompose then recompose" step in miniature.  The returned
    text is the evidence context, not a generated answer.
    """
    scored: list[tuple[float, int, int, str]] = []
    for chunk_index, chunk in enumerate(chunks):
        for sentence_index, sentence in enumerate(split_sentences(chunk.text)):
            score = sentence_score(sentence, query)
            if score > 0:
                scored.append((score, chunk_index, sentence_index, sentence))
    if not scored:
        return "", 0, 0
    scored.sort(key=lambda item: (-item[0], item[1], item[2]))
    kept: list[tuple[int, int, str]] = []
    used = 0
    for _, chunk_index, sentence_index, sentence in scored:
        cost = len(sentence.split())
        if used + cost > token_budget and kept:
            continue
        kept.append((chunk_index, sentence_index, sentence))
        used += cost
    kept.sort(key=lambda item: (item[0], item[1]))
    text = " ".join(sentence for _, _, sentence in kept)
    relevant = sum(
        1
        for sentence in split_sentences(text)
        if sentence_score(sentence, query) > 0
    )
    return text, len(text.split()), relevant


def sufficiency(text: str, query: str, threshold: float = 0.60) -> bool:
    """Can the refined internal evidence plausibly answer the rewritten query?

    This is the gate that decides between "use ambiguous internal evidence" and
    "go to the web".  It is a coverage check, not a correctness check.
    """
    terms = stem_set(content_terms(query))
    if not terms:
        return False
    present = stem_set(tokenize(text))
    return len(terms & present) / len(terms) >= threshold


# ---------------------------------------------------------------------------
# Query set
# ---------------------------------------------------------------------------


def build_queries() -> list[EvalQuery]:
    return [
        EvalQuery(
            "sev1-target",
            "What is the SEV1 response target?",
            ("15 minutes",),
            "acme-policy::incident-severity",
            "easy",
        ),
        EvalQuery(
            "backup-rpo",
            "What is the backup recovery point objective?",
            ("4 hours",),
            "acme-runbook::backups",
            "easy",
        ),
        EvalQuery(
            "vendor-soc2",
            "Which vendor evidence is required for SOC 2?",
            ("SOC 2 evidence",),
            "acme-policy::vendor-approval",
            "easy",
        ),
        EvalQuery(
            "audit-retention",
            "How long are audit logs retained?",
            ("7 years",),
            "acme-policy::data-retention",
            "easy",
        ),
        EvalQuery(
            "mfa",
            "Do privileged sessions require MFA?",
            ("MFA",),
            "acme-runbook::privileged-access",
            "easy",
        ),
        EvalQuery(
            "key-rotation",
            "How often do we rotate the encryption keys?",
            ("90 days",),
            "acme-security::encryption",
            "easy",
        ),
        EvalQuery(
            "exception-approval",
            "Which team approves temporary privileged access exceptions and how long do they last?",
            ("manager approval", "30 days"),
            "acme-runbook::privileged-access",
            "easy",
        ),
        EvalQuery(
            "access-requirements",
            "What are the access requirements?",
            ("MFA", "Managers approve"),
            "acme-runbook::privileged-access",
            "ambiguous",
        ),
        EvalQuery(
            "customer-notice",
            "How quickly must we tell customers about an outage?",
            ("72 hours",),
            "acme-security::incident-communications",
            "weak",
        ),
        EvalQuery(
            "gdpr-transfer",
            "What is the GDPR data transfer mechanism for EU customers?",
            ("Standard Contractual Clauses",),
            "web-gdpr::transfer-mechanisms",
            "out-of-corpus",
        ),
        EvalQuery(
            "soc2-gaps",
            "What does a vendor provide when their SOC 2 report has gaps?",
            ("bridge letters",),
            "web-soc2::evidence",
            "out-of-corpus",
        ),
        EvalQuery(
            "unanswerable",
            "What is the CEO home address?",
            ("home address",),
            "",
            "unanswerable",
        ),
    ]


def answer_ok(context: str, required: tuple[str, ...]) -> bool:
    low = context.lower()
    return bool(required) and all(fact.lower() in low for fact in required)


def required_token_count(context: str, required: tuple[str, ...]) -> int:
    """Evaluation-only precision: tokens in sentences that carry a required fact.

    The pipeline never sees ``required``; this is how the lab scores whether the
    returned context is on target.
    """
    if not context or not required:
        return 0
    total = 0
    for sentence in split_sentences(context):
        low = sentence.lower()
        if any(fact.lower() in low for fact in required):
            total += len(sentence.split())
    return total


# ---------------------------------------------------------------------------
# Pipelines
# ---------------------------------------------------------------------------


def plain_pipeline(
    query: EvalQuery, internal: list[Chunk], k: int = 3
) -> PipelineResult:
    hits = retrieve(internal, query.query, k)
    context = " ".join(chunk.text for chunk, _ in hits)
    return PipelineResult(
        name="plain",
        query=query,
        action="retrieve",
        context=context,
        context_tokens=len(context.split()),
        answer_ok=answer_ok(context, query.required),
        abstained=False,
        used_web=False,
        rewrites=0,
        grades=grade_all(hits, query.query),
        steps=[
            Step(
                "retrieve",
                f"top {len(hits)} internal chunks",
                tuple(chunk for chunk, _ in hits),
                len(context.split()),
            )
        ],
    )


def corrective_pipeline(
    query: EvalQuery,
    internal: list[Chunk],
    web: list[Chunk],
    retrieve_k: int = 5,
) -> PipelineResult:
    steps: list[Step] = []
    rewrites = 0
    used_web = False

    hits = retrieve(internal, query.query, retrieve_k)
    grades = grade_all(hits, query.query)
    steps.append(
        Step(
            "retrieve",
            f"top {len(hits)} internal chunks",
            tuple(chunk for chunk, _ in hits),
            sum(chunk.tokens for chunk, _ in hits),
        )
    )
    steps.append(
        Step(
            "grade",
            ", ".join(f"{grade.label}:{grade.chunk.chunk_id}" for grade in grades),
        )
    )

    correct = [grade for grade in grades if grade.label == "correct"]
    ambiguous = [grade for grade in grades if grade.label == "ambiguous"]

    if correct:
        text, tokens, relevant = refine([grade.chunk for grade in correct], query.query)
        steps.append(Step("refine", f"{len(correct)} correct chunks", (), tokens))
        return _finish(
            "use_internal", query, text, tokens, relevant, False, 0, grades, steps
        )

    rewritten = rewrite_query(query.query)
    if rewritten != query.query:
        rewrites = 1
        hits2 = retrieve(internal, rewritten, retrieve_k)
        grades2 = grade_all(hits2, rewritten)
        steps.append(
            Step(
                "rewrite",
                f"expanded query: {rewritten}",
                tuple(chunk for chunk, _ in hits2),
                sum(chunk.tokens for chunk, _ in hits2),
            )
        )
        steps.append(
            Step(
                "grade",
                ", ".join(
                    f"{grade.label}:{grade.chunk.chunk_id}" for grade in grades2
                ),
            )
        )
        correct2 = [grade for grade in grades2 if grade.label == "correct"]
        ambiguous2 = [grade for grade in grades2 if grade.label == "ambiguous"]
        if correct2:
            selected2 = _dedupe_grades(correct2 + ambiguous2)
            text, tokens, relevant = refine(
                [grade.chunk for grade in selected2],
                query.query + " " + rewritten,
            )
            steps.append(
                Step(
                    "refine",
                    f"{len(correct2)} correct + {len(ambiguous2)} ambiguous chunks after rewrite",
                    (),
                    tokens,
                )
            )
            return _finish(
                "rewrite_internal",
                query,
                text,
                tokens,
                relevant,
                False,
                rewrites,
                grades + grades2,
                steps,
            )
        ambiguous = _dedupe_grades(ambiguous + ambiguous2)
    else:
        steps.append(Step("rewrite", "no synonyms; query unchanged"))

    if ambiguous:
        text, tokens, relevant = refine(
            [grade.chunk for grade in ambiguous],
            query.query + " " + rewritten,
        )
        steps.append(
            Step(
                "combine",
                f"{len(ambiguous)} ambiguous chunks",
                tuple(grade.chunk for grade in ambiguous),
                tokens,
            )
        )
        if text and sufficiency(text, rewritten):
            steps.append(Step("suffice", "ambiguous evidence passed coverage gate"))
            return _finish(
                "use_ambiguous",
                query,
                text,
                tokens,
                relevant,
                False,
                rewrites,
                grades,
                steps,
            )
        steps.append(Step("suffice", "ambiguous evidence failed coverage gate"))
    else:
        text, tokens, relevant = "", 0, 0

    web_hits = retrieve(web, rewritten, 3)
    web_grades = grade_all(web_hits, rewritten)
    used_web = True
    steps.append(
        Step(
            "web",
            f"top {len(web_hits)} web chunks",
            tuple(chunk for chunk, _ in web_hits),
            sum(chunk.tokens for chunk, _ in web_hits),
        )
    )
    steps.append(
        Step(
            "grade",
            ", ".join(
                f"{grade.label}:{grade.chunk.chunk_id}" for grade in web_grades
            ),
        )
    )
    web_correct = [grade for grade in web_grades if grade.label == "correct"]
    if web_correct:
        web_text, web_tokens, web_relevant = refine(
            [grade.chunk for grade in web_correct], rewritten
        )
        steps.append(
            Step("refine", f"{len(web_correct)} correct web chunks", (), web_tokens)
        )
        return _finish(
            "web_fallback",
            query,
            web_text,
            web_tokens,
            web_relevant,
            True,
            rewrites,
            grades + web_grades,
            steps,
        )

    steps.append(Step("abstain", "no sufficient internal or web evidence"))
    return PipelineResult(
        name="corrective",
        query=query,
        action="abstain",
        context="",
        context_tokens=0,
        answer_ok=False,
        abstained=True,
        used_web=True,
        rewrites=rewrites,
        grades=grades + web_grades,
        steps=steps,
        relevant_tokens=0,
    )


def _dedupe_grades(grades: list[Grade]) -> list[Grade]:
    seen: set[str] = set()
    out: list[Grade] = []
    for grade in grades:
        if grade.chunk.chunk_id in seen:
            continue
        seen.add(grade.chunk.chunk_id)
        out.append(grade)
    return out


def _finish(
    action: str,
    query: EvalQuery,
    text: str,
    tokens: int,
    relevant: int,
    used_web: bool,
    rewrites: int,
    grades: list[Grade],
    steps: list[Step],
) -> PipelineResult:
    return PipelineResult(
        name="corrective",
        query=query,
        action=action,
        context=text,
        context_tokens=tokens,
        answer_ok=answer_ok(text, query.required),
        abstained=False,
        used_web=used_web,
        rewrites=rewrites,
        grades=grades,
        steps=steps,
        relevant_tokens=relevant,
    )


# ---------------------------------------------------------------------------
# Cost model
# ---------------------------------------------------------------------------

GRADE_COST = 0.00001  # per chunk, proxy for a small cross-encoder
GRADE_MS = 6.0
REWRITE_COST = 0.0002  # per rewrite call
REWRITE_MS = 90.0
WEB_COST = 0.004  # per web search call
WEB_MS = 500.0
GEN_COST_PER_1K = 0.002
GEN_MS_PER_TOKEN = 0.02


@dataclass
class Cost:
    retrieval: float = 0.0
    grading: float = 0.0
    rewriting: float = 0.0
    web: float = 0.0
    generation: float = 0.0
    latency_ms: float = 0.0

    @property
    def total(self) -> float:
        return self.retrieval + self.grading + self.rewriting + self.web + self.generation


def estimate_cost(result: PipelineResult) -> Cost:
    cost = Cost()
    for step in result.steps:
        if step.action == "retrieve":
            cost.retrieval += 0.00005
            cost.latency_ms += 8.0
        elif step.action == "grade":
            count = len([part for part in step.detail.split(",") if part.strip()])
            cost.grading += count * GRADE_COST
            cost.latency_ms += count * GRADE_MS
        elif step.action == "rewrite" and "unchanged" not in step.detail:
            cost.rewriting += REWRITE_COST
            cost.latency_ms += REWRITE_MS
        elif step.action == "web":
            cost.web += WEB_COST
            cost.latency_ms += WEB_MS
        elif step.action in ("refine", "combine"):
            cost.latency_ms += 4.0
    cost.generation = result.context_tokens / 1000 * GEN_COST_PER_1K
    cost.latency_ms += result.context_tokens * GEN_MS_PER_TOKEN
    return cost


# ---------------------------------------------------------------------------
# Lab report
# ---------------------------------------------------------------------------


def _print_query_result(result: PipelineResult) -> None:
    status = "ABSTAIN" if result.abstained else ("OK" if result.answer_ok else "WRONG")
    print(
        f"   {result.query.name:<22} {result.action:<18} {status:<8} "
        f"tok={result.context_tokens:>4} precision={result.precision:.2f}"
    )


def run_lab() -> dict[str, object]:
    internal, web = build_corpus()
    queries = build_queries()

    plain = [plain_pipeline(query, internal) for query in queries]
    corrective = [corrective_pipeline(query, internal, web) for query in queries]
    for result in plain + corrective:
        result.relevant_tokens = required_token_count(
            result.context, result.query.required
        )

    plain_correct = sum(1 for result in plain if result.answer_ok)
    corr_correct = sum(1 for result in corrective if result.answer_ok)
    corr_abstain = sum(1 for result in corrective if result.abstained)
    plain_tokens = sum(result.context_tokens for result in plain)
    corr_tokens = sum(result.context_tokens for result in corrective)
    plain_precision = sum(result.precision for result in plain) / len(plain)
    corr_precision = sum(result.precision for result in corrective) / len(corrective)
    plain_cost = sum(estimate_cost(result).total for result in plain)
    corr_cost = sum(estimate_cost(result).total for result in corrective)
    plain_ms = sum(estimate_cost(result).latency_ms for result in plain)
    corr_ms = sum(estimate_cost(result).latency_ms for result in corrective)
    rewrites = sum(result.rewrites for result in corrective)
    web_calls = sum(1 for result in corrective if result.used_web)

    weak_names = {query.name for query in queries if query.kind != "easy"}
    plain_weak = [result for result in plain if result.query.name in weak_names]
    corr_weak = [result for result in corrective if result.query.name in weak_names]
    plain_weak_correct = sum(1 for result in plain_weak if result.answer_ok)
    corr_weak_correct = sum(1 for result in corr_weak if result.answer_ok)
    plain_weak_cost = sum(estimate_cost(result).total for result in plain_weak)
    corr_weak_cost = sum(estimate_cost(result).total for result in corr_weak)

    grade_counts: Counter[str] = Counter()
    for result in corrective:
        for grade in result.grades:
            grade_counts[grade.label] += 1
    grade_calls = sum(
        len([part for part in step.detail.split(",") if part.strip()])
        for result in corrective
        for step in result.steps
        if step.action == "grade"
    )

    print("=" * 78)
    print("TOPIC 34e - CORRECTIVE RAG LAB")
    print("=" * 78)
    print()

    print("1. Corpus and query mix")
    print(f"   internal chunks: {len(internal)}")
    print(f"   web chunks:      {len(web)}")
    print(f"   queries:         {len(queries)}")
    kinds = Counter(query.kind for query in queries)
    print(f"   query kinds:     {dict(kinds)}")
    print()

    print("2. Plain pipeline baseline")
    for result in plain:
        _print_query_result(result)
    print(
        f"   correct: {plain_correct}/{len(queries)}, "
        f"avg context tokens: {plain_tokens / len(queries):.1f}, "
        f"avg precision: {plain_precision:.2f}"
    )
    print()

    print("3. Corrective pipeline")
    for result in corrective:
        _print_query_result(result)
    print(
        f"   correct: {corr_correct}/{len(queries)}, abstained: {corr_abstain}, "
        f"avg context tokens: {corr_tokens / len(queries):.1f}, "
        f"avg precision: {corr_precision:.2f}"
    )
    print(f"   grade labels: {dict(grade_counts)}")
    print(
        f"   grade calls: {grade_calls}, rewrites: {rewrites}, "
        f"web calls: {web_calls}"
    )
    print()

    print("4. Corrective path traces")
    for name in ("customer-notice", "access-requirements", "gdpr-transfer", "soc2-gaps"):
        result = next(item for item in corrective if item.query.name == name)
        print(f"   [{name}] {result.action}")
        for step in result.steps:
            detail = step.detail
            if len(detail) > 100:
                detail = detail[:97] + "..."
            print(f"      {step.action:<9} {detail}")
    print()

    print("5. Delta and token efficiency")
    print(
        f"   answers:    {plain_correct}/{len(queries)} -> "
        f"{corr_correct}/{len(queries)} (+{corr_correct - plain_correct})"
    )
    print(
        f"   tokens:     {plain_tokens / len(queries):.1f} -> "
        f"{corr_tokens / len(queries):.1f} per query"
    )
    print(
        f"   tokens per correct answer: "
        f"{plain_tokens / max(1, plain_correct):.1f} -> "
        f"{corr_tokens / max(1, corr_correct):.1f}"
    )
    print(
        f"   precision:  {plain_precision:.2f} -> {corr_precision:.2f}"
    )
    print(
        f"   weak tail ({len(weak_names)} queries): "
        f"{plain_weak_correct}/{len(weak_names)} -> "
        f"{corr_weak_correct}/{len(weak_names)} correct"
    )
    print()

    print("6. Cost and latency")
    print(
        f"   plain:      ${plain_cost:.4f} total, "
        f"${plain_cost / max(1, plain_correct):.4f}/correct, "
        f"{plain_ms / len(queries):.0f} ms/query"
    )
    print(
        f"   corrective: ${corr_cost:.4f} total, "
        f"${corr_cost / max(1, corr_correct):.4f}/correct, "
        f"{corr_ms / len(queries):.0f} ms/query"
    )
    print(
        f"   extra cost per additional correct answer: "
        f"${(corr_cost - plain_cost) / max(1, corr_correct - plain_correct):.4f}"
    )
    print(
        f"   weak tail cost: ${plain_weak_cost:.4f} -> ${corr_weak_cost:.4f} "
        f"for +{corr_weak_correct - plain_weak_correct} correct"
    )
    print(
        f"   weak tail extra cost per additional correct answer: "
        f"${(corr_weak_cost - plain_weak_cost) / max(1, corr_weak_correct - plain_weak_correct):.4f}"
    )
    print()

    print("7. When the fallback earns its cost")
    print("   - the query mix has a weak tail (paraphrase, acronyms, new topics)")
    print("   - a wrong answer is expensive (compliance, incident, money)")
    print("   - the grader is cheap relative to generation")
    print("   - the web corpus is trustworthy and citable")
    print("   - the gate can abstain instead of inventing")
    print("   It does not earn its cost when retrieval is already strong and")
    print("   the extra grade/rewrite/web latency dominates the user experience.")
    print()

    print("8. What corrective RAG does not fix")
    print("   - a grader that is wrong in the same direction as retrieval")
    print("   - a rewriter that drifts from the user's intent")
    print("   - a web fallback with no trustworthy source")
    print("   - generation errors after good evidence is found")
    print("   - multi-hop questions that need evidence no single chunk contains")
    print()
    print("=" * 78)

    return {
        "internal": internal,
        "web": web,
        "queries": queries,
        "plain": plain,
        "corrective": corrective,
        "plain_correct": plain_correct,
        "corrective_correct": corr_correct,
        "corrective_abstain": corr_abstain,
        "plain_tokens": plain_tokens,
        "corrective_tokens": corr_tokens,
        "plain_cost": plain_cost,
        "corrective_cost": corr_cost,
        "plain_ms": plain_ms,
        "corrective_ms": corr_ms,
        "grade_counts": grade_counts,
        "grade_calls": grade_calls,
        "weak_names": weak_names,
        "plain_weak_correct": plain_weak_correct,
        "corrective_weak_correct": corr_weak_correct,
        "plain_weak_cost": plain_weak_cost,
        "corrective_weak_cost": corr_weak_cost,
    }


def main() -> None:
    run_lab()


if __name__ == "__main__":
    main()
