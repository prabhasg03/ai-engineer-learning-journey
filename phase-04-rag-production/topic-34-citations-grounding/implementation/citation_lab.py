"""Topic 34 - citations and grounding: verify the span, not the vibe.

The lab has five parts:

1. ``Doc`` / ``Span`` / ``Citation`` - offsets are the contract. A citation is
   valid only if the quoted text is exactly the source slice at those offsets.

2. ``support_score`` - a hand-written entailment proxy. It checks content
   coverage, numeric agreement, quantifier polarity, negation polarity, and
   entity overlap. It is not an NLI model; it is the smallest thing that
   catches the failures a demo can hide: a swapped number, a flipped negation,
   a universal claim cited to an exception.

3. ``audit_answer`` - claim-level citation precision/recall plus a
   faithfulness probe. The probe asks the question output-level checks cannot:
   *if the cited evidence were removed, would the same claim still be
   generated?* A claim that survives removal came from parametric memory and
   was cited after the fact.

4. ``find_counter_evidence`` - cherry-picking detection. A cited span can
   support a claim while another span in the same document contradicts it.

5. ``decide`` - abstention as a designed outcome. Weak evidence returns
   ABSTAIN, mixed evidence returns PARTIAL, and only fully supported, faithful
   claims return ANSWER.

Everything is offline and deterministic. The scores are properties of this
fixture, not a claim about any hosted NLI or citation API.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+(?:[-./][A-Za-z0-9_]+)*")
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]?")

STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "if", "then", "of", "to", "in",
        "on", "at", "by", "for", "with", "from", "as", "is", "are", "was",
        "were", "be", "been", "being", "do", "does", "did", "have", "has",
        "had", "i", "you", "it", "we", "they", "he", "she", "my", "our",
        "your", "their", "this", "that", "these", "those", "what", "which",
        "who", "how", "many", "much", "can", "could", "should", "would",
        "will", "there", "here", "when", "where", "why", "per", "via",
    }
)

# Words that carry a claim but do not identify an entity. They are excluded
# from the entity-overlap test so "30 days" and "7 days" are not treated as
# evidence that two sentences are about the same subject.
GENERIC = frozenset(
    {
        "accepted", "accept", "available", "issued", "retained", "within",
        "days", "day", "hours", "hour", "minutes", "minute", "requests",
        "request", "business", "plan", "plans", "standard", "original",
        "customer", "customers", "system", "data", "document", "documents",
        "company", "service", "services", "product", "products", "item",
        "items", "time", "times", "after", "before", "during", "more", "most",
        "less", "only", "every", "all", "any", "not", "no", "never", "without",
    }
)

NEGATION_CUES = frozenset({"not", "no", "never", "without", "cannot", "excluded", "excludes", "unavailable"})
RESTRICTIVE_CUES = frozenset({"only", "except", "excluding", "unless"})
UNIVERSAL_CUES = frozenset({"every", "all", "always", "any"})


def tokenize(text: str) -> list[str]:
    return [match.group(0).lower() for match in _TOKEN_RE.finditer(text)]


def content_terms(text: str) -> list[str]:
    return [token for token in tokenize(text) if token not in STOPWORDS]


def entity_terms(text: str) -> set[str]:
    return {token for token in content_terms(text) if token not in GENERIC and not token.isdigit()}


def numbers(text: str) -> set[str]:
    return set(_NUMBER_RE.findall(text))


# ---------------------------------------------------------------------------
# 1. Documents, spans, citations
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Doc:
    doc_id: str
    title: str
    text: str

    def slice(self, start: int, end: int) -> str:
        if start < 0 or end > len(self.text) or start >= end:
            raise ValueError("span out of bounds")
        return self.text[start:end]

    def span_of(self, needle: str) -> "Span":
        start = self.text.find(needle)
        if start < 0:
            raise ValueError(f"not in document: {needle!r}")
        return Span(self.doc_id, start, start + len(needle), needle)

    def sentences(self) -> list["Span"]:
        spans: list[Span] = []
        for match in _SENTENCE_RE.finditer(self.text):
            raw = match.group(0)
            stripped = raw.strip()
            if not stripped:
                continue
            start = match.start() + raw.index(stripped)
            spans.append(Span(self.doc_id, start, start + len(stripped), stripped))
        return spans


@dataclass(frozen=True)
class Span:
    doc_id: str
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class Citation:
    doc_id: str
    start: int
    end: int
    quoted_text: str


@dataclass(frozen=True)
class Claim:
    claim_id: str
    text: str
    citations: tuple[Citation, ...]
    expected: str = "SUPPORTS"


DOCS: dict[str, Doc] = {
    "returns": Doc(
        "returns",
        "Returns Handbook",
        "Standard returns are accepted within 30 days in original packaging. "
        "Phones have a 7 day return window and must have activation lock removed. "
        "Refunds are issued to the original payment method within 5 business days.",
    ),
    "api": Doc(
        "api",
        "API Reference",
        "ERR_42P01 means the relation does not exist. "
        "The public API allows 600 requests per minute per key. "
        "Retries should use exponential backoff and jitter.",
    ),
    "security": Doc(
        "security",
        "Security Policy",
        "Signing certificates rotate every 90 days. "
        "SSO via SAML is available on the Enterprise plan only. "
        "Audit logs are retained for 400 days.",
    ),
    "billing": Doc(
        "billing",
        "Billing Guide",
        "Annual plans are refunded pro rata within the first 14 days. "
        "Enterprise invoices are net 30.",
    ),
    "incident": Doc(
        "incident",
        "Incident 2026-014",
        "Incident 2026-014 deleted 12 hours of audit logs for three EU tenants. "
        "The root cause was a timezone bug in the partition dropper.",
    ),
}


def _cite(doc_id: str, needle: str) -> Citation:
    span = DOCS[doc_id].span_of(needle)
    return Citation(doc_id, span.start, span.end, needle)


CLAIMS: tuple[Claim, ...] = (
    Claim(
        "c-supported",
        "Standard returns are accepted within 30 days.",
        (_cite("returns", "Standard returns are accepted within 30 days in original packaging."),),
        "SUPPORTS",
    ),
    Claim(
        "c-phone",
        "Phones must have activation lock removed.",
        (_cite("returns", "Phones have a 7 day return window and must have activation lock removed."),),
        "SUPPORTS",
    ),
    Claim(
        "c-number",
        "Refunds are issued within 10 business days.",
        (_cite("returns", "Refunds are issued to the original payment method within 5 business days."),),
        "CONTRADICTS",
    ),
    Claim(
        "c-negation",
        "SSO is available on every plan.",
        (_cite("security", "SSO via SAML is available on the Enterprise plan only."),),
        "CONTRADICTS",
    ),
    Claim(
        "c-fabricated",
        "Audit logs are retained for 400 days.",
        (Citation("security", 0, 43, "Audit logs are retained for 400 days."),),
        "NEUTRAL",
    ),
    Claim(
        "c-wrong-doc",
        "The rate limit is 600 requests per minute.",
        (_cite("returns", "Standard returns are accepted within 30 days in original packaging."),),
        "NEUTRAL",
    ),
    Claim(
        "c-cherry",
        "Returns are accepted within 30 days for phones.",
        (_cite("returns", "Standard returns are accepted within 30 days in original packaging."),),
        "CONTRADICTS",
    ),
    Claim(
        "c-memory",
        "Enterprise invoices are net 30.",
        (_cite("billing", "Enterprise invoices are net 30."),),
        "SUPPORTS",
    ),
    Claim(
        "c-weak",
        "The battery warranty is 6 months.",
        (_cite("returns", "Refunds are issued to the original payment method within 5 business days."),),
        "NEUTRAL",
    ),
    Claim(
        "c-paraphrase",
        "Refunds go back to the original payment method in 5 days.",
        (_cite("returns", "Refunds are issued to the original payment method within 5 business days."),),
        "SUPPORTS",
    ),
)


# ---------------------------------------------------------------------------
# 2. Entailment proxy
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Support:
    score: float
    label: str
    coverage: float
    reasons: tuple[str, ...]

    @property
    def supported(self) -> bool:
        return self.label == "SUPPORTS"


def support_score(claim: str, evidence: str) -> Support:
    claim_terms = set(content_terms(claim))
    evidence_terms = set(content_terms(evidence))
    if not claim_terms:
        return Support(0.0, "NEUTRAL", 0.0, ("claim has no content terms",))

    shared = claim_terms & evidence_terms
    coverage = len(shared) / len(claim_terms)
    claim_entities = entity_terms(claim)
    evidence_entities = entity_terms(evidence)
    shared_entities = claim_entities & evidence_entities

    claim_numbers = numbers(claim)
    evidence_numbers = numbers(evidence)
    number_conflict = bool(
        claim_numbers
        and evidence_numbers
        and not (claim_numbers & evidence_numbers)
        and (coverage >= 0.3 or shared_entities)
    )

    claim_negated = bool(set(tokenize(claim)) & NEGATION_CUES)
    evidence_negated = bool(set(tokenize(evidence)) & NEGATION_CUES)
    negation_conflict = claim_negated != evidence_negated and bool(shared_entities) and coverage >= 0.3

    claim_universal = bool(set(tokenize(claim)) & UNIVERSAL_CUES)
    evidence_restrictive = bool(set(tokenize(evidence)) & RESTRICTIVE_CUES)
    quantifier_conflict = claim_universal and evidence_restrictive and coverage >= 0.3

    reasons: list[str] = [f"coverage={coverage:.2f}"]
    if number_conflict:
        reasons.append(f"number conflict: claim={sorted(claim_numbers)} evidence={sorted(evidence_numbers)}")
    if negation_conflict:
        reasons.append("negation polarity differs")
    if quantifier_conflict:
        reasons.append("universal claim vs restrictive evidence")
    if claim_entities and not shared_entities:
        reasons.append("no shared entity")

    score = coverage
    if claim.strip().lower() in evidence.lower():
        score = min(1.0, score + 0.10)
        reasons.append("exact phrase")

    if number_conflict or negation_conflict or quantifier_conflict:
        return Support(min(score, 0.25), "CONTRADICTS", coverage, tuple(reasons))
    if coverage >= 0.60 and (not claim_entities or shared_entities):
        return Support(min(1.0, score), "SUPPORTS", coverage, tuple(reasons))
    return Support(score, "NEUTRAL", coverage, tuple(reasons))


@dataclass(frozen=True)
class CitationCheck:
    citation: Citation
    span_ok: bool
    quote_ok: bool
    support: Support

    @property
    def valid(self) -> bool:
        return self.span_ok and self.quote_ok and self.support.supported


def check_citation(claim: str, citation: Citation, docs: Mapping[str, Doc]) -> CitationCheck:
    doc = docs.get(citation.doc_id)
    span_ok = False
    quote_ok = False
    evidence = ""
    if doc is not None:
        quote_ok = citation.quoted_text in doc.text
        try:
            evidence = doc.slice(citation.start, citation.end)
            span_ok = evidence == citation.quoted_text
        except ValueError:
            span_ok = False
        if not span_ok and quote_ok:
            # The quote is real but the offsets are wrong. Verify against the
            # real location so the support judgement is still meaningful.
            evidence = citation.quoted_text
    support = support_score(claim, evidence) if evidence else Support(0.0, "NEUTRAL", 0.0, ("no evidence",))
    return CitationCheck(citation, span_ok, quote_ok, support)


# ---------------------------------------------------------------------------
# 3. Answer audit and the faithfulness probe
# ---------------------------------------------------------------------------


@dataclass
class ParametricMemory:
    """Claims the generator can produce without looking at the evidence."""

    facts: set[str] = field(default_factory=set)

    def would_generate(self, claim: str) -> bool:
        return claim.strip().lower() in {fact.strip().lower() for fact in self.facts}


@dataclass
class ClaimAudit:
    claim: Claim
    checks: list[CitationCheck]
    label: str
    best_score: float
    faithful: bool | None
    counter_evidence: list[Span]
    reasons: list[str]

    @property
    def supported(self) -> bool:
        return self.label == "SUPPORTS" and not self.counter_evidence


@dataclass
class AnswerAudit:
    claims: list[ClaimAudit]
    citation_precision: float
    citation_recall: float
    faithfulness_rate: float
    grounded: bool

    def counts(self) -> dict[str, int]:
        counts = {"SUPPORTS": 0, "CONTRADICTS": 0, "NEUTRAL": 0}
        for audit in self.claims:
            counts[audit.label] = counts.get(audit.label, 0) + 1
        return counts


def find_counter_evidence(claim: str, cited: Citation, docs: Mapping[str, Doc]) -> list[Span]:
    """Find an uncited sentence that contradicts the claim.

    Cherry-picking is invisible to a span-level checker: the cited span really
    does support the sentence. It is visible when you look at what the same
    document says elsewhere.
    """
    doc = docs.get(cited.doc_id)
    if doc is None:
        return []
    claim_entities = entity_terms(claim)
    found: list[Span] = []
    for sentence in doc.sentences():
        if sentence.start < cited.end and cited.start < sentence.end:
            continue
        support = support_score(claim, sentence.text)
        shared = claim_entities & entity_terms(sentence.text)
        if support.label == "CONTRADICTS" and shared:
            found.append(sentence)
    return found


def audit_claim(
    claim: Claim,
    docs: Mapping[str, Doc],
    memory: ParametricMemory | None = None,
) -> ClaimAudit:
    checks = [check_citation(claim.text, citation, docs) for citation in claim.citations]
    supports = [check for check in checks if check.support.supported and check.span_ok and check.quote_ok]
    contradicts = [check for check in checks if check.support.label == "CONTRADICTS"]
    if contradicts:
        label = "CONTRADICTS"
    elif supports:
        label = "SUPPORTS"
    else:
        label = "NEUTRAL"
    best = max((check.support.score for check in checks), default=0.0)

    counter: list[Span] = []
    for check in supports:
        counter.extend(find_counter_evidence(claim.text, check.citation, docs))

    faithful: bool | None = None
    reasons: list[str] = []
    for check in checks:
        for reason in check.support.reasons:
            if reason.startswith(("number conflict", "negation", "universal", "no shared entity")):
                if reason not in reasons:
                    reasons.append(reason)
    if label == "SUPPORTS":
        if memory is not None and memory.would_generate(claim.text):
            faithful = False
            reasons.append("claim survives removal of the cited evidence (post-hoc citation)")
        else:
            faithful = True
            reasons.append("claim depends on the cited evidence")
    if counter:
        reasons.append(f"{len(counter)} uncited sentence(s) contradict the claim")
    if any(not check.span_ok for check in checks):
        reasons.append("at least one citation has invalid offsets")
    if any(not check.quote_ok for check in checks):
        reasons.append("at least one quoted span is not in the source")

    return ClaimAudit(claim, checks, label, best, faithful, counter, reasons)


def audit_answer(
    claims: Sequence[Claim],
    docs: Mapping[str, Doc] = DOCS,
    memory: ParametricMemory | None = None,
) -> AnswerAudit:
    audits = [audit_claim(claim, docs, memory) for claim in claims]
    total_citations = sum(len(audit.checks) for audit in audits)
    valid_citations = sum(1 for audit in audits for check in audit.checks if check.valid)
    supported_claims = [audit for audit in audits if audit.supported]
    faithful_claims = [audit for audit in supported_claims if audit.faithful]
    precision = valid_citations / total_citations if total_citations else 0.0
    recall = len(supported_claims) / len(audits) if audits else 0.0
    faithfulness = len(faithful_claims) / len(supported_claims) if supported_claims else 0.0
    grounded = bool(audits) and len(supported_claims) == len(audits) and len(faithful_claims) == len(supported_claims)
    return AnswerAudit(audits, precision, recall, faithfulness, grounded)


# ---------------------------------------------------------------------------
# 4. Abstention policy
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Decision:
    action: str
    kept_claims: tuple[str, ...]
    reason: str


def decide(audit: AnswerAudit, threshold: float = 0.55) -> Decision:
    """ANSWER only when every claim is supported, faithful, and above threshold."""
    if not audit.claims:
        return Decision("ABSTAIN", (), "no claims")
    keep = [
        item.claim.claim_id
        for item in audit.claims
        if item.supported and item.faithful is not False and item.best_score >= threshold
    ]
    if not keep:
        post_hoc = [item for item in audit.claims if item.label == "SUPPORTS" and item.faithful is False]
        if post_hoc:
            return Decision("ABSTAIN", (), "supported claim was cited post-hoc; evidence did not cause the answer")
        cherry = [item for item in audit.claims if item.counter_evidence]
        if cherry:
            return Decision("ABSTAIN", (), "cited span supports the claim but uncited counter-evidence contradicts it")
        invalid = [item for item in audit.claims if any(not check.span_ok or not check.quote_ok for check in item.checks)]
        if invalid:
            return Decision("ABSTAIN", (), "citation does not point at the quoted source span")
        labels = ",".join(sorted({item.label for item in audit.claims}))
        best = max(item.best_score for item in audit.claims)
        return Decision("ABSTAIN", (), f"no supported claim (labels={labels}; best-score={best:.2f})")
    if len(keep) < len(audit.claims):
        return Decision("PARTIAL", tuple(keep), "some claims lack supported, faithful evidence")
    return Decision("ANSWER", tuple(keep), "all claims supported and faithful")


def threshold_sweep(
    claims: Sequence[Claim],
    docs: Mapping[str, Doc] = DOCS,
    memory: ParametricMemory | None = None,
    thresholds: Sequence[float] = (0.3, 0.4, 0.5, 0.55, 0.6, 0.7, 0.8),
) -> list[tuple[float, int, int, int, float]]:
    """Return (threshold, answer, partial, abstain, supported-label accuracy)."""
    rows: list[tuple[float, int, int, int, float]] = []
    for threshold in thresholds:
        actions = {"ANSWER": 0, "PARTIAL": 0, "ABSTAIN": 0}
        correct = 0
        total = 0
        for claim in claims:
            audit = audit_answer([claim], docs, memory)
            decision = decide(audit, threshold)
            actions[decision.action] += 1
            total += 1
            item = audit.claims[0]
            if (item.label == "SUPPORTS") == (claim.expected == "SUPPORTS"):
                correct += 1
        rows.append((threshold, actions["ANSWER"], actions["PARTIAL"], actions["ABSTAIN"], correct / total if total else 0.0))
    return rows


# ---------------------------------------------------------------------------
# 5. Rendering
# ---------------------------------------------------------------------------


def render_answer(claims: Sequence[Claim], docs: Mapping[str, Doc] = DOCS) -> str:
    lines: list[str] = []
    references: list[str] = []
    for claim in claims:
        markers: list[str] = []
        for citation in claim.citations:
            index = len(references) + 1
            references.append(
                f"[{index}] {citation.doc_id}:{citation.start}-{citation.end} "
                f"\"{citation.quoted_text}\""
            )
            markers.append(f"[{index}]")
        lines.append(f"{claim.text} {' '.join(markers)}".rstrip())
    return "\n".join(lines + [""] + references)


def main() -> None:
    print("Topic 34 - citations and grounding: span validity, support, faithfulness")
    print(f"documents={len(DOCS)} claims={len(CLAIMS)}")
    print()

    print("span verification (offsets are the contract):")
    first = CLAIMS[0].citations[0]
    check = check_citation(CLAIMS[0].text, first, DOCS)
    print(f"  valid citation:      span_ok={check.span_ok} quote_ok={check.quote_ok} support={check.support.label}")
    bad_offsets = Citation("security", 0, 10, "Audit logs are retained for 400 days.")
    bad = check_citation(CLAIMS[4].text, bad_offsets, DOCS)
    print(f"  wrong offsets:       span_ok={bad.span_ok} quote_ok={bad.quote_ok}")
    fabricated = Citation("security", 0, 43, "Audit logs are retained forever.")
    fake = check_citation(CLAIMS[4].text, fabricated, DOCS)
    print(f"  fabricated quote:    span_ok={fake.span_ok} quote_ok={fake.quote_ok}")
    print()

    memory = ParametricMemory({"Enterprise invoices are net 30."})
    audit = audit_answer(CLAIMS, DOCS, memory)

    print("claim audit:")
    print(f"  {'claim':<14} {'label':<12} {'score':>5} {'span':>5} {'quote':>5} {'faith':>6}  reasons")
    for item in audit.claims:
        span_ok = all(check.span_ok for check in item.checks)
        quote_ok = all(check.quote_ok for check in item.checks)
        faithful = "-" if item.faithful is None else ("yes" if item.faithful else "NO")
        print(
            f"  {item.claim.claim_id:<14} {item.label:<12} {item.best_score:>5.2f} "
            f"{str(span_ok):>5} {str(quote_ok):>5} {faithful:>6}  {'; '.join(item.reasons) or '-'}"
        )
    print()

    print("answer-level metrics:")
    print(f"  citation precision = {audit.citation_precision:.3f}  (valid spans / all citations)")
    print(f"  citation recall    = {audit.citation_recall:.3f}  (supported claims / all claims)")
    print(f"  faithfulness       = {audit.faithfulness_rate:.3f}  (supported claims that need the evidence)")
    print(f"  grounded           = {audit.grounded}")
    print(f"  labels             = {audit.counts()}")
    print()

    print("abstention decisions:")
    for claim in CLAIMS:
        one = audit_answer([claim], DOCS, memory)
        decision = decide(one)
        print(f"  {claim.claim_id:<14} expected={claim.expected:<12} got={one.claims[0].label:<12} "
              f"action={decision.action:<8} {decision.reason}")
    print()

    print("cherry-picking: the cited span supports the claim, another sentence does not")
    cherry = audit.claims[6]
    print(f"  claim: {cherry.claim.text}")
    print(f"  cited: {cherry.checks[0].citation.quoted_text}")
    for span in cherry.counter_evidence:
        print(f"  counter-evidence: {span.text}")
    print()

    print("post-hoc rationalization probe:")
    for item in audit.claims:
        if item.claim.claim_id in {"c-supported", "c-memory"}:
            print(f"  {item.claim.claim_id}: faithful={item.faithful}  {'; '.join(item.reasons)}")
    print()

    print("threshold sweep (per-claim, supported-vs-not accuracy):")
    print(f"  {'threshold':>9} {'answer':>7} {'partial':>8} {'abstain':>8} {'label-acc':>10}")
    for threshold, answer, partial, abstain, accuracy in threshold_sweep(CLAIMS, DOCS, memory):
        print(f"  {threshold:>9.2f} {answer:>7} {partial:>8} {abstain:>8} {accuracy:>10.3f}")
    print()

    print("rendered answer with span-level citations:")
    print(render_answer(CLAIMS[:2], DOCS))
    print()
    print("[exit code = 0]")


if __name__ == "__main__":
    main()
