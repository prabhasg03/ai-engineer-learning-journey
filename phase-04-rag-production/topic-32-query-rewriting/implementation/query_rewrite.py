"""Topic 32 - query rewriting: standalone-ify, expand, hypothesise, and know when to stop.

The topic has three transformations and one hard rule.

Transformations
---------------
1. **Standalone-ify** a conversational turn. "How long does it take?" is not a
   retrievable query: ``it`` has no content. Resolve the reference against the
   conversation and carry the anchor entity into the query.

2. **Multi-query expansion**. Ask for several paraphrases, retrieve for each,
   and fuse the ranked lists. This buys recall when the user's vocabulary does
   not match the corpus's vocabulary. It costs one generation plus N
   retrievals, and it can drift.

3. **HyDE** (Gao et al., 2022, arXiv:2212.10496). Generate a *hypothetical
   answer document*, embed it, and use that embedding to retrieve real
   documents. The query is a short question; the corpus is written in answer
   prose. HyDE closes that asymmetry by putting the query into the corpus's
   distribution. The hypothetical document is **discarded before generation**.
   It is a retrieval probe, never evidence. Hallucinated facts in it are
   harmless to the reader only because they are never shown to the reader.

The hard rule
-------------
Rewriting is a bet that the rewrite is closer to the corpus than the user's
words. That bet loses on exact identifiers (``ERR_42P01``), on negation
("does **not** include SSO"), on very short keyword queries, and on any path
with a strict latency budget. So every rewrite passes a guard: preserve
identifiers and numbers, preserve negation, cap length, bound drift, scrub PII,
and fall back to the original on timeout. A rewrite that fails the guard is not
"less good" - it is not used at all.

Everything here is offline and deterministic. The LLM is replaced by an
injectable ``generate`` callable with a template-based default, so the
mechanics, guards, and measurements are reproducible without a key. The
measured numbers are properties of this fixture and these stand-ins, not
claims about a particular model.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping, Sequence

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+(?:[-./][A-Za-z0-9_]+)*")
_CODE_RE = re.compile(r"\d")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")

STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "if", "then", "of", "to", "in",
        "on", "at", "by", "for", "with", "from", "as", "is", "are", "was",
        "were", "be", "been", "being", "do", "does", "did", "have", "has",
        "had", "i", "you", "it", "its", "we", "they", "them", "their", "he",
        "she", "his", "her", "my", "our", "your", "this", "that", "these",
        "those", "what", "which", "who", "whom", "whose", "how", "many",
        "much", "can", "could", "should", "would", "will", "shall", "may",
        "might", "must", "not", "no", "nor", "there", "here", "when", "where",
        "why", "again", "once", "also", "just", "very", "too", "than", "so",
        "such", "some", "any", "each", "more", "most", "other", "all", "both",
        "one", "ones",
        "into", "over", "under", "about", "after", "before", "during", "while",
        "up", "down", "out", "off", "per", "via", "if", "ever", "still",
    }
)

PRONOUNS = frozenset(
    {
        "it", "its", "it's", "they", "them", "their", "theirs", "this", "that",
        "these", "those", "he", "she", "his", "her", "there", "one", "ones",
    }
)

# Pronouns whose antecedent is an *action* ("rotate the certificate") rather
# than a noun ("the certificate"). Resolving to the noun still recovers the
# retrieval signal, which is what matters here.
NEGATION_CUES = frozenset({"not", "no", "never", "without", "exclude", "excluding", "none", "cannot"})

# Words that are usually verbs in a "how do I ..." question. They are excluded
# from the candidate antecedent span so "rotate" does not become the topic.
QUESTION_VERBS = frozenset(
    {
        "rotate", "configure", "setup", "set", "use", "choose", "pick", "take",
        "taken", "keep", "kept", "retry", "retried", "include", "includes",
        "prevent", "stop", "avoid", "fix", "handle", "get", "gets", "give",
        "gives", "happen", "happens", "mean", "means", "work", "works", "run",
        "runs", "enable", "disable", "change", "changes", "do", "does", "did",
        "need", "needs", "want", "wants", "know", "check", "find", "test",
        "create", "delete", "send", "sent", "call", "called", "store", "stored",
        "export", "exported", "allow", "allows", "require", "requires",
        "fail", "fails", "failed", "failing", "break", "breaks", "broke",
        "broken", "stop", "stops", "stopped", "take", "takes", "took",
    }
)

# Prepositions that end a noun phrase. "the signing certificate for SAML SSO"
# -> "signing certificate". This is the cheap syntactic prior the stand-in
# uses instead of a parser.
PHRASE_BREAKERS = frozenset(
    {"for", "with", "in", "on", "at", "by", "from", "to", "of", "when", "while",
     "before", "after", "during", "about", "into", "over", "under", "and", "or"}
)

# Adverbs that are content words by the stopword test but never the topic of a
# question. Without this list "How often are backups taken?" resolves to
# "often backups".
ADVERBS = frozenset(
    {"often", "ever", "always", "usually", "sometimes", "still", "already",
     "really", "actually", "currently", "now", "then", "suddenly", "quickly",
     "soon", "later", "twice", "once", "again"}
)


def tokenize(text: str) -> list[str]:
    return [match.group(0).lower() for match in _TOKEN_RE.finditer(text)]


def content_terms(text: str) -> list[str]:
    return [token for token in tokenize(text) if token not in STOPWORDS]


def _dedupe(items: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(items))


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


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
class Turn:
    """One conversational exchange, oldest first.

    Only ``user`` text is kept. Assistant turns are useful in production (they
    often name the entity the user will refer to next), but including them
    makes the stand-in's coreference resolution depend on generated text, which
    is exactly the instability the guards exist to catch.
    """

    user: str


@dataclass(frozen=True)
class EvalQuery:
    query_id: str
    text: str
    expected_doc: str
    family: str
    history: tuple[Turn, ...] = ()
    note: str = ""


@dataclass(frozen=True)
class SearchHit:
    doc_id: str
    score: float
    rank: int
    retriever: str


@dataclass
class RewriteDecision:
    original: str
    rewritten: str
    accepted: bool
    reason: str
    drift: float
    redactions: tuple[str, ...] = ()

    @property
    def used(self) -> str:
        return self.rewritten if self.accepted else self.original

    def row(self) -> str:
        verdict = "accept" if self.accepted else "reject"
        return f"{verdict:<7} drift={self.drift:.2f}  {self.reason}"


@dataclass
class EvalResult:
    method: str
    hit_rate: float
    mrr: float
    per_query: list[tuple[str, str, int | None, str]]

    def row(self) -> str:
        return f"{self.method:<24} hit@5={self.hit_rate:.3f}  MRR={self.mrr:.3f}"

    def by_family(self) -> dict[str, tuple[float, float]]:
        grouped: dict[str, list[int | None]] = {}
        for _query_id, _family, rank, _used in self.per_query:
            grouped.setdefault(_family, []).append(rank)
        out: dict[str, tuple[float, float]] = {}
        for family, ranks in grouped.items():
            hits = sum(1 for rank in ranks if rank is not None)
            rr = sum(1.0 / rank for rank in ranks if rank is not None)
            out[family] = (hits / len(ranks), rr / len(ranks))
        return out


# ---------------------------------------------------------------------------
# 1. Standalone-ifying a conversational query
# ---------------------------------------------------------------------------

# The prompt an LLM version would receive. Kept here as documentation and as
# the contract the deterministic stand-in is approximating.
STANDALONE_PROMPT = """\
Rewrite the user's latest message as a single standalone search query.

Rules:
- Resolve every pronoun and ellipsis using the conversation history.
- Keep names, product names, error codes, version numbers, and negations
  exactly as written. Do not add synonyms.
- Keep the user's intent. Do not answer the question.
- Output only the rewritten query, at most 30 words.

History:
{history}

Latest message: {query}
Standalone query:"""


def head_phrase(text: str) -> str:
    """Extract the most likely topic noun phrase from a question.

    Heuristic, not parsing: build maximal runs of content tokens (dropping
    pronouns, question verbs, and adverbs), then for each question verb from
    the end, prefer the nearest run *before* it ("which pgvector index should I
    use" -> ``pgvector index``), then the nearest run after it ("how do I rotate
    the signing certificate" -> ``signing certificate``). Fall back to the
    longest run.

    The ordering matters: "which X should I use" puts the topic before the
    verb, while "how do I rotate X" puts it after. A single direction gets one
    of the two shapes wrong, and both shapes are common.
    """
    tokens = tokenize(text)
    runs: list[tuple[int, int, list[str]]] = []
    start: int | None = None
    current: list[str] = []
    for index, token in enumerate(tokens):
        usable = (
            token not in STOPWORDS
            and token not in PRONOUNS
            and token not in QUESTION_VERBS
            and token not in ADVERBS
        )
        if usable:
            if start is None:
                start = index
            current.append(token)
        elif current:
            runs.append((start if start is not None else index, index - 1, current))
            current = []
            start = None
    if current:
        runs.append((start or 0, len(tokens) - 1, current))
    if not runs:
        return ""

    verbs = [index for index, token in enumerate(tokens) if token in QUESTION_VERBS]
    for verb in reversed(verbs):
        before = [run for run in runs if run[1] < verb]
        if before:
            return " ".join(max(before, key=lambda run: run[1])[2])
        after = [run for run in runs if run[0] > verb]
        if after:
            return " ".join(min(after, key=lambda run: run[0])[2])
    return " ".join(max(runs, key=lambda run: len(run[2]))[2])


def _anchor_terms(text: str) -> list[str]:
    """Content terms of a previous turn, with question scaffolding removed.

    A pronoun is only half of a follow-up. "Is there a cheaper one?" also
    carries an ellipsis: the comparison ("cheaper than what?") lives in the
    previous turn. Keeping the previous turn's content terms is what an LLM
    rewrite does when it turns a fragment into a standalone query.
    """
    return _dedupe(
        token
        for token in content_terms(text)
        if token not in PRONOUNS
        and token not in QUESTION_VERBS
        and token not in ADVERBS
    )


def resolve_coreference(follow_up: str, history: Sequence[Turn]) -> tuple[str, str]:
    """Return ``(standalone_query, antecedent)``.

    Deterministic stand-in for an LLM rewrite. The interface is the important
    part: it returns the resolved query *and* the antecedent it chose, so the
    caller can log what the rewrite assumed and the guard can check it.

    Two cases are handled:

    - **Pronoun**: replace the pronoun with the antecedent noun phrase.
    - **Ellipsis**: a short fragment with no pronoun ("And how long are they
      kept?" is covered by the pronoun rule, but "Why is that?" is not) still
      inherits the previous turn's anchor.

    In both cases the previous turn's content terms are prefixed. Prefixing is
    deliberate: retrieval only needs the anchor to be present, and a grammatically
    awkward query with the right anchor beats a fluent query with no anchor.
    """
    if not history:
        return follow_up, ""

    previous = history[-1].user
    antecedent = head_phrase(previous)
    anchor = " ".join(_anchor_terms(previous)[:8])

    tokens = tokenize(follow_up)
    if not (set(tokens) & PRONOUNS):
        if len(content_terms(follow_up)) <= 4:
            return (f"{anchor}: {follow_up}" if anchor else follow_up), antecedent
        return follow_up, antecedent

    # The anchor is the resolution. Prefixing it keeps the rewrite readable and
    # avoids replacing a pronoun with a multi-word phrase in the middle of a
    # sentence ("Is pgvector index a cheaper pgvector index"). Pronouns are
    # stopwords for retrieval anyway, so carrying the anchor is sufficient.
    if anchor:
        return f"{anchor}: {follow_up}", antecedent

    # No usable anchor: fall back to substituting the head phrase.
    resolved_tokens: list[str] = []
    for match in _TOKEN_RE.finditer(follow_up):
        token = match.group(0)
        if token.lower() in PRONOUNS and antecedent:
            resolved_tokens.append(antecedent)
        else:
            resolved_tokens.append(token)
    return " ".join(resolved_tokens), antecedent


def scrub_pii(text: str) -> tuple[str, tuple[str, ...]]:
    """Redact common PII before the text leaves the trust boundary.

    Rewriting and HyDE both send the query to a model, so the query must be
    scrubbed *first*. The returned kinds are logged, never the values.
    """
    found: list[str] = []

    def replace(kind: str, pattern: str, value: str) -> str:
        nonlocal found
        new, count = re.subn(pattern, f"[{kind}]", value, flags=re.IGNORECASE)
        if count:
            found.append(kind)
        return new

    out = text
    out = replace("EMAIL", r"[\w.+-]+@[\w-]+\.[\w.-]+", out)
    out = replace("PHONE", r"(?<!\d)(?:\+?\d{1,3}[ -]?)?(?:\(?\d{3}\)?[ -]?)\d{3}[ -]?\d{4}(?!\d)", out)
    out = replace("SSN", r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)", out)
    out = replace("CARD", r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)", out)
    out = replace("IP", r"\b(?:\d{1,3}\.){3}\d{1,3}\b", out)
    return out, tuple(_dedupe(found))


# ---------------------------------------------------------------------------
# 2. Guards: length, identifiers, negation, drift
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GuardConfig:
    max_query_chars: int = 600
    max_rewrite_chars: int = 400
    max_chars_for_hypothesis: int = 900
    max_new_content_terms: int = 24
    max_drift: float = 0.40
    max_expansion_drift: float = 0.85
    min_anchor_coverage: float = 0.60

    def __post_init__(self) -> None:
        if (
            self.max_query_chars <= 0
            or self.max_rewrite_chars <= 0
            or self.max_chars_for_hypothesis <= 0
        ):
            raise ValueError("character caps must be positive")
        if not 0.0 <= self.max_drift <= 1.0:
            raise ValueError("max_drift must be in [0, 1]")
        if not 0.0 <= self.max_expansion_drift <= 1.0:
            raise ValueError("max_expansion_drift must be in [0, 1]")
        if not 0.0 <= self.min_anchor_coverage <= 1.0:
            raise ValueError("min_anchor_coverage must be in [0, 1]")


def code_tokens(text: str) -> set[str]:
    """Tokens that must survive a rewrite verbatim.

    Anything carrying a digit qualifies: ``ERR_42P01``, ``429``, ``0.8``,
    ``p99``, ``PG-15.4``. Numbers are where a paraphrase is most likely to
    invent or drop a fact, and they are exactly what lexical retrieval needs.
    """
    return {token for token in tokenize(text) if _CODE_RE.search(token)}


def has_negation(text: str) -> bool:
    return bool(set(tokenize(text)) & NEGATION_CUES)


def _bigrams(terms: Sequence[str]) -> set[tuple[str, str]]:
    return set(zip(terms, terms[1:]))


def drift_components(original: str, rewritten: str) -> dict[str, float]:
    """Term, identifier, and bigram recall of the original in the rewrite."""
    original_terms = content_terms(original)
    rewritten_terms = content_terms(rewritten)
    rewritten_set = set(rewritten_terms)
    term_recall = (
        sum(1 for term in original_terms if term in rewritten_set) / len(original_terms)
        if original_terms else 1.0
    )

    original_codes = code_tokens(original)
    code_recall = (
        len(original_codes & code_tokens(rewritten)) / len(original_codes)
        if original_codes else 1.0
    )

    original_bigrams = _bigrams(original_terms)
    rewritten_bigrams = _bigrams(rewritten_terms)
    bigram_recall = (
        len(original_bigrams & rewritten_bigrams) / len(original_bigrams)
        if original_bigrams else 1.0
    )
    return {
        "term_recall": term_recall,
        "code_recall": code_recall,
        "bigram_recall": bigram_recall,
    }


def drift_score(original: str, rewritten: str) -> float:
    """How much of the original's meaning-bearing content the rewrite lost.

    Three signals, all cheap and inspectable:

    - **Term recall**: fraction of the original's content terms that survive.
    - **Identifier recall**: fraction of the original's numeric/code tokens
      that survive. Weighted heavily: losing one code is a total loss.
    - **Bigram recall**: fraction of adjacent content pairs that survive.
      Paraphrases legitimately lose bigrams, so this is the weakest signal.

    Weights are renormalised over the signals that *apply*. A query with no
    identifiers must not receive a free 0.30 of "preserved" for a vacuous
    ``code_recall == 1.0``; otherwise a completely unrelated rewrite of a
    plain-English query can never score above 0.70. The result is in
    ``[0, 1]``; ``0`` means nothing was lost.
    """
    parts = drift_components(original, rewritten)
    weights = [("term_recall", 0.55), ("bigram_recall", 0.15)]
    if code_tokens(original):
        weights.append(("code_recall", 0.30))
    total_weight = sum(weight for _name, weight in weights)
    preserved = sum(weight * parts[name] for name, weight in weights) / total_weight
    return max(0.0, min(1.0, 1.0 - preserved))


def guard_rewrite(
    original: str,
    rewritten: str,
    config: GuardConfig | None = None,
) -> RewriteDecision:
    """Accept or reject a candidate rewrite. Rejection is a first-class outcome.

    Order matters: cheap, absolute checks (length, codes, negation) run before
    the fuzzy drift score, so a rewrite that invents a phone number is rejected
    for the concrete reason, not for a diffuse similarity number.
    """
    config = config or GuardConfig()
    candidate = rewritten.strip()
    if not candidate:
        return RewriteDecision(original, rewritten, False, "empty rewrite", 1.0)
    if len(candidate) > config.max_rewrite_chars:
        return RewriteDecision(
            original, candidate, False,
            f"rewrite exceeds {config.max_rewrite_chars} chars", 1.0,
        )

    missing_codes = code_tokens(original) - code_tokens(candidate)
    if missing_codes:
        return RewriteDecision(
            original, candidate, False,
            f"dropped identifier(s): {sorted(missing_codes)}", 1.0,
        )
    if has_negation(original) and not has_negation(candidate):
        return RewriteDecision(
            original, candidate, False,
            "dropped negation; polarity may have flipped", 1.0,
        )

    added = set(content_terms(candidate)) - set(content_terms(original))
    if len(added) > config.max_new_content_terms:
        return RewriteDecision(
            original, candidate, False,
            f"added {len(added)} new content terms", 1.0,
        )

    parts = drift_components(original, candidate)
    if parts["term_recall"] < config.min_anchor_coverage:
        return RewriteDecision(
            original, candidate, False,
            f"kept only {parts['term_recall']:.2f} of anchor terms "
            f"< {config.min_anchor_coverage:.2f}",
            1.0 - parts["term_recall"],
        )

    drift = drift_score(original, candidate)
    if drift > config.max_drift:
        return RewriteDecision(
            original, candidate, False,
            f"drift {drift:.2f} > {config.max_drift:.2f}", drift,
        )
    return RewriteDecision(original, candidate, True, "within guards", drift)


def guard_expansion(
    original: str,
    candidate: str,
    config: GuardConfig | None = None,
) -> RewriteDecision:
    """Accept or reject a *deliberate paraphrase*.

    An expansion is supposed to replace the user's vocabulary with the
    corpus's vocabulary. Judging it by "how many original terms survived"
    therefore rejects every successful expansion. The non-negotiable anchors
    are narrower: identifiers, negation, length, and a loose bound on how far
    the candidate may drift.

    Recall is protected architecturally rather than lexically: the original
    query always contributes its own ranked lists, so an expansion can add
    evidence but cannot remove it. That is why a relaxed drift bound is safe
    here while the same bound would be wrong for a standalone rewrite, which
    *replaces* the query.
    """
    config = config or GuardConfig()
    candidate = candidate.strip()
    if not candidate:
        return RewriteDecision(original, candidate, False, "empty expansion", 1.0)
    if len(candidate) > config.max_rewrite_chars:
        return RewriteDecision(
            original, candidate, False,
            f"expansion exceeds {config.max_rewrite_chars} chars", 1.0,
        )
    missing_codes = code_tokens(original) - code_tokens(candidate)
    if missing_codes:
        return RewriteDecision(
            original, candidate, False,
            f"dropped identifier(s): {sorted(missing_codes)}", 1.0,
        )
    if has_negation(original) and not has_negation(candidate):
        return RewriteDecision(
            original, candidate, False,
            "dropped negation; polarity may have flipped", 1.0,
        )
    added = set(content_terms(candidate)) - set(content_terms(original))
    if len(added) > config.max_new_content_terms:
        return RewriteDecision(
            original, candidate, False,
            f"added {len(added)} new content terms", 1.0,
        )
    drift = drift_score(original, candidate)
    if drift > config.max_expansion_drift:
        return RewriteDecision(
            original, candidate, False,
            f"drift {drift:.2f} > {config.max_expansion_drift:.2f}", drift,
        )
    return RewriteDecision(original, candidate, True, "expansion within bounds", drift)


# ---------------------------------------------------------------------------
# 3. Multi-query expansion
# ---------------------------------------------------------------------------

EXPANSION_PROMPT = """\
Write {n} alternative search queries for the user's question.

Rules:
- Keep names, codes, versions, and negations exactly.
- Vary vocabulary and phrasing, not the topic.
- Each query must be answerable by the same passage as the original.
- Output one query per line, no numbering, no commentary.

Question: {query}
"""

# A hand-written synonym table. A real system asks a model for paraphrases and
# then deduplicates them; this table plus the structural templates reproduces
# the *effect* deterministically. It is deliberately small and fixture-specific:
# the synonyms point at vocabulary the corpus actually uses, which is what a
# useful expansion does. Unbounded synonym expansion is one of the ways rewrites
# drift, so the table is a bounded resource, not a thesaurus.
SYNONYMS: dict[str, tuple[str, ...]] = {
    "keeps getting": ("repeatedly", "continually"),
    "rejected": ("throttled", "rate limited"),
    "too often": ("rate limit", "per minute"),
    "keeps": ("repeatedly",),
    "keep": ("retain",),
    "kept": ("retained",),
    "cascading failures": ("repeated errors",),
    "cascading": ("repeated",),
    "wobbly": ("failing",),
    "service": ("dependency",),
    "failures": ("errors",),
    "paying": ("charged",),
    "avoid": ("prevent",),
    "twice": ("duplicate",),
    "same": ("identical",),
    "stop": ("prevent",),
    "broken": ("failing", "unavailable"),
    "failing": ("broken", "unavailable"),
    "hammering": ("overloading", "flooding"),
    "how long": ("retention period", "duration"),
    "how many times": ("retry count", "number of attempts"),
    "give up": ("stop retrying", "mark failed"),
    "charges": ("payments", "billing entries"),
    "memory": ("ram",),
    "tight": ("scarce", "limited"),
    "cheaper": ("lower cost", "less expensive"),
    "rotate": ("renew", "replace"),
    "expires": ("expiration",),
    "downtime": ("service interruption",),
    "backups": ("backup copies",),
}

STRUCTURAL_TEMPLATES: tuple[str, ...] = (
    "{keywords}",
    "documentation for {keywords}",
    "{keywords} causes and fixes",
)


def keywords_only(query: str) -> str:
    return " ".join(_dedupe(content_terms(query)))


def _synonym_slots(query: str) -> list[tuple[int, int, str, str]]:
    """Find non-overlapping synonym phrases, longest first.

    Applying every synonym at once produces a variant with *no* original
    vocabulary left, which is indistinguishable from a topic change. Multi-query
    expansion is more useful when each variant moves one phrase, so the other
    anchors stay in place and the fusion can see which substitution helped.
    """
    taken = [False] * len(query)
    slots: list[tuple[int, int, str, str]] = []
    for phrase in sorted(SYNONYMS, key=len, reverse=True):
        pattern = re.compile(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", re.IGNORECASE)
        for match in pattern.finditer(query):
            if any(taken[match.start() : match.end()]):
                continue
            slots.append((match.start(), match.end(), phrase, SYNONYMS[phrase][0]))
            for index in range(match.start(), match.end()):
                taken[index] = True
    slots.sort(key=lambda slot: slot[0])
    return slots


def expand_query(query: str, n: int = 3) -> list[str]:
    """Return up to ``n`` alternative queries, deterministic and deduplicated.

    Two sources of variation:

    1. **Lexical**: replace one known phrase with a synonym per variant.
       Longest-first matching prevents "too often" being shredded into
       "too" + "often".
    2. **Structural**: a keyword-only bag and document-shaped templates fill
       any remaining slots.

    Expansions are only candidates. They go through ``guard_expansion`` before
    they are allowed to contribute a ranked list.
    """
    if n <= 0:
        return []

    variants: list[str] = []
    for start, end, _phrase, replacement in _synonym_slots(query)[:n]:
        variants.append(query[:start] + replacement + query[end:])

    keywords = keywords_only(query)
    for template in STRUCTURAL_TEMPLATES:
        if len(variants) >= n:
            break
        variants.append(template.format(keywords=keywords))

    seen = {query.strip().lower()}
    out: list[str] = []
    for variant in variants:
        cleaned = " ".join(variant.split()).strip()
        if cleaned and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            out.append(cleaned)
        if len(out) >= n:
            break
    return out


# ---------------------------------------------------------------------------
# 4. HyDE: a hypothetical answer document
# ---------------------------------------------------------------------------

HYDE_PROMPT = """\
Write a short passage that answers the question below, as if it were an
excerpt from the documentation.

Rules:
- Write in the corpus's voice: declarative, specific, 80-150 words.
- Do not mention the question, the user, or that this is hypothetical.
- If you do not know a fact, omit it. Do not invent identifiers, versions,
  prices, or dates.
- Output only the passage.

Question: {query}
Passage:"""

# Answer-shaped sentences keyed by concept. This is the deterministic stand-in
# for an instruction-following model. It is intentionally generic: the point
# of HyDE is that *answer-shaped* text matches document text better than a
# question does, and that effect is reproducible without a real model.
CONCEPT_PASSAGES: dict[str, str] = {
    "auth": (
        "SAML SSO is configured by creating an enterprise application in the identity "
        "provider, exchanging metadata, and mapping the email and groups claims. SCIM "
        "provisioning keeps user accounts in sync. The signing certificate must be rotated "
        "before it expires: upload the new certificate, wait for propagation, then remove "
        "the old one. Rotating without an overlap period breaks active sessions."
    ),
    "certificate": (
        "The signing certificate is used to sign SAML assertions. Rotate it before the "
        "expiration date. Upload the new certificate first, allow propagation to every "
        "identity provider, and only then remove the previous certificate. Keep an overlap "
        "window so that in-flight sessions are not interrupted."
    ),
    "rate-limit": (
        "The API enforces a per-token rate limit. When a client exceeds the limit the "
        "server responds with HTTP 429 and a Retry-After header. The client must wait for "
        "the indicated interval, then retry with exponential backoff and jitter. Retries "
        "should be capped, and the server's wait time should always be honoured."
    ),
    "retry": (
        "Failed deliveries are retried with exponential backoff. The retry schedule is "
        "capped, and after the final attempt the delivery is marked failed. Clients should "
        "add jitter, honour any Retry-After response, and make the operation idempotent so "
        "that a repeated attempt cannot create a duplicate record."
    ),
    "idempotency": (
        "An idempotency key makes a write safe to retry. The client generates the key "
        "before the first attempt and reuses it for every retry with the same request "
        "body. The server stores the key and returns the original response instead of "
        "creating a second record. Keys expire after a fixed retention window."
    ),
    "circuit": (
        "A circuit breaker stops calls to a failing dependency once a failure threshold "
        "is reached. The breaker opens for a cooldown period, then allows a single "
        "half-open trial. If the trial succeeds the breaker closes; if it fails the "
        "cooldown restarts. This protects the caller from cascading timeouts."
    ),
    "backup": (
        "Backups are taken on a fixed schedule and retained for a defined period. "
        "Point-in-time recovery covers a shorter window than the full backup set. Backup "
        "data is encrypted at rest and stored in a separate region from the primary "
        "database. Retention and recovery objectives are reviewed regularly."
    ),
    "index": (
        "A vector index trades recall for latency and memory. HNSW builds a multilayer "
        "graph, supports incremental inserts, and uses more memory. IVFFlat clusters "
        "vectors with k-means, probes only the nearest lists, uses less memory, and is "
        "cheaper to rebuild. Choose based on the memory budget and the query load."
    ),
    "error": (
        "A SQLSTATE error code identifies a specific database failure. The code means the "
        "same thing across servers, unlike a free-text error message. Read the code, then "
        "check the object it names: a missing relation usually means a missing migration, "
        "a wrong search_path, or a table that was never created."
    ),
    "webhook": (
        "Webhook deliveries are signed so the receiver can verify authenticity. Consumers "
        "should reject events older than a small tolerance window to reduce replay risk. "
        "Delivery is retried on failure, so endpoints must be idempotent. A delivery that "
        "exhausts its retries is marked failed and can be replayed manually."
    ),
    "pagination": (
        "Cursor pagination returns an opaque next_cursor with each page. Clients pass the "
        "cursor back to fetch the next page and must not construct or parse it. Page size "
        "has a default and a maximum. Cursors expire, and records deleted between pages "
        "are omitted from later results."
    ),
    "billing": (
        "An invoice lists the recurring plan fee, usage charges, and applicable tax. A "
        "credit note is issued when a refund or adjustment changes the taxable amount. "
        "Payment terms, renewal dates, and the billing address are shown on the invoice. "
        "Duplicate charges are reversed through the billing support process."
    ),
    "region": (
        "A region is an isolated deployment that stores customer data in a specific "
        "geography. Data does not leave the region unless cross-region replication is "
        "explicitly enabled. Each region exposes the same API, and the region is selected "
        "when the workspace is created."
    ),
}

CONCEPT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "auth": ("sso", "saml", "okta", "scim", "login", "authentication", "signin"),
    "certificate": ("certificate", "cert", "signing", "rotate", "expires", "expiration"),
    "rate-limit": ("rate", "limit", "throttle", "throttled", "429", "rejected", "too often"),
    "retry": ("retry", "retries", "retried", "backoff", "jitter", "attempt"),
    "idempotency": (
        "idempotency", "idempotent", "duplicate", "charges", "two", "repeat",
        "paying", "twice", "billing",
    ),
    "circuit": (
        "circuit", "breaker", "dependency", "hammering", "broken", "failing",
        "collapsing", "wobbly", "cascading", "failures", "service",
    ),
    "backup": ("backup", "backups", "restore", "recovery", "retained", "kept"),
    "index": ("index", "hnsw", "ivfflat", "vector", "embedding", "memory", "search"),
    "error": ("error", "sqlstate", "err", "code", "relation", "table", "migration"),
    "webhook": ("webhook", "callback", "event", "replay", "signed", "delivery"),
    "pagination": ("pagination", "cursor", "page", "pages", "traverse"),
    "billing": ("invoice", "billing", "refund", "charge", "payment", "tax", "vat", "fee"),
    "region": ("region", "eu", "us", "frankfurt", "virginia", "replication"),
}


class TemplateHypothesisGenerator:
    """Deterministic stand-in for the HyDE generation call.

    ``__call__(query)`` returns answer-shaped prose assembled from the concepts
    detected in the query. Nothing is retrieved while writing it, so it cannot
    leak the gold document. It is a *prior*, not a lookup.

    Replace it with ``lambda q: client.generate(HYDE_PROMPT.format(query=q))``
    in production; the rest of the pipeline does not change.
    """

    def __init__(self, max_concepts: int = 2, max_chars: int = 900) -> None:
        if max_concepts <= 0:
            raise ValueError("max_concepts must be positive")
        self.max_concepts = max_concepts
        self.max_chars = max_chars
        self.calls = 0

    def concepts(self, query: str) -> list[str]:
        terms = set(tokenize(query))
        scored: list[tuple[int, str]] = []
        for concept, keywords in CONCEPT_KEYWORDS.items():
            hits = len(terms & set(keywords))
            if hits:
                scored.append((hits, concept))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [concept for _hits, concept in scored[: self.max_concepts]]

    def __call__(self, query: str) -> str:
        self.calls += 1
        concepts = self.concepts(query)
        if not concepts:
            # No domain anchor. A real model would still write something; the
            # stand-in echoes the keywords so retrieval is not a no-op.
            body = f"{keywords_only(query)} is described in the documentation."
        else:
            body = " ".join(CONCEPT_PASSAGES[concept] for concept in concepts)
        return body[: self.max_chars]


def hyde_document(query: str, generate: Callable[[str], str] | None = None) -> str:
    return (generate or TemplateHypothesisGenerator())(query)


# ---------------------------------------------------------------------------
# 5. Retrieval stack, held constant across pipelines
# ---------------------------------------------------------------------------

CONCEPTS: dict[str, str] = {
    "refund": "money_return", "credit": "money_return", "reimburse": "money_return",
    "invoice": "billing", "invoices": "billing", "billing": "billing", "charge": "billing",
    "charges": "billing", "payment": "billing", "payments": "billing", "fee": "billing",
    "fees": "billing", "tax": "billing", "vat": "billing",
    "sso": "auth", "saml": "auth", "okta": "auth", "login": "auth", "signin": "auth",
    "authentication": "auth", "mfa": "auth",
    "scim": "provisioning", "provisioning": "provisioning", "sync": "provisioning",
    "certificate": "certificate", "cert": "certificate", "signing": "certificate",
    "rotate": "rotate", "rotation": "rotate", "renew": "rotate",
    "expires": "expire", "expire": "expire", "expiration": "expire",
    "rate": "rate_limit", "throttle": "rate_limit", "throttled": "rate_limit",
    "throttling": "rate_limit", "429": "rate_limit",
    "limited": "rate_limit",
    "retry": "retry", "retries": "retry", "retried": "retry", "backoff": "retry",
    "jitter": "retry", "wait": "retry", "again": "retry",
    "idempotency": "idempotent", "idempotent": "idempotent", "duplicate": "idempotent",
    "repeat": "idempotent",
    "circuit": "circuit", "breaker": "circuit", "hammering": "circuit",
    "collapsing": "circuit", "failing": "circuit", "broken": "circuit",
    "protect": "circuit", "shield": "circuit",
    "backup": "backup", "backups": "backup", "restore": "backup", "recovery": "backup",
    "retained": "retention", "retention": "retention", "kept": "retention",
    "keep": "retention", "keep": "retention",
    "index": "index", "indices": "index", "hnsw": "graph_index",
    "ivfflat": "cluster_index", "cluster": "cluster_index", "clusters": "cluster_index",
    "vector": "vector", "vectors": "vector", "embedding": "vector", "embeddings": "vector",
    "memory": "memory", "ram": "memory", "storage": "memory",
    "less": "scarce", "lower": "scarce", "small": "scarce", "tight": "scarce",
    "cheap": "cheap", "cheaper": "cheap", "expensive": "expensive",
    "error": "error", "errors": "error", "sqlstate": "error", "code": "error",
    "codes": "error", "relation": "error", "table": "error", "migration": "error",
    "webhook": "webhook", "webhooks": "webhook", "callback": "webhook",
    "event": "webhook", "events": "webhook", "replay": "webhook", "delivery": "webhook",
    "pagination": "pagination", "cursor": "pagination", "page": "pagination",
    "pages": "pagination", "traverse": "pagination",
    "region": "region", "eu": "region", "us": "region", "frankfurt": "region",
    "virginia": "region", "replication": "region",
    "audit": "audit", "logs": "audit", "log": "audit",
    "encryption": "security", "encrypted": "security", "aes": "security",
    "tls": "security", "kms": "security", "security": "security",
    "downtime": "availability", "availability": "availability", "uptime": "availability",
    "deploy": "deploy", "deployment": "deploy", "drain": "deploy", "draining": "deploy",
}


class BM25Index:
    def __init__(self, docs: Sequence[Doc], k1: float = 1.5, b: float = 0.75) -> None:
        if k1 < 0:
            raise ValueError("k1 must be non-negative")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be in [0, 1]")
        self.docs = list(docs)
        self.k1 = k1
        self.b = b
        self.terms = [content_terms(doc.searchable) for doc in self.docs]
        self.lengths = [len(terms) for terms in self.terms]
        self.avgdl = sum(self.lengths) / len(self.lengths) if self.lengths else 0.0
        self.tf: list[dict[str, int]] = []
        df: dict[str, int] = {}
        for terms in self.terms:
            counts: dict[str, int] = {}
            for term in terms:
                counts[term] = counts.get(term, 0) + 1
            self.tf.append(counts)
            for term in counts:
                df[term] = df.get(term, 0) + 1
        total = len(self.docs)
        self.idf = {
            term: math.log(1.0 + (total - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score(self, query: str, index: int) -> float:
        terms = content_terms(query)
        counts = self.tf[index]
        length = self.lengths[index]
        total = 0.0
        for term in terms:
            frequency = counts.get(term)
            if not frequency:
                continue
            norm = 1.0 - self.b + self.b * (length / self.avgdl if self.avgdl else 0.0)
            total += self.idf.get(term, 0.0) * (
                frequency * (self.k1 + 1.0) / (frequency + self.k1 * norm)
            )
        return total

    def search(self, query: str, limit: int = 10) -> list[SearchHit]:
        if limit <= 0:
            raise ValueError("limit must be positive")
        scored = [(doc.doc_id, self.score(query, index)) for index, doc in enumerate(self.docs)]
        scored = [(doc_id, score) for doc_id, score in scored if score > 0.0]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return [
            SearchHit(doc_id, score, rank, "bm25")
            for rank, (doc_id, score) in enumerate(scored[:limit], start=1)
        ]


class ConceptEncoder:
    """Signed feature hashing with a concept map.

    Same contract as the bi-encoders in topics 30 and 31: one text at a time,
    no pair interaction. It preserves *concepts* and blurs literal strings,
    which is why it is a useful partner for BM25 and a poor fit for codes.
    """

    def __init__(self, dimensions: int = 4096) -> None:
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
                features.append("c:<code>")
            else:
                features.append("w:" + term)
        features += [f"b:{a}_{b}" for a, b in zip(terms, terms[1:])]
        return features

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for feature in self._features(text):
            index = self._stable_int("f:" + feature) % self.dimensions
            sign = 1.0 if self._stable_int("s:" + feature) % 2 == 0 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector] if norm else vector


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError("vectors must have the same dimension")
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class DenseIndex:
    def __init__(
        self,
        docs: Sequence[Doc],
        encoder: ConceptEncoder | None = None,
        min_score: float = 0.05,
    ) -> None:
        if not 0.0 <= min_score < 1.0:
            raise ValueError("min_score must be in [0, 1)")
        self.docs = list(docs)
        self.encoder = encoder or ConceptEncoder()
        self.min_score = min_score
        self.vectors = [self.encoder.embed(doc.searchable) for doc in self.docs]

    def search(self, text: str, limit: int = 10) -> list[SearchHit]:
        if limit <= 0:
            raise ValueError("limit must be positive")
        query_vector = self.encoder.embed(text)
        scored = [
            (doc.doc_id, cosine(query_vector, vector))
            for doc, vector in zip(self.docs, self.vectors)
        ]
        scored = [(doc_id, score) for doc_id, score in scored if score >= self.min_score]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return [
            SearchHit(doc_id, score, rank, "dense")
            for rank, (doc_id, score) in enumerate(scored[:limit], start=1)
        ]


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]],
    k: int = 60,
    limit: int = 10,
) -> list[SearchHit]:
    if k < 0:
        raise ValueError("k must be non-negative")
    if limit <= 0:
        raise ValueError("limit must be positive")
    scores: dict[str, float] = {}
    for ranking in rankings:
        seen: set[str] = set()
        for rank, doc_id in enumerate(ranking, start=1):
            if doc_id in seen:
                continue
            seen.add(doc_id)
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return [
        SearchHit(doc_id, score, rank, "rrf")
        for rank, (doc_id, score) in enumerate(ordered[:limit], start=1)
    ]


@dataclass
class RetrievalStack:
    """BM25 + dense, fused. Identical for every pipeline in the comparison."""

    docs: Sequence[Doc]
    rrf_k: int = 60

    def __post_init__(self) -> None:
        self.bm25 = BM25Index(self.docs)
        self.dense = DenseIndex(self.docs)

    def candidate_depth(self, limit: int) -> int:
        """How deep to pull from each retriever before fusing.

        The fused list only needs ``limit`` results, but a document that is #1
        on one retriever and #13 on the other is still a strong consensus hit.
        A 2x window silently dropped exactly that agreement on ``ERR_42P01``:
        BM25 ranked ``postgres-errors`` first while dense ranked it 13th, so
        the 10-deep dense list never saw it and the fused result fell back to
        an alphabetical tie. Pull wide enough that cross-retriever agreement
        survives the fusion.
        """
        return max(limit * 4, 20)

    def search(self, query: str, limit: int = 5) -> list[SearchHit]:
        depth = self.candidate_depth(limit)
        lexical = [hit.doc_id for hit in self.bm25.search(query, depth)]
        semantic = [hit.doc_id for hit in self.dense.search(query, depth)]
        return reciprocal_rank_fusion([lexical, semantic], k=self.rrf_k, limit=limit)

    def search_dense(self, text: str, limit: int = 5) -> list[SearchHit]:
        return self.dense.search(text, limit)

    def search_many(self, queries: Sequence[str], limit: int = 5) -> list[SearchHit]:
        """RRF over BM25 and dense lists for every query variant.

        Multi-query expansion is exactly this: each paraphrase gets its own
        pair of ranked lists, and consensus across paraphrases wins. A document
        found by only one bad paraphrase cannot dominate.
        """
        rankings: list[list[str]] = []
        depth = self.candidate_depth(limit)
        for query in queries:
            rankings.append([hit.doc_id for hit in self.bm25.search(query, depth)])
            rankings.append([hit.doc_id for hit in self.dense.search(query, depth)])
        return reciprocal_rank_fusion(rankings, k=self.rrf_k, limit=limit)


# ---------------------------------------------------------------------------
# 6. Latency and the timeout fallback
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StageCost:
    name: str
    p50_ms: float
    p95_ms: float

    def __post_init__(self) -> None:
        if self.p50_ms < 0 or self.p95_ms < self.p50_ms:
            raise ValueError("require 0 <= p50 <= p95")


DEFAULT_COSTS: Mapping[str, StageCost] = {
    "standalone_rewrite": StageCost("standalone_rewrite", 180.0, 420.0),
    "multi_query": StageCost("multi_query", 320.0, 700.0),
    "hyde_generate": StageCost("hyde_generate", 480.0, 1100.0),
    "hyde_embed": StageCost("hyde_embed", 6.0, 12.0),
    "retrieval": StageCost("retrieval", 12.0, 24.0),
}


@dataclass(frozen=True)
class Budget:
    p95_ms: float

    def __post_init__(self) -> None:
        if self.p95_ms <= 0:
            raise ValueError("p95_ms must be positive")

    def fits(self, *stages: str, costs: Mapping[str, StageCost] | None = None) -> bool:
        table = costs or DEFAULT_COSTS
        total = sum(table[name].p95_ms for name in stages)
        return total <= self.p95_ms

    def total(self, *stages: str, costs: Mapping[str, StageCost] | None = None) -> float:
        table = costs or DEFAULT_COSTS
        return sum(table[name].p95_ms for name in stages)


def with_deadline(
    generate: Callable[[str], str],
    fallback: str,
    budget: Budget,
    stage: str = "hyde_generate",
    costs: Mapping[str, StageCost] | None = None,
) -> tuple[str, bool]:
    """Run a generator only if its p95 fits the budget.

    Deterministic timeout policy: the decision is made *before* the call from
    the stage's measured p95, so tests do not sleep and production does not
    gamble. A real client still needs a wall-clock timeout as a second line of
    defence; this models the admission decision, not the socket.
    """
    table = costs or DEFAULT_COSTS
    if table[stage].p95_ms > budget.p95_ms:
        return fallback, False
    return generate(fallback), True


# ---------------------------------------------------------------------------
# 7. The pipelines, measured on one fixture
# ---------------------------------------------------------------------------


def make_standalone(query: EvalQuery, config: GuardConfig | None = None) -> RewriteDecision:
    """Resolve the turn, scrub PII, then guard. Never raises."""
    config = config or GuardConfig()
    scrubbed, redactions = scrub_pii(query.text)
    if len(scrubbed) > config.max_query_chars:
        scrubbed = scrubbed[: config.max_query_chars]
    standalone, _antecedent = resolve_coreference(scrubbed, query.history)
    decision = guard_rewrite(scrubbed, standalone, config)
    return RewriteDecision(
        original=query.text,
        rewritten=decision.rewritten,
        accepted=decision.accepted,
        reason=decision.reason,
        drift=decision.drift,
        redactions=redactions,
    )


def guarded_expansions(
    query: str,
    n: int = 3,
    config: GuardConfig | None = None,
) -> tuple[list[str], list[RewriteDecision]]:
    config = config or GuardConfig()
    decisions = [guard_expansion(query, variant, config) for variant in expand_query(query, n)]
    return [d.rewritten for d in decisions if d.accepted], decisions


def guarded_hypothesis(
    query: str,
    generate: Callable[[str], str] | None = None,
    config: GuardConfig | None = None,
) -> tuple[str | None, RewriteDecision]:
    """Generate a HyDE passage and check it keeps the query's anchors.

    HyDE output is not a rewrite and must not be judged by rewrite drift: it is
    *supposed* to add document vocabulary. The only hard requirements are that
    it does not drop an identifier or flip a negation, because those are the
    query's non-negotiable anchors.
    """
    config = config or GuardConfig()
    passage = hyde_document(query, generate)
    if not passage.strip():
        return None, RewriteDecision(query, passage, False, "empty hypothesis", 1.0)
    missing_codes = code_tokens(query) - code_tokens(passage)
    if missing_codes:
        return None, RewriteDecision(
            query, passage, False,
            f"hypothesis dropped identifier(s): {sorted(missing_codes)}", 1.0,
        )
    if has_negation(query) and not has_negation(passage):
        return None, RewriteDecision(
            query, passage, False,
            "hypothesis dropped negation", 1.0,
        )
    if len(passage) > config.max_chars_for_hypothesis:
        return None, RewriteDecision(
            query, passage, False,
            f"hypothesis exceeds {config.max_chars_for_hypothesis} chars", 1.0,
        )
    return passage, RewriteDecision(query, passage, True, "anchors preserved", 0.0)


@dataclass(frozen=True)
class RewritePlan:
    """Which transformations the policy will attempt, and why not the others."""

    expand: bool
    hyde: bool
    reason: str


def plan_rewrite(query: str) -> RewritePlan:
    """Decide which transformations are worth attempting.

    This is the "when rewriting hurts" rule, enforced rather than documented:

    - **Negation**: a paraphrase that drops ``not`` inverts the answer. HyDE is
      worse: the passage asserts the positive form, so the hypothetical pulls
      retrieval toward the wrong polarity.
    - **Opaque identifiers**: when every content term carries a digit
      (``ERR_42P01``, ``hnsw.ef_search``), the query is already a perfect
      lexical key. Expansion adds prose, HyDE adds generic prose, and both
      dilute the exact match.
    - **Very short keyword queries**: one or two content terms have little
      context to expand from, and the expansions are mostly the templates.
    """
    terms = content_terms(query)
    codes = code_tokens(query)
    code_only = bool(terms) and bool(codes) and all(_CODE_RE.search(term) for term in terms)
    if has_negation(query):
        return RewritePlan(False, False, "negation: paraphrases may flip polarity")
    if code_only:
        return RewritePlan(False, False, "identifier query: expansion dilutes the exact key")
    if len(terms) <= 2:
        return RewritePlan(False, False, "keyword query: not enough context to expand")
    return RewritePlan(True, True, "natural-language query")


def build_generation_context(
    query: str,
    retrieved: Sequence[Doc],
    hypothetical: str | None = None,
) -> dict:
    """Assemble the answer-generation payload from **real documents only**.

    HyDE's contract is explicit: the hypothetical document is a retrieval
    probe, never evidence. This function is the enforcement point. It takes the
    hypothetical as an argument so callers cannot accidentally leave it in the
    document list, and it never returns it. Keeping the parameter visible makes
    the omission auditable in a trace.
    """
    return {
        "query": query,
        "passages": [{"doc_id": doc.doc_id, "title": doc.title, "text": doc.text} for doc in retrieved],
        "hypothesis_used_for_retrieval_only": hypothetical is not None,
    }


def evaluate(
    stack: RetrievalStack,
    queries: Sequence[EvalQuery],
    search: Callable[[EvalQuery], tuple[list[SearchHit], str]],
    method: str,
    k: int = 5,
) -> EvalResult:
    hits = 0
    rr = 0.0
    per_query: list[tuple[str, str, int | None, str]] = []
    for query in queries:
        results, used = search(query)
        rank = next(
            (hit.rank for hit in results if hit.doc_id == query.expected_doc),
            None,
        )
        if rank is not None:
            hits += 1
            rr += 1.0 / rank
        per_query.append((query.query_id, query.family, rank, used))
    return EvalResult(method, hits / len(queries), rr / len(queries), per_query)


def baseline_search(stack: RetrievalStack) -> Callable[[EvalQuery], tuple[list[SearchHit], str]]:
    def run(query: EvalQuery) -> tuple[list[SearchHit], str]:
        return stack.search(query.text, 5), query.text

    return run


def standalone_search(
    stack: RetrievalStack,
    config: GuardConfig | None = None,
) -> Callable[[EvalQuery], tuple[list[SearchHit], str]]:
    def run(query: EvalQuery) -> tuple[list[SearchHit], str]:
        decision = make_standalone(query, config)
        return stack.search(decision.used, 5), decision.used

    return run


def multi_query_search(
    stack: RetrievalStack,
    n: int = 3,
    config: GuardConfig | None = None,
) -> Callable[[EvalQuery], tuple[list[SearchHit], str]]:
    def run(query: EvalQuery) -> tuple[list[SearchHit], str]:
        base = make_standalone(query, config).used
        if not plan_rewrite(base).expand:
            return stack.search(base, 5), base
        variants, _decisions = guarded_expansions(base, n, config)
        if not variants:
            return stack.search(base, 5), base
        return stack.search_many([base, *variants], 5), " | ".join([base, *variants])

    return run


def hyde_search(
    stack: RetrievalStack,
    generate: Callable[[str], str] | None = None,
    include_query: bool = True,
    config: GuardConfig | None = None,
    ignore_policy: bool = False,
) -> Callable[[EvalQuery], tuple[list[SearchHit], str]]:
    """HyDE: dense retrieval on the hypothetical, optionally fused with the query.

    The paper's practical note is that including the original query as one more
    hypothesis stabilises results. Fusing the raw-query lists with the
    hypothetical lists does exactly that.

    ``ignore_policy=True`` is the teaching switch. It runs HyDE even on
    identifier and negation queries, which is how the measured downside in the
    demo is produced. The default honours ``plan_rewrite`` so a production
    composition cannot accidentally apply HyDE where it is known to hurt.
    """

    def run(query: EvalQuery) -> tuple[list[SearchHit], str]:
        base = make_standalone(query, config).used
        if not ignore_policy and not plan_rewrite(base).hyde:
            return stack.search(base, 5), base
        passage, _decision = guarded_hypothesis(base, generate, config)
        if passage is None:
            return stack.search(base, 5), base
        hypothesis_hits = [hit.doc_id for hit in stack.search_dense(passage, 10)]
        if not include_query:
            return reciprocal_rank_fusion([hypothesis_hits], k=stack.rrf_k, limit=5), "<hyde>"
        query_hits = stack.search(base, 10)
        return (
            reciprocal_rank_fusion(
                [hypothesis_hits, [hit.doc_id for hit in query_hits]],
                k=stack.rrf_k,
                limit=5,
            ),
            "<hyde> + " + base,
        )

    return run


def full_pipeline_search(
    stack: RetrievalStack,
    generate: Callable[[str], str] | None = None,
    n_expansions: int = 3,
    config: GuardConfig | None = None,
) -> Callable[[EvalQuery], tuple[list[SearchHit], str]]:
    """The guarded combination: standalone, expansions, HyDE, one RRF.

    Every transformation is optional and every one must pass the guard. This is
    the shape a production pipeline should have: the original query always
    contributes a list, so a bad rewrite can only add noise, not remove signal.
    """

    def run(query: EvalQuery) -> tuple[list[SearchHit], str]:
        base = make_standalone(query, config).used
        plan = plan_rewrite(base)
        if not plan.expand and not plan.hyde:
            return stack.search(base, 5), base
        variants = guarded_expansions(base, n_expansions, config)[0] if plan.expand else []
        passage = guarded_hypothesis(base, generate, config)[0] if plan.hyde else None
        rankings: list[list[str]] = []
        used = [base]
        depth = stack.candidate_depth(5)
        for text in [base, *variants]:
            rankings.append([hit.doc_id for hit in stack.bm25.search(text, depth)])
            rankings.append([hit.doc_id for hit in stack.dense.search(text, depth)])
        if passage is not None:
            rankings.append([hit.doc_id for hit in stack.search_dense(passage, depth)])
            used.append("<hyde>")
        return reciprocal_rank_fusion(rankings, k=stack.rrf_k, limit=5), " + ".join(used)

    return run


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------

SAMPLE_DOCS: tuple[Doc, ...] = (
    # --- conversational targets -------------------------------------------
    Doc(
        "cert-rotation",
        "Rotate the SAML signing certificate",
        "Rotate the signing certificate before it expires. Upload the new certificate first, "
        "wait for propagation to every identity provider, then remove the previous one. Use "
        "an overlap window so that active SSO sessions are not interrupted. A rotation without "
        "an overlap logs users out.",
        ("auth", "certificate"),
    ),
    Doc(
        "sso-setup",
        "Configure SAML SSO with Okta",
        "Create an enterprise application in Okta, exchange metadata, and map the email and "
        "groups claims. SCIM provisioning synchronises users. Maintain a break-glass admin "
        "account in case the identity provider is unavailable.",
        ("auth", "sso"),
    ),
    Doc(
        "deploy-drain",
        "Zero-downtime deploys",
        "During a deploy the load balancer stops sending new requests to a draining instance. "
        "In-flight requests finish within a 30-second grace period. Draining is automatic and "
        "requires no operator action.",
        ("ops", "deploy"),
    ),
    Doc(
        "ivfflat",
        "IVFFlat index for large corpora",
        "pgvector supports IVFFlat. It clusters vectors with k-means and probes only the "
        "nearest lists. It uses less memory than HNSW and is fast to rebuild, but the default "
        "probes can silently reduce recall. Build the index after the table has data.",
        ("pgvector", "index"),
    ),
    Doc(
        "hnsw",
        "HNSW index",
        "pgvector supports HNSW. It builds a multilayer graph with no training step. It is fast "
        "and supports incremental inserts, but it is memory-hungry and needs a large RAM budget. "
        "Raise hnsw.ef_search to trade latency for recall.",
        ("pgvector", "index"),
    ),
    Doc(
        "index-overview",
        "Choosing a vector index",
        "pgvector supports HNSW and IVFFlat. HNSW favours latency and recall at the cost of "
        "memory. IVFFlat favours memory and rebuild time at the cost of recall. Benchmark both "
        "on your own vectors before choosing.",
        ("pgvector", "index"),
    ),
    Doc(
        "backup",
        "Backup schedule and recovery",
        "Backups run every six hours and are available for 35 days. Point-in-time recovery "
        "covers the last seven days. Backup data is encrypted and stored in a separate region "
        "from the primary database.",
        ("ops", "backup"),
    ),
    Doc(
        "security-keys",
        "Key management",
        "Encryption keys live in the managed KMS and rotate every 90 days. Old key versions "
        "remain so that previously encrypted data can still be decrypted. Access to the KMS "
        "requires hardware MFA.",
        ("security", "keys"),
    ),
    Doc(
        "webhook-retry",
        "Webhook delivery retries",
        "Webhook payloads are signed with HMAC-SHA256. Failed deliveries are retried six times "
        "over 24 hours with exponential backoff. After the final attempt the delivery is marked "
        "failed and the failure is visible in the dashboard. Endpoints must be idempotent "
        "because that event can arrive more than once.",
        ("api", "webhooks"),
    ),
    Doc(
        "rate-limit",
        "Rate limits and Retry-After",
        "Traffic is capped at 600 per minute per token. A throttled call receives HTTP 429 "
        "with a Retry-After header. Wait for the indicated interval, then retry with exponential "
        "backoff and jitter. Cap the number of attempts and honour the server's wait time.",
        ("api", "rate-limit"),
    ),
    Doc(
        "idempotency",
        "Idempotency keys",
        "Write operations accept an Idempotency-Key header. Generate the key before the first "
        "attempt and reuse it with the identical body on every retry. The server returns the "
        "original response instead of creating a duplicate record. Repeat operations with that key "
        "never produce a duplicate charge.",
        ("api", "idempotency"),
    ),
    Doc(
        "circuit-breaker",
        "Circuit breaker",
        "A circuit breaker stops calls to a failing dependency after a threshold of errors. It "
        "opens for a cooldown and then allows a single half-open trial. This prevents a single "
        "failing dependency from exhausting the caller's connection pool and gives the "
        "dependency room to recover.",
        ("reliability", "circuit-breaker"),
    ),
    Doc(
        "postgres-errors",
        "PostgreSQL error codes",
        "SQLSTATE ERR_42P01 means the relation does not exist. It usually indicates a missing "
        "table, a wrong search_path, or a migration that did not run. Read the code before "
        "searching the message text: the code is stable, the message is not.",
        ("postgres", "errors"),
    ),
    Doc(
        "mysql-errors",
        "MySQL error codes",
        "MySQL error 1146 means the table does not exist. Check the selected database and run "
        "SHOW TABLES. MySQL does not use PostgreSQL SQLSTATE codes, so read the MySQL manual "
        "rather than a PostgreSQL error list.",
        ("mysql", "errors"),
    ),
    Doc(
        "pagination",
        "Cursor pagination",
        "List endpoints use an opaque next_cursor. Page size defaults to 50 and is capped at "
        "200. Clients must not construct or parse the cursor. A cursor expires after 24 hours, "
        "and records deleted between pages are omitted from later results.",
        ("api", "pagination"),
    ),
    Doc(
        "eu-region",
        "EU region",
        "The EU region stores customer data in Frankfurt. Data does not leave the EU region "
        "unless an administrator enables cross-region replication. The EU region exposes the "
        "full endpoint set of the US region.",
        ("regions",),
    ),
    Doc(
        "plan-basic",
        "Basic plan",
        "The Basic plan costs $19 per month and includes email support and 10 GB of storage. "
        "SSO is not part of the Basic plan; teams that need SAML or SCIM must upgrade to Pro. "
        "API access is limited to 1,000 requests per day.",
        ("plans",),
    ),
    Doc(
        "plan-pro",
        "Pro plan",
        "The Pro plan costs $99 per month and includes SSO with SAML, SCIM, and Okta "
        "integration, audit logs, and 1 TB of storage. It also includes priority support and "
        "100,000 API requests per day.",
        ("plans",),
    ),
    Doc(
        "billing",
        "Invoices and credit notes",
        "An invoice lists the recurring plan fee, usage charges, and applicable VAT. A credit "
        "note is issued when a refund changes the taxable amount. Duplicate charges are "
        "reversed through billing support. Payment terms and the renewal date appear on the "
        "invoice.",
        ("billing",),
    ),
    Doc(
        "audit-log",
        "Audit logs",
        "Audit logs record every authentication and permission change. Logs are available for "
        "90 days in the compliance workspace. Access requires the admin role, and exports to "
        "S3 are encrypted with SSE-KMS.",
        ("compliance", "audit"),
    ),
    # --- distractors: generic vocabulary that absorbs vague turns ----------
    Doc(
        "status-page",
        "Status page",
        "The public status page reports incidents and maintenance windows. Subscribe by email "
        "or RSS. Updates are posted within 15 minutes of an incident. Historical uptime is "
        "shown per region.",
        ("support",),
    ),
    Doc(
        "onboarding",
        "Onboarding checklist",
        "Create a workspace, invite teammates, connect an identity provider, and import data. "
        "The checklist tracks each step. Most teams finish in a day.",
        ("support",),
    ),
    Doc(
        "sdk-versions",
        "SDK versions",
        "Official SDKs are published for Python, TypeScript, Go, and Java. Pin a major version "
        "and read the changelog before upgrading. Deprecated versions stop receiving fixes "
        "after 12 months.",
        ("api", "sdk"),
    ),
    Doc(
        "data-export",
        "Data export",
        "Workspace admins can export audit logs and invoices to S3. Create an export job, "
        "choose a date range, and provide a bucket with the required write policy. Exports are "
        "encrypted with SSE-KMS.",
        ("compliance", "export"),
    ),
)

SAMPLE_QUERIES: tuple[EvalQuery, ...] = (
    # Conversational follow-ups: the turn alone is under-specified.
    EvalQuery(
        "c-cert",
        "How long does it take?",
        "cert-rotation",
        "conversational",
        (Turn("How do I rotate the signing certificate for SAML SSO?"),),
        "pronoun 'it' refers to the rotation; the turn alone has no anchor",
    ),
    EvalQuery(
        "c-index",
        "Is there a cheaper one?",
        "ivfflat",
        "conversational",
        (Turn("Which pgvector index uses less memory for a large corpus?"),),
        "'one' refers to an index; the comparison lives in the previous turn",
    ),
    EvalQuery(
        "c-backup",
        "And how long are they kept?",
        "backup",
        "conversational",
        (Turn("How often are backups taken?"),),
        "'they' refers to backups; the turn alone carries no anchor",
    ),
    EvalQuery(
        "c-webhook",
        "Does it ever give up?",
        "webhook-retry",
        "conversational",
        (Turn("What happens when a webhook delivery fails?"),),
        "'it' refers to the delivery; the turn alone has no anchor",
    ),
    # Under-specified single turns: the user's vocabulary misses the corpus.
    EvalQuery(
        "h-throttle",
        "client keeps getting rejected when it calls the API too often",
        "rate-limit",
        "underspecified",
        (),
        "corpus says 'throttled', '429', and 'rate limit', not 'rejected'",
    ),
    EvalQuery(
        "h-duplicate",
        "how do I avoid paying twice for the same request",
        "idempotency",
        "underspecified",
        (),
        "corpus says 'duplicate charge' and 'identical body', not 'paying twice'",
    ),
    EvalQuery(
        "h-shield",
        "what keeps a wobbly service from cascading failures",
        "circuit-breaker",
        "underspecified",
        (),
        "corpus says 'failing dependency' and 'repeated errors'",
    ),
    # Adversarial: rewriting is expected to lose here.
    EvalQuery(
        "x-code",
        "ERR_42P01",
        "postgres-errors",
        "adversarial",
        (),
        "exact code; a hypothesis collapses every identifier into one feature",
    ),
    EvalQuery(
        "x-negation",
        "Which plan does not include SSO?",
        "plan-basic",
        "adversarial",
        (),
        "expansion or HyDE can drop 'not' and invert the answer",
    ),
    EvalQuery(
        "x-short",
        "hnsw.ef_search",
        "hnsw",
        "adversarial",
        (),
        "a single knob name; expansion adds prose, not signal",
    ),
)

def demo() -> None:
    stack = RetrievalStack(SAMPLE_DOCS)
    pipelines = [
        ("baseline (raw turn)", baseline_search(stack)),
        ("standalone", standalone_search(stack)),
        ("standalone + multi-query", multi_query_search(stack, 3)),
        ("HyDE (unguarded)", hyde_search(stack, ignore_policy=True)),
        ("full guarded pipeline", full_pipeline_search(stack, n_expansions=3)),
    ]
    results = [
        evaluate(stack, SAMPLE_QUERIES, search, name, 5)
        for name, search in pipelines
    ]

    print("Topic 32 - query rewriting, expansion, and HyDE")
    print(f"documents={len(SAMPLE_DOCS)} queries={len(SAMPLE_QUERIES)} "
          f"(4 conversational, 3 underspecified, 3 adversarial)")
    print()
    print("quality (top-5, fixed BM25+dense+RRF retrieval for every row):")
    for result in results:
        print("  " + result.row())
    print()
    print("by query family:")
    print(f"  {'pipeline':<24} {'conversational':>22} {'underspecified':>22} {'adversarial':>22}")
    for result in results:
        families = result.by_family()
        cells = []
        for family in ("conversational", "underspecified", "adversarial"):
            hit, mrr = families.get(family, (0.0, 0.0))
            cells.append(f"hit={hit:.2f} mrr={mrr:.2f}".rjust(22))
        print(f"  {result.method:<24} " + " ".join(cells))
    print()
    print("per-query answer rank ('-' = not in top 5):")
    print(f"  {'query':<12} {'family':<15} {'raw':>4} {'stand':>6} {'multi':>6} "
          f"{'hyde':>5} {'full':>5}")
    ranks = {
        result.method: {
            query_id: rank for query_id, _family, rank, _used in result.per_query
        }
        for result in results
    }
    for query in SAMPLE_QUERIES:
        cells = []
        for result in results:
            rank = ranks[result.method][query.query_id]
            cells.append(f"{str(rank) if rank is not None else '-':>5}")
        print(f"  {query.query_id:<12} {query.family:<15} " + " ".join(cells))
    print()
    print("rewrite policy on the raw turn (pipelines re-plan after standalone-ification):")
    for query in SAMPLE_QUERIES:
        plan = plan_rewrite(query.text)
        used = []
        if plan.expand:
            used.append("expand")
        if plan.hyde:
            used.append("hyde")
        print(f"  {query.query_id:<12} {'+'.join(used) if used else 'none':<8} {plan.reason}")
    print()
    print("standalone rewrites (accepted/rejected and why):")
    for query in SAMPLE_QUERIES:
        if not query.history:
            continue
        decision = make_standalone(query)
        print(f"  {query.query_id}: {query.text}")
        print(f"    -> {decision.used}")
        print(f"    {decision.row()}")
    print()
    print("expansion and the drift guard:")
    for query_id in ("h-throttle", "x-code", "x-negation", "x-short"):
        query = next(item for item in SAMPLE_QUERIES if item.query_id == query_id)
        accepted, decisions = guarded_expansions(query.text, 3)
        plan = plan_rewrite(query.text)
        print(f"  {query_id}: {query.text}")
        if not plan.expand:
            print(f"    policy declines expansion ({plan.reason}); "
                  f"guard alone would accept {len(accepted)}")
        for decision in decisions:
            print(f"    {decision.row()}")
            print(f"      candidate: {decision.rewritten[:100]}")
    print()
    print("HyDE: the hypothesis is a retrieval probe, never evidence:")
    generate = TemplateHypothesisGenerator()
    for query_id in ("h-throttle", "x-code"):
        query = next(item for item in SAMPLE_QUERIES if item.query_id == query_id)
        passage, decision = guarded_hypothesis(query.text, generate)
        print(f"  {query_id}: {decision.row()}")
        if passage:
            print(f"    hypothetical: {passage[:110]}...")
    print()
    print("PII is scrubbed before any rewrite leaves the process:")
    dirty = "My email is ada@example.com and my card is 4111 1111 1111 1111, why is login failing?"
    clean, kinds = scrub_pii(dirty)
    print(f"  sent: {clean}")
    print(f"  redacted kinds: {list(kinds)}")
    print()
    print("latency admission (p95, from the stage table):")
    budget = Budget(p95_ms=800.0)
    for label, stages in (
        ("standalone", ("standalone_rewrite", "retrieval")),
        ("standalone + multi-query", ("standalone_rewrite", "multi_query", "retrieval")),
        ("HyDE", ("standalone_rewrite", "hyde_generate", "hyde_embed", "retrieval")),
    ):
        total = budget.total(*stages)
        verdict = "fits" if budget.fits(*stages) else "over budget -> fall back"
        print(f"  {label:<24} p95={total:>6.0f} ms  budget={budget.p95_ms:.0f} ms  {verdict}")
    fallback, used = with_deadline(generate, "raw query", Budget(p95_ms=300.0))
    print(f"  300 ms budget: HyDE used={used}, fallback text={fallback!r}")
    print()
    print("prompt contracts (the deterministic stand-ins approximate these):")
    print("  standalone:", STANDALONE_PROMPT.splitlines()[0])
    print("  expansion :", EXPANSION_PROMPT.splitlines()[0])
    print("  hyde      :", HYDE_PROMPT.splitlines()[0])


if __name__ == "__main__":
    demo()
