"""Deterministic, dependency-free providers for the offline demo.

These are **not** a replacement for a real embedding model or LLM. They exist so the
one-command local demo works without an API key, using the real corpus and the real
retrieval/answer pipeline:

* :class:`LocalEmbeddingProvider` hashes unigrams and bigrams into a fixed-size vector
  (a signed hashing trick). Cosine similarity therefore tracks lexical overlap. It is
  deterministic across processes, machines, and Python versions because it uses
  ``hashlib`` rather than the salted built-in ``hash()``.
* :class:`LocalChatProvider` is extractive: it selects the sentences in the supplied
  evidence that best overlap the question and appends the marker of the block they came
  from. The output is grounded by construction and is labelled as a degraded local
  provider in the API response.

Both providers are honest about their limits: retrieval is lexical, answers are quotes,
and the UI shows a "local demo" badge.
"""

from __future__ import annotations

import hashlib
import html
import logging
import math
import re
from collections import Counter
from typing import Any

from sourceline.config import Settings
from sourceline.domain.citations import split_sentences
from sourceline.providers.base import ChatProvider, EmbeddingProvider

LOGGER = logging.getLogger(__name__)

LOCAL_EMBEDDING_MODEL = "local-hash-v1"
LOCAL_CHAT_MODEL = "local-extractive-v1"

_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_+.-]*")
_MARKER_RE = re.compile(r"\[\d{1,2}\]")
_BLOCK_RE = re.compile(
    r"^\[(?P<marker>\d{1,2})\]\s+(?P<title>.*?)\s+—\s+(?P<doc_id>\S+)\s+"
    r"\(lines (?P<start>\d+)-(?P<end>\d+)\)(?: > (?P<heading>[^\n]*))?\n+"
    r"<evidence>\n(?P<content>.*?)\n</evidence>",
    re.MULTILINE | re.DOTALL,
)
_QUESTION_RE = re.compile(r"<question>\n?(.*?)\n?</question>", re.DOTALL)
_LABEL_LINE_RE = re.compile(r"^[A-Z][A-Za-z0-9 &/+.,'()#-]{0,40}:")
_SENTENCE_END = (".", "!", "?", ":", ";")
_CONTINUATION_WORDS = frozenset(
    """
    a an the of and or with in on at to for by from as using that which is are was
    were be been being including per via into across within without
    """.split()
)
_CONTACT_LINE_RE = re.compile(
    r"(?:[\w.+-]+@[\w-]+\.[\w.]+)|(?:https?://|www\.)"
    r"|(?:\blinkedin\.com/|\bgithub\.com/|\bgitlab\.com/)",
    re.IGNORECASE,
)
_MONTHS = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)"
_DATE_SEGMENT = rf"{_MONTHS}\.?\s+\d{{4}}"
_DATE_RANGE_END_RE = re.compile(
    rf"{_DATE_SEGMENT}\s*[\u2013\u2014-]\s*(?:Present|{_DATE_SEGMENT})$",
    re.IGNORECASE,
)
_PAST_RANGE_RE = re.compile(
    rf"{_DATE_SEGMENT}\s*[\u2013\u2014-]\s*{_DATE_SEGMENT}", re.IGNORECASE
)
_EXPERIENCE_HEADING_RE = re.compile(r"\b(?:experience|employment)\b", re.IGNORECASE)
_CURRENT_QUESTION_RE = re.compile(
    r"\b(?:current|currently|present|now|latest|today)\b", re.IGNORECASE
)
_CURRENT_EVIDENCE_RE = re.compile(
    r"\b(?:present|current|currently|now|ongoing)\b", re.IGNORECASE
)
_SUMMARY_QUESTION_RE = re.compile(
    r"\bsummar\w*|\boverview\b|\bhigh[- ]level\b"
    r"|\bwhat(?:'s| is) (?:this|the) (?:document|resume|pdf|upload)(?: about)?\b"
    r"|\bdescribe (?:the|this) (?:document|resume|pdf|upload)\b",
    re.IGNORECASE,
)
_SUMMARY_HEADING_RE = re.compile(
    r"\b(?:summary|objective|profile|about|overview)\b", re.IGNORECASE
)
_EXPERIENCE_QUESTION_RE = re.compile(
    r"\b(?:compan(?:y|ies)|employers?|work(?:ed|ing)?|experience|jobs?|roles?"
    r"|positions?|career|history|tenure|when)\b",
    re.IGNORECASE,
)
_DATE_RANGE_ANY_RE = re.compile(
    rf"{_DATE_SEGMENT}\s*[\u2013\u2014-]\s*(?:Present|{_DATE_SEGMENT})",
    re.IGNORECASE,
)

# Deliberately small: enough to remove the worst noise without an NLP dependency.
STOPWORDS = frozenset(
    """
    a about above after again against all am an and any are as at be because been before
    being below between both but by can could did do does doing down during each few for
    from further had has have having he her here hers herself him himself his how i if in
    into is it its itself just me more most my myself no nor not now of off on once only
    or other our ours ourselves out over own same she should so some such than that the
    their theirs them themselves then there these they this those through to too under
    until up very was we were what when where which while who whom why will with would
    you your yours yourself yourselves use used using does explain describe tell give
    """.split()
)


# A deliberately small query-side thesaurus. It fixes the worst lexical misses of the
# local demo (a question asks for a "role" but the resume says "Consultant") without
# pretending to be semantic retrieval. Keys are stemmed content terms.
_QUERY_EXPANSIONS: dict[str, tuple[str, ...]] = {
    "role": ("title", "position", "designation", "consultant", "engineer", "developer", "job"),
    "current": ("present", "latest", "now", "role"),
    "bas": ("based", "base", "located", "location", "city", "place", "hyderabad", "india"),
    "locat": ("location", "city", "place", "base", "hyderabad", "india"),
    "live": ("location", "city", "place", "reside", "based"),
    "contact": ("email", "mail", "phone", "linkedin", "github", "portfolio", "reach"),
    "certification": ("certified", "certificate", "credential", "associate", "aws", "course"),
    "credential": ("certification", "certificate", "certified", "course"),
    "education": (
        "degree", "bachelor", "b.tech", "btech", "university", "college", "graduate",
        "cgpa", "gpa", "school", "intermediate",
    ),
    "educational": (
        "education", "degree", "bachelor", "b.tech", "btech", "university", "college",
        "graduate", "cgpa", "gpa", "school", "intermediate",
    ),
    "cgpa": ("gpa", "grade", "percentage", "marks", "score"),
    "publication": ("paper", "publish", "ieee", "research", "journal", "conference", "author"),
    "publish": ("paper", "ieee", "research", "journal", "conference"),
    "research": ("paper", "publication", "ieee", "project"),
    "project": ("application", "portal", "platform", "system", "built", "developed"),
    "application": ("project", "app", "platform", "system"),
    "technology": ("frameworks", "tools", "stacks", "language", "languages", "libraries"),
    "framework": ("technology", "tools", "stacks", "libraries"),
    "skill": ("language", "languages", "frameworks", "tools", "technology", "databases", "expertise"),
    "experience": ("work", "role", "intern", "employment", "company"),
    "company": (
        "employer", "organization", "firm", "experience", "employment", "work",
        "professional",
    ),
    "work": ("experience", "employment", "role", "company", "professional", "job"),
    "intern": ("internship", "experience"),
    "university": ("college", "institute", "education"),
    "cloud": ("aws", "gcp", "azure", "infrastructure"),
    "database": ("sql", "mysql", "data"),
}


def _expand_query(terms: list[str]) -> set[str]:
    """Extra match terms derived from a small thesaurus, excluding the originals."""
    base = set(terms)
    expanded: set[str] = set()
    for term in base:
        for phrase in _QUERY_EXPANSIONS.get(term, ()):
            expanded.update(content_terms(phrase))
    return expanded - base


def expand_query_for_embedding(question: str) -> str:
    """Append thesaurus terms so the lexical embedder sees the same vocabulary.

    The local embedder is a bag of hashed terms, so a synonym the thesaurus already
    understands ("company" -> "experience") should also influence retrieval, not only
    the extractive answerer. A summary question additionally points at the section
    that usually holds the overview. Returns the question unchanged when nothing
    expands.
    """
    extra = _expand_query(content_terms(question))
    if is_summary_question(question):
        extra |= {"summary", "profile", "overview"}
    ordered = sorted(extra)
    if not ordered:
        return question
    return f"{question} {' '.join(ordered)}"


def is_summary_question(question: str) -> bool:
    """True when the question asks for an overview rather than a specific fact."""
    return bool(_SUMMARY_QUESTION_RE.search(question))


def _stem(token: str) -> str:
    """A tiny, deterministic suffix stripper.

    It is intentionally conservative: it improves unigram overlap between
    "chunks/chunking/chunked" without pretending to be a linguistic stemmer.
    """
    if len(token) <= 4 or not token.isalpha():
        return token
    for suffix, replacement in (
        ("ies", "y"),
        ("ing", ""),
        ("ed", ""),
        ("es", ""),
        ("s", ""),
    ):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)] + replacement
    return token


def content_terms(text: str) -> list[str]:
    """Lower-case content tokens, stopwords removed, lightly stemmed."""
    terms: list[str] = []
    for raw in _WORD_RE.findall(text):
        token = raw.lower().strip(".-+")
        if len(token) < 2 or token in STOPWORDS:
            continue
        terms.append(_stem(token))
    return terms


def _features(text: str) -> dict[str, float]:
    terms = content_terms(text)
    counts = Counter(terms)
    features: dict[str, float] = {}
    for term, count in counts.items():
        features[term] = 1.0 + math.log(count)
    # Adjacent pairs capture a little phrase structure ("vector search").
    for first, second in zip(terms, terms[1:], strict=False):
        key = f"{first}_{second}"
        features[key] = features.get(key, 0.0) + 0.6
    return features


def _hash_index(token: str, dimensions: int) -> tuple[int, float]:
    index_digest = hashlib.blake2b(
        b"i:" + token.encode("utf-8"), digest_size=8
    ).digest()
    sign_digest = hashlib.blake2b(
        b"s:" + token.encode("utf-8"), digest_size=8
    ).digest()
    index = int.from_bytes(index_digest, "big") % dimensions
    sign = 1.0 if sign_digest[0] & 1 else -1.0
    return index, sign


def embed_text(text: str, dimensions: int) -> list[float]:
    """Deterministic signed hashing-trick embedding, L2 normalised."""
    vector = [0.0] * dimensions
    features = _features(text)
    if not features:
        # Never return a zero vector: queries treat that as an error. Hash the raw text.
        index, sign = _hash_index(text or "empty", dimensions)
        vector[index] = sign
        return vector
    for token, weight in features.items():
        index, sign = _hash_index(token, dimensions)
        vector[index] += sign * weight
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        index, sign = _hash_index(text, dimensions)
        vector[index] = sign
        return vector
    return [value / norm for value in vector]


class LocalEmbeddingProvider(EmbeddingProvider):
    """Hashing-trick embedder used by the offline demo."""

    def __init__(self, settings: Settings) -> None:
        self._dimensions = settings.EMBEDDING_DIMENSIONS
        if self._dimensions <= 0:
            raise ValueError("EMBEDDING_DIMENSIONS must be positive")
        self.call_count = 0
        self.texts: list[list[str]] = []

    @property
    def model(self) -> str:
        return LOCAL_EMBEDDING_MODEL

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.call_count += 1
        self.texts.append(list(texts))
        return [embed_text(text, self._dimensions) for text in texts]


def _clean_evidence(text: str) -> str:
    """Turn Markdown-ish evidence into readable prose for sentence selection."""
    text = html.unescape(text)
    text = _MARKER_RE.sub(" ", text)
    # Drop fenced code markers but keep the code text: it often holds the answer.
    text = re.sub(r"^\s*```[A-Za-z0-9_-]*\s*$", " ", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*\|?[\s:-]*\|[\s|:-]*$", " ", text, flags=re.MULTILINE)
    text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s{0,3}[-*+]\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s{0,3}\d+\.\s+", "", text, flags=re.MULTILINE)
    text = text.replace("`", "").replace("**", "").replace("__", "")
    text = re.sub(r"\|", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def _sanitise_sentence(sentence: str) -> str:
    sentence = _MARKER_RE.sub(" ", sentence)
    sentence = re.sub(r"\s+", " ", sentence).strip()
    sentence = sentence.strip("-*+>|`# ")
    # The answer text is plain prose; keep it short enough to read.
    if len(sentence) > 360:
        sentence = sentence[:357].rstrip() + "..."
    return sentence


def _parse_context(user: str) -> tuple[str, list[dict[str, Any]]]:
    question_match = _QUESTION_RE.search(user)
    question = question_match.group(1).strip() if question_match else ""
    blocks: list[dict[str, Any]] = []
    for match in _BLOCK_RE.finditer(user):
        blocks.append(
            {
                "marker": int(match.group("marker")),
                "title": match.group("title").strip(),
                "doc_id": match.group("doc_id").strip(),
                "start": int(match.group("start")),
                "end": int(match.group("end")),
                "heading": (match.group("heading") or "").strip(),
                "content": match.group("content"),
            }
        )
    return question, blocks


def _is_contact_line(line: str) -> bool:
    """A line made mostly of email addresses, handles, or URLs."""
    tokens = [token for token in line.split() if token not in {"|", "-", "\u2022"}]
    if not tokens:
        return False
    hits = sum(1 for token in tokens if _CONTACT_LINE_RE.search(token))
    return hits >= 2 or (hits > 0 and hits == len(tokens))


def _continues(previous: str, line: str) -> bool:
    """Whether ``line`` is a wrapped continuation of ``previous``."""
    previous = previous.rstrip()
    if not previous or previous.endswith(_SENTENCE_END):
        return False
    if _DATE_RANGE_END_RE.search(previous) and " | " not in line:
        # Resume/project entry: the title line ends with a date range and the next
        # line holds the role or stack. Certification rows use " | " and stay apart.
        return True
    if _is_contact_line(line):
        return False
    if previous.endswith("-"):
        return bool(line) and line[0].islower()
    if _LABEL_LINE_RE.match(previous):
        return False
    if previous.endswith(","):
        return True
    last_word = previous.rsplit(" ", 1)[-1].lower().strip(".,;:")
    if last_word in _CONTINUATION_WORDS:
        return True
    return bool(line) and (line[0].islower() or line[0] in "([")


def _evidence_units(text: str) -> list[str]:
    """Split evidence into readable line/bullet units, then into sentences.

    ``split_sentences`` alone cannot handle resumes and bullet lists because a line
    without terminal punctuation runs into the next bullet. This joins only obvious
    line wraps (comma, lowercase continuation, dangling connector) and keeps list
    entries separate. Label lines such as ``Authors: ...`` are kept whole so that an
    initial like ``M.`` does not split off the rest of the list.
    """
    units: list[str] = []
    current = ""
    for raw in text.split("\n"):
        line = raw.strip()
        if not line:
            continue
        if not current:
            current = line
            continue
        if _continues(current, line):
            current = f"{current}{'' if current.endswith('-') else ' '}{line}"
        else:
            units.append(current)
            current = line
    if current:
        units.append(current)

    sentences: list[str] = []
    for unit in units:
        if _LABEL_LINE_RE.match(unit):
            sentences.append(unit)
        else:
            sentences.extend(split_sentences(unit))
    return [sentence for sentence in sentences if sentence.strip()]


def synthesise_extractive_answer(
    user_message: str,
    *,
    max_words: int = 150,
    max_sentences: int = 3,
    minimum_overlap: int = 1,
    max_per_marker: int = 3,
    min_score_ratio: float = 0.6,
    cross_marker_min_score_ratio: float = 0.8,
) -> dict[str, Any]:
    """Select the best-overlapping cited sentences from the prompt's evidence.

    Shared by :class:`LocalChatProvider` and the query service's extractive
    fallback so both produce identical, validator-friendly output.
    """
    question, blocks = _parse_context(user_message)
    if not blocks:
        return _abstain("insufficient_evidence")

    if is_summary_question(question):
        summary = _summary_selection(blocks, max_sentences=max_sentences)
        if summary:
            return _render_answer(summary, max_words=max_words)

    query_terms = content_terms(question)
    query_set = set(query_terms)
    query_phrase = " ".join(query_terms)
    if not query_set:
        return _abstain("insufficient_evidence")
    expanded_terms = _expand_query(query_terms)
    match_terms = query_set | expanded_terms
    query_bigrams = set(zip(query_terms, query_terms[1:], strict=False))
    current_intent = bool(_CURRENT_QUESTION_RE.search(question))
    experience_intent = bool(_EXPERIENCE_QUESTION_RE.search(question))

    candidates: list[tuple[float, int, int, str]] = []
    for order, block in enumerate(blocks):
        cleaned = _clean_evidence(block["content"])
        heading_terms = set(content_terms(block.get("heading", "")))
        block_terms = set(content_terms(cleaned))
        heading_overlap = query_set & heading_terms
        heading_extra = expanded_terms & heading_terms
        heading_signal = len(heading_overlap) + len(heading_extra)
        heading_score = 2.0 * len(heading_overlap) + 1.5 * len(heading_extra)
        # Reward sections that cover several facets of the question at once. A
        # skills section that mentions languages, backend, and tools is a better
        # answer source than a title that happens to repeat one query word.
        block_score = 0.5 * min(len(match_terms & block_terms), 4)
        experience_block = bool(_EXPERIENCE_HEADING_RE.search(block.get("heading", "")))
        # "Which companies has he worked for and when?" names no token that appears
        # verbatim in a resume. Once the heading itself is the match (Professional
        # Experience), the dated entry lines are the evidence even without a keyword.
        structural_match = experience_intent and (
            experience_block or heading_signal >= 1
        )
        for sentence in _evidence_units(cleaned):
            sentence = _sanitise_sentence(sentence)
            words = sentence.split()
            if len(words) < 5 or len(words) > 90:
                continue
            if (
                current_intent
                and experience_block
                and _PAST_RANGE_RE.search(sentence)
                and not _CURRENT_EVIDENCE_RE.search(sentence)
            ):
                # A closed date range is a past role; do not offer it as "current".
                continue
            sentence_terms = content_terms(sentence)
            sentence_set = set(sentence_terms)
            overlap = query_set & sentence_set
            extra = expanded_terms & sentence_set
            if len(overlap) + len(extra) < minimum_overlap and not structural_match:
                continue
            score = float(len(overlap)) + 0.75 * len(extra)
            if query_phrase and query_phrase in " ".join(sentence_terms):
                score += 3.0
            if query_bigrams:
                sentence_bigrams = set(
                    zip(sentence_terms, sentence_terms[1:], strict=False)
                )
                score += float(len(query_bigrams & sentence_bigrams))
            # Prefer focused sentences: the same overlap in fewer words is stronger.
            score += 0.75 * len(overlap) / math.sqrt(max(1, len(sentence_set)))
            score += heading_score + block_score
            if structural_match and not overlap and not extra:
                # Heading-only evidence: keep it below a direct keyword match, but
                # let dated entries answer "when" and "which companies" directly.
                score += 0.25
                if _DATE_RANGE_ANY_RE.search(sentence):
                    score += 0.75
            if _LABEL_LINE_RE.match(sentence):
                # "Backend: ..." style attribute lines answer "which" questions well.
                score += 0.75
            if current_intent and _CURRENT_EVIDENCE_RE.search(sentence):
                score += 1.0
            candidates.append((score, block["marker"], order, sentence))

    if not candidates:
        return _abstain("insufficient_evidence")

    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))

    # Do not pad the answer with sentences that are much weaker than the best one.
    # The strongest chunk is allowed to contribute several lines (skills lists,
    # experience entries); any other chunk must be nearly as strong, otherwise a
    # resume answer trails off into unrelated projects.
    best_score, best_marker = candidates[0][0], candidates[0][1]
    same_marker_floor = best_score * min_score_ratio
    cross_marker_floor = best_score * cross_marker_min_score_ratio
    chosen: list[tuple[int, str]] = []
    marker_counts: Counter[int] = Counter()
    used_text: set[str] = set()
    for score, marker, _order, sentence in candidates:
        floor = same_marker_floor if marker == best_marker else cross_marker_floor
        if score < floor:
            continue
        if marker_counts[marker] >= max_per_marker:
            continue
        key = sentence.lower()[:120]
        if key in used_text:
            continue
        marker_counts[marker] += 1
        used_text.add(key)
        chosen.append((marker, sentence))
        if len(chosen) >= max_sentences:
            break

    if not chosen:
        return _abstain("insufficient_evidence")
    return _render_answer(chosen, max_words=max_words)


def _summary_selection(
    blocks: list[dict[str, Any]], *, max_sentences: int
) -> list[tuple[int, str]]:
    """Pick one representative line per leading chunk for a summary question.

    A summary does not name tokens that appear verbatim, so keyword overlap cannot
    choose the evidence. Breadth is the useful signal: prefer the chunk with a
    Summary/Profile heading, then the highest-ranked chunks, and take their first
    substantial line. One line per chunk keeps the summary from quoting a single row.
    """
    ranked: list[tuple[float, int, int, int, str]] = []
    for order, block in enumerate(blocks):
        heading = block.get("heading", "")
        summary_block = bool(_SUMMARY_HEADING_RE.search(heading))
        units: list[str] = []
        for sentence in _evidence_units(_clean_evidence(block["content"])):
            sentence = _sanitise_sentence(sentence)
            words = sentence.split()
            if len(words) < 6 or len(words) > 90 or _is_contact_line(sentence):
                continue
            units.append(sentence)
            if len(units) >= 3:
                break
        if not units:
            continue
        # The most substantial line represents the chunk; a comma-only stack line
        # often loses to the prose sentence beside it.
        unit_index = max(
            range(len(units)), key=lambda index: (len(units[index].split()), -index)
        )
        sentence = units[unit_index]
        score = 3.0 if summary_block else 0.0
        score += 1.5 / (1 + order)
        # Prefer a line with a little substance over a four-word label.
        score += min(len(sentence.split()), 30) / 60.0
        ranked.append((score, block["marker"], order, unit_index, sentence))
    ranked.sort(key=lambda item: (-item[0], item[1], item[2], item[3]))

    chosen: list[tuple[int, str]] = []
    used_markers: set[int] = set()
    for _score, marker, _order, _unit_index, sentence in ranked:
        if marker in used_markers:
            continue
        used_markers.add(marker)
        chosen.append((marker, sentence))
        if len(chosen) >= max_sentences:
            break
    return chosen


def _render_answer(chosen: list[tuple[int, str]], *, max_words: int) -> dict[str, Any]:
    parts: list[str] = []
    emitted: list[int] = []
    words_used = 0
    for marker, sentence in chosen:
        sentence = sentence.rstrip(" .;:!?")
        if not sentence:
            continue
        sentence_words = sentence.split()
        if parts and words_used + len(sentence_words) > max_words:
            break
        parts.append(f"{sentence} [{marker}].")
        emitted.append(marker)
        words_used += len(sentence_words)

    if not parts:
        return _abstain("insufficient_evidence")

    return {
        "answer": " ".join(parts),
        "abstained": False,
        "abstention_reason": None,
        "used_markers": sorted(set(emitted)),
    }


def _abstain(reason: str) -> dict[str, Any]:
    return {
        "answer": "I don't have enough evidence in the corpus to answer that.",
        "abstained": True,
        "abstention_reason": reason,
        "used_markers": [],
    }


class LocalChatProvider(ChatProvider):
    """Extractive answerer used by the offline demo."""

    def __init__(self, settings: Settings | None = None, *, max_words: int = 150) -> None:
        self._max_words = max_words
        self.call_count = 0
        self.requests: list[dict[str, Any]] = []

    @property
    def model(self) -> str:
        return LOCAL_CHAT_MODEL

    def complete_json(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.0,
        max_output_tokens: int = 500,
    ) -> dict[str, Any]:
        self.call_count += 1
        self.requests.append(
            {
                "system": system,
                "user": user,
                "temperature": temperature,
                "max_output_tokens": max_output_tokens,
            }
        )
        return synthesise_extractive_answer(user, max_words=self._max_words)


__all__ = [
    "LOCAL_CHAT_MODEL",
    "LOCAL_EMBEDDING_MODEL",
    "LocalChatProvider",
    "LocalEmbeddingProvider",
    "content_terms",
    "embed_text",
    "synthesise_extractive_answer",
]
