"""Deterministic, dependency-free providers for the offline demo.

These are **not** a replacement for a real embedding model or LLM. They exist so the
one-command local demo works without an API key, using the real corpus and the real
retrieval/answer pipeline:

* :class:`LocalEmbeddingProvider` hashes unigrams and bigrams into a fixed-size vector
  (a signed hashing trick). Cosine similarity therefore tracks lexical overlap. It is
  deterministic across processes, machines, and Python versions because it uses
  ``hashlib`` rather than the salted built-in ``hash()``.
* :class:`LocalChatProvider` is extractive: it selects the facts in the supplied
  evidence that best overlap the question, quotes them verbatim, and adds grammar
  around them so the result reads as complete sentences. Every sentence ends with
  the marker of the block it came from, and the output is labelled as a degraded
  local provider in the API response.

Both providers are honest about their limits: retrieval is lexical, answers are
quotes inside sentence frames, and the UI shows a "local demo" badge.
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

# --- Sentence composition -------------------------------------------------
# The extractive answerer quotes facts verbatim, but a resume line is not a
# sentence ("Coforge Aug 2025 – Present"). The helpers below add grammar around
# the quoted fields ("He currently works as ... at Coforge ..."), never facts.

_ORG_DATE_RE = re.compile(
    rf"^(?P<org>[A-Z][^\n]{{1,90}}?)\s+(?P<start>{_DATE_SEGMENT})"
    rf"\s*[\u2013\u2014-]\s*(?P<end>Present|{_DATE_SEGMENT})(?P<rest>.*)$",
    re.IGNORECASE,
)
_PAGE_ONLY_HEADING_RE = re.compile(r"^Page\s+\d+$", re.IGNORECASE)
_RESUME_HINT_RE = re.compile(r"\b(?:resume|curriculum vitae|cv)\b", re.IGNORECASE)
_RESUME_SECTION_RE = re.compile(
    r"\b(?:professional experience|work experience|employment|technical skills|"
    r"education|academic projects?|personal projects?|certifications?|publications?)\b",
    re.IGNORECASE,
)
_CGPA_RE = re.compile(
    r"\b(?:CGPA|GPA)\s*(?:of\s*)?[:\-]?\s*"
    r"(?P<value>\d+(?:\.\d+)?\s*/\s*\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_GRADE_RE = re.compile(
    r"\bGrade\s*(?:of\s*)?[:\-]?\s*"
    r"(?P<value>\d+(?:\.\d+)?\s*/\s*\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_DEGREE_RE = re.compile(
    r"\b(?:B\.?\s?Tech|Bachelor|Master|M\.?\s?Tech|B\.?\s?E\.?|"
    r"Intermediate|Diploma)\b",
    re.IGNORECASE,
)

_ROLE_INTENT_RE = re.compile(r"\b(?:role|title|position|designation|job)\b", re.I)
_LOCATION_INTENT_RE = re.compile(
    r"\b(?:where (?:is|does) (?:he|she|the candidate)|based|located|location|live|city)\b",
    re.I,
)
_COMPANIES_INTENT_RE = re.compile(
    r"\b(?:compan(?:y|ies)|employers?|organi[sz]ations?|firms?|"
    r"worked (?:for|at)|work(?:ed)? history|tenure|career)\b",
    re.I,
)
_SKILLS_INTENT_RE = re.compile(
    r"\b(?:skills?|technolog\w*|frameworks?|languages?|tools?|tech stack|stack)\b",
    re.I,
)
_EDUCATION_INTENT_RE = re.compile(
    r"\b(?:educat\w*|degree|university|college|institute|cgpa|gpa|"
    r"graduate|school|intermediate)\b",
    re.I,
)
_CERTIFICATION_INTENT_RE = re.compile(r"\b(?:certif\w*|credentials?)\b", re.I)
_CONTACT_INTENT_RE = re.compile(
    r"\b(?:contact|email|e-mail|phone|reach|portfolio|linkedin|github)\b", re.I
)
_PROJECT_INTENT_RE = re.compile(r"\bprojects?\b|\bbuilt\b", re.I)
_PUBLICATION_INTENT_RE = re.compile(
    r"\b(?:publication|paper|ieee|research|journal|conference)\b", re.I
)
_PROJECT_HEADING_RE = re.compile(r"\bprojects?\b", re.I)
_SKILL_HEADING_RE = re.compile(
    r"\b(?:skills?|technolog\w*|competenc\w*|expertise)\b", re.I
)
_CERTIFICATION_HEADING_RE = re.compile(r"\bcertif\w*|\bcredential", re.I)
_PUBLICATION_HEADING_RE = re.compile(
    r"\b(?:publication|paper|research|conference|journal)\b", re.I
)
_SKILL_LABELS = {
    "languages": "language skills",
    "backend": "backend stack",
    "frontend": "frontend stack",
    "databases": "database skills",
    "cloud & tools": "cloud and tooling skills",
    "cloud and tools": "cloud and tooling skills",
    "tools": "tooling",
    "frameworks": "frameworks",
    "libraries": "libraries",
}
_SKILL_LABEL_NAMES = frozenset(_SKILL_LABELS)
_VERB_FORMS = {
    "analyze": "analyzes",
    "analyse": "analyzes",
    "automate": "automates",
    "build": "builds",
    "collaborate": "collaborates",
    "contribute": "contributes",
    "create": "creates",
    "deliver": "delivers",
    "deploy": "deploys",
    "design": "designs",
    "develop": "develops",
    "engineer": "engineers",
    "implement": "implements",
    "integrate": "integrates",
    "lead": "leads",
    "maintain": "maintains",
    "manage": "manages",
    "migrate": "migrates",
    "optimize": "optimizes",
    "reduce": "reduces",
    "support": "supports",
    "work": "works",
    "write": "writes",
}
_LEADING_VERB_RE = re.compile(
    r"^(?:"
    + "|".join(
        sorted(
            {
                *(_VERB_FORMS),
                "analyzed",
                "automated",
                "built",
                "collaborated",
                "contributed",
                "created",
                "delivered",
                "deployed",
                "designed",
                "developed",
                "engineered",
                "implemented",
                "improved",
                "integrated",
                "launched",
                "led",
                "maintained",
                "managed",
                "migrated",
                "optimized",
                "reduced",
                "spearheaded",
                "supported",
                "worked",
                "wrote",
            },
            key=len,
            reverse=True,
        )
    )
    + r")\b",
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
    "role": (
        "title",
        "position",
        "designation",
        "consultant",
        "engineer",
        "developer",
        "job",
    ),
    "current": ("present", "latest", "now", "role"),
    "bas": (
        "based",
        "base",
        "located",
        "location",
        "city",
        "place",
        "hyderabad",
        "india",
    ),
    "locat": ("location", "city", "place", "base", "hyderabad", "india"),
    "live": ("location", "city", "place", "reside", "based"),
    "contact": ("email", "mail", "phone", "linkedin", "github", "portfolio", "reach"),
    "certification": (
        "certified",
        "certificate",
        "credential",
        "associate",
        "aws",
        "course",
    ),
    "credential": ("certification", "certificate", "certified", "course"),
    "education": (
        "degree",
        "bachelor",
        "b.tech",
        "btech",
        "university",
        "college",
        "graduate",
        "cgpa",
        "gpa",
        "school",
        "intermediate",
    ),
    "educational": (
        "education",
        "degree",
        "bachelor",
        "b.tech",
        "btech",
        "university",
        "college",
        "graduate",
        "cgpa",
        "gpa",
        "school",
        "intermediate",
    ),
    "cgpa": ("gpa", "grade", "percentage", "marks", "score"),
    "publication": (
        "paper",
        "publish",
        "ieee",
        "research",
        "journal",
        "conference",
        "author",
    ),
    "publish": ("paper", "ieee", "research", "journal", "conference"),
    "research": ("paper", "publication", "ieee", "project"),
    "project": ("application", "portal", "platform", "system", "built", "developed"),
    "application": ("project", "app", "platform", "system"),
    "technology": (
        "frameworks",
        "tools",
        "stacks",
        "language",
        "languages",
        "libraries",
    ),
    "framework": ("technology", "tools", "stacks", "libraries"),
    "skill": (
        "language",
        "languages",
        "frameworks",
        "tools",
        "technology",
        "databases",
        "expertise",
    ),
    "experience": ("work", "role", "intern", "employment", "company"),
    "company": (
        "employer",
        "organization",
        "firm",
        "experience",
        "employment",
        "work",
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
    sign_digest = hashlib.blake2b(b"s:" + token.encode("utf-8"), digest_size=8).digest()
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
            return _render_answer(
                _sentence_units(question, summary, blocks), max_words=max_words
            )

    if _CONTACT_INTENT_RE.search(question):
        # Contact lines are short and mostly URLs, so they never clear the
        # sentence scoring floor even though they are exactly what was asked for.
        contact = _contact_sentences(blocks, question)
        if contact:
            return _render_answer(contact, max_words=max_words)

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
    composed = _compose_intent(question, blocks)
    if not composed:
        composed = _sentence_units(question, chosen, blocks)
    return _render_answer(composed, max_words=max_words)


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


def _pronouns(
    question: str, blocks: list[dict[str, Any]] | None = None
) -> tuple[str, str, str, str]:
    """Subject, object, reflexive, and possessive pronouns for the answer voice."""
    lowered = question.lower()
    if re.search(r"\b(?:she|her|hers)\b", lowered):
        return "She", "her", "herself", "Her"
    if re.search(r"\b(?:he|his|him)\b", lowered):
        return "He", "him", "himself", "His"
    if blocks and _is_resume_like(blocks):
        # The evidence is a person's resume and the question did not name a
        # pronoun; use the natural third person rather than "the candidate".
        return "He", "him", "himself", "His"
    return "The candidate", "them", "themselves", "The candidate's"


def _article(phrase: str) -> str:
    return "an" if phrase[:1].lower() in "aeiou" else "a"


def _oxford(items: list[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def _split_role_location(rest: str) -> tuple[str, str]:
    rest = rest.strip(" ,-\u2013\u2014")
    if "," not in rest:
        return rest, ""
    comma = rest.index(",")
    head = rest[:comma].strip()
    tail = rest[comma + 1 :].strip(" ,-\u2013\u2014")
    role, _, city = head.rpartition(" ")
    if not role or not city:
        return "", rest
    return role.strip(" ,-\u2013\u2014"), f"{city}, {tail}".strip(" ,-\u2013\u2014")


def _profile_line(blocks: list[dict[str, Any]]) -> tuple[int, str, str] | None:
    """A "Role City, Region, Country" header line, used as the candidate's own label."""
    header_blocks = [
        block
        for block in blocks
        if _PAGE_ONLY_HEADING_RE.match(
            block.get("heading", "").rsplit(">", 1)[-1].strip()
        )
    ]
    resume_blocks = [
        block
        for block in blocks
        if _RESUME_HINT_RE.search(f"{block.get('title', '')} {block.get('doc_id', '')}")
    ]
    for block in header_blocks or resume_blocks:
        for unit in _evidence_units(_clean_evidence(block["content"])):
            unit = _sanitise_sentence(unit)
            if (
                _ORG_DATE_RE.match(unit)
                or _is_contact_line(unit)
                or _LABEL_LINE_RE.match(unit)
            ):
                continue
            role, location = _split_role_location(unit)
            if (
                not role
                or "," not in location
                or len(role.split()) > 5
                or not role[0].isupper()
                or re.search(r"\d", role)
            ):
                continue
            return block["marker"], role, location
    return None


def _experience_entries(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Dated organization lines from experience sections, with role and location."""
    entries: list[dict[str, Any]] = []
    seen: set[str] = set()
    for block in blocks:
        if not _EXPERIENCE_HEADING_RE.search(block.get("heading", "")):
            continue
        for unit in _evidence_units(_clean_evidence(block["content"])):
            unit = _sanitise_sentence(unit)
            match = _ORG_DATE_RE.match(unit)
            if not match:
                continue
            org = match.group("org").strip(" ,-\u2013\u2014")
            key = org.lower()
            if not org or key in seen:
                continue
            seen.add(key)
            role, location = _split_role_location(
                match.group("rest").strip(" ,-\u2013\u2014")
            )
            entries.append(
                {
                    "org": org,
                    "role": role,
                    "location": location,
                    "start": match.group("start"),
                    "end": match.group("end"),
                    "marker": block["marker"],
                }
            )
    return entries


def _is_resume_like(blocks: list[dict[str, Any]]) -> bool:
    """Whether the evidence looks like a person's resume rather than a document."""
    if _profile_line(blocks) or _experience_entries(blocks):
        return True
    section_hits = 0
    for block in blocks:
        origin = f"{block.get('title', '')} {block.get('doc_id', '')}"
        if _RESUME_HINT_RE.search(origin):
            return True
        if _RESUME_SECTION_RE.search(block.get("heading", "")):
            section_hits += 1
    return section_hits >= 2


def _entry_sentence(
    entry: dict[str, Any], subject: str, *, current: bool
) -> tuple[int, str]:
    org = entry["org"]
    role = entry["role"]
    location = entry["location"]
    present = current or str(entry["end"]).lower() == "present"
    if present:
        if role:
            sentence = f"{subject} currently works as {_article(role)} {role} at {org}"
        else:
            sentence = f"{subject} currently works at {org}"
        if location:
            sentence += f", based in {location}"
        sentence += f" (since {entry['start']})"
    else:
        if role:
            sentence = f"{subject} worked as {_article(role)} {role} at {org}"
        else:
            sentence = f"{subject} worked at {org}"
        if location:
            sentence += f", based in {location}"
        sentence += f" (from {entry['start']} to {entry['end']})"
    return int(entry["marker"]), sentence


def _role_sentences(
    blocks: list[dict[str, Any]], question: str
) -> list[tuple[int, str]]:
    subject, _object, reflexive, _possessive = _pronouns(question, blocks)
    profile = _profile_line(blocks)
    entries = _experience_entries(blocks)
    current_entry = next(
        (entry for entry in entries if str(entry["end"]).lower() == "present"), None
    )
    sentences: list[tuple[int, str]] = []
    if profile:
        marker, role, location = profile
        described = f"{subject} describes {reflexive} as {_article(role)} {role}"
        if location:
            described += f" based in {location}"
        sentences.append((marker, described))
        if current_entry and current_entry["role"].lower() != role.lower():
            entry = dict(current_entry)
            if (
                location
                and entry["location"]
                and location.lower() in entry["location"].lower()
            ):
                # The header already stated the location; do not repeat it.
                entry["location"] = ""
            sentences.append(_entry_sentence(entry, subject, current=True))
        return sentences
    if entries:
        entry = current_entry or entries[0]
        return [_entry_sentence(entry, subject, current=current_entry is not None)]
    return []


def _company_sentences(
    blocks: list[dict[str, Any]], question: str
) -> list[tuple[int, str]]:
    entries = _experience_entries(blocks)
    if not entries:
        return []
    subject, _object, _reflexive, _possessive = _pronouns(question, blocks)
    markers = {entry["marker"] for entry in entries}
    if len(markers) == 1:
        parts = [
            f"{entry['org']} ({entry['start']} \u2013 {entry['end']})"
            for entry in entries[:5]
        ]
        return [(entries[0]["marker"], f"{subject} has worked at {_oxford(parts)}")]
    return [
        (
            entry["marker"],
            f"{subject} has worked at {entry['org']} "
            f"({entry['start']} \u2013 {entry['end']})",
        )
        for entry in entries[:5]
    ]


def _label_units(
    blocks: list[dict[str, Any]],
) -> list[tuple[int, str, str]]:
    units: list[tuple[int, str, str]] = []
    for block in blocks:
        for unit in _evidence_units(_clean_evidence(block["content"])):
            unit = _sanitise_sentence(unit)
            match = re.match(
                r"^(?P<label>[A-Z][A-Za-z0-9 &/+.,'()#-]{0,40}):\s*(?P<values>.+)$",
                unit,
            )
            if match and len(match.group("values").split()) >= 2:
                units.append(
                    (
                        block["marker"],
                        match.group("label").strip(),
                        match.group("values").strip(" .;"),
                    )
                )
    return units


def _label_sentence(label: str, values: str, possessive: str) -> str:
    key = label.lower().strip()
    if key in _SKILL_LABEL_NAMES:
        phrase = _SKILL_LABELS.get(key, f"{key} skills")
        verb = "includes" if not phrase.endswith("s") else "include"
        return f"{possessive} {phrase} {verb} {values}"
    return f"The document lists {key}: {values}"


def _skill_sentences(
    blocks: list[dict[str, Any]], question: str
) -> list[tuple[int, str]]:
    subject, _object, _reflexive, possessive = _pronouns(question, blocks)
    skill_blocks = [
        block for block in blocks if _SKILL_HEADING_RE.search(block.get("heading", ""))
    ]
    labels = _label_units(skill_blocks or blocks)
    if not labels:
        return []
    if re.search(r"\bbackend\b", question, re.IGNORECASE):
        labels.sort(key=lambda item: 0 if item[1].lower() == "backend" else 1)
    sentences: list[tuple[int, str]] = []
    seen: set[str] = set()
    for marker, label, values in labels:
        key = label.lower()
        if key in seen or key in {"publication", "authors", "contact"}:
            continue
        seen.add(key)
        sentences.append((marker, _label_sentence(label, values, possessive)))
        if len(sentences) >= 3:
            break
    return sentences


def _education_entries(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    education_blocks = [
        block
        for block in blocks
        if _EDUCATION_INTENT_RE.search(block.get("heading", ""))
    ]
    for block in education_blocks or blocks:
        education_block = bool(_EDUCATION_INTENT_RE.search(block.get("heading", "")))
        for unit in _evidence_units(_clean_evidence(block["content"])):
            unit = _sanitise_sentence(unit)
            if not (
                _DEGREE_RE.search(unit)
                or _CGPA_RE.search(unit)
                or _GRADE_RE.search(unit)
            ):
                continue
            if not education_block and not _DEGREE_RE.match(unit):
                continue
            date = _DATE_RANGE_ANY_RE.search(unit)
            institution = ""
            rest = unit
            start = ""
            end = ""
            if date:
                institution = unit[: date.start()].strip(" ,-\u2013\u2014")
                rest = unit[date.end() :].strip(" ,-\u2013\u2014")
                pieces = re.split(r"\s*[\u2013\u2014-]\s*", date.group(0), maxsplit=1)
                start = pieces[0].strip()
                end = pieces[1].strip() if len(pieces) > 1 else ""
            grade_match = _CGPA_RE.search(rest) or _GRADE_RE.search(rest)
            grade = ""
            kind = "CGPA"
            if grade_match:
                grade = grade_match.group("value").replace(" ", "")
                kind = "CGPA" if _CGPA_RE.search(rest) else "grade"
                rest = rest[: grade_match.start()].strip(" ,-\u2013\u2014")
            degree = re.sub(r"\s+with\s+an?$", "", rest).strip(" ,;.")
            degree = re.sub(
                r"^(?P<degree>B\.?\s?Tech|Bachelor(?:'s)?|Master(?:'s)?|"
                r"M\.?\s?Tech|B\.?\s?E\.?)\s+graduate\s+(?:in\s+)?",
                lambda match: f"{match.group('degree')} in ",
                degree,
                flags=re.IGNORECASE,
            )
            if not degree and not grade:
                continue
            key = (institution.lower(), degree.lower())
            if key in seen:
                continue
            seen.add(key)
            entries.append(
                {
                    "marker": block["marker"],
                    "institution": institution,
                    "degree": degree,
                    "grade": grade,
                    "kind": kind,
                    "start": start,
                    "end": end,
                }
            )
    return entries


def _education_sentences(
    blocks: list[dict[str, Any]], question: str
) -> list[tuple[int, str]]:
    entries = _education_entries(blocks)
    if not entries:
        return []
    subject, _object, _reflexive, _possessive = _pronouns(question, blocks)
    degree_first = re.compile(
        r"^(?:B\.?\s?Tech|Bachelor|Master|M\.?\s?Tech|B\.?\s?E\.?)", re.IGNORECASE
    )
    entries.sort(key=lambda entry: 0 if degree_first.match(entry["degree"]) else 1)
    sentences: list[tuple[int, str]] = []
    for entry in entries[:2]:
        degree = entry["degree"]
        institution = entry["institution"]
        progressive = degree.lower().startswith(
            ("intermediate", "diploma", "higher secondary")
        )
        if degree and institution:
            if progressive:
                text = f"{subject} completed {degree} at {institution}"
            else:
                text = f"{subject} holds {_article(degree)} {degree} from {institution}"
        elif degree:
            if progressive:
                text = f"{subject} completed {degree}"
            else:
                text = f"{subject} holds {_article(degree)} {degree}"
        elif institution:
            text = f"{subject} studied at {institution}"
        else:
            continue
        if entry["start"] and entry["end"]:
            if progressive:
                text += f" between {entry['start']} and {entry['end']}"
            else:
                text += f", completed between {entry['start']} and {entry['end']}"
        if entry["grade"]:
            text += f", with a {entry['kind']} of {entry['grade']}"
        sentences.append((entry["marker"], text))
    return sentences


_DATE_TOKEN_RE = re.compile(
    rf"{_DATE_SEGMENT}\s*[\u2013\u2014-]\s*(?:Present|{_DATE_SEGMENT})|{_DATE_SEGMENT}",
    re.IGNORECASE,
)


def _split_date_items(unit: str) -> list[str]:
    """Split a joined certification line after each date token.

    ``_clean_evidence`` turns the ``|`` between resume columns into spaces, so
    two certificate rows can end up in one unit. Each row carries its own date;
    cutting after a date when another date follows recovers the separate rows.
    """
    matches = list(_DATE_TOKEN_RE.finditer(unit))
    if len(matches) < 2:
        return [unit]
    parts: list[str] = []
    start = 0
    for match in matches[:-1]:
        part = unit[start : match.end()].strip(" ,;")
        if part:
            parts.append(part)
        start = match.end()
    tail = unit[start:].strip(" ,;")
    if tail:
        parts.append(tail)
    return parts


def _date_parenthetical(text: str) -> str:
    text = text.replace(" | ", " ").strip(" ,;")
    match = _DATE_TOKEN_RE.search(text)
    if not match:
        return text.rstrip(" .;")
    before = text[: match.start()].strip(" ,-\u2013\u2014|")
    after = text[match.end() :].strip(" ,-\u2013\u2014|")
    span = match.group(0).strip()
    if before and after:
        return f"{before} ({span}), {after}".rstrip(" .;")
    if before:
        return f"{before} ({span})"
    return f"({span}) {after}".strip()


def _certification_sentences(
    blocks: list[dict[str, Any]], question: str
) -> list[tuple[int, str]]:
    _subject, _object, _reflexive, possessive = _pronouns(question, blocks)
    cert_blocks = [
        block
        for block in blocks
        if _CERTIFICATION_HEADING_RE.search(block.get("heading", ""))
    ]
    items: list[tuple[int, str]] = []
    seen: set[str] = set()
    for block in cert_blocks or blocks:
        heading_match = bool(_CERTIFICATION_HEADING_RE.search(block.get("heading", "")))
        for unit in _evidence_units(_clean_evidence(block["content"])):
            unit = _sanitise_sentence(unit)
            for piece in _split_date_items(unit):
                if _LABEL_LINE_RE.match(piece) or len(piece.split()) < 3:
                    continue
                if not (
                    heading_match
                    or re.search(
                        r"\b(?:certified|certificate|certification|credential)\b",
                        piece,
                        re.IGNORECASE,
                    )
                ):
                    continue
                cleaned = _date_parenthetical(piece)
                key = cleaned.lower()
                if key in seen:
                    continue
                seen.add(key)
                items.append((block["marker"], cleaned))
                if len(items) >= 4:
                    break
            if len(items) >= 4:
                break
        if len(items) >= 4:
            break
    if not items:
        return []
    markers = {marker for marker, _item in items}
    if len(markers) == 1:
        joined = _oxford([item for _marker, item in items])
        return [(items[0][0], f"{possessive} certifications include {joined}")]
    return [
        (marker, f"{possessive} certifications include {item}")
        for marker, item in items
    ]


def _contact_sentences(
    blocks: list[dict[str, Any]], question: str
) -> list[tuple[int, str]]:
    _subject, object_pronoun, _reflexive, possessive = _pronouns(question, blocks)
    possessive_object = {"His": "his", "Her": "her"}.get(possessive, "their")
    for block in blocks:
        for unit in _evidence_units(_clean_evidence(block["content"])):
            unit = _sanitise_sentence(unit)
            email = re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", unit)
            urls = re.findall(
                r"(?:https?://\S+|www\.\S+|(?:linkedin|github|gitlab)\.com/\S+|"
                r"[\w-]+\.(?:github\.io|dev|com|in|io)/\S+)",
                unit,
            )
            if not email and not urls:
                continue
            clauses: list[str] = []
            if email:
                clauses.append(f"email {object_pronoun} at {email.group(0)}")
            for url in urls:
                url = url.rstrip(".,;")
                lowered_url = url.lower()
                if "portfolio" in lowered_url or ".github.io" in lowered_url:
                    clauses.append(f"view {possessive_object} portfolio at {url}")
                elif "linkedin" in lowered_url:
                    clauses.append(f"find {object_pronoun} on LinkedIn at {url}")
                elif "github" in lowered_url:
                    clauses.append(f"find {object_pronoun} on GitHub at {url}")
                else:
                    clauses.append(f"visit {url}")
            if clauses:
                return [(block["marker"], f"You can {_oxford(clauses)}")]
    return []


def _third_person(unit: str) -> str:
    first, _, rest = unit.partition(" ")
    lowered = first.lower()
    if lowered.endswith("ed"):
        return f"{lowered} {rest}".strip()
    return f"{_VERB_FORMS.get(lowered, lowered + 's')} {rest}".strip()


def _project_metadata_sentence(name: str, start: str, end: str, stack: str) -> str:
    stack = stack.strip(" ,-\u2013\u2014")
    if stack:
        url = re.search(r"(?:https?://|www\.|github\.com/)\S+", stack)
        if url:
            url_text = url.group(0).rstrip(".,;")
            prefix = stack[: url.start()].strip(" ,")
            stack = (
                f"{prefix}, available at {url_text}"
                if prefix
                else f"available at {url_text}"
            )
        return f"The {name} project ({start} \u2013 {end}) used {stack}"
    return f"The {name} project ran {start} \u2013 {end}"


def _project_sentences(
    blocks: list[dict[str, Any]], question: str
) -> list[tuple[int, str]]:
    subject, _object, _reflexive, _possessive = _pronouns(question, blocks)
    groups: list[dict[str, Any]] = []
    by_name: dict[str, dict[str, Any]] = {}
    current: dict[str, Any] | None = None
    for block in blocks:
        if not _PROJECT_HEADING_RE.search(block.get("heading", "")):
            continue
        current = None
        for unit in _evidence_units(_clean_evidence(block["content"])):
            unit = _sanitise_sentence(unit)
            if _LEADING_VERB_RE.match(unit):
                sentence = f"{subject} {_third_person(unit)}"
                if current is None:
                    current = {
                        "marker": block["marker"],
                        "name": "",
                        "prose": [],
                        "metadata": "",
                    }
                    groups.append(current)
                current["prose"].append(sentence)
                continue
            match = _ORG_DATE_RE.match(unit)
            if not match:
                continue
            name = match.group("org").strip(" ,-\u2013\u2014")
            if not name:
                continue
            key = name.lower()
            current = by_name.get(key)
            if current is None:
                current = {
                    "marker": block["marker"],
                    "name": name,
                    "prose": [],
                    "metadata": "",
                }
                by_name[key] = current
                groups.append(current)
            if not current["metadata"]:
                current["metadata"] = _project_metadata_sentence(
                    name,
                    match.group("start"),
                    match.group("end"),
                    match.group("rest"),
                )
    if not groups:
        return []

    question_terms = set(content_terms(question))
    matching = [
        group
        for group in groups
        if group["name"] and set(content_terms(group["name"])) & question_terms
    ]
    focus = matching or groups
    if len(focus) == 1:
        group = focus[0]
        selected = [(group["marker"], text) for text in group["prose"][:2]]
        if group["metadata"]:
            selected.append((group["marker"], group["metadata"]))
        return selected[:3]

    # A broad "what are his projects?" question should name several projects,
    # not spend all three sentences on the first one. Take one sentence per
    # project first, then fill leftover slots with metadata and extra prose.
    selected = []
    used: set[str] = set()

    def take(marker: int, text: str) -> None:
        if not text or len(selected) >= 3:
            return
        key = text.lower()[:120]
        if key in used:
            return
        used.add(key)
        selected.append((marker, text))

    picked: set[int] = set()
    seen_markers: set[int] = set()
    for index, group in enumerate(focus):
        if group["marker"] in seen_markers:
            continue
        seen_markers.add(group["marker"])
        picked.add(index)
        if group["prose"]:
            take(group["marker"], group["prose"][0])
        elif group["metadata"]:
            take(group["marker"], group["metadata"])
    for index, group in enumerate(focus):
        if index in picked:
            continue
        picked.add(index)
        if group["prose"]:
            take(group["marker"], group["prose"][0])
        elif group["metadata"]:
            take(group["marker"], group["metadata"])
    for group in focus:
        take(group["marker"], group["metadata"])
    for group in focus:
        for text in group["prose"][1:]:
            take(group["marker"], text)
    return selected


def _publication_sentences(
    blocks: list[dict[str, Any]], question: str
) -> list[tuple[int, str]]:
    _subject, _object, _reflexive, possessive = _pronouns(question, blocks)
    possessive_object = {"His": "his", "Her": "her"}.get(possessive, "their")
    publication_blocks = [
        block
        for block in blocks
        if _PUBLICATION_HEADING_RE.search(block.get("heading", ""))
    ]
    title = ""
    description = ""
    published = ""
    authors = ""
    marker: int | None = None
    for block in publication_blocks or blocks:
        for unit in _evidence_units(_clean_evidence(block["content"])):
            unit = _sanitise_sentence(unit)
            label = re.match(
                r"^(?P<label>Publication|Authors)\s*:\s*(?P<value>.+)$",
                unit,
                re.IGNORECASE,
            )
            if label:
                if label.group("label").lower() == "authors":
                    authors = label.group("value").strip(" .;")
                else:
                    published = label.group("value").strip(" .;")
                marker = marker or block["marker"]
                continue
            lowered = unit.lower()
            if (
                not description
                and ("paper" in lowered or "research" in lowered)
                and len(unit.split()) >= 5
            ):
                description = unit
                marker = marker or block["marker"]
                continue
            if not title and 4 <= len(unit.split()) <= 30 and not unit.endswith(":"):
                title = unit
                marker = marker or block["marker"]
    if marker is None or (not title and not description):
        return []
    title = title.strip(" .;:")
    description = description.strip(" .;:")
    published = published.strip(" .;:")
    authors = authors.strip(" .;:")
    evidence_text = f"{title} {description} {published} {authors}"
    venue = (
        "IEEE publication" if re.search(r"\bIEEE\b", evidence_text) else "publication"
    )
    if title:
        text = f"{possessive} {venue}, {title}, is"
    else:
        text = f"{possessive} {venue} is"
    if description:
        description = description[0].lower() + description[1:] if description else ""
        description = description.replace(
            "the final-year", f"{possessive_object} final-year"
        )
        description = description.rstrip(" .;:")
        article = "" if re.match(r"^(?:a|an|the)\b", description) else "a "
        text += f" {article}{description}"
    else:
        text += " a research paper"
    if published:
        published_text = re.sub(
            r"^Peer-reviewed and\s+", "", published, flags=re.IGNORECASE
        ).rstrip(" .;:")
        if published_text and published_text.lower() not in text.lower():
            text += f", {published_text}"
    if authors:
        text += f", with authors {authors}"
    return [(marker, text)]


def _sentence_form(unit: str, subject: str, heading: str) -> str:
    """Turn one quoted evidence unit into a grammatical sentence if it is a fragment."""
    unit = _sanitise_sentence(unit).rstrip(" .;:!?")
    if not unit:
        return ""
    label = re.match(
        r"^(?P<label>[A-Z][A-Za-z0-9 &/+.,'()#-]{0,40}):\s*(?P<values>.+)$",
        unit,
    )
    if label:
        key = label.group("label").lower().strip()
        values = label.group("values").strip(" .;")
        if key in _SKILL_LABEL_NAMES:
            possessive = {"He": "His", "She": "Her"}.get(subject, "The document's")
            return _label_sentence(label.group("label"), values, possessive)
        return f"The document lists {key}: {values}"
    if _LEADING_VERB_RE.match(unit):
        if subject == "The candidate":
            return f"The document states: {unit}"
        return f"{subject} {_third_person(unit)}"
    entry = _ORG_DATE_RE.match(unit)
    if entry:
        org = entry.group("org").strip(" ,-\u2013\u2014")
        rest = entry.group("rest").strip(" ,-\u2013\u2014")
        if _EXPERIENCE_HEADING_RE.search(heading):
            role, location = _split_role_location(rest)
            return _entry_sentence(
                {
                    "org": org,
                    "role": role,
                    "location": location,
                    "start": entry.group("start"),
                    "end": entry.group("end"),
                    "marker": 0,
                },
                subject,
                current=entry.group("end").lower() == "present",
            )[1]
        if _PROJECT_HEADING_RE.search(heading):
            return _project_metadata_sentence(
                org,
                entry.group("start"),
                entry.group("end"),
                rest,
            )
        return (
            f"The document lists {org} "
            f"({entry.group('start')} \u2013 {entry.group('end')})"
        )
    graduate = re.match(
        r"^(?P<degree>B\.?\s?Tech|Bachelor(?:'s)?|Master(?:'s)?|M\.?\s?Tech|"
        r"B\.?\s?E\.?)\s+graduate\s+(?:in\s+)?(?P<field>.+)$",
        unit,
        re.IGNORECASE,
    )
    if graduate:
        if subject == "The candidate":
            return f"The document mentions {_article(unit)} {unit}"
        degree = graduate.group("degree")
        return (
            f"{subject} is {_article(degree)} {degree} graduate "
            f"in {graduate.group('field')}"
        )
    if _DEGREE_RE.match(unit) or _CGPA_RE.search(unit):
        if subject == "The candidate":
            return f"The document mentions {_article(unit)} {unit}"
        return f"{subject} holds {_article(unit)} {unit}"
    if re.match(r"^[A-Z][A-Za-z0-9 &/+.'-]{2,60}\s+(?:with|who)\b", unit):
        return f"{subject} is {_article(unit)} {unit}"
    return unit


def _heading_for_unit(blocks: list[dict[str, Any]], unit: str) -> str:
    needle = unit.lower()[:100]
    for block in blocks:
        for candidate in _evidence_units(_clean_evidence(block["content"])):
            candidate = _sanitise_sentence(candidate)
            if candidate.lower()[:100] == needle:
                return block.get("heading", "")
    return ""


def _sentence_units(
    question: str,
    chosen: list[tuple[int, str]],
    blocks: list[dict[str, Any]],
) -> list[tuple[int, str]]:
    subject, _object, _reflexive, _possessive = _pronouns(question, blocks)
    sentences: list[tuple[int, str]] = []
    for marker, unit in chosen:
        sentence = _sentence_form(unit, subject, _heading_for_unit(blocks, unit))
        if sentence:
            sentences.append((marker, sentence))
    return sentences


def _compose_intent(
    question: str, blocks: list[dict[str, Any]]
) -> list[tuple[int, str]]:
    """Intent-specific sentence renderers, tried before the generic fallback."""
    resume_like = _is_resume_like(blocks)
    if _CONTACT_INTENT_RE.search(question):
        composed = _contact_sentences(blocks, question)
        if composed:
            return composed
    if resume_like and _CERTIFICATION_INTENT_RE.search(question):
        composed = _certification_sentences(blocks, question)
        if composed:
            return composed
    if resume_like and _EDUCATION_INTENT_RE.search(question):
        composed = _education_sentences(blocks, question)
        if composed:
            return composed
    if resume_like and _PUBLICATION_INTENT_RE.search(question):
        composed = _publication_sentences(blocks, question)
        if composed:
            return composed
    if _ROLE_INTENT_RE.search(question) or _LOCATION_INTENT_RE.search(question):
        composed = _role_sentences(blocks, question)
        if composed:
            return composed
    if _COMPANIES_INTENT_RE.search(question):
        composed = _company_sentences(blocks, question)
        if composed:
            return composed
    if resume_like and _PROJECT_INTENT_RE.search(question):
        composed = _project_sentences(blocks, question)
        if composed:
            return composed
    if resume_like and _SKILLS_INTENT_RE.search(question):
        composed = _skill_sentences(blocks, question)
        if composed:
            return composed
    return []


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

    def __init__(
        self, settings: Settings | None = None, *, max_words: int = 150
    ) -> None:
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
