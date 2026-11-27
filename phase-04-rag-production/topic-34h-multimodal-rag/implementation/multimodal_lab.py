"""Topic 34h - Multimodal RAG lab.

Retrieve across text plus non-text regions (a chart and a table) and ground the
answer in the region that actually contains the evidence.

Four retrieval shapes are compared:

* text-only   - parse every region to text (prose + captions), BM25 search;
* visual-only - render chart/table regions to an image grid, read structural
                tokens from patches, score with ColPali-style late interaction
                (MaxSim over query terms and patches);
* early fusion- one joint feature space over text and structure, one score;
* late fusion - separate text and visual rankings merged with reciprocal rank
                fusion (RRF).

The point is the architecture and the failure boundary:

* a caption is not the data: text retrieval finds the figure but cannot read it;
* a chart is not prose: visual retrieval reads the value but not the report scope;
* fusion is what answers a question that needs both.

The lab is offline and deterministic.  The "visual encoder" is a small
structural reader over an ASCII rendering of the chart/table, not a trained
vision-language model.  It is a stand-in for ColPali's patch embeddings, and the
notes say so.  Likewise the text index is BM25, not a dense retriever; that is
deliberate, because the lesson is about where evidence lives, not about
embedding quality.

Run:

    python multimodal_lab.py

ASCII-only output.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------

PATCH_ROWS = 4
PATCH_COLS = 6


@dataclass(frozen=True)
class Region:
    region_id: str
    page: int
    kind: str  # text | chart | table
    bbox: tuple[int, int, int, int]
    text: str  # prose, or the caption a naive parser keeps
    canvas: str
    data: dict[str, tuple[tuple[str, int], ...]] = field(default_factory=dict)
    structural_tokens: tuple[str, ...] = ()
    anchors: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True)
class Patch:
    """One grid cell of a rendered region.

    ``tokens`` is the set of structural tokens whose characters fall inside the
    cell, plus any derived token anchored to the cell's line.  This is the
    deterministic stand-in for a ColPali patch embedding.
    """

    row: int
    col: int
    tokens: frozenset[str]
    ink: int
    bars: int
    pipes: int
    digits: int
    letters: int


@dataclass(frozen=True)
class Citation:
    region_id: str
    page: int
    kind: str
    bbox: tuple[int, int, int, int]
    quote: str
    evidence_terms: tuple[str, ...]


@dataclass(frozen=True)
class EvalQuery:
    name: str
    query: str
    required: tuple[str, ...]
    gold_regions: tuple[str, ...]
    kind: str  # chart | table | text | mixed


@dataclass(frozen=True)
class Retrieved:
    region: Region
    score: float
    rank: int


@dataclass
class Answer:
    name: str
    query: str
    mode: str
    answer: str
    answer_ok: bool
    retrieved: tuple[str, ...]
    citation: Citation | None
    citation_ok: bool
    context_tokens: int
    visual_tokens: int


# ---------------------------------------------------------------------------
# Text utilities and canonicalisation
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[a-z0-9&]+")

_STOP = frozenset(
    "a an the is are was were be been being of to in on for and or with by from "
    "as at it its this that these those what which who whom how when where why "
    "do does did must should can could we our you your they their much many show "
    "does".split()
)

# Query terms and document terms are mapped to one canonical vocabulary.  This
# is a tiny, hand-written stemmer plus a synonym table.  It is intentionally
# small: the lab is about modality, not about morphology.
SYNONYMS = {
    "peak": "max",
    "highest": "max",
    "largest": "max",
    "most": "max",
    "maximum": "max",
    "lowest": "min",
    "smallest": "min",
    "least": "min",
    "minimum": "min",
    "total": "total",
    "sum": "total",
    "share": "share",
    "percent": "share",
    "percentage": "share",
    "grow": "delta",
    "grew": "delta",
    "growth": "delta",
    "change": "delta",
    "increase": "delta",
    "delta": "delta",
    "quarter": "quarter",
    "quarterly": "quarter",
    "quarters": "quarter",
    "revenue": "revenue",
    "revenues": "revenue",
    "cost": "cost",
    "costs": "cost",
    "category": "category",
    "categories": "category",
    "report": "report",
    "reports": "report",
    "reported": "report",
    "cover": "cover",
    "covers": "cover",
    "covered": "cover",
    "figure": "figure",
    "table": "table",
    "chart": "chart",
    "operating": "operating",
}


def tokenize(text: str) -> list[str]:
    """Raw tokens, stopwords included.  Used for token accounting."""
    return _TOKEN_RE.findall(text.lower())


def _canonical(token: str) -> str | None:
    token = token.lower()
    if token in _STOP:
        return None
    return SYNONYMS.get(token, token)


def canonical_terms(text: str) -> list[str]:
    """Content terms in the canonical vocabulary, stopwords removed."""
    terms = []
    for token in tokenize(text):
        term = _canonical(token)
        if term is not None:
            terms.append(term)
    return terms


# ---------------------------------------------------------------------------
# Synthetic page rendering
# ---------------------------------------------------------------------------


def render_chart(title: str, series: tuple[tuple[str, int], ...]) -> str:
    lines = [title]
    for label, value in series:
        lines.append(f"{label} | {'#' * value} {value}")
    return "\n".join(lines)


def render_table(title: str, rows: tuple[tuple[str, int], ...]) -> str:
    width = max(len(label) for label, _ in rows)
    lines = [title]
    for label, value in rows:
        lines.append(f"{label:<{width}} | {value:>2}")
    return "\n".join(lines)


def read_chart(
    canvas: str,
) -> tuple[dict[str, tuple[tuple[str, int], ...]], tuple[str, ...], tuple[tuple[str, int], ...]]:
    """Read a rendered bar chart.

    Returns ``(data, tokens, anchors)`` where ``anchors`` maps a derived token
    to the line it summarises, so the patch builder can place ``max``/``min``/
    ``total``/``delta`` in the right grid cell.
    """
    lines = canvas.splitlines()
    title = lines[0]
    series: list[tuple[str, int]] = []
    for line in lines[1:]:
        match = re.match(r"^(Q\d) \| (#+) (\d+)$", line)
        if not match:
            continue
        label, bar, value = match.group(1), match.group(2), int(match.group(3))
        if len(bar) != value:
            raise ValueError(f"bar length {len(bar)} does not match value {value}")
        series.append((label, value))

    tokens: list[str] = ["chart", "figure"]
    tokens.extend(canonical_terms(title))
    anchors: list[tuple[str, int]] = []
    for label, value in series:
        tokens.extend([label.lower(), str(value), f"bar_{value}"])
    if series:
        peak_index = max(range(len(series)), key=lambda index: series[index][1])
        low_index = min(range(len(series)), key=lambda index: series[index][1])
        total = sum(value for _, value in series)

        peak_label, peak_value = series[peak_index]
        tokens.extend(["max", peak_label.lower(), str(peak_value)])
        anchors.extend(
            [
                ("max", peak_index + 1),
                (peak_label.lower(), peak_index + 1),
                (str(peak_value), peak_index + 1),
            ]
        )

        low_label, low_value = series[low_index]
        tokens.extend(["min", low_label.lower(), str(low_value)])
        anchors.extend(
            [
                ("min", low_index + 1),
                (low_label.lower(), low_index + 1),
                (str(low_value), low_index + 1),
            ]
        )

        tokens.extend(["total", str(total)])
        anchors.append(("total", len(series)))

        for index in range(len(series) - 1):
            left_label, left_value = series[index]
            right_label, right_value = series[index + 1]
            difference = right_value - left_value
            tokens.extend(
                ["delta", left_label.lower(), right_label.lower(), str(difference)]
            )
            anchors.extend(
                [
                    ("delta", index + 2),
                    (left_label.lower(), index + 2),
                    (right_label.lower(), index + 2),
                    (str(difference), index + 2),
                ]
            )

    return {"series": tuple(series)}, tuple(tokens), tuple(anchors)


def read_table(
    canvas: str,
) -> tuple[dict[str, tuple[tuple[str, int], ...]], tuple[str, ...], tuple[tuple[str, int], ...]]:
    lines = canvas.splitlines()
    title = lines[0]
    rows: list[tuple[str, int]] = []
    for line in lines[1:]:
        if "|" not in line:
            continue
        label, value = line.split("|", 1)
        rows.append((label.strip(), int(value.strip())))

    tokens: list[str] = ["table"]
    tokens.extend(canonical_terms(title))
    anchors: list[tuple[str, int]] = []
    for label, value in rows:
        tokens.extend(canonical_terms(label))
        tokens.append(str(value))
    if rows:
        largest_index = max(range(len(rows)), key=lambda index: rows[index][1])
        smallest_index = min(range(len(rows)), key=lambda index: rows[index][1])
        total = sum(value for _, value in rows)

        largest_label, largest_value = rows[largest_index]
        tokens.extend(["max", largest_label.lower(), str(largest_value)])
        anchors.extend(
            [
                ("max", largest_index + 1),
                (largest_label.lower(), largest_index + 1),
                (str(largest_value), largest_index + 1),
            ]
        )

        smallest_label, smallest_value = rows[smallest_index]
        tokens.extend(["min", smallest_label.lower(), str(smallest_value)])
        anchors.extend(
            [
                ("min", smallest_index + 1),
                (smallest_label.lower(), smallest_index + 1),
                (str(smallest_value), smallest_index + 1),
            ]
        )

        tokens.extend(["total", str(total)])
        anchors.append(("total", len(rows)))

        for index, (label, value) in enumerate(rows, start=1):
            share = round(100 * value / total)
            tokens.extend(["share", label.lower(), str(share)])
            anchors.extend(
                [
                    ("share", index),
                    (label.lower(), index),
                    (str(share), index),
                ]
            )

    return {"rows": tuple(rows)}, tuple(tokens), tuple(anchors)


def build_patches(
    canvas: str, anchors: tuple[tuple[str, int], ...] = ()
) -> list[Patch]:
    """Render a region into a PATCH_ROWS x PATCH_COLS grid of token sets.

    A token belongs to the cell that contains its first character.  Derived
    tokens (``max``, ``min``, ``total``, ``delta``, ``share``) are anchored to
    the first column of the line they summarise.
    """
    lines = canvas.splitlines() or [""]
    height = max(1, len(lines))
    width = max(1, max(len(line) for line in lines))
    grid: list[list[set[str]]] = [
        [set() for _ in range(PATCH_COLS)] for _ in range(PATCH_ROWS)
    ]

    for line_index, line in enumerate(lines):
        row = min(PATCH_ROWS - 1, line_index * PATCH_ROWS // height)
        for match in re.finditer(r"[A-Za-z0-9&]+", line):
            token = _canonical(match.group(0))
            if token is None:
                continue
            col = min(PATCH_COLS - 1, match.start() * PATCH_COLS // width)
            grid[row][col].add(token)

    for token, line_index in anchors:
        row = min(PATCH_ROWS - 1, max(0, line_index) * PATCH_ROWS // height)
        canonical = _canonical(token)
        if canonical is not None:
            grid[row][0].add(canonical)

    patches: list[Patch] = []
    for row in range(PATCH_ROWS):
        top = row * height // PATCH_ROWS
        bottom = max(top + 1, (row + 1) * height // PATCH_ROWS)
        for col in range(PATCH_COLS):
            left = col * width // PATCH_COLS
            right = max(left + 1, (col + 1) * width // PATCH_COLS)
            ink = bars = pipes = digits = letters = 0
            for line in lines[top:bottom]:
                for char in line[left:right]:
                    if char == " ":
                        continue
                    ink += 1
                    if char == "#":
                        bars += 1
                    elif char == "|":
                        pipes += 1
                    elif char.isdigit():
                        digits += 1
                    elif char.isalpha():
                        letters += 1
            patches.append(
                Patch(
                    row,
                    col,
                    frozenset(grid[row][col]),
                    ink,
                    bars,
                    pipes,
                    digits,
                    letters,
                )
            )
    return patches


# ---------------------------------------------------------------------------
# Document
# ---------------------------------------------------------------------------


def build_document() -> list[Region]:
    chart_series = (("Q1", 31), ("Q2", 38), ("Q3", 48), ("Q4", 42))
    chart_canvas = render_chart("Revenue by quarter (USD millions)", chart_series)
    chart_data, chart_tokens, chart_anchors = read_chart(chart_canvas)

    table_rows = (("Engineering", 22), ("Sales", 15), ("Support", 9), ("G&A", 6))
    table_canvas = render_table("Operating costs by category (USD millions)", table_rows)
    table_data, table_tokens, table_anchors = read_table(table_canvas)

    return [
        Region(
            "p1-scope",
            1,
            "text",
            (0, 0, 560, 60),
            "This report covers fiscal year 2025.",
            "This report covers fiscal year 2025.",
        ),
        Region(
            "p1-growth",
            1,
            "text",
            (0, 60, 560, 120),
            "Revenue grew in all four quarters.",
            "Revenue grew in all four quarters.",
        ),
        Region(
            "p1-costs",
            1,
            "text",
            (0, 120, 560, 180),
            "Operating costs are reported by category.",
            "Operating costs are reported by category.",
        ),
        Region(
            "p2-chart",
            2,
            "chart",
            (0, 0, 560, 240),
            "Figure 1. Quarterly revenue.",
            chart_canvas,
            data=chart_data,
            structural_tokens=chart_tokens,
            anchors=chart_anchors,
        ),
        Region(
            "p3-table",
            3,
            "table",
            (0, 0, 560, 200),
            "Table 1. Operating costs.",
            table_canvas,
            data=table_data,
            structural_tokens=table_tokens,
            anchors=table_anchors,
        ),
    ]


def build_queries() -> list[EvalQuery]:
    return [
        EvalQuery(
            "chart-peak",
            "In which quarter did revenue peak?",
            ("Q3",),
            ("p2-chart",),
            "chart",
        ),
        EvalQuery(
            "chart-q3-value",
            "What was revenue in Q3?",
            ("48",),
            ("p2-chart",),
            "chart",
        ),
        EvalQuery(
            "chart-delta",
            "How much did revenue grow from Q2 to Q3?",
            ("10",),
            ("p2-chart",),
            "chart",
        ),
        EvalQuery(
            "table-largest",
            "Which operating cost category is the largest?",
            ("Engineering",),
            ("p3-table",),
            "table",
        ),
        EvalQuery(
            "table-total",
            "What is the total operating cost?",
            ("52",),
            ("p3-table",),
            "table",
        ),
        EvalQuery(
            "table-share",
            "What share of operating costs is Engineering?",
            ("42",),
            ("p3-table",),
            "table",
        ),
        EvalQuery(
            "table-lowest",
            "Which operating cost category is the smallest?",
            ("G&A",),
            ("p3-table",),
            "table",
        ),
        EvalQuery(
            "text-scope",
            "What period does the report cover?",
            ("fiscal year 2025",),
            ("p1-scope",),
            "text",
        ),
        EvalQuery(
            "text-figure",
            "What does Figure 1 show?",
            ("Quarterly revenue",),
            ("p2-chart",),
            "text",
        ),
        EvalQuery(
            "mixed",
            "Which quarter had the highest revenue, and what period does the report cover?",
            ("Q3", "fiscal year 2025"),
            ("p2-chart", "p1-scope"),
            "mixed",
        ),
    ]


# ---------------------------------------------------------------------------
# Indexes
# ---------------------------------------------------------------------------


@dataclass
class Index:
    regions: list[Region]
    text_docs: dict[str, list[str]]
    text_idf: dict[str, float]
    text_avgdl: float
    patches: dict[str, list[Patch]]
    joint_docs: dict[str, list[str]]
    joint_idf: dict[str, float]


def idf_stats(docs: dict[str, list[str]]) -> tuple[dict[str, float], float]:
    """Okapi-style IDF and average document length over canonical terms."""
    count = len(docs)
    document_frequency: Counter[str] = Counter()
    for terms in docs.values():
        document_frequency.update(set(terms))
    idf = {
        term: math.log((count - frequency + 0.5) / (frequency + 0.5) + 1.0)
        for term, frequency in document_frequency.items()
    }
    average = (
        sum(len(terms) for terms in docs.values()) / count if count else 0.0
    )
    return idf, average


def build_index(regions: list[Region]) -> Index:
    text_docs = {
        region.region_id: canonical_terms(region.text) for region in regions
    }
    text_idf, text_avgdl = idf_stats(text_docs)
    patches = {
        region.region_id: build_patches(region.canvas, region.anchors)
        for region in regions
    }
    joint_docs = {
        region.region_id: canonical_terms(region.text)
        + canonical_terms(" ".join(region.structural_tokens))
        for region in regions
    }
    joint_idf, _ = idf_stats(joint_docs)
    return Index(
        regions,
        text_docs,
        text_idf,
        text_avgdl,
        patches,
        joint_docs,
        joint_idf,
    )


def bm25_score(
    query_terms: list[str],
    document_terms: list[str],
    idf: dict[str, float],
    average_length: float,
    k1: float = 1.2,
    b: float = 0.75,
) -> float:
    if not document_terms or average_length <= 0:
        return 0.0
    frequencies = Counter(document_terms)
    score = 0.0
    for term in query_terms:
        frequency = frequencies.get(term)
        if not frequency:
            continue
        denominator = frequency + k1 * (
            1.0 - b + b * len(document_terms) / average_length
        )
        score += idf.get(term, 0.0) * (
            frequency * (k1 + 1.0)
        ) / denominator
    return score


def text_search(
    index: Index, query: str, k: int = 3, include_zero: bool = True
) -> list[Retrieved]:
    terms = canonical_terms(query)
    scored = [
        (
            bm25_score(
                terms,
                index.text_docs[region.region_id],
                index.text_idf,
                index.text_avgdl,
            ),
            region,
        )
        for region in index.regions
    ]
    scored.sort(key=lambda item: (-item[0], item[1].region_id))
    selected = [item for item in scored if item[0] > 0.0]
    if not selected and include_zero:
        selected = scored
    return [
        Retrieved(region, score, rank)
        for rank, (score, region) in enumerate(selected[:k], start=1)
    ]


def maxsim(query_terms: list[str], patches: list[Patch]) -> float:
    """ColPali-style late interaction over a patch grid.

    For each query term, take the best matching patch.  A term scores 1.0 if it
    appears in any patch's token set.  Sum the per-term maxima.  This is the
    deterministic stand-in for max over patch dot products.
    """
    if not patches:
        return 0.0
    total = 0.0
    for term in query_terms:
        if any(term in patch.tokens for patch in patches):
            total += 1.0
    return total


def visual_search(
    index: Index, query: str, k: int = 3, include_zero: bool = True
) -> list[Retrieved]:
    terms = canonical_terms(query)
    candidates = [
        region for region in index.regions if region.kind in ("chart", "table")
    ]
    scored = [
        (maxsim(terms, index.patches[region.region_id]), region)
        for region in candidates
    ]
    scored.sort(key=lambda item: (-item[0], item[1].region_id))
    selected = [item for item in scored if item[0] > 0.0]
    if not selected and include_zero:
        selected = scored
    return [
        Retrieved(region, score, rank)
        for rank, (score, region) in enumerate(selected[:k], start=1)
    ]


def early_search(
    index: Index, query: str, k: int = 3, include_zero: bool = True
) -> list[Retrieved]:
    """Early fusion: one joint feature space, one score, one ranking.

    Each region is represented by its caption terms plus its structural terms.
    The query is mapped into the same space.  Score is the sum of IDF weights of
    query terms present in the region.  No length normalisation: coverage is the
    signal, which is what a single joint encoder is supposed to provide.
    """
    terms = set(canonical_terms(query))
    scored = []
    for region in index.regions:
        document_terms = set(index.joint_docs[region.region_id])
        score = sum(
            index.joint_idf.get(term, 0.0)
            for term in terms
            if term in document_terms
        )
        scored.append((score, region))
    scored.sort(key=lambda item: (-item[0], item[1].region_id))
    selected = [item for item in scored if item[0] > 0.0]
    if not selected and include_zero:
        selected = scored
    return [
        Retrieved(region, score, rank)
        for rank, (score, region) in enumerate(selected[:k], start=1)
    ]


def reciprocal_rank_fusion(
    rankings: list[list[Retrieved]], k: int = 60
) -> list[Retrieved]:
    scores: dict[str, float] = {}
    regions: dict[str, Region] = {}
    for ranking in rankings:
        for item in ranking:
            scores[item.region.region_id] = scores.get(
                item.region.region_id, 0.0
            ) + (1.0 / (k + item.rank))
            regions[item.region.region_id] = item.region
    ordered = sorted(scores, key=lambda rid: (-scores[rid], rid))
    return [
        Retrieved(regions[rid], scores[rid], rank)
        for rank, rid in enumerate(ordered, start=1)
    ]


def late_search(index: Index, query: str, k: int = 3) -> list[Retrieved]:
    """Late fusion: keep both rankings, merge with RRF.

    Only positive-scoring items enter the fusion.  An RRF that includes
    zero-score items gives every query a free vote for the same fallback
    region, which is how late fusion quietly becomes worse than text-only.
    """
    text_ranking = text_search(index, query, k=k, include_zero=False)
    visual_ranking = visual_search(index, query, k=k, include_zero=False)
    fused = reciprocal_rank_fusion([text_ranking, visual_ranking])[:k]
    if not fused:
        fused = text_search(index, query, k=k, include_zero=True)
    return fused


# ---------------------------------------------------------------------------
# Answering and citation
# ---------------------------------------------------------------------------


def _series(region: Region) -> tuple[tuple[str, int], ...]:
    return region.data.get("series", ())


def _rows(region: Region) -> tuple[tuple[str, int], ...]:
    return region.data.get("rows", ())


def summarize_chart(region: Region) -> str:
    series = _series(region)
    if not series:
        return region.text
    peak = max(series, key=lambda item: item[1])
    low = min(series, key=lambda item: item[1])
    total = sum(value for _, value in series)
    return (
        f"chart: {len(series)} bars; max {peak[0]}={peak[1]}; "
        f"min {low[0]}={low[1]}; total={total}"
    )


def summarize_table(region: Region) -> str:
    rows = _rows(region)
    if not rows:
        return region.text
    largest = max(rows, key=lambda item: item[1])
    smallest = min(rows, key=lambda item: item[1])
    total = sum(value for _, value in rows)
    return (
        f"table: {len(rows)} rows; max {largest[0]}={largest[1]}; "
        f"min {smallest[0]}={smallest[1]}; total={total}"
    )


def answer_chart(region: Region, query: str, fallback: str = "caption") -> str:
    series = _series(region)
    low = query.lower()
    if not series:
        return region.text
    if "grow" in low or "change" in low or "delta" in low:
        match = re.search(r"from (q\d) to (q\d)", low)
        if match:
            values = dict(series)
            left, right = match.group(1).upper(), match.group(2).upper()
            if left in values and right in values:
                return str(values[right] - values[left])
    if "peak" in low or "highest" in low or "most" in low:
        return max(series, key=lambda item: item[1])[0]
    if "lowest" in low or "least" in low:
        return min(series, key=lambda item: item[1])[0]
    match = re.search(r"\bin (q\d)\b", low)
    if match:
        label = match.group(1).upper()
        values = dict(series)
        if label in values:
            return str(values[label])
    if fallback == "summary":
        return summarize_chart(region)
    return region.text


def answer_table(region: Region, query: str, fallback: str = "caption") -> str:
    rows = _rows(region)
    low = query.lower()
    if not rows:
        return region.text
    if "largest" in low or "highest" in low or "most" in low:
        return max(rows, key=lambda item: item[1])[0]
    if "smallest" in low or "lowest" in low or "least" in low:
        return min(rows, key=lambda item: item[1])[0]
    if "total" in low or "sum" in low:
        return str(sum(value for _, value in rows))
    if "share" in low or "percent" in low:
        total = sum(value for _, value in rows)
        for label, value in rows:
            if label.lower() in low:
                return f"{round(100 * value / total)}%"
    if fallback == "summary":
        return summarize_table(region)
    return region.text


def answer_text(region: Region, query: str) -> str:
    sentences = [
        part.strip()
        for part in re.split(r"(?<=[.!?])\s+", region.text)
        if part.strip()
    ]
    if not sentences:
        return region.text
    query_terms = set(canonical_terms(query))
    best = max(
        sentences,
        key=lambda sentence: (
            len(query_terms & set(canonical_terms(sentence))),
            -len(sentence),
        ),
    )
    return best


def answer_from(
    region: Region,
    query: str,
    text_only: bool = False,
    visual_only: bool = False,
) -> str:
    if text_only:
        return answer_text(region, query) if region.kind == "text" else region.text
    if visual_only:
        if region.kind == "chart":
            return answer_chart(region, query, fallback="summary")
        if region.kind == "table":
            return answer_table(region, query, fallback="summary")
        return ""
    if region.kind == "chart":
        return answer_chart(region, query)
    if region.kind == "table":
        return answer_table(region, query)
    return answer_text(region, query)


def answer_mixed(regions: list[Region], query: str) -> str:
    """Answer a mixed question from the best visual and the best text region.

    A real system would decompose the question first.  Here the decomposition
    is structural: one chart/table region supplies the data half, one text
    region supplies the prose half.
    """
    visual_region = next(
        (region for region in regions if region.kind in ("chart", "table")), None
    )
    text_region = next(
        (region for region in regions if region.kind == "text"), None
    )
    parts: list[str] = []
    if visual_region is not None:
        parts.append(answer_from(visual_region, query))
    if text_region is not None:
        parts.append(answer_text(text_region, query))
    if not parts and regions:
        parts.append(answer_from(regions[0], query))
    return " ".join(dict.fromkeys(part for part in parts if part))


def build_citation(region: Region, query: str) -> Citation:
    if region.kind == "chart":
        series = _series(region)
        low = query.lower()
        if "grow" in low or "change" in low or "delta" in low:
            match = re.search(r"from (q\d) to (q\d)", low)
            if match:
                left, right = match.group(1).upper(), match.group(2).upper()
                values = dict(series)
                quote = f"{left} = {values.get(left)}; {right} = {values.get(right)}"
                return Citation(
                    region.region_id,
                    region.page,
                    region.kind,
                    region.bbox,
                    quote,
                    (str(values.get(left)), str(values.get(right))),
                )
        if "peak" in low or "highest" in low:
            label, value = max(series, key=lambda item: item[1])
            return Citation(
                region.region_id,
                region.page,
                region.kind,
                region.bbox,
                f"{label} = {value}",
                (label, str(value)),
            )
        if "lowest" in low or "least" in low:
            label, value = min(series, key=lambda item: item[1])
            return Citation(
                region.region_id,
                region.page,
                region.kind,
                region.bbox,
                f"{label} = {value}",
                (label, str(value)),
            )
        match = re.search(r"\bin (q\d)\b", low)
        if match:
            label = match.group(1).upper()
            value = dict(series).get(label)
            return Citation(
                region.region_id,
                region.page,
                region.kind,
                region.bbox,
                f"{label} = {value}",
                (label, str(value)),
            )
    if region.kind == "table":
        rows = _rows(region)
        low = query.lower()
        if "largest" in low or "highest" in low:
            label, value = max(rows, key=lambda item: item[1])
            return Citation(
                region.region_id,
                region.page,
                region.kind,
                region.bbox,
                f"{label} = {value}",
                (label, str(value)),
            )
        if "smallest" in low or "lowest" in low:
            label, value = min(rows, key=lambda item: item[1])
            return Citation(
                region.region_id,
                region.page,
                region.kind,
                region.bbox,
                f"{label} = {value}",
                (label, str(value)),
            )
        if "total" in low or "sum" in low:
            total = sum(value for _, value in rows)
            return Citation(
                region.region_id,
                region.page,
                region.kind,
                region.bbox,
                f"total = {total}",
                (str(total),),
            )
        if "share" in low or "percent" in low:
            total = sum(value for _, value in rows)
            for label, value in rows:
                if label.lower() in low:
                    share = round(100 * value / total)
                    return Citation(
                        region.region_id,
                        region.page,
                        region.kind,
                        region.bbox,
                        f"{label} = {value}/{total} = {share}%",
                        (label, str(value), str(total), str(share)),
                    )
    return Citation(
        region.region_id,
        region.page,
        region.kind,
        region.bbox,
        region.text,
        tuple(tokenize(region.text))[:6],
    )


def validate_citation(citation: Citation, region: Region) -> bool:
    haystack = (region.text + " " + region.canvas).lower()
    return all(
        term.lower() in haystack for term in citation.evidence_terms if term
    )


# ---------------------------------------------------------------------------
# Query execution
# ---------------------------------------------------------------------------


def region_tokens(region: Region) -> int:
    return len(tokenize(region.text))


def visual_token_count(region: Region) -> int:
    return len(region.structural_tokens)


def run_query(index: Index, query: EvalQuery, mode: str) -> Answer:
    if mode == "text":
        ranking = text_search(index, query.query, k=3)
        top = ranking[0].region
        answer = answer_from(top, query.query, text_only=True)
        citation = build_citation(top, query.query)
        context = sum(region_tokens(item.region) for item in ranking)
        visual = 0
    elif mode == "visual":
        ranking = visual_search(index, query.query, k=3)
        top = ranking[0].region
        answer = answer_from(top, query.query, visual_only=True)
        citation = build_citation(top, query.query)
        context = sum(visual_token_count(item.region) for item in ranking)
        visual = context
    elif mode == "early":
        ranking = early_search(index, query.query, k=3)
        top = ranking[0].region
        answer = answer_from(top, query.query)
        citation = build_citation(top, query.query)
        context = sum(
            region_tokens(item.region) + visual_token_count(item.region)
            for item in ranking
        )
        visual = sum(visual_token_count(item.region) for item in ranking)
    elif mode == "late":
        ranking = late_search(index, query.query, k=3)
        regions = [item.region for item in ranking]
        if query.kind == "mixed":
            answer = answer_mixed(regions, query.query)
        else:
            answer = answer_from(regions[0], query.query)
        citation = build_citation(regions[0], query.query)
        context = sum(
            region_tokens(item.region) + visual_token_count(item.region)
            for item in ranking
        )
        visual = sum(visual_token_count(item.region) for item in ranking)
    else:
        raise ValueError(f"unknown mode: {mode}")

    answer_ok = all(fact.lower() in answer.lower() for fact in query.required)
    citation_ok = citation.region_id in query.gold_regions and validate_citation(
        citation,
        next(
            region
            for region in index.regions
            if region.region_id == citation.region_id
        ),
    )
    return Answer(
        name=query.name,
        query=query.query,
        mode=mode,
        answer=answer,
        answer_ok=answer_ok,
        retrieved=tuple(item.region.region_id for item in ranking),
        citation=citation,
        citation_ok=citation_ok,
        context_tokens=context,
        visual_tokens=visual,
    )


def retrieval_hit(answer: Answer, gold: tuple[str, ...], k: int) -> bool:
    return any(region_id in gold for region_id in answer.retrieved[:k])


# ---------------------------------------------------------------------------
# Cost model
# ---------------------------------------------------------------------------

TEXT_ENCODE_COST = 0.00001
TEXT_ENCODE_MS = 5.0
VISUAL_ENCODE_COST = 0.0005  # per page image
VISUAL_ENCODE_MS = 300.0
ALIGN_COST = 0.0001
ALIGN_MS = 20.0
QUERY_COST = 0.00001
QUERY_MS = 5.0
MAXSIM_COST_PER_REGION = 0.000002
MAXSIM_MS_PER_REGION = 0.5
GEN_COST_PER_1K = 0.002
GEN_MS_PER_TOKEN = 0.02


@dataclass
class Cost:
    ingest: float = 0.0
    ingest_ms: float = 0.0
    query: float = 0.0
    query_ms: float = 0.0


def ingest_cost(regions: list[Region], pages: int, mode: str) -> Cost:
    cost = Cost()
    text_regions = len(regions)
    visual_regions = sum(
        1 for region in regions if region.kind in ("chart", "table")
    )
    if mode == "text":
        cost.ingest = text_regions * TEXT_ENCODE_COST
        cost.ingest_ms = text_regions * TEXT_ENCODE_MS
    elif mode == "visual":
        cost.ingest = pages * VISUAL_ENCODE_COST
        cost.ingest_ms = pages * VISUAL_ENCODE_MS
    elif mode == "early":
        cost.ingest = (
            text_regions * TEXT_ENCODE_COST
            + pages * VISUAL_ENCODE_COST
            + visual_regions * ALIGN_COST
        )
        cost.ingest_ms = (
            text_regions * TEXT_ENCODE_MS
            + pages * VISUAL_ENCODE_MS
            + visual_regions * ALIGN_MS
        )
    elif mode == "late":
        cost.ingest = (
            text_regions * TEXT_ENCODE_COST + pages * VISUAL_ENCODE_COST
        )
        cost.ingest_ms = (
            text_regions * TEXT_ENCODE_MS + pages * VISUAL_ENCODE_MS
        )
    return cost


def query_cost(answer: Answer, regions: int, mode: str) -> Cost:
    cost = Cost()
    generation = answer.context_tokens / 1000 * GEN_COST_PER_1K
    generation_ms = answer.context_tokens * GEN_MS_PER_TOKEN
    if mode in ("text", "visual"):
        cost.query = (
            QUERY_COST + regions * MAXSIM_COST_PER_REGION + generation
        )
        cost.query_ms = (
            QUERY_MS + regions * MAXSIM_MS_PER_REGION + generation_ms
        )
    else:
        cost.query = (
            2 * QUERY_COST
            + 2 * regions * MAXSIM_COST_PER_REGION
            + generation
        )
        cost.query_ms = (
            2 * QUERY_MS
            + 2 * regions * MAXSIM_MS_PER_REGION
            + generation_ms
        )
    return cost


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _status(value: bool) -> str:
    return "OK" if value else "MISS"


def run_lab() -> dict[str, object]:
    regions = build_document()
    queries = build_queries()
    index = build_index(regions)
    pages = len({region.page for region in regions})

    modes = ("text", "visual", "early", "late")
    results = {
        mode: [run_query(index, query, mode) for query in queries]
        for mode in modes
    }

    def correct(mode: str) -> int:
        return sum(1 for answer in results[mode] if answer.answer_ok)

    def hit1(mode: str) -> int:
        return sum(
            1
            for answer, query in zip(results[mode], queries)
            if retrieval_hit(answer, query.gold_regions, 1)
        )

    def hit3(mode: str) -> int:
        return sum(
            1
            for answer, query in zip(results[mode], queries)
            if retrieval_hit(answer, query.gold_regions, 3)
        )

    def cited(mode: str) -> int:
        return sum(1 for answer in results[mode] if answer.citation_ok)

    costs = {mode: ingest_cost(regions, pages, mode) for mode in modes}
    query_costs = {
        mode: [
            query_cost(answer, len(regions), mode) for answer in results[mode]
        ]
        for mode in modes
    }

    print("=" * 78)
    print("TOPIC 34h - MULTIMODAL RAG LAB")
    print("=" * 78)
    print()

    print("1. Document")
    print(f"   pages:   {pages}")
    print(f"   regions: {len(regions)}")
    for region in regions:
        print(
            f"   {region.region_id:<10} p{region.page} {region.kind:<5} "
            f"tokens={len(tokenize(region.text)):>2} "
            f"visual={len(region.structural_tokens):>2} "
            f"bbox={region.bbox}"
        )
    print()

    print("2. Chart as rendered and read")
    chart = next(region for region in regions if region.kind == "chart")
    for line in chart.canvas.splitlines():
        print(f"   {line}")
    print(f"   read: {chart.data['series']}")
    print(f"   structural tokens: {len(chart.structural_tokens)}")
    print()

    print("3. Table as rendered and read")
    table = next(region for region in regions if region.kind == "table")
    for line in table.canvas.splitlines():
        print(f"   {line}")
    print(f"   read: {table.data['rows']}")
    print(f"   structural tokens: {len(table.structural_tokens)}")
    print()

    print("4. Text-only retrieval (prose + captions, BM25)")
    for answer in results["text"]:
        print(
            f"   {answer.name:<16} {_status(answer.answer_ok):<5} "
            f"top={answer.retrieved[0]:<10} ans={answer.answer[:40]!r}"
        )
    print(
        f"   answer: {correct('text')}/{len(queries)}, "
        f"hit@1: {hit1('text')}/{len(queries)}, "
        f"hit@3: {hit3('text')}/{len(queries)}, "
        f"cited: {cited('text')}/{len(queries)}"
    )
    print()

    print("5. Visual-only retrieval (MaxSim over patches)")
    for answer in results["visual"]:
        print(
            f"   {answer.name:<16} {_status(answer.answer_ok):<5} "
            f"top={answer.retrieved[0]:<10} ans={answer.answer[:40]!r}"
        )
    print(
        f"   answer: {correct('visual')}/{len(queries)}, "
        f"hit@1: {hit1('visual')}/{len(queries)}, "
        f"hit@3: {hit3('visual')}/{len(queries)}, "
        f"cited: {cited('visual')}/{len(queries)}"
    )
    print()

    print("6. Early fusion (one joint feature space)")
    for answer in results["early"]:
        print(
            f"   {answer.name:<16} {_status(answer.answer_ok):<5} "
            f"top={answer.retrieved[0]:<10} ans={answer.answer[:40]!r}"
        )
    print(
        f"   answer: {correct('early')}/{len(queries)}, "
        f"hit@1: {hit1('early')}/{len(queries)}, "
        f"hit@3: {hit3('early')}/{len(queries)}, "
        f"cited: {cited('early')}/{len(queries)}"
    )
    print()

    print("7. Late fusion (RRF over text and visual)")
    for answer in results["late"]:
        print(
            f"   {answer.name:<16} {_status(answer.answer_ok):<5} "
            f"top={','.join(answer.retrieved[:3]):<28} "
            f"ans={answer.answer[:50]!r}"
        )
    print(
        f"   answer: {correct('late')}/{len(queries)}, "
        f"hit@1: {hit1('late')}/{len(queries)}, "
        f"hit@3: {hit3('late')}/{len(queries)}, "
        f"cited: {cited('late')}/{len(queries)}"
    )
    print()

    print("8. Per-kind answer accuracy")
    print("   kind     text  visual  early  late")
    for kind in ("chart", "table", "text", "mixed"):
        row = []
        for mode in modes:
            selected = [
                answer
                for answer, query in zip(results[mode], queries)
                if query.kind == kind
            ]
            row.append(
                f"{sum(1 for a in selected if a.answer_ok)}/{len(selected)}"
            )
        print(f"   {kind:<8} {row[0]:>4}  {row[1]:>6}  {row[2]:>5}  {row[3]:>4}")
    print()

    print("9. The mixed question")
    mixed = next(answer for answer in results["late"] if answer.name == "mixed")
    print(f"   query: {mixed.query}")
    print(f"   answer: {mixed.answer}")
    print(f"   retrieved: {mixed.retrieved}")
    print(f"   citation: {mixed.citation}")
    print(f"   citation valid: {mixed.citation_ok}")
    print()

    print("10. Cost, tokens, and index size")
    for mode in modes:
        ingest = costs[mode]
        query_total = sum(cost.query for cost in query_costs[mode])
        query_ms = sum(cost.query_ms for cost in query_costs[mode])
        tokens = sum(answer.context_tokens for answer in results[mode])
        visual = sum(answer.visual_tokens for answer in results[mode])
        print(
            f"   {mode:<7} ingest=${ingest.ingest:.4f} "
            f"({ingest.ingest_ms:.0f} ms)  "
            f"query=${query_total:.4f} ({query_ms:.0f} ms)  "
            f"ctx={tokens} tok (visual={visual})"
        )
    print()

    print("11. What each mode can and cannot see")
    print("   text:   reads prose and captions; cannot read chart/table data")
    print("   visual: reads chart/table structure; cannot read prose regions")
    print("   early:  one joint vector; coverage wins, but one region answers")
    print("   late:   keeps both rankings and merges them; best coverage")
    print()

    print("12. Grounding rule")
    print("   every answer carries a Citation with page, bbox, and evidence terms")
    print("   the citation is valid only if it names a gold region and the")
    print("   evidence terms actually appear in that region's text or canvas")
    print()
    print("=" * 78)

    return {
        "regions": regions,
        "queries": queries,
        "index": index,
        "results": results,
        "text_correct": correct("text"),
        "visual_correct": correct("visual"),
        "early_correct": correct("early"),
        "late_correct": correct("late"),
        "text_hit1": hit1("text"),
        "visual_hit1": hit1("visual"),
        "early_hit1": hit1("early"),
        "late_hit1": hit1("late"),
        "text_cited": cited("text"),
        "visual_cited": cited("visual"),
        "early_cited": cited("early"),
        "late_cited": cited("late"),
        "costs": costs,
        "query_costs": query_costs,
        "pages": pages,
    }


def main() -> None:
    run_lab()


if __name__ == "__main__":
    main()
