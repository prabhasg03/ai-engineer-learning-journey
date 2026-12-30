"""Topic 37 - Just-in-time retrieval and progressive disclosure lab.

Compare two ways of feeding a model the evidence it needs:

* STUFF - load every document into the context window up front, truncated to
  a fixed token budget (the "stuff everything" sketch);
* JIT   - a deterministic scripted agent explores a workspace with tools:
          list_dir (metadata only), search (pointers + short snippets),
          grep (path:line pointers), head and read_section (a bounded slice
          with pointer metadata), then answers with a path:line citation.

Everything is offline and deterministic.  The "agent" is a fixed policy, not
an LLM, and the "reader" is an extractive best-line picker over the lines it
actually fetched, using IDF weights over the workspace line index.  That
keeps the comparison honest: STUFF can only answer from lines that survived
truncation, and JIT can only answer from lines its tool calls returned.

Run:

    python jit_retrieval_lab.py

ASCII-only output.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[a-z0-9_]+")

_STOP = frozenset(
    "a an the is are was were be been being of to in on for and or with by "
    "from as at it its this that these those what which who whom how when "
    "where why do does did have has had will would should could can must we "
    "our you your they their there here than then after before into about "
    "much many long last use used using with without".split()
)


def count_tokens(text: str) -> int:
    """Token proxy: lowercase alphanumeric/underscore word pieces."""
    return len(_TOKEN_RE.findall(text.lower()))


def terms(text: str) -> list[str]:
    """Content terms: tokenized, stopwords removed, no stemming."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOP]


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Doc:
    path: str
    kind: str  # md | json | yaml | csv | log | txt
    updated: str  # ISO date, used for ordering and metadata
    summary: str  # one-line description, metadata only
    lines: tuple[str, ...]
    version: str  # content fingerprint, guards against pointer drift
    size_tokens: int


def make_doc(
    path: str,
    kind: str,
    updated: str,
    summary: str,
    lines: list[str] | tuple[str, ...],
) -> Doc:
    line_tuple = tuple(lines)
    body = "\n".join(line_tuple)
    version = hashlib.sha1(body.encode("utf-8")).hexdigest()[:8]
    size = sum(count_tokens(line) for line in line_tuple)
    return Doc(path, kind, updated, summary, line_tuple, version, size)


@dataclass(frozen=True)
class Question:
    name: str
    query: str
    subqueries: tuple[str, ...]
    required: tuple[str, ...]
    gold_lines: tuple[tuple[str, int], ...]  # (path, 1-based line number)
    kind: str  # small | large | multi


@dataclass(frozen=True)
class ToolCall:
    name: str
    args: str
    output_tokens: int


# ---------------------------------------------------------------------------
# Workspace and line index
# ---------------------------------------------------------------------------


class Workspace:
    """An immutable project workspace whose tools log every call they serve."""

    def __init__(self, docs: list[Doc] | tuple[Doc, ...]):
        self.docs: tuple[Doc, ...] = tuple(sorted(docs, key=lambda d: d.path))
        self.by_path: dict[str, Doc] = {d.path: d for d in self.docs}
        self.calls: list[ToolCall] = []
        self._line_tokens: list[tuple[Doc, int, tuple[str, ...]]] = []
        df: Counter[str] = Counter()
        for doc in self.docs:
            for number, line in enumerate(doc.lines, start=1):
                line_terms = tuple(terms(line))
                self._line_tokens.append((doc, number, line_terms))
                df.update(set(line_terms))
        total_lines = len(self._line_tokens)
        self.avgdl = (
            sum(len(t) for _, _, t in self._line_tokens) / total_lines
            if total_lines
            else 0.0
        )
        self.idf: dict[str, float] = {
            term: math.log(1.0 + (total_lines - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def reset_log(self) -> None:
        self.calls.clear()

    def log(self, name: str, args: str, output_tokens: int) -> None:
        self.calls.append(ToolCall(name, args, output_tokens))

    @property
    def tool_calls(self) -> int:
        return len(self.calls)

    @property
    def tool_tokens(self) -> int:
        return sum(call.output_tokens for call in self.calls)

    @property
    def total_tokens(self) -> int:
        return sum(doc.size_tokens for doc in self.docs)


def match_score(query_terms: set[str], line: str, idf: dict[str, float]) -> float:
    """IDF-weighted overlap between query terms and one line."""
    line_terms = set(terms(line))
    return sum(idf.get(t, 0.0) for t in (query_terms & line_terms))


def best_line(
    query: str, idf: dict[str, float], lines: list[tuple[str, int, str]]
) -> tuple[str, int, str] | None:
    """Extractive reader: highest IDF overlap, then shortest, then earliest."""
    query_terms = set(terms(query))
    best: tuple[str, int, str] | None = None
    best_key: tuple[float, int, str, int] | None = None
    for path, number, text in lines:
        score = match_score(query_terms, text, idf)
        if score <= 0.0:
            continue
        key = (-score, len(text), path, number)
        if best_key is None or key < best_key:
            best_key = key
            best = (path, number, text)
    return best


# ---------------------------------------------------------------------------
# Tools: progressive disclosure over the workspace
# ---------------------------------------------------------------------------

SNIPPET_WORDS = 8
GREP_EXCERPT_WORDS = 8
READ_PAD = 2
READ_WINDOW = 5
SEARCH_K = 3
METADATA_LEVELS = ("L0", "L1")


@dataclass(frozen=True)
class ListingEntry:
    path: str
    kind: str
    size_tokens: int
    updated: str
    summary: str | None


@dataclass(frozen=True)
class Listing:
    prefix: str
    level: str
    entries: tuple[ListingEntry, ...]
    text: str
    tokens: int


def metadata_line(doc: Doc, level: str) -> str:
    if level == "L2":
        raise ValueError("L2 is the full payload and is not a metadata level")
    if level not in METADATA_LEVELS:
        raise ValueError(f"unknown metadata level: {level}")
    base = (
        f"{doc.path} | {doc.kind} | size_tok={doc.size_tokens} | "
        f"updated={doc.updated}"
    )
    if level == "L0":
        return base
    return f'{base} | summary="{doc.summary}"'


def list_dir(
    ws: Workspace, prefix: str = "", level: str = "L1"
) -> Listing:
    """Metadata only: name, kind, size, timestamp, and optional summary."""
    if level not in METADATA_LEVELS:
        raise ValueError(f"list_dir supports L0 and L1, not {level}")
    docs = [doc for doc in ws.docs if doc.path.startswith(prefix)]
    header = f"DIR prefix={prefix or '.'} entries={len(docs)} level={level}"
    body = [metadata_line(doc, level) for doc in docs]
    text = "\n".join([header, *body])
    tokens = count_tokens(text)
    ws.log("list_dir", f"prefix={prefix!r} level={level}", tokens)
    entries = tuple(
        ListingEntry(
            doc.path,
            doc.kind,
            doc.size_tokens,
            doc.updated,
            doc.summary if level == "L1" else None,
        )
        for doc in docs
    )
    return Listing(prefix, level, entries, text, tokens)


def _snippet(line: str, query_terms: set[str]) -> str:
    words = line.split()
    if len(words) <= SNIPPET_WORDS:
        return line.strip()
    anchor = 0
    for index, word in enumerate(words):
        if set(_TOKEN_RE.findall(word.lower())) & query_terms:
            anchor = index
            break
    start = max(0, min(anchor - 1, len(words) - SNIPPET_WORDS))
    end = start + SNIPPET_WORDS
    piece = " ".join(words[start:end])
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(words) else ""
    return f"{prefix}{piece}{suffix}"


@dataclass(frozen=True)
class Hit:
    rank: int
    path: str
    line: int
    score: float
    version: str
    snippet: str

    @property
    def pointer(self) -> str:
        return f"{self.path}:{self.line}"


@dataclass(frozen=True)
class SearchResult:
    query: str
    k: int
    hits: tuple[Hit, ...]
    text: str
    tokens: int


def search(ws: Workspace, query: str, k: int = SEARCH_K) -> SearchResult:
    """Top-k line pointers with short snippets.  Never returns full documents."""
    query_terms = set(terms(query))
    header = f'SEARCH query="{query}" k={k}'
    if not query_terms or not ws._line_tokens:
        text = header + "\nNO_HITS"
        ws.log("search", f"query={query!r} k={k}", count_tokens(text))
        return SearchResult(query, k, (), text, count_tokens(text))
    k1, b = 1.2, 0.75
    scored: list[tuple[float, Doc, int, str]] = []
    for doc, number, line_terms in ws._line_tokens:
        if not line_terms:
            continue
        freq = Counter(line_terms)
        score = 0.0
        for term in query_terms:
            tf = freq.get(term, 0)
            if not tf:
                continue
            denominator = tf + k1 * (
                1.0 - b + b * len(line_terms) / (ws.avgdl or 1.0)
            )
            score += ws.idf[term] * (tf * (k1 + 1.0)) / denominator
        if score > 0.0:
            scored.append((score, doc, number, doc.lines[number - 1]))
    scored.sort(key=lambda item: (-item[0], item[1].path, item[2]))
    hits: list[Hit] = []
    rendered = [header]
    for rank, (score, doc, number, line) in enumerate(scored[:k], start=1):
        snippet = _snippet(line, query_terms)
        hit = Hit(rank, doc.path, number, score, doc.version, snippet)
        hits.append(hit)
        rendered.append(
            f"HIT {rank} {hit.pointer} score={score:.3f} "
            f'version={doc.version} snippet="{snippet}"'
        )
    if not hits:
        rendered.append("NO_HITS")
    text = "\n".join(rendered)
    tokens = count_tokens(text)
    ws.log("search", f"query={query!r} k={k}", tokens)
    return SearchResult(query, k, tuple(hits), text, tokens)


@dataclass(frozen=True)
class GrepHit:
    path: str
    line: int
    version: str
    excerpt: str

    @property
    def pointer(self) -> str:
        return f"{self.path}:{self.line}"


@dataclass(frozen=True)
class GrepResult:
    pattern: str
    hits: tuple[GrepHit, ...]
    total_matches: int
    truncated: bool
    text: str
    tokens: int


def grep(
    ws: Workspace, pattern: str, prefix: str = "", max_hits: int = 10
) -> GrepResult:
    """File + line pointers with short excerpts, capped at max_hits."""
    needle = pattern.lower()
    matches: list[GrepHit] = []
    if needle:
        for doc in ws.docs:
            if not doc.path.startswith(prefix):
                continue
            for number, line in enumerate(doc.lines, start=1):
                if needle not in line.lower():
                    continue
                words = line.split()
                if len(words) <= GREP_EXCERPT_WORDS:
                    excerpt = line.strip()
                else:
                    anchor = next(
                        (
                            i
                            for i, w in enumerate(words)
                            if needle in w.lower()
                        ),
                        0,
                    )
                    start = max(
                        0,
                        min(anchor - 1, len(words) - GREP_EXCERPT_WORDS),
                    )
                    excerpt = " ".join(
                        words[start : start + GREP_EXCERPT_WORDS]
                    )
                    if start > 0:
                        excerpt = "..." + excerpt
                    if start + GREP_EXCERPT_WORDS < len(words):
                        excerpt = excerpt + "..."
                matches.append(
                    GrepHit(doc.path, number, doc.version, excerpt)
                )
    shown = matches[:max_hits]
    header = (
        f'GREP pattern="{pattern}" prefix={prefix or "."} '
        f"matches={len(matches)} shown={len(shown)}"
    )
    rendered = [header]
    for hit in shown:
        rendered.append(f"{hit.path}:{hit.line} {hit.version}: {hit.excerpt}")
    truncated = len(matches) > len(shown)
    if truncated:
        rendered.append(f"... {len(matches) - len(shown)} more matches (truncated)")
    text = "\n".join(rendered)
    tokens = count_tokens(text)
    ws.log("grep", f"pattern={pattern!r} max_hits={max_hits}", tokens)
    return GrepResult(pattern, tuple(shown), len(matches), truncated, text, tokens)


@dataclass(frozen=True)
class ReadResult:
    ok: bool
    error: str | None
    path: str
    version: str | None
    offset: int
    limit: int
    total_lines: int
    end_line: int
    lines: tuple[str, ...]
    tokens: int  # whole rendered tool output, header included
    payload_tokens: int  # returned payload lines only
    total_tokens: int  # whole document
    truncated: bool
    next_offset: int | None
    text: str


def _read(
    ws: Workspace,
    path: str,
    offset: int,
    limit: int,
    version: str | None,
    tool_name: str,
) -> ReadResult:
    def log(text: str) -> int:
        tokens = count_tokens(text)
        ws.log(tool_name, f"path={path!r} offset={offset} limit={limit}", tokens)
        return tokens

    doc = ws.by_path.get(path)
    if doc is None:
        text = f"ERROR path={path} error=not_found"
        log(text)
        return ReadResult(
            False, "not_found", path, None, offset, limit, 0, 0, (), 0, 0, 0,
            False, None, text,
        )
    if version is not None and version != doc.version:
        text = (
            f"ERROR path={path} error=stale_pointer "
            f"expected={version} actual={doc.version} reread=search_again"
        )
        log(text)
        return ReadResult(
            False, "stale_pointer", path, doc.version, offset, limit,
            len(doc.lines), 0, (), 0, 0, doc.size_tokens, False, None, text,
        )
    total = len(doc.lines)
    start = max(1, offset)
    lim = max(1, limit)
    end = min(total, start + lim - 1)
    if start > total:
        slice_lines: tuple[str, ...] = ()
    else:
        slice_lines = doc.lines[start - 1 : end]
    last = start + len(slice_lines) - 1 if slice_lines else start - 1
    truncated = start > 1 or last < total
    next_offset = last + 1 if slice_lines and last < total else None
    payload_tokens = sum(count_tokens(line) for line in slice_lines)
    header = (
        f"READ path={path} offset={start} limit={lim} "
        f"lines={start}-{last} of {total} tokens_shown={payload_tokens} "
        f"doc_tokens={doc.size_tokens} truncated={str(truncated).lower()} "
        f"next_offset={next_offset if next_offset is not None else 'none'} "
        f"version={doc.version}"
    )
    body = [
        f"{start + index}: {line}" for index, line in enumerate(slice_lines)
    ]
    text = "\n".join([header, *body])
    tokens = log(text)
    return ReadResult(
        True,
        None,
        path,
        doc.version,
        start,
        lim,
        total,
        last,
        slice_lines,
        tokens,
        payload_tokens,
        doc.size_tokens,
        truncated,
        next_offset,
        text,
    )


def read_section(
    ws: Workspace,
    path: str,
    offset: int = 1,
    limit: int = 10,
    version: str | None = None,
) -> ReadResult:
    """Fetch one bounded slice.  Returns pointer metadata, not the whole file."""
    return _read(ws, path, offset, limit, version, "read_section")


def head(ws: Workspace, path: str, n: int = 5) -> ReadResult:
    """First n lines of a file, same pointer metadata as read_section."""
    return _read(ws, path, 1, n, None, "head")


def parse_pointer(pointer: str) -> tuple[str, int]:
    path, _, line = pointer.rpartition(":")
    if not path or not line.isdigit() or int(line) < 1:
        raise ValueError(f"not a path:line pointer: {pointer!r}")
    return path, int(line)


def expand_pointer(
    ws: Workspace,
    pointer: str,
    pad: int = READ_PAD,
    limit: int | None = None,
) -> ReadResult:
    """Expand a path:line pointer into a bounded read around that line."""
    path, line = parse_pointer(pointer)
    window = limit if limit is not None else 2 * pad + 1
    offset = max(1, line - pad)
    return read_section(ws, path, offset, window)


# ---------------------------------------------------------------------------
# Synthetic workspace: anchors with evidence plus deterministic fillers
# ---------------------------------------------------------------------------

CONTEXT_BUDGET = 2400  # tokens available for one-shot stuffed context
LARGE_DOC_LINES = 90


def line_of(doc: Doc, needle: str) -> tuple[str, int]:
    for number, line in enumerate(doc.lines, start=1):
        if needle in line:
            return (doc.path, number)
    raise ValueError(f"{needle!r} not found in {doc.path}")


def _gateway_log() -> Doc:
    lines = ["# gateway access log 2026-11"]
    for number in range(2, LARGE_DOC_LINES + 1):
        if number == 71:
            lines.append(
                "2026-11-16T04:07:55Z WARN gateway retry_budget_ms=2500 "
                "exhausted attempts=3 route=/v1/checkout request_id=req-0097"
            )
        else:
            minute = (number * 7) % 60
            status = (200, 200, 200, 503, 200, 404)[number % 6]
            lines.append(
                f"2026-11-{(number % 28) + 1:02d}T{(number % 24):02d}:{minute:02d}:"
                f"{(number * 13) % 60:02d}Z INFO gateway request completed "
                f"status={status} latency_ms={(number * 11) % 190 + 10} "
                f"route=/v1/items zone=us-east-1 bytes={(number * 97) % 900 + 100} "
                f"request_id=req-{number:04d}"
            )
    return make_doc(
        "logs/gateway-2026-11.log",
        "log",
        "2026-11-16",
        "Gateway access log for November 2026 (large)",
        lines,
    )


def _usage_export() -> Doc:
    lines = ["date,team,pipeline,requests"]
    teams = ("team_atlas", "team_boreal", "team_cinder", "team_delta")
    pipelines = (
        "ledger_async",
        "invoice_sync",
        "search_index",
        "digest_send",
        "export_batch",
    )
    for row in range(1, 180):
        if row == 150:
            lines.append("2026-10-17,team_atlas,ledger_batch,184000")
            continue
        day = (row * 7) % 28 + 1
        team = teams[row % len(teams)]
        pipeline = pipelines[row % len(pipelines)]
        requests = 1000 + (row * 137) % 9000
        lines.append(f"2026-10-{day:02d},{team},{pipeline},{requests}")
    return make_doc(
        "exports/usage-2026-10.csv",
        "csv",
        "2026-11-10",
        "Daily pipeline request counts by team for October 2026 (large)",
        lines,
    )


def _ci_build_log() -> Doc:
    lines = ["CI run 8841 release 2026.11"]
    steps = ("lint", "typecheck", "unit_tests", "build_image", "smoke_tests")
    for number in range(2, 101):
        if number == 83:
            lines.append(
                "step deploy_canary: max_error_rate=0.02 duration_s=180"
            )
        else:
            step = steps[number % len(steps)]
            lines.append(
                f"step {step} shard={number % 4}: passed={(number * 31) % 500 + 100} "
                f"failed=0 duration_s={(number * 13) % 90 + 5} "
                f"runner=ci-pool-{number % 8} cache_hit={(number % 2 == 0)}"
            )
    return make_doc(
        "builds/ci-run-8841.txt",
        "log",
        "2026-11-08",
        "CI run 8841 build log for release 2026.11 (large)",
        lines,
    )


def build_anchor_docs() -> list[Doc]:
    architecture = make_doc(
        "docs/architecture.md",
        "md",
        "2026-11-28",
        "Service map and checkout request path",
        [
            "# Architecture",
            "",
            "The platform is split into three services: edge, gateway, and ledger.",
            "",
            "## Request path",
            "",
            "Checkout requests are routed through gateway then ledger.",
            "",
            "Ledger writes are synchronous; notifications are queued.",
        ],
    )
    oncall = make_doc(
        "docs/oncall.md",
        "md",
        "2026-11-26",
        "On-call rotation and escalation policy",
        [
            "# On-call",
            "",
            "Primary on-call rotates weekly across platform engineers.",
            "",
            "The on-call rotation handoff happens every Monday at 09:00 UTC.",
            "",
            "Escalation goes to the platform lead after 15 minutes without acknowledgement.",
            "",
            "Secondary on-call backs up the primary during holidays.",
        ],
    )
    retention = make_doc(
        "config/retention.json",
        "json",
        "2026-11-25",
        "Data retention settings for ledger and audit stores",
        [
            "{",
            '  "ledger_retention_days": 400,',
            '  "audit_retention_days": 2555,',
            '  "draft_retention_days": 30,',
            '  "export_retention_days": 90',
            "}",
        ],
    )
    flags = make_doc(
        "config/feature_flags.yaml",
        "yaml",
        "2026-11-24",
        "Feature flag defaults for checkout and ledger sync",
        [
            "# Feature flag defaults",
            "checkout_v2_enabled: false",
            "new_ledger_sync_enabled: true",
            "digest_batch_size: 200",
            "search_rerank_enabled: true",
        ],
    )
    glossary = make_doc(
        "docs/glossary.md",
        "md",
        "2026-11-22",
        "Glossary of reliability terms used in runbooks",
        [
            "# Glossary",
            "",
            "SLO: service level objective, a target for reliability.",
            "",
            "Error budget: the allowed amount of unreliability in a period.",
            "",
            "Burn rate: how fast the error budget is being consumed.",
        ],
    )
    security = make_doc(
        "docs/security.md",
        "md",
        "2026-11-20",
        "Access control and credential lifecycle notes",
        [
            "# Security notes",
            "",
            "Access tokens expire after 15 minutes.",
            "",
            "Refresh tokens are stored in the vault and rotate on every use.",
            "",
            "Production shells require hardware-key approval.",
        ],
    )
    incident = make_doc(
        "runbooks/incident-042.md",
        "md",
        "2026-11-18",
        "Incident 042 timeline and follow-up actions",
        [
            "# Incident 042",
            "",
            "Severity: sev2. Duration: 47 minutes.",
            "",
            "Root cause of incident 042: connection pool exhaustion in ledger under retry storm.",
            "",
            "Follow-up: add pool saturation alert and cap retries.",
        ],
    )
    planning = make_doc(
        "notes/2026-10-planning.md",
        "md",
        "2026-11-15",
        "Q4 planning notes and migration freeze window",
        [
            "# Planning notes",
            "",
            "Q4 migration freeze starts on 2026-12-15 and ends on 2027-01-05.",
            "",
            "The new notification digest ships after the freeze.",
            "",
            "Owners: platform squad rotates the release checklist.",
        ],
    )
    latency_budget = make_doc(
        "tables/latency-budget.csv",
        "csv",
        "2026-11-01",
        "Per-endpoint p95 latency budgets in milliseconds",
        [
            "service,endpoint,p95_ms,owner",
            "checkout,gateway,120,platform",
            "checkout,ledger,250,ledger-team",
            "search,index,400,search-team",
            "notifications,digest,800,messaging",
            "export,batch,1200,data-team",
        ],
    )
    return [
        architecture,
        oncall,
        retention,
        flags,
        glossary,
        security,
        incident,
        planning,
        latency_budget,
        _gateway_log(),
        _usage_export(),
        _ci_build_log(),
    ]


def build_questions(docs: list[Doc] | None = None) -> list[Question]:
    anchors = {doc.path: doc for doc in (docs or build_anchor_docs())}
    gateway = anchors["logs/gateway-2026-11.log"]
    usage = anchors["exports/usage-2026-10.csv"]
    ci = anchors["builds/ci-run-8841.txt"]
    security = anchors["docs/security.md"]
    planning = anchors["notes/2026-10-planning.md"]
    gateway_ev = line_of(gateway, "retry_budget_ms=2500")
    usage_ev = line_of(usage, "team_atlas,ledger_batch,184000")
    ci_ev = line_of(ci, "max_error_rate=0.02")
    security_ev = line_of(security, "Access tokens expire")
    planning_ev = line_of(planning, "migration freeze starts")

    def q(
        name: str,
        query: str,
        subqueries: tuple[str, ...],
        required: tuple[str, ...],
        gold: tuple[tuple[str, int], ...],
        kind: str,
    ) -> Question:
        return Question(name, query, subqueries, required, gold, kind)

    return [
        q(
            "arch-lookup",
            "Which service handles checkout requests after gateway?",
            ("Which service handles checkout requests after gateway?",),
            ("ledger",),
            (line_of(anchors["docs/architecture.md"], "routed through gateway"),),
            "small",
        ),
        q(
            "oncall-handoff",
            "When does the on-call rotation handoff happen?",
            ("When does the on-call rotation handoff happen?",),
            ("Monday at 09:00 UTC",),
            (line_of(anchors["docs/oncall.md"], "handoff happens"),),
            "small",
        ),
        q(
            "retention-days",
            "How many days does ledger_retention_days keep data?",
            ("How many days does ledger_retention_days keep data?",),
            ("400",),
            (line_of(anchors["config/retention.json"], "ledger_retention_days"),),
            "small",
        ),
        q(
            "flag-default",
            "What is the value of checkout_v2_enabled?",
            ("What is the value of checkout_v2_enabled?",),
            ("false",),
            (line_of(anchors["config/feature_flags.yaml"], "checkout_v2_enabled"),),
            "small",
        ),
        q(
            "security-tokens",
            "How long do access tokens last?",
            ("How long do access tokens last?",),
            ("15 minutes",),
            (security_ev,),
            "small",
        ),
        q(
            "incident-cause",
            "What was the root cause of incident 042?",
            ("What was the root cause of incident 042?",),
            ("connection pool exhaustion",),
            (line_of(anchors["runbooks/incident-042.md"], "Root cause"),),
            "small",
        ),
        q(
            "latency-budget",
            "What is the p95 latency budget for the checkout ledger endpoint?",
            ("What is the p95 latency budget for the checkout ledger endpoint?",),
            ("250",),
            (line_of(anchors["tables/latency-budget.csv"], "checkout,ledger,250"),),
            "small",
        ),
        q(
            "gateway-retry",
            "What is the gateway retry_budget_ms?",
            ("What is the gateway retry_budget_ms?",),
            ("2500",),
            (gateway_ev,),
            "large",
        ),
        q(
            "usage-requests",
            "How many ledger_batch requests did team_atlas send?",
            ("How many ledger_batch requests did team_atlas send?",),
            ("184000",),
            (usage_ev,),
            "large",
        ),
        q(
            "ci-canary",
            "In build 8841, what max_error_rate did deploy_canary use?",
            ("In build 8841, what max_error_rate did deploy_canary use?",),
            ("0.02",),
            (ci_ev,),
            "large",
        ),
        q(
            "multi-retry-tokens",
            "What is the gateway retry_budget_ms and how long do access tokens last?",
            (
                "What is the gateway retry_budget_ms?",
                "How long do access tokens last?",
            ),
            ("2500", "15 minutes"),
            (gateway_ev, security_ev),
            "multi",
        ),
        q(
            "multi-usage-freeze",
            "How many ledger_batch requests did team_atlas send and when does the "
            "Q4 migration freeze start?",
            (
                "How many ledger_batch requests did team_atlas send?",
                "When does the Q4 migration freeze start?",
            ),
            ("184000", "2026-12-15"),
            (usage_ev, planning_ev),
            "multi",
        ),
    ]


SMALL_PROBES = ("arch-lookup", "oncall-handoff", "retention-days", "gateway-retry")


def build_base_workspace() -> Workspace:
    return Workspace(build_anchor_docs())


def build_small_workspace() -> Workspace:
    keep = {
        "docs/architecture.md",
        "docs/oncall.md",
        "config/retention.json",
        "config/feature_flags.yaml",
        "logs/gateway-2026-11.log",
    }
    return Workspace([doc for doc in build_anchor_docs() if doc.path in keep])


def make_filler_doc(index: int) -> Doc:
    """Deterministic background document with no anchor-answer vocabulary."""
    import datetime as _dt

    topics = (
        "inventory sync",
        "shipment digest",
        "weekly metrics",
        "cache review",
        "worker queue",
        "release patch",
    )
    teams = ("squad_alpha", "squad_beta", "squad_gamma")
    topic = topics[index % len(topics)]
    team = teams[index % len(teams)]
    updated = (
        _dt.date(2026, 12, 20) - _dt.timedelta(days=index % 90)
    ).isoformat()
    quantity = 50 + (index * 37) % 400
    hit = 70 + (index * 13) % 28
    lag = 20 + (index * 29) % 180
    kind = ("md", "log", "csv", "json")[index % 4]
    slug = f"archive/note-{index:04d}.{kind}"
    summary = f"Routine {topic} archive record for {team} ({index:04d})"
    if kind == "md":
        lines = [
            f"# Archive note {index:04d}",
            "",
            f"Topic: {topic} for {team}.",
            "",
            f"The {team} reviewed {topic} metrics during sprint {100 + index % 40}.",
            "",
            f"Average queue depth was {quantity} items and cache hit rate was {hit}%.",
            f"Digest lag stayed near {lag} ms across all worker pools.",
            f"Worker lag p50 was {lag - 8} ms and p99 was {lag + 45} ms.",
            f"Batch volume reached {quantity * 3} items during the peak window.",
            "",
            f"The {team} agreed to keep the {topic} schedule unchanged for now.",
            f"Follow-up owner for the {topic} dashboard is {team}.",
            f"Next step: update the {topic} dashboard and archive note {index:04d}.",
            f"Owner: {team} rotation for this routine review.",
            f"Review cadence: every two weeks with the {team} lead.",
        ]
    elif kind == "log":
        lines = ["# archive service log"]
        for n in range(14):
            lines.append(
                f"2026-{(index + n) % 9 + 1:02d}-{(index + n) % 28 + 1:02d}"
                f"T{(n * 3) % 24:02d}:{(index * 7 + n) % 60:02d}:00Z INFO "
                f"{topic.replace(' ', '_')} worker={n % 5} items={quantity + n * 3} "
                f"lag_ms={lag + n * 5} cache_hit={hit - n}% "
                f"pool={team} batch={index + n}"
            )
    elif kind == "csv":
        lines = ["metric,value,window"]
        for n in range(18):
            lines.append(
                f"{topic.replace(' ', '_')}_metric_{n},{quantity + n * 11},{n + 1}h"
            )
        lines.append(f"digest_lag_ms,{lag},1h")
        lines.append(f"worker_p50_ms,{lag - 8},1h")
        lines.append(f"worker_p99_ms,{lag + 45},1h")
    else:
        lines = [
            "{",
            f'  "note": "archive-{index:04d}",',
            f'  "topic": "{topic}",',
            f'  "team": "{team}",',
            f'  "queue_depth": {quantity},',
            f'  "cache_hit_rate": {hit},',
            f'  "digest_lag_ms": {lag},',
            f'  "worker_p50_ms": {lag - 8},',
            f'  "worker_p99_ms": {lag + 45},',
            f'  "batch_size": {100 + index % 150},',
            f'  "retry_window_s": {30 + index % 60},',
            f'  "items_per_batch": {quantity * 3},',
            f'  "review_cadence_days": {7 + index % 14},',
            f'  "owner": "{team}"',
            "}",
        ]
    return make_doc(slug, kind, updated, summary, lines)


def build_sweep_workspace(size: int) -> tuple[Workspace, list[Question]]:
    questions = build_questions()
    if size == 5:
        return build_small_workspace(), [
            q for q in questions if q.name in SMALL_PROBES
        ]
    base = build_anchor_docs()
    fillers = [make_filler_doc(i) for i in range(max(0, size - len(base)))]
    return Workspace(base + fillers), questions


# ---------------------------------------------------------------------------
# Strategy 1: STUFF everything into the window
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StuffContext:
    budget: int
    total_corpus_tokens: int
    tokens: int
    text: str
    loaded_lines: tuple[tuple[str, int, str], ...]
    full_paths: tuple[str, ...]
    partial_paths: tuple[str, ...]
    omitted_paths: tuple[str, ...]


def stuff_workspace(ws: Workspace, budget: int = CONTEXT_BUDGET) -> StuffContext:
    """Newest-first one-shot stuffing, cut off at the token budget."""
    ordered = sorted(ws.docs, key=lambda d: (d.updated, d.path), reverse=True)
    used = 0
    parts: list[str] = []
    loaded: list[tuple[str, int, str]] = []
    full: list[str] = []
    partial: list[str] = []
    omitted: list[str] = []
    stopped = False
    for doc in ordered:
        if stopped:
            omitted.append(doc.path)
            continue
        header = f"=== {doc.path} updated={doc.updated} version={doc.version} ==="
        header_tokens = count_tokens(header)
        if used + header_tokens > budget:
            omitted.append(doc.path)
            stopped = True
            continue
        parts.append(header)
        used += header_tokens
        complete = True
        for number, line in enumerate(doc.lines, start=1):
            line_tokens = count_tokens(line)
            if used + line_tokens > budget:
                complete = False
                stopped = True
                break
            parts.append(line)
            used += line_tokens
            loaded.append((doc.path, number, line))
        if complete:
            full.append(doc.path)
        else:
            partial.append(doc.path)
    return StuffContext(
        budget=budget,
        total_corpus_tokens=ws.total_tokens,
        tokens=used,
        text="\n".join(parts),
        loaded_lines=tuple(loaded),
        full_paths=tuple(full),
        partial_paths=tuple(partial),
        omitted_paths=tuple(omitted),
    )


# ---------------------------------------------------------------------------
# Cost and latency model
# ---------------------------------------------------------------------------

BASE_PROMPT_TOKENS = 120
ANSWER_TOKENS = 40
INPUT_COST_PER_1K = 0.003  # $3 per 1M input tokens
OUTPUT_COST_PER_1K = 0.015  # $15 per 1M output tokens
TOOL_CALL_COST = 0.0002  # fixed overhead billed per tool call
ROUND_TRIP_MS = 450.0  # one model turn plus tool dispatch
TOOL_EXEC_MS = 15.0  # tool execution inside a round trip
PREFILL_MS_PER_TOKEN = 0.08  # 12.5k tokens/s prefill
DECODE_MS_PER_TOKEN = 8.0  # 125 tokens/s decode for the final answer
SLO_MS = 1000.0  # latency-critical path budget


@dataclass(frozen=True)
class Estimate:
    input_tokens: int
    cost_usd: float
    latency_ms: float
    latency_non_rt_ms: float


def estimate(
    context_tokens: int,
    tool_calls: int,
    round_trips: int,
    round_trip_ms: float = ROUND_TRIP_MS,
) -> Estimate:
    """Bill base prompt + context once, plus per-call and per-turn overheads."""
    input_tokens = BASE_PROMPT_TOKENS + context_tokens
    cost = (
        input_tokens / 1000.0 * INPUT_COST_PER_1K
        + tool_calls * TOOL_CALL_COST
        + ANSWER_TOKENS / 1000.0 * OUTPUT_COST_PER_1K
    )
    non_rt = (
        input_tokens * PREFILL_MS_PER_TOKEN
        + ANSWER_TOKENS * DECODE_MS_PER_TOKEN
        + tool_calls * TOOL_EXEC_MS
    )
    latency = round_trips * round_trip_ms + non_rt
    return Estimate(input_tokens, cost, latency, non_rt)


@dataclass
class AgentRun:
    name: str
    query: str
    kind: str
    answers: tuple[str, ...]
    answer: str
    answer_ok: bool
    evidence_hit: bool
    pointer_ok: bool
    context_tokens: int
    tool_calls: int
    round_trips: int
    call_names: tuple[str, ...]
    pointers: tuple[str, ...]
    cost_usd: float
    latency_ms: float
    latency_non_rt_ms: float


def run_stuff(
    ws: Workspace, questions: list[Question], budget: int = CONTEXT_BUDGET
) -> tuple[StuffContext, list[AgentRun]]:
    context = stuff_workspace(ws, budget)
    loaded = list(context.loaded_lines)
    loaded_set = {(path, number) for path, number, _ in loaded}
    est = estimate(context.tokens, 0, 1)
    runs: list[AgentRun] = []
    for question in questions:
        answers: list[str] = []
        for sub in question.subqueries:
            best = best_line(sub, ws.idf, loaded)
            answers.append(best[2] if best is not None else "(no matching evidence)")
        answer = " | ".join(answers)
        runs.append(
            AgentRun(
                name=question.name,
                query=question.query,
                kind=question.kind,
                answers=tuple(answers),
                answer=answer,
                answer_ok=all(r.lower() in answer.lower() for r in question.required),
                evidence_hit=all(gold in loaded_set for gold in question.gold_lines),
                pointer_ok=False,
                context_tokens=context.tokens,
                tool_calls=0,
                round_trips=1,
                call_names=(),
                pointers=(),
                cost_usd=est.cost_usd,
                latency_ms=est.latency_ms,
                latency_non_rt_ms=est.latency_non_rt_ms,
            )
        )
    return context, runs


# ---------------------------------------------------------------------------
# Strategy 2: JIT / progressive disclosure agent policy
# ---------------------------------------------------------------------------


def run_jit(ws: Workspace, question: Question, k: int = SEARCH_K) -> AgentRun:
    """Fixed policy: search -> read slice around top pointer -> extract line.

    One search and one bounded read per subquery.  If search returns nothing,
    fall back to a metadata listing (summaries) before reading a slice.  If a
    pointer is stale or the window has no matching line, try the next hit.
    The final answer turn adds one round trip on top of the tool calls.
    """
    ws.reset_log()
    fetched: list[tuple[str, int, str]] = []
    answers: list[str] = []
    pointers: list[str | None] = []
    for sub in question.subqueries:
        result = search(ws, sub, k=k)
        picked: tuple[tuple[str, int, str], tuple[tuple[str, int, str], ...]] | None = None
        for hit in result.hits[:2]:
            slice_res = read_section(
                ws,
                hit.path,
                max(1, hit.line - READ_PAD),
                READ_WINDOW,
                version=hit.version,
            )
            if not slice_res.ok:
                continue
            window = tuple(
                (hit.path, slice_res.offset + i, line)
                for i, line in enumerate(slice_res.lines)
            )
            best = best_line(sub, ws.idf, list(window))
            if best is not None:
                picked = (best, window)
                break
        if picked is None:
            listing = list_dir(ws, level="L1")
            query_terms = set(terms(sub))
            ranked = sorted(
                listing.entries,
                key=lambda entry: (
                    -match_score(query_terms, entry.summary or "", ws.idf),
                    entry.path,
                ),
            )
            if ranked:
                slice_res = read_section(ws, ranked[0].path, 1, READ_WINDOW)
                if slice_res.ok:
                    window = tuple(
                        (ranked[0].path, 1 + i, line)
                        for i, line in enumerate(slice_res.lines)
                    )
                    best = best_line(sub, ws.idf, list(window))
                    if best is not None:
                        picked = (best, window)
        if picked is None:
            answers.append("(no matching evidence)")
            pointers.append(None)
            continue
        best, window = picked
        fetched.extend(window)
        answers.append(best[2])
        pointers.append(f"{best[0]}:{best[1]}")
    answer = " | ".join(answers)
    fetched_set = {(path, number) for path, number, _ in fetched}
    tool_calls = ws.tool_calls
    round_trips = tool_calls + 1
    est = estimate(ws.tool_tokens, tool_calls, round_trips)
    gold_pointers = tuple(f"{path}:{number}" for path, number in question.gold_lines)
    return AgentRun(
        name=question.name,
        query=question.query,
        kind=question.kind,
        answers=tuple(answers),
        answer=answer,
        answer_ok=all(r.lower() in answer.lower() for r in question.required),
        evidence_hit=all(gold in fetched_set for gold in question.gold_lines),
        pointer_ok=all(p is not None for p in pointers)
        and tuple(pointers) == gold_pointers,
        context_tokens=ws.tool_tokens,
        tool_calls=tool_calls,
        round_trips=round_trips,
        call_names=tuple(call.name for call in ws.calls),
        pointers=tuple(p for p in pointers if p is not None),
        cost_usd=est.cost_usd,
        latency_ms=est.latency_ms,
        latency_non_rt_ms=est.latency_non_rt_ms,
    )


def run_jit_all(ws: Workspace, questions: list[Question]) -> list[AgentRun]:
    return [run_jit(ws, question) for question in questions]


# ---------------------------------------------------------------------------
# Progressive disclosure levels and sweeps
# ---------------------------------------------------------------------------

SWEEP_SIZES = (5, 20, 100, 500)
LATENCY_SWEEP_RT_MS = (25.0, 100.0, 250.0, 450.0, 900.0, 1800.0)


def disclosure_levels(ws: Workspace) -> dict[str, float]:
    docs = len(ws.docs)
    l0 = sum(count_tokens(metadata_line(doc, "L0")) for doc in ws.docs)
    l1 = sum(count_tokens(metadata_line(doc, "L1")) for doc in ws.docs)
    l2 = ws.total_tokens
    return {
        "docs": docs,
        "L0": l0,
        "L1": l1,
        "L2": l2,
        "L0_avg": l0 / docs if docs else 0.0,
        "L1_avg": l1 / docs if docs else 0.0,
        "L2_avg": l2 / docs if docs else 0.0,
    }


def expansion_chain(ws: Workspace, subquery: str) -> dict[str, object]:
    """list_dir(L0) -> search(k=1) -> expand pointer, with measured tokens."""
    listing = list_dir(ws, prefix="logs/", level="L0")
    found = search(ws, subquery, k=1)
    hit = found.hits[0]
    read = expand_pointer(ws, hit.pointer)
    return {
        "listing": listing,
        "search": found,
        "hit": hit,
        "read": read,
        "tokens": listing.tokens + found.tokens + read.tokens,
        "payload_tokens": ws.by_path[hit.path].size_tokens,
    }


def _avg(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def sweep_corpus_size(size: int) -> dict[str, object]:
    ws, probes = build_sweep_workspace(size)
    context, stuff_runs = run_stuff(ws, probes)
    jit_runs = run_jit_all(ws, probes)
    count = len(probes)
    stuff_correct = sum(1 for run in stuff_runs if run.answer_ok)
    jit_correct = sum(1 for run in jit_runs if run.answer_ok)
    truncation_rate = sum(1 for run in stuff_runs if not run.evidence_hit) / count
    stuff_non_rt = _avg([run.latency_non_rt_ms for run in stuff_runs])
    jit_non_rt = _avg([run.latency_non_rt_ms for run in jit_runs])
    jit_calls = _avg([float(run.tool_calls) for run in jit_runs])
    jit_round_trips = _avg([float(run.round_trips) for run in jit_runs])
    stuff_latency = _avg([run.latency_ms for run in stuff_runs])
    jit_latency = _avg([run.latency_ms for run in jit_runs])
    breakeven = (
        (stuff_non_rt - jit_non_rt) / jit_calls if jit_calls > 0 else 0.0
    )
    return {
        "size": size,
        "probes": count,
        "corpus_tokens": ws.total_tokens,
        "budget": CONTEXT_BUDGET,
        "stuff_loaded_tokens": context.tokens,
        "stuff_correct": stuff_correct,
        "stuff_truncation_rate": truncation_rate,
        "jit_correct": jit_correct,
        "jit_tokens_avg": _avg([float(run.context_tokens) for run in jit_runs]),
        "jit_calls_avg": jit_calls,
        "jit_round_trips_avg": jit_round_trips,
        "stuff_cost_avg": _avg([run.cost_usd for run in stuff_runs]),
        "jit_cost_avg": _avg([run.cost_usd for run in jit_runs]),
        "stuff_latency_ms": stuff_latency,
        "jit_latency_ms": jit_latency,
        "faster": "STUFF" if stuff_latency <= jit_latency else "JIT",
        "rt_breakeven_ms": max(0.0, breakeven),
        "workspace": ws,
        "stuff_runs": stuff_runs,
        "jit_runs": jit_runs,
    }


def latency_sweep(
    stuff_runs: list[AgentRun],
    jit_runs: list[AgentRun],
    round_trips: tuple[float, ...] = LATENCY_SWEEP_RT_MS,
) -> list[dict[str, object]]:
    stuff_non_rt = _avg([run.latency_non_rt_ms for run in stuff_runs])
    jit_non_rt = _avg([run.latency_non_rt_ms for run in jit_runs])
    jit_rt = _avg([float(run.round_trips) for run in jit_runs])
    rows: list[dict[str, object]] = []
    for rt in round_trips:
        stuff_ms = 1.0 * rt + stuff_non_rt
        jit_ms = jit_rt * rt + jit_non_rt
        rows.append(
            {
                "rt_ms": rt,
                "stuff_ms": stuff_ms,
                "jit_ms": jit_ms,
                "winner": "STUFF" if stuff_ms <= jit_ms else "JIT",
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Lab run and report
# ---------------------------------------------------------------------------


def _indent(text: str, spaces: int = 6) -> None:
    pad = " " * spaces
    for line in text.splitlines():
        print(f"{pad}{line}")


def run_lab() -> dict[str, object]:
    base_ws = build_base_workspace()
    questions = build_questions()
    stuff_ctx, stuff_runs = run_stuff(base_ws, questions)
    jit_runs = run_jit_all(base_ws, questions)
    count = len(questions)

    stuff_correct = sum(1 for run in stuff_runs if run.answer_ok)
    jit_correct = sum(1 for run in jit_runs if run.answer_ok)
    jit_evidence = sum(1 for run in jit_runs if run.evidence_hit)
    jit_pointer = sum(1 for run in jit_runs if run.pointer_ok)
    truncated = sum(1 for run in stuff_runs if not run.evidence_hit)
    stuff_truncation_rate = truncated / count

    stuff_tokens_total = sum(run.context_tokens for run in stuff_runs)
    jit_tokens_total = sum(run.context_tokens for run in jit_runs)
    stuff_cost_total = sum(run.cost_usd for run in stuff_runs)
    jit_cost_total = sum(run.cost_usd for run in jit_runs)
    stuff_latency_avg = _avg([run.latency_ms for run in stuff_runs])
    jit_latency_avg = _avg([run.latency_ms for run in jit_runs])
    jit_calls_total = sum(run.tool_calls for run in jit_runs)
    jit_calls_avg = _avg([float(run.tool_calls) for run in jit_runs])
    jit_round_trips_avg = _avg([float(run.round_trips) for run in jit_runs])
    call_counts: Counter[str] = Counter()
    for run in jit_runs:
        call_counts.update(run.call_names)

    sweep_rows = [sweep_corpus_size(size) for size in SWEEP_SIZES]
    small_row = sweep_rows[0]
    levels_base = disclosure_levels(base_ws)
    levels_large = disclosure_levels(sweep_rows[-1]["workspace"])
    chain_ws = Workspace(build_anchor_docs())
    gateway_question = next(q for q in questions if q.name == "gateway-retry")
    chain = expansion_chain(chain_ws, gateway_question.subqueries[0])
    latency_rows = latency_sweep(stuff_runs, jit_runs)

    stuff_non_rt = _avg([run.latency_non_rt_ms for run in stuff_runs])
    jit_non_rt = _avg([run.latency_non_rt_ms for run in jit_runs])
    breakeven_rt = (stuff_non_rt - jit_non_rt) / jit_calls_avg

    show_ws = Workspace(build_anchor_docs())
    demo_listing = list_dir(show_ws, prefix="logs/", level="L0")
    demo_listing_l1 = list_dir(show_ws, prefix="config/", level="L1")
    demo_grep = grep(show_ws, "retry_budget_ms")
    demo_search = search(show_ws, gateway_question.subqueries[0], k=3)
    demo_hit = demo_search.hits[0]
    demo_read = expand_pointer(show_ws, demo_hit.pointer)
    demo_head = head(show_ws, demo_hit.path, n=3)

    print("=" * 78)
    print("TOPIC 37 - JUST-IN-TIME RETRIEVAL AND PROGRESSIVE DISCLOSURE LAB")
    print("=" * 78)
    print()

    # -- 1 ------------------------------------------------------------------
    print("1. Workspace and metadata")
    print(
        f"   documents: {len(base_ws.docs)}   corpus tokens: "
        f"{base_ws.total_tokens}   context budget: {CONTEXT_BUDGET}"
    )
    print("   path                              kind  tokens  updated     summary")
    for doc in base_ws.docs:
        print(
            f"   {doc.path:<33} {doc.kind:<5} {doc.size_tokens:>6}  "
            f"{doc.updated}  {doc.summary[:44]}"
        )
    print(
        "   every document carries path, kind, size_tokens, updated, and a "
        "one-line summary"
    )
    print()

    # -- 2 ------------------------------------------------------------------
    print("2. STUFF: one-shot context assembly (newest first, cut at budget)")
    print(
        f"   corpus tokens: {stuff_ctx.total_corpus_tokens}   budget: "
        f"{stuff_ctx.budget}   loaded: {stuff_ctx.tokens} "
        f"({100.0 * stuff_ctx.tokens / stuff_ctx.total_corpus_tokens:.1f}% of corpus)"
    )
    print(
        f"   documents fully loaded: {len(stuff_ctx.full_paths)}   "
        f"partially loaded: {len(stuff_ctx.partial_paths)}   "
        f"omitted: {len(stuff_ctx.omitted_paths)}"
    )
    print(
        "   partial: "
        + (", ".join(stuff_ctx.partial_paths) if stuff_ctx.partial_paths else "none")
    )
    print(
        "   omitted: "
        + (", ".join(stuff_ctx.omitted_paths) if stuff_ctx.omitted_paths else "none")
    )
    for run in stuff_runs:
        status = "OK  " if run.answer_ok else "MISS"
        evidence = "evidence" if run.evidence_hit else "TRUNCATED"
        print(
            f"   {run.name:<18} {status} {evidence:<9} ans={run.answer[:46]!r}"
        )
    print(
        f"   correct: {stuff_correct}/{count}   evidence present: "
        f"{count - truncated}/{count}   truncation rate: "
        f"{stuff_truncation_rate * 100:.1f}%"
    )
    print(
        f"   context tokens/query: {stuff_ctx.tokens}   tool calls: 0   "
        f"round trips: 1   cost/query: ${stuff_cost_total / count:.5f}   "
        f"latency/query: {stuff_latency_avg:.1f} ms"
    )
    print()

    # -- 3 ------------------------------------------------------------------
    print("3. JIT tools: filesystem exploration as the canonical pattern")
    print(
        "   policy per subquery: search -> pick top pointer -> read slice "
        "around it -> extract best line -> cite path:line"
    )
    print("   then one final answer turn; a multi-part question repeats per subquery")
    print()
    print("   a) list_dir(prefix='logs/', level='L0')  metadata only")
    _indent(demo_listing.text)
    print(f"      tokens={demo_listing.tokens}  payload_exposed=no")
    print()
    print("   b) list_dir(prefix='config/', level='L1')  metadata + summaries")
    _indent(demo_listing_l1.text)
    print(f"      tokens={demo_listing_l1.tokens}")
    print()
    print("   c) grep(pattern='retry_budget_ms')  file+line pointers, short excerpts")
    _indent(demo_grep.text)
    print(f"      tokens={demo_grep.tokens}  hits={len(demo_grep.hits)}")
    print()
    print("   d) search(query=gateway question, k=3)  top-k pointers + snippets")
    _indent(demo_search.text)
    print(f"      tokens={demo_search.tokens}")
    print()
    print("   e) expand_pointer(pointer) -> read_section bounded slice")
    _indent(demo_read.text)
    print(
        f"      tokens={demo_read.tokens}  payload_tokens={demo_read.payload_tokens}  "
        f"doc_tokens={demo_read.total_tokens}  truncated={demo_read.truncated}"
    )
    print()
    print("   f) head(path, n=3)  same pointer metadata, first three lines")
    _indent(demo_head.text)
    print(f"      tokens={demo_head.tokens}")
    print()

    # -- 4 ------------------------------------------------------------------
    print("4. Progressive disclosure levels: metadata -> summaries -> payload")
    header = (
        f"   {'level':<34} {'base 12 docs':>22} {'500-doc workspace':>24}"
    )
    print(header)
    for key, label in (
        ("L0", "L0 metadata (path,kind,size,date)"),
        ("L1", "L1 metadata + one-line summary"),
        ("L2", "L2 full payload (stuff target)"),
    ):
        b = levels_base
        g = levels_large
        print(
            f"   {label:<34} {int(b[key]):>7} tok ({b[key + '_avg']:>5.1f}/doc)"
            f"   {int(g[key]):>8} tok ({g[key + '_avg']:>6.1f}/doc)"
        )
    print(
        f"   L0 is {100.0 * levels_base['L0'] / levels_base['L2']:.1f}% of L2 "
        f"(base) and {100.0 * levels_large['L0'] / levels_large['L2']:.1f}% of L2 "
        f"(500 docs); L1 is {100.0 * levels_large['L1'] / levels_large['L2']:.1f}% "
        "of L2 (500 docs)"
    )
    print(
        f"   whole 500-doc metadata listing (L1, {int(levels_large['L1'])} tokens) "
        f"costs about {levels_large['L1'] / levels_base['L2']:.1f} base-corpus payloads"
    )
    print()
    print(
        "   pointer expansion for the gateway question "
        f"(subquery: {gateway_question.subqueries[0]!r})"
    )
    print(
        f"   list_dir(L0, prefix='logs/')={chain['listing'].tokens} tok  ->  "
        f"search(k=1)={chain['search'].tokens} tok  ->  "
        f"expand_pointer={chain['read'].tokens} tok  ->  total={chain['tokens']} tok"
    )
    print(
        f"   full file payload={chain['payload_tokens']} tok  ->  chain is "
        f"{chain['payload_tokens'] / chain['tokens']:.1f}x smaller than reading the file"
    )
    _indent(chain["search"].text)
    _indent(chain["read"].text)
    print()

    # -- 5 ------------------------------------------------------------------
    print("5. Per-question comparison (base workspace, budget 2400, round trip 450 ms)")
    print(
        "   name               kind   s_tok s_ok  s_cost   s_ms  j_tok calls rt "
        "j_ok  j_cost   j_ms"
    )
    for s_run, j_run in zip(stuff_runs, jit_runs):
        print(
            f"   {s_run.name:<18} {s_run.kind:<5} {s_run.context_tokens:>5} "
            f"{'OK' if s_run.answer_ok else 'MISS':<4} "
            f"${s_run.cost_usd:.5f} {s_run.latency_ms:>6.1f}  "
            f"{j_run.context_tokens:>5} {j_run.tool_calls:>5} {j_run.round_trips:>2} "
            f"{'OK' if j_run.answer_ok else 'MISS':<4} "
            f"${j_run.cost_usd:.5f} {j_run.latency_ms:>6.1f}"
        )
    print(
        f"   totals: STUFF tokens={stuff_tokens_total} cost=${stuff_cost_total:.5f} "
        f"correct={stuff_correct}/{count}"
    )
    print(
        f"           JIT   tokens={jit_tokens_total} cost=${jit_cost_total:.5f} "
        f"correct={jit_correct}/{count} evidence_hit={jit_evidence}/{count} "
        f"pointer_ok={jit_pointer}/{count}"
    )
    print(
        f"   JIT reads {100.0 * (1.0 - jit_tokens_total / stuff_tokens_total):.1f}% "
        f"fewer context tokens ({stuff_tokens_total / jit_tokens_total:.1f}x less) "
        f"and costs {stuff_cost_total / jit_cost_total:.1f}x less"
    )
    print()

    # -- 6 ------------------------------------------------------------------
    print("6. Tool calls and round trips")
    print(
        "   calls by tool: "
        + ", ".join(f"{name}={number}" for name, number in sorted(call_counts.items()))
        + f"   total={jit_calls_total}"
    )
    histogram: Counter[int] = Counter(run.tool_calls for run in jit_runs)
    print(
        "   questions by tool-call count: "
        + ", ".join(f"{calls} calls={number}" for calls, number in sorted(histogram.items()))
        + "   (single-part = 1 search + 1 read; multi-part = twice that)"
    )
    print(
        f"   JIT avg tool calls/query={jit_calls_avg:.2f}   avg round trips/query="
        f"{jit_round_trips_avg:.2f}   STUFF round trips/query=1   "
        f"JIT extra round trips={(jit_round_trips_avg - 1.0):.2f}"
    )
    print(
        f"   one gateway read returned {demo_read.tokens} output tokens "
        f"({demo_read.payload_tokens} payload + header) instead of the "
        f"{demo_read.total_tokens}-token file"
    )
    print()

    # -- 7 ------------------------------------------------------------------
    print("7. Cost and latency model")
    print(
        f"   base_prompt={BASE_PROMPT_TOKENS} tok  answer={ANSWER_TOKENS} tok  "
        f"input=${INPUT_COST_PER_1K:.3f}/1k tok  output=${OUTPUT_COST_PER_1K:.3f}/1k tok  "
        f"tool_call=${TOOL_CALL_COST:.4f}"
    )
    print(
        f"   round_trip={ROUND_TRIP_MS:.0f} ms  tool_exec={TOOL_EXEC_MS:.0f} ms  "
        f"prefill={PREFILL_MS_PER_TOKEN} ms/tok  decode={DECODE_MS_PER_TOKEN} ms/tok"
    )
    print(
        "   cost = (base_prompt + context_tokens)/1000 * input_rate + "
        "tool_calls * tool_call_cost + answer/1000 * output_rate"
    )
    print(
        "   latency = round_trips * round_trip_ms + input_tokens * prefill_ms + "
        "answer * decode_ms + tool_calls * tool_exec_ms"
    )
    print(
        f"   STUFF cost/correct=${stuff_cost_total / stuff_correct:.5f}   "
        f"JIT cost/correct=${jit_cost_total / jit_correct:.5f}   "
        f"ratio={(stuff_cost_total / stuff_correct) / (jit_cost_total / jit_correct):.2f}x"
    )
    print(
        f"   latency SLO {SLO_MS:.0f} ms: STUFF {stuff_latency_avg:.1f} ms -> "
        f"{'PASS' if stuff_latency_avg <= SLO_MS else 'FAIL'}   "
        f"JIT {jit_latency_avg:.1f} ms -> "
        f"{'PASS' if jit_latency_avg <= SLO_MS else 'FAIL'}"
    )
    print()

    # -- 8 ------------------------------------------------------------------
    print("8. Corpus size sweep (context budget 2400, round trip 450 ms)")
    print("   a) tokens and accuracy")
    print(
        "   docs probes corpus_tok loaded_tok stuff_ok trunc%  jit_ok jit_tok_avg "
        "jit_calls"
    )
    for row in sweep_rows:
        print(
            f"   {row['size']:>4} {row['probes']:>6} {row['corpus_tokens']:>10} "
            f"{row['stuff_loaded_tokens']:>10} "
            f"{row['stuff_correct']:>5}/{row['probes']:<3} "
            f"{row['stuff_truncation_rate'] * 100:>5.1f}% "
            f"{row['jit_correct']:>5}/{row['probes']:<3} "
            f"{row['jit_tokens_avg']:>10.1f} {row['jit_calls_avg']:>9.2f}"
        )
    print("   b) cost, latency, and the latency break-even round-trip time")
    print(
        "   docs stuff_cost jit_cost stuff_ms jit_ms winner rt_breakeven_ms"
    )
    for row in sweep_rows:
        print(
            f"   {row['size']:>4}   ${row['stuff_cost_avg']:.5f} ${row['jit_cost_avg']:.5f} "
            f"{row['stuff_latency_ms']:>7.1f} {row['jit_latency_ms']:>7.1f} "
            f"{row['faster']:>6} {row['rt_breakeven_ms']:>10.2f}"
        )
    print(
        f"   size 5 = small workspace (4 probes, {small_row['corpus_tokens']} corpus tokens, "
        f"fits budget); sizes 20/100/500 = 12 anchor docs + fillers (12 probes)"
    )
    print(
        "   at size 5 stuffing answers all probes with 1 round trip and lower latency; "
        "JIT reads fewer tokens but pays 3 round trips"
    )
    print()

    # -- 9 ------------------------------------------------------------------
    print("9. Round-trip latency sweep on the base workspace")
    print("   round_trip_ms  STUFF_ms  JIT_ms  faster")
    for row in latency_rows:
        print(
            f"   {row['rt_ms']:>13.0f} {row['stuff_ms']:>9.1f} "
            f"{row['jit_ms']:>7.1f}  {row['winner']}"
        )
    print(
        f"   break-even round trip = {breakeven_rt:.1f} ms: below it JIT's smaller "
        "prefill wins on latency, above it STUFF's single round trip wins"
    )
    print(
        f"   latency-critical path (SLO {SLO_MS:.0f} ms): STUFF passes at "
        f"{stuff_latency_avg:.1f} ms; JIT misses at {jit_latency_avg:.1f} ms even "
        f"though it reads {stuff_tokens_total / jit_tokens_total:.1f}x fewer tokens"
    )
    print()

    # -- 10 -----------------------------------------------------------------
    print("10. Decision rule")
    print("   STUFF when: corpus fits the budget (stable, small), or the path is")
    print("               latency-critical and one round trip matters more than tokens.")
    print("   JIT   when: corpus is large or grows, relevance is sparse (1-2 docs")
    print("               answer the question), or token cost dominates the SLO.")
    print("   HYBRID:    preload a small stable core; expose the long tail through")
    print("               list/search/grep/read tools so the model expands only what it needs.")
    print()

    # -- 11 -----------------------------------------------------------------
    print("11. Bridge to agentic RAG (topic 43)")
    print("   the search tool used above is retrieval as a callable tool; agentic RAG")
    print("   lets the model choose queries, inspect pointers, and expand on demand.")
    print("   JIT retrieval is the context policy; agentic RAG is the agent loop around it.")
    print()
    print("=" * 78)

    public_sweep = [
        {
            key: value
            for key, value in row.items()
            if key not in ("workspace", "stuff_runs", "jit_runs")
        }
        for row in sweep_rows
    ]
    return {
        "workspace": base_ws,
        "questions": questions,
        "stuff_context": stuff_ctx,
        "stuff_runs": stuff_runs,
        "jit_runs": jit_runs,
        "stuff_correct": stuff_correct,
        "jit_correct": jit_correct,
        "jit_evidence": jit_evidence,
        "jit_pointer": jit_pointer,
        "stuff_truncation_rate": stuff_truncation_rate,
        "stuff_tokens_total": stuff_tokens_total,
        "jit_tokens_total": jit_tokens_total,
        "stuff_cost_total": stuff_cost_total,
        "jit_cost_total": jit_cost_total,
        "stuff_latency_avg": stuff_latency_avg,
        "jit_latency_avg": jit_latency_avg,
        "jit_calls_total": jit_calls_total,
        "jit_calls_avg": jit_calls_avg,
        "jit_round_trips_avg": jit_round_trips_avg,
        "call_counts": dict(call_counts),
        "levels_base": levels_base,
        "levels_large": levels_large,
        "chain": chain,
        "sweep": public_sweep,
        "small_corpus": public_sweep[0],
        "latency_sweep": latency_rows,
        "breakeven_rt_ms": breakeven_rt,
        "demo": {
            "listing": demo_listing,
            "listing_l1": demo_listing_l1,
            "grep": demo_grep,
            "search": demo_search,
            "read": demo_read,
            "head": demo_head,
        },
    }


def main() -> None:
    run_lab()


if __name__ == "__main__":
    main()
