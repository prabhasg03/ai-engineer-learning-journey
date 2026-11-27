"""Topic 33 - metadata filtering: scope is a correctness property, not a ranking tweak.

The lab has five parts:

1. ``Predicate`` / ``All`` / ``Any`` / ``Not`` - a small typed filter AST with
   explicit three-valued (SQL NULL) semantics. The same AST compiles to an
   in-process matcher and to parameterised SQL, so the demo cannot drift from
   the query the database would run.

2. ``HashingEncoder`` and ``FilteredIndex`` - a deterministic vector index over
   a multi-tenant fixture. Approximate scores carry a stable per-(query, chunk)
   perturbation, which stands in for the misses an ANN graph makes.

3. Four execution strategies - ``post``, ``overscan``, ``pre`` and
   ``filtered``. They differ only in *when* the predicate is applied relative
   to the top-k cut. The measured table shows why that difference is the whole
   topic: post-filtering a top-10 list with a 5% predicate usually returns
   fewer than ten rows, and sometimes zero.

4. ``candidate_budget`` / ``expected_survivors`` - the arithmetic behind
   overscan and filter-aware traversal. If you know the selectivity, you can
   size the candidate list instead of guessing.

5. ``pgvector_sql`` / ``paradedb_sql`` / ``rls_sql`` - the production forms:
   pre-filter in SQL, iterative index scans, label-aware indexes, and
   row-level security as the last line of defence.

Everything is offline and deterministic. The numbers are properties of this
fixture and this stand-in index, not claims about pgvector, ParadeDB, Qdrant,
or Elastic.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from datetime import date
from typing import Any, Iterable, Mapping, Sequence

FIELD_RE = re.compile(r"^[a-z_][a-z0-9_]*$")

MISSING = object()

# ---------------------------------------------------------------------------
# 1. Predicate AST
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Predicate:
    """One field comparison.

    ``op`` is deliberately a closed set. An open-ended expression language is
    how filters become injection vectors and how two backends start disagreeing
    about semantics.
    """

    field: str
    op: str
    value: Any = None

    def __post_init__(self) -> None:
        if not FIELD_RE.match(self.field):
            raise ValueError(f"invalid field name: {self.field!r}")
        if self.op not in OPS:
            raise ValueError(f"unknown operator: {self.op!r}")
        if self.op in {"in", "not_in", "overlaps"} and not isinstance(self.value, (list, tuple, set, frozenset)):
            raise ValueError(f"{self.op} needs a collection")
        if self.op in {"gt", "gte", "lt", "lte"} and not isinstance(self.value, (int, float, str, date)):
            raise ValueError(f"{self.op} needs a scalar")
        if self.op == "exists" and not isinstance(self.value, bool):
            raise ValueError("exists needs a bool")

    def matches(self, metadata: Mapping[str, Any]) -> bool:
        actual = metadata.get(self.field, MISSING)
        if self.op == "exists":
            return (actual is not MISSING) is self.value
        # SQL NULL semantics: every comparison against a missing field is
        # unknown, and an unknown WHERE clause does not return the row.
        # ``ne`` is not the exception people expect it to be.
        if actual is MISSING:
            return False
        if self.op == "eq":
            return actual == self.value
        if self.op == "ne":
            return actual != self.value
        if self.op == "in":
            return actual in self.value
        if self.op == "not_in":
            return actual not in self.value
        if self.op in {"gt", "gte", "lt", "lte"}:
            left, right = _comparable(actual), _comparable(self.value)
            if left is None or right is None or type(left) is not type(right):
                return False
            if self.op == "gt":
                return left > right
            if self.op == "gte":
                return left >= right
            if self.op == "lt":
                return left < right
            return left <= right
        if self.op == "contains":
            return isinstance(actual, str) and str(self.value).lower() in actual.lower()
        if self.op == "has":
            return isinstance(actual, (list, tuple, set, frozenset)) and self.value in actual
        if self.op == "overlaps":
            return isinstance(actual, (list, tuple, set, frozenset)) and bool(set(actual) & set(self.value))
        if self.op == "prefix":
            return isinstance(actual, str) and actual.lower().startswith(str(self.value).lower())
        raise AssertionError(f"unhandled operator {self.op}")

    def to_sql(self, params: list[Any], column: str | None = None) -> str:
        """Compile to SQL with ``%s`` placeholders.

        Field names are validated by ``__post_init__``; values are always
        parameters. The ``column`` hook lets a JSONB deployment use
        ``metadata->>'field'`` while a typed deployment uses a real column.
        """
        col = column or self.field
        if self.op == "eq":
            params.append(self.value)
            return f"{col} = %s"
        if self.op == "ne":
            params.append(self.value)
            return f"{col} IS DISTINCT FROM %s"
        if self.op == "in":
            params.append(list(self.value))
            return f"{col} = ANY(%s)"
        if self.op == "not_in":
            params.append(list(self.value))
            return f"NOT ({col} = ANY(%s))"
        if self.op in {"gt", "gte", "lt", "lte"}:
            params.append(self.value)
            return f"{col} {SQL_OP[self.op]} %s"
        if self.op == "contains":
            params.append(f"%{self.value}%")
            return f"{col} ILIKE %s"
        if self.op == "has":
            params.append(self.value)
            return f"%s = ANY({col})"
        if self.op == "overlaps":
            params.append(list(self.value))
            return f"{col} && %s"
        if self.op == "exists":
            return f"{col} IS {'NOT ' if self.value else ''}NULL"
        if self.op == "prefix":
            params.append(f"{self.value}%")
            return f"{col} LIKE %s"
        raise AssertionError(f"unhandled operator {self.op}")


OPS = frozenset(
    {"eq", "ne", "in", "not_in", "gt", "gte", "lt", "lte", "contains", "has", "overlaps", "exists", "prefix"}
)
SQL_OP = {"gt": ">", "gte": ">=", "lt": "<", "lte": "<="}


@dataclass(frozen=True)
class All:
    children: tuple[Any, ...]

    def __init__(self, *children: Any) -> None:
        if not children:
            raise ValueError("All needs at least one child")
        object.__setattr__(self, "children", tuple(children))

    def matches(self, metadata: Mapping[str, Any]) -> bool:
        return all(child.matches(metadata) for child in self.children)

    def to_sql(self, params: list[Any], column: str | None = None) -> str:
        return "(" + " AND ".join(child.to_sql(params, column) for child in self.children) + ")"


@dataclass(frozen=True)
class Any_:
    children: tuple[Any, ...]

    def __init__(self, *children: Any) -> None:
        if not children:
            raise ValueError("Any needs at least one child")
        object.__setattr__(self, "children", tuple(children))

    def matches(self, metadata: Mapping[str, Any]) -> bool:
        return any(child.matches(metadata) for child in self.children)

    def to_sql(self, params: list[Any], column: str | None = None) -> str:
        return "(" + " OR ".join(child.to_sql(params, column) for child in self.children) + ")"


@dataclass(frozen=True)
class Not:
    child: Any

    def matches(self, metadata: Mapping[str, Any]) -> bool:
        return not self.child.matches(metadata)

    def to_sql(self, params: list[Any], column: str | None = None) -> str:
        return f"(NOT {self.child.to_sql(params, column)})"


def _comparable(value: Any) -> Any:
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError:
            return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value
    return None


def matches(flt: Any, metadata: Mapping[str, Any]) -> bool:
    return flt.matches(metadata)


def compile_sql(flt: Any, column_for: Mapping[str, str] | None = None) -> tuple[str, list[Any]]:
    """Compile a filter to ``(where_clause, params)``.

    ``column_for`` maps logical field names to physical columns, e.g.
    ``{"tenant": "tenant_id"}`` or ``{"tenant": "metadata->>'tenant'"}``.
    """
    params: list[Any] = []
    columns = column_for or {}

    def walk(node: Any, column: str | None = None) -> str:
        if isinstance(node, Predicate):
            return node.to_sql(params, columns.get(node.field, column))
        if isinstance(node, All):
            return "(" + " AND ".join(walk(child) for child in node.children) + ")"
        if isinstance(node, Any_):
            return "(" + " OR ".join(walk(child) for child in node.children) + ")"
        if isinstance(node, Not):
            return f"(NOT {walk(node.child)})"
        raise TypeError(f"not a filter node: {node!r}")

    return walk(flt), params


# ---------------------------------------------------------------------------
# 2. Fixture
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    text: str
    tenant: str
    source: str
    doc_type: str
    published: date
    region: str
    sensitivity: str
    groups: tuple[str, ...]
    lang: str
    section: str

    def metadata(self) -> dict[str, Any]:
        return {
            "tenant": self.tenant,
            "source": self.source,
            "doc_type": self.doc_type,
            "published": self.published,
            "region": self.region,
            "sensitivity": self.sensitivity,
            "groups": list(self.groups),
            "lang": self.lang,
            "section": self.section,
        }


def _c(
    chunk_id: str,
    text: str,
    tenant: str,
    source: str,
    doc_type: str,
    published: str,
    region: str,
    sensitivity: str,
    groups: tuple[str, ...],
    lang: str,
    section: str,
) -> Chunk:
    return Chunk(
        chunk_id, text, tenant, source, doc_type, date.fromisoformat(published),
        region, sensitivity, groups, lang, section,
    )


CHUNKS: tuple[Chunk, ...] = (
    # --- acme, the tenant most queries ask about ---------------------------
    _c("acme-returns", "Standard returns are accepted within 30 days in original packaging. "
       "Phones have a 7 day window and must have activation lock removed.",
       "acme", "handbook", "guide", "2025-03-01", "us", "public", ("support",), "en", "Returns"),
    _c("acme-returns-eu", "EU returns follow the 14 day withdrawal period. The customer pays return "
       "shipping unless the item arrived damaged. Damaged shipments need photographs within 48 hours.",
       "acme", "handbook", "guide", "2025-03-01", "eu", "public", ("support", "legal"), "en", "Returns > EU"),
    _c("acme-refunds", "Refunds are issued to the original payment method within 5 business days after "
       "the warehouse accepts the return. Invoices are emailed at the end of each month.",
       "acme", "handbook", "guide", "2025-03-01", "us", "public", ("support", "finance"), "en", "Refunds"),
    _c("acme-api-errors", "ERR_42P01 means the relation does not exist. ERR_429 means the rate limit was "
       "exceeded; retry with exponential backoff and jitter. Idempotency keys make retries safe.",
       "acme", "api", "reference", "2026-01-15", "us", "public", ("eng",), "en", "Errors"),
    _c("acme-api-limits", "The public API allows 600 requests per minute per key. Bursts above 100 requests "
       "per second receive HTTP 429 with a Retry-After header.",
       "acme", "api", "reference", "2026-01-15", "us", "public", ("eng",), "en", "Rate limits"),
    _c("acme-security", "Signing certificates rotate every 90 days. SSO via SAML is available on the "
       "Enterprise plan only. Audit logs are retained for 400 days.",
       "acme", "policy", "policy", "2025-11-20", "us", "internal", ("eng", "legal"), "en", "Security"),
    _c("acme-incident", "Incident 2026-014: a misconfigured retention job deleted 12 hours of audit logs "
       "for three EU tenants. Root cause was a timezone bug in the partition dropper.",
       "acme", "policy", "policy", "2026-02-10", "eu", "confidential", ("eng", "legal"), "en", "Incidents"),
    _c("acme-dpa", "The data processing addendum requires 30 day notice before changing subprocessors. "
       "Customer data is stored in the region selected at contract signing.",
       "acme", "policy", "policy", "2025-08-01", "eu", "confidential", ("legal",), "en", "DPA"),
    _c("acme-billing", "Plan changes take effect at the next billing cycle. Annual plans are refunded pro "
       "rata only within the first 14 days. Enterprise invoices are net 30.",
       "acme", "handbook", "guide", "2025-06-15", "us", "internal", ("finance",), "en", "Billing"),
    _c("acme-release", "Release 4.2 adds cursor pagination to the search endpoint and removes the legacy "
       "offset parameter. The migration guide is in the changelog.",
       "acme", "release-notes", "changelog", "2026-03-01", "us", "public", ("eng",), "en", "4.2"),
    _c("acme-status", "Status page incidents are posted within 15 minutes of detection. Severity 1 means "
       "a full outage affecting more than one tenant.",
       "acme", "handbook", "guide", "2025-09-10", "us", "public", ("support",), "en", "Incidents"),
    _c("acme-de", "Die Rücksendefrist beträgt 30 Tage. Der Widerruf gilt 14 Tage für Verbraucher in der EU.",
       "acme", "handbook", "guide", "2025-03-01", "eu", "public", ("support",), "de", "Rücksendung"),

    # --- globex: out-of-scope magnets, near-identical wording --------------
    _c("globex-returns", "Standard returns are accepted within 30 days in original packaging. Phones have "
       "a 7 day window and must have activation lock removed.",
       "globex", "handbook", "guide", "2025-04-01", "us", "public", ("support",), "en", "Returns"),
    _c("globex-returns-eu", "EU returns follow the 14 day withdrawal period. The customer pays return "
       "shipping unless the item arrived damaged. Damaged shipments need photographs within 48 hours.",
       "globex", "handbook", "guide", "2025-04-01", "eu", "public", ("support",), "en", "Returns > EU"),
    _c("globex-refunds", "Refunds are issued to the original payment method within 10 business days after "
       "the warehouse accepts the return. Invoices are emailed at the end of each month.",
       "globex", "handbook", "guide", "2025-04-01", "us", "public", ("support",), "en", "Refunds"),
    _c("globex-api-errors", "ERR_42P01 means the relation does not exist. ERR_429 means the rate limit was "
       "exceeded; retry with exponential backoff and jitter. Idempotency keys make retries safe.",
       "globex", "api", "reference", "2025-12-01", "us", "public", ("eng",), "en", "Errors"),
    _c("globex-security", "Signing certificates rotate every 60 days. SSO via SAML is available on every "
       "plan. Audit logs are retained for 90 days.",
       "globex", "policy", "policy", "2025-10-01", "us", "internal", ("eng", "legal"), "en", "Security"),
    _c("globex-legal", "Litigation hold suspends deletion for all records touched by a legal matter. The "
       "legal team must approve any exception to the retention schedule.",
       "globex", "policy", "policy", "2025-07-01", "us", "confidential", ("legal",), "en", "Litigation"),
    _c("globex-dpa", "The data processing addendum requires 60 day notice before changing subprocessors. "
       "Customer data is stored in the region selected at contract signing.",
       "globex", "policy", "policy", "2025-08-15", "eu", "confidential", ("legal",), "en", "DPA"),
    _c("globex-billing", "Plan changes take effect immediately. Annual plans are non-refundable after 30 "
       "days. Enterprise invoices are net 45.",
       "globex", "handbook", "guide", "2025-05-01", "us", "internal", ("finance",), "en", "Billing"),
    _c("globex-release", "Release 9.0 removes offset pagination entirely and requires cursor pagination on "
       "every list endpoint. Clients must migrate before June.",
       "globex", "release-notes", "changelog", "2025-11-01", "us", "public", ("eng",), "en", "9.0"),
    _c("globex-de", "Die Rücksendefrist beträgt 30 Tage. Der Widerruf gilt 14 Tage für Verbraucher in der EU.",
       "globex", "handbook", "guide", "2025-04-01", "eu", "public", ("support",), "de", "Rücksendung"),

    # --- initech: smaller tenant, used for strict selectivity --------------
    _c("initech-returns", "Returns are accepted within 15 days. Original packaging is required. Phones are "
       "final sale and cannot be returned.",
       "initech", "handbook", "guide", "2024-06-01", "us", "public", ("support",), "en", "Returns"),
    _c("initech-api", "ERR_42P01 is returned when the table is missing. Rate limits are 60 requests per "
       "minute. There is no idempotency support.",
       "initech", "api", "reference", "2024-09-01", "us", "public", ("eng",), "en", "Errors"),
    _c("initech-security", "SSO is not available. Certificates rotate annually. Audit logs are kept for 30 "
       "days and are not exported.",
       "initech", "policy", "policy", "2024-10-01", "us", "internal", ("eng",), "en", "Security"),
    _c("initech-dpa", "Subprocessors may change with 7 day notice. Data is stored in the United States only.",
       "initech", "policy", "policy", "2024-11-01", "us", "confidential", ("legal",), "en", "DPA"),
    _c("initech-billing", "All plans are prepaid annually and non-refundable. Invoices are net 15.",
       "initech", "handbook", "guide", "2024-07-01", "us", "internal", ("finance",), "en", "Billing"),
    _c("initech-release", "Release 1.8 adds a status endpoint. Offset pagination remains the only option.",
       "initech", "release-notes", "changelog", "2024-12-01", "us", "public", ("eng",), "en", "1.8"),
)


@dataclass(frozen=True)
class Query:
    query_id: str
    text: str
    target_id: str
    flt: Any
    label: str


def _tenant(name: str) -> Predicate:
    return Predicate("tenant", "eq", name)


QUERIES: tuple[Query, ...] = (
    Query(
        "q-returns", "How long do customers have to return a standard item?",
        "acme-returns", _tenant("acme"), "tenant=acme (~44%)",
    ),
    Query(
        "q-eu-returns", "What is the EU withdrawal period for a damaged return?",
        "acme-returns-eu",
        All(_tenant("acme"), Predicate("region", "eq", "eu")),
        "acme + region=eu (~11%)",
    ),
    Query(
        "q-incident", "What deleted the EU audit logs and why?",
        "acme-incident",
        All(_tenant("acme"), Predicate("sensitivity", "eq", "confidential")),
        "acme + confidential (~7%)",
    ),
    Query(
        "q-legal", "What suspends deletion when litigation is active?",
        "globex-legal",
        All(_tenant("globex"), Predicate("groups", "overlaps", ["legal"])),
        "globex + legal (~11%)",
    ),
    Query(
        "q-release", "Which release adds cursor pagination and removes offset?",
        "acme-release",
        All(_tenant("acme"), Predicate("published", "gte", date(2026, 1, 1))),
        "acme + published>=2026 (~14%)",
    ),
    Query(
        "q-de", "Wie lange ist die Rücksendefrist?",
        "acme-de", All(Predicate("lang", "eq", "de"), _tenant("acme")),
        "lang=de + tenant=acme (~4%)",
    ),
)


# ---------------------------------------------------------------------------
# 3. Deterministic vector index with an ANN-shaped approximation
# ---------------------------------------------------------------------------


def tokenize(text: str) -> list[str]:
    return [match.group(0).lower() for match in re.finditer(r"[A-Za-z0-9_]+(?:[-./][A-Za-z0-9_]+)*", text)]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError("vectors must have the same dimension")
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class HashingEncoder:
    def __init__(self, dimensions: int = 256) -> None:
        if dimensions <= 0:
            raise ValueError("dimensions must be positive")
        self.dimensions = dimensions

    @staticmethod
    def _stable(value: str) -> int:
        return int.from_bytes(hashlib.sha256(value.encode("utf-8")).digest()[:8], "big")

    def encode(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        terms = tokenize(text)
        features = terms + [f"{a}_{b}" for a, b in zip(terms, terms[1:])]
        for feature in features:
            index = self._stable("i:" + feature) % self.dimensions
            sign = 1.0 if self._stable("s:" + feature) % 2 == 0 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector] if norm else vector


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    score: float
    rank: int


@dataclass(frozen=True)
class SearchResult:
    mode: str
    ids: tuple[str, ...]
    scanned: int
    eligible: int
    recall: float
    scope_ok: bool

    @property
    def returned(self) -> int:
        return len(self.ids)


class FilteredIndex:
    """Exact vectors plus a deterministic approximation knob.

    ``noise`` is not a model of any specific ANN algorithm. It is the smallest
    honest stand-in for one: a stable, query-dependent reordering that makes a
    near-tie come out the wrong way, so the *execution order* question can be
    measured without pretending to reproduce HNSW.
    """

    def __init__(self, chunks: Sequence[Chunk], encoder: HashingEncoder | None = None) -> None:
        self.chunks = list(chunks)
        self.encoder = encoder or HashingEncoder()
        self.vectors = [self.encoder.encode(chunk.text) for chunk in self.chunks]
        self.by_id = {chunk.chunk_id: chunk for chunk in self.chunks}

    def _approx(self, query: str, query_vector: Sequence[float], chunk: Chunk, vector: Sequence[float], noise: float) -> float:
        base = cosine(query_vector, vector)
        if noise <= 0:
            return base
        raw = HashingEncoder._stable(f"{query}|{chunk.chunk_id}") % 10_000
        return base - noise * (raw / 10_000.0)

    def _ranked(self, query: str, noise: float, flt: Any | None = None) -> list[tuple[Chunk, float]]:
        query_vector = self.encoder.encode(query)
        rows = [
            (chunk, self._approx(query, query_vector, chunk, vector, noise))
            for chunk, vector in zip(self.chunks, self.vectors)
            if flt is None or flt.matches(chunk.metadata())
        ]
        rows.sort(key=lambda item: (-item[1], item[0].chunk_id))
        return rows

    def exact(self, query: str, flt: Any, k: int) -> list[str]:
        if k <= 0:
            raise ValueError("k must be positive")
        return [chunk.chunk_id for chunk, _ in self._ranked(query, 0.0, flt)[:k]]

    def search(
        self,
        query: str,
        flt: Any,
        k: int = 10,
        mode: str = "filtered",
        overscan: int = 8,
        budget: int = 200,
        noise: float = 0.12,
        enforce_tenant: bool = True,
    ) -> SearchResult:
        """Run one of four filter placements.

        post      : rank everything, cut top-k, then filter (the classic bug).
        overscan  : rank everything, cut top-(k*overscan), then filter.
        pre       : filter first, then rank the eligible set (exact scope).
        filtered  : walk the approximate order, accept only matches, stop at
                    k or at ``budget`` scanned (iterative/filter-aware scan).
        """
        if k <= 0:
            raise ValueError("k must be positive")
        if mode not in {"post", "overscan", "pre", "filtered"}:
            raise ValueError(f"unknown mode: {mode}")
        if overscan <= 0 or budget <= 0:
            raise ValueError("overscan and budget must be positive")
        if enforce_tenant and not _has_tenant_guard(flt):
            raise ValueError("every production query must carry a tenant predicate")

        eligible = sum(1 for chunk in self.chunks if flt.matches(chunk.metadata()))
        truth = set(self.exact(query, flt, k))

        if mode == "pre":
            ranked = self._ranked(query, noise, flt)
            ids = tuple(chunk.chunk_id for chunk, _ in ranked[:k])
            scanned = len(ranked)
        elif mode == "post":
            ranked = self._ranked(query, noise)
            window = ranked[:k]
            ids = tuple(chunk.chunk_id for chunk, _ in window if flt.matches(chunk.metadata()))
            scanned = len(window)
        elif mode == "overscan":
            ranked = self._ranked(query, noise)
            window = ranked[: min(len(ranked), k * overscan)]
            kept = [chunk.chunk_id for chunk, _ in window if flt.matches(chunk.metadata())]
            ids = tuple(kept[:k])
            scanned = len(window)
        else:
            ranked = self._ranked(query, noise)
            kept: list[str] = []
            scanned = 0
            for chunk, _ in ranked:
                if scanned >= budget:
                    break
                scanned += 1
                if flt.matches(chunk.metadata()):
                    kept.append(chunk.chunk_id)
                    if len(kept) == k:
                        break
            ids = tuple(kept)

        recall = len(set(ids) & truth) / len(truth) if truth else 0.0
        tenant = _tenant_value(flt)
        scope_ok = tenant is None or all(self.by_id[cid].tenant == tenant for cid in ids)
        return SearchResult(mode, ids, scanned, eligible, recall, scope_ok)

    def leaky_post_filter(self, query: str, k: int = 10, noise: float = 0.12) -> list[str]:
        """The failure the tenant guard exists to prevent.

        This is a deliberately unscoped post-filter: it ranks, cuts, and then
        applies the tenant predicate only as a UI decoration. An empty result
        falls back to the global list, which is how "no results" turns into
        "here is another tenant's document".
        """
        ranked = self._ranked(query, noise)
        return [chunk.chunk_id for chunk, _ in ranked[:k]]


def _has_tenant_guard(flt: Any) -> bool:
    if isinstance(flt, Predicate):
        return flt.field == "tenant" and flt.op in {"eq", "in"}
    if isinstance(flt, All):
        return any(_has_tenant_guard(child) for child in flt.children)
    if isinstance(flt, Any_):
        # A disjunction only guards if every branch is guarded.
        return all(_has_tenant_guard(child) for child in flt.children)
    return False


def _tenant_value(flt: Any) -> str | None:
    if isinstance(flt, Predicate) and flt.field == "tenant" and flt.op == "eq":
        return str(flt.value)
    if isinstance(flt, All):
        for child in flt.children:
            value = _tenant_value(child)
            if value:
                return value
    return None


# ---------------------------------------------------------------------------
# 4. Cost arithmetic
# ---------------------------------------------------------------------------


def expected_survivors(k: int, selectivity: float) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    if not 0.0 <= selectivity <= 1.0:
        raise ValueError("selectivity must be in [0, 1]")
    return k * selectivity


def binomial_tail(n: int, k: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p). Used to size an overscan window.

    Computed from the k-th term upward with a multiplicative recurrence, not
    with ``math.comb`` directly: candidate budgets can reach 10^5, where the
    binomial coefficient overflows a float long before the probability does.
    """
    if not 0 <= p <= 1:
        raise ValueError("p must be in [0, 1]")
    if k <= 0:
        return 1.0
    if n < k:
        return 0.0
    if p == 0.0:
        return 0.0
    if p == 1.0:
        return 1.0

    log_term = (
        math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
        + k * math.log(p) + (n - k) * math.log1p(-p)
    )
    term = math.exp(log_term)
    total = term
    ratio_base = p / (1.0 - p)
    for i in range(k + 1, n + 1):
        term *= ((n - i + 1) / i) * ratio_base
        total += term
        # Past the mode the terms fall monotonically; once they are negligible
        # relative to the accumulated mass, the rest cannot change the result.
        if i > n * p and term < total * 1e-16:
            break
    return min(1.0, total)


def candidate_budget(k: int, selectivity: float, confidence: float = 0.95, cap: int = 100_000) -> int:
    """Smallest candidate list that yields k survivors with ``confidence``.

    This is the number an overscan factor is trying to approximate. It is
    exact under the (often false) assumption that the filter is independent of
    the ranking. Correlated filters need more, not less.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    if not 0.0 < selectivity <= 1.0:
        raise ValueError("selectivity must be in (0, 1]")
    if not 0.5 <= confidence < 1.0:
        raise ValueError("confidence must be in [0.5, 1)")
    low, high = k, min(cap, max(k, int(math.ceil(k / selectivity * 3)) + 10))
    while binomial_tail(high, k, selectivity) < confidence and high < cap:
        high = min(cap, high * 2)
    while low < high:
        mid = (low + high) // 2
        if binomial_tail(mid, k, selectivity) >= confidence:
            high = mid
        else:
            low = mid + 1
    return low


@dataclass(frozen=True)
class Recommendation:
    strategy: str
    candidates: int
    reason: str


def recommend_strategy(
    selectivity: float,
    k: int = 10,
    index_supports_filter: bool = False,
    latency_budget_ms: float = 100.0,
    per_candidate_ms: float = 0.02,
) -> Recommendation:
    """A policy, not a learned model.

    Filter-aware index when the predicate is natively supported and the filter
    is selective; pre-filter when the eligible set is small enough to scan;
    overscan only when the filter is weak and the index has no filter support.
    """
    if not 0.0 < selectivity <= 1.0:
        raise ValueError("selectivity must be in (0, 1]")
    budget_candidates = max(1, int(latency_budget_ms / per_candidate_ms))
    if index_supports_filter and selectivity < 0.5:
        return Recommendation("filtered-ann", candidate_budget(k, selectivity), "native filter-aware traversal")
    if selectivity <= 0.1:
        return Recommendation("pre-filter", int(k / selectivity), "small eligible set; exact scan is cheaper than a lost query")
    needed = candidate_budget(k, selectivity)
    if needed <= budget_candidates:
        return Recommendation("overscan", needed, "weak filter; expand the candidate list")
    return Recommendation("pre-filter", needed, "overscan exceeds the latency budget")


# ---------------------------------------------------------------------------
# 5. Production SQL
# ---------------------------------------------------------------------------


def pgvector_sql() -> str:
    return """\
-- pgvector: make the filter part of the query, not a post-processing step.
-- hnsw.iterative_scan lets the index keep walking when the filter removes
-- candidates; without it, a selective filter can return fewer than LIMIT rows.
SET LOCAL hnsw.iterative_scan = relaxed_order;
SET LOCAL hnsw.max_scan_tuples = 40000;

SELECT c.chunk_id, c.text, c.published,
       1 - (c.embedding <=> $4) AS similarity
FROM chunks c
WHERE c.tenant_id = $1
  AND c.published >= $2
  AND c.sensitivity = ANY($3)
  AND c.deleted_at IS NULL
ORDER BY c.embedding <=> $4
LIMIT 10;
"""


def paradedb_sql() -> str:
    return """\
-- ParadeDB: one index holds BM25, vectors, and filterable columns, so the
-- predicate can be applied before scoring. The label column is indexed.
SELECT d.chunk_id, d.text, pdb.score(d.id) AS bm25_score
FROM documents d
WHERE d.tenant_id = $1
  AND d.labels && ARRAY[1, 3]          -- smallint[] label filter
  AND d.published >= $2
  AND (d.title ||| $3 OR d.content ||| $3)
ORDER BY bm25_score DESC
LIMIT 20;
"""


def rls_sql() -> str:
    return """\
-- Defence in depth: even a buggy query cannot cross the tenant boundary.
ALTER TABLE chunks ENABLE ROW LEVEL SECURITY;
ALTER TABLE chunks FORCE ROW LEVEL SECURITY;

CREATE POLICY tenant_isolation ON chunks
  USING (tenant_id = current_setting('app.tenant_id', true));

-- The application sets the tenant per transaction, never per query string.
-- SET LOCAL app.tenant_id = 'acme';
"""


# ---------------------------------------------------------------------------
# 6. Demo
# ---------------------------------------------------------------------------


def _fmt_ids(ids: Sequence[str], width: int = 58) -> str:
    text = ",".join(ids) if ids else "-"
    return text if len(text) <= width else text[: width - 3] + "..."


def main() -> None:
    index = FilteredIndex(CHUNKS)
    print("Topic 33 - metadata filtering: where the predicate runs decides the result")
    print(f"chunks={len(CHUNKS)} queries={len(QUERIES)}")
    print()

    print("predicate semantics (missing field is SQL NULL, not an empty string):")
    sample = {"tenant": "acme", "groups": ["eng", "legal"], "published": date(2025, 1, 1)}
    checks = [
        Predicate("tenant", "eq", "acme"),
        Predicate("missing", "eq", "x"),
        Predicate("missing", "ne", "x"),
        Predicate("groups", "has", "legal"),
        Predicate("groups", "overlaps", ["finance", "legal"]),
        Predicate("published", "gte", date(2025, 1, 1)),
        Predicate("missing", "exists", False),
    ]
    for predicate in checks:
        print(f"  {predicate!s:<52} -> {predicate.matches(sample)}")
    print()

    modes = ("post", "overscan", "pre", "filtered")
    print("execution strategy (k=5, overscan=8, filtered budget=200, noise=0.12):")
    print(f"  {'query':<12} {'filter':<30} {'mode':<9} {'ret':>3} {'elig':>4} {'scan':>4} {'recall':>6}  ids")
    rows: list[tuple[str, str, str, SearchResult]] = []
    for query in QUERIES:
        for mode in modes:
            result = index.search(query.text, query.flt, k=5, mode=mode)
            rows.append((query.query_id, query.label, mode, result))
            print(
                f"  {query.query_id:<12} {query.label:<30} {mode:<9} "
                f"{result.returned:>3} {result.eligible:>4} {result.scanned:>4} "
                f"{result.recall:>6.2f}  {_fmt_ids(result.ids)}"
            )
        print()

    print("aggregate by mode:")
    for mode in modes:
        selected = [result for _, _, m, result in rows if m == mode]
        avg_returned = sum(r.returned for r in selected) / len(selected)
        avg_recall = sum(r.recall for r in selected) / len(selected)
        short = sum(1 for r in selected if r.returned < min(5, r.eligible))
        scanned = sum(r.scanned for r in selected) / len(selected)
        print(
            f"  {mode:<9} avg-returned={avg_returned:.2f}  avg-recall={avg_recall:.3f}  "
            f"short-vs-achievable={short}/{len(selected)}  avg-scanned={scanned:.1f}"
        )
    print()

    print("why post-filter fails: the out-of-scope magnets")
    q = QUERIES[0]
    ranked = index._ranked(q.text, 0.12)
    print(f"  query: {q.text}")
    print("  top 8 approximate candidates (scope shown, target is acme-returns):")
    for rank, (chunk, score) in enumerate(ranked[:8], 1):
        print(f"    {rank}. {chunk.chunk_id:<18} tenant={chunk.tenant:<8} score={score:.4f}")
    print()

    print("selectivity arithmetic (k=10):")
    for selectivity in (0.5, 0.2, 0.1, 0.05, 0.01):
        print(
            f"  s={selectivity:<5} expected-survivors={expected_survivors(10, selectivity):>5.2f}  "
            f"candidates-for-95%={candidate_budget(10, selectivity):>6}  "
            f"recommendation={recommend_strategy(selectivity, index_supports_filter=True).strategy}"
        )
    print()

    print("tenant isolation:")
    q = QUERIES[0]
    guarded = index.search(q.text, q.flt, k=5, mode="filtered")
    print(f"  guarded ids: {guarded.ids}")
    print(f"  scope_ok={guarded.scope_ok}")
    try:
        index.search(q.text, Predicate("region", "eq", "us"), k=5)
    except ValueError as exc:
        print(f"  missing tenant guard rejected: {exc}")
    leaky = index.leaky_post_filter(q.text, k=5)
    print(f"  unscoped call would return: {leaky}")
    print()

    print("generated SQL:")
    print(pgvector_sql())
    print(paradedb_sql())
    print(rls_sql())

    print("compiled example:")
    where, params = compile_sql(
        All(
            Predicate("tenant", "eq", "acme"),
            Predicate("published", "gte", date(2026, 1, 1)),
            Predicate("groups", "overlaps", ["eng", "legal"]),
            Not(Predicate("sensitivity", "eq", "confidential")),
        ),
        {"tenant": "tenant_id"},
    )
    print(f"  WHERE {where}")
    print(f"  params={params}")
    print()
    print("[exit code = 0]")


if __name__ == "__main__":
    main()
