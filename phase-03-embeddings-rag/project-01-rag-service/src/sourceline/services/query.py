"""Query orchestration: validate -> embed -> retrieve -> dedupe/order/budget ->
generate -> validate -> respond/abstain.

The pipeline is deliberately linear and synchronous; the FastAPI route runs it in the
threadpool. Every stage records its own timing, and every refusal is a typed abstention
rather than an exception.

Reference: ``docs/retrieval-and-answering.md``, ``docs/api-contract.md`` §4.
"""

from __future__ import annotations

import hashlib
import logging
import re
import time
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from psycopg.types.json import Jsonb

from sourceline.config import Settings, load_config
from sourceline.domain.abstention import (
    ABSTENTION_ANSWER,
    INVALID_MODEL_OUTPUT,
    NO_BLOCK_FITS_BUDGET,
    NO_CANDIDATES,
    TOP_SCORE_BELOW_FLOOR,
    UNGROUND_ANSWER,
)
from sourceline.domain.citations import validate_citations
from sourceline.domain.prompt import (
    assemble_user_message,
    block_header,
    build_system_prompt,
    pack_evidence,
    prompt_budget,
    sanitise_evidence,
)
from sourceline.domain.tokens import TokenBudget, count_tokens
from sourceline.domain.validation import parse_model_output
from sourceline.errors import (
    IndexNotReadyError,
    IndexProfileMismatchError,
    UpstreamUnavailableError,
    ValidationError,
)
from sourceline.persistence import sql
from sourceline.persistence.pool import pooled_connection
from sourceline.persistence.repositories import (
    ChunkRepository,
    DocumentRepository,
    IndexStateRepository,
    QueryLogRepository,
)
from sourceline.providers import build_chat_provider, build_embedding_provider
from sourceline.providers.local import (
    expand_query_for_embedding,
    is_summary_question,
    synthesise_extractive_answer,
)
from sourceline.resilience import (
    CircuitBreaker,
    RetryExhaustedError,
    RetryPolicy,
    retry,
)

LOGGER = logging.getLogger(__name__)

_NORMALIZE_RE = re.compile(r"\s+")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_ALLOWED_FILTERS = {"phase", "topic", "doc_type", "path_prefix"}
_ALLOWED_DOC_TYPES = {"notes", "meta", "readme", "other"}
_PATH_PREFIX_MAX = 200
_EXCERPT_CHARS = 240
_CLOSEST_SOURCES = 3


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    heading_path: str
    start_line: int
    end_line: int
    content: str
    content_hash: str
    token_count: int
    score: float


@dataclass
class AssemblyDebug:
    retrieved: list[dict[str, Any]] = field(default_factory=list)
    deduplicated: list[str] = field(default_factory=list)
    dropped: list[dict[str, Any]] = field(default_factory=list)
    order: list[str] = field(default_factory=list)
    prompted: list[str] = field(default_factory=list)
    used_tokens: int = 0
    budget_tokens: int = 0


@dataclass
class QueryResult:
    answer: str
    abstained: bool
    grounded: bool
    degraded: dict[str, Any] | None
    request_id: str = ""
    abstention_reason: str | None = None
    citations: list[dict[str, Any]] = field(default_factory=list)
    closest_sources: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    timings_ms: dict[str, int] = field(default_factory=dict)
    index: dict[str, Any] = field(default_factory=dict)
    model: dict[str, str] = field(default_factory=dict)
    debug: AssemblyDebug | None = None


class QueryService:
    """One query request: retrieval, grounding, refusal, and logging."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        pool: Any = None,
    ) -> None:
        self.settings = settings or load_config()
        self._pool = pool
        self._embed_breaker = CircuitBreaker(
            failure_threshold=self.settings.CIRCUIT_FAILURE_THRESHOLD,
            open_seconds=self.settings.CIRCUIT_OPEN_SECONDS,
        )
        self._chat_breaker = CircuitBreaker(
            failure_threshold=self.settings.CIRCUIT_FAILURE_THRESHOLD,
            open_seconds=self.settings.CIRCUIT_OPEN_SECONDS,
        )

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------
    def ask(
        self,
        *,
        question: str,
        filters: Mapping[str, Any] | None = None,
        request_id: str | None = None,
        top_k: int | None = None,
        debug: bool = False,
    ) -> QueryResult:
        started = time.monotonic()
        request_id = request_id or _new_request_id(question)
        timings: dict[str, int] = {}

        def mark(name: str, since: float) -> float:
            now = time.monotonic()
            timings[name] = int((now - since) * 1000)
            return now

        question, resolved_filters = self._validate(question, filters)
        cursor = mark("validate", started)
        summary_intent = is_summary_question(question)

        profile_key, index_info = self._resolve_profile()
        cursor = mark("index", cursor)

        vector, degraded = self._embed_query_or_lexical(
            question,
            expand_query_for_embedding(question) if summary_intent else None,
        )
        cursor = mark("embed", cursor)

        retrieved = self._retrieve(
            vector,
            question,
            profile_key,
            resolved_filters,
            degraded,
        )
        cursor = mark("retrieve", cursor)

        # Score floor: the retrieval already returns the best candidates; apply the
        # calibrated floor before dedupe so a low-quality candidate never reaches the
        # prompt. Lexical scores live on a different scale and use their own floor.
        floor = (
            self.settings.effective_lexical_score_floor
            if degraded and degraded.get("mode") == "lexical"
            else self.settings.effective_score_floor
        )
        above_floor: list[RetrievedChunk] = []
        dropped: list[dict[str, Any]] = []
        for chunk in retrieved:
            if chunk.score < floor:
                dropped.append(
                    {
                        "chunk_id": chunk.chunk_id,
                        "reason": "score_floor",
                        "score": round(chunk.score, 6),
                    }
                )
                continue
            above_floor.append(chunk)

        if not retrieved:
            return self._finish(
                request_id=request_id,
                question=question,
                result=self._abstain_result(
                    reason=NO_CANDIDATES,
                    timings=timings,
                    profile_key=profile_key,
                    index_info=index_info,
                    request_id=request_id,
                    degraded=degraded,
                    debug=AssemblyDebug(),
                    started=started,
                ),
                profile_key=profile_key,
                filters=resolved_filters,
                retrieved=[],
                prompted=[],
                cited=[],
                top_score=None,
            )
        # A lexical embedder can miss a synonym ("company" vs "experience"). Retry
        # once with the thesaurus terms when the first pass is empty or only barely
        # clears the floor (e.g. one weak unrelated chunk above it), and merge in
        # whatever the expanded pass finds above the floor.
        weak_first_pass = not above_floor or (
            max(chunk.score for chunk in above_floor) < floor * 1.5
        )
        if weak_first_pass:
            rescued = self._retrieve_with_expanded_query(
                question, profile_key, resolved_filters, degraded
            )
            if rescued:
                merged: dict[str, RetrievedChunk] = {
                    chunk.chunk_id: chunk for chunk in above_floor
                }
                for chunk in rescued:
                    current = merged.get(chunk.chunk_id)
                    if current is None or chunk.score > current.score:
                        merged[chunk.chunk_id] = chunk
                above_floor = sorted(
                    merged.values(), key=lambda c: (-c.score, c.chunk_id)
                )
                rescued_ids = {chunk.chunk_id for chunk in above_floor}
                dropped = [
                    item for item in dropped if item.get("chunk_id") not in rescued_ids
                ]
                by_id = {chunk.chunk_id: chunk for chunk in retrieved}
                for chunk in rescued:
                    current = by_id.get(chunk.chunk_id)
                    if current is None or chunk.score > current.score:
                        by_id[chunk.chunk_id] = chunk
                retrieved = sorted(by_id.values(), key=lambda c: (-c.score, c.chunk_id))
        # A scoped overview wants the document's opening sections; similarity alone
        # can rank them below the floor because a title/contact block shares no terms
        # with "summarize". These chunks are evidence, not score-floor candidates.
        opening: list[RetrievedChunk] = []
        if summary_intent and resolved_filters.get("path_prefix"):
            opening = self._opening_chunks(profile_key, resolved_filters, limit=3)
            if not above_floor and opening:
                above_floor = list(opening)
        if not above_floor:
            closest = self._closest_sources(retrieved)
            debug = AssemblyDebug(
                retrieved=_debug_rows(retrieved),
                dropped=dropped,
            )
            return self._finish(
                request_id=request_id,
                question=question,
                result=self._abstain_result(
                    reason=TOP_SCORE_BELOW_FLOOR,
                    timings=timings,
                    profile_key=profile_key,
                    index_info=index_info,
                    request_id=request_id,
                    degraded=degraded,
                    debug=debug,
                    closest_sources=closest,
                    started=started,
                ),
                profile_key=profile_key,
                filters=resolved_filters,
                retrieved=_debug_rows(retrieved),
                prompted=[],
                cited=[],
                top_score=retrieved[0].score if retrieved else None,
            )

        # Dedupe identical text (same content hash) and keep the highest-scoring copy.
        deduped, dedupe_dropped = self._dedupe(above_floor)
        dropped.extend(dedupe_dropped)

        # Deterministic order: score desc, then chunk id. Cap to top_k.
        limit = top_k or self.settings.TOP_K
        limit = max(1, min(limit, self.settings.TOP_K))
        ranked = sorted(deduped, key=lambda c: (-c.score, c.chunk_id))
        for extra in ranked[limit:]:
            dropped.append(
                {
                    "chunk_id": extra.chunk_id,
                    "reason": "top_k",
                    "score": round(extra.score, 6),
                }
            )
        selected = ranked[:limit]
        if opening:
            opening_ids = {chunk.chunk_id for chunk in opening}
            selected = opening + [
                chunk for chunk in ranked if chunk.chunk_id not in opening_ids
            ]
            selected = selected[:limit]
        cursor = mark("rank", cursor)

        if not selected:
            return self._finish(
                request_id=request_id,
                question=question,
                result=self._abstain_result(
                    reason=NO_CANDIDATES,
                    timings=timings,
                    profile_key=profile_key,
                    index_info=index_info,
                    request_id=request_id,
                    degraded=degraded,
                    debug=AssemblyDebug(
                        retrieved=_debug_rows(retrieved), dropped=dropped
                    ),
                    started=started,
                ),
                profile_key=profile_key,
                filters=resolved_filters,
                retrieved=_debug_rows(retrieved),
                prompted=[],
                cited=[],
                top_score=retrieved[0].score if retrieved else None,
            )

        docs = self._documents({chunk.doc_id for chunk in selected})

        # Build the exact evidence texts and pack them into the token budget.
        budget = prompt_budget(
            self.settings,
            system_prompt=build_system_prompt(self.settings),
            question=question,
        )
        blocks: list[tuple[str, str]] = []
        by_id = {chunk.chunk_id: chunk for chunk in selected}
        for chunk in selected:
            doc = docs.get(chunk.doc_id, {})
            header = block_header(
                marker=0,
                title=str(doc.get("title", chunk.doc_id)),
                doc_id=chunk.doc_id,
                start_line=chunk.start_line,
                end_line=chunk.end_line,
                heading_path=chunk.heading_path,
            )
            blocks.append((chunk.chunk_id, header + sanitise_evidence(chunk.content)))

        packed = pack_evidence(blocks, budget=budget)
        cursor = mark("assemble", cursor)

        if not packed.selected:
            for block_id, _text in blocks:
                dropped.append({"chunk_id": block_id, "reason": "budget"})
            return self._finish(
                request_id=request_id,
                question=question,
                result=self._abstain_result(
                    reason=NO_BLOCK_FITS_BUDGET,
                    timings=timings,
                    profile_key=profile_key,
                    index_info=index_info,
                    request_id=request_id,
                    degraded=degraded,
                    debug=AssemblyDebug(
                        retrieved=_debug_rows(retrieved),
                        deduplicated=[c.chunk_id for c in selected],
                        dropped=dropped,
                        order=[c.chunk_id for c in selected],
                        used_tokens=packed.used_tokens,
                        budget_tokens=budget.evidence_budget,
                    ),
                    started=started,
                ),
                profile_key=profile_key,
                filters=resolved_filters,
                retrieved=_debug_rows(retrieved),
                prompted=[],
                cited=[],
                top_score=retrieved[0].score if retrieved else None,
            )

        # Contiguous markers 1..n are assigned after budgeting; the evidence order is
        # the ranking order, not the sandwich order, so citations are predictable.
        evidence_blocks: list[dict[str, Any]] = []
        for marker, (block_id, _text) in enumerate(packed.selected, start=1):
            chunk = by_id[block_id]
            doc = docs.get(chunk.doc_id, {})
            evidence_blocks.append(
                {
                    "marker": marker,
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "title": str(doc.get("title", chunk.doc_id)),
                    "heading": chunk.heading_path,
                    "heading_path": chunk.heading_path,
                    "start_line": chunk.start_line,
                    "end_line": chunk.end_line,
                    "content": chunk.content,
                    "score": chunk.score,
                }
            )

        system_prompt = build_system_prompt(self.settings)
        user_message = assemble_user_message(evidence_blocks, question)

        model_output, generate_degraded = self._generate(
            system_prompt, user_message, len(evidence_blocks)
        )
        degraded = generate_degraded or degraded
        cursor = mark("generate", cursor)

        if model_output is None:
            return self._finish(
                request_id=request_id,
                question=question,
                result=self._abstain_result(
                    reason=INVALID_MODEL_OUTPUT,
                    timings=timings,
                    profile_key=profile_key,
                    index_info=index_info,
                    request_id=request_id,
                    degraded=degraded,
                    debug=self._debug(
                        retrieved,
                        deduped,
                        dropped,
                        evidence_blocks,
                        packed,
                        budget,
                    ),
                    started=started,
                ),
                profile_key=profile_key,
                filters=resolved_filters,
                retrieved=_debug_rows(retrieved),
                prompted=[b["chunk_id"] for b in evidence_blocks],
                cited=[],
                top_score=retrieved[0].score if retrieved else None,
            )

        validation = validate_citations(
            answer=model_output.answer,
            n_blocks=len(evidence_blocks),
            abstained=model_output.abstained,
            abstention_reason=model_output.abstention_reason,
        )
        mark("validate", cursor)

        if model_output.abstained or not validation.grounded:
            reason = (
                model_output.abstention_reason
                if model_output.abstained
                else UNGROUND_ANSWER
            )
            return self._finish(
                request_id=request_id,
                question=question,
                result=self._abstain_result(
                    reason=reason or "insufficient_evidence",
                    timings=timings,
                    profile_key=profile_key,
                    index_info=index_info,
                    request_id=request_id,
                    degraded=degraded,
                    debug=self._debug(
                        retrieved,
                        deduped,
                        dropped,
                        evidence_blocks,
                        packed,
                        budget,
                    ),
                    closest_sources=self._closest_sources(selected),
                    started=started,
                ),
                profile_key=profile_key,
                filters=resolved_filters,
                retrieved=_debug_rows(retrieved),
                prompted=[b["chunk_id"] for b in evidence_blocks],
                cited=[],
                top_score=retrieved[0].score if retrieved else None,
            )

        citations = self._build_citations(evidence_blocks, index_info)
        usage = self._usage(
            system_prompt, user_message, model_output.answer, packed, budget
        )
        timings["total"] = int((time.monotonic() - started) * 1000)

        result = QueryResult(
            answer=model_output.answer,
            abstained=False,
            grounded=True,
            degraded=degraded,
            request_id=request_id,
            abstention_reason=None,
            citations=citations,
            usage=usage,
            timings_ms=timings,
            index=index_info,
            model=self._models(),
            debug=self._debug(
                retrieved, deduped, dropped, evidence_blocks, packed, budget
            )
            if debug
            else None,
        )
        return self._finish(
            request_id=request_id,
            question=question,
            result=result,
            profile_key=profile_key,
            filters=resolved_filters,
            retrieved=_debug_rows(retrieved),
            prompted=[b["chunk_id"] for b in evidence_blocks],
            cited=citations,
            top_score=retrieved[0].score if retrieved else None,
        )

    # ------------------------------------------------------------------
    # Validation and readiness
    # ------------------------------------------------------------------
    def _validate(
        self,
        question: str,
        filters: Mapping[str, Any] | None,
    ) -> tuple[str, dict[str, Any] | None]:
        if not isinstance(question, str) or not question.strip():
            raise ValidationError("question is required and must not be empty")
        question = question.strip()
        if len(question) < 3 or len(question) > 2000:
            raise ValidationError("question must be between 3 and 2000 characters")
        if "\x00" in question or _CONTROL_RE.search(question):
            raise ValidationError("question contains disallowed control characters")
        question = unicodedata.normalize("NFKC", question)
        question = _NORMALIZE_RE.sub(" ", question).strip()

        resolved_filters: dict[str, Any] | None = None
        if filters:
            unknown = set(filters) - _ALLOWED_FILTERS
            if unknown:
                raise ValidationError(f"unknown filter keys: {sorted(unknown)}")
            resolved_filters = {}
            for key, value in filters.items():
                if value is None:
                    continue
                if key == "path_prefix":
                    if not isinstance(value, str) or len(value) > _PATH_PREFIX_MAX:
                        raise ValidationError(
                            "path_prefix must be a string <= 200 chars"
                        )
                    if ".." in value or "%" in value or "_" in value:
                        raise ValidationError("path_prefix must not contain .. % or _")
                    resolved_filters[key] = value
                elif key in ("phase", "topic"):
                    try:
                        number = int(value)
                    except (TypeError, ValueError) as exc:
                        raise ValidationError(f"{key} must be an integer") from exc
                    if key == "phase" and not 1 <= number <= 4:
                        raise ValidationError("phase must be 1..4")
                    if key == "topic" and not 1 <= number <= 64:
                        raise ValidationError("topic must be 1..64")
                    resolved_filters[key] = number
                else:  # doc_type
                    if not isinstance(value, str) or value not in _ALLOWED_DOC_TYPES:
                        raise ValidationError(
                            f"doc_type must be one of {sorted(_ALLOWED_DOC_TYPES)}"
                        )
                    resolved_filters[key] = value
        return question, resolved_filters

    def _resolve_profile(self) -> tuple[str, dict[str, Any]]:
        row = IndexStateRepository(self._pool).row()
        if row is None:
            raise IndexNotReadyError("index has not been built; run ingestion first")
        profile_key = str(row["profile_key"])
        status = str(row["status"])
        if status != "ready":
            raise IndexNotReadyError(
                f"index is {status}; retry after ingestion completes"
            )
        if profile_key != self.settings.PROFILE_KEY:
            raise IndexProfileMismatchError(
                "stored index profile does not match the configured embedding profile",
                details={
                    "stored": profile_key,
                    "configured": self.settings.PROFILE_KEY,
                    "remediation": "run a full reindex",
                },
            )
        built_at = row.get("built_at")
        built_iso = None
        if built_at is not None:
            built_iso = (
                built_at.isoformat().replace("+00:00", "Z")
                if hasattr(built_at, "isoformat")
                else str(built_at)
            )
        index_info = {
            "profile": profile_key,
            "built_at": built_iso,
            "document_count": int(row.get("document_count") or 0),
            "chunk_count": int(row.get("chunk_count") or 0),
            "source_commit": str(row["source_commit"])
            if row.get("source_commit")
            else None,
            "status": status,
        }
        return profile_key, index_info

    # ------------------------------------------------------------------
    # Embedding and retrieval
    # ------------------------------------------------------------------
    def _embed_query(self, question: str) -> list[float]:
        embedder = build_embedding_provider(self.settings)
        policy = RetryPolicy(max_attempts=3, base_seconds=0.4, cap_seconds=3.0)

        def call() -> list[float]:
            return embedder.embed([question])[0]

        vector = self._embed_breaker.call(lambda: retry(call, policy=policy))
        if not vector or all(value == 0.0 for value in vector):
            raise ValidationError("query embedding is a zero vector")
        if len(vector) != self.settings.EMBEDDING_DIMENSIONS:
            raise ValidationError(
                f"query vector dimension {len(vector)} != expected "
                f"{self.settings.EMBEDDING_DIMENSIONS}"
            )
        return vector

    def _embed_query_or_lexical(
        self, question: str, embed_text: str | None = None
    ) -> tuple[list[float] | None, dict[str, Any] | None]:
        try:
            return self._embed_query(embed_text or question), None
        except (RetryExhaustedError, ValidationError) as exc:
            if self.settings.LEXICAL_FALLBACK:
                LOGGER.warning("embedding unavailable; lexical fallback: %s", exc)
                return None, {"mode": "lexical", "reason": "embedding_unavailable"}
            raise UpstreamUnavailableError(
                "embedding provider unavailable and lexical fallback is disabled",
                details={"error": str(exc)[:200]},
            ) from exc

    def _retrieve(
        self,
        vector: list[float] | None,
        question: str,
        profile_key: str,
        filters: dict[str, Any] | None,
        degraded: dict[str, Any] | None,
    ) -> list[RetrievedChunk]:
        if vector is None:
            return self._retrieve_lexical(question, profile_key, filters)
        return self._retrieve_dense(vector, profile_key, filters)

    def _retrieve_with_expanded_query(
        self,
        question: str,
        profile_key: str,
        filters: dict[str, Any] | None,
        degraded: dict[str, Any] | None,
    ) -> list[RetrievedChunk]:
        """Second dense pass with thesaurus terms when the first pass misses the floor.

        Only runs when the first pass used the embedding provider and produced nothing
        above the score floor; a lexical-mode request has no vector to expand.
        """
        if degraded is not None:
            return []
        expanded = expand_query_for_embedding(question)
        if expanded == question:
            return []
        try:
            vector = self._embed_query(expanded)
        except (RetryExhaustedError, ValidationError):
            return []
        retried = self._retrieve_dense(vector, profile_key, filters)
        floor = self.settings.effective_score_floor
        return [chunk for chunk in retried if chunk.score >= floor]

    def _opening_chunks(
        self, profile_key: str, filters: dict[str, Any], *, limit: int
    ) -> list[RetrievedChunk]:
        """The first chunks of the scoped documents, used by overview questions."""
        rows = ChunkRepository(self._pool).opening_for_filter(
            profile_key,
            phase=filters.get("phase"),
            topic=filters.get("topic"),
            doc_type=filters.get("doc_type"),
            path_prefix=filters.get("path_prefix"),
            limit=limit,
        )
        return [
            RetrievedChunk(
                chunk_id=str(row["chunk_id"]),
                doc_id=str(row["doc_id"]),
                heading_path=str(row["heading_path"]),
                start_line=int(row["start_line"]),
                end_line=int(row["end_line"]),
                content=str(row["content"]),
                content_hash=str(row.get("content_hash") or ""),
                token_count=int(row["token_count"]),
                score=0.0,
            )
            for row in rows
        ]

    def _retrieve_dense(
        self,
        vector: list[float],
        profile_key: str,
        filters: dict[str, Any] | None,
    ) -> list[RetrievedChunk]:
        filters = filters or {}
        encoded = "[" + ",".join(f"{value:.7f}" for value in vector) + "]"
        with pooled_connection(self._pool) as connection:
            connection.execute(
                "SELECT set_config('hnsw.ef_search', %(ef)s, false)",
                {"ef": str(self.settings.EF_SEARCH)},
            )
            cursor = connection.execute(
                sql.CHUNK_EMBEDDING_FOR_QUERY_FILTER,
                {
                    "vector": encoded,
                    "profile_key": profile_key,
                    "phase": filters.get("phase"),
                    "topic": filters.get("topic"),
                    "doc_type": filters.get("doc_type"),
                    "path_prefix": filters.get("path_prefix"),
                    "candidate_k": self.settings.CANDIDATE_K,
                },
            )
            rows = cursor.fetchall()

        chunks: list[RetrievedChunk] = []
        resolved = self._resolve_contents([str(row[0]) for row in rows])
        for row in rows:
            chunk_id = str(row[0])
            stored = resolved.get(chunk_id, {})
            chunks.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    doc_id=str(row[1]),
                    heading_path=str(row[2]),
                    start_line=int(row[3]),
                    end_line=int(row[4]),
                    content=str(stored.get("content", "")),
                    content_hash=str(stored.get("content_hash") or ""),
                    token_count=int(row[5]),
                    score=float(row[6]),
                )
            )
        return chunks

    def _retrieve_lexical(
        self,
        question: str,
        profile_key: str,
        filters: dict[str, Any] | None,
    ) -> list[RetrievedChunk]:
        filters = filters or {}
        with pooled_connection(self._pool) as connection:
            cursor = connection.execute(
                sql.LEXICAL_FALLBACK,
                {
                    "query": question,
                    "profile_key": profile_key,
                    "phase": filters.get("phase"),
                    "topic": filters.get("topic"),
                    "doc_type": filters.get("doc_type"),
                    "path_prefix": filters.get("path_prefix"),
                    "candidate_k": self.settings.CANDIDATE_K,
                },
            )
            rows = cursor.fetchall()

        return [
            RetrievedChunk(
                chunk_id=str(row[0]),
                doc_id=str(row[1]),
                heading_path=str(row[2]),
                start_line=int(row[3]),
                end_line=int(row[4]),
                content=str(row[6]),
                content_hash=hashlib.sha256(str(row[6]).encode("utf-8")).hexdigest(),
                token_count=int(row[5]),
                score=float(row[7]),
            )
            for row in rows
        ]

    def _resolve_contents(self, chunk_ids: list[str]) -> dict[str, dict[str, Any]]:
        if not chunk_ids:
            return {}
        rows = ChunkRepository(self._pool).resolve(chunk_ids, preserve_order=False)
        return {
            str(row["chunk_id"]): {
                "content": str(row["content"]),
                "content_hash": str(row.get("content_hash") or ""),
            }
            for row in rows
        }

    def _documents(self, doc_ids: set[str]) -> dict[str, dict[str, Any]]:
        if not doc_ids:
            return {}
        repo = DocumentRepository(self._pool)
        documents: dict[str, dict[str, Any]] = {}
        for doc_id in sorted(doc_ids):
            row = repo.by_id(doc_id)
            if row:
                documents[doc_id] = row
        return documents

    # ------------------------------------------------------------------
    # Dedupe, ordering, prompt, generation, citations
    # ------------------------------------------------------------------
    @staticmethod
    def _dedupe(
        chunks: list[RetrievedChunk],
    ) -> tuple[list[RetrievedChunk], list[dict[str, Any]]]:
        dropped: list[dict[str, Any]] = []
        kept: list[RetrievedChunk] = []
        seen: dict[str, str] = {}
        for chunk in chunks:
            key = chunk.content_hash or _content_key(chunk.content)
            if key in seen:
                dropped.append(
                    {
                        "chunk_id": chunk.chunk_id,
                        "reason": "duplicate",
                        "kept": seen[key],
                    }
                )
                continue
            seen[key] = chunk.chunk_id
            kept.append(chunk)
        return kept, dropped

    def _generate(
        self,
        system_prompt: str,
        user_message: str,
        n_blocks: int,
    ) -> tuple[Any | None, dict[str, Any] | None]:
        chat = build_chat_provider(self.settings)
        policy = RetryPolicy(max_attempts=2, base_seconds=0.4, cap_seconds=2.0)

        def call() -> dict[str, Any]:
            return chat.complete_json(
                system=system_prompt,
                user=user_message,
                temperature=self.settings.CHAT_TEMPERATURE,
                max_output_tokens=self.settings.CHAT_MAX_OUTPUT_TOKENS,
            )

        degraded: dict[str, Any] | None = None
        try:
            raw = self._chat_breaker.call(lambda: retry(call, policy=policy))
        except Exception as exc:  # noqa: BLE001 - degrade instead of failing the request
            LOGGER.warning("chat provider unavailable; extractive fallback: %s", exc)
            raw = synthesise_extractive_answer(
                user_message, max_words=self.settings.MAX_WORDS
            )
            degraded = {"mode": "extractive", "reason": "llm_unavailable"}

        try:
            return parse_model_output(raw), degraded
        except ValueError as exc:
            LOGGER.warning("invalid model output: %s", exc)
            return None, degraded

    def _build_citations(
        self,
        evidence_blocks: list[dict[str, Any]],
        index_info: dict[str, Any],
    ) -> list[dict[str, Any]]:
        source_base = self.settings.SOURCE_BASE_URL.rstrip("/")
        commit = index_info.get("source_commit")
        citations: list[dict[str, Any]] = []
        for block in evidence_blocks:
            content = str(block["content"])
            citation: dict[str, Any] = {
                "marker": int(block["marker"]),
                "chunk_id": block["chunk_id"],
                "doc_id": block["doc_id"],
                "title": block["title"],
                "heading": block["heading"],
                "lines": [int(block["start_line"]), int(block["end_line"])],
                "excerpt": content[:_EXCERPT_CHARS],
                "score": round(float(block["score"]), 6),
            }
            if source_base and commit:
                citation["url"] = (
                    f"{source_base}/{block['doc_id']}"
                    f"#L{block['start_line']}-L{block['end_line']}"
                )
            citations.append(citation)
        return citations

    def _usage(
        self,
        system_prompt: str,
        user_message: str,
        answer: str,
        packed: Any,
        budget: TokenBudget,
    ) -> dict[str, Any]:
        prompt_tokens = count_tokens(system_prompt) + count_tokens(user_message)
        completion_tokens = count_tokens(answer)
        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "evidence_tokens": int(packed.used_tokens),
            "budget_tokens": int(budget.evidence_budget),
            "estimated_cost_usd": 0.0,
        }

    def _models(self) -> dict[str, str]:
        return {
            "embedding": self.settings.effective_embedding_model,
            "chat": self.settings.effective_chat_model,
        }

    # ------------------------------------------------------------------
    # Result helpers
    # ------------------------------------------------------------------
    def _abstain_result(
        self,
        *,
        reason: str,
        timings: dict[str, int],
        profile_key: str,
        index_info: dict[str, Any],
        request_id: str,
        degraded: dict[str, Any] | None,
        debug: AssemblyDebug,
        closest_sources: list[dict[str, Any]] | None = None,
        started: float,
    ) -> QueryResult:
        timings["total"] = int((time.monotonic() - started) * 1000)
        return QueryResult(
            answer=ABSTENTION_ANSWER,
            abstained=True,
            grounded=False,
            degraded=degraded,
            request_id=request_id,
            abstention_reason=reason,
            citations=[],
            closest_sources=closest_sources or [],
            usage={
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "evidence_tokens": 0,
                "budget_tokens": int(debug.budget_tokens),
                "estimated_cost_usd": 0.0,
            },
            timings_ms=timings,
            index=index_info,
            model=self._models(),
            debug=debug,
        )

    def _debug(
        self,
        retrieved: list[RetrievedChunk],
        deduped: list[RetrievedChunk],
        dropped: list[dict[str, Any]],
        evidence_blocks: list[dict[str, Any]],
        packed: Any,
        budget: TokenBudget,
    ) -> AssemblyDebug:
        return AssemblyDebug(
            retrieved=_debug_rows(retrieved),
            deduplicated=[chunk.chunk_id for chunk in deduped],
            dropped=dropped,
            order=[str(block["chunk_id"]) for block in evidence_blocks],
            prompted=[str(block["chunk_id"]) for block in evidence_blocks],
            used_tokens=int(packed.used_tokens),
            budget_tokens=int(budget.evidence_budget),
        )

    @staticmethod
    def _closest_sources(chunks: list[RetrievedChunk]) -> list[dict[str, Any]]:
        return [
            {
                "doc_id": chunk.doc_id,
                "heading": chunk.heading_path,
                "lines": [chunk.start_line, chunk.end_line],
                "score": round(chunk.score, 6),
            }
            for chunk in chunks[:_CLOSEST_SOURCES]
        ]

    def _finish(
        self,
        *,
        request_id: str,
        question: str,
        result: QueryResult,
        profile_key: str,
        filters: dict[str, Any] | None,
        retrieved: list[dict[str, Any]],
        prompted: list[str],
        cited: list[dict[str, Any]],
        top_score: float | None,
    ) -> QueryResult:
        """Best-effort query logging; never fails the request."""
        try:
            QueryLogRepository(self._pool).insert(
                {
                    "request_id": request_id,
                    "question_sha256": hashlib.sha256(
                        question.encode("utf-8")
                    ).hexdigest(),
                    "question_redacted": question[:200]
                    if self.settings.LOG_QUESTIONS
                    else None,
                    "filters": Jsonb(filters or {}),
                    "retrieved": Jsonb(retrieved),
                    "prompted": Jsonb(prompted),
                    "cited": Jsonb([c["chunk_id"] for c in cited]),
                    "answer_sha256": hashlib.sha256(
                        result.answer.encode("utf-8")
                    ).hexdigest(),
                    "answer_redacted": result.answer[:400],
                    "abstained": result.abstained,
                    "abstention_reason": result.abstention_reason,
                    "grounded": result.grounded,
                    "degraded": Jsonb(result.degraded or {}),
                    "top_score": top_score,
                    "embed_ms": result.timings_ms.get("embed", 0),
                    "retrieve_ms": result.timings_ms.get("retrieve", 0),
                    "assemble_ms": result.timings_ms.get("assemble", 0),
                    "generate_ms": result.timings_ms.get("generate", 0),
                    "validate_ms": result.timings_ms.get("validate", 0),
                    "total_ms": result.timings_ms.get("total", 0),
                    "prompt_tokens": result.usage.get("prompt_tokens", 0),
                    "completion_tokens": result.usage.get("completion_tokens", 0),
                    "model": result.model.get("chat"),
                    "profile_key": profile_key,
                    "error_code": None,
                }
            )
        except Exception:  # noqa: BLE001 - logging must not break a query
            LOGGER.exception("failed to persist query log")
        return result


def _new_request_id(question: str) -> str:
    return "req_" + hashlib.sha256(question.encode("utf-8")).hexdigest()[:32]


def _content_key(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _debug_rows(chunks: list[RetrievedChunk]) -> list[dict[str, Any]]:
    return [
        {
            "rank": rank,
            "chunk_id": chunk.chunk_id,
            "doc_id": chunk.doc_id,
            "heading": chunk.heading_path,
            "score": round(chunk.score, 6),
        }
        for rank, chunk in enumerate(chunks, start=1)
    ]


__all__ = ["QueryService", "QueryResult", "RetrievedChunk", "AssemblyDebug"]
