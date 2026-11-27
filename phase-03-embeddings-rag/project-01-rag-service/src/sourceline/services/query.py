"""Query orchestration: validate -> embed -> retrieve -> dedupe/order/budget ->
generate -> validate -> respond/abstain.

Reference: docs/retrieval-and-answering.md.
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

from sourceline.config import Settings, load_config
from sourceline.domain.abstention import (
    INDEX_NOT_READY,
    INDEX_PROFILE_MISMATCH,
    NO_CANDIDATES,
    NO_BLOCK_FITS_BUDGET,
    TOP_SCORE_BELOW_FLOOR,
    Abstention,
    pre_abstain,
    post_abstain,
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
from sourceline.domain.validation import markers_match_output, parse_model_output
from sourceline.errors import ValidationError
from sourceline.persistence import sql
from sourceline.persistence.pool import pooled_connection
from sourceline.persistence.repositories import (
    ChunkRepository,
    DocumentRepository,
    IndexStateRepository,
    QueryLogRepository,
)
from sourceline.providers import build_chat_provider, build_embedding_provider
from sourceline.resilience import CircuitBreaker, RetryExhaustedError, RetryPolicy, retry

LOGGER = logging.getLogger(__name__)

_NORMALIZE_RE = re.compile(r"\s+")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_ALLOWED_FILTERS = {"phase", "topic", "doc_type", "path_prefix"}
_PATH_PREFIX_MAX = 200


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    heading_path: str
    start_line: int
    end_line: int
    content: str
    token_count: int
    score: float


@dataclass
class AssemblyDebug:
    retrieved: list[dict[str, Any]] = field(default_factory=list)
    deduplicated: list[dict[str, Any]] = field(default_factory=list)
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
    citations: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    timings_ms: dict[str, int] = field(default_factory=dict)
    index: dict[str, Any] = field(default_factory=dict)
    model: dict[str, str] = field(default_factory=dict)
    debug: AssemblyDebug | None = None


class QueryService:
    """Full query path orchestration."""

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
        debug: bool = False,
    ) -> QueryResult:
        request_id = request_id or ("req_" + hashlib.sha256(question.encode()).hexdigest()[:16])
        t0 = time.monotonic()
        timings: dict[str, int] = {}
        result: QueryResult | None = None

        try:
            question, resolved_filters = self._validate(question, filters)
            t1 = time.monotonic()
            timings["validate_ms"] = int((t1 - t0) * 1000)

            profile_key, index_info = self._resolve_profile()
            if profile_key is None:
                code = index_info["code"] if index_info else INDEX_NOT_READY
                if code == INDEX_PROFILE_MISMATCH:
                    raise ValidationError("index profile mismatch")
                raise ValidationError("index not ready")
            timings["index_resolve_ms"] = int((time.monotonic() - t1) * 1000)

            vector, degraded = self._embed_query_or_lexical(question)
            t2 = time.monotonic()
            timings["embed_ms"] = int((t2 - t1) * 1000)

            chunks = self._retrieve(vector, profile_key, resolved_filters, degraded)
            t3 = time.monotonic()
            timings["retrieve_ms"] = int((t3 - t2) * 1000)

            # Dedupe.
            deduped, dedup_dropped = self._dedupe(chunks)
            for d in dedup_dropped:
                pass

            # Order (sandwich).
            ordered = self._sandwich_order(deduped)
            order_ids = [c.chunk_id for c in ordered]

            # Resolve documents for headers.
            docs = self._documents({c.doc_id for c in ordered})

            # Budget + pack evidence.
            budget = prompt_budget(
                self.settings,
                system_prompt=build_system_prompt(self.settings),
                question=question,
            )
            evidence_budget = budget.evidence_budget

            blocks: list[tuple[str, str]] = []
            for chunk in ordered:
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

            packed = pack_evidence(blocks, budget=TokenBudgetLike(evidence_budget))
            t4 = time.monotonic()
            timings["assemble_ms"] = int((t4 - t3) * 1000)

            if not packed.selected:
                abst = pre_abstain(NO_BLOCK_FITS_BUDGET)
                result = self._build_result(
                    answer=abst.to_dict()["answer"],
                    abstained=True,
                    grounded=False,
                    degraded=degraded,
                    reason=abst.reason,
                    timings=timings,
                    profile_key=profile_key,
                    index_info=index_info,
                    request_id=request_id,
                    debug=AssemblyDebug(
                        used_tokens=packed.used_tokens,
                        budget_tokens=evidence_budget,
                    ),
                )
                return result

            # Assign contiguous markers 1..n after budgeting.
            prompted_ids: list[str] = []
            evidence_blocks: list[dict[str, Any]] = []
            for position, (block_id, _text) in enumerate(packed.selected, start=1):
                chunk = next(c for c in ordered if c.chunk_id == block_id)
                doc = docs.get(chunk.doc_id, {})
                prompted_ids.append(block_id)
                evidence_blocks.append(
                    {
                        "marker": position,
                        "chunk_id": chunk.chunk_id,
                        "doc_id": chunk.doc_id,
                        "title": str(doc.get("title", chunk.doc_id)),
                        "heading": chunk.heading_path,
                        "start_line": chunk.start_line,
                        "end_line": chunk.end_line,
                        "content": chunk.content,
                        "score": chunk.score,
                    }
                )

            # Build the prompt.
            system_prompt = build_system_prompt(self.settings)
            user_message = assemble_user_message(
                [
                    {
                        "marker": b["marker"],
                        "title": b["title"],
                        "doc_id": b["doc_id"],
                        "start_line": b["start_line"],
                        "end_line": b["end_line"],
                        "heading_path": b["heading"],
                        "content": b["content"],
                    }
                    for b in evidence_blocks
                ],
                question,
            )
            t5 = time.monotonic()

            # Generate (with one repair).
            model_output, gen_degraded = self._generate(
                system_prompt, user_message, len(evidence_blocks), degraded
            )
            degraded = degraded or gen_degraded
            t6 = time.monotonic()
            timings["generate_ms"] = int((t6 - t5) * 1000)

            # Validate citations.
            validation = validate_citations(
                answer=model_output.answer,
                n_blocks=len(evidence_blocks),
                abstained=model_output.abstained,
                abstention_reason=model_output.abstention_reason,
            )
            t7 = time.monotonic()
            timings["validate_ms"] = int((t7 - t6) * 1000)

            if not validation.grounded:
                abst = post_abstain(
                    model_output.abstention_reason or "ungrounded_answer"
                )
                result = self._build_result(
                    answer=ABSTENTION_ANSWER,
                    abstained=True,
                    grounded=False,
                    degraded=degraded,
                    reason=abst.reason,
                    timings=timings,
                    profile_key=profile_key,
                    index_info=index_info,
                    request_id=request_id,
                    debug=AssemblyDebug(
                        retrieved=[c.__dict__ for c in chunks],
                        deduplicated=[c.chunk_id for c in deduped],
                        dropped=dedup_dropped,
                        order=order_ids,
                        prompted=prompted_ids,
                        used_tokens=packed.used_tokens,
                        budget_tokens=evidence_budget,
                    ),
                )
                return result

            # Build citations from DB (authoritative).
            citations = self._build_citations(
                [b["chunk_id"] for b in evidence_blocks], ordered, docs
            )

            result = self._build_result(
                answer=model_output.answer,
                abstained=False,
                grounded=True,
                degraded=degraded,
                reason=None,
                citations=citations,
                timings=timings,
                profile_key=profile_key,
                index_info=index_info,
                request_id=request_id,
                model_output=model_output,
                evidence_blocks=evidence_blocks,
                debug=AssemblyDebug(
                    retrieved=[c.__dict__ for c in chunks],
                    deduplicated=[c.chunk_id for c in deduped],
                    dropped=dedup_dropped,
                    order=order_ids,
                    prompted=prompted_ids,
                    used_tokens=packed.used_tokens,
                    budget_tokens=evidence_budget,
                ),
            )
            return result

        except ValidationError as exc:
            # Fail closed: return an abstention-shaped error result.
            elapsed = int((time.monotonic() - t0) * 1000)
            timings["total_ms"] = elapsed
            return QueryResult(
                answer=str(exc),
                abstained=True,
                grounded=False,
                degraded=None,
                citations=[],
                usage={},
                timings_ms=timings,
                index={},
                model={},
                debug=AssemblyDebug(),
            )
        except Exception as exc:  # noqa: BLE001 - top-level guard
            LOGGER.exception("query failed")
            elapsed = int((time.monotonic() - t0) * 1000)
            timings["total_ms"] = elapsed
            return QueryResult(
                answer="query failed",
                abstained=True,
                grounded=False,
                degraded=None,
                citations=[],
                usage={},
                timings_ms=timings,
                index={},
                model={},
                debug=AssemblyDebug(),
            )

    # ------------------------------------------------------------------
    # Stages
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
            resolved_filters = {}
            for key in _ALLOWED_FILTERS:
                if key in filters:
                    value = filters[key]
                    if key == "path_prefix":
                        if not isinstance(value, str) or len(value) > _PATH_PREFIX_MAX:
                            raise ValidationError("path_prefix must be a string <= 200 chars")
                        if ".." in value or "%" in value or "_" in value:
                            raise ValidationError("path_prefix must not contain .. % or _")
                        resolved_filters[key] = value
                    elif key in ("phase", "topic"):
                        if value is not None:
                            value = int(value)
                            if key == "phase" and not 1 <= value <= 4:
                                raise ValidationError("phase must be 1..4")
                            if key == "topic" and not 1 <= value <= 64:
                                raise ValidationError("topic must be 1..64")
                            resolved_filters[key] = value
                    else:
                        resolved_filters[key] = value
        return question, resolved_filters

    def _embed_query(self, question: str) -> list[float]:
        embedder = build_embedding_provider(self.settings)

        def call() -> list[float]:
            return embedder.embed([question])[0]

        policy = RetryPolicy(max_attempts=3, base_seconds=0.4, cap_seconds=3.0)
        vector = retry(call, policy=policy, classify_fn=lambda e: e)
        if not vector or all(v == 0 for v in vector):
            raise ValidationError("query embedding is a zero vector")
        if len(vector) != self.settings.EMBEDDING_DIMENSIONS:
            raise ValidationError(
                f"query vector dimension {len(vector)} != expected "
                f"{self.settings.EMBEDDING_DIMENSIONS}"
            )
        return vector

    def _embed_query_or_lexical(
        self, question: str
    ) -> tuple[list[float] | None, dict[str, Any] | None]:
        try:
            vector = self._embed_breaker.call(lambda: self._embed_query(question))
            return vector, None
        except RetryExhaustedError:
            if self.settings.LEXICAL_FALLBACK:
                return None, {"mode": "lexical", "reason": "embedding_unavailable"}
            raise

    def _resolve_profile(self) -> tuple[str | None, dict[str, Any] | None]:
        repo = IndexStateRepository(self._pool)
        row = repo.row()
        if row is None:
            return None, {"code": INDEX_NOT_READY, "retryable": True}
        profile_key = str(row["profile_key"])
        if profile_key != self.settings.PROFILE_KEY:
            return None, {"code": INDEX_PROFILE_MISMATCH, "retryable": False}
        status = str(row["status"])
        if status != "ready":
            return None, {"code": INDEX_NOT_READY, "retryable": True}
        index_info = {
            "profile": profile_key,
            "built_at": str(row["built_at"]) if row["built_at"] else None,
            "document_count": int(row["document_count"]),
            "chunk_count": int(row["chunk_count"]),
            "source_commit": str(row["source_commit"]) if row["source_commit"] else None,
            "status": status,
        }
        return profile_key, index_info

    def _retrieve(
        self,
        vector: list[float] | None,
        profile_key: str,
        filters: dict[str, Any] | None,
        degraded: dict[str, Any] | None,
    ) -> list[RetrievedChunk]:
        if degraded and degraded.get("mode") == "lexical":
            return self._retrieve_lexical(profile_key, filters)
        if vector is None:
            return []
        return self._retrieve_dense(vector, profile_key, filters)

    def _retrieve_dense(
        self, vector: list[float], profile_key: str, filters: dict[str, Any] | None
    ) -> list[RetrievedChunk]:
        filters = filters or {}
        with pooled_connection(self._pool) as connection:
            connection.execute(
                f"SET LOCAL hnsw.ef_search = {self.settings.EF_SEARCH}"
            )
            cursor = connection.execute(
                sql.CHUNK_EMBEDDING_FOR_QUERY_FILTER,
                {
                    "vector": "[" + ",".join(f"{v:.6f}" for v in vector) + "]",
                    "profile_key": profile_key,
                    "phase": filters.get("phase"),
                    "topic": filters.get("topic"),
                    "doc_type": filters.get("doc_type"),
                    "path_prefix": filters.get("path_prefix"),
                    "candidate_k": self.settings.CANDIDATE_K,
                },
            )
            chunk_rows = [
                {
                    "chunk_id": str(r[0]),
                    "doc_id": str(r[1]),
                    "heading_path": str(r[2]),
                    "start_line": int(r[3]),
                    "end_line": int(r[4]),
                    "token_count": int(r[5]),
                    "score": float(r[6]),
                }
                for r in cursor.fetchall()
            ]
        # Resolve content for each chunk.
        chunk_ids = [r["chunk_id"] for r in chunk_rows]
        contents = self._resolve_contents(chunk_ids)
        return [
            RetrievedChunk(
                chunk_id=r["chunk_id"],
                doc_id=r["doc_id"],
                heading_path=r["heading_path"],
                start_line=r["start_line"],
                end_line=r["end_line"],
                content=contents.get(r["chunk_id"], ""),
                token_count=r["token_count"],
                score=r["score"],
            )
            for r in chunk_rows
        ]

    def _retrieve_lexical(
        self, profile_key: str, filters: dict[str, Any] | None
    ) -> list[RetrievedChunk]:
        # Placeholder lexical path: return empty so the service degrades cleanly.
        return []

    def _resolve_contents(self, chunk_ids: list[str]) -> dict[str, str]:
        if not chunk_ids:
            return {}
        repo = ChunkRepository(self._pool)
        rows = repo.resolve(chunk_ids, preserve_order=False)
        return {str(r["chunk_id"]): str(r["content"]) for r in rows}

    def _documents(self, doc_ids: set[str]) -> dict[str, dict[str, Any]]:
        if not doc_ids:
            return {}
        repo = DocumentRepository(self._pool)
        rows: dict[str, dict[str, Any]] = {}
        for doc_id in doc_ids:
            row = repo.by_id(doc_id)
            if row:
                rows[doc_id] = row
        return rows

    @staticmethod
    def _dedupe(chunks: list[RetrievedChunk]) -> tuple[list[RetrievedChunk], list[dict[str, Any]]]:
        dropped: list[dict[str, Any]] = []
        seen: set[str] = set()
        kept: list[RetrievedChunk] = []
        for chunk in chunks:
            key = _norm_key(chunk)
            if key in seen:
                kept_id = next((c.chunk_id for c in kept if _norm_key(c) == key), chunk.chunk_id)
                dropped.append({"chunk_id": chunk.chunk_id, "reason": "duplicate", "kept": kept_id})
                continue
            seen.add(key)
            kept.append(chunk)
        return kept, dropped

    @staticmethod
    def _sandwich_order(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        ordered = sorted(chunks, key=lambda c: (-c.score, c.chunk_id))
        result: list[RetrievedChunk] = []
        left, right = 0, len(ordered) - 1
        toggle = True
        while left <= right:
            if toggle:
                result.append(ordered[left])
                left += 1
            else:
                result.append(ordered[right])
                right -= 1
            toggle = not toggle
        return result

    def _generate(
        self,
        system_prompt: str,
        user_message: str,
        n_blocks: int,
        degraded: dict[str, Any] | None,
    ) -> tuple[Any, dict[str, Any] | None]:
        chat = build_chat_provider(self.settings)

        def call() -> Any:
            return chat.complete_json(
                system=system_prompt,
                user=user_message,
                temperature=self.settings.CHAT_TEMPERATURE,
                max_output_tokens=self.settings.CHAT_MAX_OUTPUT_TOKENS,
            )

        gen_degraded: dict[str, Any] | None = None
        try:
            output = self._chat_breaker.call(call)
        except RetryExhaustedError:
            gen_degraded = {"mode": "extractive", "reason": "llm_unavailable"}
            # Extractive fallback: use top evidence as the answer.
            output = _extractive_output(user_message, n_blocks)
        return parse_model_output(output), gen_degraded

    def _build_citations(
        self,
        chunk_ids: list[str],
        ordered: list[RetrievedChunk],
        docs: dict[str, dict[str, Any]],
    ) -> list[dict[str, Any]]:
        repo = ChunkRepository(self._pool)
        rows = repo.resolve(chunk_ids, preserve_order=True)
        by_id = {str(r["chunk_id"]): r for r in rows}
        citations: list[dict[str, Any]] = []
        seen = set()
        for chunk_id in chunk_ids:
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            row = by_id.get(chunk_id)
            if not row:
                continue
            doc_id = str(row["doc_id"])
            doc = docs.get(doc_id, {})
            content = str(row["content"])
            excerpt = content[:240]
            citations.append(
                {
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "title": str(doc.get("title", doc_id)),
                    "heading": str(row["heading_path"]),
                    "lines": [int(row["start_line"]), int(row["end_line"])],
                    "excerpt": excerpt,
                    "score": None,
                }
            )
        return citations

    def _build_result(
        self,
        *,
        answer: str,
        abstained: bool,
        grounded: bool,
        degraded: dict[str, Any] | None,
        reason: str | None,
        citations: list[dict[str, Any]] | None = None,
        timings: dict[str, int],
        profile_key: str,
        index_info: dict[str, Any],
        request_id: str,
        model_output: Any = None,
        evidence_blocks: list[dict[str, Any]] | None = None,
        debug: AssemblyDebug | None = None,
    ) -> QueryResult:
        elapsed = int((time.monotonic() - getattr(self, "_start_time", 0)) * 1000)
        timings["total_ms"] = elapsed
        usage = {}
        if model_output is not None:
            usage = {
                "prompt_tokens": count_tokens(
                    assemble_user_message(
                        [
                            {
                                "marker": b["marker"],
                                "title": b["title"],
                                "doc_id": b["doc_id"],
                                "start_line": b["start_line"],
                                "end_line": b["end_line"],
                                "heading_path": b["heading"],
                                "content": b["content"],
                            }
                            for b in (evidence_blocks or [])
                        ],
                        "",
                    )
                ),
                "completion_tokens": count_tokens(answer),
            }
        return QueryResult(
            answer=answer,
            abstained=abstained,
            grounded=grounded,
            degraded=degraded,
            citations=citations or [],
            usage=usage,
            timings_ms=timings,
            index=index_info,
            model={
                "embedding": build_embedding_provider(self.settings).model,
                "chat": build_chat_provider(self.settings).model,
            },
            debug=debug,
        )


def _norm_key(chunk: RetrievedChunk) -> str:
    normalized = re.sub(r"[^a-z0-9]+", " ", chunk.heading_path.lower())
    return normalized.strip()[:60]


class TokenBudgetLike:
    def __init__(self, evidence_budget: int) -> None:
        self.evidence_budget = max(0, evidence_budget)


ABSTENTION_ANSWER = "I don't have enough evidence in the corpus to answer that."


def _extractive_output(user_message: str, n_blocks: int) -> dict[str, Any]:
    return {
        "answer": ABSTENTION_ANSWER,
        "abstained": True,
        "abstention_reason": "llm_unavailable",
        "used_markers": [],
    }


__all__ = ["QueryService", "QueryResult", "RetrievedChunk"]
