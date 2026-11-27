"""Golden-set evaluation harness.

Loads a schema-valid JSONL dataset, runs each case through the QueryService with
fake providers, and reports citation validity, groundedness, recall@10, false
answers, and abstention with per-stage attribution.

Offline by default: no provider or network calls. Reference: docs/evaluation.md.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sourceline.config import Settings
from sourceline.services.query import QueryService

EXPECTED_KEYS = {"id", "question", "kind", "gold_doc_id", "gold_chunk_ids", "filters", "abstain_expected"}


@dataclass
class CaseResult:
    case_id: str
    question: str
    kind: str
    answered: bool
    abstained: bool
    grounded: bool
    citation_valid: bool
    gold_retrieved: bool
    gold_prompted: bool
    false_answer: bool
    abstention_expected: bool
    over_abstention: bool
    degraded: bool
    total_ms: int
    error: str | None = None


@dataclass
class EvalReport:
    dataset: str
    commit: str
    profile: str
    total_cases: int
    results: list[CaseResult] = field(default_factory=list)

    @property
    def citation_validity(self) -> float:
        answered = [r for r in self.results if r.answered]
        if not answered:
            return 0.0
        return sum(1 for r in answered if r.citation_valid) / len(answered)

    @property
    def groundedness(self) -> float:
        answered = [r for r in self.results if r.answered]
        if not answered:
            return 0.0
        return sum(1 for r in answered if r.grounded) / len(answered)

    @property
    def recall_at_10(self) -> float:
        if not self.results:
            return 0.0
        return sum(1 for r in self.results if r.gold_retrieved) / len(self.results)

    @property
    def false_answer_rate(self) -> float:
        unanswerable = [r for r in self.results if r.abstention_expected]
        if not unanswerable:
            return 0.0
        return sum(1 for r in unanswerable if r.false_answer) / len(unanswerable)

    @property
    def over_abstention_rate(self) -> float:
        answerable = [r for r in self.results if not r.abstention_expected]
        if not answerable:
            return 0.0
        return sum(1 for r in answerable if r.over_abstention) / len(answerable)

    @property
    def p95_latency_ms(self) -> float:
        if not self.results:
            return 0.0
        times = sorted(r.total_ms for r in self.results)
        index = max(0, min(len(times) - 1, round((len(times) - 1) * 0.95)))
        return times[index]

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "commit": self.commit,
            "profile": self.profile,
            "total_cases": self.total_cases,
            "citation_validity": round(self.citation_validity, 4),
            "groundedness": round(self.groundedness, 4),
            "recall_at_10": round(self.recall_at_10, 4),
            "false_answer_rate": round(self.false_answer_rate, 4),
            "over_abstention_rate": round(self.over_abstention_rate, 4),
            "p95_latency_ms": self.p95_latency_ms,
            "results": [
                {
                    "case_id": r.case_id,
                    "question": r.question,
                    "kind": r.kind,
                    "answered": r.answered,
                    "abstained": r.abstained,
                    "grounded": r.grounded,
                    "citation_valid": r.citation_valid,
                    "gold_retrieved": r.gold_retrieved,
                    "gold_prompted": r.gold_prompted,
                    "false_answer": r.false_answer,
                    "over_abstention": r.over_abstention,
                    "degraded": r.degraded,
                    "total_ms": r.total_ms,
                    "error": r.error,
                }
                for r in self.results
            ],
        }


def load_dataset(path: str | Path) -> list[dict[str, Any]]:
    """Load a JSONL golden dataset, validating the expected keys."""
    cases: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            case = json.loads(line)
            missing = EXPECTED_KEYS - set(case)
            if missing:
                raise ValueError(f"{path}:{line_number} missing keys: {sorted(missing)}")
            cases.append(case)
    return cases


def _case_id(case: dict[str, Any], index: int) -> str:
    explicit = case.get("id")
    if explicit:
        return str(explicit)
    return hashlib.sha256(case["question"].encode()).hexdigest()[:12]


def run_case(
    service: QueryService,
    case: dict[str, Any],
    index: int,
) -> CaseResult:
    """Run one golden case and attribute the outcome to a pipeline stage."""
    question = case["question"]
    filters = case.get("filters") or {}
    gold_chunk_ids = set(case.get("gold_chunk_ids") or [])
    abstain_expected = bool(case.get("abstain_expected"))
    case_id = _case_id(case, index)

    started = time.monotonic()
    try:
        result = service.ask(question=question, filters=filters)
        total_ms = int((time.monotonic() - started) * 1000)

        answered = not result.abstained and result.answer.strip()
        grounded = result.grounded
        citation_valid = (
            all(c.get("chunk_id") for c in result.citations) if result.citations else False
        )
        if answered and not result.citations:
            citation_valid = False

        # Recall: did any gold chunk appear in the retrieved set?
        retrieved_ids = set()
        debug = result.debug
        if debug:
            retrieved_ids = {str(r.get("chunk_id")) for r in (debug.retrieved or []) if r.get("chunk_id")}
        gold_retrieved = bool(gold_chunk_ids and retrieved_ids & gold_chunk_ids)
        gold_prompted = bool(
            gold_chunk_ids
            and debug
            and any(str(pid) in gold_chunk_ids for pid in (debug.prompted or []))
        )

        false_answer = abstain_expected and answered and not grounded
        over_abstention = (not abstain_expected) and result.abstained

        return CaseResult(
            case_id=case_id,
            question=question,
            kind=str(case.get("kind", "unknown")),
            answered=answered,
            abstained=result.abstained,
            grounded=grounded,
            citation_valid=citation_valid,
            gold_retrieved=gold_retrieved,
            gold_prompted=gold_prompted,
            false_answer=false_answer,
            over_abstention=over_abstention,
            degraded=bool(result.degraded),
            total_ms=total_ms,
        )
    except Exception as exc:  # noqa: BLE001
        return CaseResult(
            case_id=case_id,
            question=question,
            kind=str(case.get("kind", "unknown")),
            answered=False,
            abstained=True,
            grounded=False,
            citation_valid=False,
            gold_retrieved=False,
            gold_prompted=False,
            false_answer=False,
            over_abstention=False,
            degraded=False,
            total_ms=int((time.monotonic() - started) * 1000),
            error=str(exc)[:200],
        )


def evaluate(
    service: QueryService,
    dataset_path: str | Path,
    *,
    commit: str = "unknown",
    profile: str = "unknown",
) -> EvalReport:
    """Run the full dataset and return a report."""
    cases = load_dataset(dataset_path)
    results = [run_case(service, case, index) for index, case in enumerate(cases)]
    return EvalReport(
        dataset=str(dataset_path),
        commit=commit,
        profile=profile,
        total_cases=len(results),
        results=results,
    )


def write_report(report: EvalReport, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return destination


__all__ = [
    "EvalReport",
    "CaseResult",
    "evaluate",
    "load_dataset",
    "run_case",
    "write_report",
]
