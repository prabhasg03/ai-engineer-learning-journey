"""Evaluation runner service: builds a QueryService and runs a golden dataset.

Wires config, pool, and providers together so ``python -m sourceline.eval`` can
run a smoke or golden evaluation offline (fake providers) or against a real
database.

Reference: docs/evaluation.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sourceline.config import load_config
from sourceline.persistence.pool import create_pool
from sourceline.services.query import QueryService
from sourceline.eval import evaluate, load_dataset, write_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m sourceline.eval",
        description="Run the Sourceline golden-set evaluation.",
    )
    parser.add_argument(
        "--dataset",
        default="evals/datasets/smoke.jsonl",
        help="Path to a JSONL golden dataset.",
    )
    parser.add_argument(
        "--report",
        default=None,
        help="Write the JSON report to this path.",
    )
    parser.add_argument(
        "--commit",
        default="unknown",
        help="Git commit to stamp on the report.",
    )
    parser.add_argument(
        "--profile",
        default=None,
        help="Embedding profile to stamp on the report.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        settings = load_config()
        pool = create_pool(settings, open_pool=False)
        service = QueryService(settings, pool=pool)
        profile = args.profile or settings.PROFILE_KEY
        report = evaluate(
            service,
            args.dataset,
            commit=args.commit,
            profile=profile,
        )

        payload = report.to_dict()
        if args.report:
            write_report(report, args.report)
        print(json.dumps(payload, indent=2, sort_keys=True))

        # Exit non-zero if key targets are missed (CI smoke gate).
        failures = []
        if report.citation_validity < 1.0:
            failures.append("citation_validity < 1.0")
        if report.false_answer_rate > 0.05:
            failures.append("false_answer_rate > 0.05")
        if report.over_abstention_rate > 0.05:
            failures.append("over_abstention_rate > 0.05")
        if failures:
            print("EVAL GATE FAILED: " + "; ".join(failures), file=sys.stderr)
            return 1
        print("EVAL GATE PASSED")
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"evaluation failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
