"""CLI: ``python -m sourceline.ingest``.

Run idempotent ingestion: discover -> hash -> plan -> chunk -> embed -> upsert ->
prune. Safe to re-run; unchanged documents make zero embedding calls.

Reference: docs/ingestion.md §7.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sourceline.config import load_config
from sourceline.errors import SourcelineError
from sourceline.services.ingest import IngestService


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m sourceline.ingest",
        description="Run Sourceline idempotent ingestion.",
    )
    parser.add_argument(
        "--root",
        default=None,
        help="Corpus root (default: SOURCELINE_CORPUS_ROOT or repo root).",
    )
    parser.add_argument(
        "--scope",
        default="changed",
        choices=["changed", "full"],
        help="changed = diff against stored state; full = rebuild everything.",
    )
    parser.add_argument(
        "--confirm-full",
        action="store_true",
        help="Required with --scope full.",
    )
    parser.add_argument(
        "--prune",
        action="store_true",
        help="Delete documents no longer on disk.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Plan/report only; no writes, no embedding calls.",
    )
    parser.add_argument(
        "--doc",
        action="append",
        default=None,
        help="Restrict to one relative path (repeatable). Reserved for future.",
    )
    parser.add_argument(
        "--include-meta",
        action="store_true",
        help="Include root README.md / SYLLABUS.md.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the machine-readable report to stdout.",
    )
    parser.add_argument(
        "--write-manifest",
        default=None,
        help="Write the manifest JSON to this path.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        settings = load_config()
        if args.root:
            from sourceline.config import Settings

            settings = Settings(**{**settings.model_dump(), "CORPUS_ROOT": args.root})

        service = IngestService(settings)
        report = service.run(
            root=args.root or settings.CORPUS_ROOT,
            mode=args.scope,
            trigger="cli",
            prune=args.prune,
            dry_run=args.dry_run,
            include_meta=args.include_meta,
            confirm_full=args.confirm_full,
        )

        if args.write_manifest:
            # Re-run plan to get the manifest without side effects for the file.
            plans, manifest = service.plan(
                root=args.root or settings.CORPUS_ROOT,
                include_meta=args.include_meta,
            )
            from sourceline.domain.corpus import write_manifest

            write_manifest(args.write_manifest, manifest)

        payload = report.to_dict()
        if args.json:
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            _print_human(payload)

        code_map = {
            "success": 0,
            "skipped": 0,
            "partial": 3,
            "failed": 4,
        }
        return code_map.get(report.status, 1)
    except SourcelineError as exc:
        print(f"ingest failed: {exc.message}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001
        print(f"ingest failed: {exc}", file=sys.stderr)
        return 1


def _print_human(payload: dict[str, object]) -> None:
    lines = [
        f"run_id: {payload['run_id']}",
        f"profile: {payload['profile_key']}",
        f"plan: new={payload['documents_new']} changed={payload['documents_changed']} "
        f"unchanged={payload['documents_unchanged']} deleted={payload['documents_deleted']} "
        f"profile_changed=0",
        f"chunks: inserted={payload['chunks_inserted']} updated={payload['chunks_updated']} "
        f"deleted={payload['chunks_deleted']} reused={payload['chunks_reused']} "
        f"embedded={payload['chunks_embedded']}",
        f"embedding: calls={payload['embedding_calls']} tokens={payload['embedding_tokens']}",
        f"duration: {payload['duration_ms'] / 1000:.1f}s",
        f"status: {payload['status']}",
    ]
    if payload["error_code"]:
        lines.append(f"error_code: {payload['error_code']}")
    if payload["error_message"]:
        lines.append(f"error_message: {payload['error_message']}")
    print("\n".join(lines))


if __name__ == "__main__":
    raise SystemExit(main())
