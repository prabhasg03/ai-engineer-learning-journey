"""Build a portable corpus snapshot for container builds.

Usage (from the project root)::

    python scripts/build_corpus_snapshot.py --root ../.. --out corpus/snapshot

The snapshot contains only included Markdown, written with normalised LF endings so line numbers and
manifest hashes match what the service indexes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sourceline.config import load_config  # noqa: E402
from sourceline.domain.corpus import (  # noqa: E402
    build_manifest,
    discover_documents,
    resolve_git_commit,
    write_manifest,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a Sourceline corpus snapshot.")
    parser.add_argument(
        "--root",
        default=None,
        help="Corpus root (default: SOURCELINE_CORPUS_ROOT or ../..).",
    )
    parser.add_argument(
        "--out",
        default="corpus/snapshot",
        help="Destination directory (default: corpus/snapshot).",
    )
    parser.add_argument(
        "--include-meta",
        action="store_true",
        help="Include root README.md and SYLLABUS.md.",
    )
    parser.add_argument(
        "--profile-key",
        default=None,
        help="Override the derived embedding profile key.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = load_config()
    root = Path(args.root or settings.CORPUS_ROOT).resolve()
    out = Path(args.out)
    if not out.is_absolute():
        out = (PROJECT_ROOT / out).resolve()

    documents = discover_documents(root, include_meta=args.include_meta)
    commit = resolve_git_commit(root)
    manifest = build_manifest(
        documents,
        profile_key=args.profile_key or settings.PROFILE_KEY,
        root=str(root),
        source_commit=commit,
    )

    out.mkdir(parents=True, exist_ok=True)
    for document in documents:
        destination = out / document.doc_id
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(document.content, encoding="utf-8", newline="\n")
    write_manifest(out / "manifest.json", manifest)

    print(
        json.dumps(
            {
                "root": str(root),
                "out": str(out),
                "documents": len(documents),
                "profile_key": manifest.profile_key,
                "source_commit": manifest.source_commit,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
