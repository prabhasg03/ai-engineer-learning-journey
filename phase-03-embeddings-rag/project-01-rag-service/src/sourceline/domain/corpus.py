"""Corpus discovery, normalisation, hashing, and manifest construction.

Rules are defined in ``docs/ingestion.md`` §1–§3 and ``corpus/README.md``. Discovery is deterministic:
the same checkout yields the same document order and hashes on Windows, macOS, and Linux.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sourceline.domain.models import Document, Manifest
from sourceline.errors import CorpusError, ManifestValidationError

INCLUDED_PHASE_DIRS: tuple[str, ...] = (
    "phase-01-llm-fundamentals",
    "phase-02-llm-apis",
    "phase-03-embeddings-rag",
)

EXCLUDED_DIR_NAMES = frozenset(
    {
        "implementation",
        "__pycache__",
        ".pytest_cache",
        ".venv",
        ".git",
        "node_modules",
        "project-01-rag-service",
    }
)

MAX_FILE_BYTES = 2 * 1024 * 1024
META_FILES = ("README.md", "SYLLABUS.md")

FENCE_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})")
HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
PROFILE_RE = re.compile(r"^markdown-h2-v1\|[0-9]+\|[0-9]+\|[^|]+\|[0-9]+$")
HASH_RE = re.compile(r"^[a-f0-9]{64}$")
DOC_ID_RE = re.compile(r"^[^\\]+\.md$")
PHASE_RE = re.compile(r"(?:^|/)phase-(\d+)-")
TOPIC_RE = re.compile(r"(?:^|/)topic-(\d+)-")


# ---------------------------------------------------------------------------
# Normalisation and parsing helpers
# ---------------------------------------------------------------------------
def normalize_text(raw: bytes, *, source: str = "<input>") -> str:
    """Decode and normalise Markdown exactly as the ingest contract requires."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CorpusError(
            f"{source}: invalid UTF-8 ({exc.reason} at byte {exc.start})"
        ) from exc

    if text.startswith("\ufeff"):
        text = text[1:]
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip(" \t") for line in text.split("\n")]
    text = "\n".join(lines).rstrip("\n")
    if text:
        text += "\n"
    return text


def iter_outside_fences(text: str) -> Iterable[tuple[int, str]]:
    """Yield ``(1-based line number, line)`` for lines that are not inside a fenced block."""
    fence_char: str | None = None
    fence_length = 0
    for number, line in enumerate(text.split("\n"), start=1):
        match = FENCE_RE.match(line)
        if fence_char is None:
            if match:
                marker = match.group(1)
                fence_char = marker[0]
                fence_length = len(marker)
                continue
            yield number, line
        else:
            if (
                match
                and match.group(1)[0] == fence_char
                and len(match.group(1)) >= fence_length
            ):
                fence_char = None
                fence_length = 0
            continue


def first_h1(text: str) -> str | None:
    for _number, line in iter_outside_fences(text):
        if line.startswith("# "):
            title = line[2:].strip().rstrip("#").strip()
            return title or None
    return None


def _looks_like_table_separator(line: str) -> bool:
    stripped = line.strip()
    if "-" not in stripped or "|" not in stripped:
        return False
    return bool(re.fullmatch(r"\|?[\s:|-]+\|?", stripped))


def document_metadata(text: str) -> dict[str, Any]:
    """Diagnostic metadata stored on ``documents.metadata`` (never query-critical)."""
    h2_count = 0
    lines = text.split("\n")
    has_code = any(FENCE_RE.match(line) for line in lines)
    outside = list(iter_outside_fences(text))
    for _number, line in outside:
        if re.match(r"^##[ \t]+", line):
            h2_count += 1

    has_table = False
    for index, (_number, line) in enumerate(outside):
        if "|" in line and index + 1 < len(outside):
            if _looks_like_table_separator(outside[index + 1][1]):
                has_table = True
                break

    return {
        "h1": first_h1(text),
        "h2_count": h2_count,
        "has_code": has_code,
        "has_table": has_table,
    }


def parse_phase_topic(doc_id: str) -> tuple[int | None, int | None]:
    phase_match = PHASE_RE.search(doc_id)
    topic_match = TOPIC_RE.search(doc_id)
    phase = int(phase_match.group(1)) if phase_match else None
    topic = int(topic_match.group(1)) if topic_match else None
    return phase, topic


def classify_doc_type(doc_id: str) -> str:
    parts = doc_id.split("/")
    filename = parts[-1].lower()
    if doc_id in META_FILES:
        return "meta"
    if filename == "readme.md":
        return "readme"
    if any(part.startswith("topic-") for part in parts):
        return "notes"
    return "other"


def resolve_git_commit(root: Path) -> str:
    """Return the checkout's HEAD, or ``"unknown"`` outside a git work tree."""
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    value = completed.stdout.strip()
    return value if re.fullmatch(r"[0-9a-f]{7,40}", value) else "unknown"


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------
def _candidate_paths(root: Path, include_meta: bool) -> list[tuple[str, Path]]:
    candidates: list[tuple[str, Path]] = []
    for phase_dir in INCLUDED_PHASE_DIRS:
        directory = root / phase_dir
        if not directory.is_dir():
            continue
        for current, dirnames, filenames in os.walk(directory, followlinks=False):
            current_path = Path(current)
            dirnames[:] = sorted(
                name
                for name in dirnames
                if not name.startswith(".")
                and name not in EXCLUDED_DIR_NAMES
                and not (current_path / name).is_symlink()
            )
            for filename in sorted(filenames):
                if filename.startswith(".") or not filename.lower().endswith(".md"):
                    continue
                path = current_path / filename
                if path.is_symlink() or not path.is_file():
                    continue
                if path.stat().st_size > MAX_FILE_BYTES:
                    continue
                candidates.append((path.relative_to(root).as_posix(), path))

    if include_meta:
        for filename in META_FILES:
            path = root / filename
            if path.is_file() and not path.is_symlink():
                candidates.append((filename, path))

    # Reject case-insensitive collisions before deduplicating exact paths.
    seen: dict[str, str] = {}
    for doc_id, _path in candidates:
        folded = doc_id.casefold()
        previous = seen.get(folded)
        if previous is not None and previous != doc_id:
            raise CorpusError(
                f"Case-insensitive duplicate document paths: {previous!r} and {doc_id!r}"
            )
        seen[folded] = doc_id

    deduped = {doc_id: path for doc_id, path in candidates}
    return sorted(deduped.items(), key=lambda item: item[0].encode("utf-8"))


def discover_documents(
    root: str | Path,
    *,
    include_meta: bool = False,
    source_commit: str | None = None,
) -> list[Document]:
    """Discover, normalise, and describe every included Markdown document."""
    root_path = Path(root).resolve()
    if not root_path.is_dir():
        raise CorpusError(f"Corpus root is not a directory: {root_path}")

    commit = (
        source_commit if source_commit is not None else resolve_git_commit(root_path)
    )
    documents: list[Document] = []
    for doc_id, path in _candidate_paths(root_path, include_meta):
        try:
            raw = path.read_bytes()
        except OSError as exc:
            raise CorpusError(f"{doc_id}: cannot read file ({exc})") from exc
        text = normalize_text(raw, source=doc_id)
        metadata = document_metadata(text)
        title = metadata["h1"] or Path(doc_id).stem
        phase, topic = parse_phase_topic(doc_id)
        encoded = text.encode("utf-8")
        documents.append(
            Document(
                doc_id=doc_id,
                title=title,
                doc_type=classify_doc_type(doc_id),
                phase=phase,
                topic=topic,
                content_hash=hashlib.sha256(encoded).hexdigest(),
                byte_size=len(encoded),
                word_count=len(text.split()),
                line_count=max(1, len(text.splitlines())),
                content=text,
                source_commit=commit,
                metadata=metadata,
            )
        )

    if not documents:
        raise CorpusError(f"No Markdown documents found under {root_path}")
    return documents


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------
def build_manifest(
    documents: Iterable[Document],
    *,
    profile_key: str,
    root: str,
    source_commit: str,
    generated_at: str | None = None,
) -> Manifest:
    if not PROFILE_RE.fullmatch(profile_key):
        raise ManifestValidationError(
            "profile_key must look like markdown-h2-v1|1200|150|<model>|<dimensions>"
        )
    moment = generated_at or datetime.now(UTC).isoformat().replace("+00:00", "Z")
    manifest = Manifest(
        schema_version=1,
        generated_at=moment,
        source_commit=source_commit or "unknown",
        profile_key=profile_key,
        root=root,
        documents=tuple(documents),
    )
    validate_manifest(manifest.to_dict())
    return manifest


def manifest_to_json(manifest: Manifest) -> str:
    return (
        json.dumps(manifest.to_dict(), ensure_ascii=False, sort_keys=True, indent=2)
        + "\n"
    )


def write_manifest(path: str | Path, manifest: Manifest) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(manifest_to_json(manifest), encoding="utf-8", newline="\n")
    return destination


def validate_manifest(payload: Mapping[str, Any]) -> None:
    """Validate the manifest against ``corpus/manifest.schema.json`` without a schema dependency."""
    if not isinstance(payload, Mapping):
        raise ManifestValidationError("Manifest must be a JSON object.")

    allowed_top = {
        "schema_version",
        "generated_at",
        "source_commit",
        "profile_key",
        "root",
        "documents",
    }
    required_top = {
        "schema_version",
        "generated_at",
        "source_commit",
        "profile_key",
        "documents",
    }
    _reject_unknown(payload, allowed_top, "manifest")
    _require_keys(payload, required_top, "manifest")

    if payload["schema_version"] != 1:
        raise ManifestValidationError("schema_version must be 1.")
    generated_at = payload["generated_at"]
    if not isinstance(generated_at, str) or not generated_at:
        raise ManifestValidationError(
            "generated_at must be a non-empty ISO-8601 string."
        )
    try:
        datetime.fromisoformat(generated_at.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ManifestValidationError(
            "generated_at is not a valid ISO-8601 timestamp."
        ) from exc
    if not isinstance(payload["source_commit"], str) or not payload["source_commit"]:
        raise ManifestValidationError("source_commit must be a non-empty string.")
    if not isinstance(payload["profile_key"], str) or not PROFILE_RE.fullmatch(
        payload["profile_key"]
    ):
        raise ManifestValidationError("profile_key does not match the required format.")
    if not isinstance(payload["root"], str):
        raise ManifestValidationError("root must be a string.")

    documents = payload["documents"]
    if not isinstance(documents, list) or not documents:
        raise ManifestValidationError("documents must be a non-empty array.")

    seen: set[str] = set()
    allowed_doc = {
        "doc_id",
        "title",
        "phase",
        "topic",
        "doc_type",
        "content_hash",
        "byte_size",
        "word_count",
        "line_count",
    }
    required_doc = {
        "doc_id",
        "title",
        "doc_type",
        "content_hash",
        "byte_size",
        "word_count",
        "line_count",
    }
    for index, document in enumerate(documents):
        label = f"documents[{index}]"
        if not isinstance(document, Mapping):
            raise ManifestValidationError(f"{label} must be an object.")
        _reject_unknown(document, allowed_doc, label)
        _require_keys(document, required_doc, label)

        doc_id = document["doc_id"]
        if not isinstance(doc_id, str) or not DOC_ID_RE.fullmatch(doc_id):
            raise ManifestValidationError(f"{label}.doc_id must be a POSIX .md path.")
        if doc_id.startswith("/") or ".." in doc_id.split("/"):
            raise ManifestValidationError(
                f"{label}.doc_id must be relative without traversal."
            )
        folded = doc_id.casefold()
        if folded in seen:
            raise ManifestValidationError(f"Duplicate doc_id: {doc_id}")
        seen.add(folded)

        if not isinstance(document["title"], str) or not document["title"]:
            raise ManifestValidationError(f"{label}.title must be a non-empty string.")
        if document["doc_type"] not in {"notes", "meta", "readme", "other"}:
            raise ManifestValidationError(f"{label}.doc_type is invalid.")
        phase = document.get("phase")
        if phase is not None and (not isinstance(phase, int) or not 1 <= phase <= 4):
            raise ManifestValidationError(f"{label}.phase must be null or 1..4.")
        topic = document.get("topic")
        if topic is not None and (not isinstance(topic, int) or not 1 <= topic <= 64):
            raise ManifestValidationError(f"{label}.topic must be null or 1..64.")
        if not isinstance(document["content_hash"], str) or not HASH_RE.fullmatch(
            document["content_hash"]
        ):
            raise ManifestValidationError(
                f"{label}.content_hash must be 64 lowercase hex."
            )
        for key in ("byte_size", "word_count"):
            value = document[key]
            if not isinstance(value, int) or value < 0:
                raise ManifestValidationError(
                    f"{label}.{key} must be a non-negative integer."
                )
        if not isinstance(document["line_count"], int) or document["line_count"] < 1:
            raise ManifestValidationError(f"{label}.line_count must be >= 1.")


def _reject_unknown(payload: Mapping[str, Any], allowed: set[str], label: str) -> None:
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise ManifestValidationError(
            f"{label} has unknown field(s): {', '.join(unknown)}"
        )


def _require_keys(payload: Mapping[str, Any], required: set[str], label: str) -> None:
    missing = sorted(required - set(payload))
    if missing:
        raise ManifestValidationError(
            f"{label} is missing required field(s): {', '.join(missing)}"
        )
