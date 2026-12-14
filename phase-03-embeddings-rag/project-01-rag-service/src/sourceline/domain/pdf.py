"""PDF text extraction for user uploads.

Uploaded files are *not* stored on disk. The bytes are parsed, the text is turned into a
small Markdown document (one ``## Page N`` section per page), and that document goes
through the same chunker, embedder, and upsert path as the corpus.

This is deliberately not OCR: image-only or scanned PDFs raise a clear validation error
instead of indexing empty pages.

Reference: ``docs/ingestion.md`` (chunking contract) and ``docs/api-contract.md``.
"""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass

from pypdf import PdfReader

from sourceline.domain.chunking import slugify
from sourceline.domain.models import Document
from sourceline.errors import ValidationError

MIN_EXTRACTED_CHARS = 80
MAX_FILENAME_CHARS = 200
MAX_TITLE_CHARS = 200

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_BLANK_RE = re.compile(r"\n{3,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_FILENAME_SAFE_RE = re.compile(r"[^a-zA-Z0-9._-]+")


@dataclass(frozen=True, slots=True)
class ExtractedPdf:
    """Text extracted from a PDF, one entry per page."""

    title: str
    pages: tuple[str, ...]
    char_count: int

    @property
    def page_count(self) -> int:
        return len(self.pages)


def _clean_page(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_RE.sub(" ", text)
    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    return _MULTI_BLANK_RE.sub("\n\n", text).strip()


def _safe_filename(filename: str | None) -> str:
    name = (filename or "upload.pdf").replace("\\", "/").split("/")[-1].strip()
    name = _FILENAME_SAFE_RE.sub("_", name)[:MAX_FILENAME_CHARS].strip("._")
    if not name:
        name = "upload.pdf"
    if not name.lower().endswith(".pdf"):
        name += ".pdf"
    return name


def _safe_title(value: str | None, filename: str) -> str:
    title = _CONTROL_RE.sub(" ", value or "").strip()
    if not title:
        stem = filename.rsplit(".", 1)[0]
        title = stem.replace("_", " ").replace("-", " ").strip() or "Uploaded PDF"
    return title[:MAX_TITLE_CHARS]


def _guess_title(reader: PdfReader, filename: str, override: str | None) -> str:
    if override and override.strip():
        return _safe_title(override, filename)
    try:
        metadata_title = reader.metadata.title if reader.metadata else None
    except Exception:  # malformed metadata must not fail the upload
        metadata_title = None
    if metadata_title and str(metadata_title).strip():
        candidate = str(metadata_title).strip()
        # Many generators set the title to the filename or a placeholder.
        if len(candidate) >= 3 and candidate.lower() not in {"untitled", "document"}:
            return _safe_title(candidate, filename)
    return _safe_title(None, filename)


def extract_pdf(
    data: bytes,
    *,
    filename: str | None = None,
    title: str | None = None,
    max_pages: int = 150,
    max_chars: int = 1_000_000,
) -> ExtractedPdf:
    """Parse a PDF and return cleaned text for each page.

    Raises :class:`ValidationError` for non-PDF input, encrypted files, documents over the
    page/text limits, and documents with no extractable text (usually scanned images).
    """
    if not data:
        raise ValidationError("The uploaded file is empty.")
    if b"%PDF-" not in data[:1024]:
        raise ValidationError("The uploaded file is not a valid PDF.")

    safe_name = _safe_filename(filename)
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise ValidationError(
                "The PDF is password-protected. Remove the password and try again."
            )
        page_count = len(reader.pages)
        if page_count == 0:
            raise ValidationError("The PDF has no pages.")
        if page_count > max_pages:
            raise ValidationError(
                f"The PDF has {page_count} pages; the limit is {max_pages}.",
                details={"pages": page_count, "max_pages": max_pages},
            )
        pages: list[str] = []
        total_chars = 0
        for page in reader.pages:
            text = _clean_page(page.extract_text() or "")
            total_chars += len(text)
            if total_chars > max_chars:
                raise ValidationError(
                    "The PDF contains too much text to index. Split it into smaller files.",
                    details={"max_characters": max_chars},
                )
            pages.append(text)
    except ValidationError:
        raise
    except Exception as exc:  # noqa: BLE001 - pypdf raises several concrete types
        raise ValidationError(
            "The PDF could not be read. It may be corrupt or unsupported.",
            details={"error": str(exc)[:200]},
        ) from exc

    extracted_chars = sum(len(page) for page in pages)
    if extracted_chars < MIN_EXTRACTED_CHARS:
        raise ValidationError(
            "No selectable text was found. Scanned/image-only PDFs need OCR first.",
            details={"characters": extracted_chars, "minimum": MIN_EXTRACTED_CHARS},
        )
    return ExtractedPdf(
        title=_guess_title(reader, safe_name, title),
        pages=tuple(pages),
        char_count=extracted_chars,
    )


def build_markdown(title: str, pages: tuple[str, ...]) -> str:
    """Turn extracted pages into Markdown with one H2 section per page.

    The H2 boundaries give the existing chunker natural section breaks and a citation
    heading (``Title > Page N``). Blank pages are kept as headings so citations still
    line up with page numbers.
    """
    lines: list[str] = [f"# {title}", ""]
    for number, page in enumerate(pages, start=1):
        lines.extend([f"## Page {number}", ""])
        if page:
            lines.extend(page.split("\n"))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def build_uploaded_document(
    data: bytes,
    *,
    filename: str | None,
    title: str | None = None,
    max_pages: int = 150,
    max_chars: int = 1_000_000,
) -> Document:
    """Create an indexable :class:`Document` from uploaded PDF bytes."""
    extracted = extract_pdf(
        data,
        filename=filename,
        title=title,
        max_pages=max_pages,
        max_chars=max_chars,
    )
    safe_name = _safe_filename(filename)
    markdown = build_markdown(extracted.title, extracted.pages)
    raw_sha = hashlib.sha256(data).hexdigest()
    slug = slugify(extracted.title)[:48]
    doc_id = f"uploads/{raw_sha[:16]}-{slug}.pdf"
    content_hash = hashlib.sha256(markdown.encode("utf-8")).hexdigest()
    return Document(
        doc_id=doc_id,
        title=extracted.title,
        doc_type="other",
        phase=None,
        topic=None,
        content_hash=content_hash,
        byte_size=len(data),
        word_count=len(markdown.split()),
        line_count=markdown.count("\n") + 1,
        content=markdown,
        source_commit="upload",
        metadata={
            "source": "upload",
            "filename": safe_name,
            "sha256": raw_sha,
            "pages": extracted.page_count,
            "extracted_chars": extracted.char_count,
        },
    )


__all__ = [
    "ExtractedPdf",
    "MIN_EXTRACTED_CHARS",
    "build_markdown",
    "build_uploaded_document",
    "extract_pdf",
]
