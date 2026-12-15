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
import unicodedata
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

# pypdf maps glyphs it cannot decode (bullet points, en dashes) to U+FFFD. Repair the
# common contexts instead of indexing replacement characters.
_REPLACEMENT_IN_WORD_RE = re.compile(r"(?<=[A-Za-z0-9])\ufffd(?=[A-Za-z0-9])")
_REPLACEMENT_BULLET_RE = re.compile(r"(?m)^(?P<indent>[ \t]*)\ufffd[ \t]*")
_REPLACEMENT_DASH_RE = re.compile(r"[ \t]*\ufffd[ \t]*")
_BULLET_LINE_RE = re.compile(
    r"(?m)^(?P<indent>[ \t]*)[\u2022\u25aa\u25cf\u25e6\u2043\u00b7]\s*"
)
_HYPHEN_BREAK_RE = re.compile(r"(?<=[A-Za-z])-[ \t]*\n[ \t]*(?=[a-z])")

# Section headings we recognise inside uploaded PDFs. Matching is exact (after stripping
# numbering and trailing colons) so a plain sentence that merely starts with "Summary"
# is not promoted to a heading. Values are the canonical labels used in H2 headings.
SECTION_HEADINGS: dict[str, str] = {
    # Resumes and CVs
    "professional summary": "Professional Summary",
    "summary": "Professional Summary",
    "profile": "Profile",
    "professional profile": "Professional Summary",
    "objective": "Objective",
    "career objective": "Objective",
    "technical skills": "Technical Skills",
    "technical expertise": "Technical Skills",
    "core skills": "Technical Skills",
    "core competencies": "Technical Skills",
    "skills": "Technical Skills",
    "professional experience": "Professional Experience",
    "work experience": "Professional Experience",
    "employment history": "Professional Experience",
    "experience": "Professional Experience",
    "education": "Education",
    "educational background": "Education",
    "academic background": "Education",
    "projects": "Projects",
    "academic projects": "Projects",
    "personal projects": "Projects",
    "publication": "Publication",
    "publications": "Publication",
    "research": "Research",
    "certifications": "Certifications",
    "certification": "Certifications",
    "certificates": "Certifications",
    "licenses & certifications": "Certifications",
    "awards": "Awards",
    "achievements": "Achievements",
    "honors": "Awards",
    "languages": "Languages",
    "interests": "Interests",
    "activities": "Activities",
    "extracurricular activities": "Activities",
    "volunteer experience": "Volunteer Experience",
    "contact": "Contact",
    # Reports and general documents
    "introduction": "Introduction",
    "background": "Background",
    "overview": "Overview",
    "architecture": "Architecture",
    "implementation": "Implementation",
    "methods": "Methods",
    "methodology": "Methodology",
    "approach": "Approach",
    "design": "Design",
    "results": "Results",
    "evaluation": "Evaluation",
    "discussion": "Discussion",
    "conclusion": "Conclusion",
    "conclusions": "Conclusion",
    "limitations": "Limitations",
    "future work": "Future Work",
    "related work": "Related Work",
    "references": "References",
    "bibliography": "Bibliography",
    "appendix": "Appendix",
    "glossary": "Glossary",
    "faq": "FAQ",
    "frequently asked questions": "FAQ",
    "changelog": "Changelog",
    "installation": "Installation",
    "usage": "Usage",
    "configuration": "Configuration",
    "examples": "Examples",
    "troubleshooting": "Troubleshooting",
    "acknowledgements": "Acknowledgements",
    "acknowledgments": "Acknowledgements",
}

_NUMBER_PREFIX_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*[.)]?|[IVXLC]+[.)])\s+", re.IGNORECASE
)
_TRAILING_COLON_RE = re.compile(r"[:\s]+$")
_TERMINAL_PUNCTUATION = (".", "!", "?", ",", ";", ":")
_CONTACT_LINE_RE = re.compile(
    r"(?:[\w.+-]+@[\w-]+\.[\w.]+)"
    r"|(?:https?://|www\.)"
    r"|(?:\blinkedin\.com/|\bgithub\.com/|\bgitlab\.com/)"
    r"|(?:\+?\d[\d ()-]{7,}\d)",
    re.IGNORECASE,
)


def _repair_text(text: str) -> str:
    """Normalise a page before line cleaning.

    * NFKC folds ligatures and compatibility characters.
    * U+FFFD in the middle of a word becomes a hyphen; U+FFFD at the start of a line
      becomes a bullet; any remaining U+FFFD becomes an en dash (dates, role titles).
    * No-break hyphens are folded to plain hyphens.
    """
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u2010", "-").replace("\u2011", "-")
    text = _REPLACEMENT_IN_WORD_RE.sub("-", text)
    text = _REPLACEMENT_BULLET_RE.sub(r"\g<indent>- ", text)
    text = _REPLACEMENT_DASH_RE.sub(" \u2013 ", text)
    text = _BULLET_LINE_RE.sub(r"\g<indent>- ", text)
    return text


def _label_contact_line(line: str) -> str:
    """Prefix short contact/URL lines so they are retrievable and readable.

    A resume's contact block is a bare list of handles. Without the word
    "contact" none of those tokens match a natural question, so the line is
    unreachable for a lexical retriever. The prefix only changes presentation;
    the addresses themselves are untouched. Lines that merely *mention* a URL
    (for example a project's GitHub link) are left alone.
    """
    if not line or len(line.split()) > 8:
        return line
    if line.lower().startswith("contact"):
        return line
    if _section_label(line) is not None:
        return line
    tokens = [token for token in line.split() if token not in {"|", "-", "\u2022"}]
    if not tokens:
        return line
    contact_tokens = sum(1 for token in tokens if _CONTACT_LINE_RE.search(token))
    if contact_tokens and (contact_tokens >= 2 or contact_tokens == len(tokens)):
        return f"Contact: {line}"
    return line


def _clean_page(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _repair_text(text)
    text = _CONTROL_RE.sub(" ", text)
    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    lines = [_label_contact_line(line) for line in lines]
    text = "\n".join(lines)
    # Join words that a PDF line break split after a hyphen ("microser-\nvices").
    text = _HYPHEN_BREAK_RE.sub("", text)
    return _MULTI_BLANK_RE.sub("\n\n", text).strip()


def _section_label(line: str) -> str | None:
    """Return the canonical section label for a heading-looking line, else ``None``."""
    candidate = line.strip()
    if not candidate or len(candidate) > 60:
        return None
    candidate = _NUMBER_PREFIX_RE.sub("", candidate)
    candidate = _TRAILING_COLON_RE.sub("", candidate)
    if not candidate or candidate.endswith(_TERMINAL_PUNCTUATION):
        return None
    key = _MULTI_SPACE_RE.sub(" ", candidate).lower().strip()
    if len(key.split()) > 5:
        return None
    return SECTION_HEADINGS.get(key)


def _page_sections(page: str) -> tuple[list[tuple[str | None, list[str]]], str | None]:
    """Split one page into ``(label, lines)`` segments and the last heading seen.

    The first segment has ``label=None`` when the page starts with body text (a
    continuation of the previous page's section, or front matter).
    """
    sections: list[tuple[str | None, list[str]]] = []
    label: str | None = None
    body: list[str] = []
    last_label: str | None = None
    for raw in page.split("\n"):
        if raw.strip().lower().startswith("contact:"):
            # A contact block at the top or bottom of a page belongs to the page, not
            # to whichever section happens to precede it. Closing the section keeps a
            # footer from being cited as "Certifications" or "Projects".
            if label is not None:
                if any(line.strip() for line in body):
                    sections.append((label, body))
                label = None
                body = []
            body.append(raw)
            continue
        detected = _section_label(raw)
        if detected is not None:
            if any(line.strip() for line in body):
                sections.append((label, body))
            label = detected
            body = []
            last_label = detected
            continue
        body.append(raw)
    if any(line.strip() for line in body):
        sections.append((label, body))
    return sections, last_label


@dataclass(frozen=True, slots=True)
class ExtractedPdf:
    """Text extracted from a PDF, one entry per page."""

    title: str
    pages: tuple[str, ...]
    char_count: int

    @property
    def page_count(self) -> int:
        return len(self.pages)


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
    """Turn extracted pages into section-aware Markdown.

    Each recognised section becomes an H2 (``## Page 2 — Certifications``) so the
    chunker produces focused chunks and citations name the section they came from. A
    page that starts mid-section continues the previous page's label
    (``## Page 2 — Projects (continued)``); pages without headings keep ``## Page N``.
    """
    lines: list[str] = [f"# {title}", ""]
    last_label: str | None = None
    for number, page in enumerate(pages, start=1):
        sections, page_last = _page_sections(page)
        if not sections:
            # Blank page: keep the heading so citations still line up with page numbers.
            lines.extend([f"## Page {number}", ""])
            continue
        for index, (label, body) in enumerate(sections):
            body_lines = [line for line in body if line.strip()]
            if label is None:
                if index == 0 and last_label is not None:
                    heading = f"## Page {number} — {last_label} (continued)"
                else:
                    heading = f"## Page {number}"
            else:
                heading = f"## Page {number} — {label}"
            lines.extend([heading, ""])
            lines.extend(body_lines)
            lines.append("")
        if page_last is not None:
            last_label = page_last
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
