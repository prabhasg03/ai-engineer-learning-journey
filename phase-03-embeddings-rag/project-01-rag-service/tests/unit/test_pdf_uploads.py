"""Offline tests for PDF upload extraction, document building, and orchestration.

A tiny PDF is assembled by hand so the suite needs no PDF generator dependency and no
network. The upload service is exercised with fake repositories/ingest, so these tests
run without PostgreSQL.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from sourceline.config import Settings
from sourceline.domain.pdf import (
    _clean_page,
    build_markdown,
    build_uploaded_document,
    extract_pdf,
)
from sourceline.errors import (
    IndexProfileMismatchError,
    LockAcquisitionError,
    ValidationError,
)
from sourceline.services.ingest import IngestService
from sourceline.services.uploads import UploadService

TINY_TEXT = (
    "Sourceline answers only from retrieved evidence. Every factual sentence must cite "
    "a numbered passage, otherwise the service abstains."
)


def make_pdf(pages: list[str]) -> bytes:
    """Build a minimal valid single-font PDF with one text line per page."""
    font_id = 3
    page_ids = [5 + 2 * index for index in range(len(pages))]
    content_ids = [4 + 2 * index for index in range(len(pages))]
    objects: dict[int, bytes] = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        2: (
            "<< /Type /Pages /Kids ["
            + " ".join(f"{page_id} 0 R" for page_id in page_ids)
            + f"] /Count {len(pages)} >>"
        ).encode(),
        font_id: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    }
    for index, text in enumerate(pages):
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
        objects[content_ids[index]] = (
            b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream"
        )
        objects[page_ids[index]] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> "
            f"/Contents {content_ids[index]} 0 R >>"
        ).encode()

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: dict[int, int] = {}
    for number in sorted(objects):
        offsets[number] = len(out)
        out += f"{number} 0 obj\n".encode() + objects[number] + b"\nendobj\n"
    xref_offset = len(out)
    size = max(objects) + 1
    out += f"xref\n0 {size}\n".encode()
    out += b"0000000000 65535 f \n"
    for number in range(1, size):
        out += f"{offsets[number]:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n"
    ).encode()
    return bytes(out)


@pytest.fixture
def upload_settings() -> Settings:
    return Settings(_env_file=None, ENV="test", ADMIN_TOKEN="test-admin-token")


def test_extract_pdf_reads_text_and_uses_filename_title() -> None:
    extracted = extract_pdf(make_pdf([TINY_TEXT]), filename="my-report.pdf")
    assert extracted.page_count == 1
    assert extracted.title == "my report"
    assert "retrieved evidence" in extracted.pages[0]
    assert extracted.char_count >= len(TINY_TEXT)


def test_extract_pdf_title_override_wins() -> None:
    extracted = extract_pdf(
        make_pdf([TINY_TEXT]), filename="ignored.pdf", title="Quarterly Notes"
    )
    assert extracted.title == "Quarterly Notes"


def test_build_markdown_has_title_and_page_sections() -> None:
    markdown = build_markdown("Doc", ("first page", "second page"))
    assert markdown.startswith("# Doc\n")
    assert "## Page 1\n\nfirst page" in markdown
    assert "## Page 2\n\nsecond page" in markdown


def test_clean_page_repairs_replacement_glyphs_and_hyphenation() -> None:
    page = (
        "Professional Summary\n"
        "REST APIs, microser-\n"
        "vices and authenti-\n"
        "cation.\n"
        "Aug 2025 \ufffd Present\n"
        "\ufffd Bullet one\n"
        "\u2022 Bullet two\n"
        "Developer \ufffd Associate\n"
    )
    cleaned = _clean_page(page)

    assert "\ufffd" not in cleaned
    assert "microservices" in cleaned
    assert "authentication" in cleaned
    assert "Aug 2025 \u2013 Present" in cleaned
    assert "- Bullet one" in cleaned
    assert "- Bullet two" in cleaned
    assert "Developer \u2013 Associate" in cleaned


def test_clean_page_labels_contact_lines_without_touching_project_links() -> None:
    page = (
        "Ada Lovelace\n"
        "ada@example.com | linkedin.com/in/ada | github.com/ada\n"
        "Kotlin, Firebase Authentication github.com/ada/android-app\n"
    )
    cleaned = _clean_page(page)

    assert "Contact: ada@example.com | linkedin.com/in/ada | github.com/ada" in cleaned
    assert "Contact: Kotlin" not in cleaned
    assert "github.com/ada/android-app" in cleaned


def test_build_markdown_promotes_known_headings_to_sections() -> None:
    markdown = build_markdown(
        "Resume",
        (
            "Ada Lovelace\nComputing Pioneer\nProfessional Summary\nBackend engineer.\n"
            "Technical Skills\nJava, SQL",
            "Certifications\nAWS Certified\n",
        ),
    )

    assert "## Page 1\n\nAda Lovelace" in markdown
    assert "## Page 1 \u2014 Professional Summary\n\nBackend engineer." in markdown
    assert "## Page 1 \u2014 Technical Skills\n\nJava, SQL" in markdown
    assert "## Page 2 \u2014 Certifications\n\nAWS Certified" in markdown


def test_build_markdown_marks_a_continued_section_across_pages() -> None:
    markdown = build_markdown("Report", ("Introduction\nText one.", "More text two."))
    assert "## Page 2 \u2014 Introduction (continued)\n\nMore text two." in markdown


def test_build_markdown_keeps_a_footer_contact_out_of_the_previous_section() -> None:
    markdown = build_markdown(
        "Resume",
        (
            "Certifications\nAWS Certified",
            "Certifications\nAWS Certified\n"
            "Contact: ada@example.com | github.com/ada",
        ),
    )

    assert "## Page 2 \u2014 Certifications\n\nAWS Certified" in markdown
    assert "## Page 2\n\nContact: ada@example.com" in markdown


def test_build_markdown_keeps_label_lines_as_body() -> None:
    markdown = build_markdown(
        "Doc", ("Publication: Peer-reviewed and published by IEEE.\nSummary: short.",)
    )
    assert markdown.count("## ") == 1


def test_build_uploaded_document_is_prefixed_and_content_addressed() -> None:
    data = make_pdf([TINY_TEXT])
    document = build_uploaded_document(data, filename="My Report.pdf")
    assert document.doc_id.startswith("uploads/")
    assert document.doc_id.endswith("-my-report.pdf")
    assert document.doc_type == "other"
    assert document.phase is None and document.topic is None
    assert document.source_commit == "upload"
    assert document.metadata["source"] == "upload"
    assert document.metadata["pages"] == 1
    assert document.metadata["filename"] == "My_Report.pdf"
    assert document.content.startswith("# My Report")

    again = build_uploaded_document(data, filename="My Report.pdf")
    assert again.doc_id == document.doc_id


def test_extract_pdf_rejects_non_pdf() -> None:
    with pytest.raises(ValidationError):
        extract_pdf(b"this is not a pdf", filename="notes.pdf")


def test_extract_pdf_rejects_empty_bytes() -> None:
    with pytest.raises(ValidationError):
        extract_pdf(b"", filename="empty.pdf")


def test_extract_pdf_rejects_too_many_pages() -> None:
    with pytest.raises(ValidationError, match="limit"):
        extract_pdf(make_pdf([TINY_TEXT, TINY_TEXT]), filename="two.pdf", max_pages=1)


def test_extract_pdf_rejects_pdf_without_selectable_text() -> None:
    with pytest.raises(ValidationError, match="selectable text"):
        extract_pdf(make_pdf([""]), filename="scan.pdf")


class FakeCaptureIngest:
    def __init__(self, *, state=None, plan_state: str = "new") -> None:
        self.state = state
        self.plan_state = plan_state
        self.document = None
        self.refreshed: str | None = None

    def index_state(self):
        return self.state

    def ingest_document(self, document):
        self.document = document
        return SimpleNamespace(
            state=self.plan_state,
            chunks_inserted=4 if self.plan_state != "unchanged" else 0,
            chunks_reused=0 if self.plan_state != "unchanged" else 4,
            chunks_deleted=0,
            embedding_calls=1 if self.plan_state != "unchanged" else 0,
            embedding_tokens=12 if self.plan_state != "unchanged" else 0,
        )

    def refresh_index_state(self, *, source_commit=None):
        self.refreshed = source_commit
        return {
            "profile_key": "fake",
            "status": "ready",
            "document_count": 39,
            "chunk_count": 685,
        }


class FakeDocumentRepo:
    def __init__(self) -> None:
        self.document = None

    def by_id(self, doc_id):
        if self.document is None or self.document.doc_id != doc_id:
            return None
        document = self.document
        return {
            "doc_id": document.doc_id,
            "title": document.title,
            "doc_type": document.doc_type,
            "chunk_count": 4,
            "byte_size": document.byte_size,
            "indexed_at": None,
            "metadata": dict(document.metadata),
        }


def _build_service(settings: Settings, ingest) -> UploadService:
    service = UploadService(settings, pool=object(), ingest=ingest)
    service._doc_repo = FakeDocumentRepo()
    return service


def test_upload_indexes_and_refreshes_state(upload_settings: Settings) -> None:
    ingest = FakeCaptureIngest()
    service = _build_service(upload_settings, ingest)
    service._doc_repo.document = build_uploaded_document(
        make_pdf([TINY_TEXT]), filename="report.pdf"
    )

    result = service.upload(make_pdf([TINY_TEXT]), filename="report.pdf")

    assert ingest.document.doc_id == result["document"]["doc_id"]
    assert result["ingest"]["state"] == "new"
    assert result["index"]["status"] == "ready"
    assert ingest.refreshed is None


def test_upload_of_identical_pdf_does_not_rewrite_index(
    upload_settings: Settings,
) -> None:
    ingest = FakeCaptureIngest(plan_state="unchanged")
    service = _build_service(upload_settings, ingest)
    service._doc_repo.document = build_uploaded_document(
        make_pdf([TINY_TEXT]), filename="report.pdf"
    )

    result = service.upload(make_pdf([TINY_TEXT]), filename="report.pdf")

    assert result["ingest"]["chunks_inserted"] == 0
    assert ingest.refreshed is None


def test_upload_rejects_profile_mismatch(upload_settings: Settings) -> None:
    ingest = FakeCaptureIngest(
        state={"profile_key": "other-profile", "status": "ready"}
    )
    service = _build_service(upload_settings, ingest)
    with pytest.raises(IndexProfileMismatchError):
        service.upload(make_pdf([TINY_TEXT]), filename="report.pdf")


def test_upload_rejects_reindex_in_progress(upload_settings: Settings) -> None:
    ingest = FakeCaptureIngest(
        state={"profile_key": upload_settings.PROFILE_KEY, "status": "building"}
    )
    service = _build_service(upload_settings, ingest)
    with pytest.raises(LockAcquisitionError):
        service.upload(make_pdf([TINY_TEXT]), filename="report.pdf")


def test_ingest_service_refuses_to_delete_corpus_documents(
    upload_settings: Settings,
) -> None:
    service = IngestService(upload_settings, pool=object())
    with pytest.raises(ValidationError):
        service.delete_uploaded_document("phase-03-embeddings-rag/notes.md")


def test_scanned_pdf_error_mentions_ocr(upload_settings: Settings) -> None:
    service = _build_service(upload_settings, FakeCaptureIngest())
    with pytest.raises(ValidationError, match="OCR"):
        service.upload(make_pdf([""]), filename="scan.pdf")


def test_upload_size_limit_is_enforced_without_parsing(
    upload_settings: Settings,
) -> None:
    upload_settings.MAX_UPLOAD_BYTES = 2048
    service = _build_service(upload_settings, FakeCaptureIngest())
    oversized = b"%PDF-" + b"0" * 4096
    with pytest.raises(ValidationError, match="larger"):
        service.upload(oversized, filename="big.pdf")
