"""Tests for Topic 34b - OCR lab."""

from __future__ import annotations

import pytest

import ocr_lab as lab


@pytest.fixture(scope="module")
def page() -> lab.Bitmap:
    return lab.fixture_bitmap()


@pytest.fixture(scope="module")
def clean_text() -> str:
    return lab.fixture_text()


@pytest.fixture(scope="module")
def result() -> dict[str, object]:
    return lab.run_lab()


# ---------------------------------------------------------------------------
# Bitmap and font
# ---------------------------------------------------------------------------


def test_font_glyphs_are_5_by_7() -> None:
    for char, glyph in lab.FONT.items():
        assert len(glyph) == 7, char
        assert all(len(row) == 5 for row in glyph), char
        assert all(pixel in (0, 1) for row in glyph for pixel in row), char


def test_bitmap_set_get_and_bounds() -> None:
    bitmap = lab.blank_bitmap(4, 3)
    bitmap.set(1, 2)
    assert bitmap.get(1, 2) == 1
    assert bitmap.get(-1, 0) == 0
    assert bitmap.get(4, 0) == 0
    bitmap.set(10, 10)  # out of bounds is ignored
    assert bitmap.ink() == 1


def test_bitmap_rejects_bad_dimensions() -> None:
    with pytest.raises(ValueError):
        lab.Bitmap(3, 3, [bytearray(3)])


def test_bitmap_digest_is_stable_and_content_sensitive() -> None:
    left = lab.render_text("A")
    right = lab.render_text("A")
    other = lab.render_text("B")
    assert left.digest() == right.digest()
    assert left.digest() != other.digest()


def test_render_text_places_ink() -> None:
    bitmap = lab.render_text("AB")
    assert bitmap.width > 0 and bitmap.height > 0
    assert bitmap.ink() > 0
    assert lab.render_text("A").digest() != lab.render_text("AB").digest()


def test_render_text_falls_back_to_question_mark() -> None:
    assert lab.render_text("~").digest() == lab.render_text("?").digest()


def test_render_columns_adds_a_gutter(page: lab.Bitmap) -> None:
    gutter = lab.find_gutter(page)
    assert gutter is not None
    start, end = gutter
    assert end - start >= 10
    for x in range(start, end):
        assert all(page.get(x, y) == 0 for y in range(page.height))


# ---------------------------------------------------------------------------
# Noise and denoise
# ---------------------------------------------------------------------------


def test_add_noise_is_deterministic() -> None:
    bitmap = lab.render_text("AUDIT")
    first = lab.add_noise(bitmap, 0.02, seed=11)
    second = lab.add_noise(bitmap, 0.02, seed=11)
    third = lab.add_noise(bitmap, 0.02, seed=12)
    assert first.digest() == second.digest()
    assert first.digest() != third.digest()


def test_add_noise_zero_is_identity() -> None:
    bitmap = lab.render_text("AUDIT")
    assert lab.add_noise(bitmap, 0.0, seed=5).digest() == bitmap.digest()


def test_denoise_removes_isolated_dust() -> None:
    bitmap = lab.blank_bitmap(9, 9)
    bitmap.set(4, 4)
    cleaned = lab.denoise(bitmap)
    assert cleaned.ink() == 0


def test_denoise_preserves_strokes() -> None:
    bitmap = lab.render_text("SEV1")
    assert lab.denoise(bitmap).digest() == bitmap.digest()


def test_denoise_fills_a_single_pinhole() -> None:
    bitmap = lab.blank_bitmap(5, 5)
    for y in range(5):
        for x in range(5):
            bitmap.set(x, y)
    bitmap.set(2, 2, 0)
    assert lab.denoise(bitmap).get(2, 2) == 1


# ---------------------------------------------------------------------------
# Segmentation and recognition
# ---------------------------------------------------------------------------


def test_ink_bands_finds_two_lines() -> None:
    bitmap = lab.render_text("FIRST\nSECOND")
    assert len(lab.ink_bands(bitmap)) == 2


def test_column_groups_finds_each_letter() -> None:
    bitmap = lab.render_text("ABC")
    band = lab.ink_bands(bitmap)[0]
    groups = lab.column_groups(bitmap, 0, bitmap.width, band[0], band[1])
    assert len(groups) == 3


def test_crop_ink_trims_blank_border() -> None:
    bitmap = lab.render_text("A")
    band = lab.ink_bands(bitmap)[0]
    group = lab.column_groups(bitmap, 0, bitmap.width, band[0], band[1])[0]
    crop = lab.crop_ink(bitmap, group[0], group[1], band[0], band[1])
    assert crop
    assert any(crop[0])
    assert any(crop[-1])
    assert all(any(row) for row in crop)


def test_resize_to_grid_reproduces_a_scaled_glyph() -> None:
    bitmap = lab.render_text("N", scale=2)
    band = lab.ink_bands(bitmap)[0]
    group = lab.column_groups(bitmap, 0, bitmap.width, band[0], band[1])[0]
    crop = lab.crop_ink(bitmap, group[0], group[1], band[0], band[1])
    assert lab.resize_to_grid(crop) == lab.FONT["N"]


def test_match_glyph_reads_letters_and_digits() -> None:
    for char in ("A", "N", "R", "7", "6"):
        bitmap = lab.render_text(char, scale=2)
        band = lab.ink_bands(bitmap)[0]
        group = lab.column_groups(bitmap, 0, bitmap.width, band[0], band[1])[0]
        crop = lab.crop_ink(bitmap, group[0], group[1], band[0], band[1])
        found, confidence = lab.match_glyph(crop, band[1] - band[0], 0)
        assert found == char
        assert confidence >= 0.9


def test_match_glyph_reads_punctuation_by_position() -> None:
    for mark in (".", "-"):
        bitmap = lab.render_text("A" + mark, scale=2)
        band = lab.ink_bands(bitmap)[0]
        text = lab.recognize_line(bitmap, 0, bitmap.width, band[0], band[1])
        assert text == "A" + mark


def test_recognize_line_reads_text() -> None:
    bitmap = lab.render_text("SEV1 RESPONSE", scale=2)
    band = lab.ink_bands(bitmap)[0]
    text = lab.recognize_line(bitmap, 0, bitmap.width, band[0], band[1])
    assert text == "SEV1 RESPONSE"


def test_ocr_region_keeps_line_breaks() -> None:
    bitmap = lab.render_text("ALPHA\nBETA", scale=2)
    assert lab.ocr_region(bitmap, 0, bitmap.width, 0, bitmap.height) == ["ALPHA", "BETA"]


def test_ocr_bitmap_respects_column_order(page: lab.Bitmap) -> None:
    lines = lab.ocr_bitmap(page, column_aware=True)
    assert lines[0] == "INCIDENT SEVERITY POLICY"
    assert lines[lab.LEFT_LINES] == "RETENTION POLICY"


def test_ocr_bitmap_scanline_interleaves_columns(page: lab.Bitmap) -> None:
    lines = lab.ocr_bitmap(page, column_aware=False)
    assert len(lines) == 7
    assert "RETENTION POLICY" in lines[0]
    assert "SEV1" in lines[1] and "APPLICATION" in lines[1]


# ---------------------------------------------------------------------------
# Error model
# ---------------------------------------------------------------------------


def test_corrupt_text_is_deterministic() -> None:
    text = "AUDIT LOGS ARE KEPT 7 YEARS."
    assert lab.corrupt_text(text, seed=3) == lab.corrupt_text(text, seed=3)
    assert lab.corrupt_text(text, seed=3) != lab.corrupt_text(text, seed=4)


def test_corrupt_text_zero_rates_is_identity() -> None:
    text = "AUDIT LOGS ARE KEPT 7 YEARS."
    assert (
        lab.corrupt_text(
            text,
            char_rate=0.0,
            delete_rate=0.0,
            insert_rate=0.0,
            space_rate=0.0,
        )
        == text
    )


def test_corrupt_text_preserves_newlines() -> None:
    text = "ALPHA\nBETA"
    corrupted = lab.corrupt_text(text, char_rate=0.5, seed=2)
    assert corrupted.count("\n") == 1


def test_ocr_page_template_is_exact_at_low_noise(page: lab.Bitmap, clean_text: str) -> None:
    template, final = lab.ocr_page(page, noise=0.001, seed=7, confusion_rate=0.0)
    assert template == clean_text
    assert final == clean_text


def test_ocr_page_confusion_changes_text(page: lab.Bitmap) -> None:
    template, final = lab.ocr_page(page, noise=0.001, seed=7, confusion_rate=0.04)
    assert final != template
    assert lab.character_error_rate(template, final) < 0.2


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def test_levenshtein_basics() -> None:
    assert lab.levenshtein("", "") == 0
    assert lab.levenshtein("abc", "abc") == 0
    assert lab.levenshtein("abc", "abd") == 1
    assert lab.levenshtein("abc", "") == 3
    assert lab.levenshtein("kitten", "sitting") == 3


def test_character_error_rate_basics() -> None:
    assert lab.character_error_rate("abc", "abc") == 0.0
    assert lab.character_error_rate("", "") == 0.0
    assert lab.character_error_rate("", "x") == 1.0
    assert lab.character_error_rate("abcd", "abxd") == pytest.approx(0.25)


def test_word_error_rate_is_word_level() -> None:
    assert lab.word_error_rate("A B C", "A X C") == pytest.approx(1 / 3)
    assert lab.word_error_rate("A B", "A B C") == pytest.approx(0.5)
    assert lab.word_error_rate("A B", "A") == pytest.approx(0.5)
    assert lab.word_error_rate("", "") == 0.0


def test_tokenize_and_word_accuracy() -> None:
    assert lab.tokenize("SEV1 is 15 minutes.") == ["SEV1", "IS", "15", "MINUTES"]
    assert lab.word_accuracy("A B C", "A X C") == pytest.approx(2 / 3)
    assert lab.word_accuracy("", "") == 1.0


def test_edit_breakdown_counts_operations() -> None:
    assert lab.edit_breakdown("ABC", "ABC") == {
        "substitutions": 0,
        "insertions": 0,
        "deletions": 0,
        "confusable": 0,
    }
    assert lab.edit_breakdown("ABC", "AXC")["substitutions"] == 1
    assert lab.edit_breakdown("ABC", "AB")["deletions"] == 1
    assert lab.edit_breakdown("ABC", "ABXC")["insertions"] == 1


def test_edit_breakdown_flags_confusions() -> None:
    result = lab.edit_breakdown("SEV1 60 MINUTES", "SEVI 60 MINUTES")
    assert result["substitutions"] == 1
    assert result["confusable"] == 1


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------


def test_bm25_ranks_the_matching_document_first() -> None:
    index = lab.BM25(["audit logs are kept", "backups are encrypted", "sev1 response"])
    assert index.rank("backups encrypted")[0] == 1
    assert index.rank("audit logs")[0] == 0


def test_association_distance_and_hit() -> None:
    text = "SEV1 RESPONSE TIME IS 15 MINUTES"
    assert lab.association_distance(text, "SEV1", "15 MINUTES") == 22
    assert lab.association_hit(text, "SEV1", "15 MINUTES", 30)
    assert not lab.association_hit(text, "SEV1", "15 MINUTES", 10)
    assert lab.association_distance(text, "SEV2", "15 MINUTES") is None


def test_answer_helpers() -> None:
    assert lab.answer_present("KEPT 90 DAYS.", "90 days")
    assert not lab.answer_present("KEPT 90 DAYS.", "QUARTERLY")
    assert lab.answer_token_recall("KEPT 90 DAYS.", "90 DAYS") == 1.0
    assert lab.answer_token_recall("KEPT 90 DAYS.", "90 WEEKS") == 0.5


def test_evaluate_retrieval_returns_one_row_per_query() -> None:
    chunks = ["SEV1 RESPONSE TIME IS 15 MINUTES", "BACKUPS ARE ENCRYPTED AT REST"]
    results = lab.evaluate_retrieval(chunks)
    assert len(results) == len(lab.default_queries())
    first = results[0]
    assert first["top_index"] == 0
    assert first["association"] is True
    assert first["exact"] is True


def test_answers_intact_counts_each_answer() -> None:
    text = "\n".join(lab.LEFT_COLUMN + lab.RIGHT_COLUMN)
    assert lab.answers_intact(text) == 7
    assert lab.answers_intact("nothing here") == 0


def test_order_metrics_separate_layouts(page: lab.Bitmap, clean_text: str) -> None:
    scan = "\n".join(lab.ocr_bitmap(page, column_aware=False))
    left = ["INCIDENT SEVERITY", "SEV1 RESPONSE", "FRANKFURT"]
    right = ["RETENTION POLICY", "APPLICATION LOGS", "AT REST"]
    anchors = left + right
    assert lab.pairwise_order_accuracy(clean_text, anchors) == 1.0
    assert lab.pairwise_order_accuracy(scan, anchors) < 1.0
    assert lab.cross_order_accuracy(clean_text, left, right) == 1.0
    assert lab.cross_order_accuracy(scan, left, right) < 0.75


# ---------------------------------------------------------------------------
# Fixture, decision gate, cache
# ---------------------------------------------------------------------------


def test_fixture_split(clean_text: str) -> None:
    left, right = lab.split_columns(clean_text)
    assert left.splitlines()[0] == "INCIDENT SEVERITY POLICY"
    assert right.splitlines()[0] == "RETENTION POLICY"
    assert len(left.splitlines()) == lab.LEFT_LINES
    assert len(right.splitlines()) == len(lab.RIGHT_COLUMN)


def test_column_and_scanline_chunks(clean_text: str, page: lab.Bitmap) -> None:
    assert len(lab.column_chunks(clean_text)) == 2
    scan = "\n".join(lab.ocr_bitmap(page, column_aware=False))
    assert len(lab.scanline_chunks(scan)) == 7


def test_ocr_decision_gate() -> None:
    assert lab.ocr_decision(1268, 0, 2)[0] == "native_text"
    assert lab.ocr_decision(0, 1, 1)[0] == "needs_ocr"
    assert lab.ocr_decision(74, 1, 2)[0] == "mixed"
    assert lab.ocr_decision(40, 0, 4)[0] == "review"
    assert lab.ocr_decision(0, 0, 1)[0] == "needs_ocr"
    assert lab.ocr_decision(0, 0, 0)[0] == "reject"


def test_ocr_cache_key_stability_and_sensitivity() -> None:
    data = b"page bytes"
    key = lab.ocr_cache_key(data)
    assert len(key) == 64
    assert int(key, 16) >= 0
    assert key == lab.ocr_cache_key(data)
    assert key != lab.ocr_cache_key(data + b"x")
    assert key != lab.ocr_cache_key(data, dpi=200)
    assert key != lab.ocr_cache_key(data, language="deu")
    assert key != lab.ocr_cache_key(data, engine="tesseract-6.0")
    assert key != lab.ocr_cache_key(data, parser_version="2")


def test_cache_model_page_cache_beats_document_cache() -> None:
    scenarios = lab.simulate_cache()
    by_name = {scenario.name: scenario for scenario in scenarios}
    assert by_name["no cache"].pages_ocr == 12480
    assert by_name["document cache"].pages_ocr == 9960
    assert by_name["page cache"].pages_ocr == 4668
    assert by_name["page cache"].saving > by_name["document cache"].saving > 0
    assert by_name["page cache"].hours < by_name["no cache"].hours


# ---------------------------------------------------------------------------
# End-to-end lab
# ---------------------------------------------------------------------------


def test_run_lab_layout_and_template(result: dict[str, object]) -> None:
    assert result["gutter"] is not None
    assert result["template_text"] == result["clean_text"]
    assert result["column_order"] == 1.0
    assert result["column_cross"] == 1.0
    assert result["scan_cross"] < 0.75


def test_run_lab_retrieval_gap(result: dict[str, object]) -> None:
    assert lab.hit_rate(result["clean_results"]) == 1.0  # type: ignore[arg-type]
    assert lab.hit_rate(result["template_results"]) == 1.0  # type: ignore[arg-type]
    assert lab.hit_rate(result["scan_results"]) == 0.0  # type: ignore[arg-type]
    final = lab.hit_rate(result["final_results"])  # type: ignore[arg-type]
    assert 0.0 < final < 1.0
    assert lab.answers_intact(str(result["clean_text"])) == 7
    assert lab.answers_intact(str(result["final_text"])) < 7


def test_run_lab_noise_and_error_sweeps(result: dict[str, object]) -> None:
    noise = result["noise_sweep"]
    errors = result["error_sweep"]
    assert isinstance(noise, list) and isinstance(errors, list)
    assert noise[0]["cer"] == 0.0  # type: ignore[index]
    assert noise[-1]["cer"] > noise[0]["cer"]  # type: ignore[index]
    assert errors[0]["cer"] == 0.0  # type: ignore[index]
    assert errors[-1]["cer"] > errors[0]["cer"]  # type: ignore[index]
    assert errors[-1]["answers"] < errors[0]["answers"]  # type: ignore[index]
