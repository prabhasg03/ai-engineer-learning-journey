"""Tests for Topic 34a - document parsing lab."""

from __future__ import annotations

import pytest

import parse_lab as lab


@pytest.fixture(scope="module")
def spec() -> dict[str, object]:
    return lab.handbook_spec()


@pytest.fixture(scope="module")
def pdf(spec: dict[str, object]) -> bytes:
    return lab.render_handbook_pdf(spec)


@pytest.fixture(scope="module")
def doc(pdf: bytes) -> lab.ParsedDoc:
    return lab.parse_pdf(pdf)


@pytest.fixture(scope="module")
def naive(doc: lab.ParsedDoc) -> str:
    return lab.naive_text(doc.runs)


@pytest.fixture(scope="module")
def structured(doc: lab.ParsedDoc) -> str:
    return lab.render_blocks(doc.blocks)


def expected_headings(spec: dict[str, object]) -> list[str]:
    return [str(spec["title"])] + [
        section["heading"] for section in spec["sections"]  # type: ignore[union-attr]
    ]


def expected_tables(spec: dict[str, object]) -> list[list[list[str]]]:
    tables: list[list[list[str]]] = []
    for section in spec["sections"]:  # type: ignore[union-attr]
        if section.get("table"):
            table = section["table"]
            tables.append([table["header"]] + table["rows"])
    return tables


# ---------------------------------------------------------------------------
# PDF writer and reader
# ---------------------------------------------------------------------------


def test_pdf_writer_roundtrip() -> None:
    page = lab.PdfPage()
    page.text(72, 700, "Hello PDF", "F1", 12)
    data = lab.build_pdf([page])
    parsed = lab.parse_pdf(data)
    assert [run.text for run in parsed.runs] == ["Hello PDF"]
    assert parsed.pages == 1


def test_pdf_escapes_parentheses_and_backslash() -> None:
    page = lab.PdfPage()
    page.text(72, 700, "A (B) C \\ D", "F1", 12)
    data = lab.build_pdf([page])
    parsed = lab.parse_pdf(data)
    assert parsed.runs[0].text == "A (B) C \\ D"


def test_pdf_stream_is_flate_compressed(pdf: bytes) -> None:
    objects = lab.parse_pdf_objects(pdf)
    content_objects = [obj for obj in objects.values() if obj.stream and b"BT" in obj.stream]
    assert content_objects
    assert any("/FlateDecode" in obj.dict_text for obj in content_objects)


def test_pdf_metadata(doc: lab.ParsedDoc) -> None:
    assert doc.info["Title"] == "Platform Reliability Handbook"
    assert doc.info["Author"] == "ACME Corp"
    assert doc.info["Creator"] == "parse_lab.py"


def test_pdf_multipage(doc: lab.ParsedDoc) -> None:
    assert doc.pages == 2
    assert {run.page for run in doc.runs} == {0, 1}


def test_global_sequence_order_across_pages(doc: lab.ParsedDoc) -> None:
    page0 = [run.seq for run in doc.runs if run.page == 0]
    page1 = [run.seq for run in doc.runs if run.page == 1]
    assert max(page0) < min(page1)


# ---------------------------------------------------------------------------
# Layout primitives
# ---------------------------------------------------------------------------


def test_group_rows_by_baseline() -> None:
    runs = [
        lab.TextRun(0, 72, 100, "left", "Helvetica", 10, 0),
        lab.TextRun(0, 330, 100, "right", "Helvetica", 10, 1),
        lab.TextRun(0, 72, 80, "next", "Helvetica", 10, 2),
    ]
    rows = lab.group_rows(runs)
    assert len(rows) == 2
    assert [run.text for run in rows[0].runs] == ["left", "right"]


def test_row_fragments_split_columns() -> None:
    row = lab.Row(
        0,
        100,
        [
            lab.TextRun(0, 72, 100, "left", "Helvetica", 10, 0),
            lab.TextRun(0, 330, 100, "right", "Helvetica", 10, 1),
        ],
    )
    fragments = row.fragments(max_gap=30.0)
    assert [fragment.text for fragment in fragments] == ["left", "right"]


def test_xy_cut_reads_two_columns_left_first() -> None:
    left = [
        lab.Fragment(0, 700 - index * 15, 72, 250, f"left {index}", 10, False, index)
        for index in range(3)
    ]
    right = [
        lab.Fragment(0, 700 - index * 15, 330, 500, f"right {index}", 10, False, 10 + index)
        for index in range(3)
    ]
    ordered = lab.xy_cut(left + right)
    texts = [fragment.text for fragment in ordered]
    assert texts == ["left 0", "left 1", "left 2", "right 0", "right 1", "right 2"]


def test_xy_cut_reads_single_column_top_down() -> None:
    fragments = [
        lab.Fragment(0, 660, 72, 300, "bottom", 10, False, 0),
        lab.Fragment(0, 700, 72, 300, "top", 10, False, 1),
        lab.Fragment(0, 680, 72, 300, "middle", 10, False, 2),
    ]
    ordered = lab.xy_cut(fragments)
    assert [fragment.text for fragment in ordered] == ["top", "middle", "bottom"]


def test_detect_tables(doc: lab.ParsedDoc) -> None:
    tables = lab.tables_from_blocks(doc.blocks)
    assert len(tables) == 2
    assert len(tables[0]) == 4
    assert len(tables[1]) == 5
    assert tables[0][0] == ["Severity", "Response time", "Escalation"]
    assert tables[1][0] == ["Quarter", "Revenue", "Margin"]


# ---------------------------------------------------------------------------
# Structure recovery
# ---------------------------------------------------------------------------


def test_heading_detection(doc: lab.ParsedDoc, spec: dict[str, object]) -> None:
    headings = [
        (block.text, block.level)
        for block in doc.blocks
        if block.kind == "heading"
    ]
    expected = expected_headings(spec)
    assert [text for text, _ in headings] == expected
    assert [level for _, level in headings] == [1, 2, 2, 2, 2, 2]


def test_heading_order_accuracy(doc: lab.ParsedDoc, spec: dict[str, object]) -> None:
    text = lab.render_blocks(doc.blocks)
    assert lab.pairwise_order_accuracy(text, expected_headings(spec)) == 1.0


def test_list_detection(doc: lab.ParsedDoc) -> None:
    lists = [block for block in doc.blocks if block.kind == "list"]
    assert len(lists) == 1
    assert lists[0].items == [
        "Hot storage: 30 days",
        "Warm storage: 90 days",
        "Cold archive: 7 years",
    ]


def test_subtitle_is_a_paragraph(doc: lab.ParsedDoc) -> None:
    assert doc.blocks[1].kind == "paragraph"
    assert doc.blocks[1].text.startswith("ACME Corp")


def test_table_cell_accuracy(doc: lab.ParsedDoc, spec: dict[str, object]) -> None:
    actual = lab.tables_from_blocks(doc.blocks)
    correct, total = lab.table_cell_accuracy(actual, expected_tables(spec))
    assert (correct, total) == (27, 27)


def test_boilerplate_removed_from_structure(
    doc: lab.ParsedDoc, structured: str
) -> None:
    for line in lab.BOILERPLATE_LINES:
        assert line not in structured


def test_boilerplate_survives_naive_extraction(naive: str) -> None:
    for line in lab.BOILERPLATE_LINES:
        assert line in naive


def test_structured_reading_order(structured: str) -> None:
    assert lab.pairwise_order_accuracy(structured, lab.ORDER_ANCHORS) == 1.0


def test_naive_reading_order_is_worse(naive: str, structured: str) -> None:
    naive_score = lab.pairwise_order_accuracy(naive, lab.ORDER_ANCHORS)
    structured_score = lab.pairwise_order_accuracy(structured, lab.ORDER_ANCHORS)
    assert naive_score < structured_score
    assert naive_score < 0.9


# ---------------------------------------------------------------------------
# What naive extraction keeps and loses
# ---------------------------------------------------------------------------


def test_naive_keeps_all_table_cell_text(
    naive: str, spec: dict[str, object]
) -> None:
    present, total = lab.cell_text_recall(naive, expected_tables(spec))
    assert (present, total) == (27, 27)


def test_naive_loses_table_structure(spec: dict[str, object]) -> None:
    correct, total = lab.table_cell_accuracy([], expected_tables(spec))
    assert (correct, total) == (0, 27)


def test_naive_contains_table_answer_but_not_the_relation(naive: str) -> None:
    assert lab.contains_hit(naive, "SEV1", "15 minutes")
    distance = lab.association_distance(naive, "SEV1", "15 minutes")
    assert distance is not None
    assert distance > 20


def test_structured_table_keeps_the_relation(doc: lab.ParsedDoc) -> None:
    tables = lab.tables_from_blocks(doc.blocks)
    text = lab.render_table(tables[0])
    assert lab.association_hit(text, "SEV1", "15 minutes", window=20)
    assert lab.association_hit(text, "SEV2", "Director of SRE", window=20)


# ---------------------------------------------------------------------------
# Markdown and HTML
# ---------------------------------------------------------------------------


def test_markdown_headings(spec: dict[str, object]) -> None:
    parsed = lab.parse_markdown(lab.render_markdown(spec))
    assert lab.heading_sequence(parsed.blocks) == expected_headings(spec)


def test_markdown_table(spec: dict[str, object]) -> None:
    parsed = lab.parse_markdown(lab.render_markdown(spec))
    tables = lab.tables_from_blocks(parsed.blocks)
    assert len(tables) == 2
    assert lab.table_cell_accuracy(tables, expected_tables(spec)) == (27, 27)


def test_markdown_list(spec: dict[str, object]) -> None:
    parsed = lab.parse_markdown(lab.render_markdown(spec))
    lists = [block for block in parsed.blocks if block.kind == "list"]
    assert len(lists) == 1
    assert len(lists[0].items) == 3


def test_html_headings(spec: dict[str, object]) -> None:
    parsed = lab.parse_html(lab.render_html(spec))
    assert lab.heading_sequence(parsed.blocks) == expected_headings(spec)


def test_html_table(spec: dict[str, object]) -> None:
    parsed = lab.parse_html(lab.render_html(spec))
    tables = lab.tables_from_blocks(parsed.blocks)
    assert len(tables) == 2
    assert lab.table_cell_accuracy(tables, expected_tables(spec)) == (27, 27)


def test_html_list(spec: dict[str, object]) -> None:
    parsed = lab.parse_html(lab.render_html(spec))
    lists = [block for block in parsed.blocks if block.kind == "list"]
    assert len(lists) == 1
    assert len(lists[0].items) == 3


def test_cross_format_heading_agreement(
    doc: lab.ParsedDoc, spec: dict[str, object]
) -> None:
    pdf_headings = lab.heading_sequence(doc.blocks)
    markdown = lab.heading_sequence(lab.parse_markdown(lab.render_markdown(spec)).blocks)
    html = lab.heading_sequence(lab.parse_html(lab.render_html(spec)).blocks)
    assert lab.jaccard(pdf_headings, markdown) == 1.0
    assert lab.jaccard(pdf_headings, html) == 1.0


def test_cross_format_table_agreement(
    doc: lab.ParsedDoc, spec: dict[str, object]
) -> None:
    expected = expected_tables(spec)
    pdf_tables = lab.tables_from_blocks(doc.blocks)
    markdown_tables = lab.tables_from_blocks(
        lab.parse_markdown(lab.render_markdown(spec)).blocks
    )
    html_tables = lab.tables_from_blocks(lab.parse_html(lab.render_html(spec)).blocks)
    assert lab.table_cell_accuracy(pdf_tables, expected) == (27, 27)
    assert lab.table_cell_accuracy(markdown_tables, expected) == (27, 27)
    assert lab.table_cell_accuracy(html_tables, expected) == (27, 27)


# ---------------------------------------------------------------------------
# Chunk-ready output and retrieval
# ---------------------------------------------------------------------------


def test_chunks_carry_heading_path(doc: lab.ParsedDoc) -> None:
    chunks = lab.chunk_blocks(doc.blocks)
    assert chunks
    assert chunks[0].startswith("[Platform Reliability Handbook]")
    assert all(chunk.startswith("[") for chunk in chunks)
    assert any(" > " in chunk.split("\n", 1)[0] for chunk in chunks)


def test_table_chunks_are_not_split(doc: lab.ParsedDoc) -> None:
    chunks = lab.chunk_blocks(doc.blocks)
    severity_chunks = [chunk for chunk in chunks if "| SEV1 |" in chunk]
    quarter_chunks = [chunk for chunk in chunks if "| Q1 |" in chunk]
    assert len(severity_chunks) == 1
    assert "| SEV3 |" in severity_chunks[0]
    assert len(quarter_chunks) == 1
    assert "| Q4 |" in quarter_chunks[0]


def test_structured_retrieval_hits_all_queries(doc: lab.ParsedDoc) -> None:
    chunks = lab.chunk_blocks(doc.blocks)
    results = lab.evaluate_retrieval(chunks, lab.default_queries())
    assert all(bool(result["association"]) for result in results)


def test_naive_retrieval_misses_table_queries(naive: str) -> None:
    chunks = lab.chunk_fixed(naive)
    results = lab.evaluate_retrieval(chunks, lab.default_queries())
    table_results = results[:4]
    assert sum(1 for result in table_results if not result["association"]) >= 3


def test_chunk_fixed_covers_the_text(naive: str) -> None:
    chunks = lab.chunk_fixed(naive, max_chars=50)
    assert "".join(chunks) == naive


def test_bm25_ranks_the_relevant_document() -> None:
    index = lab.BM25(["alpha beta", "gamma delta"])
    assert index.rank("alpha")[0] == 0
    assert index.rank("gamma")[0] == 1


# ---------------------------------------------------------------------------
# OCR decision
# ---------------------------------------------------------------------------


def test_native_pdf_does_not_need_ocr(pdf: bytes) -> None:
    profile = lab.classify_pdf(pdf)
    assert profile.decision == "native_text"
    assert profile.pages == 2
    assert profile.text_chars > 1000
    assert profile.image_pages == 0


def test_scanned_pdf_needs_ocr() -> None:
    profile = lab.classify_pdf(lab.render_scanned_pdf())
    assert profile.decision == "needs_ocr"
    assert profile.text_chars == 0
    assert profile.image_pages == 1
    assert any("no extractable text" in reason for reason in profile.reasons)


def test_mixed_pdf_is_flagged_as_mixed() -> None:
    profile = lab.classify_pdf(lab.render_mixed_pdf())
    assert profile.decision == "mixed"
    assert profile.pages == 2
    assert profile.image_pages == 1
    assert profile.text_chars > 0


# ---------------------------------------------------------------------------
# Determinism and small helpers
# ---------------------------------------------------------------------------


def test_pdf_rendering_is_deterministic(spec: dict[str, object]) -> None:
    assert lab.render_handbook_pdf(spec) == lab.render_handbook_pdf(spec)


def test_chunking_is_deterministic(doc: lab.ParsedDoc) -> None:
    assert lab.chunk_blocks(doc.blocks) == lab.chunk_blocks(doc.blocks)


def test_wrap_text_respects_width() -> None:
    lines = lab.wrap_text("one two three four five six", 60, 10)
    assert all(len(line) <= 12 for line in lines)
    assert " ".join(lines) == "one two three four five six"


def test_render_table_shape() -> None:
    table = [["a", "b"], ["1", "2"], ["3", "4"]]
    rendered = lab.render_table(table)
    lines = rendered.splitlines()
    assert lines[0] == "| a | b |"
    assert lines[1] == "| --- | --- |"
    assert lines[2] == "| 1 | 2 |"
    assert len(lines) == 4


def test_pairwise_order_accuracy_perfect() -> None:
    assert lab.pairwise_order_accuracy("a b c", ["a", "b", "c"]) == 1.0


def test_association_distance_picks_nearest_occurrence() -> None:
    text = "SEV1 appears early. 15 minutes. SEV1 and 15 minutes together."
    distance = lab.association_distance(text, "SEV1", "15 minutes")
    assert distance is not None
    assert distance <= 12


def test_jaccard() -> None:
    assert lab.jaccard(["a", "b"], ["b", "c"]) == pytest.approx(1 / 3)
    assert lab.jaccard([], []) == 1.0
