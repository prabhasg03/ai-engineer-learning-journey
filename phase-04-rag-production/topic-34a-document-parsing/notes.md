# Topic 34a - Document parsing

**Phase:** 4 (RAG that survives production) · **Before:** Topics 24, 26
**Sources:** [Pinecone - chunking strategies](https://www.pinecone.io/learn/chunking-strategies/) · [Anthropic - contextual retrieval](https://www.anthropic.com/engineering/contextual-retrieval) · [Unstructured docs](https://docs.unstructured.io/) · [PyMuPDF docs](https://pymupdf.readthedocs.io/) · [LangChain - document loaders](https://docs.langchain.com/oss/python/integrations/document_loaders)
**Implementation:** [`implementation/parse_lab.py`](implementation/parse_lab.py) · **Tests:** [`implementation/test_parse_lab.py`](implementation/test_parse_lab.py) · **Recorded run:** [`implementation/parse_lab_cmd_output.txt`](implementation/parse_lab_cmd_output.txt)

**Done when:** you parse a real PDF with headings and a table into clean text plus structure, and name exactly what was lost in the conversion.

**Short answer:** parsing is not "get the text out". It is **get the text, the structure, and the provenance out, and know which of the three you dropped**. On the lab handbook, a naive extractor preserves every character (27/27 table cells are present somewhere) but recovers 0/27 table cells as cells, 0/6 headings, 4/4 boilerplate lines, and a reading order that scores 0.764 against the logical order. The structure-aware parser recovers 6/6 headings, 27/27 table cells, 3/3 list items, removes all repeated margin text, and scores 1.000 on reading order. The retrieval consequence is not subtle: BM25 association hit@1 is 0.375 for naive chunks and 1.000 for structured chunks. The characters were never the problem; the **relations between characters** were.

---

## 1. Why parsing is the first retrieval decision

A RAG system has many places to lose information. Parsing is the first, and it is the only one that happens **before** you have any chance to inspect the query. If the parser writes a table in column-major order, no embedder, reranker, or prompt can recover the row that says `SEV1 | 15 minutes | VP Engineering`. The relation is gone before the first embedding is computed.

The pipeline is:

```
bytes -> parser -> blocks -> chunker -> embeddings -> index
                  ^
                  this topic
```

Every later stage assumes the parser did three things:

1. **Text**: the characters, in the right order, with reasonable whitespace.
2. **Structure**: headings, paragraphs, lists, tables, and the reading order that connects them.
3. **Provenance**: page number, bounding box, block ID, parser version, and the source file hash.

Most production parsers return (1) and call it a day. The lab shows what that costs.

### 1.1 Garbage in, garbage ranked

Retrieval metrics are computed on chunks. A chunk is a slice of parser output. If the parser interleaves two columns, the chunk is a slice of an interleaved string, and BM25 or a dense encoder will happily rank it. The system does not know the text is nonsense. It only knows the query and the chunk.

The failure is especially dangerous because it is **silent**. A scanned page with no text layer produces an empty chunk; a table read column-by-column produces a chunk full of the right words in the wrong relations; a repeated header produces a chunk that matches every query about the company name. None of these raise an exception.

### 1.2 The three outputs, and which one teams forget

| Output | What it is | What it enables | What happens when it is missing |
|---|---|---|---|
| Text | Characters and whitespace | BM25, embeddings, citations | Empty or garbled retrieval |
| Structure | Headings, lists, tables, reading order | Section-aware chunks, table rows, filtered search | Plausible but semantically wrong chunks |
| Provenance | Page, bbox, block ID, parser version | Span citations, debugging, re-parsing | Citations cannot be verified; regressions cannot be traced |

The lab's structure-aware parser returns all three. The naive extractor returns only text, and even that is ordered by content-stream position rather than by reading order.

### 1.3 What "clean text" hides

A string can look clean and still be structurally false:

```
Severity SEV1 SEV2 SEV3 Response time 15 minutes 1 hour 1 business day
```

Every token is correct. A human reading it knows it is a table read down columns. A retriever does not. The string has no row boundaries, no header association, and no statement that `15 minutes` belongs to `SEV1`. It is text without structure, which is exactly the input a chunker is least able to fix.

---

## 2. Text extraction vs structure preservation

### 2.1 The extraction ladder

There are four levels of PDF extraction, and most libraries stop at level 2:

1. **Raw content stream**: text-showing operators (`Tj`, `TJ`, `'`, `"`) in stream order. This is what the PDF actually contains. It is not reading order.
2. **Positioned runs**: each run plus its text matrix coordinates. Now you can group by baseline and sort by x/y.
3. **Geometric layout**: rows, columns, reading order via XY-cut or a layout model. Now you can separate a two-column page from a single-column page.
4. **Structure model**: headings, paragraphs, lists, tables, captions, footnotes, with a hierarchy and provenance. This is what a chunker wants.

The lab implements level 4 for the subset of PDF it generates. PyMuPDF gives you level 2 directly (`page.get_text("dict")` returns blocks, lines, and spans with bounding boxes) and level 3-4 through `find_tables`, block classification, and your own heuristics. Unstructured gives you level 4 through `partition_pdf` with element types such as `Title`, `NarrativeText`, `ListItem`, and `Table`, plus metadata.

The syllabus source makes the same point from the chunking side: structural chunking is one of the four families (fixed, recursive, semantic, structural), and it only works if the parser preserved the structure the chunker is supposed to use.

### 2.2 Headings

A heading is a **visual promise**: "the text below belongs to this label". Losing it loses the cheap, high-value context that makes a chunk self-describing.

The lab's heuristic is deliberately simple:

```python
def is_heading(fragment, body_size):
    text = fragment.text.strip()
    if not text or len(text) > 90:
        return False
    return fragment.size >= body_size * 1.15 or (
        fragment.bold and fragment.size >= body_size * 1.05
    )
```

It works on the fixture because the document uses 22pt bold for the title, 14pt bold for section headings, and 10pt regular for body text. It would fail on:

- all-caps headings at body size,
- colored headings that are not bold and not larger,
- headings distinguished only by whitespace,
- numbered headings that also look like list items,
- headings that wrap across two lines,
- headings in a font whose size metadata is wrong.

The lab hit the numbered-heading problem directly. The first version of `is_heading` rejected anything that matched the list-item regex, so `1. Retention Policy` and `2. Incident Severity` were classified as list items. The test run showed `headings detected: 1/6` and `list items: 8`. Removing the list check fixed it because the size/bold test is a stronger signal than the numbering pattern. The lesson is general: **classification rules interact, and the order of the checks is part of the algorithm**.

Heading levels are assigned by ranking distinct heading sizes across the whole document, not per page. The first version computed levels per page, so page 2's 14pt headings became level 1. The test caught it. Global ranking gives title = level 1 and all sections = level 2, which is what a heading path wants.

### 2.3 Lists

Lists carry two things: the items, and the fact that they are a list. Flattening `- Hot storage: 30 days` into a paragraph loses the boundary between items, which makes a chunk that says "Hot storage 30 days Warm storage 90 days Cold archive 7 years" - readable, but harder to cite and harder to split.

The lab detects lists with:

```python
_LIST_RE = re.compile(r"^(?:[-*+]|\u2022)\s+|^\d+[.)]\s+")
```

and strips the marker before storing the item. It then groups consecutive list fragments into one `Block(kind="list", items=[...])`.

The hard part is not the regex. It is the interaction with headings. A numbered heading (`2. Incident Severity`) matches `^\d+[.)]\s+`. A numbered list item (`1. Rotate the key`) also matches. You need size, font, and context to tell them apart. The lab's rule is: if it passes the heading test, it is a heading; otherwise, if it matches the list regex, it is a list item. The list loop also stops when it sees a heading, so a list cannot swallow the next section.

Nested lists, ordered lists with roman numerals, and definition lists are not handled. That is a real loss; see section 8.

### 2.4 Tables

A table is a **two-dimensional relation** flattened into a one-dimensional stream. The parser has to recover:

- the cell grid (rows and columns),
- the header row (and sometimes a header column),
- row and column spans,
- captions and footnotes,
- the reading order of cells.

The lab's table detector looks for adjacent rows with at least three runs, similar x positions, and similar font size:

```python
candidates = [
    row for row in rows
    if len(row.runs) >= 3 and max(run.size for run in row.runs) <= body_size + 0.6
]
```

It groups consecutive candidates that are vertically close (<= 20pt) and x-aligned (<= 8pt), then builds a `Block(kind="table", rows=[...])`. On the fixture it recovers both tables exactly: 27/27 cells.

The lab deliberately writes tables **column by column**:

```python
for col, x in enumerate(x_positions):
    for row_index, row in enumerate(rows):
        page.text(x, top_y - row_index * row_gap, row[col], font, size)
```

This is not a contrived bug. Many PDF generators emit table text in the order the cells were created, which is often column-major. The naive extractor then reads all first-column cells, then all second-column cells, and the row relation is gone. The structure-aware parser does not care about stream order because it groups by coordinates.

### 2.5 Reading order

Reading order is the difference between a page and a document. The lab uses recursive **XY-cut**:

1. Find the largest clean horizontal gap (a band with no text).
2. Find the largest clean vertical gap (a column gutter with no text).
3. If the vertical gap dominates, split into left and right columns and recurse.
4. If the horizontal gap dominates, split into top and bottom and recurse.
5. Otherwise, sort by y descending and x ascending.

The dominance rule matters. On page 2 of the fixture, the column gutter is about 38pt and the gap between the two-column region and the full-width table/footnote is about 225pt. Splitting horizontally first is correct: read the columns, then the table and note. If you split vertically first, the footnote gets grouped with the left column and you read the footnote before the right column. The first version of the lab did exactly that, and the block order came out `h3, p3, h4, p4, note, h5, p5` - structurally plausible, logically wrong. The fix was to prefer the larger normalized gap, with a 1.5x bias toward vertical splits.

The measured result on page 2 is 1.000 pairwise order accuracy for the structured parse and 0.764 for the naive stream order. The naive text even contains the line `3. Data Residency 5. Quarterly Results` because both headings share a baseline. That is the two-column failure in one line: the parser joined two unrelated labels because they happened to be at the same y.

### 2.6 Headers and footers

Repeated margin text is noise that matches everything. The lab normalizes margin lines by lowercasing, collapsing whitespace, and replacing digits with `#`, then removes any normalized line that appears on at least two pages:

```python
def _norm_line(text):
    return re.sub(r"\d+", "#", " ".join(text.lower().split()))
```

The page numbers `Page 1 of 2` and `Page 2 of 2` both normalize to `page # of #`, so they are removed. The running header and the confidentiality footer are removed too. The lab removes **4 rows** because the footer and page number share a baseline and are grouped into one row; that row contains two logical lines. The naive text leaks all 4 strings (header, footer, page 1 number, page 2 number), while the structured text leaks none.

The danger is that a running header sometimes carries the section name (`Chapter 4 - Access Review`). Removing it is correct for boilerplate and wrong for context. The mitigation is to keep removed margin text in provenance (as `removed_boilerplate`) rather than deleting it, and to allow a per-document override when the running header is meaningful.

---

## 3. Native-text PDFs vs OCR

### 3.1 A PDF is a container, not a format

A PDF can contain:

- a text layer (fonts, glyphs, text-showing operators),
- raster images (scanned pages, screenshots),
- vector graphics (charts, rules),
- a mix of all three.

"PDF" tells you nothing about whether OCR is needed. A born-digital report has a text layer and needs no OCR. A scanned contract is one large image per page and needs OCR. A hybrid report has native text on some pages and scanned appendices on others.

The syllabus is explicit: **never assume every PDF needs OCR; machine-readable text needs none (per LR-0007)**. The lab encodes that rule as a classifier, not as a default.

### 3.2 The decision rule used in the lab

```python
if text_chars == 0 and image_pages > 0:
    decision = "needs_ocr"
elif image_pages > 0 and text_chars < 25 * pages:
    decision = "needs_ocr"
elif image_pages > 0:
    decision = "mixed"
else:
    decision = "native_text"
```

The thresholds are deliberately simple and deliberately visible. In production you would add:

- text density per page (characters per square inch),
- the ratio of image area to page area,
- whether the text layer is garbage (a common scan-with-hidden-OCR artifact),
- language and script detection,
- a sample OCR confidence check.

The lab's measured decisions:

| Fixture | Pages | Text chars | Image pages | Decision |
|---|---|---|---|---|
| Handbook PDF | 2 | 1268 | 0 | `native_text` |
| Scanned memo | 1 | 0 | 1 | `needs_ocr` |
| Mixed report | 2 | 74 | 1 | `mixed` |

### 3.3 What "mixed" means operationally

`mixed` is not a synonym for "OCR everything". It means: parse the text layer where it exists, OCR only the image pages, and keep the page-level decision in provenance. That way a citation can say "page 7, OCR" instead of pretending the whole document was native text.

The lab's mixed fixture has one native page and one image page. The classifier returns `mixed` with `image_pages=1`; the ingest pipeline should route page 2 to OCR and page 1 to the text extractor. Topic 34b builds the OCR side and measures its error modes.

### 3.4 The cost of getting the decision wrong

- **OCR everything**: you pay OCR latency and error rates on pages that already had perfect text. Tesseract on a clean text page is slower and less accurate than reading the text layer.
- **OCR nothing**: scanned pages become empty chunks. The retriever has no evidence, and the generator either abstains or hallucinates.
- **OCR silently**: you cannot tell whether a citation points at native text or OCR text, so you cannot audit OCR-specific errors.

The decision must be **per page**, recorded, and reversible. A re-parse with a better OCR model should be able to target only the pages that need it.

---

## 4. Why naive extraction destroys retrieval

### 4.1 Characters are preserved; relations are not

The lab's naive extractor is intentionally fair: it does not drop text. It walks the content stream in order, joins runs that share a baseline, and inserts a newline when the baseline changes. Every character in the PDF appears in the naive text. The measured cell-text recall is 27/27.

What it loses is the **relation between cells**. The table is emitted column by column, so the naive text looks like this:

```
Severity
SEV1
SEV2
SEV3
Response time
15 minutes
1 hour
1 business day
Escalation
VP Engineering
Director of SRE
Team lead
```

A reader can reconstruct the table with effort. A BM25 index cannot. The words `SEV1` and `15 minutes` are 29 characters apart in the naive text; in the structured table row `| SEV1 | 15 minutes | VP Engineering |` they are 7 characters apart. The lab uses a 20-character association window to make that difference visible.

### 4.2 The two-column interleave

Page 2 of the fixture is a two-column layout with a full-width table at the bottom. The naive text contains:

```
3. Data Residency 5. Quarterly Results
EU customer data stays in the Frankfurt Revenue is reported by quarter. Regional
region. US customer data stays in the totals are reconciled before publication.
Virginia region. Cross-region replication
requires written approval.
4. Access Review
Privileged access is reviewed every quarter.
...
```

Two headings share a line. Two unrelated paragraphs share a line. The left column's first paragraph is interleaved with the right column's first paragraph. This is not a rare PDF quirk; it is what happens whenever a generator emits text in object order rather than visual order.

The structured parse reads the left column to completion, then the right column, then the table and note. The pairwise order accuracy against the logical anchor sequence is 1.000. The naive text scores 0.764.

### 4.3 Boilerplate noise

The naive text includes the running header, the confidentiality footer, and both page numbers. The structured text includes none of them. The leak counts are 4/4 for naive and 0/4 for structured.

Boilerplate is not just wasted tokens. It is a **false match**: a query for "ACME Corp handbook" will match every page's header, and a query for "confidential" will match every footer. The noise is repeated, so it has high document frequency and low discriminative value, but it still consumes chunk space and can win a top-k slot in a small corpus.

### 4.4 Fixed chunking amplifies structure loss

The lab chunks both outputs at 420 characters. The naive text produces 4 chunks of lengths `[420, 420, 420, 66]`. The structured output produces 6 chunks of lengths `[112, 287, 391, 219, 215, 350]`.

The naive chunks are not aligned to anything. A chunk boundary can fall in the middle of `EU customer data stays in the Frankfurt`, which is exactly what happened: the top-1 naive chunk for the EU query does not contain `Frankfurt` at all, so even the "contains both anchor and answer" test fails. The structured chunk for section 3 is 219 characters and contains the whole paragraph.

This is the compounding failure:

```
bad reading order -> bad text -> fixed chunk boundary -> missing evidence
```

The structured chunker avoids it by starting a new chunk at a heading and keeping a table intact.

### 4.5 The measured retrieval gap

The lab asks 8 questions. The first four require a table cell association; the last four require a paragraph or heading. The BM25 top-1 result is scored two ways:

- **contains**: the chunk contains both the anchor and the answer somewhere.
- **association**: the anchor and answer are within a small window, i.e. the chunk preserves the relation.

| Query | Naive distance | Structured distance | Naive association | Structured association |
|---|---:|---:|---|---|
| response time for SEV1 | 29 | 7 | miss | hit |
| escalation for SEV2 | 83 | 16 | miss | hit |
| revenue for Q4 | 29 | 5 | miss | hit |
| revenue for Q2 | 23 | 5 | miss | hit |
| audit logs retained | 28 | 28 | hit | hit |
| EU customer data region | none (split chunk) | 30 | miss | hit |
| privileged access frequency | 30 | 30 | hit | hit |
| application logs retained | 51 | 51 | hit | hit |

Aggregate:

| Metric | Naive | Structured |
|---|---:|---:|
| association hit@1 | 0.375 | 1.000 |
| contains hit@1 | 0.875 | 1.000 |
| chunks | 4 | 6 |

The naive `contains` score is high because most of the text is somewhere in the top chunk. The association score is low because the table rows are not rows. This is the most important distinction in the topic: **co-occurrence is not grounding**. A chunk that contains `SEV1` and `15 minutes` in different columns is not evidence that SEV1 has a 15-minute response time.

---

## 5. The lab fixture and parser architecture

### 5.1 One handbook, three renderings

The fixture is a two-page "Platform Reliability Handbook" with:

- a title and subtitle,
- five sections with headings,
- one bulleted list (3 items),
- two tables (3x4 and 4x5 including headers),
- repeated header/footer/page-number lines,
- a two-column page with a full-width table below it.

The same logical document is rendered three ways:

- **PDF**: native text, column-major table emission, interleaved column text, Flate-compressed content streams.
- **Markdown**: headings, list, pipe tables.
- **HTML**: `h1`/`h2`, `p`, `ul`/`li`, `table`/`thead`/`tbody`/`tr`/`th`/`td`.

The cross-format check is a guard against overfitting the PDF parser. If the structure model only works on one rendering, it is a PDF trick, not a document model. The lab measures heading Jaccard 1.000 for PDF/Markdown and PDF/HTML, and 27/27 table cells for both.

### 5.2 The minimal PDF writer

The writer emits a valid PDF 1.7 file with:

- a catalog, a pages tree, and one page object per page,
- Helvetica, Helvetica-Bold, and Helvetica-Oblique font objects,
- Flate-compressed content streams,
- an Info dictionary with Title, Author, Creator, and CreationDate,
- an xref table and trailer.

Each text run is a separate `BT ... Tj ... ET` block:

```
BT /F1 10 Tf 1 0 0 1 72 700 Tm (Hello PDF) Tj ET
```

The table writer is deliberately column-major. The page-2 writer sorts the left and right column lines by `(-y, x)` and emits them interleaved. The image-only page uses an 8x8 DeviceGray image XObject and a `Do` operator.

The writer exists so the lab is offline and deterministic. It is not a general PDF generator. It does, however, exercise the parts of the format that matter for parsing: objects, streams, fonts, text matrices, and xref offsets.

### 5.3 The minimal PDF reader

The reader has four stages:

1. **Object scan**: find `N 0 obj ... endobj` bodies, split dictionaries from streams, inflate `/FlateDecode`.
2. **Page walk**: catalog -> pages tree -> page objects -> content streams and font maps.
3. **Content tokenizer**: numbers, names, literal strings (with escapes and octal), hex strings, arrays, dictionaries, and operators.
4. **Text-state interpreter**: `BT`/`ET`, `Tf`, `Tm`, `Td`, `TD`, `T*`, `TL`, `Tj`, `'`, `"`, `TJ`, and `Do`.

The interpreter records a `TextRun` for every string, with page, x, y, font, size, and a **global** sequence number. The global sequence is important: the first version reset the sequence per page, so `naive_text` sorted page 1 and page 2 runs by the same numbers and interleaved the entire document. The test `test_global_sequence_order_across_pages` pins the fix.

The reader is a teaching parser. It does not handle encrypted PDFs, object streams, cross-reference streams, Type0/CID fonts, font encodings beyond WinAnsi, or inline images. Those are exactly the cases where you should use PyMuPDF, pdfplumber, or Unstructured instead of writing your own.

### 5.4 Layout: rows, fragments, XY-cut

`group_rows` groups runs by baseline within 2.5pt. `Row.fragments` splits a row at horizontal gaps larger than 30pt, which separates columns and table cells. `xy_cut` recursively splits on the largest clean gap.

The fragment split is what makes the two-column page readable: the left and right runs at y=710 are in the same row, but their x gap is 258pt, so they become separate fragments and XY-cut can treat them as columns.

The table detector runs **before** XY-cut and consumes table rows, so table cells do not become layout fragments. The table block is re-inserted into the reading order by its y position. This two-pass design is simpler than trying to make XY-cut understand tables, and it keeps the table's row structure intact.

### 5.5 Structure detection

- **Body size**: the font size with the most characters. On the fixture, 10.0.
- **Heading**: size >= 1.15 * body or (bold and size >= 1.05 * body), text length <= 90.
- **Heading level**: rank distinct heading sizes globally, largest = 1.
- **List**: regex on `-`, `*`, `+`, bullet, or `N.` / `N)`, with a heading check to avoid swallowing numbered headings.
- **Table**: adjacent rows with >= 3 aligned runs at table font size.
- **Boilerplate**: normalized margin text repeated on >= 2 pages.

### 5.6 Chunk-ready serialization

`render_blocks` emits Markdown-like text:

```
## 2. Incident Severity
Severity is assigned by customer impact...
| Severity | Response time | Escalation |
| --- | --- | --- |
| SEV1 | 15 minutes | VP Engineering |
...
```

`chunk_blocks` adds a heading-path prefix and keeps tables intact:

```
[Platform Reliability Handbook > 2. Incident Severity]
## 2. Incident Severity
...
| SEV1 | 15 minutes | VP Engineering |
```

The path prefix is the poor man's version of Anthropic's contextual retrieval: instead of asking an LLM to write a chunk context, the parser supplies the structural context it already knows. Topic 34c extends this with LLM-generated context, but the structural prefix should come first because it is free, deterministic, and cannot hallucinate.

### 5.7 Tests

The test suite has 48 tests. It covers:

- PDF roundtrip, escaping, Flate decoding, metadata, multipage, global sequence,
- row grouping, fragment splitting, XY-cut single/two-column,
- table detection and cell accuracy,
- heading detection and levels, list detection, subtitle classification,
- boilerplate removal and naive leakage,
- reading order, table-cell association,
- Markdown/HTML parsing and cross-format agreement,
- chunk paths, table integrity, retrieval hit rates,
- OCR decisions, determinism, BM25, and helper functions.

The tests are the regression harness for the parser. A parser change that improves one document but breaks another should fail here before it reaches the index.

---

## 6. Measured results

Recorded run: `implementation/parse_lab_cmd_output.txt`.

### 6.1 Extraction

| Metric | Value |
|---|---:|
| pages | 2 |
| text runs | 58 |
| characters | 1268 |
| body font size | 10.0 |
| Title | Platform Reliability Handbook |
| Author | ACME Corp |

### 6.2 OCR decision

| Fixture | Decision | Pages | Text chars | Image pages |
|---|---|---:|---:|---:|
| Handbook | native_text | 2 | 1268 | 0 |
| Scanned memo | needs_ocr | 1 | 0 | 1 |
| Mixed report | mixed | 2 | 74 | 1 |

### 6.3 Structure recovery

| Metric | Structured | Naive |
|---|---:|---:|
| headings detected | 6/6 | 0/6 |
| heading order accuracy | 1.000 | n/a |
| table cells recovered | 27/27 | 0/27 |
| table cell text present | 27/27 | 27/27 |
| list items | 3 | n/a |
| boilerplate rows removed | 4 | 0 |
| boilerplate leaks | 0/4 | 4/4 |
| reading-order accuracy | 1.000 | 0.764 |
| characters | 1295 | 1326 |
| chunks at 420 chars | 6 | 4 |

### 6.4 Retrieval

| Metric | Naive | Structured |
|---|---:|---:|
| association hit@1 | 0.375 | 1.000 |
| contains hit@1 | 0.875 | 1.000 |

The gap between `contains` and `association` is the lab's central measurement. The naive text has the characters; the structured text has the relations.

### 6.5 Cross-format agreement

| Metric | PDF/Markdown | PDF/HTML |
|---|---:|---:|
| heading Jaccard | 1.000 | 1.000 |
| table cells | 27/27 | 27/27 |

### 6.6 What the lab does not prove

- It does not prove that the heuristics generalize to arbitrary PDFs. The fixture is small and the parser is tailored to it.
- It does not measure OCR quality; the scanned page is classified, not recognized. Topic 34b does that.
- It does not measure dense retrieval. BM25 is a stand-in for "does the chunk contain the relation", not a claim about embeddings.
- It does not handle merged cells, footnotes, captions, or multi-page tables.
- It does not compare against PyMuPDF, pdfplumber, or Unstructured. The production recommendation is to use one of those and keep this lab as a model of what to check.

---

## 7. The table problem in depth

### 7.1 Association vs co-occurrence

A table cell is meaningful only in its row and column. `15 minutes` is a duration; `SEV1` is a severity; the table says the duration belongs to the severity. If a chunk contains both strings but not the relation, a generator can still write a plausible sentence, and a citation checker can still find both strings in the source. The answer looks grounded and is not.

This is why the lab's retrieval metric uses an association window instead of a containment check. A window is a crude proxy for a relation, but it is enough to separate `| SEV1 | 15 minutes |` (distance 7) from a column-major dump (distance 29). In production, the better check is to retrieve the **row** as a structured object, not a string window.

### 7.2 Column-major emission

The fixture writes each column top-to-bottom, then the next column. This is a common generator behavior and a worst case for naive extraction. Row-major emission would make the naive text look like `Severity Response time Escalation SEV1 15 minutes VP Engineering ...`, which is still structurally poor but preserves adjacency. The lab deliberately chooses the harder case because production PDFs are not guaranteed to be row-major.

### 7.3 Header repetition

A table chunk should carry its header. If a table is split across chunks, each chunk needs the header row or the cells lose their column names. The lab keeps tables intact when they fit within the chunk budget; a large table would need row-group splitting with a repeated header. The production rule is:

```
never emit a table row without its header
```

The cost is duplicated header tokens. The benefit is that `15 minutes` always arrives with `Response time`.

### 7.4 Merged cells and spans

The lab's tables are simple grids. Real tables have:

- a header cell spanning three columns,
- a row label spanning two rows,
- multi-level headers (`Q1` over `Revenue` and `Margin`),
- footnotes attached to a cell,
- empty cells that are meaningful.

A parser that ignores spans will duplicate the spanning value or leave it blank. A retrieval system that treats each cell independently will lose the span relation. The production approach is to serialize the table as a list of records with column names, not as a grid of strings:

```json
{"severity": "SEV1", "response_time": "15 minutes", "escalation": "VP Engineering"}
```

That record is what a citation can point at and what a generator can quote.

### 7.5 Serialization choices

| Format | Strength | Weakness |
|---|---|---|
| Markdown table | Human-readable, LLM-friendly | No spans, escaping issues with `|` |
| JSON records | Explicit column names, easy to filter | More tokens, needs schema |
| HTML table | Spans and headers expressible | Verbose, parser needed at read time |
| CSV | Compact, universal | No header semantics beyond the first row |

The lab uses Markdown because it is readable in the recorded output and the LLM can parse it. For a production table index, JSON records plus a rendered Markdown view is a better pair: records for retrieval and filtering, Markdown for the prompt and the citation.

### 7.6 Table retrieval is a different problem

A table query is often a **lookup**: "What is the response time for SEV1?" The best retrieval unit is the row, not the chunk. Topic 34h takes this further with multimodal table patches. For text-only RAG, the minimum is:

1. Detect the table.
2. Extract header + rows.
3. Serialize each row with its header.
4. Index rows (or row groups) as their own chunks.
5. Cite the row and the table's source page.

The lab stops at step 3. It shows why steps 1-3 are necessary before step 4 can work.

---

## 8. Failure modes and mitigations

### 8.1 Correct text, wrong order

**Symptom:** the extracted string contains every word, but sentences from different columns are interleaved.

**Cause:** the parser follows content-stream order instead of visual order. PDFs have no required relationship between object order and reading order.

**Lab evidence:** the naive page-2 text contains `3. Data Residency 5. Quarterly Results` and `EU customer data stays in the Frankfurt Revenue is reported by quarter. Regional`.

**Mitigation:** group by baseline, split rows at large horizontal gaps, and run XY-cut or a layout model. Validate with a two-column golden document.

### 8.2 Heading heuristics that do not transfer

**Symptom:** headings are missed or every bold line becomes a heading.

**Cause:** font size and boldness are proxies. All-caps headings, colored headings, headings at body size, and headings in unusual fonts break the proxy.

**Lab evidence:** the first parser version detected 1/6 headings because numbered headings were rejected as list items. The fix was to let the size/bold test win over the numbering regex.

**Mitigation:** combine signals (size, weight, color, whitespace, numbering, position), learn a threshold from a labeled sample, and store the confidence. Never make a single heuristic the only gate.

### 8.3 Numbered headings vs ordered lists

**Symptom:** `2. Incident Severity` becomes a list item and the section loses its heading.

**Cause:** `^\d+[.)]\s+` matches both. The regex has no context.

**Lab evidence:** the first run reported `list items: 8` instead of 3 and `headings detected: 1/6`.

**Mitigation:** classify headings before lists; stop a list at a heading; use font size and vertical spacing as tie-breakers; keep a per-document outline if available.

### 8.4 Table false positives

**Symptom:** a two-column paragraph is detected as a table, or a table is missed because its columns are not x-aligned.

**Cause:** table detection is a clustering problem with no schema. Multi-column text can look like aligned cells; rotated tables, merged cells, and scanned tables can look like prose.

**Lab evidence:** the fixture's table rows have three runs at stable x positions and a distinct font size, so the detector is exact (27/27). The lab does not test a false positive; that is a gap.

**Mitigation:** require a header row, consistent column count, and a minimum number of rows; cross-check with a library table finder (`PyMuPDF.find_tables`, pdfplumber, Unstructured); store table confidence; route low-confidence tables to human review.

### 8.5 Boilerplate removal deletes context

**Symptom:** the running header `Chapter 4 - Access Review` is removed, and the chunks in that chapter no longer say which chapter they belong to.

**Cause:** repetition is a good boilerplate signal but a bad semantic signal. A running header can be both repeated and meaningful.

**Lab evidence:** the fixture's header is pure noise, so removing it is correct. The risk is not visible in the fixture.

**Mitigation:** keep removed margin text in provenance; allow a per-document "keep running headers" flag; if a running header changes per section, treat it as a section label rather than boilerplate.

### 8.6 Hyphenation, ligatures, and encoding

**Symptom:** `recom- mendation` stays split; `fi` becomes a single ligature glyph; curly quotes become `?`.

**Cause:** PDF text extraction returns glyphs, not normalized Unicode. Line-end hyphenation is a layout artifact.

**Lab evidence:** the fixture uses ASCII and WinAnsi, so it does not exercise these failures.

**Mitigation:** de-hyphenate at line ends with a dictionary or a conservative rule; normalize Unicode (NFKC) after extraction; keep the raw text for citation offsets; test with a document that uses ligatures and smart quotes.

### 8.7 Footnotes, captions, and cross-references

**Symptom:** a table caption is a separate paragraph with no link to the table; a footnote is a chunk of its own; "see section 4" is unresolved.

**Cause:** these are **relations**, not text. A parser that only extracts blocks loses them.

**Lab evidence:** the fixture has no captions or footnotes. The lab lists them in `LOSSES` rather than pretending to handle them.

**Mitigation:** detect caption patterns (`Table N`, `Figure N`), attach them to the nearest table/figure by position; keep footnote markers and resolve them to footnote blocks; resolve cross-references at ingest or at answer time.

### 8.8 Scanned pages silently empty

**Symptom:** a PDF parses successfully with zero chunks for some pages.

**Cause:** the page is an image. Text extraction returns nothing, and nothing raises an error.

**Lab evidence:** the scanned fixture returns `needs_ocr` with `text_chars=0` and `image_pages=1`.

**Mitigation:** classify every page; fail the ingest job or route to OCR when text density is below a threshold; never let an empty page become a silent gap in the index.

### 8.9 Parser version drift

**Symptom:** the same document produces different chunks after a library upgrade.

**Cause:** parsers change heuristics, table detection, and Unicode normalization between versions.

**Mitigation:** record parser name and version in provenance; pin versions; re-parse a golden set on upgrade; diff chunk counts, heading sequences, and table cells before accepting the new version.

### 8.10 Single-parser monoculture

**Symptom:** one parser's blind spot becomes the system's blind spot.

**Cause:** every parser has a different failure profile. PyMuPDF is strong on text and positions; pdfplumber is strong on tables; Unstructured is strong on element types; Tesseract is necessary for scans.

**Mitigation:** use a primary parser plus a fallback for low-confidence pages; compare outputs on a sample; keep the raw bytes so you can re-parse with a different tool.

---

## 9. Production architecture

### 9.1 Ingest stages

```
upload -> virus/type check -> page classifier -> parser -> structure model
       -> quality gate -> chunker -> metadata enrichment -> embed -> index
```

Each stage should be idempotent and keyed by `(content_hash, parser_version, config_hash)`. A re-run should reuse cached output unless the key changes.

### 9.2 Parser selection by MIME type

| Input | Primary | Fallback |
|---|---|---|
| Native PDF | PyMuPDF (`get_text("dict")`, `find_tables`) | pdfplumber, Unstructured |
| Scanned PDF | OCR (Tesseract via PyMuPDF or a hosted OCR) | hosted document AI |
| DOCX | python-docx / Unstructured | LibreOffice conversion to PDF |
| HTML | trafilatura / BeautifulSoup / Unstructured | readability heuristics |
| Markdown | markdown-it / mistune | regex fallback |
| Images | OCR (34b) | multimodal model (34h) |

The parser is a **policy**, not a hard-coded call. The policy should be visible, testable, and versioned.

### 9.3 Quality gates

Before a document enters the index, check:

- characters per page (too low -> OCR or parse failure),
- text density per page area (a page of sparse text may be a cover or a scan),
- heading count and heading depth (a 100-page manual with zero headings is suspicious),
- table count versus a sample (a financial report with zero tables is suspicious),
- duplicate boilerplate ratio (too high -> margin removal failed),
- language detection confidence,
- encoding replacement-character rate.

A failed gate should route to **quarantine**, not silently index. The quarantine queue is where human review and parser fixes come from.

### 9.4 Provenance record

Every chunk should carry:

```json
{
  "doc_id": "handbook-v3.2",
  "content_hash": "sha256:...",
  "page": 2,
  "bbox": [72, 430, 550, 486],
  "block_id": "p2-b7",
  "block_type": "table_row",
  "heading_path": ["Platform Reliability Handbook", "5. Quarterly Results"],
  "parser": "pymupdf",
  "parser_version": "1.24.0",
  "ocr": false
}
```

This is what makes citations (34), filtering (33), and re-parsing possible. Without it, a citation can only say "somewhere in the document".

### 9.5 Caching parsed output

Parse once, cache the structured output (JSON blocks + text + provenance). Key on:

```
content_hash + parser_name + parser_version + config_hash + ocr_model_version
```

Cache the **structured** output, not just the text. Re-chunking with a new chunker should not require re-parsing.

### 9.6 Human review

Use review for:

- low-confidence tables,
- documents with zero headings,
- pages with text density near the OCR threshold,
- new document types,
- parser upgrades on a golden set.

Review should be **targeted**: show the page image, the extracted blocks, and the diff against the previous parser. A reviewer who has to read the whole document will not do it.

### 9.7 Observability

Track per parser version and document type:

- pages parsed, pages quarantined, pages OCR'd,
- characters per page distribution,
- heading/table/list counts,
- boilerplate removal rate,
- chunk count and chunk size distribution,
- retrieval hit@k on a golden query set,
- citation validity rate (34),
- re-parse diff rate after upgrades.

The retrieval metrics are the ones that connect parsing to product outcomes. A parser change that increases chunk count but decreases hit@1 is a regression, even if the text looks cleaner.

### 9.8 Re-parsing and versioning

Keep the original bytes. When a parser or OCR model improves:

1. Re-parse a stratified sample (by document type, age, scan quality).
2. Compare headings, tables, chunk counts, and retrieval metrics.
3. If better, re-parse the full corpus in the background.
4. Keep both versions until the new index is validated; switch atomically.

Parsing is not a one-time migration. It is a versioned pipeline.

### 9.9 Security

PDFs are untrusted input. A parser can be attacked with:

- zip bombs / decompression bombs,
- malformed xref tables,
- huge page counts,
- embedded JavaScript or launch actions,
- font parsing exploits.

Run parsers in a sandbox with CPU/memory/time limits, disable JavaScript, and never execute embedded content. The lab's parser is not hardened; it is a teaching tool.

---

## 10. Production checklist

### 10.1 Before ingest

- [ ] MIME type is verified from bytes, not just the extension.
- [ ] File size, page count, and decompression ratio are bounded.
- [ ] The document is scanned for malware.
- [ ] The parser policy for this MIME type is explicit and versioned.

### 10.2 Parsing

- [ ] Native vs scanned vs mixed is decided per page.
- [ ] OCR is applied only where needed.
- [ ] Text extraction preserves page numbers and bounding boxes.
- [ ] Reading order is validated on at least one multi-column document.
- [ ] Hyphenation, ligatures, and Unicode normalization are handled.
- [ ] Parser name and version are recorded.

### 10.3 Structure

- [ ] Headings are detected with levels and a heading path.
- [ ] Lists are detected and items are separated.
- [ ] Tables are detected with headers and rows.
- [ ] Table rows are serialized with their headers.
- [ ] Running headers/footers are removed or explicitly kept.
- [ ] Captions and footnotes are either linked or marked as losses.
- [ ] A golden set measures heading/table/list accuracy.

### 10.4 Chunk-ready output

- [ ] Chunks start at structural boundaries where possible.
- [ ] Each chunk carries its heading path.
- [ ] Tables are not split without a repeated header.
- [ ] Boilerplate is not in the chunk text.
- [ ] Every chunk has provenance (page, bbox, block ID).
- [ ] Chunk size distribution is measured, not assumed.

### 10.5 Operations

- [ ] Parsed output is cached by content hash + parser version.
- [ ] Quality gates route failures to quarantine.
- [ ] Low-confidence tables and zero-heading documents are reviewable.
- [ ] Retrieval hit@k is tracked per parser version.
- [ ] Re-parsing is possible without re-uploading the source.
- [ ] Parser upgrades are diffed on a golden set before rollout.

---

## 11. How this lands in Project 1

Project 1 currently chunks text. The parser is the missing layer between the file and `chunk_text`.

Concrete changes:

1. **Add a `DocumentParser` interface** in `src/sourceline/domain/parsing.py`:
   - `parse(bytes, mime_type) -> ParsedDocument`
   - `ParsedDocument` holds blocks, pages, and provenance.
2. **Add a block model**: `Heading`, `Paragraph`, `ListBlock`, `TableBlock`, each with page/bbox.
3. **Implement a PyMuPDF adapter** for native PDFs and a Tesseract adapter for scanned pages (34b).
4. **Replace the current chunker input** with `list[Block]`; chunk by heading path and keep tables intact.
5. **Add heading path to chunk metadata**; use it in the citation payload (34) and in filtering (33).
6. **Add a quality gate** before embedding: characters per page, heading count, table count.
7. **Add a golden set** of 10-20 documents with expected headings/tables; run it in CI.
8. **Record parser version** in the chunk metadata so a re-parse is traceable.

The lab's `parse_lab.py` is a reference for the block model and the metrics, not a dependency. Project 1 should use a real parser (PyMuPDF/pdfplumber/Unstructured) and keep the lab's checks: heading recall, table cell accuracy, reading order, boilerplate leakage, and retrieval hit@1.

---

## 12. Exercises

1. **Parse one PDF two ways (the syllabus exercise).** Use PyMuPDF `get_text("text")` and `get_text("dict")` on a real PDF with headings and a table. Compare the chunk-ready output. Name every heading, table cell, and reading-order relation that the naive path lost.
2. **Add a merged-cell table.** Extend the fixture with a header cell that spans two columns. Measure what the detector does. Then serialize the table as JSON records and show how the span is represented.
3. **Two-column academic paper.** Parse a two-column PDF with a full-width figure. Compare stream order, XY-cut, and a layout model. Measure pairwise order accuracy against a hand-labeled block order.
4. **Scanned page.** Take a scanned page with a clean text version. Run OCR (34b) and diff character error rate, word error rate, and retrieval hit@1 against the native text.
5. **Golden set.** Build 20 documents with expected headings, tables, and reading order. Turn the lab's metrics into a CI gate. Break one parser setting and show which metric catches it.
6. **Chunk-ready diff.** Run BM25 and a dense retriever on naive vs structured chunks for 20 queries. Report hit@1, MRR, and the association metric. Explain any query where structure does not help.
7. **Captions and footnotes.** Add a table caption and a footnote to the fixture. Show what the parser does today, then design the relation record that would fix it.
8. **Parser upgrade diff.** Pin two versions of PyMuPDF (or pdfplumber), parse the same corpus, and diff headings, tables, and chunk counts. Decide whether the upgrade is safe.

---

## 13. Syllabus mapping

| Syllabus bullet | Where it is covered | Lab evidence |
|---|---|---|
| Text extraction vs structure preservation: headings, tables, lists, reading order | Sections 2, 5, 7 | 6/6 headings, 27/27 table cells, 3/3 list items, reading order 1.000 |
| Native-text PDFs vs what needs OCR; never assume every PDF needs OCR | Section 3 | native_text / needs_ocr / mixed decisions |
| Table and header handling: why naive extraction destroys retrieval | Sections 4, 7 | 0/27 cells as cells; 27/27 text present; association 0.375 vs 1.000 |
| Exercise: parse one PDF two ways and compare chunk-ready output | Sections 4, 6, 12 | naive vs structured chars, chunks, retrieval table |

**Done when evidence:** the lab parses a two-page PDF with five headings, a list, and two tables into a structured block model; it names the losses (spans, captions, footnotes, cross-references, images, complex layouts, OCR); and it shows the retrieval cost of skipping the structure with a measured hit@1 gap.

---

## 14. Sources and what was taken from each

### Pinecone - chunking strategies

The chunking survey frames fixed, recursive, semantic, and structural chunking as different ways to choose boundaries. The relevant point for this topic is that **structural chunking depends on a parser that preserved structure**. If the parser flattens headings and tables, the chunker cannot use them. The lab's heading-path chunks and intact tables are the structural case.

### Anthropic - contextual retrieval

Contextual retrieval prepends chunk-specific context before embedding. The lab's heading-path prefix (`[Handbook > Section]`) is the deterministic, parser-supplied subset of that idea. The source's broader lesson is that context at ingest improves retrieval; the parser is the cheapest source of true context because it does not need a model call and cannot hallucinate.

### Unstructured docs

Unstructured's `partition_pdf` returns typed elements (`Title`, `NarrativeText`, `ListItem`, `Table`, etc.) with metadata, and its `hi_res` strategy uses layout detection and OCR. The lab's `Block` model mirrors that shape: a block has a kind, content, page, and position. The source also reinforces the native-vs-OCR distinction: OCR is a strategy, not a default.

### PyMuPDF docs

PyMuPDF exposes text as blocks -> lines -> spans with bounding boxes, plus table finding and OCR integration. The lab's `TextRun`/`Row`/`Fragment` hierarchy is a simplified version of that model. The production recommendation is to use PyMuPDF for native text and positions rather than writing a PDF tokenizer.

### LangChain - document loaders

LangChain loaders return `Document(page_content, metadata)`. The metadata convention (source, page, file type) is the minimum provenance a RAG system needs. The lab's `ParsedDoc.info` and per-block page/position are a smaller version of the same contract. The parent-document retriever docs (34d) build on the idea that the parsed unit and the retrieved unit can differ.

### PDF specification (general knowledge)

The lab's writer/reader use the PDF object model, content streams, text matrices, and FlateDecode. The implementation is a teaching subset, not a compliance claim.

### The implementation

`parse_lab.py` is the source for every measured number in this note. `test_parse_lab.py` is the regression harness. The recorded run is `parse_lab_cmd_output.txt`.

---

## 15. One-paragraph summary

Document parsing is the stage where a RAG system decides what it is allowed to retrieve. The lab makes the decision visible: a naive extractor keeps every character (27/27 table cells present) but loses the relations that make the characters meaningful (0/27 cells as cells, 0/6 headings, 4/4 boilerplate leaks, reading order 0.764), and the retrieval cost is a drop from 1.000 to 0.375 association hit@1. A structure-aware parser recovers headings, lists, tables, reading order, and provenance, and keeps tables intact through chunking. The production rule is not "use a better parser"; it is "make the parser's outputs explicit, measured, and versioned": classify native vs scanned vs mixed per page, preserve page/bbox/block provenance, gate low-quality documents to quarantine, cache structured output, and track retrieval metrics across parser versions. The rest of Phase 4 builds on this layer: OCR (34b) handles the pages the parser cannot read, metadata enrichment (34c) attaches the fields filtering and citations need, parent-child retrieval (34d) separates the matching unit from the answer unit, and multimodal RAG (34h) extends the same block model to images and table patches.

