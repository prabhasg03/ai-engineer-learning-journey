# Topic 34b - OCR

> Phase 4, topic 34b. Before: 34a. Sources: Tesseract user manual, PyMuPDF OCR
> guide. Lab: `implementation/ocr_lab.py`, tests: `implementation/test_ocr_lab.py`,
> recorded run: `implementation/ocr_lab_cmd_output.txt`.
>
> The lab uses a deterministic 5x7 bitmap font and a template matcher, not
> Tesseract. That is deliberate: the point is to make OCR failure modes
> measurable and repeatable, then map them onto what a real engine does.

## 1. Why OCR is a retrieval problem

OCR is usually framed as a vision task: take pixels, produce text. In a RAG
system it is an **ingest decision** with retrieval consequences. Every character
the engine gets wrong becomes a token the index does not contain. Every reading
order mistake becomes a chunk where the anchor and the answer no longer sit
together. Every silently accepted low-confidence page becomes a confident wrong
answer downstream.

The lab makes three claims concrete:

1. OCR is only needed for some pages. Running it on a native-text PDF is slower
   and can be worse than extracting the text layer.
2. OCR errors are not uniformly distributed. Visual confusions, segmentation
   mistakes, and reading-order loss damage retrieval in different ways.
3. Page-level caching changes the economics of OCR more than a faster engine
   does, because most pages in a re-ingest cycle have not changed.

### 1.1 The ingest chain

```
PDF/image
  -> rasterize (DPI)
  -> preprocess (grayscale, binarize, deskew, denoise)
  -> layout analysis (regions, columns, tables)
  -> line/word segmentation
  -> recognition (LSTM / template / VLM)
  -> postprocess (dictionary, language model, spacing)
  -> text + boxes + confidence + layout
  -> structure recovery (34a)
  -> chunking (29) -> metadata (34c) -> index
```

OCR is not one step. Most production incidents blamed on "bad OCR" are actually
bad rasterization, bad layout analysis, or a bad decision about which pages to
OCR at all.

### 1.2 What OCR should emit

A useful OCR result is not a string. It is a record:

- text, with page/block/line/word boundaries;
- bounding boxes in page coordinates;
- per-word confidence;
- detected language and script;
- engine name and version, DPI, page segmentation mode;
- a content hash and a parser/OCR pipeline version.

Without boxes and confidence you cannot ground citations (34), filter bad pages,
or re-run one region. Without version fields you cannot invalidate a cache when
the engine changes.

## 2. When OCR applies

The first rule from 34a and the syllabus (LR-0007) is: **never assume every PDF
needs OCR**. A PDF is a container. It may contain:

- a real text layer (born-digital);
- an image of text with no text layer (scanned);
- a text layer plus page images (hybrid, common in exports and redlines);
- a text layer that is present but useless (broken encoding, invisible text,
  one glyph per line, or a watermark-only layer).

### 2.1 The decision gate used in the lab

`ocr_decision(text_chars, image_pages, pages, native_threshold=100)` returns:

| text chars | image pages | decision | reason |
|---:|---:|---|---|
| 1268 | 0 | `native_text` | text layer present |
| 0 | 1 | `needs_ocr` | no extractable text, image-only page(s) |
| 74 | 1 | `mixed` | native text present, image page(s) still need OCR |
| 40 | 0 | `review` | text layer too thin to trust |
| 0 | 1 | `needs_ocr` | no text layer |
| 0 | 0 | `reject` | empty document |

These are the same profiles measured in 34a: native 2 pages / 1268 chars / 0
image pages; scanned 1 page / 0 chars / 1 image page; mixed 2 pages / 74 chars /
1 image page. The lab prints exactly those numbers.

The threshold is a policy, not a law. A 100-character title page with no images
is legitimately `native_text`; a 90-character page in the middle of a 300-page
manual is suspicious and should be reviewed. Tune the threshold per collection
and log the decision for every page.

### 2.2 Signals that a text layer is lying

- Characters per page far below the collection median.
- A very high ratio of non-alphanumeric characters.
- Text present but every glyph has the same font and size.
- Text outside the visible page box (invisible OCR layer from an earlier tool).
- One text run per line with no spaces.
- A single repeated string on every page (watermark).
- Extraction succeeds but the text is mojibake (`Ã©`, `ï¿½`, private-use
  glyphs).

If any of these hold, a text layer is not proof that OCR is unnecessary. Compare
a rendered page image with the extracted text on a sample of pages.

### 2.3 Mixed documents

A mixed PDF needs page-level decisions, not document-level ones. Extract native
text where it exists and OCR only the image pages. Then merge with a stable page
order and one provenance record per page. Do not run OCR over the whole document
because one page is scanned: you will overwrite a perfect text layer with an
imperfect recognition.

### 2.4 The cost of the wrong decision

For a 300-DPI page, native text extraction is on the order of milliseconds;
Tesseract OCR is on the order of one second. The lab models 45 ms/page for text
extraction and 1800 ms/page for OCR, a 40x difference. Running OCR on
born-digital pages buys nothing and adds recognition errors. The reverse mistake
is worse: indexing an image-only page as empty text makes it invisible to
retrieval forever.

## 3. The OCR pipeline in detail

### 3.1 Rasterization

DPI is the single most consequential preprocessing choice.

- 300 DPI is the default for body text.
- 200 DPI is workable for large print, but small fonts and thin strokes suffer.
- 400 DPI helps small footnotes and dense tables, at roughly quadratic pixel
  cost.
- Below 150 DPI, character confusions rise sharply and segmentation breaks.

Rasterize from the page, not from a thumbnail. If the PDF page has a rotation,
apply it before OCR. If the page is a photo with perspective, deskew and
rectify; Tesseract's layout analysis assumes an upright page.

### 3.2 Preprocessing

Typical steps, in order:

1. Convert to grayscale.
2. Denoise (median or conservative dust removal).
3. Binarize (Otsu, Sauvola, or adaptive threshold).
4. Deskew (Hough transform or projection profile).
5. Remove page borders and scanner edges.
6. Optionally remove background texture and show-through.

The lab models denoising with `denoise`: an ink pixel with no 4-connected ink
neighbour is dust; a background pixel with four 4-connected ink neighbours is a
pinhole. This preserves the 2-pixel diagonals of the bitmap font that a 3x3
majority filter destroys. At noise 0.001 the template OCR is exact; at 0.015 the
CER rises to 0.042.

Over-processing is real. Aggressive binarization erodes thin serifs, joins
touching characters, and deletes punctuation. Keep the grayscale image and the
binarized image; when a page fails a quality gate, re-run with different
parameters.

### 3.3 Layout analysis

Tesseract's page segmentation mode (`--psm`) controls how much layout structure
the engine assumes:

| PSM | Meaning | Typical use |
|---:|---|---|
| 0 | orientation and script detection only | diagnostics |
| 1 | automatic with OSD | mixed orientation |
| 3 | fully automatic, no OSD | default documents |
| 4 | single column of variable-size text | one-column pages |
| 6 | single uniform block of text | crops, labels |
| 7 | single text line | line crops |
| 8 | single word | word crops |
| 11 | sparse text, no order assumptions | forms, screenshots |
| 12 | sparse text with OSD | sparse + rotation |
| 13 | raw line, no specific order | debugging |

PSM 3 is a reasonable default, but it is not a layout model. It will interleave
columns, merge headers into body text, and flatten tables. For two-column
documents, either use a layout-aware parser first (34a) and OCR each region, or
use a model trained for document layout.

### 3.4 Segmentation

After layout, the engine finds lines and words:

- horizontal projection finds text lines;
- vertical projection or connected components find words/characters;
- touching characters require splitting;
- broken characters require merging.

The lab's `ink_bands` is a horizontal projection with a threshold of two ink
pixels per row. `column_groups` is a vertical projection inside a line band. The
character gap threshold (more than 8 blank pixels means a space) is a crude but
effective proxy for word boundaries in a fixed-pitch fixture.

### 3.5 Recognition

Modern Tesseract (4.x/5.x) uses an LSTM line recognizer by default (`--oem 1`).
It does not classify isolated glyphs; it reads a line and uses context. That is
why it handles touching characters and degraded print better than a per-glyph
classifier, and why a line-level error can change several words at once.

The lab does the opposite: a per-glyph template matcher. That is useful for
teaching segmentation and confusion, but it is not a model of Tesseract's
contextual recovery. The lab therefore layers a documented confusion model on
top of perfect template recognition, so the measured retrieval damage comes from
the error model, not from the toy recognizer.

### 3.6 Postprocessing

Common postprocessing:

- dictionary correction (`user_words`, language dictionaries);
- character whitelist for IDs and amounts (`tessedit_char_whitelist`);
- pattern replacement for dates, currency, and IDs;
- space normalization around punctuation;
- dehyphenation across line breaks;
- language-model rescoring.

Postprocessing can fix `1S` to `IS`, but it can also "fix" a correct serial
number into a wrong word. Keep the raw text and the corrected text; use the raw
text for audit and the corrected text for retrieval.

### 3.7 Confidence

Tesseract emits per-word confidence in TSV and hOCR. It is a 0-100 score, not a
calibrated probability. Useful policies:

- flag words below 60 for review;
- quarantine pages whose mean word confidence is below 75;
- never let a low-confidence page silently enter the index as if it were clean;
- store confidence next to the text so retrieval can down-rank or annotate.

The lab's template confidence (`1 - distance/35`) is only a distance score. It is
not comparable to Tesseract confidence and is not calibrated.

## 4. OCR error modes

### 4.1 Character confusion

Visually similar glyphs are the canonical failure:

| Confusion | Common cause |
|---|---|
| O / 0 / Q / D | round glyphs, font weight, low DPI |
| I / 1 / l / L | vertical strokes, sans-serif fonts |
| S / 5 | open curves |
| B / 8 | double bowls |
| Z / 2 | diagonals |
| G / 6 | closed bowls |
| A / 4 | triangular counters |
| E / 3 | horizontal bars |
| M / N | vertical stroke count |
| R / P | closed vs open bowl |
| U / V | curved vs straight bottom |
| T / 7 | top bar |
| 9 / 4 | loop and stem |

The lab's `CONFUSIONS` table encodes these pairs. At a 4% error rate the measured
breakdown is 9 substitutions, 2 insertions, 4 deletions, and all 9 substitutions
are in the confusion table. At 8% the breakdown grows to 14 substitutions, 8
insertions, 6 deletions, and the CER reaches 0.108.

Character confusion is not random noise. It is biased by font, language, and
context. A model that assumes uniform random substitution will underestimate
errors in numeric fields and overestimate them in prose. For IDs, amounts, and
dates, use a restricted alphabet and checksum-style validation.

### 4.2 Segmentation errors

- A broken glyph becomes two characters (`N` -> `B4` in an over-eroded image).
- Two touching glyphs become one (`rn` -> `m`).
- A punctuation mark becomes a letter (a period stretched into a 5x7 block can
  match `B`).
- A speck becomes a phantom character.
- A descender is cut off, turning `g` into `a`.

Segmentation errors are often worse than substitutions because they change token
counts. Insertions and deletions break exact matching, BM25 term frequencies, and
citation offsets.

The lab's `match_glyph` originally stretched every crop to 5x7, so a 4x4 period
became a solid block and matched `B`. The fix was to classify tiny components by
position and aspect ratio before template matching. Real engines solve this with
context and language models; the lesson is that **normalization without geometry
is a bug**.

### 4.3 Word-boundary loss

OCR often inserts or deletes spaces:

- `INCIDENT` -> `IN CIDENT`;
- `15 MINUTES` -> `15MINUTES`;
- `AUDIT LOGS` -> `AUDITLOGS`.

Token-based retrieval then misses the term entirely. This is why CER can look
acceptable while WER and retrieval collapse. In the lab, at 4% confusion, CER is
0.058 but WER is 0.333: the same character error rate costs roughly six times
more at word level.

### 4.4 Layout loss and fake reading order

This is the most damaging error for RAG and the least visible in CER/WER.

A scanline reader on a two-column page returns:

```
INCIDENT SEVERITY POLICY RETENTION POLICY
SEV1 RESPONSE TIME IS APPLICATION LOGS ARE
15 MINUTES. SEV2 IS KEPT 90 DAYS.
...
```

Every character is plausible. The text looks clean. But statements from
different sections are now adjacent. The reading order is fake: it is a
row-major traversal of a page whose logical order is column-major.

The lab measures:

- overall pairwise order accuracy: column-aware 1.000, scanline 0.769;
- cross-column order accuracy: column-aware 1.000, scanline 0.571.

The overall number is forgiving because within-column pairs stay in order. The
cross-column number shows the actual damage: 43% of left-before-right pairs are
inverted.

### 4.5 Tables

OCR flattens tables into lines of text. A table like:

```
SEV1   15 minutes   PagerDuty
SEV2   60 minutes   Director of SRE
```

becomes `SEV1 15 minutes PagerDuty SEV2 60 minutes Director of SRE` or, worse,
column-major soup. Row and column relations disappear. Even if every cell is
correct, the answer to "who is the escalation contact for SEV2?" may be bound to
the wrong row.

Mitigations: detect table regions before OCR, OCR cell-by-cell with coordinates,
reconstruct the grid, and serialize with headers repeated. That is 34a's table
problem plus OCR confidence.

### 4.6 Headers, footers, and page furniture

Running headers and footers are high-confidence, repeated text. OCR will happily
index them. If they contain section names, boilerplate removal can delete real
context; if they contain page numbers, they add noise to every chunk.

Use position and repetition across pages to identify furniture, not just text
matching. Keep a per-document margin profile.

### 4.7 Language and script

Tesseract needs the right language pack (`-l eng`, `-l deu`, or a combination).
Wrong language means:

- dictionary correction pushes words toward the wrong vocabulary;
- accents are dropped or invented;
- scripts without spaces (Chinese, Japanese, Thai) are segmented incorrectly;
- right-to-left text is ordered incorrectly.

For mixed-language documents, run script detection per region, not per document.
Store the detected language with the page.

### 4.8 Handwriting, equations, checkboxes, stamps

These are outside the scope of classic OCR:

- handwriting needs a handwriting model or a VLM;
- equations need LaTeX/math OCR;
- checkboxes need shape detection, not character recognition;
- stamps and signatures should be detected and excluded or described, not
  transcribed as noise.

The lab does not model any of these. Treat them as explicit unsupported regions
rather than silently feeding garbage into the index.

### 4.9 Silent low confidence

The worst failure mode is a page that OCRs to plausible text with low
confidence, and the pipeline discards the confidence. The index cannot tell the
difference between "the policy says 90 days" and "the policy says 90 days" with
60% confidence.

Store confidence. Gate on it. Surface it in citations.

## 5. Measuring OCR quality

### 5.1 CER and WER

Character error rate:

```
CER = (substitutions + deletions + insertions) / reference_characters
```

Word error rate:

```
WER = (substituted + deleted + inserted words) / reference_words
```

Normalization decisions matter:

- case folding (usually yes for retrieval, no for identifiers);
- Unicode normalization (NFKC) and confusable folding;
- whitespace collapse;
- punctuation removal;
- hyphenation and line-break handling;
- whether to evaluate per page, per document, or corpus-wide.

Report the normalization. A CER of 0.02 with aggressive normalization can hide a
CER of 0.10 on the raw text.

### 5.2 The lab's noise sweep

Template OCR only, no confusion model, six noise levels:

| noise | CER | WER | lines | gutter |
|---:|---:|---:|---:|---|
| 0.000 | 0.000 | 0.000 | 14 | yes |
| 0.001 | 0.000 | 0.000 | 14 | yes |
| 0.002 | 0.004 | 0.024 | 14 | yes |
| 0.004 | 0.004 | 0.024 | 14 | yes |
| 0.008 | 0.004 | 0.024 | 14 | yes |
| 0.015 | 0.042 | 0.095 | 14 | yes |

At 0.002 the only error is `RETENTION POLICY` -> `RETENTION PLICY` (a dropped
`O`), which is a 0.004 CER and a 0.024 WER. The gutter survives even at 0.015
because denoising removes isolated dust; the failure at higher noise would be a
layout failure, not a recognition failure.

### 5.3 The error-model sweep

The confusion model is applied to perfect template text, so the numbers isolate
recognition errors from segmentation and layout:

| rate | CER | WER | subs | ins | del | confusable | answers intact |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | 0.000 | 0.000 | 0 | 0 | 0 | 0 | 1.00 |
| 0.02 | 0.035 | 0.214 | 4 | 2 | 3 | 4 | 0.86 |
| 0.04 | 0.058 | 0.333 | 9 | 2 | 4 | 9 | 0.71 |
| 0.08 | 0.108 | 0.548 | 14 | 8 | 6 | 11 | 0.29 |

Three things to notice:

1. WER grows much faster than CER. At 0.04, CER is 5.8% but WER is 33.3%.
2. Every substitution at 0.04 is a documented visual confusion.
3. The fraction of exact answers that survive falls from 100% to 71% to 29%.

The last row is the retrieval-relevant metric. It is not enough that *most
characters* survive; the answer string must survive intact, in the same chunk as
its anchor.

### 5.4 Edit breakdown

`edit_breakdown` performs a Levenshtein backtrace and counts substitutions,
insertions, and deletions. It also counts substitutions that are in the
confusion table. This separates:

- systematic visual confusion (fixable with a better model or postprocessing);
- segmentation noise (insertions/deletions, often fixable with preprocessing);
- random errors (not fixable without re-OCR).

At 4% the lab reports 9 substitutions, 2 insertions, 4 deletions, 9 confusable.
That is a clean triage signal: the error budget is dominated by substitution,
and all substitutions are visually explainable. A real OCR triage report should
include the same breakdown, plus the top confused pairs.

### 5.5 Confidence calibration

A confidence score is useful only if it predicts correctness. Measure it:

- bucket words by confidence (50-60, 60-70, ...);
- compute accuracy per bucket;
- plot the calibration curve;
- set the quarantine threshold where precision of "bad" is acceptable.

Do not assume Tesseract's 80 means 80% correct. On noisy scans it can be
overconfident; on unusual fonts it can be underconfident. Calibrate per
collection and re-check after engine upgrades.

### 5.6 Field-level accuracy

For forms and IDs, aggregate CER is the wrong metric. Measure exact match per
field:

- date fields: exact match after normalization;
- amounts: numeric exact match;
- IDs: exact string match, with checksum validation;
- names: token-level recall.

A 2% CER can still produce a 15% error rate on a 6-character ID. The lab's
`answers_intact` is a field-level metric in miniature: 7 answers, each either
present or not.

## 6. Reading order

### 6.1 Why order matters for retrieval

Retrieval does not only need the right tokens; it needs the right tokens **near
each other**. A chunk is a proximity boundary. If OCR puts the answer two
sections away, BM25 may still retrieve the chunk that contains the anchor, but
the answer is not in it. If OCR puts two unrelated statements in the same chunk,
the generator sees a false association.

### 6.2 The measured order damage

Column-aware OCR:

```
INCIDENT SEVERITY POLICY
SEV1 RESPONSE TIME IS
15 MINUTES. SEV2 IS
60 MINUTES. AUDIT LOGS
ARE KEPT 7 YEARS.
EU DATA STAYS IN
FRANKFURT.
RETENTION POLICY
APPLICATION LOGS ARE
KEPT 90 DAYS.
PRIVILEGED ACCESS IS
REVIEWED QUARTERLY.
BACKUPS ARE ENCRYPTED
AT REST.
```

Scanline OCR:

```
INCIDENT SEVERITY POLICY RETENTION POLICY
SEV1 RESPONSE TIME IS APPLICATION LOGS ARE
15 MINUTES. SEV2 IS KEPT 90 DAYS.
60 MINUTES. AUDIT LOGS PRIVILEGED ACCESS IS
ARE KEPT 7 YEARS. REVIEWED QUARTERLY.
EU DATA STAYS IN BACKUPS ARE ENCRYPTED
FRANKFURT. AT REST.
```

Both contain the same characters (the scanline text is not corrupted). The
difference is the relation between statements.

Measured:

- pairwise order: 1.000 vs 0.769;
- cross-column order: 1.000 vs 0.571.

The overall pairwise metric stays high because each column is internally
ordered. The cross-column metric isolates the inversions. Use both, and report
the anchor set.

### 6.3 XY-cut and its limits

A standard layout algorithm is XY-cut:

1. Find the largest horizontal or vertical whitespace gap.
2. Split the region at that gap.
3. Recurse on each side.
4. Emit regions in reading order.

It works well for clear columns and simple blocks. It fails on:

- irregular layouts with overlapping boxes;
- pages with no clean gutters (dense tables, ads);
- sidebars and captions;
- rotated text;
- background images that create fake gaps.

34a implements a small XY-cut. 34b assumes a single vertical gutter found by
`find_gutter`, which is enough for the fixture and enough to show the failure.
Production systems use a layout model (LayoutLM, Detectron2, Docling, Unstructured)
and still need human review for unusual pages.

### 6.4 Reading-order evaluation

Do not evaluate order with a single global string comparison. Use:

- pairwise order accuracy over anchors (used here);
- cross-group accuracy (used here);
- normalized edit distance between the predicted and gold reading sequences;
- block-level F1 with IoU for layout regions;
- downstream retrieval metrics (the metric that pays the bills).

Anchors must be unique and detectable. If an anchor appears twice, `find` picks
the first occurrence and the metric becomes ambiguous.

## 7. Retrieval impact

### 7.1 The measured table

BM25 top-1 chunk, association window 35 characters, two chunks for clean /
template / final (one per column), seven row chunks for scanline:

| query | clean | template | final | scanline |
|---|---|---|---|---|
| SEV1 response time | hit | hit | hit | miss |
| SEV2 response time | hit | hit | hit | miss |
| audit log retention | hit | hit | miss | miss |
| EU data region | hit | hit | hit | miss |
| application log retention | hit | hit | miss | miss |
| privileged access review | hit | hit | miss | miss |
| backup encryption | hit | hit | miss | miss |

Aggregates:

- association hit@1: clean 1.000, template 1.000, final 0.429, scanline 0.000;
- exact answer hit@1: clean 1.000, template 1.000, final 0.714, scanline 0.000;
- association hit@3: clean 1.000, template 1.000, final 0.429, scanline 0.000;
- answers intact in text: clean 7/7, template 7/7, final 5/7, scanline 7/7.

### 7.2 Reading the numbers

**Template equals clean.** At 0.001 noise the template matcher is exact, so the
retrieval gap is not caused by the toy recognizer. It is caused by the confusion
model and the layout.

**Final: 3/7 association, 5/7 exact.** The final text still contains 5 of 7
answers, but only 3 answers remain near their anchors. The misses are:

- `AUDIT LOGS` -> `AUDIT LO6S`, so the anchor token is gone;
- `7 YEARS` -> `T YE4RS`, so the answer token is gone;
- `APPLICATION LOGS` -> `APPLICATIN LOGS`, anchor gone, answer `90 DAYS` intact;
- `PRIVILEGED ACCESS` -> `PRIVILEGED ACCE5S`, anchor gone, answer `QUARTERLY`
  intact;
- `BACKUPS` -> `BACKUPS` survives, but `AT REST` -> `AT RE5T`, answer gone.

This is the key asymmetry: **an intact answer is not retrievable if the anchor
is corrupted, and an intact anchor is not answerable if the answer is
corrupted.** Exact-answer hit@1 (0.714) is higher than association hit@1 (0.429)
because two queries have a clean answer but a corrupted anchor.

**Scanline: 7/7 answers intact, 0/7 association.** Every answer is present in
the text. None is in the same chunk as its anchor, because the row chunks
interleave columns. This is the cleanest demonstration that retrieval quality is
not OCR character accuracy: the scanline text is 100% character-accurate for the
answers and 0% useful for these queries.

### 7.3 Why BM25 is harsh and vectors are not automatically better

BM25 matches exact terms. If `AUDIT` becomes `AUD1T`, the query term `audit` does
not match. Dense embeddings are more tolerant of small character changes, but
they are not immune:

- rare IDs and numbers are poorly represented;
- a corrupted anchor can shift the embedding toward a different section;
- an intact answer in the wrong chunk still cannot be cited;
- vector similarity can retrieve a semantically similar but factually different
  passage, which is worse than a miss because it looks relevant.

Hybrid search plus reranking helps, but it does not repair a fake reading order.
The layout must be fixed before indexing.

### 7.4 Chunking amplifies layout errors

The lab uses one chunk per column for structured text and one chunk per row for
scanline text. Row chunks are small and numerous, so an anchor and answer split
across two rows land in different chunks. A fixed-size chunker does the same
thing less predictably: a window boundary can cut between an anchor and its
answer, and the next window may contain the answer without the anchor.

Mitigations:

- chunk on structure (headings, sections), not raw character counts (34a);
- keep parent context for small chunks (34d);
- add a small overlap, but do not rely on it to repair interleaving;
- store page and box coordinates so a citation can point to the exact source;
- evaluate retrieval, not just CER.

### 7.5 The CER-to-retrieval curve

A useful rule of thumb from the lab, not a universal law:

- CER 0.00 -> association 1.00;
- CER 0.058 -> association 0.43;
- CER 0.108 -> answers intact 0.29.

The curve is steep because errors hit high-value tokens (numbers, IDs, anchors)
more often than their share of characters suggests. Measure on your own corpus;
do not import a threshold from a blog post.

## 8. Cost and latency in the ingest path

### 8.1 The model

Inputs:

- 400 documents;
- 6 pages per document;
- 12 monthly re-ingest cycles;
- 35% of documents resubmitted each cycle;
- 25% of resubmissions are byte-identical;
- 70% of pages in changed documents are unchanged;
- OCR 1.8 s/page;
- cache lookup 2 ms.

Pages OCRed over the 13 ingests (initial + 12 cycles):

| scenario | pages OCR | cache lookups | hours | saving vs no cache |
|---|---:|---:|---:|---:|
| no cache | 12,480 | 0 | 6.24 | 0.0% |
| document cache | 9,960 | 1,680 | 4.98 | 20.2% |
| page cache | 4,668 | 10,080 | 2.34 | 62.5% |

Arithmetic:

```
initial pages = 400 * 6 = 2,400
resubmitted docs per cycle = 400 * 0.35 = 140
identical docs per cycle = 140 * 0.25 = 35
changed docs per cycle = 105

no cache = 2,400 + 12 * 140 * 6 = 12,480
document cache = 2,400 + 12 * 105 * 6 = 9,960
page cache = 2,400 + 12 * 105 * 6 * (1 - 0.70) = 4,668
```

Page cache saves 3.90 hours (62.5%) because it avoids re-OCRing unchanged pages
inside changed documents. Document cache saves 1.26 hours (20.2%) because it
only helps byte-identical files.

### 8.2 Why page-level caching wins

Documents are not atomic units. A policy PDF gets a new cover page; the other 40
pages are unchanged. A contract gets one redlined clause; the rest is identical.
Document-level caching re-OCRs everything. Page-level caching re-OCRs one page.

The cost is storage and lookup overhead: 10,080 lookups in the model, 20 seconds
total at 2 ms each. That is negligible against 2.34 hours of OCR.

### 8.3 Cache key design

A correct key includes everything that can change the output:

```
sha256(
  page_bytes
  | dpi=300
  | lang=eng
  | engine=tesseract-5.4
  | parser=1
)
```

The lab verifies:

- same bytes -> same key (`True`);
- different DPI -> different key (`True`);
- different bytes -> different key (`True`);
- key is a 64-character SHA-256 hex string.

Do not key on filename, upload time, or document ID alone. A re-uploaded file
with the same name may have different bytes; the same bytes may be uploaded under
a new name. Do not omit the engine version: upgrading Tesseract can change
output, and a stale cache will keep serving the old text.

### 8.4 Cache invalidation

Invalidate when:

- the OCR engine version changes;
- the language pack changes;
- the DPI or preprocessing parameters change;
- the parser/postprocessor version changes;
- a quality gate rejects the cached output;
- a human corrects the text (store the correction as an overlay, do not mutate
  the cache).

Prefer content-addressed keys plus explicit version fields over TTLs. A TTL
invalidates good entries and keeps bad ones until expiry.

### 8.5 Ingest vs query-time OCR

OCR at query time is almost always wrong for RAG:

- latency: seconds per page, unacceptable for interactive search;
- cost: you pay repeatedly for the same page;
- reproducibility: the index and the query see different text;
- evaluation: you cannot measure retrieval quality on a moving target.

OCR belongs in ingest. If a page is added later, enqueue it, OCR it, index it, and
only then make it retrievable. For interactive document chat, show a "processing"
state rather than OCR-on-demand.

### 8.6 Latency budget

For a 6-page scanned document at 1.8 s/page, OCR alone is 10.8 s. Add layout,
chunking, embedding, and indexing. If the product promises "searchable in 30
seconds", OCR is a third of the budget. Page-level parallelism can reduce wall
clock time; CPU cost stays the same. GPU OCR or a VLM can be faster per page but
costs more and changes the error profile.

### 8.7 What the model ignores

- PDF rasterization time (can dominate for large pages);
- queueing and retries;
- storage egress;
- embedding cost after OCR;
- human review cost;
- the tail: a 200-page scanned appendix can blow a per-document SLA.

Use the model to compare caching strategies, not to forecast a bill.

## 9. The lab architecture

### 9.1 Fixture

A two-column policy page, rendered from a 5x7 bitmap font at scale 2:

- left column: incident severity, SEV1/SEV2 response, audit retention, EU data
  region;
- right column: retention policy, application logs, privileged access, backups.

The clean text is 259 characters. The bitmap is 576x148 pixels with 13,080 ink
pixels. The gutter is columns 292-322 (30 pixels wide).

Why a synthetic fixture:

- deterministic across machines and Python versions;
- no external OCR dependency;
- known ground truth for CER/WER and reading order;
- every failure mode is reproducible with a seed.

Why not a real scanned page:

- a real page would make the lab depend on Tesseract, tessdata, and OS packages;
- image fixtures are large and licensing-sensitive;
- the point is the measurement pipeline, not a benchmark score.

The notes state this limit explicitly. The exercises ask the reader to repeat the
measurement with a real engine.

### 9.2 Bitmap and font

`FONT` is a dict of 5x7 glyphs for uppercase letters, digits, and a few
punctuation marks. `render_text` scales each glyph by an integer factor and
places it in a fixed cell. `render_columns` composes two text blocks with a
gutter.

The fixed cell makes segmentation easy. Real fonts are proportional, kerned, and
anti-aliased. That is why the lab's template matcher can be exact at low noise
while real OCR is not.

### 9.3 Noise and denoise

`add_noise` flips each pixel with a probability, using a deterministic LCG. This
is salt-and-pepper noise, not scanner physics. Real noise includes blur, JPEG
artifacts, uneven illumination, show-through, and skew.

`denoise` removes isolated ink and fills pinholes. It is conservative: a pixel
with no 4-connected ink neighbour is dust; a background pixel with four
4-connected ink neighbours is a hole. A 3x3 majority filter is also provided for
comparison, but it erodes the 2-pixel diagonals of the font, which is a useful
lesson in over-processing.

### 9.4 Segmentation

`ink_bands` finds horizontal text lines by projecting ink onto the y-axis.
`column_groups` finds characters/words by projecting ink onto the x-axis inside a
band. A gap larger than 8 pixels becomes a space.

`find_gutter` finds the widest fully blank vertical band inside the page margins.
It is a one-gutter model: it handles a clean two-column page, not a three-column
page, a sidebar, or a table.

### 9.5 Recognition

`match_glyph` resizes a crop to a 5x7 grid with area averaging, compares it to
every template by Hamming distance, and returns the best character if confidence
is at least 0.55.

Two details matter:

- area averaging, not nearest-neighbour sampling, so thin strokes survive;
- punctuation is classified by position and aspect ratio before template
  matching, so a period is not stretched into a solid block.

`recognize_line` inserts spaces based on gap width. It is a fixed-pitch
approximation; real word segmentation uses language and spacing statistics.

### 9.6 Error model

`corrupt_text` applies:

- visual substitutions from `CONFUSIONS`;
- random insertions and deletions;
- space insertion/deletion.

The rates are parameters. `ocr_page` scales them from one `confusion_rate`
(char rate 1.0x, delete 0.25x, insert 0.25x, space 0.5x), so `confusion_rate=0`
is a true no-error baseline.

This is a model of **what** can go wrong, not a measurement of **how often** a
specific engine fails. Do not quote the 4% number as Tesseract's error rate.

### 9.7 Metrics

- `levenshtein`, `character_error_rate`, `word_error_rate`;
- `word_accuracy` (positional token match);
- `edit_breakdown` (substitutions, insertions, deletions, confusables);
- `association_distance`, `association_hit`, `answer_present`,
  `answer_token_recall`;
- BM25 ranking and hit rates at 1 and 3;
- `pairwise_order_accuracy`, `cross_order_accuracy`;
- `answers_intact` (field-level survival).

The retrieval metric is intentionally strict: exact anchor and exact answer
within 35 characters. It is a proxy for "the chunk contains the fact", not a
model of an LLM reader.

### 9.8 Tests

47 tests cover:

- font and bitmap invariants;
- noise determinism and denoising;
- segmentation and punctuation;
- template recognition;
- error-model determinism and newline preservation;
- CER/WER/Levenshtein and edit accounting;
- BM25, association, answer helpers;
- order metrics;
- decision gate, cache key, cache simulation;
- end-to-end lab invariants.

Run:

```
cd phase-04-rag-production/topic-34b-ocr/implementation
python -m pytest -q test_ocr_lab.py
python ocr_lab.py
```

Expected: `47 passed`, exit code 0.

## 10. Failure modes and mitigations

### 10.1 Text layer present but garbage

Symptom: extraction returns 200 characters of `????` or one glyph per line.
Mitigation: quality gate on alphanumeric ratio and chars/page; compare rendered
image to extracted text on a sample; fall back to OCR with `full=True`.

### 10.2 OCR on a native PDF

Symptom: perfect text layer replaced by OCR errors; slower ingest; citations
point to OCR text that does not match the PDF text layer.
Mitigation: page-level decision; prefer native text when quality checks pass;
never OCR the whole document because one page is scanned.

### 10.3 Low DPI

Symptom: thin strokes disappear, `rn` becomes `m`, punctuation vanishes.
Mitigation: rasterize at 300 DPI (400 for small print); reject pages below 200
DPI; re-render from the vector source if available.

### 10.4 Skew and rotation

Symptom: lines slope, bands merge, reading order collapses.
Mitigation: detect orientation (Tesseract OSD / PSM 1); deskew; rotate before
layout; store the rotation applied.

### 10.5 Two-column interleave

Symptom: characters are correct, associations are wrong; retrieval hit rate
drops with no CER change.
Mitigation: layout analysis before OCR; XY-cut or a layout model; OCR each
region; evaluate cross-column order.

### 10.6 Tables

Symptom: cell text present but rows/columns lost; wrong cell cited.
Mitigation: table detection, cell-level OCR with coordinates, grid
reconstruction, header repetition, table-aware chunking.

### 10.7 Headers and footers

Symptom: boilerplate dominates short chunks; page numbers pollute embeddings.
Mitigation: margin profiles, repetition detection, position-based removal; keep
running section headers if they carry context.

### 10.8 Hyphenation and line breaks

Symptom: `retriev-` + `al` becomes two tokens; `15\nminutes` becomes two lines.
Mitigation: dehyphenation rules, line-join heuristics, language-aware
postprocessing; keep raw text for audit.

### 10.9 Mixed languages

Symptom: wrong dictionary corrections; accents lost; script order wrong.
Mitigation: script detection per region; per-region language packs; do not force
one language on a multilingual page.

### 10.10 Handwriting and forms

Symptom: garbage text with high confidence; checkboxes read as letters.
Mitigation: classify region type first; route handwriting to a handwriting/VLM
model; detect checkboxes and stamps; exclude or describe, do not transcribe.

### 10.11 Silent low confidence

Symptom: bad page enters the index; no way to filter or explain.
Mitigation: store per-word confidence; quarantine low-confidence pages; surface
confidence in citations; sample human review.

### 10.12 Engine and parser drift

Symptom: re-OCR changes text and chunk IDs; citations break; evaluation moves.
Mitigation: version everything; content-addressed cache; re-index on version
change; diff old vs new text before swapping; keep the old index until the new
one passes quality gates.

### 10.13 Cache poisoning and stale entries

Symptom: a corrected page keeps returning old text; a new engine serves old
output.
Mitigation: include bytes, DPI, language, engine, and parser version in the key;
never mutate cached output in place; store human corrections as overlays.

### 10.14 PII and sensitive images

Symptom: OCR text stores secrets that were only in an image; logs leak them.
Mitigation: classify documents before OCR; redact after OCR and before storage;
encrypt OCR output; restrict access to page images and text; audit reads.

## 11. Production architecture

### 11.1 Stages

```
upload
  -> virus scan / type detection
  -> page classification (native / scanned / mixed / unsupported)
  -> rasterize (300 DPI) where needed
  -> preprocess (denoise, deskew, binarize)
  -> layout analysis (regions, columns, tables)
  -> OCR per region (page-level cache)
  -> postprocess (dictionary, dehyphenation, normalization)
  -> quality gate (confidence, CER proxy, empty pages)
  -> structure recovery (34a)
  -> chunking + metadata (29, 34c)
  -> embed + index
  -> provenance store (boxes, confidence, versions)
```

### 11.2 Page-level parallelism

OCR is CPU-bound and parallelizable by page. Use a queue with per-page jobs:

- retries are cheap and isolated;
- a failed page does not fail the document;
- cache hits are resolved before OCR;
- progress is visible per page;
- a 200-page document can finish in the time of its slowest page, not the sum.

Cap concurrency per tenant to avoid one upload starving the queue.

### 11.3 Quality gates

Before indexing a page:

- text length > 0 (unless the page is intentionally blank);
- alphanumeric ratio above a threshold;
- mean word confidence above a threshold;
- no more than X% of words below confidence Y;
- language matches the expected set;
- page dimensions and DPI in range;
- decoded text is valid Unicode;
- optional: dictionary hit rate above a threshold.

Failed pages go to a quarantine queue with the reason, the image, and the OCR
output. Do not silently drop them; a missing page is worse than a flagged one.

### 11.4 Provenance

Store per page:

- document ID, page number, content hash;
- engine, version, language, DPI, PSM, preprocessing parameters;
- text and text hash;
- blocks/lines/words with boxes and confidence;
- reading-order sequence;
- quality-gate result and reviewer actions.

This is what makes citations (34) verifiable and re-OCR auditable.

### 11.5 Human review

Route to review when:

- confidence is low;
- the page is a table or form with high-value fields;
- OCR text differs sharply from the previous version;
- the document type is new;
- the page is part of a regulated workflow.

Make review cheap: show the image and the text side by side, highlight
low-confidence words, and store corrections as overlays with reviewer ID and
timestamp.

### 11.6 Observability

Track:

- OCR pages/day and OCR seconds/page (p50, p95, p99);
- cache hit rate (page and document);
- zero-text pages and quarantine rate;
- mean confidence and low-confidence word rate;
- CER proxy (dictionary hit rate, numeric validation failures);
- retrieval metrics on a labeled set after each engine or parser change;
- cost per 1,000 pages;
- queue depth and age.

Alert on changes in the distribution, not just absolute thresholds. A sudden drop
in mean confidence often means a new scanner or a bad batch.

### 11.7 Re-OCR and versioning

Treat OCR output as a derived artifact:

- version the pipeline;
- keep the source bytes;
- re-run on a sample when the engine changes;
- compare CER and retrieval before swapping;
- keep the old index until the new one passes;
- record which version produced each chunk.

### 11.8 Security

- OCR output can contain secrets; treat it as sensitive data.
- Do not send pages to a third-party OCR API without a data-processing agreement.
- Strip metadata and embedded files before processing.
- Limit image size and page count to avoid decompression bombs.
- Run OCR in a sandbox with no network access.
- Redact PII before storing text if the use case allows it.

## 12. Production checklist

### 12.1 Before ingest

- [ ] Page-level classification exists (native / scanned / mixed / unsupported).
- [ ] Native-text pages are not OCRed by default.
- [ ] The text-layer quality gate checks chars/page, alphanumeric ratio, and
      repetition.
- [ ] Rasterization DPI is set (300 default, 400 for small print).
- [ ] Rotation and skew are handled before layout analysis.
- [ ] Unsupported regions (handwriting, equations, stamps) are classified, not
      silently OCRed.

### 12.2 OCR

- [ ] Engine and language packs are pinned and versioned.
- [ ] PSM is chosen per document type, not left at a random default.
- [ ] Per-word confidence and boxes are stored.
- [ ] Denoising is conservative and tested against thin strokes.
- [ ] Postprocessing keeps raw and corrected text.
- [ ] Tables are detected and OCRed cell-by-cell where it matters.

### 12.3 Quality

- [ ] CER/WER are measured on a labeled sample, with normalization documented.
- [ ] Field-level accuracy is measured for IDs, amounts, and dates.
- [ ] Confidence is calibrated against correctness.
- [ ] Reading order is evaluated with pairwise and cross-column metrics.
- [ ] Retrieval is evaluated on OCR text, not only on clean text.
- [ ] Low-confidence pages are quarantined, not indexed silently.

### 12.4 Operations

- [ ] Page-level cache key includes bytes, DPI, language, engine, parser version.
- [ ] Cache invalidation is versioned, not TTL-only.
- [ ] OCR runs in ingest, not at query time.
- [ ] Queue is per page with retries and per-tenant concurrency caps.
- [ ] p95 latency and cost per 1,000 pages are monitored.
- [ ] Engine upgrades trigger a re-OCR sample and a retrieval regression test.
- [ ] Human review exists for low-confidence and high-value pages.
- [ ] OCR output is treated as sensitive data and redacted/encrypted as needed.

## 13. How this lands in Project 1

Project 1's ingest pipeline already separates parsing, chunking, citations, and
abstention. Topic 34b adds three concrete pieces:

1. **Page classifier.** Before parsing, decide native vs scanned vs mixed. Store
   the decision and the reasons on the page record.
2. **OCR provenance.** Add engine, version, DPI, language, mean confidence, and
   page hash to the chunk metadata. Citation records can then point to a page
   and a box, not just a character offset.
3. **Quality gate.** Reject or quarantine pages below a confidence threshold.
   The abstention layer (34, 34f) can then say "the source page was low quality"
   instead of pretending the text is authoritative.

Suggested integration points:

- `src/sourceline/domain/chunking.py`: add `ocr_confidence` and `page_quality` to
  chunk metadata; keep page numbers stable.
- `src/sourceline/domain/citations.py`: carry page and box coordinates for OCR
  sources; a citation to a scanned page should include the page image hash.
- `src/sourceline/domain/abstention.py`: treat quarantined pages as missing
  evidence, not as supporting evidence.
- Ingest: cache parsed OCR output keyed by page hash + engine + DPI + language.

Do not put OCR in the retrieval path. Ingest once, index, and serve.

## 14. Exercises

### Exercise 1 - OCR one page and diff it

Take a scanned page (or render one), OCR it with Tesseract, and diff the result
against the clean text.

- Compute CER and WER by hand for the first 100 characters.
- Classify each edit as substitution, insertion, or deletion.
- Identify which edits are visual confusions and which are segmentation errors.
- Predict which of the seven lab queries would fail, then run the retrieval
  metric.

Expected outcome: a table like section 5.3, plus one sentence per failed query
naming the corrupted token.

### Exercise 2 - Turn the noise up

Run `ocr_lab.py` with noise levels from 0.001 to 0.03. Find the point where:

- the gutter disappears;
- the line count changes;
- CER exceeds 0.10.

Explain which failure happens first and why. Then add a `deskew` step and see
whether it moves the threshold.

### Exercise 3 - Corrupt anchors only

Modify the error model to corrupt only the anchor tokens (`SEV1`, `AUDIT LOGS`,
`BACKUPS`) and leave answers intact. Measure association hit@1 and exact answer
hit@1. Then do the reverse: corrupt answers only.

Expected outcome: anchor corruption hurts association; answer corruption hurts
exact hit. The two metrics separate the failure modes.

### Exercise 4 - Window sensitivity

Run the retrieval evaluation with association windows of 20, 35, 50, and 100
characters. Plot hit@1 for clean, final, and scanline.

Expected outcome: the clean and template curves are flat; the final curve rises
with the window (more chances to co-locate a corrupted anchor and answer); the
scanline curve stays near zero until the window spans multiple rows, at which
point it becomes meaningless because the chunk itself is wrong.

### Exercise 5 - Confidence filter

Add a per-character confidence to the template matcher (distance-based). Reject
lines below a threshold and measure:

- fraction of lines rejected;
- CER on accepted lines;
- retrieval hit@1 on accepted lines;
- fraction of answers lost.

Expected outcome: a precision/recall trade-off. A threshold that removes all bad
lines also removes good lines with unusual glyphs.

### Exercise 6 - Cache economics

Vary `unchanged_page_rate` from 0.3 to 0.9 and `resubmit_rate` from 0.1 to 0.6
in `simulate_cache`. Plot the page-cache saving.

Expected outcome: page caching wins when documents are large, changes are
localized, and re-ingest is frequent. It loses when every re-ingest changes every
page.

### Exercise 7 - Three columns

Extend `find_gutter` to return multiple gutters and OCR a three-column page.
Measure cross-column order accuracy for one-gutter and multi-gutter versions.

Expected outcome: the one-gutter model fails; multi-gutter works only if the
columns are clean and aligned.

### Exercise 8 - Real engine comparison

Export the fixture bitmap as a PGM/PBM image, run Tesseract with `--psm 6` and
`--psm 3`, and compare:

- CER/WER against the clean text;
- line count and reading order;
- confidence distribution;
- retrieval hit@1.

Expected outcome: PSM 6 handles a single column; PSM 3 may interleave or add
regions. The point is to see that engine choice and PSM are part of the retrieval
configuration.

## 15. Syllabus mapping

| Syllabus item | Where it is covered | Evidence |
|---|---|---|
| When OCR applies: scanned/image-only PDFs and images; machine-readable text needs none (LR-0007) | Sections 2, 3.1, 7; `ocr_decision` | Native/scanned/mixed/thin-layer decisions printed in lab section 7 |
| OCR error modes: character confusion, layout loss, fake reading order | Sections 4, 6, 7; `CONFUSIONS`, `ocr_bitmap`, `cross_order_accuracy` | CER/WER and edit table; 1.000 vs 0.769 order; 1.000 vs 0.571 cross-column |
| Cost/latency of OCR in the ingest path; caching parsed output | Section 8; `simulate_cache`, `ocr_cache_key` | 12,480 vs 9,960 vs 4,668 pages; 6.24h vs 4.98h vs 2.34h; key sensitivity checks |
| Exercise: OCR one scanned page, diff against clean text, predict retrieval impact | Sections 5, 7, 14 | Template 1.000 vs final 0.429 association; answers 7/7 vs 5/7 |

Done-when check:

- [x] State when OCR is needed vs not (decision gate, section 2).
- [x] Run OCR on one scanned page (the bitmap fixture, `ocr_page`).
- [x] Show what its errors do to retrieval (section 7 table and aggregates).

## 16. Sources and what was taken from each

### Tesseract user manual

Source: https://tesseract-ocr.github.io/tessdoc/

Used for:

- the OCR pipeline stages (rasterize, preprocess, layout, segmentation,
  recognition, postprocess);
- page segmentation modes (`--psm`) and their meaning;
- OEM/LSTM recognition in Tesseract 4/5;
- language packs (`-l`) and the need for the right data files;
- TSV/hOCR output and per-word confidence;
- `user_words`, `user_patterns`, and character whitelist as postprocessing
  controls;
- the warning that confidence is a score, not a calibrated probability.

The lab does not call Tesseract. The manual informs the failure taxonomy and the
production checklist.

### PyMuPDF OCR guide

Source: https://pymupdf.readthedocs.io/en/latest/recipes-ocr.html

Used for:

- `page.get_textpage_ocr(...)` as the integration point for Tesseract;
- the DPI parameter and its effect on recognition;
- `full=True` to OCR a page that already has a text layer;
- `tessdata` / `TESSDATA_PREFIX` configuration;
- the practical pattern of rendering a page, OCRing it, and attaching the text
  page to the document.

The lab's `ocr_decision` mirrors the "native text first, OCR only when needed"
policy that PyMuPDF's API makes natural.

### 34a - Document parsing

Used for:

- the native/scanned/mixed profiles and their measured values (1268 chars,
  0 image pages; 0 chars, 1 image page; 74 chars, 1 image page);
- the reading-order and table problems that OCR inherits;
- the structure-recovery stage that follows OCR.

### General OCR evaluation practice

Used for:

- CER/WER definitions and normalization caveats;
- the distinction between character, word, and field accuracy;
- confidence calibration and quarantine policies;
- the observation that layout errors can dominate character errors in RAG.

These are standard evaluation concepts; the specific numbers in this note come
from the lab.

### The implementation

`implementation/ocr_lab.py` is the source of every measured number. The test
suite pins the invariants. If you change the fixture, the confusion model, the
retrieval window, or the cache constants, re-run the lab and update sections 5,
7, and 8.

## 17. One-paragraph summary

OCR is an ingest decision, not a vision demo. Decide per page whether a text
layer is trustworthy; OCR only the pages that need it; rasterize at a sane DPI;
denoise conservatively; recover layout before recognition; store text, boxes,
confidence, and versions. Measure CER and WER, but also measure word-boundary
damage, reading order, and retrieval. The lab shows the gap: a 5.8% CER from
visual confusions drops association hit@1 from 1.000 to 0.429 and leaves only
3 of 7 answers bound to their anchors, while a character-perfect scanline layout
keeps all 7 answers intact and retrieves none of them. Page-level caching turns
12,480 OCR pages into 4,668 over a year of re-ingests, a 62.5% saving. Fix the
decision, the layout, and the cache before optimizing the recognizer.
