# Topic 34h - Multimodal RAG

> Phase 4, topic 34h. Before: 26 (the plain RAG pipeline), 30 (retrieval
> quality), 34 (citations and grounding), 34a (document parsing), 34b (OCR).
> Sources: "Document Image Analysis with Visual Language Models" (ColPali,
> arXiv:2407.01547) and early multimodal RAG surveys. The syllabus frames the
> topic as "retrieval across text plus non-text regions" with grounding in the
> region that holds the evidence.
> Lab: `implementation/multimodal_lab.py`, tests:
> `implementation/test_multimodal_lab.py`, recorded run:
> `implementation/multimodal_lab_cmd_output.txt`.
>
> The lab is offline and deterministic. The text index is BM25 over canonical
> terms, not a trained dense retriever. The visual encoder is a structural
> reader over an ASCII rendering of each chart/table region, not a trained
> vision-language model. It is a stand-in for ColPali's patch embeddings, with
> MaxSim over patches as the stand-in for late interaction. The point is the
> retrieval architecture and its failure boundary, not a reproduction of the
> paper's numbers.

## 1. Why multimodal RAG?

### 1.1 The caption-is-not-the-data failure

Text RAG assumes every relevant fact lives in a passage of text. A document
that contains a chart or a table violates that assumption: the parser or the
OCR step produces a caption ("Figure 1. Quarterly revenue.") and drops the
marks themselves. A top-k text retriever finds the caption, and the caption
does not say what Q3 revenue was.

```
Which quarter did revenue peak?
```

The corpus has:

```
p1-growth: Revenue grew in all four quarters.
p2-chart caption: Figure 1. Quarterly revenue.
[p2-chart canvas: Q3 | ################################################ 48]
```

Text-only retrieval returns `p1-growth` ("Revenue grew in all four quarters.")
or `p2-chart` ("Figure 1. Quarterly revenue."). Neither answers the question.
The answer is in the geometry of the bars, and the text index cannot see it.

The lab measures this directly:

| Mode | Chart questions | Table questions | Text questions | Mixed | Total |
|------|----------------:|----------------:|:--------------:|:-----:|-------:|
| text-only | 0/3 | 0/4 | 2/2 | 0/1 | 2/10 |
| visual-only | 3/3 | 4/4 | 0/2 | 0/1 | 7/10 |
| early fusion | 3/3 | 4/4 | 2/2 | 0/1 | 9/10 |
| late fusion | 3/3 | 4/4 | 2/2 | 1/1 | 10/10 |

Text-only answers zero of the seven chart/table questions. Visual-only answers
zero of the two text questions. Fusion answers everything except (early) the
mixed question, which needs both a chart value and a prose period in one
answer.

### 1.2 The chart-is-not-prose failure

The mirror image: a chart region cannot answer "what period does the report
cover?" because there is no prose there. Visual-only retrieval returns the
chart's own summary ("chart: 4 bars; max Q3=48; min Q1=31; total=159") which
is factually true but not the answer. Text regions and visual regions are
different indexes with different vocabularies, and a query routed to the wrong
one gets a plausible-sounding non-answer.

### 1.3 The central claim

**Multimodal RAG turns retrieval from "find a similar passage" into "find the
region that holds the evidence, in the modality that holds it."** That is a
different index with different failure modes:

- it can answer questions no text passage answers (chart values, table shares);
- it can cite the exact region, page, and bounding box;
- it costs more to build and query (patch grids, two rankings, fusion);
- it fails silently when a region is missing or unreadable (a blank patch grid
  scores zero, not a low score the system can threshold).

### 1.4 What multimodal RAG does not fix

- A corpus that does not contain the fact in any modality.
- A chart or table the parser could not render (the structural reader sees only
  what `read_chart` / `read_table` can parse).
- A query whose terms are not in the canonical vocabulary (no synonym mapping).
- Temporal reasoning across charts ("revenue grew *relative to last year*").
- Permission boundaries (the region index must be filtered per tenant).

Multimodal RAG is an additional index, not a replacement for text retrieval.
The production answer is almost always hybrid: text for prose, visual for
figures, fusion for questions that need both.

## 2. What ColPali proposes

### 2.1 Late interaction over patch embeddings

ColPali ("Document Image Analysis with Visual Language Models") renders each
document page to an image, runs a vision-language model over it, and produces a
set of patch embeddings (one per image grid cell). At query time, it embeds the
query as a set of token vectors and scores each document by MaxSim: for each
query token, take the maximum dot product over all patch vectors, then sum.

The key property is that query tokens match *locally*: "Q3" matches the patch
that contains the Q3 bar label, "48" matches the patch that contains the value,
and neither needs to be in the same patch as the other. A single vector per
document (early fusion) would dilute that locality.

### 2.2 Why late interaction helps multimodal retrieval

A document page mixes text, charts, tables, and figures in one image. A single
global embedding must average over all of them, so a chart signal competes with
a prose signal inside one vector. Patch-level MaxSim keeps them separate: the
query's "revenue" token can match the title patch while its "Q3" token matches
the bar patch, and the score is the sum. This is what lets one page answer
many differently-shaped questions.

### 2.3 What the lab changes

| Paper | Lab | Why |
|-------|-----|-----|
| Trained VLM patch embeddings | structural reader over ASCII | deterministic, inspectable |
| Image pixels | rendered text canvas | stdlib only, no image dependencies |
| MaxSim over real dot products | MaxSim over canonical token sets | same control flow, interpretable |
| One index per page | one index per region | regions are the unit of grounding |
| Dense text encoder | BM25 over canonical terms | isolates modality from embedding quality |
| End-to-end generated answers | rule-based answer_from | isolates retrieval from generation |

The substitutions change the absolute numbers, not the control flow. The lab is
a scale model of the architecture: the failure boundaries are real even when the
encoder is a toy.

## 3. The lab architecture

### 3.1 Regions

A document is a list of `Region` records. Each region has an id, a page, a
kind (`text`, `chart`, or `table`), a bounding box, the text a naive parser
keeps (prose or caption), an ASCII canvas (the rendered chart/table), extracted
data (series or rows), structural tokens, and anchor positions for derived
tokens.

```
3 pages, 5 regions:

  p1-scope   p1  text   tokens=6  visual=0   bbox=(0, 0, 560, 60)
  p1-growth  p1  text   tokens=6  visual=0   bbox=(0, 60, 560, 120)
  p1-costs   p1  text   tokens=6  visual=0   bbox=(0, 120, 560, 180)
  p2-chart   p2  chart  tokens=4  visual=38  bbox=(0, 0, 560, 240)
  p3-table   p3  table  tokens=4  visual=34  bbox=(0, 0, 560, 200)
```

Text regions have zero visual tokens; chart/table regions carry the structural
tokens from their canvas (bar labels, values, max/min/total/delta/share).

### 3.2 Canvases

Each non-text region renders to an ASCII canvas. The chart canvas is:

```
Revenue by quarter (USD millions)
Q1 | ############################### 31
Q2 | ###################################### 38
Q3 | ################################################ 48
Q4 | ########################################## 42
```

The table canvas is:

```
Operating costs by category (USD millions)
Engineering | 22
Sales       | 15
Support     |  9
G&A         |  6
```

`read_chart` and `read_table` parse the canvas back into data and emit
structural tokens plus anchors. Anchors place derived tokens (`max`, `min`,
`total`, `delta`, `share`) on the first column of the line they summarise, so a
patch grid cell that contains the Q3 line also carries the `max` and `48`
tokens. Without anchoring, `max Q3=48` would live only in the title patch and
the query "what was revenue in Q3?" could not find it.

### 3.3 Patches

`build_patches` splits each canvas into a `PATCH_ROWS x PATCH_COLS` grid
(4x6 = 24 cells). Each cell carries:

- the canonical tokens whose characters fall inside the cell;
- ink, bar, pipe, digit, and letter counts inside the cell (the stand-in for
  visual features);
- anchored derived tokens.

A trained model would produce dense patch embeddings from the rendered pixels;
the lab produces a token set per patch. MaxSim over token sets is the same
control flow: for each query term, take the best patch; sum the per-term maxima.

### 3.4 Indexes

The `Index` holds four structures:

- `text_docs`: canonical terms of each region's `text` (caption for
  chart/table, prose for text regions);
- `text_idf` and `text_avgdl`: BM25 statistics over the text docs;
- `patches`: the 24-patch grid per visual region;
- `joint_docs` and `joint_idf`: caption terms plus structural terms, for early
  fusion.

### 3.5 Queries

Ten eval queries, four kinds:

| Query | Required facts | Gold regions | Kind |
|-------|---------------|--------------|------|
| chart-peak | Q3 | p2-chart | chart |
| chart-q3-value | 48 | p2-chart | chart |
| chart-delta | 10 | p2-chart | chart |
| table-largest | Engineering | p3-table | table |
| table-total | 52 | p3-table | table |
| table-share | 42 | p3-table | table |
| table-lowest | G&A | p3-table | table |
| text-scope | fiscal year 2025 | p1-scope | text |
| text-figure | Quarterly revenue | p2-chart | text |
| mixed | Q3, fiscal year 2025 | p2-chart, p1-scope | mixed |

The mix is deliberately weighted toward chart/table questions because that is
where multimodal retrieval earns its build cost. A realistic workload would have
far more single-hop prose questions.

## 4. Retrieval modes

### 4.1 Text-only (BM25 over prose + captions)

`text_search` canonicalizes the query, scores every region with BM25 over
`text_docs`, and returns the top-k positive-scoring regions. A region with no
overlap scores zero and is excluded unless nothing matches at all.

Text-only finds captions and prose but cannot read chart/table data. Every
chart/table question misses:

```
chart-peak       MISS  top=p2-chart   ans='Figure 1. Quarterly revenue.'
table-largest    MISS  top=p1-costs   ans='Operating costs are reported by category'
```

`text-figure` (OK) and `text-scope` (OK) are the two text questions; both are
answered from `p1-scope` / `p2-chart` text. Measured: 2/10 correct, hit@1
5/10, hit@3 10/10, cited 5/10. hit@3 is 10/10 because every gold region ranks
within the top three; the problem is that the top region cannot answer.

### 4.2 Visual-only (MaxSim over patches)

`visual_search` canonicalizes the query, scores only `chart`/`table` regions
with MaxSim over their patch grids, and returns the top-k. A query term matches
if it appears in any patch's token set.

Visual-only reads chart/table structure but cannot read prose regions:

```
chart-peak       OK    top=p2-chart   ans='Q3'
text-scope       MISS  top=p2-chart   ans='chart: 4 bars; max Q3=48; min Q1=31; total=159'
```

Measured: 7/10 correct (all chart and all table), hit@1 9/10, hit@3 9/10,
cited 7/10. The two misses are the text questions, which visual search routes
to `p2-chart` and answers with a chart summary.

### 4.3 Early fusion (one joint feature space)

`early_search` represents each region by its caption terms plus its structural
terms, maps the query into the same canonical space, and scores by the sum of
IDF weights of query terms present in the region. One score per region, one
ranking.

Early fusion wins on coverage because a single region can match on either its
text or its structure:

```
chart-peak       OK    top=p2-chart   ans='Q3'
text-scope       OK    top=p1-scope   ans='This report covers fiscal year 2025.'
```

Measured: 9/10 correct, hit@1 10/10, hit@3 10/10, cited 8/10. The single miss
is `mixed`: early fusion returns one region (`p2-chart`), and one region cannot
carry both the chart value and the prose period.

### 4.4 Late fusion (RRF over text and visual)

`late_search` runs `text_search` and `visual_search` separately, keeps only
positive-scoring items, and merges the two rankings with reciprocal rank
fusion (`1 / (60 + rank)` per ranking). RRF rewards a region that appears in
both rankings and rescues a region that appears in only one.

Including zero-score items in RRF would give every query a free vote for the
same fallback region; the lab excludes them. When both rankings are empty, it
falls back to text search with zero included.

For `mixed`, `answer_mixed` takes the best visual region (chart/table) and the
best text region and concatenates their answers:

```
mixed            OK    top=p2-chart,p1-scope,p3-table  ans='Q3 This report covers fiscal year 2025.'
```

Measured: 10/10 correct, hit@1 10/10, hit@3 10/10, cited 8/10. Late fusion is
the only mode that answers the mixed question.

### 4.5 What each mode can and cannot see

| Mode | Can see | Cannot see |
|------|---------|------------|
| text-only | prose, captions | chart values, table rows |
| visual-only | chart/table structure | prose regions |
| early fusion | text + structure in one score | mixed questions needing two regions |
| late fusion | text + structure, two rankings | nothing in this fixture |

Late fusion has the best coverage because it never forces one region to carry
both modalities.

## 5. Answering and citation

### 5.1 Answering

`answer_from` dispatches by region kind:

- `chart`: `answer_chart` parses the query for `peak`/`highest`/`most`,
  `lowest`/`least`, `grow`/`change`/`delta ... from Qx to Qy`, and `in Qx`;
- `table`: `answer_table` parses for `largest`/`highest`/`most`,
  `smallest`/`lowest`/`least`, `total`/`sum`, and `share`/`percent`;
- `text`: `answer_text` picks the sentence with the most canonical-term overlap.

`visual_only=True` uses the summary form ("chart: 4 bars; max Q3=48; ...")
instead of the caption, so visual answers are self-contained.

### 5.2 Citations

`build_citation` builds a `Citation` with `region_id`, `page`, `kind`, `bbox`,
`quote`, and `evidence_terms`. The quote names the exact values used
(`Q3 = 48`, `total = 52`, `Engineering = 22/52 = 42%`). `validate_citation`
checks that every evidence term appears in the region's text or canvas.

Citation validity requires the cited region to be a gold region *and* the
evidence terms to be present. Measured: cited 5/10 text, 7/10 visual, 8/10
early, 8/10 late. The gap between correct and cited is the `mixed` question,
where the citation names `p2-chart` (a gold region) but the answer also needs
`p1-scope`; a single-region citation is incomplete for mixed questions.

### 5.3 Grounding rule

Every answer carries a Citation with page, bbox, and evidence terms. The
citation is valid only if it names a gold region and the evidence terms actually
appear in that region's text or canvas. This is the same grounding contract as
topic 34, extended to non-text regions: a chart citation quotes bar values, a
table citation quotes row values, and both are checkable against the canvas.

## 6. Measured results

### 6.1 Answer accuracy

| Mode | chart | table | text | mixed | Total |
|------|-------|-------|------|-------|-------|
| text-only | 0/3 | 0/4 | 2/2 | 0/1 | 2/10 |
| visual-only | 3/3 | 4/4 | 0/2 | 0/1 | 7/10 |
| early fusion | 3/3 | 4/4 | 2/2 | 0/1 | 9/10 |
| late fusion | 3/3 | 4/4 | 2/2 | 1/1 | 10/10 |

### 6.2 Retrieval quality

| Mode | hit@1 | hit@3 |
|------|-------|-------|
| text-only | 5/10 | 10/10 |
| visual-only | 9/10 | 9/10 |
| early fusion | 10/10 | 10/10 |
| late fusion | 10/10 | 10/10 |

hit@3 being 10/10 for text-only shows that retrieval finds every gold region;
the failure is answering, not retrieving.

### 6.3 Per-query trace (late fusion)

```
chart-peak       OK    top=p2-chart,p1-growth,p3-table  ans='Q3'
chart-q3-value   OK    top=p2-chart,p1-growth           ans='48'
chart-delta      OK    top=p2-chart,p1-growth           ans='10'
table-largest    OK    top=p3-table,p1-costs,p2-chart   ans='Engineering'
table-total      OK    top=p3-table,p1-costs,p2-chart   ans='52'
table-share      OK    top=p3-table,p1-costs            ans='42%'
table-lowest     OK    top=p3-table,p2-chart,p1-costs   ans='G&A'
text-scope       OK    top=p1-scope,p1-costs            ans='This report covers fiscal year 2025.'
text-figure      OK    top=p2-chart,p3-table            ans='Figure 1. Quarterly revenue.'
mixed            OK    top=p2-chart,p1-scope,p3-table   ans='Q3 This report covers fiscal year 2025.'
```

Every gold region appears in the top three for every query. The mixed question
retrieves `p2-chart`, `p1-scope`, and `p3-table`, and `answer_mixed` combines
`p2-chart`'s chart answer with `p1-scope`'s prose answer.

## 7. Cost model

| Mode | Ingest | Ingest ms | Query | Query ms | Context tokens | Visual tokens |
|------|--------|-----------|-------|----------|----------------|---------------|
| text-only | $0.0001 | 25 | $0.0004 | 77 | 106 | 0 |
| visual-only | $0.0015 | 900 | $0.0014 | 87 | 614 | 614 |
| early fusion | $0.0018 | 965 | $0.0017 | 163 | 630 | 508 |
| late fusion | $0.0015 | 925 | $0.0017 | 163 | 662 | 542 |

Ingest prices: text encode $0.0001/region (5 ms), visual encode $0.0005/page
(300 ms), alignment $0.0001/visual region (20 ms). Query prices: query
overhead $0.00001 (5 ms), MaxSim $0.000002/region (0.5 ms), generation
$0.002/1K tokens (0.02 ms/token). Early and late fusion charge two query
overheads (text + visual).

Observations:

- Visual ingest is 15x text ingest ($0.0015 vs $0.0001) because rendering and
  patching every page costs more than tokenizing captions.
- Early and late fusion cost more to query than single modes because they run
  both text and visual search.
- Late fusion reads the most context tokens (662) because it unions both
  rankings; early fusion reads 630; visual-only 614; text-only 106.
- Text-only is 17x cheaper per query than visual-only and answers 2/10. The
  modality decision is the cost lever: route prose questions to text, figure
  questions to visual, and only pay fusion when the question kind demands it.

### 7.1 Cost per correct answer

| Mode | Query cost | Correct | Cost/correct |
|------|-----------:|--------:|-------------:|
| text-only | $0.0004 | 2 | $0.000200 |
| visual-only | $0.0014 | 7 | $0.000200 |
| early fusion | $0.0017 | 9 | $0.000189 |
| late fusion | $0.0017 | 10 | $0.000170 |

Late fusion is the cheapest *per correct answer* despite not being the cheapest
per query, because it answers every question. This is the metric that matters
for a product, and it is the one a per-query cost review will miss.

### 7.2 Amortization

Ingest is a one-time cost. At 100 queries, late-fusion ingest amortizes to
$0.000015/query; at 1000 queries, $0.0000015/query. Below about 20 queries,
ingest dominates and a single-mode index is the cheaper choice. Above that, the
per-query cost drives the decision.

## 8. Ablations

### 8.1 No anchor placement

If derived tokens (`max`, `min`, `total`, `delta`, `share`) are not anchored to
their line, `max` lives only in the title patch. A query like "what was revenue
in Q3?" still matches `Q3` and `revenue` in the bar patches, but "which quarter
did revenue peak?" loses the `max` signal and may rank a non-peak bar equally.
Anchoring is what lets one patch carry both the label and its derived summary.

### 8.2 RRF including zero-score items

An RRF that appends every region with a zero score gives each query N extra
votes for the same fallback regions. The result is that late fusion degenerates
toward text-only: the same caption region wins every query, and chart/table
questions miss. Excluding zero-scoring items (and falling back only when both
rankings are empty) is what keeps the two modalities distinct.

### 8.3 Top-k at 1 versus 3

With k=1, visual-only hit@1 is 9/10; the single miss is `table-lowest`, where
`p2-chart` and `p3-table` tie on visual score and `p2-chart` sorts first by
region id. With k=3, both are present and hit@3 is 9/10. The lab reports k=3
because production reranks and the gold region just needs to be in the candidate
set.

### 8.4 No synonym mapping

Without the canonical vocabulary (`peak` -> `max`, `grew` -> `delta`,
`share` -> `percent`), BM25 and MaxSim match only exact tokens. "What share of
operating costs is Engineering?" would match `share` and `engineering` in the
table patches; without mapping, `percent` would not match `share` and the
citation would lack evidence terms. The mapping is small but load-bearing.

### 8.5 Text-only fallback for empty visual ranking

If `visual_search` returns nothing (no visual intent terms), late fusion falls
back to text search. Without the fallback, a pure-prose query routed to visual
mode would return an empty ranking and crash `run_query`. The fallback is the
same safety net as topic 34f's abstention: when the index has nothing, say so
rather than guess.

## 9. Failure modes and mitigations

### 9.1 Unreadable chart or table

`read_chart` asserts bar length equals value and raises `ValueError` on
mismatch. A malformed canvas crashes indexing. A real parser produces partial
data; the lab's assertion is a simplifying assumption.

**Mitigation:** parse defensively, mark the region as unreadable, route around
it, and alert on parse failures. A chart the system cannot read is a hole, not
a low score.

### 9.2 Missing derived token

If `max` is not extracted from the chart, "which quarter did revenue peak?"
loses its strongest signal and may return a non-peak bar. Anchor placement is
what puts `max` on the Q3 line's patch.

**Mitigation:** unit-test every derived token against sample canvases; test
anchor placement explicitly; treat extraction coverage as a metric.

### 9.3 Wrong modality routed

A prose question sent to visual mode returns a chart summary ("chart: 4 bars;
...") that is factually true but not the answer. A figure question sent to text
mode returns the caption ("Figure 1. Quarterly revenue.") which is also true
but unanswerable.

**Mitigation:** classify the query kind (chart/table/text/mixed) before
choosing the mode; route chart/visual-intent queries to visual or fusion; route
prose queries to text. The lab's `visual_intent` gate is the seed of such a
classifier.

### 9.4 Mixed question with one region

Early fusion returns one region, so it cannot answer `mixed` (which needs a
chart value and a prose period). A single-region answer is incomplete even
when both facts are in the top three.

**Mitigation:** detect multi-region questions (conjunctions, "and", "but")
and decompose; run `answer_mixed` over the top regions; cite each region for
its half of the answer.

### 9.5 Canonical vocabulary gaps

A query term not in `SYNONYMS` and not a stopword passes through unchanged.
"operating expenditure" would not map to `cost` and might miss the table. The
vocabulary is hand-written and small.

**Mitigation:** grow the synonym table from query logs; fall back to raw token
overlap when no canonical match exists; monitor out-of-vocabulary terms.

### 9.6 Citation incompleteness for mixed answers

The mixed answer cites `p2-chart` (the first region) but the answer also draws
on `p1-scope`. A single citation under-attributes.

**Mitigation:** emit one citation per answer part in mixed mode; validate each
citation against its own region; show the user which region supplied which
fact.

### 9.7 Evaluation is in-sample

The gazetteer-equivalent (the synonym table and canonical terms) was written
against this corpus, and the queries were written against the graph of facts.
The 10/10 late-fusion number is in-sample.

**Mitigation:** hold out documents and queries; write the canonical vocabulary
before seeing the test set; measure per-kind accuracy, not just aggregate.

## 10. Multimodal RAG versus text RAG versus visual RAG versus hybrid

| Property | Text RAG | Visual RAG | Early fusion | Late fusion |
|----------|----------|------------|--------------|-------------|
| Unit of retrieval | passage | patch grid | one joint vector | two rankings |
| Chart questions | 0/3 | 3/3 | 3/3 | 3/3 |
| Table questions | 0/4 | 4/4 | 4/4 | 4/4 |
| Text questions | 2/2 | 0/2 | 2/2 | 2/2 |
| Mixed questions | 0/1 | 0/1 | 0/1 | 1/1 |
| Total | 2/10 | 7/10 | 9/10 | 10/10 |
| Query cost | $0.0004 | $0.0014 | $0.0017 | $0.0017 |
| Cost per correct | $0.00020 | $0.00020 | $0.000189 | $0.000170 |

### 10.1 When text RAG wins

Single-fact lookup over prose. "What period does the report cover?" is answered
from one sentence at a tenth of the cost. Most RAG queries are this shape; text
RAG should be the default.

### 10.2 When visual RAG wins

Questions whose answer is only in a figure. "Which quarter did revenue peak?"
and "what is the total operating cost?" have no text answer. Visual RAG is
necessary for dashboards, reports, and filings that carry data in charts and
tables.

### 10.3 When early fusion wins

When one region can carry both the text and the structure signal and the
question is single-region. It is cheaper than late fusion (one ranking, one
score) and nearly as accurate (9/10 vs 10/10 here). The miss is the mixed
question, which early fusion cannot represent.

### 10.4 When late fusion wins

Mixed questions and any question where the best text region and the best
visual region differ. It keeps both rankings and merges them, so it never
forces one region to carry both modalities. It is the most accurate mode here
and the cheapest per correct answer.

### 10.5 The router

A production router classifies the question:

- prose fact lookup -> text-only;
- chart/table data question -> visual-only;
- "and" across a figure and prose -> late fusion;
- unsure -> early fusion, then fall back to text.

The router's errors are the system's errors. Measure them separately.

## 11. Production architecture

### 11.1 Ingest pipeline

```
documents
  -> parse (34a) and OCR (34b)
  -> segment into regions (text, chart, table, figure)
  -> render each region to a canvas
  -> read_chart / read_table for visual regions
  -> build patch grids (PATCH_ROWS x PATCH_COLS)
  -> build text index (BM25 over captions + prose)
  -> build patch index (MaxSim over patch tokens)
  -> index: region store + text index + patch index
```

Every region needs an id, a page, a bbox, and a kind. The bbox is the citation
target: a chart citation points at the chart's bounding box on page 2, not at
the document.

### 11.2 Region store

```
regions(region_id, page, kind, bbox, text, canvas, data, structural_tokens)
text_index(region_id, term, frequency)
patch_index(region_id, patch_row, patch_col, token)
```

For most RAG products, Postgres tables are enough: the region index is small
(thousands to millions of regions) and queries are top-k over a candidate set.
Use a vector store only when the text index is dense; the lab's BM25 shows that
sparse is often sufficient for caption-level retrieval.

### 11.3 Query planner

```
1. Classify question kind (chart/table/text/mixed) from visual-intent cues.
2. Route: text -> text_search; chart/table -> visual_search; mixed -> late_search.
3. Retrieve top-k from each chosen index.
4. Answer from the top region(s): answer_chart / answer_table / answer_text.
5. Build and validate the citation.
6. Fall back to text if the chosen index returns nothing.
```

The plan is also the explanation shown to the user: "I read Figure 1 on page 2
and the scope note on page 1."

### 11.4 Serving

- Cache patch grids and text vectors by region version.
- Batch visual encoding: rendering a page once serves all its regions.
- Circuit-break fusion: if the text and visual rankings disagree, return both
  with a warning or escalate.
- Rate-limit visual queries per tenant; they are the expensive mode.
- Stream the answer and the citation as soon as the terminal region is known.

### 11.5 Security

- Tenant isolation: filter regions by tenant before search, not after.
- Permission-aware regions: a chart may be visible while its source row is not;
  cite only what the user may see.
- Prompt injection: a rendered canvas can contain instructions; treat it as
  data, never let it shape the planner.
- Audit: log every region, page, and bbox used in an answer, with document ids.

## 12. Observability and SLOs

### 12.1 Metrics

| Metric | Definition | Target (example) |
|--------|------------|------------------|
| `parse_coverage` | regions with a readable canvas / regions | > 95% |
| `text_hit_rate` | prose queries answered by text-only | domain target |
| `visual_hit_rate` | chart/table queries answered by visual-only | domain target |
| `fusion_answer_rate` | mixed questions answered by late fusion | domain target |
| `citation_valid_rate` | sampled citations that validate | > 95% |
| `region_not_found_rate` | queries whose gold region is absent | 0 |
| `p95_text_latency_ms` | text-only query p95 | < 100 |
| `p95_visual_latency_ms` | visual-only query p95 | < 500 |
| `p95_fusion_latency_ms` | fusion query p95 | < 1000 |
| `query_cost_per_correct` | total cost divided by correct answers | budget |

### 12.2 Alerts

- `parse_coverage` drops after a parser or OCR change.
- `visual_hit_rate` drops: patch grid too coarse or vocabulary missing terms.
- `citation_valid_rate` drops: evidence terms no longer match the canvas.
- `query_cost_per_correct` rises: the mix shifted toward expensive modes.
- Any region accessed outside the tenant: page immediately.

### 12.3 Evaluation suites

1. **Region golden set.** Regions with labeled kind, bbox, and canvas.
2. **Reader golden set.** Charts and tables with labeled series/rows; test
   `read_chart` / `read_table` against renderings.
3. **Modal QA set.** Chart, table, text, and mixed questions with expected
   answers and gold regions; report per-kind accuracy.
4. **Router set.** Queries labeled text/visual/early/late; measure misroute
   rate.

Report per-kind accuracy. Aggregate accuracy hides that text RAG answers zero
chart questions.

## 13. How this lands in Project 1

Project 1
(`phase-03-embeddings-rag/project-01-rag-service`) has chunking, tokens, and a
BM2R/embedding retrieval path. Multimodal RAG suggests an optional module, not
a rewrite.

### 13.1 A region module

`domain/regions.py`:

```python
@dataclass(frozen=True)
class Region:
    region_id: str
    page: int
    kind: str  # text | chart | table | figure
    bbox: tuple[int, int, int, int]
    text: str
    canvas: str | None
    data: dict[str, object]

@dataclass(frozen=True)
class Citation:
    region_id: str
    page: int
    kind: str
    bbox: tuple[int, int, int, int]
    quote: str
    evidence_terms: tuple[str, ...]
```

Keep it storage-agnostic. The lab's `Region` and `Citation` are a good shape.

### 13.2 A retriever interface

`domain/retriever.py`:

```python
class Retriever(Protocol):
    def retrieve(self, query: str, k: int = 5) -> list[Retrieved]: ...

class TextRetriever:
    def retrieve(self, query: str, k: int = 5) -> list[Retrieved]: ...

class VisualRetriever:
    def retrieve(self, query: str, k: int = 5) -> list[Retrieved]: ...

class FusionRetriever:
    def retrieve(self, query: str, k: int = 5) -> list[Retrieved]: ...
```

`Retrieved` carries the region, score, and rank. The existing citation model
from topic 34 wraps the result.

### 13.3 A router

`domain/router.py`:

```python
def choose_mode(query: str) -> str:
    if is_mixed(query):
        return "late"
    if has_visual_intent(query):
        return "visual"
    return "text"
```

Start with rules, log every decision, and only then train a classifier.

### 13.4 Migration

1. Add region segmentation to the ingest pipeline (parse + OCR from 34a-34b).
2. Build text and patch indexes for one corpus (a report with charts).
3. Shadow-run visual and fusion retrieval on production queries; compare to
   text retrieval.
4. Enable fusion for queries where the router detects visual intent.
5. Keep text retrieval as the fallback forever.

## 14. Exercises

### Exercise 1 - Render and read a chart

Take `render_chart` and `read_chart`. Feed them a series where one bar length
does not match its value. Confirm the `ValueError`. Then make `read_chart`
tolerant: skip malformed lines instead of raising, and mark the region
unreadable.

Expected: the lab crashes today; a production parser must not crash on one bad
chart.

### Exercise 2 - Change the patch grid

Set `PATCH_ROWS = 2`, `PATCH_COLS = 3` and re-run. Which query regresses?

Expected: coarser patches mix tokens from different lines; `max` may move off
the Q3 line and the chart-peak query can flip to Q2 or Q4. Restore 4x6 and
explain why patch resolution matters for derived tokens.

### Exercise 3 - Break a derived token

Remove `max` from the chart's structural tokens and re-run `chart-peak`.

Expected: MaxSim loses the peak signal; `chart-peak` returns Q2 or Q4. This is
the extraction-gap failure in miniature: a missing token is a hole, not a low
score.

### Exercise 4 - Include zero-score items in RRF

Change `late_search` to call `text_search` and `visual_search` with
`include_zero=True`. Re-run all ten queries.

Expected: late fusion collapses toward text-only; chart and table questions
miss because the same caption region wins every query. Restore `include_zero=False`
and explain why zero-scoring items must not vote.

### Exercise 5 - Answer the mixed question without decomposition

Change `answer_mixed` to use only the top region (like early fusion). Re-run
`mixed`.

Expected: the answer contains Q3 but not "fiscal year 2025", or vice versa.
Reinstate the two-region version and explain why mixed questions need two
regions.

### Exercise 6 - Add a query-kind classifier

Write `classify(query)` that returns `chart`, `table`, `text`, or `mixed`
from visual-intent cues and conjunctions. Wire it into `run_query` so the mode
is chosen automatically. Re-run all ten queries.

Expected: chart/table questions go to visual or late fusion; text questions go
to text; mixed goes to late fusion. Accuracy should stay at 10/10 for late
fusion.

### Exercise 7 - Measure cost per correct answer

Compute cost per correct answer for all four modes. Rank them.

Expected: late fusion is cheapest per correct despite not cheapest per query.
The metric changes the ranking.

### Exercise 8 - Add a region outside its gold page

Move `p2-chart` to page 3 and re-run. What changes in the citations?

Expected: citations point at page 3 for chart questions. The bbox and page are
the citation target; moving a region moves its citation.

### Exercise 9 - Add a text fallback to visual mode

If `visual_search` returns an empty ranking, fall back to `text_search`.
Re-run `text-scope` in visual mode.

Expected: visual mode now returns `p1-scope` instead of crashing or returning
an empty answer. The answer will still miss (caption is not data), but the
system does not crash.

### Exercise 10 - Compare per-kind cost

Compute query cost per kind (chart, table, text, mixed) for late fusion.

Expected: mixed questions cost most (two regions, two citations); text
questions cost least. A per-kind cost breakdown shows where the money goes.

## 15. Syllabus mapping

| Syllabus item | Where it is covered |
|---------------|---------------------|
| Retrieval across text and non-text regions | 1, 4, 6 |
| Chart and table reading from rendered regions | 3.2, 3.3, 5.1 |
| Span offsets and region grounding | 3.1, 5.2, 11.2 |
| ColPali late interaction (MaxSim over patches) | 2.1-2.3, 3.3 |
| Early fusion (one joint vector) | 4.3 |
| Late fusion (RRF over text and visual) | 4.4 |
| Citations with page, bbox, evidence terms | 5.2-5.3 |
| Text-only versus visual-only versus fusion | 4.5, 6.1-6.3, 10 |
| Cost model: ingest, query, per correct answer | 7 |
| Parsing linkage to 34a and 34b | 3.2, 11.1, 13.4 |
| Failure modes and mitigations | 9 |
| Production checklist | 11-12 |
| Exercises | 14 |

## 16. Sources and what was taken from each

### ColPali - "Document Image Analysis with Visual Language Models" (arXiv:2407.01547)

- Render each page to an image and encode it as patch embeddings.
- MaxSim late interaction: per-query-token max over patch dot products, summed.
- One multi-vector index per page supports many query shapes from one encoding.

What the lab changes: trained VLM patches become structural token sets over an
ASCII canvas; pixels become rendered text; the dense text encoder becomes BM25
over canonical terms. The architecture is preserved; the absolute numbers are
not comparable.

### Early multimodal RAG surveys (2024-2025)

- The failure mode: text RAG cannot read figures, and captions are not data.
- The remedy: index figures and tables separately, route by modality, fuse.
- Citation grounding: point at the region, page, and bounding box, not the
  document.

### Topic 34 - citations and grounding

- The Citation record (region_id, page, kind, bbox, quote, evidence_terms).
- The grounding rule: a citation is valid only if it names a gold region and
  the evidence terms appear in that region's text or canvas.
- The answer ok / citation ok distinction.

### Topic 34a - document parsing

- Region segmentation is the precondition: a chart must be a region before it
  can be indexed. The parser from 34a supplies the canvas and the bbox.

### Topic 34b - OCR

- OCR is the precondition for image-heavy documents: the canvas is what OCR
  produces, and `read_chart` / `read_table` are the structural readers that
  turn OCR output into queryable data.
