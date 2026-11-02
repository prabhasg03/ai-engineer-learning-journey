# Topic 29 — Chunking strategies compared

**Phase:** 4 (RAG that survives production) · **Before:** Topics 24, 28
**Sources:** [Pinecone — Chunking Strategies for LLM Applications](https://www.pinecone.io/learn/chunking-strategies/) · [NVIDIA — Finding the Best Chunking Strategy for Accurate AI Responses](https://developer.nvidia.com/blog/finding-the-best-chunking-strategy-for-accurate-ai-responses/)
**Implementation:** [`implementation/chunking_lab.py`](implementation/chunking_lab.py) · **Tests:** [`implementation/test_chunking_lab.py`](implementation/test_chunking_lab.py) · **Recorded run:** [`implementation/chunking_lab_cmd_output.txt`](implementation/chunking_lab_cmd_output.txt)

**Done when:** you compare strategies empirically on your own corpus and defend a choice plus its flip conditions.

**Short answer for this corpus:** use **structural (Markdown-aware) chunking** with a section-first unit, a target around 600–1,200 characters, and a hard cap that is checked in tokens as well as characters. On the lab fixture, fixed windows at 1,200 characters score marginally better on hit@5/MRR, but that result is a measurement artefact of packing several sections into one chunk. Structural chunking keeps tables and code fences intact, preserves the heading path for citations, and still reaches hit@5 = 1.000. The choice flips when the corpus loses reliable structure or when the query mix moves to broad synthesis; those conditions are spelled out in §10.

---

## 1. What chunking actually decides

A RAG system does not retrieve documents. It retrieves **chunks**, embeds those chunks, and puts the winning chunks in the generator's context. Chunking therefore makes four decisions at once:

1. **What unit gets a vector.** The embedding is a summary of everything inside the chunk. If two topics share a chunk, the vector is a blur of both.
2. **What unit can be ranked.** A chunk is the atomic unit of retrieval. If the answer is split across two chunks, no single rank can contain it unless the retriever returns both and the generator can join them.
3. **What unit can be cited.** A citation points at a chunk. If the chunk starts mid-sentence or omits its heading, the citation is hard to verify and hard for a human to trust.
4. **What the generator sees.** Chunks consume context tokens. Too many small chunks waste context on fragments; too few large chunks bury the answer in noise.

Pinecone frames the same trade-off as two constraints: the chunk must fit the embedding model's context window, and it must contain information that is useful for search. A chunk that is syntactically valid but semantically empty is still a bad chunk. The article's rule of thumb is a good one: **if the chunk makes sense to a human without the surrounding context, it will probably make sense to the model**.

That rule explains why "chunk size" is not a single number. It is a property of the document's structure, the embedding model's tokenizer and window, the query distribution, and the generator's context budget.

### 1.1 The four families in one table

| Family | Boundary signal | Strength | Weakness | Typical failure |
|---|---|---|---|---|
| Fixed | Character or token count | Trivial, fast, predictable size | Ignores all structure | Cuts sentences, tables, code |
| Recursive | Separator hierarchy | Cheap, respects paragraphs/sentences | Still structure-blind for tables/code | Splits a section that should stay whole |
| Semantic | Embedding distance between sentence windows | Follows topic shifts | Costly, unstable threshold, no size guarantee | Cuts inside an argument; tiny chunks |
| Structural | Document markup (headings, tables, fences) | Preserves meaning and citation context | Needs reliable markup | Malformed Markdown, giant sections |

The rest of this note implements each family, measures them on one corpus with one retriever, and then defends a choice.

---

## 2. Mechanics of each strategy

### 2.1 Fixed-size chunking

Fixed chunking ignores content. Given text of length `N`, a window `L`, and overlap `O`, the step is:

```
step = L - O
chunk_i = text[i * step : i * step + L]      for i = 0, 1, 2, ...
count   = ceil((N - L) / step) + 1           (for N > L)
```

The implementation in `chunking_lab.py` is exactly this loop:

```python
step = max_chars - overlap_chars
start = 0
while start < len(text):
    end = min(start + max_chars, len(text))
    chunks.append(Chunk(text=text[start:end], start=start, end=end, ...))
    start += step
```

Properties:

- **Size is guaranteed** (except the last chunk). That is valuable when the embedding model has a hard window or when you need predictable token cost.
- **Boundaries are arbitrary.** A cut can land in the middle of a word, sentence, table row, or fenced code block. The lab counts these as `mid_sentence_cuts`, `table_cuts`, and `broken_fences`.
- **Overlap buys back some context** at the cost of duplicate tokens and duplicate retrieval hits. Overlap does not repair a broken table; it only makes the neighbouring chunk contain part of the same content.
- **It is the correct baseline.** Pinecone explicitly recommends starting with fixed-size chunking and iterating only when it is insufficient. A baseline you can beat is more useful than an untested sophisticated chunker.

Why it can win a retrieval metric: a large fixed window packs several sections together. If the evaluation asks "does one chunk contain all the required terms?", a large window is more likely to satisfy the test, even though the chunk is semantically muddy. This is the central confound in the lab results (§6).

### 2.2 Recursive chunking

Recursive chunking tries the coarsest separator first, then recurses into any piece that is still too large. The separator order is the design:

```
"\n\n"  paragraph
"\n"    line
". "    sentence
"; "    clause
" "     word
""      hard character split
```

Pseudocode:

```
split(text, limit, separators):
    if len(text) <= limit: return [text]
    for sep in separators:
        if sep occurs in text:
            pieces = text.split(sep), keeping the separator
            for each piece:
                if piece <= limit: keep it
                else: split(piece, limit, remaining separators)
            return pieces
    return hard_split(text, limit)
```

The lab then **greedily merges adjacent leaves** while they fit:

```python
if len(buffer) + len(piece) <= max_chars:
    buffer += piece
else:
    merged.append(buffer)
    buffer = piece
```

This is the same idea as LangChain's `RecursiveCharacterTextSplitter`, which Pinecone describes as a middle ground between a single-character split and a semantic splitter: it preserves natural boundaries when possible while still enforcing a size cap.

Properties:

- **No mid-sentence cuts** on ordinary prose, because sentence punctuation is in the hierarchy. The lab records zero mid-sentence cuts for all recursive settings.
- **Cheap.** No embedding calls, no model dependency, deterministic.
- **Still blind to tables and fences.** A Markdown table is just lines; recursive splitting will happily cut between rows. A fenced code block is just text; it can be cut between statements.
- **Merge policy matters.** Merging leaves greedily can recombine paragraphs that the separator split for a reason. The cap prevents oversize, but it does not preserve section identity.

Recursive is the right default for **unstructured or semi-structured prose** where headings are absent or unreliable. It is not a substitute for a parser when the document has tables or code.

### 2.3 Semantic chunking

Semantic chunking uses embeddings to find topic shifts. The version implemented here follows the algorithm Pinecone attributes to Greg Kamradt:

1. Split the document into sentences.
2. Embed each sentence (or a window of sentences).
3. For each adjacent pair of windows, compute a distance.
4. Cut where the distance is above a threshold.

The lab uses a window of two sentences on each side and cosine distance:

```
left  = mean(embed(sentence[i-window : i]))
right = mean(embed(sentence[i : i+window]))
distance[i] = 1 - cosine(left, right)
threshold   = percentile(distance, breakpoint_percentile)   # default 0.75
breakpoint  = distance[i] > 0 and distance[i] >= threshold
```

Then it packs sentences into chunks, cutting at a breakpoint or when the next sentence would exceed `max_chars`. A sentence longer than the cap is hard-split.

Properties:

- **Follows meaning, not punctuation.** It can keep a multi-sentence explanation together and cut between two paragraphs that share a heading but change topic.
- **The threshold is a parameter, not a truth.** A percentile makes the number of cuts relative to the document, which is more stable than a fixed cosine threshold, but it still changes with the embedding model, the window size, and the document length.
- **It has no size guarantee by itself.** A semantic chunk can be tiny or larger than the embedding window. The `max_chars` guard is mandatory, and the lab still records `mid_sentence_cuts` when a long sentence is hard-split.
- **It costs one embedding per sentence window at ingest.** That is usually acceptable at corpus scale, but it makes re-chunking expensive and it adds a model dependency to the ingestion path.
- **It can underperform on short documents.** With few sentences, the percentile has little signal. The lab's semantic results are the weakest of the four families on this fixture.

Pinecone also describes **contextual chunking** with LLMs: prepend a generated description of the whole document to each chunk before embedding. That is a different technique from semantic boundary detection, but it addresses the same problem: a chunk can lose the context that made it meaningful. The lab does not implement LLM contextualisation because it would require a model call; the structural heading path is the cheap deterministic analogue.

### 2.4 Structural chunking

Structural chunking reads the document's markup. The lab implements a Markdown-aware chunker:

- `#`–`######` headings start sections.
- A section's body is split into **blocks**: prose, table, or fenced code.
- A **table** is atomic: all its rows stay together.
- A **fenced code block** is atomic: the opening fence, body, and closing fence stay together.
- Prose blocks are packed greedily up to `max_chars`.
- A table or code block that exceeds the cap is emitted as an **intentional oversize exception**, not cut.
- Every chunk carries its `heading_path` in metadata, and the first chunk of a section includes the heading text so the retrieved passage is self-describing.

The core loop:

```python
for block in blocks:
    if block_kind in {"table", "code"}:
        flush()                 # close the current prose group
        group = [block]         # atomic
        flush()
        continue
    if group and group_len + len(block_text) > max_chars:
        flush()
    group.append(block)
```

This is the strategy NVIDIA's study calls **section-level chunking** (splitting on the document's native layout sections), and it is closely related to what Pinecone calls **document-structure-based chunking** for PDFs, DOCX, HTML, Markdown, code, and LaTeX.

Properties:

- **Preserves meaning at the boundary.** A table is never half a table; a code sample is never half a sample.
- **Preserves citation context.** The heading path (`Returns Handbook > Exclusions`) tells the generator and the user where the passage came from.
- **Produces variable-size chunks.** Sections can be one sentence or several pages. The hard cap and the oversize flag are how you handle the tail.
- **Depends on clean markup.** If the source is a scanned PDF converted to plain text, headings may be lost. If the Markdown is malformed, the parser may see one giant section.
- **Can be too granular.** A document with a heading every two sentences produces many tiny chunks. That is a precision win and a context loss; a reranker or a sentence-window expansion can compensate.

### 2.5 The variants the sources mention but the lab does not implement

For completeness, because the topic asks for the mechanics of the families and the sources cover more than four:

- **Sentence-window retrieval (Pinecone).** Index individual sentences, retrieve the best sentence, then expand to a window of neighbouring sentences before generation. This gives sentence-level precision with paragraph-level context. It is a retrieval-time expansion, not a different ingest-time chunker.
- **LLM-based / contextual chunking (Pinecone).** Ask a model to propose boundaries, or prepend a document-level summary to each chunk. Higher quality, higher cost, non-deterministic.
- **Page-level chunking (NVIDIA).** Each PDF page is one chunk. The study found this the most consistent strategy on its benchmark; it also gives stable citation boundaries because page numbers do not depend on a chunk-size parameter.
- **Agentic chunking.** An agent proposes and validates chunk boundaries using tools. Interesting, but out of scope for an offline lab.

The lab's four families are the ones the syllabus names; the variants are useful context for interpreting the source findings.

---

## 3. What the sources actually found

### 3.1 Pinecone: start simple, then earn complexity

The Pinecone article's practical recommendations, in the order it gives them:

1. **Fixed-size chunking is the best path in most cases.** Start there and iterate only after determining it insufficient. This is a strong prior against starting with a complicated semantic pipeline.
2. **Respect the embedding model's context window.** Different models tokenize differently; estimate tokens accurately. Exceeding the window can truncate the chunk before it is embedded, which silently removes the information you thought you indexed.
3. **Choose a size that makes sense to a human without surrounding context.** That is the semantic test, not a fixed number.
4. **Use content-aware methods when structure exists.** Sentence/paragraph splitting, recursive character splitting, and document-structure-based chunking all preserve more meaning than a blind window.
5. **Semantic chunking is experimental.** It groups sentences by embedding distance and cuts at topic shifts, but it is not a guaranteed win and it adds cost and parameter sensitivity.
6. **Metadata matters.** Attach source, heading, page, and other fields so retrieval can filter and the generator can cite.

The article also names the core trade-off explicitly: smaller chunks give more precise vectors but less context; larger chunks give more context but may introduce noise and dilute the vector. There is no universal size.

### 3.2 NVIDIA: page-level chunking was the most consistent

NVIDIA's 2025 study is the useful counterweight to "semantic is always better". It tested three primary approaches across several financial and technical document datasets:

- **Token-based fixed chunking** at 128, 256, 512, 1,024, and 2,048 tokens, with 15% overlap. The study tested 10%, 15%, and 20% overlap and found 15% best on FinanceBench at 1,024 tokens, while noting this was not a full grid search and aligns with the common 10–20% industry range.
- **Page-level chunking**, where each page is one chunk.
- **Section-level chunking**, using a document parser to follow headings and layout.

Headline results:

- **Page-level chunking had the highest average end-to-end RAG accuracy (0.648) and the lowest standard deviation (0.107)** across the tested datasets. It was the most consistent strategy, not necessarily the best on every dataset.
- **Optimal size varied by dataset even within similar document types.** FinanceBench performed best at 1,024 tokens; Earnings at 512 tokens; KG-RAG with page-level chunking.
- **Extreme sizes underperformed.** 128 and 2,048 tokens were generally worse than medium sizes. KG-RAG was worst at 128 tokens (0.421); RAGBattlePacket and FinanceBench declined at 2,048 tokens.
- **Query characteristics changed the optimum.** Factoid queries in DigitalCorpora767 and Earnings favoured smaller chunks (256–512 tokens), while complex analytical queries in FinanceBench and RAGBattlePacket benefited from larger chunks or page-level boundaries.
- **Tables and charts were preserved as complete units**, not chunked, in the NVIDIA pipeline. That is the same atomicity principle as the lab's structural chunker.

NVIDIA's recommendations are explicitly a starting point, not a law: start with page-level chunking, refine by content type, consider query type, and test multiple approaches on your own data. The study's strongest transferable claim is **variance reduction**: the best average strategy is valuable because it is robust, not because it wins every dataset.

### 3.3 Reconciling the two sources

They agree on more than they disagree:

| Question | Pinecone | NVIDIA | Synthesis |
|---|---|---|---|
| Where to start? | Fixed-size | Page-level | Start with the simplest boundary your documents actually have |
| Is semantic better? | Experimental, not guaranteed | Not the winner; page-level was more consistent | Do not assume semantic wins; measure |
| What size? | Human-meaningful, model-window-bound | Dataset- and query-dependent | Sweep sizes on your own queries |
| Structure? | Use content-aware/document-structure methods | Section/page-level; preserve tables | Use structure when it is reliable |
| Evaluation? | Iterate, measure | Test multiple strategies on your data | The only defensible choice is a measured one |

The lab is the third column: a controlled comparison on one corpus, with the retriever held constant.

---

## 4. The lab design

### 4.1 Corpus

`SAMPLE_DOCS` contains four Markdown documents:

| Doc ID | Content | Structure |
|---|---|---|
| `returns` | Returns handbook: windows, exclusions, damaged shipments | H1/H2 headings, a table, prose |
| `warranty` | Warranty coverage, batteries, claims | H1/H2 headings, prose |
| `api` | API errors, idempotency, rate limits | H1/H2 headings, fenced code, prose |
| `billing` | Refunds, invoices, plan changes | H1/H2 headings, a table, prose |

Total: **6,481 characters, about 1,621 tokens** by the lab's estimator. This is deliberately small. It is a fixture for comparing mechanics, not a benchmark that generalises to a production corpus.

### 4.2 Queries

Eight queries, each with an expected document and a set of **required terms** that must appear in the same chunk for a hit:

| Query ID | Question | Required terms |
|---|---|---|
| `q-standard-window` | How long do customers have to return a standard item? | `30 days`, `original packaging` |
| `q-phone-window` | What is the return window and requirement for phones? | `phones`, `7 days`, `activation lock` |
| `q-exclusions` | Which items are excluded from the standard return policy? | `sale items`, `gift cards` |
| `q-damage` | What should a customer do after a damaged shipment? | `48 hours`, `photograph`, `shipping label` |
| `q-battery` | How long is the warranty on batteries? | `batteries`, `6 months` |
| `q-refund` | How long do refunds take? | refund timing terms |
| `q-error` | What does the database error mean? | error terms |
| `q-idempotency` | How do I make a retry safe? | idempotency terms |

The required-terms rule is intentionally strict. It measures whether one chunk contains the **complete** answer, not whether the retriever can find a chunk that mentions part of it. That strictness is why chunk size matters so much in the results.

### 4.3 Retriever held constant

Every strategy is evaluated with the **same BM25 index** over the chunks it produced. Only the chunker changes. This isolates the chunking decision from embedding-model differences, fusion choices, and reranking. It also means the results are lexical, not semantic: a chunk wins if it contains the query terms and the required terms. That is a limitation, and it is stated in §9.

### 4.4 Metrics

| Metric | Definition | Why it matters |
|---|---|---|
| `chunks` | Number of chunks produced | Cost and granularity |
| `avg_tok` | Mean estimated tokens per chunk | Context budget |
| `p95` | 95th-percentile token count | Tail risk against the embedding window |
| `hit@5` | Fraction of queries whose answer chunk is in the top 5 | End-to-end retrievability |
| `MRR` | Mean reciprocal rank of the first answer chunk | Ranking quality, not just presence |
| `mid-cut` | Chunks that begin or end mid-sentence | Boundary damage |
| `table-cut` | Chunks that split a Markdown table | Structural damage |
| `fence` | Chunks with an unbalanced code fence | Structural damage |

The boundary counters are the part most chunking comparisons omit. A strategy can have a good hit rate and still produce chunks that are unusable as citations.

---

## 5. Implementation walkthrough

The module is dependency-free and deterministic. The important pieces:

### 5.1 `Chunk` and provenance

```python
@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    start: int
    end: int
    strategy: str
    metadata: Mapping[str, object]
```

`start`/`end` are character offsets into the source. They are what make a citation verifiable. `strategy` and `metadata` make the chunk self-describing for debugging and for downstream filtering.

### 5.2 `fixed_chunks`

Validates `max_chars > 0` and `0 <= overlap < max_chars`, then walks the text in steps. No content awareness. The chunk ID includes the strategy and index, so two strategies can coexist in one index without collisions.

### 5.3 `recursive_chunks`

`_recursive_split` returns leaves; `_merge_pieces` greedily packs them. The separator list is a module constant, so the behaviour is reproducible. The merge step is what turns a list of sentences into reasonably sized chunks without exceeding the cap.

### 5.4 `semantic_chunks`

`HashingEncoder` is a deterministic stand-in for a provider embedding model: signed feature hashing over word unigrams and bigrams, 256 dimensions, SHA-256 for stable bucket assignment. It is not a semantic model in the way `text-embedding-3` is, but it reproduces the **mechanics** of semantic boundary detection: similar vocabulary yields similar vectors, topic shifts yield distance spikes. The notes call this out because the measured numbers are fixture-specific; they are not a claim about a real embedding model.

The encoder:

```python
def embed(self, text):
    vector = [0.0] * self.dimensions
    for feature in self._features(text):
        index = self._stable_int(feature) % self.dimensions
        sign = 1.0 if self._stable_int(feature + "#sign") % 2 == 0 else -1.0
        vector[index] += sign
    return normalise(vector)
```

The semantic chunker then computes window distances, takes the 75th percentile as the threshold, and cuts at distances at or above it. The `distgreater_zero` guard prevents a document of repeated text from producing a breakpoint at every sentence.

### 5.5 `structural_chunks`

`_sections` parses headings and builds a heading path. `_blocks` classifies each block as `prose`, `table`, or `code`. The packer flushes prose before a table or code block, emits the atomic block, and continues. The `heading_path` is attached to every chunk. The `kind` metadata (`prose`, `table`, `code`, `mixed`) is useful for downstream routing: a table chunk may deserve a different prompt or a different reranker feature.

### 5.6 Evaluation

`evaluate` builds the chunks, indexes them with BM25, runs each query, and finds the first chunk that contains **all** required terms. `_contains_required` normalises case and whitespace. The rank is the position in the BM25 result list; `None` means "not in the top 5".

### 5.7 Profiling and recommendation

`profile_corpus` detects headings, tables, code fences, and average document length. `recommend_chunking` is a policy, not a learned model:

```python
if profile.has_tables or profile.has_code:
    return "structural", "Tables/code need atomic boundaries; ..."
if profile.query_kind == "broad-synthesis":
    return "structural", "Broad questions need larger, section-level context, ..."
if profile.has_headings:
    return "recursive", "Headings exist but no tables/code; recursive ... is cheaper."
return "semantic", "Unstructured prose with vocabulary drift ... verify with a real model."
```

The policy is deliberately conservative: structure wins when it exists and when atomicity matters; semantic is the fallback for unstructured prose, with a warning to verify.

---

## 6. Measured results

Recorded in `chunking_lab_cmd_output.txt`:

```
strategy     size chunks avg_tok p95  hit@5    MRR   mid-cut table fence
fixed         300     23    70.5     75    0.750  0.656      19     0     0
fixed         600     13   124.7    150    1.000  0.938       9     0     0
fixed        1200      8   202.6    300    1.000  0.938       4     0     0
recursive     300     28    58.3     74    1.000  0.771       0     0     0
recursive     600     15   108.5    148    1.000  0.812       0     0     0
recursive    1200      8   203.0    297    1.000  0.875       0     0     0
semantic      300     35    46.7     73    0.750  0.542       2     0     0
semantic      600     26    62.7    121    0.875  0.688       1     0     0
semantic     1200     26    62.7    121    0.875  0.688       1     0     0
structural    300     35    46.5     76    1.000  0.792       0     0     0
structural    600     31    53.0     90    1.000  0.854       0     0     0
structural   1200     31    53.0     90    1.000  0.854       0     0     0
```

### 6.1 What the table says

**Fixed windows are size-sensitive.** At 300 characters, hit@5 drops to 0.750 and MRR to 0.656, with 19 mid-sentence cuts. At 600 and 1,200, hit@5 saturates at 1.000 and MRR at 0.938. The improvement is not because fixed chunking became smarter; it is because larger windows contain more of the required terms and therefore satisfy the strict "all terms in one chunk" test. The mid-cut count falls from 19 to 9 to 4, but never reaches zero.

**Recursive chunking removes boundary damage but not all ranking error.** All three sizes hit 1.000, and mid-cuts are zero at every size. MRR rises with size (0.771 → 0.812 → 0.875) because larger chunks pack more of the answer. At 300 characters, the chunks are small enough that the answer's terms are split across chunks, so the first complete chunk ranks lower.

**Semantic chunking is the weakest family on this fixture.** At 300 characters it is 0.750/0.542; at 600 and 1,200 it is 0.875/0.688. The 600 and 1,200 rows are identical (26 chunks, 62.7 average tokens, one mid-cut) because the semantic breakpoints are denser than the cap: the size parameter stops binding. This is an important mechanical point. A semantic chunker's output size is controlled by the **breakpoint threshold**, not by `max_chars`, unless the cap is smaller than the natural semantic segments. The 300-character run is worse because the cap forces extra cuts inside semantic segments, producing 35 tiny chunks and two mid-sentence cuts.

**Structural chunking is consistently strong and boundary-safe.** It hits 1.000 at every size with zero mid-cuts, zero table cuts, and zero broken fences. MRR is 0.792 at 300 and 0.854 at 600/1,200. The 600 and 1,200 rows are identical (31 chunks, 53.0 average tokens) because the document's sections are smaller than 600 characters; the cap does not bind. That is a property of this corpus, not a universal law.

**The nominal winner is fixed @ 1,200** by the demo's sort key (`-hit_rate`, `-MRR`, `chunk_count`). It has 1.000/0.938 and only 8 chunks. But it also has four mid-sentence cuts, and its chunks average 203 tokens with a p95 of 300. It wins the metric partly because each chunk spans multiple sections, which makes the strict required-terms test easier.

### 6.2 Per-query ranks at the nominal winner

```
q-standard-window  rank=1
q-phone-window     rank=1
q-exclusions       rank=1
q-damage           rank=1
q-battery          rank=1
q-refund           rank=2
q-error            rank=1
q-idempotency      rank=1
```

Only `q-refund` is not rank 1. That is a good reminder that aggregate MRR hides the shape of failure. The aggregate 0.938 is seven firsts and one second.

### 6.3 Per-query ranks for the alternatives

Computed directly from the same fixture:

| Query | fixed@1200 | recursive@600 | structural@600 | semantic@600 |
|---|---|---|---|---|
| `q-standard-window` | 1 | 2 | 1 | 2 |
| `q-phone-window` | 1 | 1 | 1 | 1 |
| `q-exclusions` | 1 | 1 | 3 | 1 |
| `q-damage` | 1 | 2 | 2 | 2 |
| `q-battery` | 1 | 1 | 1 | 1 |
| `q-refund` | 2 | 2 | 1 | **miss** |
| `q-error` | 1 | 1 | 1 | 2 |
| `q-idempotency` | 1 | 1 | 1 | 1 |
| **MRR** | **0.938** | **0.812** | **0.854** | **0.688** |

This table is the honest version of the story. Structural chunking is not uniformly better at ranking. It loses `q-exclusions` (rank 3) and `q-damage` (rank 2) because the answer's terms are split across a section boundary, while fixed@1,200 packs them together. It wins `q-refund` because the relevant section is a coherent unit. Semantic misses `q-refund` entirely.

The lesson is not "structural always ranks best". It is "structural's ranking loss is explainable and fixable, while fixed's boundary damage is systematic and invisible to hit@5". A reranker, a sentence-window expansion, or a parent-section fetch can recover the structural ranking loss. Nothing recovers a table that was cut in half except re-chunking.

### 6.4 Why the "best" label is misleading

The demo prints `best by hit-rate/MRR on this fixture: fixed @ 1200 chars`. That is a literal application of the sort key, and it is useful as a baseline. It is not the recommendation. Three reasons:

1. **The metric saturates.** Three strategies hit 1.000. Once hit@5 is saturated, the tie-break is MRR, and MRR rewards packing. The metric stops discriminating between "found the answer" and "found a chunk that happens to contain the answer plus three other sections".
2. **The fixture is small.** Eight queries, four documents, one retriever. A single query moving from rank 1 to rank 2 changes MRR by 0.0156. The difference between 0.938 and 0.854 is five rank positions across eight queries, not a robust effect.
3. **The boundary counters are not in the sort key.** Fixed@1,200 has four mid-sentence cuts. In a production corpus with tables and code, the count would be higher, and the damage would be user-visible. The lab counts it but does not rank by it.

A better selection rule is lexicographic: **first require zero structural damage (no table cuts, no broken fences, acceptable mid-cut rate), then compare retrieval metrics, then compare cost.** Under that rule, structural wins on this corpus.

---

## 7. Defending the choice

### 7.1 The choice

**Structural chunking, section-first, with these parameters:**

- Primary unit: an H2 section (or the nearest available heading level).
- Oversized section: split at H3/H4, then paragraphs, then sentences/words.
- Target: ~600–1,200 characters for prose; hard cap 1,800 characters; token check at 450 tokens.
- Atomic: tables and fenced code blocks are never cut. If one exceeds the cap, emit it as an explicitly flagged oversize chunk.
- Metadata: `heading_path`, `kind` (`prose`/`table`/`code`/`mixed`), `start`/`end`, `chunker_version`.
- Overlap: not needed at section boundaries; if a section is split, a small overlap (100–150 characters) at the split seam is acceptable.

### 7.2 Why, in order of importance

1. **Boundary integrity is a correctness property, not a metric.** A cut table is wrong. A cut code fence is wrong. A chunk that starts mid-sentence is a bad citation. Fixed and recursive chunking cannot guarantee any of these; structural can, by construction.
2. **The corpus has structure.** The sample documents are Markdown with headings, tables, and code. Ignoring that structure is leaving free signal on the table. NVIDIA's page-level result and Pinecone's document-structure guidance both point the same way: use the boundaries the document already has.
3. **Citation context is preserved.** The heading path is attached to every chunk. A retrieved passage can be rendered as "Returns Handbook > Exclusions" rather than "chunk 17". That matters for trust and for debugging.
4. **Retrieval is competitive.** Structural hits 1.000 at every size on this fixture. Its MRR gap to fixed@1,200 is 0.084, and the gap is traceable to two queries where the answer spans a section boundary. That is a reranking or parent-fetch problem, not a reason to cut tables.
5. **The cost is acceptable.** 31 chunks for 6,481 characters is more than fixed@1,200's 8, but the chunks are smaller (53 vs 203 average tokens), so the total token count is similar and the context per hit is more focused. At production scale, more chunks means a larger index and more embedding calls; that is a real cost, quantified in §8.

### 7.3 Why not fixed@1,200, despite the metric

Because the metric is measuring the wrong thing. Fixed@1,200's advantage comes from packing multiple sections into one chunk, which makes the strict required-terms test easier and inflates MRR. The same packing is what causes four mid-sentence cuts and would cause table/code damage on a corpus with larger tables. If the only goal were "maximise hit@5 on this eight-query fixture", fixed@1,200 would be defensible. The goal is a chunking policy that survives production, so the tie-break goes to the strategy that cannot silently corrupt structure.

### 7.4 Why not recursive

Recursive is the right answer for unstructured prose. It removes mid-sentence cuts at zero embedding cost, and its MRR is close to structural at 600 (0.812 vs 0.854). It loses because it is still blind to tables and fences. On this corpus, those are the highest-value, most fragile elements. If the corpus had no tables or code, recursive would be the cheaper choice, and §10 says so.

### 7.5 Why not semantic

Semantic is the most expensive and the least stable on this fixture. It requires an embedding pass at ingest, its threshold is a parameter that must be tuned per corpus, and it has no size guarantee. On short documents, the percentile has little signal. It is the right fallback for long, unstructured prose with vocabulary drift, not the default for structured technical documentation. Pinecone calls it experimental; the lab's numbers are consistent with that caution.

---

## 8. Sensitivity analysis

A choice is only defensible if you know what would change it. The lab's sweep covers size; the rest of this section covers the parameters the lab does not sweep, with the expected direction and the action to take.

### 8.1 Size

The measured sweep is the primary sensitivity result:

- Fixed: 300 → 0.750/0.656; 600 → 1.000/0.938; 1,200 → 1.000/0.938.
- Recursive: 300 → 1.000/0.771; 600 → 1.000/0.812; 1,200 → 1.000/0.875.
- Semantic: 300 → 0.750/0.542; 600/1,200 → 0.875/0.688.
- Structural: 300 → 1.000/0.792; 600/1,200 → 1.000/0.854.

Interpretation:

- **Small chunks hurt fixed and semantic most.** Fixed@300 cuts sentences; semantic@300 forces cuts inside semantic segments. Recursive and structural are robust to small caps because they already respect natural boundaries.
- **Large chunks help MRR but hide boundary damage.** Fixed@1,200's MRR is high and its mid-cut count is low (4) but not zero. At 2,000+ characters, a fixed chunk may exceed the embedding window or bury the answer.
- **The cap stops binding at different points per strategy.** Semantic stops changing at 600 because breakpoints dominate. Structural stops changing at 600 because sections are smaller than the cap. Fixed keeps changing because it has no natural boundary. This is why "chunk size" is not a single dial you can compare across strategies.

**Action:** sweep 300/600/1,200 (or 256/512/1,024 tokens) on a held-out query set. Report hit@k, MRR, boundary damage, and token p95 together. Do not pick a size from a blog post.

### 8.2 Overlap

The lab's fixed chunker supports overlap; the default sweep uses zero. Overlap:

- Increases index size by roughly `O / (L - O)`.
- Duplicates content across chunks, which can produce near-duplicate hits and waste context.
- Helps when an answer straddles a boundary, but does not fix a broken table.
- Is most useful for fixed and recursive chunking; structural chunking already has natural boundaries, so overlap is only needed at forced split seams.

**Action:** test 0%, 10%, 15%, 20% on fixed/recursive. NVIDIA found 15% best on one dataset at 1,024 tokens, but explicitly did not run a full grid. Treat overlap as a parameter to measure, not a default to copy.

### 8.3 Semantic breakpoint percentile and window

The lab defaults to the 75th percentile and a two-sentence window. Lowering the percentile produces more cuts (smaller chunks, higher precision, lower context). Raising it produces fewer, larger chunks. A larger window smooths the distance signal and reduces spurious cuts; a smaller window is more sensitive to local shifts.

**Action:** plot chunk count and hit@k against percentile (0.5, 0.6, 0.75, 0.9) and window (1, 2, 3). If the curve is flat, the corpus does not have strong semantic boundaries and structural/recursive is cheaper. If the curve is steep, the threshold is doing real work and needs tuning.

### 8.4 Embedding model and tokenizer

The lab uses character counts and a rough token estimator. Production must use the actual tokenizer of the embedding model:

- A 1,200-character chunk of English prose is ~300 tokens; the same length of code or tables can be 450–700 tokens.
- Different models tokenize the same text differently. A cap that is safe for one model may truncate for another.
- The embedding model's window is a hard limit; truncation is silent and catastrophic.

**Action:** enforce the cap in tokens with the model's tokenizer, not just characters. Flag any chunk above the token budget even if it is under the character cap. This is exactly what Project 1 does (`MAX_CHUNK_TOKENS = 450`, `oversized_reason = "token_count"`).

### 8.5 Retrieval depth (k)

The lab evaluates hit@5. If production retrieves 20 candidates and reranks, a chunk that is rank 6–20 still has a chance. A chunking strategy that looks worse at hit@5 may look better at hit@20 or after reranking. Conversely, a strategy that saturates hit@5 may have poor precision at the top, which a reranker can fix but a generator cannot.

**Action:** report hit@k for k = 1, 3, 5, 10, 20, and the MRR/NDCG at the depth you actually pass to the generator. Do not optimise a metric you do not use.

### 8.6 Query mix

NVIDIA found that factoid queries favoured 256–512-token chunks while complex analytical queries favoured larger chunks or page-level boundaries. The lab's queries are mostly factoid, which is why small structural chunks do well.

**Action:** stratify the evaluation by query family (factoid, how-to, comparison, synthesis, identifier). A chunking choice that wins on factoid queries may lose on synthesis. If the product serves both, consider returning multiple granularities (section chunk + child chunks) or a parent-document fetch.

### 8.7 Corpus properties

| Property | Effect on chunking | Action |
|---|---|---|
| Headings are reliable | Structural is cheap and strong | Use structural |
| No headings, clean prose | Recursive is enough | Use recursive |
| Long unstructured prose, topic drift | Semantic may help | Test semantic vs recursive; verify with a real model |
| Tables/code | Atomicity matters | Structural; never fixed |
| Scanned PDFs / OCR | Headings may be lost | Page-level or layout parser; inspect samples |
| Very long documents | Section sizes vary widely | Hard cap + oversize flag + parent fetch |
| Very short documents | Chunking may be unnecessary | One chunk per doc; do not over-split |
| Multilingual | Sentence segmentation and tokenization differ | Re-tune separators and tokenizer |

### 8.8 Downstream components

- **Reranker:** a cross-encoder can recover ordering damage from small chunks, making structural's MRR gap less important. It cannot recover a cut table.
- **Generator context:** a generator with a large context window can handle a parent section; a small window needs focused chunks.
- **Citation UI:** span-level citations need `start`/`end`; heading paths need structural metadata.
- **Filters:** metadata such as `heading_path`, `kind`, `doc_id`, and `version` enable pre-filtering. A chunker that drops metadata limits the retrieval policy.

---

## 9. Failure modes and mitigations

| Failure | Symptom | Mitigation |
|---|---|---|
| Mid-sentence cut | Chunk starts/ends with a partial sentence | Recursive/structural; sentence-aware split; overlap |
| Split table | Header in one chunk, rows in another | Atomic table blocks; oversize flag |
| Broken code fence | Opening ``` without closing ``` | Atomic fenced blocks; fence balance check |
| Orphan heading | Chunk body without its heading | Prepend heading; store `heading_path` |
| Giant section | One chunk exceeds embedding window | Hard cap; split at H3/H4/paragraph; token check |
| Tiny chunks | Many one-sentence chunks; context loss | Min size / merge; sentence-window expansion |
| Semantic over-splitting | 35 tiny chunks, 2 mid-cuts at 300 | Raise percentile or cap; use structural/recursive |
| Semantic under-splitting | One chunk covers several topics | Lower percentile; add max cap |
| Threshold instability | Different runs produce different boundaries | Fix encoder version, percentile, window; version the chunker |
| Tokenizer mismatch | Character cap passes, token cap fails | Tokenize with the embedding model's tokenizer |
| Metadata loss | Citations cannot identify source | Attach doc_id, heading_path, start/end, version |
| Evaluation leakage | Queries derived from chunk text | Build queries independently; hold out |
| Lexical-only evaluation | Semantic strategies look worse than they are | Add dense retrieval and end-to-end answer eval |
| Duplicate overlap hits | Same content fills top-k | Deduplicate by parent section; tune overlap |

### 9.1 The evaluation traps

Three traps are worth naming because they are easy to fall into:

1. **Optimising the chunker against the retriever you happen to use.** The lab holds BM25 constant, which is good for isolation but bad for generalisation. A semantic chunker may look weak under BM25 and strong under dense retrieval. Run the comparison with the retriever you will deploy, and with at least one alternative.
2. **Using hit@5 as the only metric.** Hit@5 saturates. Add MRR/NDCG, boundary damage, token cost, and an end-to-end answer-quality check (does the generator produce a correct, cited answer?).
3. **Tuning on the test set.** The eight queries are a fixture, not a held-out benchmark. In production, split queries into development and test sets, and report confidence intervals. With eight queries, a single rank change is noise.

---

## 10. When the choice flips

The recommendation is conditional. These are the flip conditions, with the evidence or reasoning for each.

### 10.1 Corpus changes

| Change | New choice | Why |
|---|---|---|
| Tables and code disappear; clean prose remains | **Recursive** | Structural's advantage was atomicity; recursive is cheaper and has zero mid-cuts |
| Headings disappear (plain text, OCR) | **Recursive or semantic** | Structural has no signal; recursive is the safe default, semantic if topic drift is high |
| Documents become long, unstructured essays | **Semantic** (test first) | Topic shifts are the only boundary signal; verify with a real embedding model |
| Documents become page-oriented PDFs | **Page-level structural** | NVIDIA's most consistent strategy; stable citation boundaries |
| Markdown becomes HTML/DOCX/LaTeX | **Structural with the right parser** | The principle transfers; the parser changes |
| Tables become larger than the cap | **Structural + oversize flag + parent fetch** | Atomicity beats size; flag the exception |
| Corpus becomes multilingual | **Re-tune** | Sentence segmentation, tokenization, and separators are language-specific |
| Documents become very short | **One chunk per document** | Chunking adds cost without benefit |

### 10.2 Query mix changes

| Change | New choice | Why |
|---|---|---|
| Factoid queries dominate | **Smaller structural chunks** (300–600) | Precision; the answer is local |
| Broad synthesis / "compare X and Y" dominates | **Larger section/page chunks** | The answer needs context from multiple paragraphs |
| Exact identifiers dominate (`ERR_42P01`) | **Smaller chunks + lexical metadata** | The exact token must survive; large chunks dilute it |
| Conversational follow-ups dominate | **Structural + query rewriting** | Chunking cannot resolve "it"; Topic 32 does |
| Multi-hop questions dominate | **Parent/child or section-level chunks** | The answer spans sections; retrieve children, return parents |

### 10.3 System changes

| Change | New choice | Why |
|---|---|---|
| Embedding window shrinks | **Re-run the size sweep; lower cap** | A semantic chunk can still overflow |
| Reranker added | **Can retrieve wider; larger chunks less risky** | The reranker fixes ordering; chunking still controls recall |
| Latency/cost budget tightens | **Larger chunks, fewer of them** | Fewer embeddings and fewer retrieved passages |
| Citation requirements tighten | **Structural with span offsets** | Verifiability |
| Index grows to millions of chunks | **Smaller chunks + ANN + filters** | Precision and filter selectivity; watch index size |
| Storage becomes cheap, context becomes expensive | **Smaller chunks + parent fetch** | Retrieve precisely, generate with the parent |

### 10.4 The one-line flip rule

> Use structural chunking when the document has reliable structure **and** atomic elements (tables, code, equations) whose corruption is unacceptable. Use recursive when the structure is unreliable but the text is prose. Use semantic only when the text is long, unstructured, and topic drift is the dominant retrieval failure, and only after measuring it against recursive. Use fixed only as a baseline or when the embedding window is the only constraint that matters.

---

## 11. Production checklist

### 11.1 Ingest

- [ ] Parse the source format explicitly (Markdown, HTML, DOCX, PDF) and keep a heading path.
- [ ] Treat tables, fenced code, equations, and figures as atomic blocks.
- [ ] Enforce a hard cap in **tokens** with the embedding model's tokenizer.
- [ ] Flag oversize chunks; do not silently truncate.
- [ ] Store `doc_id`, `chunk_id`, `start`, `end`, `heading_path`, `kind`, `chunker_version`, `source_version`.
- [ ] Make chunk IDs stable across re-ingests (content hash + position, not a random UUID).
- [ ] Deduplicate identical chunks (boilerplate, headers/footers).
- [ ] Record chunk statistics: count, token p50/p95/max, oversize count, boundary-damage count.

### 11.2 Retrieval

- [ ] Evaluate with the retriever you will deploy, not only BM25.
- [ ] Report hit@k and MRR/NDCG at the depth you pass to the generator.
- [ ] Stratify by query family.
- [ ] Measure boundary damage separately from retrieval metrics.
- [ ] Test a parent-document / sentence-window expansion if chunks are small.
- [ ] Test a reranker if ordering is the bottleneck (Topic 31).

### 11.3 Operations

- [ ] Version the chunker. A chunking change invalidates the index and the evaluation baseline.
- [ ] Re-embed when the chunker or embedding model changes; do not mix versions in one index.
- [ ] Monitor retrieval quality after corpus updates; a new document type can break the parser.
- [ ] Keep a small gold set of queries with known answer spans.
- [ ] Run a periodic sample audit: read 20 random chunks and ask "would this make sense to a human without context?"

---

## 12. How this lands in Project 1

Project 1's production chunker (`phase-03-embeddings-rag/project-01-rag-service/src/sourceline/domain/chunking.py`) implements the structural choice:

- **H2 is the primary unit.** An H2 section, including its H3/H4 children, is packed as a unit. Only an oversized H2 is split, first at H3/H4, then at paragraphs, then at sentences/words.
- **Tables and fenced code are never cut** unless the unit is oversized, in which case it is flagged.
- **Target 1,200 characters, hard cap 1,800 characters, 150-character overlap** at forced split seams.
- **450-token flag.** Any chunk above 450 tokens is marked `oversized`, even if it is under the character cap. Dense code/tables can tokenize higher than prose, so the token count is the binding check.
- **Metadata:** `heading_path`, `start_line`/`end_line`, `oversized`, `oversized_reason`, `chunker_version = "markdown-h2-v1"`.
- **Measured on the real corpus:** 38 documents, 83,348 words, 681 chunks, 0 slice mismatches, 0 empty chunks, 39 oversized, p50 148 tokens, p95 430, max 672. The max above 450 is expected: those are atomic code/table units that were flagged rather than cut. See `corpus/README.md` for the recorded run.

This is the same policy the lab recommends, with production parameters and a token-aware verification contract. The lab is the comparison that justifies it; Project 1 is the implementation that ships it.

---

## 13. Exercises

1. **Add a page-level chunker** to `chunking_lab.py` (split on a form-feed or a `--- page ---` marker) and compare it to structural on the same queries. NVIDIA's result predicts it will be competitive and more stable.
2. **Sweep overlap** at 0%, 10%, 15%, 20% for fixed and recursive. Plot hit@5 and index size. Find the point where overlap stops helping.
3. **Replace `HashingEncoder` with a real embedding model** and re-run the semantic sweep. Does the ranking change? Does the optimal percentile change?
4. **Add a parent-fetch retriever**: retrieve a small structural chunk, then return its parent H2 section to the generator. Measure whether the MRR gap closes.
5. **Add a boundary-damage penalty** to the selection rule. Re-rank the 12 rows by `hit@5`, then by `-mid_cuts`, then by `-chunk_count`. Does the recommendation change?
6. **Build a query set from real user logs** (or a synthetic mix of factoid, how-to, comparison, and identifier queries) and stratify the results. Which strategy wins per family?
7. **Tokenize with the actual embedding model** and compare the character cap to the token cap. How many chunks would have been silently truncated?

---

## 14. Syllabus mapping

| Syllabus checkbox | Where this note covers it |
|---|---|
| Fixed vs recursive vs semantic vs structural — mechanics of each | §2 (mechanics, pseudocode, failure modes) |
| Justified choice for a given corpus, plus sensitivity analysis | §7 (defence), §8 (sensitivity) |
| Measuring: retrieval hit-rate deltas between strategies | §4 (metrics), §6 (measured table, per-query ranks) |
| When the choice flips (corpus changes, query mix changes) | §10 (flip conditions) |

---

## 15. Sources and what was taken from each

### Pinecone — Chunking Strategies for LLM Applications

Used for:

- The definition of chunking and the two constraints: fit the embedding window, contain useful information.
- The taxonomy: fixed-size, content-aware (sentence/paragraph), recursive character splitting, document-structure-based, semantic, contextual/LLM-based.
- The recommendation to **start with fixed-size chunking** and iterate only when insufficient.
- The separator order used by recursive splitters (`\n\n`, `\n`, ` `, `""`) and the description of recursive splitting as a middle ground.
- Semantic chunking as an experimental technique attributed to Greg Kamradt: embed sentence groups, compare distances, cut at topic shifts.
- Contextual retrieval (Anthropic, 2024): prepend a generated document-level description to each chunk before embedding.
- The rule of thumb: if the chunk makes sense to a human without context, it will make sense to the model.
- The warning that different embedding models tokenize differently and that exceeding the window can truncate content.

### NVIDIA — Finding the Best Chunking Strategy for Accurate AI Responses

Used for:

- The three tested strategies: token-based fixed (128/256/512/1,024/2,048 tokens, 15% overlap), page-level, and section-level.
- The headline result: page-level chunking had the highest average end-to-end RAG accuracy (0.648) and the lowest standard deviation (0.107).
- Dataset-specific optima: FinanceBench 1,024 tokens, Earnings 512, KG-RAG page-level.
- Extreme sizes underperforming: 128 and 2,048 tokens; KG-RAG worst at 128 (0.421).
- Query-type effects: factoid queries favour 256–512; complex analytical queries favour larger/page-level.
- Tables and charts preserved as complete units.
- The recommendation to start with page-level, refine by content type, consider query type, test multiple strategies, and evaluate on your own data.
- The 10–20% overlap industry range and the 15% result on FinanceBench.

### The implementation

`implementation/chunking_lab.py` is the primary source for the mechanics, parameters, and measured numbers in §2, §5, §6, and §8. `implementation/chunking_lab_cmd_output.txt` is the recorded run. `implementation/test_chunking_lab.py` contains 20 tests covering each chunker, boundary counters, evaluation, profiling, and the recommendation policy.

---

## 16. One-paragraph summary

Chunking is the decision that fixes what a vector represents, what a rank can return, and what a citation can point at. Fixed windows are the correct baseline but cut structure; recursive splitting removes sentence damage but is still blind to tables and code; semantic splitting follows topic shifts but is expensive, threshold-sensitive, and has no size guarantee; structural splitting preserves headings, tables, and code and is the right default for technical documentation. On the lab's four-document, eight-query fixture, fixed@1,200 wins the nominal hit@5/MRR tie-break because large windows pack multiple sections into one chunk, but it does so with four mid-sentence cuts and no guarantee against table or code damage. Structural chunking reaches hit@5 = 1.000 with zero boundary damage, preserves the heading path for citations, and loses only 0.084 MRR on two queries whose answers straddle a section boundary — a loss a reranker or parent fetch can recover. The choice flips to recursive when structure is unreliable, to semantic when long unstructured prose has strong topic drift, and to page-level when the source is a page-oriented PDF. The only defensible way to choose is to measure hit@k, MRR/NDCG, boundary damage, and token cost on your own corpus and query mix.
