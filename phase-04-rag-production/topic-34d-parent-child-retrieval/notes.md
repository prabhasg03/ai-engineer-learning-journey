# Topic 34d - Parent-child retrieval

> Phase 4, topic 34d. Before: 29 (chunking), 33 (metadata filtering), 34c
> (contextual enrichment). Lab: `implementation/parent_child_lab.py`, tests:
> `implementation/test_parent_child_lab.py`, recorded run:
> `implementation/parent_child_lab_cmd_output.txt`.
>
> The lab is offline and deterministic. It uses BM25 as a stand-in for a dense
> retriever so every number is reproducible without a model download. The
> mechanism being measured - short units match precisely, long units answer
> completely - is independent of the scorer. Where the choice of scorer changes
> the interpretation, the notes say so.

## 1. The problem: one chunk size cannot do two jobs

Retrieval asks two different questions of the same unit of text:

1. **Does this text match the query?** Matching wants a small, focused unit.
   A sentence about backup encryption should score high for "backup
   encryption" without dragging in every other sentence in the runbook.
2. **Does this text contain the answer?** Answering wants a large, complete
   unit. "What are the SEV1 response requirements?" needs four facts that live
   in four different sentences.

A flat chunk has to pick one size and live with the trade-off:

- small chunks match well but truncate multi-fact answers;
- large chunks contain the answer but blur many topics into one vector, and
  still truncate when the answer sits beyond the embedding window.

The lab makes the trade-off visible with nine questions over a small corpus.
The flat 120-character index answers 1 of 9 completely. The flat 600-character
index answers 7 of 9, but each returned chunk averages 88.9 tokens and still
misses two answers. No single flat size reaches 9 of 9.

### 1.1 The central claim

**Index the unit that matches; return the unit that answers.** Parent-child
retrieval separates those two units:

- **child**: the small unit that is embedded and searched;
- **parent**: the large unit that is stored once and returned after a child
  matches;
- **mapping**: the stable link from child to parent.

The rest of this note is about choosing each of those three things, measuring
the result, and knowing when the extra complexity is not worth it.

### 1.2 What the lab measures

| Question | Measurement |
|---|---|
| Does the answer contain every required fact? | completeness, 0 to 9 of 9 |
| How much of the required evidence is present? | mean fact coverage |
| Did retrieval reach the right section? | section hit, 0 to 9 of 9 |
| How much context did the answer cost? | average returned tokens |
| How efficient is the context? | tokens per complete answer |
| What does the index cost? | vectors, bytes, lookup time |

Completeness is strict: a variant gets credit only when every required fact
string is present in the returned text. Coverage is the average fraction of
required facts present, so a near miss is visible.

## 2. The two-level design

### 2.1 The shape

```
document
  |
  +-- parent 1 (section: SEV1 Response, 43 tokens)
  |     +-- child 1.0 (sentence: SEV1 incidents page the primary on-call...)
  |     +-- child 1.1 (sentence: The response target is 15 minutes.)
  |     +-- child 1.2 (sentence: The incident commander must open a bridge...)
  |     +-- child 1.3 (sentence: ...support must be notified within 20 minutes.)
  |     +-- child 1.4 (sentence: The postmortem is due within 5 business days.)
  |
  +-- parent 2 (section: SEV2 Response, 29 tokens)
        +-- child 2.0 ...
```

At ingest:

1. parse the document into sections;
2. store each section as a parent record with its full text;
3. split each parent into children;
4. embed/index each child, not each parent;
5. write `child_id -> parent_id` for every child.

At query time:

1. score children against the query;
2. take the top `k` children;
3. map each child to its parent;
4. deduplicate parents;
5. fetch the parent text;
6. assemble the answer context from parent texts, not child texts.

### 2.2 The invariants

A correct implementation has five invariants:

1. **Every child has exactly one parent.** The mapping is a function, not a
   many-to-many relation.
2. **Every parent is stored once.** Children may repeat parent text in the
   index only if the index needs it; the answer store does not.
3. **Child IDs are stable across re-ingest.** A changed chunk ID breaks
   citations, caches, and evaluation history.
4. **Parent text is the citation target.** The child is a lookup key, not the
   evidence shown to the user.
5. **A parent fetch respects the same access control as the child.** A child
   that passed a tenant filter must not expand into a parent from another
   tenant.

The lab's IDs encode the hierarchy:

```
parent_id = "{doc_id}::{slug(heading)}"       e.g. acme-policy::sev1-response
child_id  = "{parent_id}#c{index:02d}"        e.g. acme-policy::sev1-response#c01
```

This is readable in logs and stable as long as the section heading and sentence
order are stable. A content hash can be appended when headings are renamed
often.

## 3. Choosing the parent

The parent is the unit the answer is assembled from. Its job is completeness,
so it should follow the document's own answer boundary.

### 3.1 Candidate parent units

| Parent unit | Good when | Bad when |
|---|---|---|
| section / heading | documents have reliable structure | headings are missing or arbitrary |
| page | PDFs with page-level answers | answers span pages |
| fixed token window | no structure; uniform budget | cuts sentences and ideas |
| whole document | short docs, one topic | long docs blow the context budget |
| table or record | structured data | prose answers need surrounding text |
| conversation thread | support transcripts | long threads with many topics |

The lab uses the section because the corpus is structured and because a section
is the natural unit a citation points to. The parent sizes are deliberately
uneven:

| Parent | Tokens | Children |
|---|---:|---:|
| `acme-policy::sev1-response` | 43 | 5 |
| `acme-policy::sev2-response` | 29 | 4 |
| `acme-policy::data-retention` | 41 | 5 |
| `acme-policy::vendor-approval` | 32 | 4 |
| `acme-runbook::backups` | 36 | 5 |
| `acme-runbook::privileged-access` | 23 | 3 |
| `acme-runbook::on-call-handoff` | 26 | 3 |
| `ops-manual::platform-operations` | 581 | 20 |

Mean parent size is 101.4 tokens; the maximum is 581. That single long parent
is 71.6% of all parent tokens and 40.8% of all children. Real corpora have this
shape: most sections are short, a few operational appendices are enormous. A
design that works only when every parent is 100 tokens is not a design.

### 3.2 Parent size is a context-budget decision

If the answer context budget is 2,000 tokens, then:

- eight 100-token parents fit;
- three 581-token parents fit;
- one 5,000-token parent does not.

The parent should be large enough to contain the answer and small enough that
the answer can afford it. A common rule is 300 to 1,500 tokens per parent, with
a hard ceiling tied to the answer model's context window. The lab's 581-token
parent is inside a typical ceiling; a 20,000-token parent would not be.

### 3.3 Parent-only indexing truncates

If you embed the parent directly, the embedding model sees only its first
`window` tokens. The lab simulates a 512-token window:

```python
def truncated_text(parent: Parent, token_limit: int = 512) -> str:
    words = parent.text.split()
    return " ".join(words[:token_limit])
```

The long `ops-manual::platform-operations` parent is 581 tokens. Its answer -
"Debug logs are kept for 30 days and are sampled at one percent. The debug
retention exception requires approval by the Platform Lead." - sits after the
first 512 tokens. The parent-only index never sees it.

Measured: parent-only answers 6 of 9 completely (coverage 0.759). It gets the
short sections right and fails exactly where the window cuts the evidence.

This is not a synthetic corner. Embedding models have token limits; documents
grow; appendices accumulate. Any parent-only index has a tail it cannot see.
Child indexing moves the tail into view because each sentence is short enough
to fit.

### 3.4 Parent size and the "lost in the middle" effect

Even when the full parent fits the embedding window, a long parent has a second
problem: one vector represents many topics. A 581-token parent about eighteen
operational checks plus debug retention has a diluted vector. The query "who
approves the debug retention exception" competes with eighteen checks for
attention. Child vectors do not have that dilution.

The lab cannot measure attention dilution with BM25, but the retrieval pattern
is the same: the long parent's lexical score is spread across many terms, while
the child that contains the answer has a concentrated score. In a dense model
the effect is usually stronger, not weaker.

## 4. Choosing the child

The child is the unit that is matched. Its job is precision, so it should be
the smallest unit that still carries a complete thought.

### 4.1 Candidate child units

| Child unit | Size in lab | Strength | Weakness |
|---|---|---|---|
| sentence | 16.6 tokens mean | precise, cheap, citation-friendly | loses context, pronouns, section terms |
| sentence window | 2-3 sentences | keeps local context | overlaps, more vectors |
| proposition | clause | finest matching | fragments, hard to cite |
| small fixed chunk | 100-200 chars | predictable | cuts across sentences |
| heading + sentence | 20-40 tokens | restores section context | slight index bloat |

The lab uses one sentence per child, with the section heading prepended to the
**index text** but not to the **returned text**:

```python
@property
def index_text(self) -> str:
    return f"{self.heading}. {self.text}" if self.heading else self.text
```

For example:

```
returned child: "The response target is 15 minutes."
indexed text:   "SEV1 Response. The response target is 15 minutes."
```

This is the cheapest contextual prefix from topic 34c: one heading, no LLM
call, no sibling sections. It restores the terms that a short sentence lacks
("SEV1", "Response") without paying for a generated paragraph.

### 4.2 The heading prefix is not optional in this corpus

The lab includes an ablation: `child bare -> parent` indexes the bare sentence.
Measured:

| Child index | Complete | Coverage | Section hit | Avg tokens | Tokens/complete |
|---|---:|---:|---:|---:|---:|
| bare sentence | 6/9 | 0.744 | 6/9 | 157.8 | 236.7 |
| heading + sentence | 9/9 | 1.000 | 9/9 | 94.9 | 94.9 |

The bare index loses three answers and, worse, returns the wrong parent for
several broad questions. When it returns a wrong large parent, average tokens
rise to 157.8 even though completeness falls. The heading prefix fixes both
sides: it improves matching and reduces wasted context.

Why does a heading help so much? Consider "When is on-call handoff and what must
the engineers do?" The bare child "Handoff happens every Monday at 09:00 UTC."
matches only "handoff". The SEV1 child "SEV1 incidents page the primary on-call
immediately." matches "on-call" and several stopwords. The bare index picks
SEV1. With the heading, every handoff child also carries "On-Call Handoff", so
the right section wins.

The general lesson: **small children need a context carrier**. The carrier can
be a heading, a breadcrumb, a generated prefix, or a sentence window. A bare
sentence is usually too small.

### 4.3 Child size and overlap

The lab's children average 16.6 tokens, max 31. That is sentence-sized. At this
size:

- vectors are cheap and numerous (49 children for 811 tokens);
- each child is a clean citation unit;
- pronouns and references can dangle ("It rotates every 90 days");
- a query that uses the section's vocabulary may not match the sentence.

The heading prefix addresses the last two. A sentence window addresses them
more aggressively:

```
child = previous sentence + current sentence + next sentence
```

The cost is overlap: the same sentence appears in up to three children, so the
index grows and duplicate parents become common. The lab's dedupe step would
collapse them, but the index still pays for the repeats.

### 4.4 Child IDs and re-ingest

A child ID should survive an unchanged document. The lab derives it from
parent ID plus sentence index. That is stable when:

- the heading is unchanged;
- sentence order is unchanged;
- sentence splitting is unchanged.

It breaks when a sentence is inserted in the middle. A content-addressed ID
(`hash(parent_id + normalized_text)`) survives insertions but changes when the
text is edited, which is correct for citations but noisy for evaluation. Pick
one and document the trade-off. Do not use a random UUID per ingest.

## 5. The mapping

### 5.1 What the mapping stores

The minimum is one row per child:

```
child_id                         parent_id
acme-policy::sev1-response#c00   acme-policy::sev1-response
acme-policy::sev1-response#c01   acme-policy::sev1-response
...
```

The lab also stores the parent table keys. Its mapping estimate is:

```python
child_map = sum(len(child.child_id) + len(child.parent_id) + 16 for child in children)
parent_keys = sum(len(parent.parent_id) + 8 for parent in parents)
```

The 16 and 8 bytes are rough per-row overhead, not a real database layout. The
point is that the mapping is small relative to the text but not free.

Measured on 49 children and 8 parents:

| Component | Bytes | Share |
|---|---:|---:|
| parent text | 5,532 | 36.7% |
| child text | 5,491 | 36.5% |
| mapping | 4,035 | 26.8% |
| total | 15,058 | 100% |

The mapping is 26.8% of the hierarchy's bytes because the IDs are long and the
corpus is tiny. At production scale the ratio depends on ID length and row
overhead; a 64-bit integer key is much smaller than a 45-character string. The
design decision is not "strings vs integers" but "do you have a stable key at
all".

### 5.2 Storage layouts

| Layout | Mapping location | Trade-off |
|---|---|---|
| same row | parent_id column on the child row | one fetch, simple, denormalized |
| join table | separate child_parent table | normalized, extra join |
| document store | parent_id field in child JSON | flexible, harder to constrain |
| vector DB payload | parent_id in metadata | fast filter, payload size |
| in-process dict | built at startup | fastest lookup, memory-bound |

The lab uses an in-process dict for the benchmark and a dataclass field for the
model. A production system usually stores the mapping in the same database as
the child row, so the vector search returns `parent_id` with the hit and the
parent fetch is a primary-key lookup.

### 5.3 Referential integrity

Every child must point to a parent that exists. Enforce it at ingest:

```sql
-- reject orphan children
SELECT child_id FROM children c
LEFT JOIN parents p ON p.parent_id = c.parent_id
WHERE p.parent_id IS NULL;
```

An orphan child is worse than a missing child: retrieval returns a hit, the
expansion fails, and the user sees an error or an empty answer. The lab's
`test_every_child_maps_to_a_real_parent` is the unit-test version of this
query.

### 5.4 Versioning

When a document is re-ingested:

1. write new parent rows with a new version or replace in place;
2. write new child rows and mappings;
3. mark old rows superseded;
4. keep old rows long enough for citations and audits;
5. never leave a child pointing at a parent from a different version.

A common bug is to update the parent text in place while old children still
point to it. The child match was computed against the old text; the returned
parent is the new text. The citation says "section 4" but the evidence has
changed. Version the parent and the mapping together, or re-embed the children
in the same transaction.

## 6. The retrieval algorithm

### 6.1 Baseline: flat chunks

```python
def search_flat(chunks, query):
    index = BM25([chunk.text for chunk in chunks])
    ranking = index.rank(query)
    best = ranking[0]
    return chunks[best], index.score(query, best)
```

One index, one hit, one chunk returned. Simple, fast, and incomplete when the
answer spans chunks.

### 6.2 Parent-child

```python
def search_parent_child(children, parents, query, child_k=3):
    index = BM25([child.index_text for child in children])
    ranking = index.rank(query)
    by_id = {parent.parent_id: parent for parent in parents}
    scores = {}
    first_child = {}
    for position in ranking[:child_k]:
        child = children[position]
        score = index.score(query, position)
        if score > scores.get(child.parent_id, -1.0):
            scores[child.parent_id] = score
            first_child[child.parent_id] = child
    best_parent_id = max(scores, key=lambda key: (scores[key], key))
    return by_id[best_parent_id], first_child[best_parent_id], len(ranking)
```

The steps:

1. **Score children.** The index contains children, not parents.
2. **Take top k.** `child_k=3` is a retrieval parameter, not a constant of
   nature. It controls how many parents can be discovered.
3. **Dedupe by parent.** Several children from the same parent collapse into
   one candidate.
4. **Aggregate.** The lab uses `max`, so the best child represents the parent.
5. **Expand.** Fetch the full parent text.
6. **Return.** The answer context is the parent, not the child.

### 6.3 Why max, not sum

Summing child scores rewards parents with many mediocre children. A 20-child
appendix will outscore a 3-child section even when the appendix has no strong
match. Max says "the best evidence in this parent is this good", which is the
question the answer needs.

The trade-off: max ignores corroboration. If two children independently match
different parts of a multi-part question, sum would reward that. A hybrid is:

```
parent_score = max(child_scores) + alpha * log(1 + matching_child_count)
```

with `alpha` small (0.1 to 0.3). Measure it; do not assume it helps.

### 6.4 Dedupe before expansion

If the top three children are:

```
c07 -> parent A
c08 -> parent A
c09 -> parent B
```

then the candidate parents are A and B, not A, A, B. Without dedupe, the same
parent is fetched twice and the context contains duplicate text. The lab's
`first_child` dict keeps the best child for each parent so the citation can
point to the exact sentence that triggered the expansion.

### 6.5 Multi-parent answers

Some questions need several parents:

- "Compare SEV1 and SEV2 response targets" needs both sections;
- "What are all the retention periods?" may need the policy section and the
  operations manual;
- "Which runbook steps mention MFA?" may need several sections.

The lab returns one parent to keep the comparison clean. A production retriever
returns the top `p` parents (often 2 to 5) and assembles them in rank order.
The context budget then becomes a knapsack problem: choose parents that
maximize expected coverage per token.

### 6.6 Token budget

A simple assembler:

```python
def assemble(parents, budget):
    chosen = []
    used = 0
    for parent in parents:
        cost = parent.tokens + 8  # separator / citation overhead
        if used + cost > budget:
            continue
        chosen.append(parent)
        used += cost
    return chosen, used
```

Two policies:

- **greedy by rank**: take parents until the budget is full;
- **greedy by marginal coverage**: estimate which parent adds the most missing
  facts per token.

The lab's debug example shows why the budget matters: the correct parent is 581
tokens, 6.1x the average parent. One such answer can consume a quarter of a
2,000-token budget. If the budget is 512 tokens, the parent does not fit and the
system must either truncate (and risk losing the answer), summarize, or return
child windows instead.

## 7. Context budget and token economics

### 7.1 The three costs

| Cost | Driver | Lab measurement |
|---|---|---|
| index cost | number of child vectors | 49 children vs 29 flat-180 chunks |
| storage cost | parent text + child text + mapping | 15,058 bytes vs 5,511 flat |
| answer cost | returned parent tokens | 94.9 average vs 88.9 flat-600 |

Parent-child is not free. It buys completeness with more vectors, more storage,
and sometimes more context.

### 7.2 Tokens per complete answer

The most useful single metric is:

```
tokens_per_complete = total_returned_tokens / complete_answers
```

It penalizes a variant that returns a lot of text and still misses answers. In
the lab:

| Variant | Complete | Avg tokens | Tokens/complete |
|---|---:|---:|---:|
| flat 120 | 1/9 | 12.6 | 113.0 |
| flat 180 | 3/9 | 25.2 | 75.7 |
| flat 300 | 4/9 | 37.1 | 83.5 |
| flat 600 | 7/9 | 88.9 | 114.3 |
| flat 180 + prefix | 3/9 | 25.7 | 77.0 |
| child only | 1/9 | 8.8 | 79.0 |
| parent only (512) | 6/9 | 37.8 | 56.7 |
| child bare -> parent | 6/9 | 157.8 | 236.7 |
| child -> parent | 9/9 | 94.9 | 94.9 |

The parent-only variant has the lowest tokens per complete answer (56.7)
because it returns short parents and gets six of them right. It is efficient on
the answers it can see and blind to the long tail. The heading-prefixed
child-to-parent variant costs 94.9 tokens per complete answer, 17.0% less than
flat 600 (114.3) while answering two more questions. The bare child variant is
the cautionary tale: 236.7 tokens per complete answer because wrong expansions
return large parents.

### 7.3 The efficiency frontier

Plot completeness against average tokens:

```
complete
9 |                         child -> parent (94.9)
8 |
7 |             flat 600 (88.9)
6 |   parent only (37.8)   bare child (157.8)
5 |
4 |       flat 300 (37.1)
3 |   flat 180 (25.2)
2 |
1 | flat 120 (12.6)  child only (8.8)
  +------------------------------------------------
      0        50       100       150      200
                       average tokens
```

The frontier is not a single point. If the budget is 40 tokens, parent-only is
the best choice. If the budget is 100 tokens and completeness matters,
child-to-parent wins. If latency and storage dominate, flat 180 or child-only
may be acceptable.

### 7.4 Marginal cost of the last answer

Going from 7/9 to 9/9 costs:

```
child -> parent total: 9 * 94.9 = 854.1 tokens
flat 600 total:        9 * 88.9 = 800.1 tokens
difference:                        54.0 tokens for two more complete answers
```

That is 27 tokens per additional complete answer in this corpus. The number is
corpus-specific, but the shape is general: the last few answers are the
expensive ones, and a hierarchy is often the cheapest way to get them.

## 8. Baselines and ablations

### 8.1 Flat chunk sweep

The lab packs whole sentences into fixed character budgets without crossing
document boundaries:

```python
if current and length + extra > max_chars:
    flush()
current.append(sentence)
```

Measured chunk counts and bytes:

| Max chars | Chunks | Text bytes |
|---:|---:|---:|
| 120 | 37 | 5,503 |
| 180 | 29 | 5,511 |
| 300 | 25 | 5,515 |
| 600 | 12 | 5,528 |

Smaller chunks create more vectors and more precise matches. Larger chunks
create fewer vectors and more complete answers. The flat sweep is the control:
any hierarchy has to beat the best flat size on completeness without an
unacceptable token or storage penalty.

The best flat size in the lab is 600 characters:

- 7/9 complete;
- coverage 0.922;
- 88.9 average tokens;
- 114.3 tokens per complete answer.

It still misses `log-retention` (coverage 0.80) and `oncall-handoff` (coverage
0.50). Both need facts that are split across chunk boundaries.

### 8.2 Contextual prefix baseline

The `flat 180 + prefix` variant prepends the document title and the section
headings that the chunk touches:

```
[ACME Platform Policy > SEV1 Response; SEV2 Response]
SEV1 incidents page the primary on-call immediately. ...
```

Measured: 3/9 complete, same as flat 180, but section hit rises from 7/9 to
8/9. The prefix improves matching without making the chunk larger. It cannot
fix completeness because the answer facts are still outside the chunk.

This is the key distinction between 34c and 34d:

- a contextual prefix improves **matching**;
- a parent expansion improves **completeness**.

They are complementary. A production system often uses both: heading-prefixed
children for matching, parent expansion for answering.

### 8.3 Parent-only truncation

`parent only (512-token window)` embeds only the first 512 tokens of each
parent. Measured: 6/9 complete, coverage 0.759, 37.8 average tokens.

It is cheap and surprisingly strong on short sections. It fails on:

- `vendor-approval` (returned data-retention, coverage 0.00);
- `oncall-handoff` (returned sev1-response, coverage 0.50);
- `debug-retention` (returned data-retention, coverage 0.33).

The debug failure is the designed one: the answer is outside the window. The
other two are ranking failures caused by short parents competing on generic
terms. A larger embedding window would not fix those; better child matching
would.

### 8.4 Child-only

`child only` returns the single best sentence. Measured:

- section hit 9/9 (the heading prefix makes the right section easy to find);
- complete 1/9;
- coverage 0.356;
- 8.8 average tokens.

This is the precision extreme: cheap, fast, and almost never sufficient for a
multi-fact question. It is a good router or first stage, not a final answer
context.

### 8.5 Bare child to parent

`child bare -> parent` indexes the bare sentence, then expands. Measured: 6/9
complete, coverage 0.744, 157.8 average tokens. The wrong expansions are large,
so the variant is both less complete and more expensive than the heading
version. This is the strongest evidence in the lab for carrying context on the
child.

### 8.6 Summary table

| Variant | Complete | Coverage | Section | Avg tok | Tok/complete |
|---|---:|---:|---:|---:|---:|
| flat 120 | 1/9 | 0.380 | 6/9 | 12.6 | 113.0 |
| flat 180 | 3/9 | 0.522 | 7/9 | 25.2 | 75.7 |
| flat 300 | 4/9 | 0.648 | 7/9 | 37.1 | 83.5 |
| flat 600 | 7/9 | 0.922 | 8/9 | 88.9 | 114.3 |
| flat 180 + prefix | 3/9 | 0.522 | 8/9 | 25.7 | 77.0 |
| child only | 1/9 | 0.356 | 9/9 | 8.8 | 79.0 |
| parent only (512) | 6/9 | 0.759 | 6/9 | 37.8 | 56.7 |
| child bare -> parent | 6/9 | 0.744 | 6/9 | 157.8 | 236.7 |
| child -> parent | 9/9 | 1.000 | 9/9 | 94.9 | 94.9 |

## 9. Measured lab results

### 9.1 Corpus and hierarchy

```
documents: 3
parents (sections): 8
children (sentences): 49
flat chunks: {120: 37, 180: 29, 300: 25, 600: 12}
parent tokens: 811, child tokens: 811
tokens per parent: mean 101.4, max 581
tokens per child: mean 16.6, max 31
```

The parent and child token totals are equal because the children partition the
parent text. The hierarchy does not add text at ingest; it adds a second
representation and a mapping.

### 9.2 Index shape and storage

```
child vectors: 49 (one per child)
parent records: 8 (stored once, not embedded)
flat vectors: 120->37, 180->29, 300->25, 600->12
parent text bytes: 5,532
child text bytes:  5,491
mapping bytes:     4,035
hierarchy total:   15,058
flat 180 bytes:    5,511 (text stored once, no parent copy)
storage overhead vs flat 180: 2.73x
```

The hierarchy stores the same content twice (parent and child) plus the
mapping. That is the price of two representations. The vector count is 49, which
is 1.69x the 29 flat-180 vectors but still far below the 37 flat-120 vectors.
In this corpus, parent-child is cheaper to index than the smallest flat chunks
and more complete than the largest.

### 9.3 Lookup cost

```
in-process dict: 94 ns/lookup
postgres primary key: ~0.5 ms (assumption, not measured)
object-store GET: ~30 ms (assumption, not measured)
the lookup is cheap; the parent fetch can dominate
```

The lab measures only the dict lookup. The other numbers are order-of-magnitude
assumptions to make the architecture point: a mapping lookup is nanoseconds in
process, sub-millisecond in a local database, and tens of milliseconds across a
network. The parent fetch is the part that can dominate query latency, which is
why parent storage layout matters.

A realistic budget for a 200 ms retrieval SLO:

```
child vector search:      20-60 ms
parent mapping lookup:     1-5 ms (same DB) or 30-80 ms (remote)
parent text fetch:         1-10 ms (same DB) or 20-100 ms (object store)
rerank / assembly:        10-50 ms
```

If the parent fetch is remote, batch it: one `WHERE parent_id IN (...)` query
for all candidate parents, not one GET per child.

### 9.4 Per-query outcomes

| Query | flat 600 | parent only (512) | child only | child -> parent |
|---|---|---|---|---|
| sev1-requirements | 100 tok, complete | 43 tok, complete | 6 tok, 0.25 | 43 tok, complete |
| sev2-escalation | 100 tok, complete | 29 tok, complete | 8 tok, 0.33 | 29 tok, complete |
| log-retention | 100 tok, 0.80 | 41 tok, complete | 13 tok, 0.20 | 41 tok, complete |
| vendor-approval | 45 tok, complete | 41 tok, 0.00 | 8 tok, 0.00 | 32 tok, complete |
| backup-policy | 85 tok, complete | 36 tok, complete | 9 tok, 0.25 | 36 tok, complete |
| privileged-access | 85 tok, complete | 23 tok, complete | 8 tok, 0.33 | 23 tok, complete |
| oncall-handoff | 100 tok, 0.50 | 43 tok, 0.50 | 7 tok, 0.50 | 26 tok, complete |
| bridge-requirement | 100 tok, complete | 43 tok, complete | 10 tok, complete | 43 tok, complete |
| debug-retention | 85 tok, complete | 41 tok, 0.33 | 10 tok, 0.33 | 581 tok, complete |

Three patterns stand out:

1. **Flat 600 is all-or-nothing.** It returns 100 tokens for many queries and
   still misses facts. Its chunk boundaries do not follow answer boundaries.
2. **Parent-only is cheap and brittle.** It returns 23 to 43 tokens and gets
   six answers right. It fails when the parent is long or when a short parent
   loses a ranking contest.
3. **Child-to-parent is adaptive.** It returns 23 tokens for a 23-token parent
   and 581 tokens for the 581-token parent. The cost follows the answer, not a
   fixed chunk size.

### 9.5 Worked example: SEV1 requirements

Query: "What are the SEV1 response requirements?" Required facts: "15 minutes",
"10 minutes", "20 minutes", "5 business days".

```
flat 180 top chunk:
  "SEV1 incidents page the primary on-call immediately. The response target is
   15 minutes. The incident commander must open a bridge within 10 minutes."
  missing: ['20 minutes', '5 business days']

child top chunk:
  "The response target is 15 minutes."
  indexed as: "SEV1 Response. The response target is 15 minutes."
  missing: ['10 minutes', '20 minutes', '5 business days']

parent returned: acme-policy::sev1-response
  missing: []
tokens: flat 23, child 6, parent 43
```

The child is a precise match for one fact. The parent contains all four facts
for 43 tokens. The flat chunk is between the two: it has two facts and misses
two. This is the whole argument in one example.

### 9.6 Worked example: the buried fact

The long operations parent is 581 tokens. Its answer is at the end:

```
parent tokens: 581
answer inside first 512 tokens: False
parent-only top: acme-policy::data-retention (complete: no)
parent-only missing facts: ['one percent', 'Platform Lead']
child->parent top: ops-manual::platform-operations (complete: yes)
child->parent missing facts: []
```

The parent-only index sees only the first 512 tokens, which contain eighteen
generic operational checks and none of the debug retention answer. It returns
the policy section instead, which mentions "Debug logs are kept for 30 days" but
not the sampling rate or the approver.

The child index sees "The debug retention exception requires approval by the
Platform Lead." That child matches the query, maps to the long parent, and the
full parent text contains all three required facts. The answer costs 581
tokens, which is the price of completeness for this question.

## 10. When parent-child wins

Use a hierarchy when most of these are true:

1. **The answer is multi-fact.** Questions like "what are the requirements" or
   "what is the policy" need several sentences.
2. **The document has reliable structure.** Sections, headings, or pages give
   the parent a meaningful boundary.
3. **The answer context budget can afford a parent.** A 500-token parent is
   fine; a 20,000-token parent is not.
4. **Small chunks match better than large chunks.** If flat 600 already answers
   everything, the hierarchy is unnecessary complexity.
5. **The parent fits the embedding window, or the child index can see what the
   parent embedding cannot.** The lab's buried fact is the second case.
6. **You need citations at a section level.** A parent ID is a natural citation
   target.
7. **The corpus is read-heavy.** The extra ingest cost is paid once; the
   retrieval gain is paid on every query.

The lab's strongest case: 9/9 complete versus 7/9 for the best flat size, with
17.0% fewer tokens per complete answer than flat 600.

## 11. When parent-child loses

Do not add a hierarchy when:

1. **The answer is one fact in one sentence.** Child-only or flat 180 is
   cheaper and just as complete.
2. **Parents are huge and multi-topic.** Returning a 5,000-token parent for a
   one-line answer wastes context and invites distraction.
3. **Latency and storage are tight.** Two representations, a mapping, and a
   parent fetch cost more than one flat index.
4. **The document has no reliable structure.** Arbitrary parents are just
   larger chunks with extra bookkeeping.
5. **Children are too small to match.** Bare sentences lose section terms; you
   need a context carrier, which is extra work.
6. **The corpus changes constantly.** Every re-ingest must rebuild parents,
   children, and mappings consistently.
7. **The retriever is already good enough.** Measure first. A hierarchy is a
   fix for a measured completeness gap, not a default architecture.

The lab's parent-only variant is the warning: 56.7 tokens per complete answer
looks great until you notice it answers only 6 of 9. Efficiency without
completeness is not efficiency.

## 12. Variants and adjacent patterns

### 12.1 Sentence-window retrieval

Instead of a stored parent, return the matched sentence plus `w` neighbors:

```
child: sentence i
returned: sentences i-w ... i+w
```

This is the lightest hierarchy. It needs no parent table and no mapping; the
window is computed from the child's position. The cost is that the window may
cross a section boundary and include irrelevant text, and the window size is a
fixed guess rather than the document's own structure.

The lab's parent is effectively a section-sized window. A sentence-window
variant would sit between child-only and child-to-parent on the
completeness/token curve.

### 12.2 Metadata-filtered parent expansion

Filter children by tenant, role, date, and document type (topic 33), then
expand. The parent must satisfy the same filters. If the child is in tenant A
and the parent is in tenant B, the expansion is a leak.

The lab does not model tenants, but the architecture is the same: the mapping
row carries the tenant or the parent row does, and the expansion query includes
the tenant predicate.

### 12.3 Multi-vector retrieval

Index several vectors per parent (one per child or one per passage) and
aggregate at query time. This is parent-child without an explicit parent table:
the parent is the group key, and the vectors are the children. ColBERT-style
late interaction is a related idea: token-level vectors give fine matching
without committing to one chunk size.

### 12.4 RAPTOR and hierarchical summaries

RAPTOR builds a tree of summaries: leaves are chunks, internal nodes are
clusters summarized by an LLM. Retrieval can hit a leaf for a specific fact or
an internal node for a broad question. The parent is a summary, not the raw
section, which helps when the section is too long to return.

The lab's parent is raw text, not a summary. A summary parent is better for
broad questions and worse for exact facts; it also costs an LLM call at ingest.

### 12.5 Graph RAG

Graph RAG links entities and relationships across documents. A "parent" can be
a community or a neighborhood, not a section. This helps multi-hop questions
that no single section answers. It is topic 34g; the lab's hierarchy is a
tree, not a graph.

### 12.6 Late chunking

Late chunking embeds the whole document first, then pools token embeddings into
chunks. The chunks see the document context without a generated prefix. It is a
model-side alternative to the heading prefix; the parent-child structure is
still useful for returning complete text.

### 12.7 Proposition-level children

Split into propositions ("The response target is 15 minutes") rather than
sentences. Propositions are more uniform and easier to match, but they are
harder to produce without an LLM and can fragment citations.

## 13. Failure modes and mitigations

### 13.1 Wrong child expands to the wrong parent

The most common failure. A short child matches a generic term, maps to a large
parent, and the answer context is irrelevant. In the bare-child ablation this
happened for `vendor-approval`, `oncall-handoff`, and `debug-retention`.

Mitigations:

- add a heading or breadcrumb to the child index;
- require a minimum score margin before expanding;
- return top `p` parents, not just one;
- rerank parents after expansion;
- fall back to child windows when the parent is large and the match is weak.

### 13.2 Stale mapping after re-ingest

The child points to an old parent or a parent from another version. The
citation resolves but the text has changed.

Mitigations:

- version parent and mapping together;
- write new rows, then flip a pointer;
- keep old rows for citation resolution;
- run an orphan check after every ingest.

### 13.3 Parent exceeds the answer budget

A 581-token parent is fine for one query and expensive for ten. A 5,000-token
parent may not fit at all.

Mitigations:

- cap parent size at ingest; split oversized sections;
- summarize oversized parents and store the summary as a second parent;
- return child windows for oversized parents;
- allocate the budget by marginal coverage, not rank alone.

### 13.4 Parent too small

If the parent is one paragraph and the answer spans two paragraphs, the
hierarchy does not help. The parent boundary must match the answer boundary.

Mitigations:

- measure completeness per query type;
- allow multi-parent answers;
- use a larger structural unit (page, chapter) when the answer spans
  paragraphs;
- combine adjacent parents when a query needs them.

### 13.5 Orphan children

A child points to a missing parent. Retrieval returns a hit and the expansion
fails.

Mitigations:

- foreign key or referential-integrity check;
- ingest-time validation;
- a health check that samples child IDs and resolves them;
- a fallback to child text when the parent is missing.

### 13.6 Duplicate parents

The same section is stored under two IDs because the heading changed or the
document was ingested twice. The index has duplicate children and the answer
context repeats text.

Mitigations:

- canonicalize headings and document IDs;
- content-hash the parent text and dedupe;
- make ingest idempotent;
- monitor parent count per document.

### 13.7 Top-k dilution

If `child_k` is too large, many weak children map to many parents and the
candidate set is noisy. If it is too small, a parent with one relevant child
and one irrelevant child may be missed.

Mitigations:

- tune `child_k` on a labeled set;
- use a score threshold as well as a rank cutoff;
- dedupe before ranking parents;
- measure recall@k for parents, not just children.

### 13.8 Score aggregation bugs

Max, sum, and mean produce different rankings. Sum favors many children; mean
favors parents with uniformly good children; max favors one strong child. The
lab uses max and documents why.

Mitigations:

- write down the aggregation rule;
- unit-test it with a parent that has two children;
- compare variants on the same query set;
- do not change the rule without re-running evaluation.

### 13.9 Heading leakage

The heading prefix can leak information that is not in the body, or make every
child in a section match the section name. That is usually desirable for
matching, but it can hurt precision when the query is about a different section
with a similar name.

Mitigations:

- use the full breadcrumb, not just the leaf heading;
- test with near-duplicate section names;
- keep the returned text as the body, not the heading;
- do not put tenant or permission data in the index text.

### 13.10 Tenant leak through expansion

The child passes the tenant filter; the parent belongs to another tenant because
the mapping is wrong or the parent table is not filtered.

Mitigations:

- store tenant on the parent and filter the expansion;
- enforce the mapping within a tenant;
- test cross-tenant expansion explicitly;
- never trust a client-supplied parent ID.

### 13.11 Citation mismatch

The citation points to the child ID but the answer uses the parent text. The
user clicks the citation and sees a sentence that does not contain the quoted
evidence.

Mitigations:

- cite the parent ID and the child ID;
- store the child's span within the parent;
- highlight the matched sentence inside the parent;
- keep the parent text immutable per version.

### 13.12 Context budget explosion

Returning five 581-token parents costs 2,905 tokens. The answer model may
truncate, ignore the middle, or slow down.

Mitigations:

- cap the number of parents;
- rank parents by marginal coverage;
- summarize long parents;
- measure answer quality against token budget, not just retrieval recall.

### 13.13 Cache key drift

The cache key includes the child ID but the parent text changed. A cached
answer cites stale evidence.

Mitigations:

- include the parent version or text hash in the cache key;
- invalidate on re-ingest;
- store the citation snapshot with the cached answer.

### 13.14 Parent fetch latency

The mapping lookup is fast; the parent fetch crosses a network boundary and
dominates latency.

Mitigations:

- colocate parent text with the index;
- batch parent fetches;
- cache hot parents;
- use a local read replica for the parent store.

## 14. Production architecture

### 14.1 Ingest

```
parse -> sections -> parents -> children -> embed -> index
                         |
                         +-> mapping table
```

Stages:

1. **Parse** the document into a structure tree (topic 34a).
2. **Section** the tree into parents. Keep the heading path.
3. **Chunk** each parent into children. Keep the child's ordinal and span.
4. **Enrich** both levels with tenant, roles, dates, source, version (34c).
5. **Embed** children. Optionally embed parent summaries.
6. **Index** child vectors with `parent_id` in the payload.
7. **Write** parent rows and mapping rows in the same transaction.
8. **Validate** orphans, duplicate IDs, and empty parents.

### 14.2 Storage

| Store | Content | Key |
|---|---|---|
| object store | original files | `source_uri` |
| document DB | parent text, metadata, version | `parent_id` |
| mapping table | child to parent | `child_id` |
| vector index | child vectors + payload | `child_id` |
| cache | answers, parent snapshots | query + version |

The parent text can live in the same database as the mapping, which makes the
expansion a single join. If the parent text is in an object store, batch the
fetches and cache the hot set.

### 14.3 Index

The vector index stores children. The payload needs:

- `child_id`;
- `parent_id`;
- `doc_id`;
- `tenant`, `roles`, `effective`, `superseded` (for filtering);
- `section_path` (for display and citation);
- `text_hash` (for cache and drift).

Do not put the full parent text in the vector payload unless the payload store
is designed for it. Payloads are for filtering and routing; the parent store is
for text.

### 14.4 Query

```
query
  -> embed
  -> child vector search (top k, filtered)
  -> dedupe by parent
  -> rank parents
  -> fetch parents (batched)
  -> assemble context within budget
  -> generate answer with parent citations
```

The query path has two budgets: the retrieval budget (`k` children) and the
answer budget (parent tokens). Tune them separately.

### 14.5 Observability

Log per query:

- `child_k`, number of child hits, number of distinct parents;
- top child score and score margin;
- parent IDs returned and their token counts;
- whether the budget truncated a parent;
- expansion latency;
- citation IDs;
- whether the answer abstained.

Aggregate:

- parent recall@k;
- completeness on a labeled set;
- average parent tokens per answer;
- percentage of answers that hit the budget cap;
- orphan mapping count;
- stale parent count.

## 15. Operations and SLOs

### 15.1 Metrics

| Metric | Definition | Target |
|---|---|---|
| parent recall@5 | fraction of queries whose gold parent is in top 5 | > 0.95 |
| completeness | fraction of answers with all required facts | > 0.90 |
| avg parent tokens | mean returned parent tokens | < 1,200 |
| budget hit rate | fraction of queries that hit the context cap | < 5% |
| expansion p95 | time to fetch parents | < 50 ms |
| orphan rate | children without parents | 0 |
| stale rate | children pointing at superseded parents | 0 |

### 15.2 Alerts

- orphan rate > 0 for 5 minutes;
- parent recall drops more than 5 points week over week;
- budget hit rate > 10%;
- expansion p95 > 100 ms;
- parent store error rate > 0.1%;
- duplicate parent count grows after an ingest.

### 15.3 Backfills

When you change the child splitter or the heading prefix:

1. build a shadow index;
2. run the labeled query set against both;
3. compare completeness, tokens per complete, and latency;
4. flip traffic only if the new index wins;
5. keep the old index for rollback.

Do not re-embed in place without a shadow. A splitter change can move every
child ID, which breaks citations and caches.

### 15.4 Cost

The hierarchy's recurring costs:

- **storage**: parent text + child text + mapping;
- **embedding**: one vector per child, not per parent;
- **query**: child search + parent fetch + more context tokens.

The one-time cost is the ingest pipeline. The lab's storage overhead is 2.73x
flat 180; the query cost is 94.9 tokens per complete answer versus 114.3 for
flat 600. The trade is favorable when completeness matters and the parents are
not enormous.

## 16. How this lands in Project 1

Project 1 (`phase-03-embeddings-rag/project-01-rag-service`) currently chunks
documents into flat chunks and cites them. A parent-child upgrade has five
parts.

### 16.1 Chunk model

Add a `parent_id` and a `child_index` to the chunk record. The existing
`chunk_id` becomes the child ID. Add a parent table:

```python
@dataclass(frozen=True)
class Parent:
    parent_id: str
    doc_id: str
    section_path: tuple[str, ...]
    text: str
    version: str
```

### 16.2 Ingest

The current chunker emits chunks. Change it to emit `(parent, children)` pairs:

```python
for section in document.sections:
    parent = Parent(...)
    children = [Child(...) for sentence in split_sentences(section.body)]
    yield parent, children
```

Write parents first, then children, then the mapping, in one transaction.

### 16.3 Retrieval

The current retriever returns chunks. Add an expansion step:

```python
hits = vector_index.search(query, k=child_k, filters=...)
parent_ids = dedupe(hit.parent_id for hit in hits)
parents = parent_store.fetch_many(parent_ids, tenant=...)
context = assemble(parents, budget=...)
```

Keep the child hits for citations and debugging.

### 16.4 Citations

The citation should include:

- `parent_id` (section-level target);
- `child_id` (the matched sentence);
- `doc_id`, `section_path`, `version`;
- the text hash of the parent.

The user sees the parent excerpt with the child sentence highlighted. The
citation resolves to the version that was used, not the latest version.

### 16.5 Abstention

If the filtered child search returns nothing, abstain (topic 34f). Do not
expand a random parent to fill the context. If the parent fetch fails, fall
back to the child text and mark the answer as lower-confidence.

### 16.6 Migration path

1. Add parent rows and mappings without changing retrieval.
2. Build the child index in shadow.
3. Compare completeness and tokens on the labeled set.
4. Switch the retriever to child search plus parent expansion.
5. Keep flat retrieval as a fallback for one release.
6. Remove the flat path only after the metrics hold.

## 17. Exercises

### Exercise 1 - Change the parent boundary

Rebuild the corpus with page-sized parents instead of sections. Measure
completeness and tokens per complete answer. Which queries get better and which
get worse? Explain the difference using the answer boundaries.

### Exercise 2 - Vary child_k

Run the lab with `child_k` of 1, 3, 5, and 10. Plot parent recall and average
tokens. At what point does more child recall stop helping the answer?

### Exercise 3 - Sum versus max

Implement sum aggregation and a max-plus-count hybrid. Compare them on the nine
queries. Which queries change, and why? Does the long operations parent win
more often with sum?

### Exercise 4 - Sentence windows

Replace the parent with a window of `w` sentences around the matched child.
Sweep `w` from 0 to 3. Find the point where the window matches the section's
completeness at a lower token cost.

### Exercise 5 - Heading depth

Try the leaf heading, the full breadcrumb, and no heading. Measure the effect on
the bare-child failures (`vendor-approval`, `oncall-handoff`,
`debug-retention`). Does a deeper breadcrumb help or add noise?

### Exercise 6 - Parent cap

Cap parents at 100, 200, and 400 tokens. For oversized parents, return the best
child window instead. Measure completeness against tokens. Which queries lose
facts, and where are those facts located?

### Exercise 7 - Multi-parent answers

Modify the retriever to return the top two parents. Add a query that needs facts
from two sections (for example, "compare SEV1 and SEV2 response targets"). Does
the second parent add the missing facts or just tokens?

### Exercise 8 - Tenant-aware expansion

Add a tenant field to parents and children. Create a mapping bug that points a
child at another tenant's parent. Write a test that catches it. Then fix the
expansion query to filter by tenant.

### Exercise 9 - Citation spans

Store the child's character span within the parent. Render a citation that
highlights the matched sentence inside the parent excerpt. Check that the span
is correct after a re-ingest that inserts a sentence.

### Exercise 10 - Real embeddings

Replace BM25 with a dense embedding model and repeat the sweep. Does the
heading prefix matter as much? Does the parent-only truncation failure persist?
Write down which conclusions are scorer-independent and which are not.

## 18. Syllabus mapping

Phase 4 asks for production RAG concerns: retrieval quality, context
construction, citations, evaluation, and cost. This topic maps as follows.

| Syllabus concern | Where this note covers it |
|---|---|
| chunking and retrieval units | sections 1, 3, 4 |
| context construction | sections 6, 7, 9 |
| citations and grounding | sections 5.4, 13.11, 16.4 |
| metadata and filtering | sections 12.2, 13.10 |
| evaluation | sections 1.2, 7.2, 9.4, 15.1 |
| cost and latency | sections 7, 9.3, 15.4 |
| failure analysis | section 13 |
| production architecture | section 14 |
| project integration | section 16 |

The lab is deliberately small. The point is not the nine queries; it is the
measurement discipline: define completeness, compare against flat and
parent-only baselines, report tokens per complete answer, and ablate the context
carrier.

## 19. Sources and what was taken from each

### Anthropic - contextual retrieval

Source: https://www.anthropic.com/news/contextual-retrieval

Used for:

- the idea that a chunk's meaning depends on its document context;
- prepending situating context before embedding;
- the distinction between contextual embeddings and contextual BM25;
- the warning that context must come from the document, not from a guess.

The lab's heading prefix is a deterministic, zero-cost subset of contextual
retrieval: the section heading is the context. The notes do not claim the
vendor's reported failure-rate reductions; the lab measures its own corpus.

### LlamaIndex - parent-child / auto-merging retrieval

Source: https://docs.llamaindex.ai/en/stable/examples/retrieval/auto_merging_retrieval/

Used for:

- the pattern of indexing small units and returning larger parent units;
- the idea of merging sibling children into a parent when several match;
- the practical concern that parent size must fit the answer budget.

The lab implements the simplest version: one best child, one parent. It does
not implement auto-merging of multiple siblings, which is left as an exercise.

### LangChain - ParentDocumentRetriever

Source: https://python.langchain.com/docs/modules/data_connection/retrievers/parent_document_retriever/

Used for:

- the splitter hierarchy: parent splitter and child splitter;
- storing parent documents by ID and returning them after child search;
- the warning that child IDs must map to stable parent IDs.

The lab's `Parent` and `Child` dataclasses and the `child_id -> parent_id`
mapping mirror this design without the framework dependency.

### ColBERT / ColBERTv2 - late interaction

Source: https://arxiv.org/abs/2004.12832

Used for:

- the idea that fine-grained matching and complete context are separate
  concerns;
- multi-vector representations as an alternative to a single chunk vector;
- the trade-off between index size and matching precision.

The lab does not implement late interaction. The reference is here because it
sharpens the distinction: parent-child is a data-model answer to a problem that
late interaction answers at the model level.

### RAPTOR - recursive abstractive processing

Source: https://arxiv.org/abs/2401.18059

Used for:

- hierarchical summaries as parents;
- the idea that broad questions need higher-level nodes;
- the cost of building the tree with an LLM.

The lab uses raw section text, not summaries. RAPTOR is the next step when raw
parents are too long or too detailed for broad questions.

### Microsoft GraphRAG

Source: https://arxiv.org/abs/2404.16130

Used for:

- the limits of a tree when answers require multi-hop links across documents;
- community summaries as a different kind of parent;
- the cost and complexity of graph construction.

Graph RAG is topic 34g. The lab's hierarchy is a tree; a graph is a different
answer to a different question.

### Topic 29 - chunking

Used for:

- sentence splitting and chunk boundaries;
- the rule that chunking is an ingest decision;
- stable chunk IDs.

### Topic 33 - metadata filtering

Used for:

- filtering children before scoring;
- the requirement that parent expansion respect the same filters;
- the tenant-leak failure mode.

### Topic 34c - contextual enrichment

Used for:

- the heading prefix as a cheap context carrier;
- the distinction between matching context and answer context;
- the measured warning that extra context can pollute ranking.

### Topic 34 - citations and grounding

Used for:

- parent and child IDs as citation targets;
- the rule that citations point to the evidence text;
- the link between missing evidence and abstention.

### The implementation

`implementation/parent_child_lab.py` is the source of every measured number in
this note. If you change the corpus, the child splitter, the heading prefix, the
retrieval parameters, or the aggregation rule, re-run the lab and update
sections 7, 8, 9, and 15.

## 20. One-paragraph summary

Parent-child retrieval separates the unit that matches from the unit that
answers. Index sentence-sized children so a query can find the exact evidence;
store section-sized parents once and return them after a child matches. The lab
makes the trade-off concrete: on nine multi-fact questions, the best flat chunk
size answers 7 of 9, parent-only indexing answers 6 of 9 because the long
operations parent's answer sits beyond a 512-token window, child-only answers 1
of 9, and heading-prefixed child-to-parent answers 9 of 9 at 94.9 tokens per
complete answer - 17.0% fewer than flat 600 while answering two more questions.
The hierarchy costs 2.73x the storage of flat 180 and 49 child vectors instead
of 29, and a parent fetch can dominate query latency if the parent store is
remote. The heading prefix is not decoration: without it, the same
child-to-parent design falls to 6 of 9 and 236.7 tokens per complete answer
because short sentences lose the section terms that broad queries use. Use the
pattern when answers are multi-fact, structure is reliable, parents fit the
budget, and you can enforce the mapping; skip it when one small chunk already
answers the question, when parents are enormous, or when the corpus has no
trustworthy structure. The durable lesson is to measure completeness and tokens
per complete answer against flat and parent-only baselines before adding a
second level to the index.
