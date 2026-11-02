# Topic 30 — Hybrid search

**Phase:** 4 (RAG that survives production) · **Before:** Topic 25
**Sources:** [ParadeDB — Hybrid Search in PostgreSQL: The Missing Manual](https://www.paradedb.com/blog/hybrid-search-in-postgresql-the-missing-manual) · [Elastic — Hybrid search in Elasticsearch](https://www.elastic.co/search-labs/blog/hybrid-search-elasticsearch)
**Implementation:** [`implementation/hybrid_search.py`](implementation/hybrid_search.py) · **SQL reference:** [`implementation/postgres_hybrid.sql`](implementation/postgres_hybrid.sql) · **Tests:** [`implementation/test_hybrid_search.py`](implementation/test_hybrid_search.py) · **Recorded run:** [`implementation/hybrid_search_cmd_output.txt`](implementation/hybrid_search_cmd_output.txt)

**Done when:** BM25 + dense fusion runs in your stack, and you name query types where pure vector loses.

**Short answer:** run **BM25 and dense retrieval in parallel, then fuse with Reciprocal Rank Fusion (RRF)**. On the lab's 16-document, 12-query fixture, RRF reaches hit@5 = 1.000 and MRR = 0.958, versus 0.833/0.722 for BM25 alone and 0.917/0.669 for dense alone. The families explain why: BM25 is perfect on identifiers (1.000/1.000) and weak on paraphrases (0.667/0.444); dense is the mirror image (0.833/0.464 on identifiers, 1.000/0.875 on paraphrases). Pure vector retrieval loses on **exact codes, error numbers, SKUs, version numbers, acronyms, exact phrases, rare jargon, negation, and short keyword queries**. Pure BM25 loses on **paraphrase, synonymy, conceptual questions, and vocabulary mismatch**. Fusion is the default when both query types exist; routing is a cost optimisation, not a quality guarantee.

---

## 1. The problem hybrid search solves

A retrieval system has to answer two different kinds of query with one index:

- **"ERR_42P01"** — the answer is the document that contains that exact token. The user knows the token; the system must not blur it.
- **"Which index approach suits a machine with little working storage?"** — the answer is a document about IVFFlat and memory. The user does *not* know the corpus's vocabulary; the system must bridge the gap.

Lexical retrieval (BM25) is precise but literal. Dense retrieval is semantic but fuzzy. Neither is universally better, and the failure modes are complementary. Hybrid search runs both and combines their rankings.

The two linked sources describe the same architecture from two different stacks:

- **ParadeDB** puts BM25 into PostgreSQL via `pg_search`, keeps vectors in `pgvector`, and fuses with RRF in a SQL CTE. One database, no sync pipeline.
- **Elastic** exposes lexical and kNN retrievers, fuses with RRF or convex combination (CC), and scales as a separate search engine.

The lab implements the mechanics offline, then the SQL file shows the Postgres-era production shape.

---

## 2. BM25 refresher (TF-IDF lineage, no deep math)

### 2.1 From TF-IDF to BM25

TF-IDF scores a document by summing, over query terms:

```
TF-IDF(q, d) = Σ_t tf(t, d) * idf(t)
```

Two problems:

1. **Term frequency grows without bound.** A document that repeats a term 50 times is not 50 times more relevant. Relevance saturates.
2. **Document length is ignored.** A 10,000-word document has more chances to contain a term than a 100-word document. Raw TF unfairly favours long documents.

BM25 fixes both with a saturating term-frequency function and a length normalisation:

```
BM25(q, d) = Σ_{t ∈ q} IDF(t) * [ tf(t, d) * (k1 + 1) ]
                            / [ tf(t, d) + k1 * (1 - b + b * |d| / avgdl) ]
```

Where:

- `tf(t, d)` is the number of occurrences of term `t` in document `d`.
- `|d|` is the document length in tokens; `avgdl` is the average length across the corpus.
- `k1` controls TF saturation. Typical range 1.2–2.0; the lab uses **1.5**.
- `b` controls length normalisation. `b = 0` disables it; `b = 1` applies it fully. Typical value **0.75**.
- `IDF(t)` is the inverse document frequency.

The lab uses the always-positive variant:

```
IDF(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
```

Where `N` is the number of documents and `df(t)` is the number of documents containing `t`. The `+1` inside the log keeps the IDF positive even for a term that appears in every document. Some implementations use `ln((N - df + 0.5)/(df + 0.5))`, which can go negative; the positive variant is safer for fusion and for small corpora.

### 2.2 What each component does

**Term frequency with saturation.** The numerator `tf * (k1 + 1)` and denominator `tf + k1 * (...)` mean:

- At `tf = 1`, the contribution is already substantial.
- As `tf → ∞`, the contribution approaches `IDF * (k1 + 1)`. Each additional occurrence adds less.
- `k1` sets how quickly saturation happens. A small `k1` saturates fast; a large `k1` rewards repetition longer.

This is why BM25 does not let keyword stuffing dominate: the 20th occurrence of a term is worth almost nothing.

**Inverse document frequency.** A term that appears in 5% of documents is discriminating; a term that appears in 80% is not. IDF gives the rare term more weight. This is the component PostgreSQL's native `ts_rank` lacks: `ts_rank` scores each row in isolation and does not know global corpus statistics. ParadeDB's article makes this the central argument for `pg_search` over native full-text search.

**Document-length normalisation.** The denominator penalises long documents. With `b = 0.75`, a document twice the average length gets a length penalty, but not a full one. This prevents a long manual that mentions a term once from outranking a focused page that is about the term.

### 2.3 What BM25 is good and bad at

**Good at:**

- Exact tokens: error codes, IDs, SKUs, version numbers, CVE IDs, function names.
- Rare terms: domain jargon, product names, legal phrases.
- Exact phrases (with a phrase operator).
- Short keyword queries.
- Deterministic, explainable scoring: you can show why a document ranked.
- No embedding model, no GPU, cheap to run.

**Bad at:**

- Synonymy: "pause" vs "back off" vs "throttle"; "memory" vs "working storage".
- Paraphrase: the user's words do not appear in the document.
- Conceptual questions: "which index suits a small machine?" may share no terms with the answer.
- Cross-lingual retrieval.
- Typos and morphological variants that the analyzer does not handle.
- Semantic negation: BM25 sees `not` as a term, not as a polarity operator.
- Word order beyond explicit phrase queries.

The lab's BM25 is a standard Okapi implementation with `k1=1.5`, `b=0.75`, tokenisation that preserves identifiers like `err_42p01` and `hnsw.ef_search`, and content-term filtering that drops stopwords. The exact token preservation is deliberate: it is the lexical half's whole advantage.

### 2.4 The analyzer is part of the algorithm

BM25 is only as good as its tokenizer. The same text can produce very different indexes depending on:

- **Case folding.** `ERR_42P01` vs `err_42p01`.
- **Stemming.** `rotate`, `rotating`, `rotation` → `rotat`.
- **Stopwords.** Dropping `not` is a correctness bug for negation queries.
- **Punctuation.** `ERR_42P01` may split into `err`, `42`, `p01`; `hnsw.ef_search` may split at the dot.
- **N-grams.** Character n-grams can recover codes that the word tokenizer breaks, at the cost of index size.
- **Language.** English stemming is wrong for other languages.

ParadeDB's example uses `pdb.simple('stemmer=english')`. The SQL reference file warns that for exact codes you should add a normalised `code` column and a second index (`pdb.ngram` or a btree), because the English stemmer may not preserve `ERR_42P01` as one token. That is a production detail worth taking seriously: the lexical half's advantage disappears if the analyzer destroys the token.

---

## 3. Pure-vector blind spots

Dense retrieval encodes the query and each document into vectors and compares them with cosine similarity (or dot product / Euclidean distance). It is excellent at meaning, and bad at identity. The blind spots:

### 3.1 Exact identifiers

Error codes (`ERR_42P01`), order IDs (`INV-2026-0042`), ticket IDs, SKUs, CVE IDs, transaction IDs, and database constraint names. An embedding model maps `ERR_42P01` and `ERR_42P02` to nearly the same neighbourhood because they are both "database errors". The user needs the exact one.

Lab evidence:

```
i-429: "429"
  bm25:  [('rate-limits', 2.3309)]
  dense: [('security', 0.3714), ('pagination', 0.3293), ('postgres-errors', 0.2309)]
```

Dense retrieval misses `rate-limits` entirely. BM25 ranks it first. The hybrid list restores it, but note the RRF tie: `rate-limits` and `security` both receive `1/61 = 0.0164` because each is rank 1 on one list; the deterministic tie-break by document ID puts `rate-limits` first. A different tie-break could change the top result. That is a real RRF property, not a bug in the fixture.

### 3.2 Version numbers and numeric constraints

`PostgreSQL 15.4` vs `14.2`, `pgvector 0.8`, `p99`, `HTTP 429`, `30 days`, `7 days`. Embeddings blur digits. BM25 treats them as tokens (if the analyzer preserves them). The ParadeDB article names this exact failure: vector search "might return documents about related but different concepts" and cannot distinguish `15.4` from `14.2`.

### 3.3 Acronyms and initialisms

`SAML`, `SCIM`, `HMAC-SHA256`, `HNSW`, `IVFFlat`, `SSO`, `RBAC`. The model may know the expansion but not the exact acronym, or may conflate two acronyms with the same letters in different domains.

Lab evidence:

```
i-hmac: "HMAC-SHA256"   bm25 rank 1, dense rank 5
i-sso:  "SAML Okta SCIM" bm25 rank 1, dense rank 1
```

The second is easy because the document repeats the terms; the first shows the risk.

### 3.4 Proper names, product names, API methods

`pg_stat_statements`, `hnsw.ef_search`, `Stripe`, `Okta`, `mxbai-rerank-v2`. These are long-tail entities. The embedding model may have seen the general concept but not the specific name, or may map two similar product names together.

### 3.5 Exact phrases and quoted strings

A user pastes an error message or a contract clause. Dense retrieval returns semantically similar passages, not the exact string. BM25 with a phrase operator returns the exact passage. The lab's `query_type` classifies a quoted query as `exact_phrase` and routes it to BM25.

### 3.6 Rare jargon and domain vocabulary

A corpus-specific term that the embedding model never saw during training gets a generic vector. BM25 gives it a high IDF because it is rare in the corpus. This is the "rare term" advantage of lexical retrieval.

### 3.7 Negation and polarity

"Which plan does **not** include SSO?" Dense retrieval often retrieves passages about SSO, including the plans that do include it, because the embedding captures the topic and loses the polarity. BM25 at least sees `not` as a term, though it does not understand scope either. Neither is sufficient alone; a reranker with negation features (Topic 31) or a query rewrite that preserves negation (Topic 32) is the real fix.

### 3.8 Short keyword queries

"hnsw.ef_search", "pgvector halfvec", "429". There is little context for an embedding to work with; the query vector is dominated by the model's prior. BM25 is exact and cheap.

### 3.9 Code, config keys, and function signatures

`CREATE INDEX ... USING hnsw`, `hnsw.ef_search = 100`, `pdb.score(id)`. Dense models are trained mostly on natural language; code tokens are often split or mapped to generic concepts. BM25 with a code-aware analyzer is better.

### 3.10 Out-of-vocabulary and new tokens

A new product name, a new error code, a new internal acronym. The embedding model has no representation for it; the vector is arbitrary. BM25 indexes it the moment it appears.

### 3.11 The mirror image: where BM25 loses

For balance, the lab's paraphrase family:

```
p-pause: "What should clients do when a service tells them to pause?"
  bm25:  [('incident-response', 2.3637), ('pagination', 2.0076), ('rate-limits', 1.8404)]
  dense: [('support-onboarding', 0.15), ('api-overview', 0.078), ('postgres-errors', 0.077)]
  hybrid: [('rate-limits', 0.0315), ('incident-response', 0.0164), ('support-onboarding', 0.0164)]
```

BM25 ranks the correct `rate-limits` third because the query says "pause" and the document says "back off" / "retry-after". Dense also ranks it poorly (outside the top 3 shown), but the two lists agree enough that RRF puts `rate-limits` first. This is the synergy case: neither retriever is confident, but both are *less wrong* than the alternatives.

Other paraphrase misses: `p-replay` and `p-walk` are not in BM25's top 5 at all, while dense ranks them first. That is the cleanest evidence that pure lexical retrieval loses on vocabulary mismatch.

---

## 4. Fusion: RRF vs score fusion

### 4.1 Reciprocal Rank Fusion

RRF converts each retriever's ranked list into a score using only the rank:

```
RRF(d) = Σ_i w_i / (k + rank_i(d))
```

Where:

- `rank_i(d)` is the 1-based rank of document `d` in retriever `i`.
- `k` is a damping constant, typically **60**.
- `w_i` is an optional weight for retriever `i` (default 1.0).
- A document absent from a list contributes 0 from that list.

Why it works:

- **No score calibration.** BM25 scores are unbounded; cosine similarities are bounded. RRF never compares them. It only compares ranks, which are on the same scale by construction.
- **Consensus is rewarded.** A document that is rank 1 on both lists gets `2/(k+1)`; a document that is rank 1 on one list and absent from the other gets `1/(k+1)`. Agreement wins.
- **`k` damps the top.** With `k = 60`, rank 1 contributes `1/61 ≈ 0.01639` and rank 10 contributes `1/70 ≈ 0.01429`. The gap is small, so one retriever cannot dominate just because it is confident at the top. A smaller `k` sharpens the advantage of top ranks; a larger `k` flattens it.
- **It is robust to outliers.** A single huge BM25 score does not swamp the fusion.

Costs:

- **It throws away score magnitude.** A document that is *much* more relevant on one retriever is treated the same as a barely-relevant document at the same rank. If your score distributions are well calibrated, CC can be better.
- **It depends on candidate depth.** If a document is rank 1 on BM25 but rank 13 on dense, and you only pull 10 from dense, the fusion never sees the agreement. The SQL reference uses `candidates` 20–100; the lab uses `candidate_k = 8` for speed. Topic 32 later raises the depth to `max(limit * 4, 20)` after a shallow window produced a spurious tie. The lesson is general: **pull wide enough that cross-retriever agreement survives fusion**.
- **Ties are common.** Rank 1 on one list and absent on the other produces the same score as rank 1 on the other list and absent on the first. Tie-break deterministically (by document ID, then by a stable secondary signal), and log the provenance (`lists_matched`) so you can see whether a win is consensus or a tie.
- **`k` is a parameter.** Elastic's article notes that tuning `k` is not trivial and that ranking quality can be affected by increasing the result set size. Do not assume 60 is optimal for your corpus; sweep it.

The lab's implementation:

```python
def reciprocal_rank_fusion(rankings, k=60, weights=None, limit=None):
    scores = {}
    for list_index, (ranking, weight) in enumerate(zip(rankings, weights)):
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + weight / (k + rank)
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return [FusedHit(doc_id, score, rank, ...) for rank, (doc_id, score) in enumerate(ordered[:limit], start=1)]
```

The `FusedHit` also stores which lists matched and at what rank, so the fusion is auditable.

### 4.2 Weighted RRF

Weights encode a prior about the query mix:

```
weighted_rrf(d) = Σ_i w_i / (k + rank_i(d))
```

ParadeDB's example uses 70% lexical / 30% semantic for technical documentation where users paste codes and function names. That is a reasonable prior for API docs, but it is a prior, not a fact. Tune it on labelled queries and re-tune when the query mix changes. A rising share of natural-language queries with a stale 70/30 lexical weight is a quality regression waiting to happen.

The lab exposes `weights: tuple[float, float]` on `HybridSearcher.search`, so the same index can be evaluated at 1:1, 0.7:0.3, and 0.3:0.7 on the same query set.

### 4.3 Score fusion (convex combination)

Score fusion normalises each retriever's scores and combines them:

```
score(d) = Σ_i w_i * normalise(score_i(d))
```

Common normalisers:

- **Min-max:** `(s - min) / (max - min)` within the candidate window.
- **Z-score:** `(s - mean) / std`.
- **Rank-based:** convert to `1/rank`, which is RRF-like.
- **Model-based:** a learned fusion model.

The lab uses min-max:

```python
def minmax_normalise(hits):
    low, high = min(values), max(values)
    return {hit.doc_id: (hit.score - low) / (high - low) for hit in hits}
```

Why it is fragile:

1. **The normalisation depends on the candidate window.** Change `LIMIT` from 8 to 100 and every normalised score changes, because the min and max change. The SQL reference calls this out explicitly.
2. **Outliers compress the rest.** One huge BM25 score makes every other document look near zero after min-max.
3. **Missing documents get zero, not neutral.** If a document is absent from one retriever's list, its contribution from that retriever is 0. That is a penalty, not a neutral vote. RRF has the same issue, but its rank-based scale makes the penalty more interpretable.
4. **Weights need calibration.** Equal weights assume the two score distributions are equally informative after normalisation. They usually are not.
5. **Score scales are not comparable.** BM25 is unbounded; cosine is bounded. Min-max makes them comparable *within a window*, but the mapping is not stable across queries.

When CC wins: you have labelled queries, stable score distributions, and enough data to calibrate weights. Elastic's article summarises the trade-off: good calibration makes CC more effective than RRF; RRF needs no calibration but is not trivial to tune `k` and can be affected by result-set size. The lab's result is consistent: uncalibrated equal-weight CC loses to RRF.

### 4.4 Elastic's framing

Elastic describes two common fusion methods:

- **Convex Combination (CC) / linear combination:** normalise lexical and semantic scores, combine with weights α and β. Weights below 1 deboost; weights above 1 boost.
- **RRF:** no score calibration or normalisation; score by rank with a constant `k`.

Its table of pros and cons:

| Method | Pros | Cons |
|---|---|---|
| CC | Good calibration makes it more effective than RRF | Requires good weights; optimal weights are dataset-specific |
| RRF | No calibration; fully unsupervised; no need to know min/max scores | `k` is not trivial to tune; ranking can be affected by result-set size |

Elastic's `rrf` retriever exposes `rank_constant` (default 60) and `rank_window_size` (defaults to `size`). `rank_window_size` is the candidate depth: it retrieves that many documents from each retriever before RRF, then returns the top `size`. That is the same candidate-depth decision as the SQL file's `LIMIT :candidates`. Elastic notes that RRF ranking requires a commercial (Enterprise) license; CC is the alternative without it.

---

## 5. Sparse + dense in a Postgres-era stack

### 5.1 The shape

```
                    ┌─────────────────────────────┐
   query ──────────▶│  embed query (app or DB)    │
                    └────────────┬────────────────┘
                                 │
              ┌──────────────────┴──────────────────┐
              ▼                                     ▼
   ┌─────────────────────┐               ┌─────────────────────┐
   │ BM25 (pg_search)    │               │ pgvector HNSW       │
   │ top :candidates     │               │ top :candidates     │
   └──────────┬──────────┘               └──────────┬──────────┘
              │                                     │
              └──────────────────┬──────────────────┘
                                 ▼
                    ┌─────────────────────────────┐
                    │ RRF: Σ 1/(k + rank)         │
                    │ join documents, filter       │
                    │ order, limit                 │
                    └─────────────────────────────┘
```

The SQL reference file implements this in one CTE:

```sql
WITH fulltext AS (
    SELECT id, ROW_NUMBER() OVER (ORDER BY pdb.score(id) DESC) AS r
    FROM documents
    WHERE title ||| :'q'::boost(2) OR content ||| :'q'
    LIMIT :candidates
),
semantic AS (
    SELECT id, ROW_NUMBER() OVER (ORDER BY embedding <=> :'qv'::vector) AS r
    FROM documents
    WHERE embedding IS NOT NULL
    ORDER BY embedding <=> :'qv'::vector
    LIMIT :candidates
),
contributions AS (
    SELECT id, 1.0 / (:k + r) AS s FROM fulltext
    UNION ALL
    SELECT id, 1.0 / (:k + r) AS s FROM semantic
)
SELECT d.id, d.title, SUM(c.s) AS rrf_score, COUNT(*) AS lists_matched
FROM contributions AS c
JOIN documents AS d USING (id)
GROUP BY d.id, d.title
ORDER BY rrf_score DESC, d.id
LIMIT 10;
```

### 5.2 ParadeDB / pg_search details

- **Extension:** `CREATE EXTENSION pg_search`.
- **Index:** `CREATE INDEX ... ON documents USING paradedb (id, title::pdb.simple('stemmer=english'), content::pdb.simple('stemmer=english')) WITH (key_field = id)`.
- **Score:** `pdb.score(id)` returns the BM25 score.
- **Operators:** `|||` is disjunction (match any), `&&&` is conjunction (match all), `###` is phrase matching. `::boost(2)` boosts the title.
- **Why not native `ts_rank`:** it scores rows in isolation and does not use global document frequency, so it cannot discount a term that appears in 80% of documents. BM25 can. Use native `tsvector` as a fallback/filter, not as a BM25 replacement.
- **Code tokens:** the English stemmer may split `ERR_42P01`. Add a normalised `code` column and an exact/ngram index if identifiers matter.

### 5.3 pgvector details

- **Type:** `embedding vector(1536)`; keep the dimension identical to the model that produced it. Never mix models in one column.
- **Distance:** `<=>` is cosine distance; `1 - (embedding <=> query)` is cosine similarity.
- **Index:** HNSW with `m = 16`, `ef_construction = 64`; tune `hnsw.ef_search` at query time (higher = better recall, more latency).
- **Build cost:** HNSW is memory- and time-intensive to build. Measure ingest throughput with the index present, not after dropping it.
- **ANN recall:** compare the ANN top-N with an exact scan on a sample. If overlap is poor, raise `ef_search` before changing models.
- **Filtered search:** filters can reduce the candidate pool and hurt ANN recall. Apply the same filters inside both CTEs before `LIMIT`; otherwise one retriever may return fewer than `:candidates` rows and the fusion becomes lopsided. Newer pgvector versions add iterative scan for filtered queries; verify your version's behaviour.
- **Index size:** `pg_size_pretty(pg_relation_size('documents_hnsw_idx'))`; budget memory for the index, not just the table.

### 5.4 Consistency and operations

- **One database is the main advantage.** Document rows, lexical index, and vectors can be updated in one transaction (or with a status column and a background embedder). There is no dual-write to a separate search engine.
- **Async embedding:** if embeddings are computed by a worker, add `embedding_status` (`pending`, `ready`, `failed`) and exclude non-ready rows from the semantic CTE. A row with `embedding IS NULL` is invisible to dense retrieval; monitor the backlog.
- **Model versioning:** store `embedding_model` and `embedding_version`. Changing the model requires a backfill and a new index; do not mix vectors from two models in one column.
- **Bulk loads:** reindex after bulk loads; build HNSW with enough `maintenance_work_mem`; measure build time and index size.
- **Query plans:** `EXPLAIN (ANALYZE, BUFFERS)` both CTEs. Confirm the planner uses the BM25 index and the HNSW index, not a sequential scan.
- **Connection pooling:** the app should reuse prepared statements; the query text and vector are bind parameters, never string concatenation.
- **Monitoring:** log query type (identifier / exact phrase / keyword / natural language), retriever contribution, fusion score, and whether the top result came from one list or both. A rising share of identifier queries with a stale lexical weight is a signal to re-tune.

### 5.5 Native `tsvector` fallback

If you cannot install `pg_search`, PostgreSQL's built-in full-text search is a real option for small corpora:

```sql
ALTER TABLE documents
ADD COLUMN content_tsv tsvector
GENERATED ALWAYS AS (
    setweight(to_tsvector('english', coalesce(title, '')), 'A') ||
    setweight(to_tsvector('english', coalesce(content, '')), 'B')
) STORED;

CREATE INDEX documents_tsv_idx ON documents USING gin (content_tsv);
```

Then `ts_rank_cd(content_tsv, websearch_to_tsquery('english', :'q'))` provides a lexical rank, and the same RRF CTE works.

What you give up:

- **No global document frequency.** `ts_rank_cd` does not discount common terms the way BM25 does.
- **Weaker relevance ranking.** Treat it as a lexical filter with a weak rank, not as BM25.
- **Less control over tokenisation and boosting** than `pg_search`.

For a small internal corpus with exact identifiers, the fallback plus RRF can be enough. For a search product where relevance is the feature, use real BM25.

### 5.6 Elastic's stack

Elastic's hybrid search has two query shapes:

1. **`query` + `knn`:** a lexical query plus one or more approximate kNN queries, combined by the engine.
2. **`retriever` API (8.14, GA 8.16):** a tree of retrievers, including `standard` (lexical), `knn`, and `rrf`. The `rrf` retriever takes `retrievers`, `rank_constant`, and `rank_window_size`.

Example shape:

```json
POST my-index/_search
{
  "size": 10,
  "retriever": {
    "rrf": {
      "retrievers": [
        { "standard": { "query": { "match": { "text-field": "fox" } } } },
        { "knn": { "field": "title_vector", "query_vector": [0.1, 3.2, 2.1], "k": 5, "num_candidates": 100 } }
      ],
      "rank_constant": 60,
      "rank_window_size": 100
    }
  }
}
```

Elastic's strengths:

- Mature analyzers, language support, stemming, synonyms, phrase queries.
- Aggregations and faceting.
- Distributed scale and replication.
- Hybrid support for dense and sparse vectors.
- RRF and CC built in.

Elastic's costs:

- A separate system to operate and keep in sync with the source of truth.
- RRF requires a commercial license (per the linked article).
- Index mapping and analyzer changes are migrations.
- More moving parts than a single Postgres.

### 5.7 Postgres vs Elastic: a decision table

| Need | Postgres + pg_search + pgvector | Elasticsearch |
|---|---|---|
| One system, transactional consistency | Strong | Requires sync pipeline |
| Small/medium corpus, internal docs | Strong | Overkill |
| Rich analyzers, synonyms, language features | Basic (`pdb.simple`, stemmers) | Strong |
| Aggregations/facets | SQL `GROUP BY` | Strong |
| Distributed search at large scale | Manual partitioning/replicas | Strong |
| BM25 relevance tuning | `pg_search` | Mature |
| Vector scale (100M+) | Possible, but memory-heavy | Purpose-built |
| Operational simplicity | Strong | More components |
| License | Open extensions | RRF feature is commercial |
| Filters/tenant scoping | SQL joins, RLS | Filters, document-level security |

The right question is not "which is better" but "which failure mode can I afford?" Postgres gives you consistency and simplicity; Elastic gives you search features and scale. Both can do hybrid.

---

## 6. The lab implementation

### 6.1 Corpus and queries

`SAMPLE_DOCS`: 16 documents covering API overview, rate limits, pagination, webhooks, SSO, pgvector HNSW/IVFFlat, PostgreSQL errors, billing, data retention, incident response, support onboarding, security, and related topics.

`SAMPLE_QUERIES`: 12 queries in two families:

- **Identifier (6):** `ERR_42P01`, `INV-2026-0042`, `429`, `HMAC-SHA256`, `pgvector 0.8 halfvec`, `SAML Okta SCIM`.
- **Paraphrase (6):** natural-language questions whose wording does not match the answer document.

This family split is the whole experiment. An overall average can hide the complementarity; the family table exposes it.

### 6.2 BM25 index

`BM25Index` builds term counts, document lengths, and document frequencies from `content_terms(doc.searchable)`. `score` implements the formula above. `search` scores every document and returns the top `limit`. It validates `k1 >= 0` and `0 <= b <= 1`.

The tokenizer preserves identifiers:

```
"ERR_42P01 and hnsw.ef_search" -> ["err_42p01", "and", "hnsw.ef_search"]
```

That is not an accident. It is the lexical half's advantage.

### 6.3 Dense index

`DenseEncoder` is a deterministic stand-in with an explicit, documented blind spot:

```python
elif _CODE_RE.search(term):
    features.append("c:<identifier>")
    # Keep an error-code-ish prefix as a weak signal, but not the exact digits.
```

It maps known domain terms to concept dimensions, keeps ordinary words as hashed features, and **collapses opaque identifiers to one `<identifier>` feature**. This deliberately models the real failure mode: dense models can be fuzzy about exact codes, versions, SKUs, and names. It is not a neural model, and the notes say so; the point is to reproduce the mechanics, not to benchmark a provider.

`DenseSearcher` precomputes document vectors and ranks by cosine similarity.

### 6.4 Fusion and routing

`reciprocal_rank_fusion` is the rank-based fusion described above. `minmax_normalise` and `weighted_score_fusion` implement CC. `HybridSearcher` dispatches:

- `bm25`: lexical only.
- `dense`: vector only.
- `hybrid` / `hybrid-rrf`: both, fused with RRF.
- `hybrid-score`: both, fused with min-max CC.
- `routed`: classify the query's surface form; send identifiers/exact phrases/keywords to BM25, everything else to RRF.

`query_type` is a regex/heuristic:

```python
if quoted: return "exact_phrase"
if re.search(r"[A-Za-z_]+[-_/]?\d|\b\d+(?:\.\d+)?\b|\b[A-Z]{2,}\b", query): return "identifier"
if len(content_terms(query)) <= 3: return "keyword"
return "natural_language"
```

`recommend_retriever` sends `identifier`, `exact_phrase`, and `keyword` to BM25; `natural_language` to `hybrid-rrf`.

This is a **policy**, not a learned classifier. It is explainable, cheap, and easy to audit. It is also brittle: a natural-language query that contains `429` is classified as an identifier, and a query with an uppercase acronym is classified as an identifier even when the user is asking a conceptual question. The lab's fixture does not expose that failure, but production will. §9 covers the mitigation.

### 6.5 Evaluation

`evaluate` runs a retriever over the query set and computes hit@5 and MRR against the expected document. The demo prints:

- Overall table.
- Family table.
- Per-query ranks.
- Three `explain` examples (`i-429`, `p-pause`, `p-memory`) with raw BM25/dense/hybrid lists.
- The routing table.

The `explain` output is the most useful debugging artefact: it shows exactly why the fusion changed the ranking.

---

## 7. Measured results

Recorded in `hybrid_search_cmd_output.txt`:

### 7.1 Overall

| Retriever | hit@5 | MRR |
|---|---|---|
| BM25 | 0.833 | 0.722 |
| Dense | 0.917 | 0.669 |
| Hybrid RRF | **1.000** | **0.958** |
| Hybrid score (CC) | 0.917 | 0.875 |
| Routed | **1.000** | **0.958** |

### 7.2 By query family

| Retriever | Identifier hit | Identifier MRR | Paraphrase hit | Paraphrase MRR |
|---|---|---|---|---|
| BM25 | **1.000** | **1.000** | 0.667 | 0.444 |
| Dense | 0.833 | 0.464 | **1.000** | **0.875** |
| Hybrid RRF | **1.000** | **1.000** | **1.000** | **0.917** |
| Hybrid score | **1.000** | **1.000** | 0.833 | 0.750 |
| Routed | **1.000** | **1.000** | **1.000** | **0.917** |

### 7.3 Per-query ranks

```
query        family       bm25  dense   rrf  score
i-err        identifier      1     3     1     1
i-invoice    identifier      1     4     1     1
i-429        identifier      1     -     1     1
i-hmac       identifier      1     5     1     1
i-halfvec    identifier      1     1     1     1
i-sso        identifier      1     1     1     1
p-memory     paraphrase      3     1     2     2
p-pause      paraphrase      3     4     1     -
p-repeat     paraphrase      1     1     1     1
p-shield     paraphrase      1     1     1     1
p-replay     paraphrase      -     1     1     1
p-walk       paraphrase      -     1     1     1
```

### 7.4 What the numbers mean

**BM25 is precise but incomplete.** It is perfect on identifiers (1.000/1.000) and misses two paraphrases entirely (`p-replay`, `p-walk`), plus ranks `p-memory` and `p-pause` third. Its overall MRR (0.722) is higher than dense's (0.669) because when it hits, it usually hits rank 1. Its hit rate (0.833) is lower because its misses are complete.

**Dense is complete but imprecise on identifiers.** It finds all paraphrases at high rank (1.000/0.875) but misses `429` entirely and ranks `INV-2026-0042` fourth and `HMAC-SHA256` fifth. Its overall hit rate is higher than BM25's because it finds more answers, but its MRR is lower because it ranks exact-token answers poorly. This is the mirror image, and it is exactly why fusion works.

**RRF is the best of both.** It reaches 1.000/1.000 on identifiers and 1.000/0.917 on paraphrases. The overall 1.000/0.958 is not a compromise that loses both; it is a combination that keeps both strengths. The one MRR gap (0.917 vs dense's 0.875 on paraphrases, and 1.000 on identifiers) is small.

**Score fusion loses.** Equal-weight min-max CC gets 0.917/0.875 overall; it misses `p-pause` and drops paraphrase MRR to 0.750. The identifier family is still perfect because both retrievers rank identifiers well enough, but the paraphrase family exposes the normalisation fragility. This is consistent with Elastic's warning: CC needs calibrated weights; uncalibrated equal weights are not automatically better than RRF.

**Routing ties RRF on this fixture, but not for the reason it looks.** The routed policy sends all six identifier queries to BM25 (which is perfect) and all six paraphrases to RRF (which is perfect). The overall numbers are identical to RRF. The win is cost: identifier queries skip the embedding call and the ANN search. It is not evidence that routing is more accurate than fusion. In fact, routing is riskier: a misclassified query gets no second retriever. The lab keeps both so the trade-off is visible.

### 7.5 The three explain examples

**`i-429` — dense fails, BM25 wins, RRF ties.**

```
bm25:  [('rate-limits', 2.3309)]
dense: [('security', 0.3714), ('pagination', 0.3293), ('postgres-errors', 0.2309)]
hybrid:[('rate-limits', 0.0164), ('security', 0.0164), ('pagination', 0.0161)]
```

The correct document is rank 1 on BM25 and absent from dense's top 3. RRF gives `rate-limits` and `security` the same score (each is rank 1 on one list), then breaks the tie by document ID. The fusion restores the answer, but the margin is zero. A production system should log `lists_matched` and treat a one-list win as weaker evidence than a two-list win. It should also consider a small lexical prior (weighted RRF) for identifier-heavy corpora.

**`p-pause` — neither retriever is confident, RRF finds the consensus.**

```
bm25:  [('incident-response', 2.3637), ('pagination', 2.0076), ('rate-limits', 1.8404)]
dense: [('support-onboarding', 0.15), ('api-overview', 0.078), ('postgres-errors', 0.077)]
hybrid:[('rate-limits', 0.0315), ('incident-response', 0.0164), ('support-onboarding', 0.0164)]
```

`rate-limits` is rank 3 on BM25 and (apparently) rank 4 on dense. Neither list puts it first. But it is the only document that appears reasonably high on both, so RRF promotes it to rank 1. This is the consensus effect that makes RRF robust. Score fusion misses it because the normalised scores do not reward the cross-list agreement the same way.

**`p-memory` — fusion can pull a correct answer down.**

```
bm25:  [('pgvector-hnsw', 4.4483), ('data-retention', 3.224), ('pgvector-ivfflat', 1.721)]
dense: [('pgvector-ivfflat', 0.2396), ('pgvector-hnsw', 0.1656), ('pagination', 0.0304)]
hybrid:[('pgvector-hnsw', 0.0325), ('pgvector-ivfflat', 0.0323), ('data-retention', 0.0161)]
```

The correct document `pgvector-ivfflat` is rank 1 on dense but rank 3 on BM25 (the query says "little working storage"; the document says "memory"). RRF ranks it second, behind `pgvector-hnsw`, because BM25's rank 1 gets a strong contribution. Hybrid is not monotonic: adding a retriever can move a correct answer down. The overall MRR still improves because the other queries improve more. The lesson: **measure per query, not only the average**, and consider weights or a reranker when a known family is hurt.

### 7.6 Statistical honesty

Twelve queries is a fixture, not a benchmark. A single rank change moves MRR by up to 0.083. The 1.000 vs 0.917 differences are one query. Do not treat these numbers as provider-model claims or as a universal ranking. Treat them as a **mechanism demonstration**: the family split shows the complementarity, and the per-query examples show the failure modes. Re-run on your own corpus with enough queries to get confidence intervals.

---

## 8. Query routing and weighting

### 8.1 Why route at all

Running both retrievers costs:

- One embedding call (or a cache hit).
- One ANN search over the vector index.
- One BM25 search.
- Fusion and a join/fetch.

For an identifier query, the embedding and ANN work is wasted: BM25 is not just cheaper, it is better. Routing saves latency and compute. For a natural-language query, BM25 alone is weak; RRF is the safe choice.

### 8.2 The policy in the lab

```
identifier       -> bm25
exact_phrase     -> bm25
keyword          -> bm25
natural_language -> hybrid-rrf
```

This is a good **default** for technical documentation. It is not a universal policy:

- A natural-language query containing a digit ("why does 429 happen on retry?") is classified as an identifier and sent to BM25. The user may have wanted semantic context.
- A conceptual query with an uppercase acronym ("Which plan includes SSO?") is classified as an identifier. BM25 may still work because `SSO` is a strong token, but it may miss paraphrase.
- A short keyword query ("memory index") is sent to BM25, but the corpus may call it "working storage". BM25 will miss; hybrid would have a chance.

### 8.3 Safer routing patterns

1. **Default to hybrid; route only high-confidence identifiers.** Use a stricter predicate: the query is *only* an identifier (one token, no natural-language words) or an explicitly quoted phrase. Everything else gets fusion.
2. **Route to both, with weights.** Weighted RRF with a lexical prior (0.7/0.3) for technical corpora is safer than a hard switch. The lab exposes weights for this.
3. **Learn the router.** Train a small classifier on query logs with click/answer labels. Features: digit ratio, acronym presence, query length, whether the query is a known code pattern, historical retriever win rate. Evaluate it as a policy, not as an accuracy number.
4. **Fallback on low confidence.** If the top BM25 score is below a threshold or the margin between top two is small, run the dense retriever as a second opinion and fuse. This is a cascade, not a hard route.
5. **Monitor misroutes.** Log the classifier's decision, the retriever used, and a downstream signal (click, answer accepted, thumbs up/down). A misroute that never gets corrected is invisible.

### 8.4 Weight tuning

Weighted RRF is a prior over the query mix. Tune it on a labelled set:

- Build a query set stratified by family.
- Evaluate weights 1:0, 0.7:0.3, 0.5:0.5, 0.3:0.7, 0:1.
- Report per-family metrics, not only overall.
- Choose weights that maximise the product's objective (e.g., answer accuracy, not MRR alone).
- Re-tune when the query mix changes; monitor the family distribution in production.

A single global weight is a compromise. If the product has distinct surfaces (API reference search vs support chat), use different weights per surface.

---

## 9. Failure modes and mitigations

### 9.1 Lexical failures

| Failure | Symptom | Mitigation |
|---|---|---|
| Analyzer splits codes | `ERR_42P01` becomes `err`, `42`, `p01` | Code-aware tokenizer; normalised `code` column; ngram/btree index |
| Stemming conflates terms | `security` vs `secure` | Tune stemmer; test on domain terms |
| Stopword removal drops negation | `not` disappears | Never remove negation cues; add a negation feature |
| Synonym mismatch | Query says "pause", doc says "back off" | Synonyms in the analyzer; query expansion (Topic 32); dense fusion |
| Keyword stuffing | A spammy doc ranks high | BM25 saturation helps; add quality/authority signals |
| Common term dominates | "the" or "api" matches everything | IDF helps; ensure stopwords are handled |
| Typos | No exact match | Fuzzy matching; spell correction; dense retrieval |
| Language mismatch | Analyzer is English, corpus is not | Language-specific analyzers; multilingual embeddings |
| Phrase not enforced | Words match in different sentences | Use phrase operator (`###` in pg_search, `match_phrase` in Elastic) |

### 9.2 Dense failures

| Failure | Symptom | Mitigation |
|---|---|---|
| Exact code blurred | Wrong error code retrieved | Lexical fusion; code-aware embeddings; exact-match boost |
| Negation ignored | Positive passage retrieved for a negative query | Reranker with negation features; query rewrite; explicit filters |
| Numeric confusion | 15.4 vs 14.2 | Lexical fusion; metadata filters; numeric extraction |
| Rare entity unknown | Generic passage retrieved | Lexical fusion; entity index |
| Chunk truncation | Answer cut off before embedding | Token-aware chunking; enforce model window |
| Model drift | Re-embedding changes rankings | Version the model; re-embed the corpus; A/B test |
| ANN recall loss | True nearest neighbour missing | Raise `ef_search`; compare to exact scan; tune HNSW |
| Filter starvation | Filtered ANN returns too few candidates | Pre-filter both retrievers; iterative scan; over-fetch |
| Multilingual mismatch | Query and docs in different languages | Multilingual model; translate; language-specific indexes |

### 9.3 Fusion failures

| Failure | Symptom | Mitigation |
|---|---|---|
| Shallow candidate window | Cross-list agreement never seen | Candidate depth 20–100; `max(limit*4, 20)`; measure |
| RRF tie | Two docs with identical scores | Deterministic tie-break; log `lists_matched`; add a prior |
| Score normalisation drift | Changing `LIMIT` changes rankings | Prefer RRF; calibrate CC; freeze candidate depth |
| Bad weights | One retriever dominates | Tune on labelled data; per-family weights; monitor |
| List length imbalance | One retriever returns 5, the other 100 | Use the same candidate depth; pad/flag short lists |
| Duplicate content | Same passage from multiple chunks | Deduplicate by parent/document; MMR |
| Missing document penalty | A doc absent from one list is penalised | Use RRF; consider a neutral prior for missing lists |
| `k` mis-set | Top rank dominates or flattens | Sweep `k` (10, 30, 60, 100); evaluate |

### 9.4 Operational failures

| Failure | Symptom | Mitigation |
|---|---|---|
| Index out of sync | New docs not retrievable | Transactional writes; outbox; embedding status; monitor lag |
| Mixed embedding versions | Inconsistent similarity | Version column; backfill; separate index |
| HNSW build memory | Build fails or spills | `maintenance_work_mem`; build offline; measure |
| Reindex downtime | Search unavailable | Blue/green index; `CREATE INDEX CONCURRENTLY` where possible |
| Query planner ignores index | Slow query | `EXPLAIN ANALYZE`; statistics; index hints rarely |
| Tenant filter leak | Cross-tenant results | RLS or mandatory tenant predicate in both CTEs; test |
| Cost blow-up | Embedding/ANN cost per query | Route identifiers; cache embeddings; batch |

### 9.5 Evaluation failures

- **Overall average hides family regressions.** Always stratify by query type.
- **Hit@5 saturates.** Add MRR/NDCG and per-query inspection.
- **Judging with the wrong retriever.** Evaluate the deployed fusion, not BM25 alone.
- **No held-out set.** Tune weights on a development set; report on a test set.
- **No confidence intervals.** With 12 queries, differences are noisy.
- **No end-to-end check.** Retrieval metrics are a proxy; measure whether the generated answer is correct and cited.

---

## 10. When the choice flips

### 10.1 Pure BM25 is enough

- The corpus is small and highly lexical (API reference, legal clauses, logs).
- Queries are predominantly identifiers, codes, names, or exact phrases.
- Latency/compute budget cannot afford embeddings or ANN.
- You need deterministic, explainable ranking.
- You have no labelled data and no way to evaluate dense retrieval.

### 10.2 Pure dense is enough

- Queries are natural language and paraphrastic.
- The corpus has no exact identifiers that matter.
- You have a strong domain embedding model and a clean chunking pipeline.
- You can afford the embedding and ANN cost.
- You have measured that lexical retrieval adds nothing on your query mix.

### 10.3 Hybrid is the default

- Both identifier and natural-language queries occur.
- You cannot predict the mix at query time.
- You want robustness against the two complementary failure modes.
- You can afford two retrievals and a fusion step.

### 10.4 RRF vs CC

| Condition | Choose |
|---|---|
| No labelled data; no calibration | RRF |
| Score distributions are unstable or unknown | RRF |
| Candidate depth changes frequently | RRF |
| You have labelled queries and stable scores | CC (calibrated) |
| You need to boost one retriever per surface | Weighted RRF or CC |
| You need to add non-search signals (recency, popularity) | RRF over extra rankings (ParadeDB's pattern) |

### 10.5 Postgres vs Elastic

| Condition | Choose |
|---|---|
| One system, transactional consistency, small/medium corpus | Postgres |
| Rich analyzers, aggregations, distributed scale | Elastic |
| Team already runs Postgres and wants minimal ops | Postgres |
| Team already runs Elastic and needs hybrid | Elastic |
| RRF license cost is unacceptable | Postgres or Elastic CC |
| 100M+ vectors with strict latency | Dedicated vector DB or Elastic |

### 10.6 Add another stage

- **Fusion recall is high but ordering is poor** → add a reranker (Topic 31). The lab's RRF gets the answer into the top 5; a cross-encoder can move it to rank 1.
- **Vocabulary mismatch remains after fusion** → add query expansion / HyDE (Topic 32).
- **Results are semantically right but out of scope** → add metadata filters (Topic 33).
- **Answers are uncited or unsupported** → add citation/grounding checks (Topic 34).

---

## 11. Production checklist

### 11.1 Index

- [ ] Choose the lexical engine: `pg_search` (BM25) or native `tsvector` (fallback).
- [ ] Choose the vector index: HNSW (default) or IVFFlat; tune `m`, `ef_construction`, `ef_search`.
- [ ] Keep embedding dimension and model version consistent.
- [ ] Build a code-aware analyzer or a separate exact-match index for identifiers.
- [ ] Store `tenant_id`, `source`, `created_at`, `visibility`, and other filter fields.
- [ ] Measure index size and build time with realistic data.

### 11.2 Query path

- [ ] Embed the query once; cache where possible.
- [ ] Run BM25 and ANN in parallel.
- [ ] Pull the same candidate depth from each (20–100).
- [ ] Fuse with RRF (default) or calibrated CC.
- [ ] Apply filters inside both retrievers, before the limit.
- [ ] Join/fetch documents, deduplicate, and return provenance.
- [ ] Set a timeout and a fallback (BM25-only if the vector path fails).

### 11.3 Quality

- [ ] Build a stratified query set: identifier, exact phrase, keyword, natural language, negation, multi-hop.
- [ ] Report hit@k, MRR/NDCG, and per-family metrics.
- [ ] Inspect per-query ranks, not only averages.
- [ ] Compare BM25, dense, RRF, CC, and routed.
- [ ] Sweep candidate depth and RRF `k`.
- [ ] Test with the embedding model and analyzer you will deploy.
- [ ] Run an end-to-end answer/citation evaluation.

### 11.4 Operations

- [ ] Monitor index lag, embedding backlog, and query latency (p50/p95/p99).
- [ ] Log query type, retriever contribution, fusion score, and top result provenance.
- [ ] Alert on a rising share of identifier queries with a stale lexical weight.
- [ ] Re-tune weights when the query mix changes.
- [ ] Re-embed and reindex on model/chunker changes.
- [ ] Load-test the fusion query under concurrent traffic.
- [ ] Have a rollback plan for index migrations.

---

## 12. Syllabus mapping

| Syllabus checkbox | Where this note covers it |
|---|---|
| BM25 refresher (TF-IDF lineage, no deep math) | §2 (formula, components, analyzer) |
| Pure-vector blind spots: names, codes, acronyms, exact phrases | §3 (taxonomy plus lab evidence) |
| Reciprocal rank fusion / score fusion | §4 (RRF, weighted RRF, CC, Elastic framing) |
| Sparse + dense in a Postgres-era stack | §5 (pg_search + pgvector SQL, native fallback, Elastic, ops) |

---

## 13. Sources and what was taken from each

### ParadeDB — Hybrid Search in PostgreSQL: The Missing Manual

Used for:

- The argument that native `ts_rank` lacks global corpus statistics, while BM25 uses term frequency, inverse document frequency, and document-length normalisation.
- `pg_search` setup: `CREATE EXTENSION pg_search`, `USING paradedb`, `pdb.simple('stemmer=english')`, `key_field = id`, `pdb.score(id)`, `|||` disjunction, `&&&` conjunction, `###` phrase, `::boost(2)`.
- `pgvector` setup: `vector(1536)`, HNSW `vector_cosine_ops`, `m=16`, `ef_construction=64`, `<=>` cosine distance.
- The RRF formula `Σ 1/(k + rank)`, `k` typically 60, and the SQL CTE implementation with `ROW_NUMBER`, `LIMIT 20`, `UNION ALL`, `SUM`, and a join back to documents.
- The candidate-window advice: fuse the top candidates, not entire result sets.
- Weighted RRF (70/30) for technical documentation.
- Extending RRF to non-search signals (popularity, recency) as additional rankings.
- The warning that vector search blurs exact product codes and versions.

### Elastic — Hybrid search in Elasticsearch

Used for:

- Convex Combination (linear combination) and RRF as the two common fusion methods.
- CC's formula and the role of weights α and β; weights below 1 deboost, above 1 boost.
- RRF's rank-based formula and the `k` constant.
- The pros/cons table: CC needs calibration but can be more effective; RRF needs no calibration but `k` is not trivial to tune and ranking can be affected by result-set size.
- The `retriever` API (8.14, GA 8.16), `rrf` retriever, `rank_constant` (60), `rank_window_size` (defaults to `size`).
- The `query` + `knn` hybrid shape and the `standard` + `knn` retrievers.
- RRF's commercial license requirement.
- The history: brute-force kNN in 7.0 (2019), ANN in 8.0 (2022), hybrid in 8.4 (2022).
- Hybrid support for dense and sparse vectors.

### The implementation

`implementation/hybrid_search.py` is the primary source for the BM25 implementation, the dense stand-in, RRF, min-max CC, routing, and the measured numbers in §2, §6, §7, and §8. `implementation/postgres_hybrid.sql` is the production SQL reference. `implementation/test_hybrid_search.py` contains 29 tests covering BM25 maths, tokenisation, fusion, normalisation, routing, and the measured family claims.

---

## 14. One-paragraph summary

Hybrid search exists because lexical and dense retrieval fail in complementary ways. BM25 is exact, explainable, and cheap, and it owns identifiers, codes, versions, acronyms, exact phrases, rare jargon, and short keyword queries. Dense retrieval owns paraphrase, synonymy, conceptual questions, and vocabulary mismatch, but it blurs the exact tokens that lexical retrieval protects. RRF fuses the two by rank, so it needs no score calibration and rewards cross-retriever consensus; convex combination can beat it when weights are calibrated, but uncalibrated CC is fragile because min-max normalisation depends on the candidate window. In a Postgres-era stack, `pg_search` + `pgvector` + an RRF CTE gives one system, transactional consistency, and no sync pipeline; Elastic gives richer analyzers, aggregations, and distributed scale at the cost of a separate system and a commercial license for RRF. The lab's 16-document fixture shows the mechanism cleanly: BM25 0.833/0.722, dense 0.917/0.669, RRF 1.000/0.958, CC 0.917/0.875, routed 1.000/0.958. The routed tie is a cost win, not evidence that routing beats fusion. Default to hybrid; route only high-confidence identifiers; tune candidate depth, `k`, and weights on a stratified query set; and remember that fusion is not monotonic — it can move a correct answer down (the `p-memory` case), so inspect per-query ranks as well as averages.
