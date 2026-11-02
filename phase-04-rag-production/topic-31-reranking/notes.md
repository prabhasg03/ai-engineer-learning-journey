# Topic 31 — Reranking

**Phase:** 4 (RAG that survives production) · **Before:** Topic 30
**Sources:** [Cohere — Rerank overview](https://docs.cohere.com/docs/rerank-overview) · [Mixedbread — mxbai-rerank-v2](https://www.mixedbread.com/blog/mxbai-rerank-v2)
**Implementation:** [`implementation/rerank_lab.py`](implementation/rerank_lab.py) · **Tests:** [`implementation/test_rerank_lab.py`](implementation/test_rerank_lab.py) · **Recorded run:** [`implementation/rerank_lab_cmd_output.txt`](implementation/rerank_lab_cmd_output.txt)

**Done when:** a retrieve-wide-rerank-narrow funnel is running and you can do its latency math.

**Short answer:** use a **bi-encoder to retrieve 8–20 candidates, then a cross-encoder to reorder the top 5**. On the lab's 21-document, 14-query fixture, the bi-encoder alone gets NDCG@5 = 0.833, MRR = 0.893, hit@5 = 0.929, candidate recall = 0.929. A funnel with `k = 12` gets 0.935 / 1.000 / 1.000 / 1.000. Full reranking of all 21 documents gets 0.954; the oracle gets 1.000. The gain is concentrated in the two queries the bi-encoder cannot represent: a negation query and an exact error code. Candidate recall saturates at `k = 8`, so 8 is the smallest defensible candidate depth on this fixture; 12 buys headroom for 0.8 ms. The self-hosted latency model is `8.5 ms retrieval + 4.0 ms fixed rerank + 0.18 ms × candidates`: 14.7 ms at 12 candidates, 21.5 ms at 50, 30.5 ms at 100. A hosted rerank at 12 candidates is 99.7 ms, 85 ms of which is network/queue. Hosted and self-hosted break even at about **737,000 queries/month** under the lab's illustrative prices; below that, hosted is cheaper, above it, self-hosted wins on unit cost but you own the GPU and the operations.

---

## 1. The two-stage retrieval problem

A single-stage retriever has to be both **cheap** and **precise**. Those goals pull in opposite directions:

- To search millions of documents in milliseconds, you need a representation that can be precomputed and indexed. That forces the query and document to be encoded **independently** into one vector each. This is a **bi-encoder**.
- To decide whether a specific document actually answers a specific query, you need to read the query and the document **together**, token by token. That is a **cross-encoder**, and it cannot precompute a document vector because its score depends on the query.

The standard resolution is a funnel:

```
query
  │
  ▼
┌─────────────────────────────┐
│ First stage: bi-encoder     │  retrieve k candidates (wide)
│ + ANN index                 │  cheap, high recall, imperfect order
└──────────────┬──────────────┘
               ▼
┌─────────────────────────────┐
│ Second stage: cross-encoder │  rerank k candidates (narrow)
│ joint query-document scoring│  expensive, high precision
└──────────────┬──────────────┘
               ▼
        top n to the generator (narrow)
```

Two rules follow:

1. **The reranker cannot recover a document the first stage did not retrieve.** Candidate recall is a hard ceiling. If the answer is not in the candidate set, no amount of cross-encoder quality helps.
2. **The reranker is only worth its latency if ordering, not recall, is the bottleneck.** If the first stage already puts the answer first, reranking adds cost for no gain. If the first stage retrieves the answer at rank 7, reranking can move it to rank 1.

The lab measures both rules directly.

---

## 2. Bi-encoder vs cross-encoder mechanics

### 2.1 Bi-encoder: encode separately, compare vectors

A bi-encoder has two encoders (often the same weights):

```
q_vec = encode_query(q)
d_vec = encode_document(d)
score(q, d) = cosine(q_vec, d_vec)      # or dot product
```

Because `d_vec` does not depend on `q`, you can precompute every document vector at ingest and build an ANN index (HNSW, IVF, etc.). At query time:

1. Encode the query once: `O(query length)`.
2. Search the ANN index: sublinear in corpus size, with a recall/latency trade-off.
3. Return the top `k`.

This is why bi-encoders scale. It is also why they are limited:

- **No token-level interaction.** The query's "not" and the document's "includes" never meet inside the model. The query vector is a summary; the document vector is a summary; the comparison is a geometric similarity between summaries.
- **Word order is mostly lost.** "Dog bites man" and "man bites dog" can have nearly identical vectors.
- **Exact tokens are blurred.** `ERR_42P01` and `ERR_42P02` may land in the same neighbourhood because they are both "database errors". The lab's `BiEncoder` deliberately collapses identifier tokens into one anonymous feature to model this.
- **Negation is hard.** The vector for "plans that include SSO" and "plans that do not include SSO" can be very close, because the topic dominates the polarity.
- **Proximity is not represented.** A document that mentions all query terms in different paragraphs looks similar to one that mentions them in one sentence.

Bi-encoders are still excellent at **recall**: they retrieve semantically related documents even when the wording differs. That is exactly what the first stage needs.

### 2.2 Cross-encoder: read the pair together

A cross-encoder concatenates the query and document into one input:

```
[CLS] query [SEP] document [SEP]
```

and runs a transformer over the pair. Attention can look from every query token to every document token and back. The output is a single relevance score (or a small set of logits):

```
score(q, d) = f_theta(q, d)
```

Because the score depends on the **pair**, you cannot precompute a document representation. For `k` candidates, you need `k` forward passes per query. That is the cost, and it is also the quality:

- **Interactions are explicit.** The model can learn that "not" near "include" flips the answer, that `ERR_42P01` must match exactly, that query terms close together in the document are stronger evidence, and that the title matching the entity is a good sign.
- **Word order and phrase structure matter.** The pair is read as a sequence, not a bag.
- **Negation scope can be modeled.** The lab's hand-written `_negation_signal` is a crude version: it looks at the window around a negated term and checks whether the document denies or affirms it. A trained cross-encoder learns this with attention.
- **Exact matches can be rewarded.** The lab's `exact` feature gives a large weight to matching code tokens and a penalty to missing them. A trained model learns a similar sensitivity.

The cost:

- **Linear in the number of candidates.** 12 candidates = 12 forward passes; 100 = 100. Batching amortises the fixed overhead but not the per-pair compute.
- **No index.** You cannot build an ANN index over cross-encoder scores, because every score is query-specific.
- **Higher latency and cost per query.** This is why it is a second stage, not a first stage.

### 2.3 Why cross-encoders score better

The difference is not "a bigger model". It is **information access**:

| Signal | Bi-encoder | Cross-encoder |
|---|---|---|
| Semantic topic | Strong | Strong |
| Synonymy / paraphrase | Strong | Strong |
| Exact token / code | Weak (blurred) | Strong (can compare tokens) |
| Negation / polarity | Weak | Strong (scope can be learned) |
| Word order / phrase | Weak | Strong |
| Proximity of query terms | Weak | Strong |
| Entity/name match | Medium | Strong |
| Precomputation | Yes | No |
| Query-time cost | O(1) encode + ANN | O(k) forward passes |

The lab's per-query results show exactly this pattern. The bi-encoder's two failures are `neg-sso` (rank 2) and `code-42p01` (not returned). The funnel fixes both: `neg-sso` moves to rank 1, `code-42p01` moves from a miss to rank 1. Every other query was already rank 1, so reranking has nothing to fix. That is the honest version of "cross-encoders are better": they are better **on the interactions the bi-encoder cannot represent**, not on every query.

### 2.4 The trade-off in one sentence

> The bi-encoder is a **recall machine** that compresses meaning into a vector you can index; the cross-encoder is a **precision machine** that reads the pair and cannot be indexed. The funnel lets each do the job it is good at.

---

## 3. The top-k funnel and its metrics

### 3.1 Definitions

- **`first_stage_k` (candidate depth):** how many documents the bi-encoder retrieves for the reranker. Larger `k` = higher candidate recall, more rerank cost.
- **`final_k`:** how many documents the reranker returns to the generator. Usually 3–10.
- **Candidate recall:** the fraction of queries whose answer document (grade ≥ 2) is present in the candidate set. This is the ceiling on the funnel's hit rate.
- **Hit@final_k:** the fraction of queries whose answer is in the final top `final_k`.
- **MRR:** mean of `1 / rank` of the first answer document; 0 if absent.
- **NDCG@final_k:** graded ranking quality, accounting for the position of the answer and the supporting documents.

### 3.2 NDCG, precisely

The lab uses graded relevance:

- **2** = the answer document.
- **1** = a supporting document (related, useful context, but not the answer).
- **0** = irrelevant.

Discounted Cumulative Gain:

```
DCG@k = Σ_{i=1..k} (2^rel_i - 1) / log2(i + 1)
```

Ideal DCG sorts all relevance grades descending:

```
IDCG@k = DCG of the ideal ranking
NDCG@k = DCG@k / IDCG@k
```

Why graded relevance matters: hit@5 and MRR only care about the first grade-2 document. NDCG also rewards putting the best supporting document at rank 2 rather than rank 5. That is why the funnel's NDCG (0.935) is below 1.000 even though its hit@5 and MRR are perfect: some queries have a grade-1 supporting document that the reranker does not place optimally. Full reranking improves NDCG to 0.954 by seeing more candidates and choosing a better supporting document. The oracle is 1.000 by construction.

### 3.3 Candidate recall is the ceiling

If candidate recall is 0.929, the funnel's hit rate cannot exceed 0.929. The reranker can reorder what it sees; it cannot invent a document. This is why the decision rule checks candidate recall **first**:

```python
if candidate_recall < 1.0:
    verdict = "fix first-stage recall first"
elif gain < minimum_gain:
    verdict = "gain too small to justify the cost"
elif added_latency_ms > latency_budget_ms:
    verdict = "over latency budget; shrink candidate_k or use a smaller model"
else:
    verdict = "rerank"
```

The order is deliberate. A reranker on a broken first stage is money spent on the wrong problem.

### 3.4 Choosing `final_k`

`final_k` is a generator-context decision, not a retrieval decision:

- Too small: the generator misses supporting context; the answer may be present but the explanation incomplete.
- Too large: context tokens are spent on marginal documents; the generator may be distracted; cost rises.
- Typical: 3–8 for a focused RAG answer; 10–20 for synthesis or multi-document comparison.

The lab uses `final_k = 5`, which is a reasonable default for a single-answer question. The evaluation reports NDCG@5, MRR, and hit@5 at that depth.

---

## 4. The lab implementation

### 4.1 Corpus and graded queries

`SAMPLE_CHUNKS`: 21 chunks covering plans, SSO, PostgreSQL/MySQL errors, audit logs, webhooks, rate limits, pgvector indexes, certificate rotation, encryption, deploys, idempotency, sandbox, SLA, backups, pagination, S3 export, and regions.

`SAMPLE_QUERIES`: 14 queries with graded relevance maps. Examples:

```python
Query("neg-sso", "Which plan does not include SSO?",
      {"plan-basic": 2, "sso-setup": 1, "plan-pro": 0}, "negation")
Query("code-42p01", "ERR_42P01",
      {"pg-error": 2, "mysql-error": 0}, "identifier")
Query("ivfflat-memory", "Which vector index uses less memory, HNSW or IVFFlat?",
      {"ivfflat": 2, "hnsw": 1}, "comparison")
Query("duplicate-charge", "How do I prevent a duplicate charge when retrying a payment?",
      {"idempotency": 2, "rate-limit": 1}, "procedure")
```

The query mix is deliberately adversarial for a bi-encoder: negation, exact code, comparison, procedure, yes/no, lookup. The graded relevance lets NDCG distinguish "answer" from "supporting".

### 4.2 Bi-encoder

```python
class BiEncoder:
    def encode(self, text):
        features = self._features(text)
        vector = [0.0] * self.dimensions
        for feature in features:
            index = stable_hash(feature) % self.dimensions
            sign = +1 or -1 from stable_hash(feature + "#sign")
            vector[index] += sign
        return normalise(vector)
```

`_features` maps known terms to concept dimensions, keeps ordinary words as hashed features, and **collapses opaque identifiers to one anonymous feature**:

```python
elif _CODE_RE.search(term):
    features.append("c:<identifier>")
```

That is the documented blind spot. It is why `ERR_42P01` is hard for the first stage: the exact digits are gone. A real embedding model has a softer version of the same problem.

`BiEncoderIndex.search` encodes the query, scores every chunk with cosine, sorts by score then chunk ID, and returns the top `limit` with `score > 0.0`. The positivity filter is why the mean candidate count can be lower than `k`: chunks with zero or negative cosine are dropped rather than returned as weak candidates.

### 4.3 Cross-encoder

The lab's `CrossEncoder` is a hand-written joint scorer with inspectable features. It is not a neural network, but it has the right shape: it reads the query and the document together and computes interaction features.

```python
DEFAULT_WEIGHTS = {
    "coverage": 2.2,
    "phrase": 1.6,
    "proximity": 1.1,
    "exact": 2.8,
    "negation": 1.8,
    "title": 0.9,
    "density": 0.2,
}
```

The features:

| Feature | What it measures | Why it needs the pair |
|---|---|---|
| `coverage` | IDF-weighted fraction of query terms present in the document | A rare query term matching is stronger than a common one |
| `phrase` | Longest contiguous run of query terms in the document, normalised | Word order and exact phrase |
| `proximity` | Tightest document window covering all query terms, penalised by slack | Query terms close together are stronger evidence |
| `exact` | Match/mismatch of code-like tokens, with a penalty for missing codes | `ERR_42P01` must match exactly |
| `negation` | Whether the document denies or affirms the negated property | Polarity scope |
| `title` | Fraction of query terms in the title | Titles are strong priors |
| `density` | Coverage normalised by document length | Prevents long documents from winning by length |

The score is a weighted sum, squashed with a sigmoid:

```python
raw = sum(weight * feature for feature, weight in weights.items())
score = 1 / (1 + exp(-(raw - midpoint)))   # midpoint = 2.6
```

The sigmoid makes the output look like a hosted relevance score in `(0, 1)`. It does not change the ranking (sigmoid is monotonic), but it makes thresholds and calibration discussions concrete. The `midpoint` shifts the 0.5 point; it is a presentation/calibration choice, not a ranking choice.

`_longest_run` is a simple nested loop over query and document tokens. `_tightest_window` finds the shortest document span that contains every distinct query term. `_negated_terms` collects the content terms within four tokens after a negation cue, skipping stopwords, negation cues, and negated verbs. `_negation_signal` then looks at a ±3/+6 token window around each occurrence and returns `+1` if the document denies the property, `-1` if it affirms it, averaged over the negated terms. It is crude, but it captures the shape: **the feature only exists because the pair is read together**.

The `weights` argument allows ablation: set `exact` or `negation` to zero and watch the metric move. That is the lab's way of showing which interactions carry the gain.

### 4.4 The funnel

```python
def retrieve_then_rerank(index, reranker, query, first_stage_k=12, final_k=5):
    candidates = index.search(query, first_stage_k)
    by_id = {chunk.chunk_id: chunk for chunk in index.chunks}
    chunks = [by_id[hit.doc_id] for hit in candidates]
    return reranker.rerank(query, chunks, final_k)
```

The reranker sorts by score descending, tie-breaks by chunk ID, and returns the top `final_k` with `method="cross-encoder"`. The tie-break matters: deterministic ordering is required for reproducible evaluation and for debugging.

### 4.5 Evaluation modes

| Mode | What it does | Purpose |
|---|---|---|
| `evaluate_bi_encoder` | Bi-encoder top `final_k` only | Baseline |
| `evaluate_funnel` | Bi-encoder top `first_stage_k`, rerank, keep `final_k` | Deployable strategy |
| `evaluate_full_rerank` | Rerank **every** document, keep `final_k` | Quality ceiling of the reranker without first-stage pruning |
| `evaluate_oracle` | Sort by gold relevance | Unreachable upper bound |

The gap between funnel and full rerank is the **cost of first-stage pruning**: documents the bi-encoder did not retrieve never reach the reranker. The gap between full rerank and oracle is the **reranker's own ranking error**. These two gaps tell you where to invest: improve recall (chunking, hybrid, query rewriting) or improve the reranker (better model, more features).

---

## 5. Measured results

Recorded in `rerank_lab_cmd_output.txt`:

### 5.1 Quality

| Mode | NDCG@5 | MRR | hit@5 | Candidate recall |
|---|---|---|---|---|
| Bi-encoder only | 0.833 | 0.893 | 0.929 | 0.929 |
| Funnel k=12 | 0.935 | 1.000 | 1.000 | 1.000 |
| Full rerank | 0.954 | 1.000 | 1.000 | 1.000 |
| Oracle | 1.000 | 1.000 | 1.000 | 1.000 |

### 5.2 Per-query answer rank

```
query                bi-encoder  funnel   delta
neg-sso                       2       1      +1
code-42p01                    -       1       -
audit-retention               1       1      +0
webhook-retry                 1       1      +0
ivfflat-memory                1       1      +0
cert-rotation                 1       1      +0
inflight-deploy               1       1      +0
duplicate-charge              1       1      +0
sandbox-isolation             1       1      +0
enterprise-sla                1       1      +0
backup-days                   1       1      +0
page-size                     1       1      +0
export-s3                     1       1      +0
eu-region                     1       1      +0
```

### 5.3 Candidate sweep

```
  k  recall  NDCG@5  mean cand  latency ms
  1   0.857   0.708        1.0        12.7
  3   0.929   0.854        3.0        13.0
  5   0.929   0.864        4.7        13.4
  8   1.000   0.935        6.6        13.9
 12   1.000   0.935        7.6        14.7
 21   1.000   0.935        7.6        16.3
```

### 5.4 What the numbers mean

**The gain is concentrated, not uniform.** Twelve of fourteen queries were already rank 1. The entire MRR/hit gain comes from two queries:

- `neg-sso`: bi-encoder rank 2 → funnel rank 1. The query is "Which plan does **not** include SSO?"; the bi-encoder retrieves `plan-pro` (which includes SSO) ahead of `plan-basic` (which does not). The cross-encoder's negation feature flips the order.
- `code-42p01`: bi-encoder miss → funnel rank 1. The query is `ERR_42P01`; the bi-encoder collapses the identifier to an anonymous feature, so it cannot distinguish the PostgreSQL error chunk from the MySQL error chunk. The cross-encoder's exact feature matches the code.

This is the strongest evidence for the bi-encoder/cross-encoder distinction. The reranker is not "generally smarter"; it is better at **exact matching and negation**, the two interactions the bi-encoder cannot represent.

**NDCG improves more than MRR suggests.** MRR goes from 0.893 to 1.000 because two queries move to rank 1. NDCG goes from 0.833 to 0.935 because the reranker also reorders the grade-1 supporting documents. The remaining gap to 1.000 is supporting-document ordering, not answer retrieval.

**Full rerank beats the funnel by 0.019 NDCG.** The funnel already has candidate recall 1.0, so the answer is always in the candidate set. The gap is supporting documents: full rerank sees all 21 chunks and can choose a better grade-1 document for rank 2, while the funnel only sees the bi-encoder's candidates. This is a useful distinction: **candidate recall being 1.0 does not mean the candidate set is ideal for NDCG**, because NDCG cares about supporting documents too.

**The oracle is 0.019 above full rerank.** That is the reranker's own residual error. A better model (or better features) can close it; a better first stage cannot, because full rerank already sees everything.

**Candidate recall saturates at k = 8.** k=3 and k=5 both have 0.929 recall; k=8 is the first perfect recall. NDCG also saturates at 0.935 from k=8 onward. k=12 and k=21 add no quality on this fixture; they add 0.8 ms and 2.4 ms respectively. The demo uses k=12 as a conservative default (headroom for queries outside the fixture), not because 12 is measurably better than 8. **Choose the smallest k at the recall plateau, then add a small headroom for tail queries.** That is the latency-math lesson in one sentence.

**Mean candidates are lower than k because of the positivity filter.** At k=12, the mean is 7.6, not 12: the bi-encoder drops chunks with cosine ≤ 0. The latency model still charges for 12, which is conservative. In a real ANN index, you would typically get exactly k results (unless the index has fewer), so the mean would be closer to k.

---

## 6. Latency math

### 6.1 The additive model

The lab's `LatencyModel` is deliberately simple:

```python
query_encode_ms = 1.5
ann_search_ms = 6.0
fetch_ms = 1.0
rerank_fixed_ms = 4.0
rerank_ms_per_candidate = 0.18
network_ms = 0.0
```

```
bi_encoder_ms = query_encode + ann_search + fetch + network
funnel_ms(k)  = bi_encoder_ms + rerank_fixed + k * rerank_ms_per_candidate
```

Measured:

| Stage | Time |
|---|---|
| Bi-encoder only | **8.5 ms** |
| Rerank 5 | **13.4 ms** (+4.9) |
| Rerank 12 | **14.7 ms** (+6.2) |
| Rerank 25 | **17.0 ms** (+8.5) |
| Rerank 50 | **21.5 ms** (+13.0) |
| Rerank 100 | **30.5 ms** (+22.0) |
| Hosted rerank 12 | **99.7 ms** (85 ms network/queue) |

### 6.2 Reading the model

- **The fixed rerank cost (4.0 ms) dominates at small k.** At k=5, the per-candidate term is only 0.9 ms; the fixed overhead is 4.0 ms. At k=12, per-candidate is 2.16 ms; fixed is still 4.0 ms. If your reranker has a high fixed cost (model load, tokenization, batch setup), small k is inefficient per candidate.
- **The per-candidate term is linear by assumption.** Real systems batch candidates, so the marginal cost per candidate is sublinear until the batch is full, then jumps. The 0.18 ms/pair is an amortised estimate, not a constant. Measure your batch size and hardware.
- **The hosted 85 ms is network and queue, not compute.** The same 12-candidate rerank is 14.7 ms self-hosted and 99.7 ms hosted. If your latency budget is 50 ms, hosted is out unless you are in the same region and the provider is fast. If your budget is 200 ms, hosted is fine.
- **The reranker is a large share of total latency at small k.** At k=12, 6.2 ms of 14.7 ms (42%) is reranking. If the generator takes 800 ms, the reranker is noise; if the retrieval budget is 20 ms, it is the main cost.
- **Tail latency matters more than the mean.** p95 includes queueing, cold starts, GC, batch contention, and long documents. The mean 14.7 ms can be a p95 of 30–50 ms under load. Budget for the tail, not the mean.
- **Token length drives cross-encoder cost.** The model's input is `query + document`. A 2,000-token document costs more than a 200-token one. The lab's 0.18 ms/pair assumes short chunks; long chunks can be several times slower. Truncate or chunk to the model's window.

### 6.3 The latency formula in general

For a self-hosted cross-encoder with batch size `B`:

```
T_rerank(k) ≈ ceil(k / B) * (T_batch_fixed + B * T_per_pair)
T_total(k)  = T_retrieval + T_rerank(k) + T_postprocess
```

If `k <= B`, the batch is not full, so the marginal cost per candidate is high. If `k >> B`, the batch count dominates. The optimal `k` is the smallest value that saturates candidate recall, not the largest value you can afford. Beyond the recall plateau, you are paying latency for no quality.

### 6.4 The budget check

The demo's decision:

```
ndcg_gain: 0.1023
candidate_recall: 1.0
added_latency_ms: 6.16
within_budget: True
monthly_cost_usd: 20.0
verdict: rerank
```

The budget is 100 ms; the added latency is 6.16 ms; the gain is 0.1023 NDCG; candidate recall is 1.0. The verdict is "rerank". If the budget were 5 ms, the verdict would be "over latency budget; shrink candidate_k or use a smaller model". If candidate recall were 0.9, the verdict would be "fix first-stage recall first", regardless of the gain.

### 6.5 The 100 ms budget in context

| Budget | What fits |
|---|---|
| 10 ms | Bi-encoder only; no cross-encoder |
| 20 ms | Self-hosted small reranker, k=8–12, short chunks |
| 50 ms | Self-hosted base reranker, k=20–50, or hosted in-region |
| 100 ms | Self-hosted large reranker, k=50–100, or hosted with network |
| 200–500 ms | Hosted large reranker, multi-stage, or agentic retrieval |

These are illustrative. Measure your own stack: model, batch size, GPU, chunk length, concurrency, and network.

---

## 7. Hosted vs self-hosted rerankers

### 7.1 Cohere Rerank

The linked docs describe the API shape:

```python
results = co.rerank(
    model="rerank-v5.0-pro",
    query=query,
    documents=docs,
    top_n=5,
)
```

Response:

```python
V2RerankResponse(
    id="...",
    results=[
        V2RerankResponseResultsItem(index=3, relevance_score=0.943264),
        V2RerankResponseResultsItem(index=2, relevance_score=0.62209207),
        ...
    ],
    meta=ApiMeta(billed_units=ApiMetaBilledUnits(search_units=1.0), ...),
)
```

Key points:

- **Input:** a query and a list of documents. Documents can be strings or structured data (the docs show YAML strings for structured records).
- **Output:** `results` with `index` (0-based) and `relevance_score`; sorted by relevance.
- **`top_n`:** return only the top N. The lab's `cohere_rerank_request` includes it when set.
- **Multilingual:** the docs state the models are trained for 100+ languages; Rerank 5 has `pro` and `fast` variants, with older 4.0, 3.5, and 3.0 families.
- **Billing:** `search_units` in the response metadata. The exact price depends on the model and contract; use your invoice, not a blog post.
- **Model string:** `rerank-v5.0-pro` is what the current docs show. Pin the model you evaluated; do not rely on "latest" changing under you.

The lab's adapter builds the request and parses the response without a network call:

```python
def cohere_rerank_request(query, documents, model="rerank-v5.0-pro", top_n=None):
    payload = {"model": model, "query": query, "documents": list(documents)}
    if top_n is not None:
        payload["top_n"] = top_n
    return payload

def parse_cohere_rerank_response(response):
    rows = [(int(item["index"]), float(item["relevance_score"]))
            for item in response.get("results", [])]
    return sorted(rows, key=lambda row: (-row[1], row[0]))
```

This separation matters: payload construction and response parsing are pure and testable; the transport (HTTP client, auth, retries, timeout) is injected. You can test the contract with a fake and swap in the real client in production.

### 7.2 Mixedbread mxbai-rerank-v2

The linked announcement describes a second-generation reranking family:

- **Two sizes:** `mxbai-rerank-base-v2` (0.5B parameters) for balance, `mxbai-rerank-large-v2` (1.5B) for maximum accuracy.
- **Architecture:** cross-encoder, RL-optimized Qwen-2.5. Not a bi-encoder; it reads the pair.
- **License:** Apache 2.0, so self-hosting is legally straightforward.
- **Languages:** 100+.
- **Context:** up to 8K tokens (32K-compatible), versus 512 tokens for v1.
- **Quality:** BEIR average NDCG@10 57.49 for large, 55.57 for base, versus 55.39 for Cohere Rerank 3.5 and 55.38 for BAAI/bge-reranker-v2-gemma (2.5B). These are the vendor's benchmark numbers; treat them as directional, not as a guarantee for your corpus.
- **Latency:** on NFCorpus with an A100 (80GB), average latency per query: xsmall-v1 0.32 s, base-v2 0.67 s, base-v1 0.76 s, large-v2 0.89 s, large-v1 2.24 s, bge-reranker-v2-m3 3.05 s, bge-reranker-v2-gemma 7.20 s. The 0.67 s is for the full NFCorpus candidate set (thousands of documents), **not** for 12 candidates. Do not copy it into your latency model; use it only as a relative speed signal.
- **Training:** a three-step RL process: GRPO (output 1/0 for relevance, format consistency), contrastive learning (fine-grained query-document relationships), preference learning (rank the most relevant highest).
- **Use cases:** text, JSON, code, MCP/tool retrieval, multilingual search.

The lab's adapter:

```python
def mixedbread_rerank_request(query, documents, model="mixedbread-ai/mxbai-rerank-base-v2", top_n=None):
    return {"model": model, "query": query, "input": list(documents)}
```

Note the field name: Mixedbread uses `input`, Cohere uses `documents`. The response parser accepts `data` or `results`, and `score` or `relevance_score`, because provider schemas differ. The `HostedReranker` guards against an out-of-range index and applies `top_n` client-side for Mixedbread (the API returns scores for every input).

### 7.3 The economics

The lab uses illustrative prices:

```python
managed = Deployment("hosted API", fixed_monthly_usd=0.0, per_1k_queries_usd=2.0,
                     added_latency_ms=85.0, data_leaves_boundary=True)
self_hosted = Deployment("self-hosted GPU", fixed_monthly_usd=1460.0,
                         per_1k_queries_usd=0.02, added_latency_ms=15.0,
                         data_leaves_boundary=False)
```

Cost:

```
monthly_cost(queries) = fixed_monthly_usd + (queries / 1000) * per_1k_queries_usd
```

| Queries/month | Hosted API | Self-hosted GPU |
|---|---|---|
| 10,000 | $20 | $1,460 |
| 100,000 | $200 | $1,462 |
| 1,000,000 | $2,000 | $1,480 |
| Break-even | **737,374** | **737,374** |

Break-even formula:

```
fixed_delta = hosted.fixed - self_hosted.fixed = 0 - 1460 = -1460
variable_delta = self_hosted.per_1k - hosted.per_1k = 0.02 - 2.0 = -1.98
volume = fixed_delta / variable_delta * 1000 = (-1460 / -1.98) * 1000 = 737,373.7
```

At low volume, hosted wins because there is no fixed cost. At high volume, self-hosted wins because the per-query cost is two orders of magnitude lower. The break-even is ~737k queries/month under these assumptions.

What the model omits:

- **Engineer time.** Operating a GPU service, model updates, autoscaling, monitoring, and on-call is not free. Add it to the self-hosted fixed cost; the true break-even moves higher.
- **Utilisation.** A GPU provisioned for peak load is idle most of the day. The effective cost per query depends on utilisation, not just the hourly price.
- **Cold standby.** High availability needs a second GPU or a fallback to hosted; that doubles the fixed cost.
- **Data egress and storage.** Self-hosting still pays for model downloads, logs, and possibly egress.
- **Hosted rate limits and retries.** A 429 from the provider is a latency spike; retries add cost.
- **Quality differences.** A larger self-hosted model may beat a smaller hosted model, or vice versa. Compare on your own eval, not on list price.
- **Data residency and contracts.** If data cannot leave your boundary, self-hosting is not an economic choice; it is a requirement.

### 7.4 Hosted vs self-hosted decision table

| Criterion | Hosted | Self-hosted |
|---|---|---|
| Time to first query | Minutes | Hours to days |
| Fixed cost | Low/zero | GPU + ops |
| Marginal cost | Per query/search unit | Near-zero at utilisation |
| Latency | Network + queue | Local, but queueing under load |
| Scale to zero | Yes | No (or cold start) |
| Model choice | Vendor's catalog | Any open model |
| Data boundary | Leaves your environment | Stays inside |
| Compliance | Vendor contract | You own it |
| Customisation/fine-tuning | Limited | Full |
| Ops burden | Vendor | You |
| Best at | Low/medium volume, spikes, prototypes | High volume, sensitive data, custom models |

### 7.5 A practical decision procedure

1. **Measure candidate recall.** If it is below ~0.95, fix retrieval/chunking/query rewriting first. A reranker is not the answer.
2. **Measure the NDCG/MRR gain** of reranking on a labelled, stratified query set. If the gain is below your threshold (the lab uses 0.02 NDCG), do not rerank.
3. **Measure the latency** of the full funnel at p50 and p95, with your model, chunk length, batch size, and concurrency.
4. **Check the budget.** If the reranker does not fit, shrink `k`, use a smaller model, quantize, or move the reranker off the critical path (e.g., rerank only the top 20 for high-value queries).
5. **Estimate cost at your volume**, including engineer time and utilisation. Compare hosted vs self-hosted at 10k, 100k, 1M, and 10M queries/month.
6. **Check data residency and compliance.** If data cannot leave, self-host or use a private deployment.
7. **Run a shadow/A-B test** before switching traffic. Measure answer quality and user satisfaction, not only NDCG.
8. **Re-evaluate when the corpus, model, or query mix changes.** A reranker tuned for one distribution can be neutral or harmful on another.

---

## 8. When reranking earns it

### 8.1 It earns it when

- **Candidate recall is high.** The answer is usually in the top 8–20; the problem is ordering.
- **The query mix contains interactions.** Negation, exact codes, comparisons, proximity, entity matching. These are where cross-encoders shine.
- **The first stage is a bi-encoder or hybrid.** A strong lexical first stage may already order exact matches well; a cross-encoder adds less.
- **The quality gain clears a threshold.** The lab uses 0.02 NDCG; choose a threshold tied to product impact.
- **The latency budget allows it.** 6–20 ms self-hosted, 80–150 ms hosted, depending on the stack.
- **The cost per query is acceptable** relative to the value of a correct answer.
- **You can evaluate it.** Without labels, you cannot know whether the reranker helps.

### 8.2 It does not earn it when

- **Candidate recall is low.** Reranking a set that does not contain the answer is wasted compute. Fix chunking, hybrid retrieval, or query rewriting.
- **The first stage already ranks the answer first.** If hit@1 is already ~1.0, there is no headroom.
- **The latency budget is tight.** A 10 ms budget leaves no room for a cross-encoder.
- **The query volume is enormous and the margin is thin.** Per-query rerank cost can dominate.
- **The model is a poor domain fit.** A general cross-encoder may not understand your codes, jargon, or language.
- **Documents are very long.** Truncation loses the answer; the reranker sees a prefix.
- **You have no evaluation set.** You are guessing.

### 8.3 The marginal-value curve

```
quality
  │        ┌──────────── full rerank (ceiling)
  │      ┌─┘
  │    ┌─┘   funnel (k=8..12)
  │  ┌─┘
  │──┘       bi-encoder only
  └──────────────────────────► cost / k
        k=1  k=5  k=8  k=12  k=50
```

The curve is concave: the first few candidates buy most of the recall; beyond the plateau, additional candidates buy almost nothing. Reranking shifts the curve up, but it cannot move the plateau. The optimal operating point is the smallest `k` at the plateau plus a small headroom.

---

## 9. Failure modes and mitigations

### 9.1 First-stage failures

| Failure | Symptom | Mitigation |
|---|---|---|
| Answer not retrieved | Candidate recall < 1; reranker cannot help | Improve chunking, hybrid retrieval, query rewriting; increase k |
| ANN recall loss | True neighbour missing | Raise `ef_search`; compare to exact scan; tune index |
| Chunk truncation | Answer cut off before encoding | Token-aware chunking; enforce model window |
| Embedding model mismatch | Query/doc distributions differ | Use the same model for both; asymmetric encoders if supported |
| Domain mismatch | Jargon/codes not represented | Fine-tune; hybrid with BM25; code-aware features |
| Filter starvation | Too few candidates after filtering | Pre-filter both stages; over-fetch; iterative scan |

### 9.2 Reranker failures

| Failure | Symptom | Mitigation |
|---|---|---|
| Negation missed | Positive passage ranked first | Negation-aware model/features; query rewrite; filters |
| Exact code missed | Wrong error/version ranked first | Exact-match feature; hybrid first stage; code-aware model |
| Long document truncation | Answer beyond context window | Chunk to model window; truncate strategically; summarize |
| Multilingual mismatch | Query/doc languages differ | Multilingual reranker; translate; language-specific model |
| Domain mismatch | Generic relevance, wrong ordering | Fine-tune; add features; use a domain model |
| Score saturation | Many 0.99 scores; ties | Calibrate; use raw logits; tie-break deterministically |
| Model too large | Latency over budget | Smaller model; quantize; distill; reduce k |
| Provider outage | 5xx/timeout | Fallback to first-stage order; retries with jitter; circuit breaker |
| Token limit | Provider rejects long input | Truncate; split; validate before sending |
| Cost blow-up | Bill grows faster than traffic | Cache; batch; route only high-value queries; self-host |

### 9.3 Evaluation failures

- **Judging on a benchmark, not your corpus.** Vendor BEIR numbers are directional; your domain may differ.
- **No graded relevance.** Binary relevance hides supporting-document ordering; NDCG needs grades.
- **Tuning `k` on the test set.** Use a development set; report on a held-out test set.
- **Ignoring candidate recall.** A high NDCG on a subset with recall 0.8 is misleading; report recall separately.
- **Ignoring latency.** A quality win that misses the p95 budget is not deployable.
- **Ignoring cost.** A 0.02 NDCG gain at 10× cost may not be worth it.
- **No per-family breakdown.** A reranker can help negation and hurt paraphrase; aggregate metrics hide it.

---

## 10. When the choice flips

### 10.1 Flip away from reranking

| Change | New choice | Why |
|---|---|---|
| Candidate recall < 0.95 | Fix retrieval first | Reranker cannot recover missing answers |
| NDCG gain < 0.02 | Do not rerank | Cost/latency not justified |
| Latency budget < 20 ms | Bi-encoder or smaller model | Cross-encoder does not fit |
| Query volume × cost > value | Route selectively / self-host | Per-query cost dominates |
| First stage hit@1 ≈ 1.0 | Do not rerank | No headroom |
| No labelled eval | Build eval first | You cannot measure the gain |
| Documents exceed model window | Fix chunking or truncation | Reranker sees a prefix, not the answer |
| Domain mismatch | Fine-tune or use a domain model | Generic model may not help |

### 10.2 Flip toward reranking

| Change | New choice | Why |
|---|---|---|
| Hybrid retrieval gets recall high but ordering poor | Add reranker | The funnel's sweet spot |
| Query mix adds negation/exact codes | Add reranker | Cross-encoder interactions |
| Latency budget expands | Larger model / more candidates | More quality per query |
| Volume exceeds break-even | Self-host | Unit cost falls |
| Data cannot leave boundary | Self-host | Compliance |
| Multilingual corpus | Multilingual reranker | Language coverage |
| Long-context model available | Rerank longer chunks | Fewer truncation failures |

### 10.3 Model-size flips

| Condition | Choose |
|---|---|
| Tight latency, short chunks, high QPS | Small/base model (e.g., 0.5B class) |
| Best quality, low QPS, long chunks | Large model (e.g., 1.5B class) |
| Multilingual | Multilingual model |
| Code/tool retrieval | Code-aware reranker |
| Data residency | Self-hosted open model (Apache 2.0) |
| Prototype | Hosted API |

### 10.4 The one-line rule

> Rerank when the first stage **recalls** the answer but does not **rank** it first, the gain clears your threshold, and the added latency fits the budget. Otherwise spend the effort on retrieval, chunking, or query rewriting.

---

## 11. Production checklist

### 11.1 Design

- [ ] Choose `first_stage_k` from the candidate-recall plateau, not from a blog post.
- [ ] Choose `final_k` from the generator's context budget.
- [ ] Decide hosted vs self-hosted based on volume, latency, data boundary, and ops capacity.
- [ ] Pin the model version; record it with the evaluation.
- [ ] Define a fallback: if the reranker fails, return first-stage order (and log the degradation).

### 11.2 Quality

- [ ] Build a graded query set: answer = 2, supporting = 1, irrelevant = 0.
- [ ] Report candidate recall, NDCG@k, MRR, and hit@k.
- [ ] Stratify by query family: negation, identifier, comparison, procedure, lookup.
- [ ] Ablate features/weights to see what carries the gain.
- [ ] Compare bi-encoder, funnel, full rerank, and oracle.
- [ ] Sweep `k` and plot recall/NDCG/latency.
- [ ] Run an end-to-end answer/citation evaluation.

### 11.3 Latency

- [ ] Measure p50, p95, p99 with production chunk lengths and concurrency.
- [ ] Measure batch size effects; do not assume linear per-candidate cost.
- [ ] Budget for network/queue if hosted.
- [ ] Test cold start and model load time.
- [ ] Set timeouts and circuit breakers.
- [ ] Consider reranking only the top N for high-value queries.

### 11.4 Cost and operations

- [ ] Estimate monthly cost at 10k/100k/1M/10M queries.
- [ ] Include GPU, ops, cold standby, and egress.
- [ ] Monitor provider rate limits and error rates.
- [ ] Cache rerank results for repeated queries where safe.
- [ ] Re-evaluate after model/corpus/query-mix changes.
- [ ] Shadow-test before switching traffic.

---

## 12. Syllabus mapping

| Syllabus checkbox | Where this note covers it |
|---|---|
| Bi-encoder retrieval vs cross-encoder reranking — why cross-encoders score better | §2 (mechanics, signal table, lab evidence) |
| The top-k funnel: retrieve wide, rerank narrow | §3 (definitions, recall ceiling, `final_k`), §4.4 |
| Latency cost; when reranking earns it | §6 (formula, measured table, budget), §8 |
| Hosted vs self-hosted rerankers | §7 (Cohere, Mixedbread, economics, decision table) |

---

## 13. Sources and what was taken from each

### Cohere — Rerank overview

Used for:

- The API shape: `rerank(model, query, documents, top_n)`.
- The response shape: `results` with `index` and `relevance_score`, plus `meta.billed_units.search_units`.
- The 0-based index convention.
- Structured data input (YAML strings) in addition to plain text.
- Multilingual support (100+ languages) and the Rerank 5 `pro`/`fast` variants, plus the older 4.0/3.5/3.0 families.
- The `rerank-v5.0-pro` model string used in the docs and the lab adapter.
- The general framing: given a query and documents, rerank orders documents from most to least semantically relevant.

### Mixedbread — mxbai-rerank-v2

Used for:

- The two model sizes: base 0.5B, large 1.5B.
- Cross-encoder architecture, RL-optimized Qwen-2.5.
- Apache 2.0 license.
- 100+ languages, 8K context (32K-compatible), vs 512 tokens for v1.
- BEIR average NDCG@10: large 57.49, base 55.57, Cohere Rerank 3.5 55.39, bge-reranker-v2-gemma 55.38.
- Latency on NFCorpus with an A100: base-v2 0.67 s, large-v2 0.89 s, xsmall-v1 0.32 s, bge-reranker-v2-gemma 7.20 s.
- The three-step RL training: GRPO, contrastive learning, preference learning.
- Use cases: text, JSON, code, MCP/tool retrieval, multilingual search.
- The framing that reranking is a second pass that reorders first-stage candidates.

### The implementation

`implementation/rerank_lab.py` is the primary source for the bi-encoder, cross-encoder features, funnel evaluation, candidate sweep, latency model, deployment economics, and hosted adapters. `implementation/rerank_lab_cmd_output.txt` is the recorded run. `implementation/test_rerank_lab.py` contains 29 tests covering bi-encoder ranking, cross-encoder features, NDCG, the funnel, candidate sweep, latency, break-even, decision logic, and the hosted request/response contracts.

---

## 14. One-paragraph summary

A bi-encoder compresses the query and each document into independent vectors so the document side can be precomputed and indexed; that is why it scales, and why it cannot represent negation, exact codes, word order, or proximity. A cross-encoder reads the query and document together, so it can model those interactions, but it needs one forward pass per candidate and cannot be indexed. The retrieve-wide-rerank-narrow funnel uses the bi-encoder for recall and the cross-encoder for precision. On the lab's 21-document, 14-query fixture, the funnel lifts NDCG@5 from 0.833 to 0.935 and MRR from 0.893 to 1.000, with the entire answer-rank gain coming from one negation query and one exact-code query — exactly the interactions the bi-encoder cannot represent. Candidate recall saturates at k = 8; 12 buys headroom for 0.8 ms. The self-hosted latency model is 8.5 ms retrieval + 4.0 ms fixed + 0.18 ms per candidate: 14.7 ms at 12, 21.5 ms at 50, 30.5 ms at 100. A hosted rerank at 12 is 99.7 ms, 85 ms of which is network/queue. Hosted and self-hosted break even at ~737k queries/month under illustrative prices; below that hosted is cheaper, above that self-hosted wins on unit cost but you own the GPU and the operations. Rerank only when candidate recall is high, ordering is the bottleneck, the gain clears a threshold, and the latency fits the budget; otherwise fix retrieval, chunking, or query rewriting first.
