# Topic 33 — Metadata filtering

**Phase:** 4 (RAG that survives production) · **Before:** Topic 25
**Sources:** [ParadeDB — Hybrid Search in PostgreSQL: The Missing Manual](https://www.paradedb.com/blog/hybrid-search-in-postgresql-the-missing-manual) · [pgvectorscale — label-filtered search](https://github.com/timescale/pgvectorscale)
**Implementation:** [`implementation/metadata_filter.py`](implementation/metadata_filter.py) · **Tests:** [`implementation/test_metadata_filter.py`](implementation/test_metadata_filter.py) · **Recorded run:** [`implementation/metadata_filter_cmd_output.txt`](implementation/metadata_filter_cmd_output.txt)

**Done when:** filtered vector search returns correctly scoped results and you can explain pre-filter vs post-filter semantics.

**Short answer:** a metadata filter is a **scope** constraint, not a relevance signal. It must be applied *before* the top-k cut, it must be part of the same query as the vector search, and it must be enforced again by the database (row-level security), because an application-side filter is one refactor away from a cross-tenant leak. On the lab fixture, post-filtering a top-5 list returns 1.33 rows on average and 0 rows on two of six queries; pre-filtering returns every achievable row with recall 1.000; filter-aware traversal also reaches recall 1.000 but scans 24.7 candidates on average to do it. The measured gap is not a ranking-quality gap. It is a correctness gap caused entirely by **where the predicate runs**.

---

## 1. What a metadata filter actually decides

A vector index answers "what is nearest to this query?" A metadata filter answers a different question: "what is **allowed** to be considered?" Mixing the two up produces the classic production bugs:

- A user asks about their own invoices and receives another tenant's invoice because the tenant filter ran after the top-k cut.
- A support agent searches "refund policy" and gets nothing, because the top 10 nearest chunks were all from a region the agent cannot see.
- A compliance query silently omits the one document that proves deletion happened, because a stale `deleted_at IS NULL` predicate was applied in Python against a cached object.
- A date filter uses ingest time instead of effective time, so an "as of March 1" query returns a document published in June.

The filter is not a way to make retrieval better. It is a way to make retrieval **legal, correct, and stable**. That distinction drives every design decision below.

### 1.1 The three jobs of metadata

| Job | Example fields | Consequence of getting it wrong |
|---|---|---|
| **Scope / permission** | `tenant_id`, `acl_groups`, `sensitivity`, `region` | Data leak, compliance breach |
| **Freshness / validity** | `published_at`, `effective_from`, `effective_to`, `deleted_at`, `version` | Stale or contradictory answer |
| **Routing / precision** | `doc_type`, `source`, `lang`, `section`, `product` | Irrelevant context, wasted tokens |

Scope fields are non-negotiable and must be enforced server-side. Freshness fields are correctness fields with time semantics. Routing fields are relevance aids and may be optional. Treating all three as one generic `metadata JSONB` blob is how teams end up unable to index the one field that matters.

### 1.2 Filtering is not the same as ranking

A filter has no notion of "more relevant". It is a boolean predicate per row. A ranker has no notion of "allowed". The pipeline is:

```
eligible rows = { row | predicate(row) }
ranked rows   = order_by_similarity(query, eligible rows)
answer rows   = first k of ranked rows
```

Every strategy in this topic is an approximation of that definition. The approximation is acceptable only if it preserves the **eligible set** and the **top-k within it**. A strategy that ranks first and filters second preserves neither.

---

## 2. Predicate semantics: the part that bites in production

The lab implements a small typed predicate AST (`Predicate`, `All`, `Any_`, `Not`) with one matcher and one SQL compiler. The point is not the API. The point is that the in-process semantics and the database semantics must agree, including the cases people forget.

### 2.1 Three-valued logic and missing fields

SQL `WHERE` uses three-valued logic: `TRUE`, `FALSE`, `UNKNOWN`. A comparison with `NULL` yields `UNKNOWN`, and a row is returned only when the predicate is `TRUE`. Therefore:

```sql
-- Both of these return no row when region IS NULL:
WHERE region = 'eu'
WHERE region <> 'eu'
```

The lab mirrors this exactly:

```
Predicate(field='missing', op='eq', value='x')  -> False
Predicate(field='missing', op='ne', value='x')  -> False
Predicate(field='missing', op='exists', value=False) -> True
```

This surprises people who expect `ne` to be the negation of `eq`. It is not, under SQL semantics. If the product wants "all rows that are not EU, including rows with no region", that is an explicit decision:

```sql
WHERE region IS DISTINCT FROM 'eu'
```

or, in the lab's AST, `Any_(Predicate("region", "ne", "eu"), Predicate("region", "exists", False))`. Make that choice in the query layer, not by accident in a pandas `!=`.

**Rule:** every field used in a filter should be `NOT NULL` with a documented default, or the query layer must handle `NULL` explicitly. A nullable tenant column is a security incident waiting for a `NOT IN`.

### 2.2 Type coercion is a correctness hazard

`"2026-01-01"` and `date(2026, 1, 1)` are not the same object. `"10"` and `10` are not the same value. If the application compares strings and the database compares timestamps, the same filter can return different rows in the two places.

The lab normalises dates before comparison and refuses to compare across types:

```python
left, right = _comparable(actual), _comparable(self.value)
if left is None or right is None or type(left) is not type(right):
    return False
```

Production rules:

- Store dates as `DATE`/`TIMESTAMPTZ`, not text. If you must store text, use ISO-8601 and validate at ingest.
- Store enums as enums or constrained text, not free-form strings with mixed case.
- Store booleans as booleans, not `"true"`/`"false"`.
- Store numeric identifiers as text if leading zeros matter (`"007"`), and never coerce them to int in one layer only.
- Normalise at the boundary (API → typed filter), not in each query.

### 2.3 Operators worth having

The lab's closed operator set is deliberate:

| Operator | Meaning | SQL form | Notes |
|---|---|---|---|
| `eq` / `ne` | equality | `=`, `IS DISTINCT FROM` | `ne` needs the NULL decision above |
| `in` / `not_in` | scalar ∈ set | `= ANY(%s)` | parameterise the array |
| `gt` / `gte` / `lt` / `lte` | ordering | `>`, `>=`, `<`, `<=` | dates, numbers, versions |
| `contains` | substring | `ILIKE '%x%'` | not index-friendly unless trigram |
| `prefix` | starts with | `LIKE 'x%'` | index-friendly with `text_pattern_ops` |
| `has` | array contains value | `%s = ANY(col)` | ACL groups |
| `overlaps` | arrays intersect | `col && %s` | the useful ACL operator |
| `exists` | field present | `IS [NOT] NULL` | the only NULL-safe operator |

`overlaps` is the one teams forget. An ACL is usually a set of groups, and the question is "does the caller's group set intersect the document's group set?" — not "does the document's group list equal the caller's list".

### 2.4 Parameterisation and identifier safety

Field names cannot be parameters in SQL. They must be validated against an allowlist, not interpolated from user input:

```python
FIELD_RE = re.compile(r"^[a-z_][a-z0-9_]*$")
```

Values are always parameters. The lab's test passes `"acme' OR 1=1 --"` as a tenant value and asserts that the generated SQL contains `tenant_id = %s` and that the hostile string appears only in the params list. That test is cheap and catches the most common filter injection.

A second, subtler injection vector is the **operator** or **sort direction** (`ORDER BY {column} {direction}`). Those also need allowlists.

### 2.5 Filter AST vs raw SQL strings

The lab uses an AST because it gives three properties for free:

1. **One definition, two backends.** `matches()` and `to_sql()` implement the same tree, so a test can compare them.
2. **Composability.** `All`, `Any_`, `Not` let the caller build tenant + date + ACL without string concatenation.
3. **Validation.** Invalid fields and operators fail at construction, before a query reaches the database.

The cost is a small amount of code and the need to keep the two implementations in sync. That cost is lower than debugging a production leak caused by a hand-built `WHERE` string.

---

## 3. Where the predicate runs: four strategies

Let `N` be the number of indexed rows, `s` the filter selectivity (fraction of rows that pass), and `k` the requested result count. Assume, for the arithmetic, that the filter is independent of the ranking. That assumption is often false, and §6 explains why.

### 3.1 Post-filter (rank, cut, then filter)

```
rank all N rows by similarity
take top k
drop rows that fail the predicate
return what is left
```

This is the default in far too many prototypes, because the vector library returns `top_k` and the application filters the list afterwards.

Consequences:

- Expected survivors: `k * s`.
- At `k = 10`, `s = 0.05`, expected survivors = **0.5**. Half the queries return nothing.
- At `k = 10`, `s = 0.01`, expected survivors = **0.1**. Nine out of ten queries return nothing.
- The result count is variable and usually below `k`, so the generator gets less evidence exactly when the filter is selective.
- Pagination is broken: page 2 re-runs the same top-k and filters again, producing duplicates and gaps.
- The failure is invisible to a retrieval metric that only checks "did the answer appear?" because the answer was never eligible to appear.

The lab's measured post-filter row is unambiguous: **avg-returned 1.33, avg-recall 0.508, short-vs-achievable 6/6**. Two queries (`q-eu-returns`, `q-legal`) return zero rows. The target chunk is in the corpus and passes the filter; it simply was not in the unfiltered top 5.

### 3.2 Overscan (rank, cut wider, then filter)

```
rank all N rows by similarity
take top (k * overscan)
drop rows that fail the predicate
return first k survivors
```

Overscan is the cheapest patch. It reduces the underfill probability but does not eliminate it, and it does not fix the fundamental issue: the candidate list is still chosen without reference to the predicate.

Sizing: if the filter is independent and you want `k` survivors with confidence `c`, choose the smallest `n` such that

```
P(Binomial(n, s) >= k) >= c
```

The lab's `candidate_budget` computes exactly that. At `k = 10`, `c = 0.95`:

| Selectivity `s` | Expected survivors in 10 | Candidates for 95% |
|---|---|---|
| 0.50 | 5.0 | 28 |
| 0.20 | 2.0 | 76 |
| 0.10 | 1.0 | 154 |
| 0.05 | 0.5 | 311 |
| 0.01 | 0.1 | 1,568 |

An `overscan = 8` gives 80 candidates at `k = 10`. That is enough for `s = 0.2` and marginal at `s = 0.1`; it is not enough at `s = 0.05`. On the lab fixture, `overscan = 8` appears to reach recall 1.000 because `k * 8 = 40` is larger than the entire 28-row corpus. That is a fixture artefact, and the notes call it out rather than pretending overscan generalises.

Overscan also has a tail-latency cost: you score and transfer `k * overscan` rows for every query, including queries with weak filters where it was unnecessary. It is a fixed tax to avoid a variable correctness failure.

### 3.3 Pre-filter (filter, then rank the eligible set)

```
eligible = { row | predicate(row) }
rank eligible by similarity
return top k
```

This is the semantically correct definition. It has two implementations:

- **Exact scan of the eligible set.** Compute similarity for every eligible row. Cost `O(N * s)` distance computations. For small `N` or very selective filters (`s < 0.01`), this is often the fastest correct option.
- **Filtered ANN traversal.** Use the predicate to restrict which graph nodes the index visits, or to skip non-matching candidates while walking. Cost depends on the index; the recall depends on whether the traversal can still reach a diverse set of eligible nodes.

The lab's `pre` mode filters first and then applies the approximate ranking to the eligible rows. Measured: **avg-returned 3.17, avg-recall 1.000, avg-scanned 4.3**. The scan count is the eligible-set size (12, 4, 2, 3, 4, 1 across the six queries), not `N`. That is the whole point: a selective filter makes the exact scan cheap.

Pre-filtering is not free at scale. If `s = 0.5` and `N = 10^8`, you are computing 50 million distances per query. That is why filter-aware ANN exists. But the correctness baseline is pre-filtering, and any ANN shortcut must be measured against it.

### 3.4 Filter-aware ANN traversal (walk the index, accept matches)

```
walk the approximate neighbor order
for each candidate:
    if predicate(candidate): accept
    stop at k accepted or at scan budget
```

This is what pgvector's iterative scans, pgvectorscale's label-aware DiskANN, Qdrant's payload-aware HNSW, Weaviate's filtered search, and ParadeDB's single index are trying to do. It keeps the index's navigation but refuses to return out-of-scope rows, and it keeps walking when the filter removes candidates.

The lab's `filtered` mode is the simplest honest version: walk the approximate order, skip non-matches, stop at `k` or at a scan budget. Measured: **avg-returned 3.17, avg-recall 1.000, avg-scanned 24.7**. It recovers full recall on this fixture, but it scans almost the entire corpus for the selective queries because the eligible rows are scattered through the approximate order. That is the real trade-off: filtered traversal preserves correctness but can degrade to a full scan when the filter is selective and the index is not filter-aware.

The scan budget is a product decision:

- Too low: underfill returns (the same failure as post-filter, just later in the walk).
- Too high: tail latency approaches a full scan.
- Adaptive: start with a small budget, expand only while the result count is below `k` and the latency budget allows (pgvector's `hnsw.iterative_scan` with `relaxed_order`).

### 3.5 Comparison table

| Strategy | Eligible set preserved? | Can underfill? | Cost | When to use |
|---|---|---|---|---|
| Post-filter | No | Yes, badly | `k` scored | Never in production; only as a bug reproduction |
| Overscan | No (probabilistically) | Yes | `k * f` scored | Weak filters, no filter-aware index, small corpus |
| Pre-filter (exact) | Yes | No | `N * s` scored | Selective filters, small/medium `N` |
| Filter-aware ANN | Yes, if traversal is complete | At budget | `k / s` typical, `N` worst | Native index support, large `N` |

### 3.6 The lab's measured table

Recorded in `metadata_filter_cmd_output.txt` (k = 5, overscan = 8, filtered budget = 200, noise = 0.12):

```
query        filter                         mode      ret elig scan recall
q-returns    tenant=acme (~44%)             post        4   12    5   0.80
q-returns    tenant=acme (~44%)             overscan    5   12   28   1.00
q-returns    tenant=acme (~44%)             pre         5   12   12   1.00
q-returns    tenant=acme (~44%)             filtered    5   12    8   1.00

q-eu-returns acme + region=eu (~11%)        post        0    4    5   0.00
q-eu-returns acme + region=eu (~11%)        overscan    4    4   28   1.00
q-eu-returns acme + region=eu (~11%)        pre         4    4    4   1.00
q-eu-returns acme + region=eu (~11%)        filtered    4    4   28   1.00

q-incident   acme + confidential (~7%)      post        2    2    5   1.00
q-incident   acme + confidential (~7%)      overscan    2    2   28   1.00
q-incident   acme + confidential (~7%)      pre         2    2    2   1.00
q-incident   acme + confidential (~7%)      filtered    2    2   28   1.00

q-legal      globex + legal (~11%)          post        0    3    5   0.00
q-legal      globex + legal (~11%)          overscan    3    3   28   1.00
q-legal      globex + legal (~11%)          pre         3    3    3   1.00
q-legal      globex + legal (~11%)          filtered    3    3   28   1.00

q-release    acme + published>=2026 (~14%)  post        1    4    5   0.25
q-release    acme + published>=2026 (~14%)  overscan    4    4   28   1.00
q-release    acme + published>=2026 (~14%)  pre         4    4    4   1.00
q-release    acme + published>=2026 (~14%)  filtered    4    4   28   1.00

q-de         lang=de + tenant=acme (~4%)    post        1    1    5   1.00
q-de         lang=de + tenant=acme (~4%)    overscan    1    1   28   1.00
q-de         lang=de + tenant=acme (~4%)    pre         1    1    1   1.00
q-de         lang=de + tenant=acme (~4%)    filtered    1    1   28   1.00

aggregate:
  post      avg-returned=1.33  avg-recall=0.508  short-vs-achievable=6/6  avg-scanned=5.0
  overscan  avg-returned=3.17  avg-recall=1.000  short-vs-achievable=0/6  avg-scanned=28.0
  pre       avg-returned=3.17  avg-recall=1.000  short-vs-achievable=0/6  avg-scanned=4.3
  filtered  avg-returned=3.17  avg-recall=1.000  short-vs-achievable=0/6  avg-scanned=24.7
```

### 3.7 Reading the table honestly

1. **Post-filter's failure is not uniform.** It happens to return 4/5 for `q-returns` because acme is 44% of the corpus, and 1/1 for `q-de` because there is only one eligible row and it happens to be in the top 5. It fails completely for `q-eu-returns` and `q-legal`. A team that tests only the first query would ship the bug.
2. **`short-vs-achievable` is the right underfill metric.** `returned < k` is not always a failure: if only 2 rows are eligible, returning 2 is correct. The metric compares against `min(k, eligible)`. Post-filter is short on 6/6; every other strategy is short on 0/6.
3. **Overscan and filtered both scan 28 on most queries.** The corpus is 28 rows, so a wide window hits everything. On a 10-million-row index the same policy would scan 40 or 200 rows, not 28, and the recall would not be 1.000. Do not transfer the fixture's scan counts to production.
4. **Pre-filter scanned the least (4.3) and matched recall.** On this fixture the "expensive" exact scan is the cheapest correct option because the filters are selective. That is the common case for tenant + date + ACL filters, and it is why "pre-filter is too slow" is often an untested assumption.
5. **The noise knob is doing real work.** With `noise = 0`, all four strategies return the exact filtered top-k and the table would be uninteresting. The noise models the near-tie reordering an ANN graph produces. It is deterministic per `(query, chunk)`, so the run is reproducible.

### 3.8 Why the out-of-scope magnets matter

The fixture deliberately duplicates text across tenants. For `q-returns`, the top approximate candidates are:

```
1. acme-status        tenant=acme     score=0.1312
2. globex-returns     tenant=globex   score=0.0941
3. acme-returns       tenant=acme     score=0.0580
4. acme-incident      tenant=acme     score=0.0405
5. acme-returns-eu    tenant=acme     score=0.0354
6. globex-returns-eu  tenant=globex   score=0.0307
7. globex-de          tenant=globex   score=0.0226
8. acme-refunds       tenant=acme     score=0.0223
```

`globex-returns` is nearly identical to `acme-returns` and ranks second. A post-filter with `k = 5` drops it and returns four rows; the correct chunk survives by luck. With a slightly different query or a slightly stronger magnet, the correct chunk falls to rank 6 and post-filter returns zero. This is the mechanism behind "the filter made retrieval worse": the filter did not change the ranking, it exposed how much of the top-k was out of scope.

---

## 4. The arithmetic of sizing

### 4.1 Expected survivors

```python
expected_survivors(k, s) = k * s
```

This is the mean of a binomial. It is useful for a quick sanity check, not for a guarantee. At `k = 10, s = 0.05`, the mean is 0.5, but the distribution is wide: `P(X = 0) = 0.95^10 ≈ 0.60`, so most queries return nothing.

### 4.2 The 95% candidate budget

```python
candidate_budget(k, s, confidence=0.95)
```

finds the smallest `n` with `P(Binomial(n, s) >= k) >= confidence`. The lab computes it with a multiplicative recurrence rather than `math.comb`, because `n` can reach `10^5` and the coefficient overflows a float:

```python
log_term = lgamma(n+1) - lgamma(k+1) - lgamma(n-k+1) + k*log(p) + (n-k)*log1p(-p)
term = exp(log_term)
for i in range(k+1, n+1):
    term *= ((n - i + 1) / i) * (p / (1 - p))
    total += term
    if i > n*p and term < total * 1e-16:
        break
```

### 4.3 What the budget does not model

- **Correlation between filter and ranking.** If the query is about EU returns, the EU chunks are more likely to rank high; the filter is positively correlated with relevance, so fewer candidates are needed. If the query is about a global topic and the filter is a small tenant, the tenant's chunks may rank low; more candidates are needed. The binomial model assumes independence and therefore underestimates the budget for negatively correlated filters.
- **Ties.** Near-duplicate chunks can occupy many top slots. A filter that excludes the duplicates may need to scan past all of them.
- **Deleted/updated rows.** A soft-deleted row still consumes a candidate slot. If 30% of the index is soft-deleted and the predicate excludes it, the effective selectivity is lower than the live-row selectivity.
- **Index traversal limits.** A graph index may not be able to reach an eligible node within `ef_search`, regardless of how many candidates you request. The budget is necessary but not sufficient.

### 4.4 A practical policy

```python
if index_supports_filter and selectivity < 0.5:
    use filter-aware traversal with an adaptive scan budget
elif selectivity <= 0.1:
    use exact pre-filter over the eligible set
else:
    use overscan sized by candidate_budget, capped by latency
```

The lab's `recommend_strategy` implements this. The thresholds are policy, not physics. Measure them on your own index.

---

## 5. Index × filter interactions

### 5.1 pgvector (HNSW / IVFFlat)

pgvector's HNSW index is built over all rows. A `WHERE` clause is applied by PostgreSQL, but the index scan may stop before it has found `k` matching rows, because the index does not know about the predicate. The result is the same underfill as post-filtering, just inside the database.

Mitigations:

- **Iterative scans.** `SET hnsw.iterative_scan = relaxed_order;` lets the scan continue when the filter removes candidates. `hnsw.max_scan_tuples` caps the work. This is the production default for filtered search.
- **Partial indexes.** If a filter is fixed and hot (e.g. `tenant_id = 'acme'`), create an index on the subset: `CREATE INDEX ... ON chunks USING hnsw (embedding vector_cosine_ops) WHERE tenant_id = 'acme';`. This is excellent for a few large tenants and unmanageable for thousands.
- **Partitioning.** Partition by tenant or by date, then index each partition. The query planner prunes partitions before the vector scan. This is the standard answer for multi-tenant scale.
- **Pre-filter CTE.** `WITH eligible AS MATERIALIZED (SELECT ... WHERE ...) SELECT ... FROM eligible ORDER BY embedding <=> $1 LIMIT k;` forces the filter first. It is exact but can be slow if the eligible set is large.

A common mistake is to put the filter in a subquery that the planner flattens, and then assume it ran first. Use `MATERIALIZED` or check `EXPLAIN (ANALYZE, BUFFERS)`.

### 5.2 ParadeDB

ParadeDB's pitch is one index for BM25, vectors, and filterable columns. Because the filter columns are in the index, the predicate can be applied before scoring. The manual's example creates a single `USING paradedb` index over `id`, `title`, `content`, and `embedding`, and then uses `|||` for BM25, `@@@ pdb.all()` for vector search, and ordinary `WHERE` clauses for filters.

The important claim for this topic: **filter-aware vector search inside the same index** avoids the two-index synchronization problem (Postgres row + external vector store) and lets the engine choose the order. The manual notes that as of v0.27.0 ParadeDB supports vector search inside its own indexes and can apply filters before scoring.

### 5.3 pgvectorscale

pgvectorscale adds StreamingDiskANN, statistical binary quantization, and **label-based filtered vector search** based on Microsoft's Filtered DiskANN research. Two filtering modes:

1. **Label-based filtering with the DiskANN index.** Labels are `smallint[]` and must be declared in the index:

   ```sql
   CREATE INDEX ON documents USING diskann (embedding vector_cosine_ops, labels);
   SELECT * FROM documents
   WHERE labels && ARRAY[1, 3]
   ORDER BY embedding <=> '[...]'
   LIMIT 10;
   ```

   This is optimized and maintains recall because the labels are part of the index structure.

2. **Arbitrary `WHERE` filtering.** Applied as post-filtering. The README is explicit: "the vector search happens first, and then the WHERE conditions are applied to the results." It is streaming and correct, but slower, and it has the underfill behavior described above.

The design lesson: if a filter is important enough to be a product requirement, make it a **label** the index knows about, not an arbitrary predicate bolted on afterwards. The `smallint[]` constraint is annoying; the label-definition table pattern (integer id → name/description) is the workaround.

### 5.4 Other engines (for comparison)

- **Qdrant:** payload indexes plus `filter` in the search request; supports `must`/`should`/`must_not`, range, match-any, geo, and nested filters. Filtered HNSW is the default; the engine decides whether to use the filter as a pre-filter or to estimate cardinality.
- **Weaviate:** `where` filters combined with vector search; inverted indexes for filterable properties; `filterStrategy` can be `acorn` (filter-aware graph) or `sweeping`.
- **Elasticsearch / OpenSearch:** `knn` with `filter` uses a filtered kNN search; the filter is applied during the graph search (Lucene's filtered knn) or as a pre-filter depending on version and cardinality. BM25 + kNN + RRF is the hybrid pattern.
- **Milvus:** scalar indexes and boolean expressions; supports pre-filter and post-filter depending on the index and query plan.

The names differ; the question is always the same: **does the engine know about the predicate during traversal, or only after it?**

### 5.5 Composite and partial indexes

For relational filters, the B-tree/GIN layer matters as much as the vector layer:

```sql
-- Equality + range: tenant first, then date.
CREATE INDEX chunks_tenant_published ON chunks (tenant_id, published_at DESC);

-- Array containment / overlap.
CREATE INDEX chunks_groups ON chunks USING GIN (groups);

-- JSONB only if you must; typed columns are faster and safer.
CREATE INDEX chunks_metadata ON chunks USING GIN (metadata jsonb_path_ops);

-- Hot tenant subset.
CREATE INDEX chunks_acme_embedding ON chunks
  USING hnsw (embedding vector_cosine_ops)
  WHERE tenant_id = 'acme' AND deleted_at IS NULL;
```

Index order matters. `(tenant_id, published_at)` supports `tenant = ? AND published >= ?`; `(published_at, tenant_id)` does not support the same query as efficiently. Put the equality column first, the range column second.

### 5.6 The filter × index gotchas

| Gotcha | Symptom | Fix |
|---|---|---|
| Planner flattens the pre-filter CTE | Filter runs after the vector scan | `MATERIALIZED`, or a partial index |
| HNSW stops at `ef_search` | Fewer than `k` rows | Iterative scan, raise `ef_search`, pre-filter |
| Two indexes out of sync | Row exists in Postgres but not in the vector store | Single store (pgvector/ParadeDB) or transactional outbox |
| Soft-deleted rows consume candidates | Underfill after deletes | Partial index `WHERE deleted_at IS NULL`; vacuum/reindex |
| Array filter not indexed | Sequential scan on `groups` | GIN index; `&&` operator |
| JSONB filter with mixed types | Wrong rows / cast errors | Typed columns; validate at ingest |
| Partition key not in the filter | All partitions scanned | Always include the partition key |
| Stale statistics | Planner chooses the wrong plan | `ANALYZE` after bulk ingest |

---

## 6. Multi-tenancy and permissions

### 6.1 The tenant predicate is mandatory

The lab enforces this at the API boundary:

```python
if enforce_tenant and not _has_tenant_guard(flt):
    raise ValueError("every production query must carry a tenant predicate")
```

`_has_tenant_guard` is recursive and conservative:

- `All(tenant=..., ...)` is guarded.
- `Any_(tenant=acme, tenant=globex)` is guarded only if **every** branch is guarded.
- `Any_(tenant=acme, region=us)` is **not** guarded, because the second branch can return other tenants.

This is the kind of check that belongs in a shared query builder, not in each endpoint. A single endpoint that forgets it is a breach.

### 6.2 Defence in depth

Application-level filtering is necessary but not sufficient. The database should enforce the same boundary:

```sql
ALTER TABLE chunks ENABLE ROW LEVEL SECURITY;
ALTER TABLE chunks FORCE ROW LEVEL SECURITY;

CREATE POLICY tenant_isolation ON chunks
  USING (tenant_id = current_setting('app.tenant_id', true));
```

`FORCE ROW LEVEL SECURITY` applies the policy even to the table owner, which prevents a well-meaning admin script from bypassing it. The application sets `app.tenant_id` per transaction (`SET LOCAL`), never from a user-supplied string without validation.

Caveats:

- RLS adds planner overhead; measure it.
- Connection pooling must reset the setting between checkouts (use `SET LOCAL` inside a transaction, or `DISCARD ALL`).
- Background jobs need an explicit service role and a documented bypass, not a superuser.
- RLS does not protect against a query that returns aggregated data across tenants unless the policy is written carefully.

### 6.3 ACLs are sets, not strings

A document's ACL is a set of groups; the caller's identity is a set of groups. The predicate is `doc.groups && caller.groups`, not `doc.acl = caller.role`. The lab models `groups` as a tuple and uses `overlaps`.

For hierarchical permissions (org → team → user), either flatten the hierarchy at ingest into a group set, or use a recursive query. Flattening is faster and easier to index; it requires re-enrichment when the hierarchy changes.

### 6.4 The leaky fallback

The lab's `leaky_post_filter` is a deliberate anti-pattern:

```python
ranked = self._ranked(query, noise)
return [chunk.chunk_id for chunk, _ in ranked[:k]]
```

It represents the real bug where a "no results" branch falls back to an unscoped search "so the user sees something". The output shows five results spanning `acme` and `globex`. The correct behavior for an empty scoped result is an empty result plus an explanation, not another tenant's data.

### 6.5 Auditability

Log, per query:

- The tenant and ACL predicate (not the user's raw token).
- The filter AST or a canonical hash of it.
- The number of eligible rows and the number scanned.
- The result count and whether it underfilled.
- The index and strategy used.

If you cannot reconstruct why a row was returned, you cannot investigate a leak.

---

## 7. Metadata schema design

### 7.1 Typed columns beat a JSONB blob

A JSONB blob is flexible and tempting. It is also:

- Harder to index efficiently (GIN on JSONB is slower and larger than a B-tree on a typed column).
- Harder to constrain (no `NOT NULL`, no enum, no foreign key).
- Harder to query safely (type coercion, missing keys, mixed types).
- Harder to evolve (no migration, no schema).

Use typed columns for scope and freshness fields; use JSONB only for genuinely sparse, non-critical attributes. The lab's `Chunk.metadata()` returns a dict for the demo, but the production SQL uses typed columns (`tenant_id`, `published`, `sensitivity`).

### 7.2 Field design checklist

| Field | Type | Index | Why |
|---|---|---|---|
| `tenant_id` | `text` / `uuid`, `NOT NULL` | B-tree, first in composite | Scope, partition key |
| `acl_groups` | `text[]` / `smallint[]`, `NOT NULL DEFAULT '{}'` | GIN / label index | Permission |
| `sensitivity` | enum, `NOT NULL` | B-tree | Scope |
| `published_at` | `timestamptz`, `NOT NULL` | B-tree | Freshness |
| `effective_from` / `effective_to` | `date` / `timestamptz` | B-tree | As-of queries |
| `deleted_at` | `timestamptz`, nullable | Partial index | Soft delete |
| `doc_type` | enum | B-tree | Routing |
| `source` | `text` | B-tree | Citations, filtering |
| `lang` | `text` / enum | B-tree | Routing |
| `version` | `int` / `text` | B-tree | Re-ingest, dedupe |
| `section` | `text` | none / trigram | Display, not usually filter |

### 7.3 Cardinality and selectivity

- **Low cardinality** (`sensitivity` with 3 values): a B-tree is fine, but the filter is not selective. Do not rely on it to reduce the candidate set.
- **High cardinality** (`tenant_id` with 10,000 values): highly selective; ideal for partitioning and partial indexes.
- **Arrays** (`acl_groups`): GIN or label index; the selectivity depends on group size. A group that every document has is not a useful filter.
- **Free text** (`source`): normalise it; `"Handbook"`, `"handbook"`, and `"handbooks"` should not be three values.

### 7.4 Metadata is ingest-time work

The filter can only use what ingest stored. If the parser drops the heading path, the citation cannot show it. If the enricher does not extract `published_at`, the date filter cannot use it. Topic 34c covers enrichment; the connection is direct: **ingest decides the filterable surface**.

### 7.5 Schema evolution

- Add fields as nullable, backfill, then add `NOT NULL`.
- Version the metadata schema (`metadata_version`).
- Keep the filter AST versioned so old queries can be replayed.
- When a field's meaning changes (e.g. `published_at` from ingest time to document time), migrate the data and bump the version; do not silently reinterpret.

---

## 8. Time semantics

Dates are the most common filter and the most commonly wrong.

### 8.1 Four different times

| Time | Meaning | Use |
|---|---|---|
| `event_at` | When the event happened | "What happened in Q2?" |
| `published_at` | When the document was published | "What was current on March 1?" |
| `ingested_at` | When the system indexed it | Freshness/lag monitoring |
| `deleted_at` | When it was removed | Soft delete, audit |

A query for "the policy as of March 1" needs `effective_from <= March 1 < effective_to`, not `ingested_at <= March 1`. A query for "what changed last week" needs `ingested_at`, not `published_at`.

### 8.2 As-of queries

```sql
WHERE effective_from <= $1
  AND (effective_to IS NULL OR effective_to > $1)
  AND deleted_at IS NULL
```

Use half-open intervals `[from, to)` to avoid gaps and overlaps. Store `timestamptz` in UTC; convert for display only.

### 8.3 Time zones

A date filter on a `timestamptz` column is a range in UTC. "March 1 in Berlin" is not "March 1 in UTC". If the product means a local day, compute the UTC bounds in the application and pass them as explicit timestamps. The lab's fixture uses `date` objects to keep the example simple; production should be explicit about the zone.

### 8.4 Soft deletes

`deleted_at IS NULL` must be in every query and in every partial index. A soft-deleted row that still has an embedding will be returned unless the predicate excludes it. If deletions are frequent, the index accumulates dead weight; reindex or use partitions.

### 8.5 Versions and duplicates

When a document is re-ingested, old chunks may still be in the index. Filter on `version = latest` or mark old chunks `superseded_at`. The lab's fixture does not model versions; Project 1 does (`index_state`, `chunk_version`).

---

## 9. Failure modes and mitigations

| Failure | Symptom | Mitigation |
|---|---|---|
| Post-filter underfill | Fewer than `k` rows; empty for selective filters | Pre-filter or filter-aware traversal |
| Cross-tenant leak | Results from another tenant | Mandatory tenant predicate + RLS |
| Missing `NULL` handling | `ne` excludes rows with no value | Explicit `IS DISTINCT FROM` / `exists` |
| Type mismatch | Filter works in Python, not in SQL | Typed columns; normalise at boundary |
| Unindexed filter | Slow query, sequential scan | B-tree/GIN/label index |
| Stale index | Deleted/updated rows returned | Partial index, reindex, version filter |
| Over-filtering | No results for valid questions | Relax optional filters; measure empty rate |
| Under-filtering | Irrelevant or unauthorized context | Tighten scope; audit predicates |
| Pagination duplicates | Same row on multiple pages | Stable sort key + cursor; filter before paginate |
| Filter/ANN correlation | Recall collapses for some queries | Measure per filter; raise budget; pre-filter |
| RLS bypass | Admin/background job sees all | `FORCE ROW LEVEL SECURITY`; service roles |
| JSONB type drift | Cast errors at query time | Typed columns; schema validation |
| Timezone bug | Off-by-one-day results | UTC storage; explicit bounds |
| Cache key omits tenant | Cached result served across tenants | Include tenant + filter hash in cache key |

### 9.1 The empty-result trap

A selective filter legitimately returns zero rows. The product must distinguish:

- **No eligible evidence** (the corpus has nothing for this scope) → abstain with a clear message.
- **Eligible evidence exists but retrieval missed it** → a retrieval bug.
- **The filter is too strict** (e.g. date range excludes everything) → a product/UI issue.

Logging `eligible_count` separately from `returned_count` is how you tell these apart. The lab prints both.

### 9.2 The "filter as a relevance boost" trap

Some teams add a filter as a soft boost ("prefer this tenant") rather than a hard constraint. That is not a filter; it is a ranking feature. It is acceptable for routing (`doc_type = guide` preferred) and unacceptable for scope (`tenant_id`). Do not let a boost masquerade as a permission check.

### 9.3 The "filter in the prompt" trap

Putting "only use documents from tenant acme" in the system prompt is not a filter. The model can ignore it, and the retrieved context may already contain other tenants' data. Scope must be enforced before the model sees anything.

---

## 10. Measuring filtered retrieval

### 10.1 Metrics

| Metric | Definition | Target |
|---|---|---|
| `scope_violations` | Results outside the requested scope | 0 |
| `eligible_count` | Rows passing the predicate | Diagnostic |
| `returned_count` | Rows returned | `min(k, eligible)` |
| `shortfall_rate` | Fraction of queries returning < `min(k, eligible)` | Near 0 |
| `recall@k` | Answer chunks in the filtered top-k / all answer chunks | Compare to exact pre-filter |
| `empty_rate` | Fraction of queries with zero results | Explain every spike |
| `scanned_candidates` | Candidates examined | Within latency budget |
| `p50/p95/p99 latency` | Per filter selectivity bucket | Budget |
| `filter_cache_hit` | If you cache filtered results | High, but tenant-safe |

### 10.2 Stratify by selectivity

Aggregate recall hides the failure. Report metrics in selectivity buckets (`s > 0.5`, `0.1–0.5`, `0.01–0.1`, `< 0.01`). Post-filter looks fine on the first bucket and catastrophic on the last.

### 10.3 Compare against the exact baseline

The exact pre-filter is the ground truth. Run it offline on a sample, compute the overlap with the production strategy, and alert when overlap drops. This is the only way to know whether the ANN shortcut is still safe after a corpus change.

### 10.4 Test the predicate, not just the search

Unit-test the predicate compiler against the database:

- Same filter → same rows in Python and SQL.
- `NULL` behavior matches.
- Date boundaries are inclusive/exclusive as documented.
- Array overlap matches set semantics.
- Hostile values are parameterised.

The lab's tests cover the first four; the hostile-value test covers injection.

### 10.5 Load-test the selective case

Most load tests use broad queries. The production failure happens on the 1% filter. Generate a query mix with realistic selectivity and measure p95/p99, not just the mean.

---

## 11. Production checklist

### 11.1 Query path

- [ ] Every query carries a tenant predicate; the query builder rejects queries without one.
- [ ] ACL predicates use set overlap, not string equality.
- [ ] Soft-delete and version predicates are mandatory, not optional.
- [ ] The filter is part of the same SQL statement as the vector search.
- [ ] The filter is compiled from a validated AST; values are parameters; identifiers are allowlisted.
- [ ] The result count is checked against `min(k, eligible)`; underfill is logged.
- [ ] Pagination uses a stable cursor and filters before paginating.
- [ ] Cache keys include tenant, ACL, filter hash, and index version.

### 11.2 Index path

- [ ] Scope fields have B-tree/GIN/label indexes appropriate to the engine.
- [ ] The vector index supports filtered traversal, or the query uses a pre-filter.
- [ ] Partial indexes exist for hot tenants/date ranges.
- [ ] `EXPLAIN (ANALYZE, BUFFERS)` confirms the filter runs before/with the vector scan.
- [ ] Statistics are fresh after bulk ingest.
- [ ] Deleted rows are excluded by a partial index or reindexed away.

### 11.3 Security path

- [ ] RLS enabled and forced; application role is not the table owner.
- [ ] `SET LOCAL app.tenant_id` per transaction; pooling resets it.
- [ ] Background jobs use an explicit service role with an audit trail.
- [ ] No fallback to unscoped results on empty.
- [ ] Access logs record the filter hash and eligible count, not the raw token.
- [ ] Penetration test includes a cross-tenant query attempt.

### 11.4 Operations

- [ ] Monitor empty-rate and shortfall-rate by tenant and filter.
- [ ] Alert on scope violations (should be zero).
- [ ] Re-run the exact-vs-ANN overlap check after corpus or index changes.
- [ ] Document the selectivity of each production filter.
- [ ] Keep a small gold set per tenant/filter combination.

---

## 12. How this lands in Project 1

Project 1 (`phase-03-embeddings-rag/project-01-rag-service`) already has the right shape:

- `db/migrations/001_init.sql` defines typed metadata columns (`tenant_id`, `source`, `published_at`, `doc_type`, `sensitivity`) rather than a JSONB blob.
- `src/sourceline/domain/validation.py` validates filter inputs at the API boundary.
- `src/sourceline/persistence/sql.py` builds parameterised queries; the filter is part of the SQL statement, not a Python post-pass.
- `src/sourceline/services/query.py` applies the profile guard and the tenant/ACL predicate before retrieval.
- `tests/integration/test_retrieval_filters.py` checks that a filtered query returns only in-scope rows, including the empty case.

The Phase 4 upgrade is the filter-aware index path: pgvector iterative scans for selective filters, partial indexes for hot tenants, and a measurement harness that compares filtered ANN recall against exact pre-filter on a sample. Topic 34c adds the metadata that makes those filters possible; Topic 33 is the query side.

---

## 13. Exercises

1. **Reproduce the post-filter failure at scale.** Generate 100,000 synthetic chunks with a 1% tenant. Compare post-filter, overscan at 8×, pre-filter, and filtered traversal on 200 queries. Plot returned-count distribution and p95 latency.
2. **Add a `between` operator** to the AST and compile it to `BETWEEN` (inclusive) and to a half-open range. Test the boundary dates.
3. **Model correlated filters.** Make the target tenant's chunks rank lower than average for half the queries. Recompute `candidate_budget` and show that the independent model underestimates.
4. **Implement pagination** with a stable `(score, chunk_id)` cursor. Show why offset pagination over a post-filtered list is broken.
5. **Add a partial-index planner.** Given a filter AST, decide whether a partial index exists and whether the planner would use it. Test with `EXPLAIN`.
6. **Write an RLS integration test** that sets `app.tenant_id` to tenant A and attempts to read tenant B's rows. It must return zero rows.
7. **Measure the cost of `FORCE ROW LEVEL SECURITY`** on a 1-million-row table with and without the policy.
8. **Add a filter cache** keyed by `(tenant, acl_hash, filter_hash, query_hash, index_version)` and prove it cannot serve a cross-tenant result.

---

## 14. Syllabus mapping

| Syllabus checkbox | Where this note covers it |
|---|---|
| Pre-filter vs post-filter semantics in ANN search | §3 (four strategies, measured table), §5 (index interactions) |
| date / source / tenant / permission scoping | §6 (tenancy/ACL), §7 (schema), §8 (time) |
| The cheapest accuracy win teams reach for last | §3.3 (pre-filter), §11 (checklist) |
| Filter × index interaction gotchas | §5.6 (gotcha table), §9 (failure modes) |

---

## 15. Sources and what was taken from each

### ParadeDB — Hybrid Search in PostgreSQL: The Missing Manual

Used for:

- The single-index architecture: BM25, vectors, and filterable columns in one `USING paradedb` index.
- The claim that filters can be applied **before** scoring vectors as of v0.27.0.
- The BM25 explanation (TF, IDF, length normalization) and the `|||` / `pdb.score` syntax.
- The RRF formula and the SQL CTE pattern (`fulltext`, `semantic`, `rrf`) used in Topic 30.
- The warning that PostgreSQL's native `ts_rank` lacks global corpus statistics.
- The `LIMIT 20` per ranker guidance for fusion.
- The label/column filtering examples that inform §5.2.

### pgvectorscale — README

Used for:

- StreamingDiskANN as a DiskANN-inspired index on pgvector.
- Statistical binary quantization and the 28× p95 / 16× throughput benchmark claim (quoted as the project's claim, not independently verified here).
- **Label-based filtered vector search** based on Microsoft's Filtered DiskANN, with `smallint[]` labels declared in the index and the `&&` overlap operator.
- The explicit statement that arbitrary `WHERE` clauses are **post-filtered** after the vector search.
- The `diskann.query_search_list_size` and `diskann.query_rescore` tuning knobs.
- The label-definition table pattern for giving integer labels semantic meaning.
- The note that relaxed ordering can return slightly out-of-order distances and the `MATERIALIZED` CTE workaround.

### The implementation

`implementation/metadata_filter.py` is the source for the predicate semantics, the four execution strategies, the measured table, the binomial sizing, and the production SQL. `implementation/metadata_filter_cmd_output.txt` is the recorded run. `implementation/test_metadata_filter.py` contains 32 tests covering NULL semantics, operators, SQL parameterisation, tenant guards, underfill, budgets, and RLS SQL.

---

## 16. One-paragraph summary

Metadata filtering is a scope constraint, and the only correct definition is: compute the eligible set first, then rank within it. Post-filtering a top-k list violates that definition; on the lab fixture it returns 1.33 rows on average, zero rows on two of six queries, and recall 0.508, while pre-filtering returns every achievable row with recall 1.000. Overscan is a probabilistic patch whose required width is `candidate_budget(k, s, 0.95)` — 28 candidates at 50% selectivity, 311 at 5%, 1,568 at 1% — and it still cannot guarantee a result. Filter-aware ANN traversal preserves the eligible set but can degrade to a full scan when the filter is selective and the index does not know about it; pgvector iterative scans, ParadeDB's single index, and pgvectorscale's label-filtered DiskANN are three production answers. Scope must be enforced twice: a mandatory tenant predicate in the query builder and row-level security in the database. Dates need explicit event/published/ingested/deleted semantics and half-open as-of intervals. The cheapest accuracy win is the one teams reach for last: put the predicate in the query, index the fields it uses, and measure returned-versus-eligible instead of pretending an empty result is a ranking problem.
