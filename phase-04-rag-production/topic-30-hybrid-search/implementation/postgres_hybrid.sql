-- ============================================================================
-- Topic 30 - Hybrid search in PostgreSQL: BM25 + pgvector + RRF
-- ============================================================================
-- Reference SQL, not executed by the offline test suite. It is written to be
-- pasted into a ParadeDB Postgres (pg_search + pgvector) or a stock Postgres
-- with pgvector plus the native-tsvector fallback at the bottom.
--
-- Sources:
--   https://www.paradedb.com/blog/hybrid-search-in-postgresql-the-missing-manual
--   https://www.elastic.co/search-labs/blog/hybrid-search-elasticsearch
--
-- The application passes three bind parameters:
--   :'q'          the raw query text
--   :'qv'         the query embedding, e.g. '[0.01,0.02,...]'
--   :candidates   how many rows each retriever contributes to fusion (20-100)
--   :k            RRF damping constant (60 is the usual default)
--
-- Never build :'qv' or :'q' by string concatenation. Bind them.
-- ============================================================================

CREATE EXTENSION IF NOT EXISTS pg_search;   -- BM25 index + pdb.score()
CREATE EXTENSION IF NOT EXISTS vector;      -- pgvector types + operators

-- ----------------------------------------------------------------------------
-- 1. Schema
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS documents (
    id          BIGSERIAL PRIMARY KEY,
    title       TEXT NOT NULL,
    content     TEXT NOT NULL,
    -- Keep the embedding dimension identical to the model that produced it.
    -- 1536 is text-embedding-3-small; do not mix models in one column.
    embedding   vector(1536),
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    view_count  BIGINT NOT NULL DEFAULT 0
);

-- ----------------------------------------------------------------------------
-- 2. Lexical index: real BM25 with global corpus statistics
-- ----------------------------------------------------------------------------
-- pg_search keeps its own corpus statistics inside the index. That is the
-- difference from ts_rank, which scores each row in isolation and therefore
-- cannot know whether a term is rare across the whole corpus.
CREATE INDEX IF NOT EXISTS documents_bm25_idx ON documents
USING paradedb (
    id,
    title::pdb.simple('stemmer=english'),
    content::pdb.simple('stemmer=english')
)
WITH (key_field = id);

-- Exact identifier lookup. `|||` is disjunction; `&&&` is conjunction, and
-- `###` is phrase matching. Boost the title because it is a strong prior.
--
--   SELECT id, title, pdb.score(id) AS bm25_score
--   FROM documents
--   WHERE title ||| :'q'::boost(2) OR content ||| :'q'
--   ORDER BY bm25_score DESC
--   LIMIT :candidates;
--
-- For "ERR_42P01" the tokenizer may split punctuation. If exact codes matter,
-- add a normalized `code` column and a second index with `pdb.ngram` or an
-- exact btree index; do not assume the English stemmer preserves the token.

-- ----------------------------------------------------------------------------
-- 3. Dense index: HNSW over cosine distance
-- ----------------------------------------------------------------------------
CREATE INDEX IF NOT EXISTS documents_hnsw_idx ON documents
USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);

-- Runtime recall/speed knob. Set it per session or per transaction; raising
-- it improves recall and costs latency. Measure with your own queries.
--   SET LOCAL hnsw.ef_search = 100;
--
--   SELECT id, title, 1 - (embedding <=> :'qv'::vector) AS similarity
--   FROM documents
--   WHERE embedding IS NOT NULL
--   ORDER BY embedding <=> :'qv'::vector
--   LIMIT :candidates;

-- ----------------------------------------------------------------------------
-- 4. RRF: score(d) = sum_i 1 / (k + rank_i(d))
-- ----------------------------------------------------------------------------
-- RRF uses only ranks, so BM25 scores and cosine similarities never need to
-- share a scale. The two LIMITs are the candidate window: fusion sees only
-- the top candidates from each retriever, which is both cheaper and less
-- noisy than fusing the entire table.
WITH fulltext AS (
    SELECT id,
           ROW_NUMBER() OVER (ORDER BY pdb.score(id) DESC) AS r
    FROM documents
    WHERE title ||| :'q'::boost(2) OR content ||| :'q'
    LIMIT :candidates
),
semantic AS (
    SELECT id,
           ROW_NUMBER() OVER (ORDER BY embedding <=> :'qv'::vector) AS r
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
SELECT d.id,
       d.title,
       SUM(c.s) AS rrf_score,
       COUNT(*) AS lists_matched
FROM contributions AS c
JOIN documents AS d USING (id)
GROUP BY d.id, d.title
ORDER BY rrf_score DESC, d.id
LIMIT 10;

-- Weighted RRF. The weights are a prior about the query mix, not a fact.
-- Tune them on labelled queries and re-tune when the query mix changes.
-- This version favours lexical matching (70/30): appropriate for API docs
-- where users paste codes, error messages, and function names.
--
--   contributions AS (
--       SELECT id, 0.7 / (:k + r) AS s FROM fulltext
--       UNION ALL
--       SELECT id, 0.3 / (:k + r) AS s FROM semantic
--   )

-- ----------------------------------------------------------------------------
-- 5. Convex combination: sum_i w_i * normalise(score_i)
-- ----------------------------------------------------------------------------
-- Use this only when you can calibrate the weights. Min-max normalisation is
-- computed inside each candidate window, so changing :candidates changes every
-- normalised score. That is the fragility RRF avoids.
WITH fulltext AS (
    SELECT id,
           pdb.score(id) AS raw,
           ROW_NUMBER() OVER (ORDER BY pdb.score(id) DESC) AS r
    FROM documents
    WHERE title ||| :'q'::boost(2) OR content ||| :'q'
    LIMIT :candidates
),
semantic AS (
    SELECT id,
           1 - (embedding <=> :'qv'::vector) AS raw,
           ROW_NUMBER() OVER (ORDER BY embedding <=> :'qv'::vector) AS r
    FROM documents
    WHERE embedding IS NOT NULL
    ORDER BY embedding <=> :'qv'::vector
    LIMIT :candidates
),
bounds AS (
    SELECT 'fulltext' AS source, MIN(raw) AS lo, MAX(raw) AS hi FROM fulltext
    UNION ALL
    SELECT 'semantic', MIN(raw), MAX(raw) FROM semantic
),
lex AS (
    SELECT f.id,
           CASE WHEN b.hi = b.lo THEN 1.0
                ELSE (f.raw - b.lo) / (b.hi - b.lo) END AS norm
    FROM fulltext AS f CROSS JOIN bounds AS b
    WHERE b.source = 'fulltext'
),
sem AS (
    SELECT s.id,
           CASE WHEN b.hi = b.lo THEN 1.0
                ELSE (s.raw - b.lo) / (b.hi - b.lo) END AS norm
    FROM semantic AS s CROSS JOIN bounds AS b
    WHERE b.source = 'semantic'
),
combined AS (
    SELECT id, 0.5 * norm AS s FROM lex
    UNION ALL
    SELECT id, 0.5 * norm AS s FROM sem
)
SELECT d.id, d.title, SUM(c.s) AS fused_score
FROM combined AS c
JOIN documents AS d USING (id)
GROUP BY d.id, d.title
ORDER BY fused_score DESC, d.id
LIMIT 10;

-- ----------------------------------------------------------------------------
-- 6. Native-tsvector fallback: no external extension for the lexical half
-- ----------------------------------------------------------------------------
-- This is a real option for small corpora, but know what you give up:
-- ts_rank_cd does not use global document frequency, so a term that appears in
-- 80% of documents is not discounted the way BM25 discounts it. Treat it as a
-- lexical filter with a weak rank, not as BM25.
ALTER TABLE documents
    ADD COLUMN IF NOT EXISTS content_tsv tsvector
    GENERATED ALWAYS AS (
        setweight(to_tsvector('english', coalesce(title, '')), 'A') ||
        setweight(to_tsvector('english', coalesce(content, '')), 'B')
    ) STORED;

CREATE INDEX IF NOT EXISTS documents_tsv_idx
    ON documents USING gin (content_tsv);

WITH fulltext AS (
    SELECT id,
           ts_rank_cd(content_tsv, websearch_to_tsquery('english', :'q')) AS raw,
           ROW_NUMBER() OVER (
               ORDER BY ts_rank_cd(content_tsv, websearch_to_tsquery('english', :'q')) DESC
           ) AS r
    FROM documents
    WHERE content_tsv @@ websearch_to_tsquery('english', :'q')
    LIMIT :candidates
),
semantic AS (
    SELECT id,
           ROW_NUMBER() OVER (ORDER BY embedding <=> :'qv'::vector) AS r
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
SELECT d.id, d.title, SUM(c.s) AS rrf_score
FROM contributions AS c
JOIN documents AS d USING (id)
GROUP BY d.id, d.title
ORDER BY rrf_score DESC, d.id
LIMIT 10;

-- ----------------------------------------------------------------------------
-- 7. Operational checks
-- ----------------------------------------------------------------------------
-- Index usage: confirm the planner is actually using both indexes.
--   EXPLAIN (ANALYZE, BUFFERS)
--   SELECT ... ;
--
-- Recall of the HNSW window: compare the ANN top-N with an exact scan on a
-- sample. If the overlap is poor, raise hnsw.ef_search before changing models.
--
-- Index size and build time:
--   SELECT pg_size_pretty(pg_relation_size('documents_hnsw_idx'));
--   SELECT pg_size_pretty(pg_relation_size('documents_bm25_idx'));
--
-- Reindex after bulk loads. HNSW and BM25 indexes are not free to maintain;
-- measure ingest throughput with the indexes present, not after dropping them.
--
-- Query-family monitoring: log whether each query contained a digit, an exact
-- phrase, or only natural language. A rising share of identifier queries with
-- a falling lexical weight is a signal that the fusion prior is stale.
