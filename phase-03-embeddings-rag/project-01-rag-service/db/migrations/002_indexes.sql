-- Sourceline v1 indexes.
-- Source of truth: docs/data-model.md §3.

-- Primary retrieval index. Cosine distance (<=>) matches the embedding contract.
CREATE INDEX chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- Lexical fallback only (embedding-provider outage), not the primary ranker.
CREATE INDEX chunks_content_fts
    ON chunks USING gin (to_tsvector('english', content));

-- Ordering, diff, and detail lookups.
CREATE INDEX chunks_doc_ordinal ON chunks (doc_id, ordinal);
CREATE INDEX chunks_profile_key ON chunks (profile_key);

-- Filters are applied through documents.
CREATE INDEX documents_phase_topic_type ON documents (phase, topic, doc_type);
CREATE INDEX documents_profile_key ON documents (profile_key);

-- Operations.
CREATE INDEX ingest_runs_started_at ON ingest_runs (started_at DESC);
CREATE INDEX query_logs_created_at ON query_logs (created_at DESC);
CREATE INDEX idempotency_keys_expires_at ON idempotency_keys (expires_at);
