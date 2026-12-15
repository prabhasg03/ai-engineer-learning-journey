"""Named, parameterised SQL constants.

No string interpolation of user values: every statement uses named parameters and
psycopg adapts them. The module is importable without a database connection.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Schema / migrations ledger (created by migrations.py, repeated here for clarity)
# ---------------------------------------------------------------------------

LEDGER_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version     text PRIMARY KEY,
    checksum    text NOT NULL,
    applied_at  timestamptz NOT NULL DEFAULT now()
)
"""

# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------

DOCUMENT_UPSERT = """
INSERT INTO documents (
    doc_id, title, doc_type, phase, topic, source_commit, content_hash,
    byte_size, word_count, chunk_count, profile_key, metadata
)
VALUES (
    %(doc_id)s, %(title)s, %(doc_type)s, %(phase)s, %(topic)s,
    %(source_commit)s, %(content_hash)s, %(byte_size)s, %(word_count)s,
    %(chunk_count)s, %(profile_key)s, %(metadata)s
)
ON CONFLICT (doc_id) DO UPDATE SET
    title = EXCLUDED.title,
    doc_type = EXCLUDED.doc_type,
    phase = EXCLUDED.phase,
    topic = EXCLUDED.topic,
    source_commit = EXCLUDED.source_commit,
    content_hash = EXCLUDED.content_hash,
    byte_size = EXCLUDED.byte_size,
    word_count = EXCLUDED.word_count,
    chunk_count = EXCLUDED.chunk_count,
    profile_key = EXCLUDED.profile_key,
    metadata = EXCLUDED.metadata,
    indexed_at = now()
"""

DOCUMENT_BY_ID = """
SELECT doc_id, title, doc_type, phase, topic, source_commit, content_hash,
       byte_size, word_count, chunk_count, profile_key, indexed_at, metadata
FROM documents
WHERE doc_id = %(doc_id)s
"""

DOCUMENTS_ALL = """
SELECT doc_id, title, doc_type, phase, topic, source_commit, content_hash,
       byte_size, word_count, chunk_count, profile_key, indexed_at, metadata
FROM documents
ORDER BY doc_id
"""

DOCUMENTS_BY_FILTER = """
SELECT doc_id, title, doc_type, phase, topic, source_commit, content_hash,
       byte_size, word_count, chunk_count, profile_key, indexed_at, metadata
FROM documents
WHERE (%(phase)s::smallint IS NULL OR phase = %(phase)s::smallint)
  AND (%(topic)s::smallint IS NULL OR topic = %(topic)s::smallint)
  AND (%(doc_type)s::text IS NULL OR doc_type = %(doc_type)s::text)
  AND (%(path_prefix)s::text IS NULL OR doc_id LIKE %(path_prefix)s::text || '%%')
ORDER BY doc_id
"""

DOCUMENT_DELETE = "DELETE FROM documents WHERE doc_id = %(doc_id)s"

DOCUMENT_COUNT = "SELECT count(*) FROM documents"

# Uploaded PDFs live under the reserved ``uploads/`` doc-id prefix, so the existing
# ``path_prefix`` filter scopes queries to them without any dedicated SQL branch.
DOCUMENTS_UPLOADS = """
SELECT doc_id, title, doc_type, phase, topic, source_commit, content_hash,
       byte_size, word_count, chunk_count, profile_key, indexed_at, metadata
FROM documents
WHERE starts_with(doc_id, 'uploads/')
ORDER BY indexed_at DESC, doc_id
"""

# ---------------------------------------------------------------------------
# Chunks
# ---------------------------------------------------------------------------

CHUNK_UPSERT = """
INSERT INTO chunks (
    chunk_id, chunk_key, doc_id, ordinal, heading_path, content, content_hash,
    token_count, char_count, start_line, end_line, embedding,
    embedding_model, embedding_dimensions, profile_key, chunker_version
)
VALUES (
    %(chunk_id)s, %(chunk_key)s, %(doc_id)s, %(ordinal)s, %(heading_path)s,
    %(content)s, %(content_hash)s, %(token_count)s, %(char_count)s,
    %(start_line)s, %(end_line)s, %(embedding)s, %(embedding_model)s,
    %(embedding_dimensions)s, %(profile_key)s, %(chunker_version)s
)
ON CONFLICT (chunk_id) DO UPDATE SET
    chunk_key = EXCLUDED.chunk_key,
    ordinal = EXCLUDED.ordinal,
    heading_path = EXCLUDED.heading_path,
    start_line = EXCLUDED.start_line,
    end_line = EXCLUDED.end_line,
    content = EXCLUDED.content,
    content_hash = EXCLUDED.content_hash,
    token_count = EXCLUDED.token_count,
    char_count = EXCLUDED.char_count,
    profile_key = EXCLUDED.profile_key,
    chunker_version = EXCLUDED.chunker_version,
    indexed_at = now()
"""

CHUNKS_BY_DOC = """
SELECT chunk_id, chunk_key, ordinal, heading_path, content_hash,
       start_line, end_line, token_count, char_count, content,
       embedding, embedding_model, embedding_dimensions, profile_key
FROM chunks
WHERE doc_id = %(doc_id)s
ORDER BY ordinal
"""

CHUNK_DELETE_DOC = "DELETE FROM chunks WHERE doc_id = %(doc_id)s"

CHUNK_DELETE_STALE = """
DELETE FROM chunks
WHERE doc_id = %(doc_id)s
  AND chunk_id <> ALL(%(keep)s::text[])
"""

CHUNK_DELETE_OTHER_PROFILES = """
DELETE FROM chunks
WHERE profile_key <> %(profile_key)s
"""

DOCUMENT_DELETE_OTHER_PROFILES = """
DELETE FROM documents
WHERE profile_key <> %(profile_key)s
"""

CHUNK_RESOLVE = """
SELECT chunk_id, doc_id, heading_path, content, start_line, end_line,
       content_hash, profile_key, token_count
FROM chunks
WHERE chunk_id = ANY(%(ids)s::text[])
ORDER BY array_position(%(ids)s::text[], chunk_id)
"""

CHUNKS_BY_IDS = """
SELECT chunk_id, doc_id, heading_path, content, start_line, end_line,
       content_hash, profile_key, token_count, embedding
FROM chunks
WHERE chunk_id = ANY(%(ids)s::text[])
"""

CHUNK_COUNT = "SELECT count(*) FROM chunks"

CHUNK_EMBEDDING_FOR_QUERY_FILTER = """
SELECT c.chunk_id, c.doc_id, c.heading_path, c.start_line, c.end_line,
       c.token_count, 1 - (c.embedding <=> %(vector)s::vector) AS score
FROM chunks c
JOIN documents d USING (doc_id)
WHERE c.profile_key = %(profile_key)s
  AND (%(phase)s::smallint IS NULL OR d.phase = %(phase)s::smallint)
  AND (%(topic)s::smallint IS NULL OR d.topic = %(topic)s::smallint)
  AND (%(doc_type)s::text IS NULL OR d.doc_type = %(doc_type)s::text)
  AND (%(path_prefix)s::text IS NULL OR c.doc_id LIKE %(path_prefix)s::text || '%%')
ORDER BY c.embedding <=> %(vector)s::vector, c.chunk_id
LIMIT %(candidate_k)s
"""

LEXICAL_FALLBACK = """
SELECT c.chunk_id, c.doc_id, c.heading_path, c.start_line, c.end_line,
       c.token_count, c.content, c.profile_key,
       ts_rank_cd(to_tsvector('english', c.content),
                  websearch_to_tsquery('english', %(query)s)) AS score
FROM chunks c
JOIN documents d USING (doc_id)
WHERE c.profile_key = %(profile_key)s
  AND (%(phase)s::smallint IS NULL OR d.phase = %(phase)s::smallint)
  AND (%(topic)s::smallint IS NULL OR d.topic = %(topic)s::smallint)
  AND (%(doc_type)s::text IS NULL OR d.doc_type = %(doc_type)s::text)
  AND (%(path_prefix)s::text IS NULL OR c.doc_id LIKE %(path_prefix)s::text || '%%')
  AND websearch_to_tsquery('english', %(query)s) @@ to_tsvector('english', c.content)
ORDER BY score DESC, c.chunk_id
LIMIT %(candidate_k)s
"""

# A summary question is not a keyword lookup: it wants the document's opening
# sections. Fetching by position is the only deterministic way to guarantee the
# title/summary chunk is in the prompt for a scoped overview.
CHUNKS_OPENING_FOR_FILTER = """
SELECT c.chunk_id, c.doc_id, c.heading_path, c.start_line, c.end_line,
       c.token_count, c.content, c.content_hash
FROM chunks c
JOIN documents d USING (doc_id)
WHERE c.profile_key = %(profile_key)s
  AND (%(phase)s::smallint IS NULL OR d.phase = %(phase)s::smallint)
  AND (%(topic)s::smallint IS NULL OR d.topic = %(topic)s::smallint)
  AND (%(doc_type)s::text IS NULL OR d.doc_type = %(doc_type)s::text)
  AND (%(path_prefix)s::text IS NULL OR c.doc_id LIKE %(path_prefix)s::text || '%%')
ORDER BY c.doc_id, c.ordinal
LIMIT %(limit)s
"""

# ---------------------------------------------------------------------------
# Index state
# ---------------------------------------------------------------------------

INDEX_STATE_ROW = """
SELECT profile_key, embedding_model, embedding_dimensions, chunker_version,
       status, built_at, source_commit, document_count, chunk_count
FROM index_state
WHERE singleton = true
"""

INDEX_STATE_UPSERT = """
INSERT INTO index_state (
    singleton, profile_key, embedding_model, embedding_dimensions,
    chunker_version, status, built_at, source_commit,
    document_count, chunk_count, updated_at
)
VALUES (
    true, %(profile_key)s, %(embedding_model)s, %(embedding_dimensions)s,
    %(chunker_version)s, %(status)s, %(built_at)s, %(source_commit)s,
    %(document_count)s, %(chunk_count)s, now()
)
ON CONFLICT (singleton) DO UPDATE SET
    profile_key = EXCLUDED.profile_key,
    embedding_model = EXCLUDED.embedding_model,
    embedding_dimensions = EXCLUDED.embedding_dimensions,
    chunker_version = EXCLUDED.chunker_version,
    status = EXCLUDED.status,
    built_at = EXCLUDED.built_at,
    source_commit = EXCLUDED.source_commit,
    document_count = EXCLUDED.document_count,
    chunk_count = EXCLUDED.chunk_count,
    updated_at = now()
"""

# ---------------------------------------------------------------------------
# Ingest runs
# ---------------------------------------------------------------------------

INGEST_RUN_INSERT = """
INSERT INTO ingest_runs (
    run_id, mode, trigger, status, profile_key, source_commit, stats
)
VALUES (
    %(run_id)s, %(mode)s, %(trigger)s, %(status)s, %(profile_key)s,
    %(source_commit)s, %(stats)s::jsonb
)
RETURNING run_id
"""

INGEST_RUN_UPDATE = """
UPDATE ingest_runs
SET status = %(status)s,
    finished_at = now(),
    stats = %(stats)s::jsonb,
    error_code = %(error_code)s,
    error_message = %(error_message)s
WHERE run_id = %(run_id)s
"""

INGEST_RUN_BY_ID = """
SELECT run_id, mode, trigger, status, started_at, finished_at, profile_key,
       source_commit, stats, error_code, error_message
FROM ingest_runs
WHERE run_id = %(run_id)s
"""

# ---------------------------------------------------------------------------
# Query logs
# ---------------------------------------------------------------------------

QUERY_LOG_INSERT = """
INSERT INTO query_logs (
    request_id, question_sha256, question_redacted, filters, retrieved,
    prompted, cited, answer_sha256, answer_redacted, abstained,
    abstention_reason, grounded, degraded, top_score, embed_ms, retrieve_ms,
    assemble_ms, generate_ms, validate_ms, total_ms, prompt_tokens,
    completion_tokens, model, profile_key, error_code
)
VALUES (
    %(request_id)s, %(question_sha256)s, %(question_redacted)s,
    %(filters)s::jsonb, %(retrieved)s::jsonb, %(prompted)s::jsonb,
    %(cited)s::jsonb, %(answer_sha256)s, %(answer_redacted)s, %(abstained)s,
    %(abstention_reason)s, %(grounded)s, %(degraded)s::jsonb, %(top_score)s,
    %(embed_ms)s, %(retrieve_ms)s, %(assemble_ms)s, %(generate_ms)s,
    %(validate_ms)s, %(total_ms)s, %(prompt_tokens)s, %(completion_tokens)s,
    %(model)s, %(profile_key)s, %(error_code)s
)
RETURNING id
"""

# ---------------------------------------------------------------------------
# Idempotency keys
# ---------------------------------------------------------------------------

IDEMPOTENCY_INSERT = """
INSERT INTO idempotency_keys (
    key, endpoint, request_hash, response_status, response_body, run_id,
    expires_at
)
VALUES (
    %(key)s, %(endpoint)s, %(request_hash)s, %(response_status)s,
    %(response_body)s::jsonb, %(run_id)s, %(expires_at)s
)
ON CONFLICT (key) DO NOTHING
"""

IDEMPOTENCY_LOOKUP = """
SELECT response_status, response_body
FROM idempotency_keys
WHERE key = %(key)s AND expires_at > now()
"""

IDEMPOTENCY_EXPIRE = """
DELETE FROM idempotency_keys
WHERE expires_at < now()
"""

# ---------------------------------------------------------------------------
# Maintenance / retention
# ---------------------------------------------------------------------------

RETENTION_QUERY_LOGS = """
DELETE FROM query_logs
WHERE created_at < now() - %(interval)s
"""

RETENTION_INGEST_RUNS = """
DELETE FROM ingest_runs
WHERE created_at < now() - %(interval)s
"""


__all__ = [
    "LEDGER_SQL",
    "DOCUMENT_UPSERT",
    "DOCUMENT_BY_ID",
    "DOCUMENTS_ALL",
    "DOCUMENTS_BY_FILTER",
    "DOCUMENT_DELETE",
    "DOCUMENT_COUNT",
    "DOCUMENTS_UPLOADS",
    "CHUNK_UPSERT",
    "CHUNKS_BY_DOC",
    "CHUNK_DELETE_DOC",
    "CHUNK_DELETE_STALE",
    "CHUNK_DELETE_OTHER_PROFILES",
    "DOCUMENT_DELETE_OTHER_PROFILES",
    "CHUNK_RESOLVE",
    "CHUNKS_BY_IDS",
    "CHUNK_COUNT",
    "CHUNK_EMBEDDING_FOR_QUERY_FILTER",
    "LEXICAL_FALLBACK",
    "CHUNKS_OPENING_FOR_FILTER",
    "INDEX_STATE_ROW",
    "INDEX_STATE_UPSERT",
    "INGEST_RUN_INSERT",
    "INGEST_RUN_UPDATE",
    "INGEST_RUN_BY_ID",
    "QUERY_LOG_INSERT",
    "IDEMPOTENCY_INSERT",
    "IDEMPOTENCY_LOOKUP",
    "IDEMPOTENCY_EXPIRE",
    "RETENTION_QUERY_LOGS",
    "RETENTION_INGEST_RUNS",
]
