-- Sourceline v1 initial schema.
-- Source of truth: docs/data-model.md §2. If this file and the document disagree, fix both.
--
-- Applied by `python -m sourceline.migrate`. The runner owns the schema_migrations ledger and the
-- advisory lock; this file creates the ledger defensively so a fresh database can bootstrap.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS schema_migrations (
    version     text PRIMARY KEY,
    checksum    text NOT NULL,
    applied_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE documents (
    doc_id          text PRIMARY KEY,
    title           text NOT NULL,
    doc_type        text NOT NULL
                    CHECK (doc_type IN ('notes', 'meta', 'readme', 'other')),
    phase           smallint
                    CHECK (phase IS NULL OR phase BETWEEN 1 AND 4),
    topic           smallint
                    CHECK (topic IS NULL OR topic BETWEEN 1 AND 64),
    source_commit   text,
    content_hash    char(64) NOT NULL,
    byte_size       integer NOT NULL CHECK (byte_size >= 0),
    word_count      integer NOT NULL CHECK (word_count >= 0),
    chunk_count     integer NOT NULL DEFAULT 0 CHECK (chunk_count >= 0),
    profile_key     text NOT NULL,
    indexed_at      timestamptz NOT NULL DEFAULT now(),
    metadata        jsonb NOT NULL DEFAULT '{}'::jsonb,

    CONSTRAINT documents_doc_id_is_posix_path
        CHECK (doc_id <> '' AND doc_id !~ '\\' AND doc_id !~ '(^|/)\.\.(/|$)')
);

CREATE TABLE chunks (
    chunk_id              text PRIMARY KEY,
    chunk_key             text NOT NULL,
    doc_id                text NOT NULL
                          REFERENCES documents(doc_id) ON DELETE CASCADE,
    ordinal               integer NOT NULL CHECK (ordinal >= 0),
    heading_path          text NOT NULL,
    content               text NOT NULL CHECK (content <> ''),
    content_hash          char(64) NOT NULL,
    token_count           integer NOT NULL CHECK (token_count > 0),
    char_count            integer NOT NULL CHECK (char_count > 0),
    start_line            integer NOT NULL CHECK (start_line >= 1),
    end_line              integer NOT NULL CHECK (end_line >= start_line),
    embedding             vector(1536) NOT NULL,
    embedding_model       text NOT NULL,
    embedding_dimensions  smallint NOT NULL CHECK (embedding_dimensions = 1536),
    profile_key           text NOT NULL,
    chunker_version       text NOT NULL,
    indexed_at            timestamptz NOT NULL DEFAULT now(),
    metadata              jsonb NOT NULL DEFAULT '{}'::jsonb,

    CONSTRAINT chunks_unique_position UNIQUE (doc_id, ordinal),
    CONSTRAINT chunks_unique_key UNIQUE (doc_id, chunk_key)
);

CREATE TABLE index_state (
    singleton             boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    profile_key           text NOT NULL,
    embedding_model       text NOT NULL,
    embedding_dimensions  smallint NOT NULL,
    chunker_version       text NOT NULL,
    status                text NOT NULL
                          CHECK (status IN ('building', 'ready', 'failed')),
    built_at              timestamptz,
    source_commit         text,
    document_count        integer NOT NULL DEFAULT 0,
    chunk_count           integer NOT NULL DEFAULT 0,
    updated_at            timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE ingest_runs (
    run_id          text PRIMARY KEY,
    mode            text NOT NULL CHECK (mode IN ('changed', 'full', 'dry_run')),
    trigger         text NOT NULL CHECK (trigger IN ('cli', 'admin')),
    status          text NOT NULL
                    CHECK (status IN ('queued', 'running', 'success', 'partial', 'failed', 'skipped')),
    started_at      timestamptz NOT NULL DEFAULT now(),
    finished_at     timestamptz,
    profile_key     text NOT NULL,
    source_commit   text,
    stats           jsonb NOT NULL DEFAULT '{}'::jsonb,
    error_code      text,
    error_message   text,

    CONSTRAINT ingest_runs_finished_after_start
        CHECK (finished_at IS NULL OR finished_at >= started_at)
);

CREATE TABLE query_logs (
    id                  bigserial PRIMARY KEY,
    request_id          text NOT NULL UNIQUE,
    question_sha256     char(64) NOT NULL,
    question_redacted   text,
    filters             jsonb NOT NULL DEFAULT '{}'::jsonb,
    retrieved           jsonb NOT NULL DEFAULT '[]'::jsonb,
    prompted            jsonb NOT NULL DEFAULT '[]'::jsonb,
    cited               jsonb NOT NULL DEFAULT '[]'::jsonb,
    answer_sha256       char(64),
    answer_redacted     text,
    abstained           boolean NOT NULL,
    abstention_reason   text,
    grounded            boolean,
    degraded            jsonb,
    top_score           real,
    embed_ms            integer,
    retrieve_ms         integer,
    assemble_ms         integer,
    generate_ms         integer,
    validate_ms         integer,
    total_ms            integer,
    prompt_tokens       integer,
    completion_tokens   integer,
    model                text,
    profile_key         text,
    error_code          text,
    created_at          timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE idempotency_keys (
    key              text PRIMARY KEY,
    endpoint         text NOT NULL,
    request_hash     char(64) NOT NULL,
    response_status  smallint NOT NULL,
    response_body    jsonb NOT NULL,
    run_id           text,
    created_at       timestamptz NOT NULL DEFAULT now(),
    expires_at       timestamptz NOT NULL,

    CONSTRAINT idempotency_keys_expiry_after_creation
        CHECK (expires_at > created_at)
);
