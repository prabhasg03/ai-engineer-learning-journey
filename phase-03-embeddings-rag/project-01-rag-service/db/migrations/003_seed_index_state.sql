-- Bootstrap the single index_state row.
--
-- The seed uses the documented default profile so a fresh database has a valid readiness row even
-- before the first ingest. It is intentionally `building`, not `ready`: `/v1/ready` must report
-- `index_not_ready` until M3 has actually embedded and verified the corpus.
--
-- A deployment with a different embedding model/dimensions will see `index_profile_mismatch` after
-- ingest updates this row. That is the intended fail-closed behaviour.

INSERT INTO index_state (
    singleton,
    profile_key,
    embedding_model,
    embedding_dimensions,
    chunker_version,
    status,
    built_at,
    source_commit,
    document_count,
    chunk_count
)
VALUES (
    true,
    'markdown-h2-v1|1200|150|text-embedding-3-small|1536',
    'text-embedding-3-small',
    1536,
    'markdown-h2-v1',
    'building',
    NULL,
    NULL,
    0,
    0
)
ON CONFLICT (singleton) DO NOTHING;
