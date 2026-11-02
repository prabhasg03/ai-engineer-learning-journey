# Implementation Phases — Sourceline

**Status:** corrected build plan for implementation.
**Canonical source:** [`docs/milestones.md`](milestones.md) defines M0–M9 and its exit criteria. This
document turns that sequence into a phase-by-phase work map: where to start, which files to create or
modify, which blueprint documents to read first, and what must be true before moving on.

If this document and `milestones.md` disagree, `milestones.md` wins; fix this document in the same
change.

---

## 1. Verdict on the proposed phase map

The proposed map is **directionally right but not correct as written**. It preserves the same broad
order as the blueprint, but it renumbers milestones as "Phases 1–9" and then moves required work
later. That creates dependency inversions: later phases need files that the map does not build until
after they are already in use.

### 1.1 What is correct

- The high-level order — foundation, corpus, ingestion, retrieval, answering, API, resilience,
  evaluation, polish — matches `docs/milestones.md`.
- The file names in the proposal mostly match `project_folder_hierarchy.md`.
- The reference documents named for each area are the right documents.

### 1.2 What is wrong

| Proposed phase | Problem | Consequence |
|---|---|---|
| Phase 1 — Foundation | Omits the app factory, request-ID middleware, `/v1/health`, `/v1/ready`, structured logging, Dockerfile, and compose. Those appear in Phase 6/9. | M1's exit criteria cannot be met; the API and container path are built after the services that depend on them. |
| Phase 2 — Corpus/chunker | Omits `domain/tokens.py`, manifest-schema validation, and `scripts/build_corpus_snapshot.py`. | M2's exit criteria cannot be met; token accounting and the container corpus path arrive late. |
| Phase 3 — Ingestion | Omits the resilience primitives (classifier, retry, `Retry-After`, deadline) that ingestion needs. | M3 would either duplicate retry code or call providers without the documented failure semantics. |
| Phase 4 — Retrieval | Puts `domain/tokens.py` here; it is an M2 deliverable. Omits the profile guard, query-embedding path, and deterministic tie-break. | Retrieval is built on a missing token contract and can query the wrong profile. |
| Phase 5 — Answering | Mostly aligned, but omits the one-repair structured-output path, the citation truth table, and the pre/post abstention split. | The "answered vs abstained" contract is incomplete. |
| Phase 6 — API/UI | Repeats health/ready from M1 and omits `/v1/stats`, document/citation routes, auth, and the shared error envelope. | Duplicated endpoints and inconsistent errors. |
| Phase 7 — Resilience | Places resilience after the API, although M3 ingestion already needs retry/classification/deadline. | Ingestion and query paths are written twice or left unsafe. |
| Phase 8 — Evaluation | Places evaluation after all implementation. M4 needs a recall baseline; M8 turns it into a full harness. | Retrieval is tuned without a baseline, which the milestones explicitly forbid. |
| Phase 9 — Observability/containers | Places logging, metrics, Docker, and CI at the end, although M1 requires logging and Docker. | Reviewers cannot run the service at the M1 gate. |

### 1.3 The corrected rule

**One phase = one milestone. Do not renumber, merge, or move a deliverable across a milestone
boundary.** Each phase starts only when the previous phase's exit criteria are demonstrated with
evidence. The sequence is:

```text
M0 Design  → M1 Skeleton/DB → M2 Corpus/Chunker → M3 Embed/Ingest
           → M4 Retrieval → M5 Answer/Citations → M6 API/UI
           → M7 Resilience → M8 Evaluation → M9 Polish
```

M0 is complete (the blueprint folder). The implementation phases below are therefore numbered 1–9,
but each maps one-to-one to M1–M9.

---

## 2. Canonical phase table

| Phase | Milestone | Outcome | Depends on | Exit gate |
|---:|---|---|---|---|
| 1 | M1 | Runnable skeleton, validated config, migrations, health/ready, logging, Docker | M0 | Fresh DB migrates; re-apply is a no-op; checksum mismatch fails; `/v1/health` 200 without DB; `/v1/ready` 503 with machine reason |
| 2 | M2 | Deterministic discovery, normalisation, manifest, structural chunker, token counter | M1 | 38 documents discovered in stable order; every chunk's line slice equals `content`; no fence/table split |
| 3 | M3 | Providers, idempotent ingestion, embedding, upsert/prune, run reports | M2 | Full corpus ingested; second run embeds zero chunks; edit/prune/partial-failure tests pass |
| 4 | M4 | Vector retrieval, filters, profile guard, deterministic ordering | M3 | Gold document in top 10 for the dev question; filters applied in SQL; unfiltered query uses HNSW |
| 5 | M5 | Prompt assembly, structured generation, citations, abstention | M4 | Answered response has contiguous valid markers; unanswerable returns 200 abstained with no chat call |
| 6 | M6 | Public API surface, documents/citations, stats, auth, demo UI | M5 | Contract tests pass; UI loads; errors use one envelope; request IDs echoed |
| 7 | M7 | Shared resilience layer wired into providers and ingestion | M6 | Classifier/retry/breaker/deadline/ratelimit chaos tests pass; failure modes map to documented HTTP codes |
| 8 | M8 | Evaluation harness, datasets, attribution, reports | M7 | Smoke and golden sets run; metrics and failure attribution reported; regressions are visible |
| 9 | M9 | Observability, metrics, retention, CI, runbook polish, final acceptance | M8 | CI green; Docker path works from a clean clone; README quickstart verified; no secrets/frameworks |

---

## 3. Phase details

### Phase 1 — M1: Skeleton, configuration, database, migrations

**Start here:** validate configuration, then apply migrations, then expose the two probes. Do not
start with retrieval code.

**Files to create or modify**

| Path | Action | Why |
|---|---|---|
| `pyproject.toml` | keep/verify | Package metadata, dependencies, pytest/ruff/mypy config |
| `src/sourceline/__init__.py` | modify | Publish `__version__` used by `/v1/health` |
| `src/sourceline/config.py` | rewrite/reconcile | Field names and defaults must match `.env.example`; derive the profile key |
| `src/sourceline/errors.py` | extend | Keep the typed taxonomy; add corpus/manifest/chunking errors in M2 |
| `db/migrations/001_init.sql` | create | Extension, ledger, six tables, constraints |
| `db/migrations/002_indexes.sql` | create | HNSW, FTS, btree, operations indexes |
| `db/migrations/003_seed_index_state.sql` | create | Exactly one bootstrap row for readiness |
| `db/README.md` | create | Migration procedure, ordering, checksum and lock rules |
| `src/sourceline/persistence/migrations.py` | create | Discovery, checksum, advisory lock, apply/verify |
| `src/sourceline/persistence/pool.py` | create | `psycopg_pool` lifecycle |
| `src/sourceline/migrate.py` | create | `python -m sourceline.migrate` |
| `src/sourceline/observability/logging.py` | create | JSON/console logging, redaction |
| `src/sourceline/api/app.py` | create | `create_app`, lifespan, routers, middleware |
| `src/sourceline/api/middleware.py` | create | Request-ID and access log |
| `src/sourceline/api/errors.py` | create | One error envelope, exception handlers |
| `src/sourceline/api/deps.py` | create | Settings/pool/request-scoped dependencies |
| `src/sourceline/api/routes_health.py` | create | `/v1/health`, `/v1/ready` |
| `src/sourceline/main.py` | create | `app = create_app()` for uvicorn |
| `Dockerfile` | create | Multi-stage, non-root runtime |
| `docker-compose.yml` | create | `db` + `api` with healthchecks |
| `.dockerignore` | create | Keep the image small and secret-free |
| `tests/conftest.py` | create | Settings/API/client fixtures |
| `tests/unit/test_config.py` | create | Profile derivation, hosted guards, budget validation |
| `tests/integration/test_migrations.py` | create | Fresh apply, no-op re-apply, checksum mismatch |
| `tests/contract/test_health_ready.py` | create | Health shape, ready 503 reason, request ID |

**Read before writing**

- [`docs/milestones.md`](milestones.md) §M1 — deliverables and exit criteria.
- [`docs/data-model.md`](data-model.md) §2–§3 — exact DDL, constraints, indexes, single-row state.
- [`docs/deployment-and-runbook.md`](deployment-and-runbook.md) §2–§3 — env vars, startup guards,
  compose shape, migration commands.
- [`docs/api-contract.md`](api-contract.md) §5 and §8 — health/ready response shapes and the error
  envelope.
- [`architecture.md`](../architecture.md) — layering, one pool, no DI framework.
- [`project_folder_hierarchy.md`](../project_folder_hierarchy.md) — exact paths and layer rules.
- [`docs/testing.md`](testing.md) §4.8 and §5 — config and migration test expectations.
- [`.env.example`](../.env.example) — authoritative variable names and defaults.

**Implementation order**

1. Reconcile `config.py` with `.env.example`: `ENV`, `DATABASE_URL`, `EMBEDDING_DIMENSIONS`,
   `CHAT_MODEL`, char-based chunk settings, the exact profile format
   `markdown-h2-v1|1200|150|<model>|<dimensions>`, and the hosted safety checks.
2. Write the three migrations from `data-model.md`; do not invent columns.
3. Write the migration runner: SHA-256 per file, lexical order, advisory lock
   `hashtext('sourceline:migrate')`, checksum mismatch fails, each pending file commits atomically.
4. Add the pool and `migrate` CLI.
5. Add the app factory, request-ID middleware, logging, error handlers, and `/v1/health` +
   `/v1/ready`. Readiness must degrade safely when the DB is absent.
6. Add Dockerfile/compose and the migration tests.
7. Run `ruff`, `mypy`, and the offline tests; then run the migration integration test against a
   disposable `pgvector/pgvector:pg16`.

**Exit evidence**

- `python -m sourceline.migrate` transcript on a fresh database.
- Second run: `applied=0`, no error.
- Edited migration: checksum mismatch error.
- `curl /v1/health` 200 without Postgres; `curl /v1/ready` 503 with `index_not_ready` or
  `database_unavailable`.
- `pytest`, `ruff`, and `mypy` output.

**Do not do yet:** ingestion, embedding, retrieval, prompt code, UI.

---

### Phase 2 — M2: Corpus discovery and structural chunking

**Start here:** write the slice-equality test first. The chunker is not done until
`source[start_line-1:end_line] == content` for every chunk.

**Files to create or modify**

| Path | Action | Why |
|---|---|---|
| `src/sourceline/domain/models.py` | create | `Document`, `Chunk`, `Manifest`, report dataclasses |
| `src/sourceline/domain/corpus.py` | create | Include/exclude rules, normalisation, hashing, metadata, manifest |
| `src/sourceline/domain/chunking.py` | create | Structural Markdown chunker, line ranges, IDs, overlap |
| `src/sourceline/domain/tokens.py` | create | Pinned tokenizer and budget helpers |
| `src/sourceline/errors.py` | extend | `CorpusError`, `ManifestValidationError`, `ChunkingError` |
| `corpus/manifest.schema.json` | validate against | Manifest contract; do not loosen it |
| `scripts/build_corpus_snapshot.py` | create | Portable corpus for container builds |
| `tests/fixtures/corpus/` | create | Two topic notes, code fence, table, duplicate passage, injection text |
| `tests/unit/test_corpus_discovery.py` | create | Inclusion/exclusion, ordering, normalisation, manifest validation |
| `tests/unit/test_chunking.py` | create | Headings, fences, tables, overlap, line ranges, IDs, duplicates |
| `tests/unit/test_tokens_budget.py` | create | Counting and budget arithmetic |

**Read before writing**

- [`docs/ingestion.md`](ingestion.md) §1–§3 and §5.1 — include/exclude rules, normalisation, chunk
  profile, algorithm, chunk shape, manifest.
- [`docs/data-model.md`](data-model.md) §2.2–§2.3 — document/chunk fields and identity rules.
- [`corpus/manifest.schema.json`](../corpus/manifest.schema.json) — required manifest fields.
- [`corpus/README.md`](../corpus/README.md) §2–§5 — include/exclude and snapshot rules.
- [`docs/testing.md`](testing.md) §3–§4.2 — fixture contents, chunking and token tests.
- [`docs/milestones.md`](milestones.md) §M2 — exit criteria (38 docs, stable order, slice equality).
- [`project_folder_hierarchy.md`](../project_folder_hierarchy.md) — domain layer may not import I/O
  frameworks or services.

**Implementation order**

1. `models.py`: immutable dataclasses with manifest serialisation.
2. `corpus.py`: normalise first (UTF-8 strict, BOM, CRLF→LF, trailing whitespace, one newline), then
   hash, metadata, discovery, duplicate-case rejection, deterministic POSIX ordering, manifest.
3. `tokens.py`: `tiktoken` encoding pinned by `TOKENIZER_ENCODING`; token count and budget arithmetic.
4. `chunking.py`: fence-aware heading parser, section tree, paragraph packing, atomic fences/tables,
   overlap, line ranges, content-addressed IDs, occurrence counter.
5. `scripts/build_corpus_snapshot.py`.
6. Fixture corpus and tests, including the exact-slice assertion.
7. Run discovery on `../..` and record the document/chunk report.

**Exit evidence**

- Discovery report: exactly 38 documents, deterministic order.
- Manifest hash stable across CRLF and LF fixtures.
- Chunk report: count, p50/p95 token size, oversized units flagged.
- Unit test output proving fence/table atomicity and slice equality.

**Do not do yet:** provider calls, database writes, embeddings.

---

### Phase 3 — M3: Embeddings and idempotent ingestion

**Start here:** fake provider first, then the diff, then the network adapter.

**Files to create or modify**

| Path | Action | Why |
|---|---|---|
| `src/sourceline/providers/base.py` | create | `EmbeddingProvider`/`ChatProvider` protocols |
| `src/sourceline/providers/fake.py` | create | Deterministic vectors and call counting |
| `src/sourceline/providers/openai_compatible.py` | create | One adapter for OpenAI/Azure/Ollama-compatible APIs |
| `src/sourceline/resilience/errors.py` | create | `ErrorKind`, `ClassifiedError` |
| `src/sourceline/resilience/classify.py` | create | Status/exception → kind/retryable |
| `src/sourceline/resilience/retry.py` | create | Full jitter, `Retry-After`, deadline-aware sleeps |
| `src/sourceline/resilience/deadline.py` | create | Monotonic budget |
| `src/sourceline/persistence/sql.py` | create | Named parameterised SQL constants |
| `src/sourceline/persistence/repositories.py` | create | Documents, chunks, runs, logs |
| `src/sourceline/services/ingest.py` | create | Plan/diff/embed/upsert/prune/report |
| `src/sourceline/ingest.py` | create | `python -m sourceline.ingest` |
| `tests/integration/test_ingest_idempotency.py` | create | Zero embedding calls on unchanged corpus |
| `tests/integration/test_ingest_partial_failure.py` | create | Old rows survive a failed document |

**Read:** [`docs/ingestion.md`](ingestion.md) §4–§6, [`docs/failure-handling.md`](failure-handling.md),
[`docs/data-model.md`](data-model.md) §2.4–§2.6 and §4.3–§4.5,
[`architecture.md`](../architecture.md) ingestion sequence,
[`docs/testing.md`](testing.md) §5, [`docs/milestones.md`](milestones.md) §M3.

**Exit gate:** full corpus ingested; second run has `chunks_embedded=0`, `embedding_calls=0`; edit,
prune, partial failure, profile change, and advisory-lock tests pass.

---

### Phase 4 — M4: Retrieval

**Start here:** retrieval-only harness with the fake embedder; do not add generation.

**Files to create or modify**

| Path | Action | Why |
|---|---|---|
| `src/sourceline/persistence/repositories.py` | extend | Candidate query, filters, citation resolution |
| `src/sourceline/services/query.py` | create (retrieval stage) | Query embedding + retrieval orchestration |
| `tests/integration/test_retrieval_filters.py` | create | Phase/topic/type/prefix, profile guard, tie-break |
| retrieval harness / temporary CLI | create | Recall@10 baseline without shipping a public endpoint |

**Read:** [`docs/retrieval-and-answering.md`](retrieval-and-answering.md) retrieval sections,
[`docs/data-model.md`](data-model.md) §4.1–§4.2, [`docs/testing.md`](testing.md) §5,
[`docs/evaluation.md`](evaluation.md) baseline metrics, [`docs/milestones.md`](milestones.md) §M4.

**Exit gate:** SQL filters restrict before truncation; `EXPLAIN` uses HNSW for unfiltered queries;
wrong profile fails closed; gold document in top 10; baseline recorded.
**Note:** `domain/tokens.py` belongs to Phase 2, not here.

---

### Phase 5 — M5: Prompt, generation, citations, abstention

**Files to create or modify**

| Path | Action |
|---|---|
| `src/sourceline/domain/prompt.py` | Static skeleton, slots, sanitisation, sandwich ordering, markers |
| `src/sourceline/domain/citations.py` | Marker parsing, contiguous validation, sentence coverage |
| `src/sourceline/domain/abstention.py` | Pre/post policy and reasons |
| `src/sourceline/domain/validation.py` | Schema and grounding helpers |
| `src/sourceline/services/query.py` | Full query orchestration |
| `src/sourceline/providers/openai_compatible.py` | Chat completion + structured output + one repair |
| `tests/unit/test_prompt.py`, `test_citations.py`, `test_abstention.py` | Behaviour tests |

**Read:** [`docs/retrieval-and-answering.md`](retrieval-and-answering.md) prompt/citation/abstention
sections, [`docs/api-contract.md`](api-contract.md) §4, [`docs/testing.md`](testing.md) §4.3–§4.6,
[`docs/milestones.md`](milestones.md) §M5.

**Exit gate:** contiguous markers; valid citations; `grounded=true` when answered; unanswerable
returns 200 abstained with no chat call; one repair then abstention; budget never exceeds 6,000.

---

### Phase 6 — M6: API surface, documents, stats, auth, UI

**Files to create or modify**

| Path | Action |
|---|---|
| `src/sourceline/api/routes_query.py` | `POST /v1/query`, reserved `/stream` 501 |
| `src/sourceline/api/routes_documents.py` | List/detail/citation resolution |
| `src/sourceline/api/routes_admin.py` | Reindex, run status, admin auth, idempotency |
| `src/sourceline/api/routes_health.py` | Extend with `/v1/stats` (health/ready already exist) |
| `src/sourceline/api/deps.py` | Auth, request-scoped services |
| `src/sourceline/services/documents.py` | Read-side queries |
| `static/index.html`, `static/app.js`, `static/styles.css` | Demo UI |
| `tests/contract/*` | Query, documents, admin, error-envelope tests |

**Read:** [`docs/api-contract.md`](api-contract.md) all sections, [`docs/openapi.yaml`](openapi.yaml),
[`docs/security-and-privacy.md`](security-and-privacy.md), [`docs/testing.md`](testing.md) §6,
[`docs/milestones.md`](milestones.md) §M6.

**Exit gate:** runtime `/openapi.json` matches the hand-maintained contract; auth and error envelope
tests pass; UI loads and can ask a question.
**Note:** health/ready are not rebuilt here; they were delivered in Phase 1.

---

### Phase 7 — M7: Shared resilience layer

**Files:** `resilience/breaker.py`, `resilience/ratelimit.py`, complete `retry.py`/`deadline.py`,
wire into providers and ingestion/query services, `tests/unit/test_classify.py`, `test_retry.py`,
`test_breaker.py`, `tests/chaos/*`.

**Read:** [`docs/failure-handling.md`](failure-handling.md), [`docs/testing.md`](testing.md) §4.7 and
§7, [`docs/milestones.md`](milestones.md) §M7, [`docs/observability.md`](observability.md) failure
signals.

**Exit gate:** classifier table; jitter/`Retry-After`/deadline; breaker transitions; rate limiting;
chaos tests map failures to the documented HTTP codes.

---

### Phase 8 — M8: Evaluation harness

**Files:** `src/sourceline/services/eval_runner.py`, `src/sourceline/eval.py`,
`evals/datasets/smoke.jsonl`, `evals/datasets/golden.jsonl`, report generation,
`tests/unit/test_eval_runner.py`.

**Read:** [`docs/evaluation.md`](evaluation.md), [`evals/README.md`](../evals/README.md),
[`evals/dataset.schema.json`](../evals/dataset.schema.json), [`docs/milestones.md`](milestones.md) §M8.
Use the Phase 4 baseline as the starting point; do not re-tune blind.

**Exit gate:** smoke and golden sets run offline with fakes; retrieval/ranking/generation attribution;
metrics reported; a deliberately broken change is detected.

---

### Phase 9 — M9: Observability, retention, CI, polish

**Files:** `observability/metrics.py`, `observability/timing.py`, `maintenance.py`,
`Makefile`, `tasks.ps1`, `scripts/check_no_frameworks.py`, `scripts/fresh_machine_check.ps1`,
`.github/workflows/ci.yml`, final `README.md`/demo-script updates.

**Read:** [`docs/observability.md`](observability.md), [`docs/testing.md`](testing.md) §7–§9,
[`docs/deployment-and-runbook.md`](deployment-and-runbook.md) §7–§10,
[`docs/milestones.md`](milestones.md) §M9, [`docs/demo-script.md`](demo-script.md).

**Exit gate:** CI green; metrics and logs redact secrets; retention jobs tested; clean-clone Docker
quickstart works; README matches reality; no banned frameworks/ORMs.

---

## 4. Cross-cutting execution rules

1. **Read the referenced docs before the first line of code.** They contain exact field names,
   defaults, status codes, and invariants that are easy to guess wrong.
2. **Write the failing test first** for every exit criterion. A phase is not done because the code
   runs; it is done because the evidence exists.
3. **Keep layers one-way.** `api` → `services` → `domain`/`persistence`/`providers`; `domain` imports
   only stdlib and domain. No FastAPI in services, no SQL in routes.
4. **No RAG framework and no ORM.** Hand-written SQL through psycopg 3; provider calls through the
   adapter protocol.
5. **Offline by default.** Unit/contract/chaos tests use fakes; only integration tests touch
   PostgreSQL, and they skip with a clear message when no database URL is configured.
6. **Do not tick `SYLLABUS.md` boxes.** That file is the curriculum index, not the build ledger.
7. **Commit locally only when asked; never push without explicit instruction.**

---

## 5. What not to do

- Do not start M4 before M3's zero-embedding-call idempotency test passes.
- Do not build the UI before M5's answered/abstained contract is stable.
- Do not tune `ef_search` or score floors before the M4 baseline exists.
- Do not move Docker, logging, or health checks to M9; reviewers need them at M1.
- Do not put `domain/tokens.py` in the retrieval phase; token accounting is an M2 contract.
- Do not add admin routes before admin auth and the idempotency table are ready.
- Do not commit `.env`, generated snapshots, raw reports, or provider keys.

---

## 6. Mapping from the proposed map to the corrected plan

| Proposed | Corrected | Change |
|---:|---:|---|
| Phase 1 | Phase 1 (M1) | Add app factory, middleware, health/ready, logging, Docker, compose |
| Phase 2 | Phase 2 (M2) | Add `tokens.py`, manifest validation, snapshot script, discovery tests |
| Phase 3 | Phase 3 (M3) | Add classifier/retry/deadline needed by ingestion |
| Phase 4 | Phase 4 (M4) | Remove `tokens.py`; add profile guard, query embedding, tie-break, baseline |
| Phase 5 | Phase 5 (M5) | Add one-repair output path, citation truth table, pre/post abstention |
| Phase 6 | Phase 6 (M6) | Remove duplicated health/ready; add stats, documents/citations, auth, UI |
| Phase 7 | Phase 7 (M7) | Keep, but share the primitives already introduced in M3 |
| Phase 8 | Phase 8 (M8) | Keep; use the M4 baseline rather than starting from zero |
| Phase 9 | Phase 9 (M9) | Keep only the polish items; logging/Docker already delivered in M1 |
