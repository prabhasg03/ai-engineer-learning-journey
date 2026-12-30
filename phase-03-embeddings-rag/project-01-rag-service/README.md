# Project 1 — Sourceline

**A RAG service over a real document set: grounded answers with line-level citations.**

> **Status: implemented and runnable locally.** The backend, React UI, database migrations, and
> offline demo providers are in place. On the bundled corpus the service ingests **38 documents /
> 681 chunks**, answers with cited evidence, and abstains when the corpus does not support the
> question. `run_local.bat` starts the whole stack with one double-click and no API key.

Sourceline answers questions about the 28-topic AI-engineering curriculum in this repository.
It ingests the actual Markdown notes, chunks and embeds them into PostgreSQL + pgvector, retrieves
the passages that support an answer, assembles a budgeted prompt, and returns a concise answer
where **every factual sentence carries a citation** that resolves to a file, heading, and line
range. When the corpus does not contain the answer, it says so instead of guessing.

---

## Why this corpus

The corpus is not a toy fixture. It is the repository the project lives in:

| Property | Value (measured 2026-10-26) |
|---|---:|
| Markdown documents | 38 |
| Words | 83,348 |
| Raw size | ~594 KB |
| Structure | H1/H2/H3 headings, code fences, tables, cross-links |
| Licence | authored in this repository; no third-party corpus to redistribute |
| Reproducibility | clone the repo; the corpus arrives with it |

That gives a hiring manager a uniquely verifiable demo: every citation can be opened in the same
checkout, at the same commit. It also gives the project realistic retrieval problems — exact API
names, acronyms, code blocks, tables, near-duplicate explanations across topics, and questions that
span two notes files.

The ingestion layer is source-agnostic (`CorpusAdapter`), so an external public corpus (for example
a pinned FastAPI documentation snapshot) can be added later without changing the query path. That is
a stretch goal, not part of v1.

---

## What the finished service does

- **Ingests** the curriculum with a structural Markdown chunker, embeds batches, and upserts into
  pgvector **idempotently**: re-running on unchanged documents makes zero embedding calls; editing
  one section re-embeds only the affected chunks; deleting a section prunes its rows.
- **Accepts uploaded PDFs** through `POST /v1/uploads`: extractable text is turned into Markdown,
  chunked, and embedded into the same index under the reserved `uploads/` doc-id prefix. The raw
  file is never stored, and scanned/image-only PDFs are rejected with a clear `422` instead of being
  OCR'd. Extraction repairs replacement glyphs and line-break hyphenation, promotes recognised
  headings to `## Page N — Section` boundaries, and labels bare contact lines so a lexical retriever
  can reach them. Questions can then be scoped to one upload or to all uploads with the existing
  `filters.path_prefix` (`uploads/<id>.pdf` or `uploads/`).
- **Answers** `POST /v1/query` with prose plus structured citations:

  ```json
  {
    "answer": "HNSW trades recall for latency by searching a hierarchical graph ... [1][2]",
    "citations": [
      {
        "marker": 1,
        "doc_id": "phase-03-embeddings-rag/topic-25-pgvector/notes.md",
        "heading": "5.3 HNSW — hierarchical navigable small world graphs",
        "lines": [134, 158],
        "url": "https://github.com/<owner>/<repo>/blob/<commit>/phase-03-embeddings-rag/topic-25-pgvector/notes.md#L134-L158"
      }
    ],
    "abstained": false,
    "grounded": true
  }
  ```

  (Illustrative shape, not a recorded answer.)

- **Abstains** with a machine-readable reason when retrieval finds no evidence above the calibrated
  floor, when the model reports insufficient evidence, or when citation validation fails after one
  repair attempt.
- **Exposes diagnostics** behind `?debug=1` and an admin token: retrieved candidates and scores,
  what survived deduplication and budgeting, prompt token accounting, and per-stage latency.
- **Applies topic 19 failure handling** to every outbound call: error classification, bounded
  retries with exponential backoff + full jitter, `Retry-After` parsing (seconds and HTTP-date),
  per-attempt and overall deadlines, circuit breakers, idempotent ingestion, and explicit degraded
  modes. The LLM being down does not produce a 500; it produces a labelled extractive answer or a
  clean 503.
- **Proves itself** with a golden evaluation set, a smoke gate in CI, and a diagnostic suite that
  attributes failures to retrieval, ranking, or generation (topic 28).

---

## Architecture at a glance

```text
 Browser / curl
      │  HTTPS + JSON
      ▼
 ┌──────────────────────────────┐        ┌───────────────────────────────┐
 │ FastAPI                      │        │ Ingestion CLI / admin job     │
 │  middleware: request-id,     │        │  walk → parse → chunk →       │
 │  rate limit, error envelope  │        │  embed → upsert → prune       │
 │  /v1/query  /v1/documents    │        └───────────────┬───────────────┘
 │  /v1/ready  /metrics         │                        │
 └───────┬──────────────┬───────┘                        │
         │              │                                │
         ▼              ▼                                ▼
 ┌────────────────┐  ┌──────────────────────────────────────────────┐
 │ QueryService   │  │ PostgreSQL 16 + pgvector                     │
 │ embed → search │  │ documents · chunks · ingest_runs · query_logs│
 │ → assemble →   │  │ HNSW index · FTS fallback · migrations       │
 │ LLM → validate │  └──────────────────────────────────────────────┘
 └───┬────────┬───┘
     │        │
     ▼        ▼
 ┌─────────┐ ┌──────────┐
 │Embedding│ │ Chat LLM │   both behind one resilience layer:
 │ provider│ │ provider │   retry · backoff+jitter · Retry-After ·
 └─────────┘ └──────────┘   circuit breaker · deadline · bulkhead
```

Full component, sequence, data-model, and circuit-breaker diagrams live in
[`architecture.md`](architecture.md) and [`docs/diagrams/`](docs/diagrams/).

---

## Blueprint map

| Document | What it decides |
|---|---|
| [`project_requirements.md`](project_requirements.md) | Personas, user stories, numbered functional/non-functional requirements, acceptance criteria |
| [`architecture.md`](architecture.md) | Components, data flows, deployment topology, trust boundaries, scaling path |
| [`project_folder_hierarchy.md`](project_folder_hierarchy.md) | Exact target tree, layer rules, naming, generated-vs-hand-written policy |
| [`docs/api-contract.md`](docs/api-contract.md) | Endpoints, request/response schemas, errors, limits, auth, retries |
| [`docs/data-model.md`](docs/data-model.md) | Tables, constraints, indexes, lifecycle, retention |
| [`docs/ingestion.md`](docs/ingestion.md) | Corpus rules, chunking, embedding profile, idempotency, reindex triggers |
| [`docs/retrieval-and-answering.md`](docs/retrieval-and-answering.md) | Retrieval, dedupe, ordering, budget, prompt, citations, abstention |
| [`docs/failure-handling.md`](docs/failure-handling.md) | Topic 19 applied: taxonomy, retry matrix, breakers, degraded modes, chaos tests |
| [`docs/evaluation.md`](docs/evaluation.md) | Golden set, metrics, baselines, CI gates, human review |
| [`docs/testing.md`](docs/testing.md) | Unit/integration/contract/chaos/e2e matrix and fixtures |
| [`docs/observability.md`](docs/observability.md) | Logs, metrics, traces, dashboards, alerts |
| [`docs/security-and-privacy.md`](docs/security-and-privacy.md) | Threat model, controls, PII, prompt injection, cost abuse |
| [`docs/deployment-and-runbook.md`](docs/deployment-and-runbook.md) | Docker quickstart, migrations, backup/restore, incident runbook |
| [`docs/milestones.md`](docs/milestones.md) | Build order, exit criteria, effort shape |
| [`docs/demo-script.md`](docs/demo-script.md) | Three-minute portfolio demo and failure-mode demo |
| [`docs/risk-register.md`](docs/risk-register.md) | Risks, triggers, mitigations |
| [`docs/interview-notes.md`](docs/interview-notes.md) | Likely questions and the reasoning to defend |
| [`docs/decisions.md`](docs/decisions.md) | ADR-001 … ADR-013 with alternatives and consequences |
| [`docs/openapi.yaml`](docs/openapi.yaml) | Machine-readable API contract |
| [`corpus/`](corpus/) · [`evals/`](evals/) | Manifest schema, dataset schema, corpus/eval rules |

---

## Run it locally

The demo runs **without an API key**. It uses deterministic local providers
(`src/sourceline/providers/local.py`): a signed hashing embedder and an extractive,
evidence-only answerer that frames selected resume/document facts as complete sentences.
Answers are grounded by construction and reproducible offline.
To use a real model, set `SOURCELINE_PROVIDER_MODE=openai` and provide
`SOURCELINE_OPENAI_API_KEY` (any OpenAI-compatible endpoint works).

### Windows: one command

Double-click **`run_local.bat`**. It checks Docker and Python packages, starts
PostgreSQL 16 + pgvector via Docker Compose, waits for readiness, applies migrations,
builds the React UI into `static/`, runs idempotent ingestion, then starts the API and
opens <http://127.0.0.1:8000/>.

The Compose database publishes host port **55432** (not 5432) so it does not collide
with a PostgreSQL already installed on the machine. `.env.example` and `.env` use the
same port; change both together if needed.

| Script | Purpose |
|---|---|
| `run_local.bat` | Build the frontend and serve the production bundle (single command) |
| `dev_local.bat` | API with `--reload` plus the Vite dev server on `:5173`, proxying `/v1` |
| `stop_local.bat` | Stop the app windows and the database container (the volume is kept) |

### Manual path (any OS)

```bash
docker compose up -d db
cp .env.example .env            # keep SOURCELINE_PROVIDER_MODE=local for the offline demo
python -m pip install -e ".[dev]"
python -m sourceline.migrate
python -m sourceline.ingest --root ../..
python -m uvicorn sourceline.main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000/> for the UI, <http://127.0.0.1:8000/docs> for Swagger, and:

```bash
curl -s http://127.0.0.1:8000/v1/query \
  -H "Content-Type: application/json" \
  -d '{"question":"How does HNSW trade recall for speed?","top_k":6}'
```

### Frontend

`frontend/` is React 18 + Vite. A production build writes to `static/`, which FastAPI
mounts at `/` on the same origin. For hot reload, use `dev_local.bat`; the Vite dev
server proxies `/v1` to the API on port 8000.

Citation cards show the source page and section, and the `[n]` markers in an answer are
buttons: clicking one scrolls to and highlights its card. The Documents tab previews the
exact indexed text of each chunk, which makes extraction and chunking inspectable without
opening the database.

The suggested-question chips follow the active scope. Searching the whole corpus shows
questions about the curriculum; scoping to `uploads/` shows upload-oriented questions; scoping
to one PDF reads that document's section headings and names them in the chips (for example,
*What does this document say about Technical Skills?*), falling back to generic document
questions when the headings are only page markers. Clicking a chip fills the question box and
focuses it; it does not fire a request.

```bash
cd frontend
npm install
npm run build     # emits ../static
npm run dev       # http://127.0.0.1:5173, proxies /v1 to :8000
```

### Upload a PDF and ask about it

Open the **Upload PDF** tab, choose a text-based PDF (up to 15 MB / 150 pages), and
upload. Extraction, chunking, and embedding happen in one request; the UI then scopes
the Ask tab to that document. The same flow from the command line:

```bash
# Upload (the local demo needs no token; hosted mode requires the admin bearer token)
curl -s -X POST http://127.0.0.1:8000/v1/uploads \
  -F "file=@my-report.pdf" -F "title=My report"

# Scope a question to that upload (replace the doc_id returned above)
curl -s http://127.0.0.1:8000/v1/query \
  -H "Content-Type: application/json" \
  -d '{"question":"What does the report conclude?","filters":{"path_prefix":"uploads/"}}'

# List and delete uploads
curl -s http://127.0.0.1:8000/v1/uploads
curl -s -X DELETE http://127.0.0.1:8000/v1/uploads/uploads/<id>-my-report.pdf
```

Uploads add rows under `documents`/`chunks` only; the corpus itself is untouched.
Re-uploading byte-identical content is a no-op for embeddings. Limits are
`SOURCELINE_MAX_UPLOAD_BYTES` and `SOURCELINE_MAX_UPLOAD_PAGES`.

### Docker image

The `Dockerfile` builds the frontend in a Node stage, then copies the static bundle into
the Python image, so `docker compose up --build api` serves the UI and the API together.

---

## Quality bar (targets, measured after implementation)

| Metric | Target | Where enforced |
|---|---:|---|
| Citation validity on answered responses | **100%** | deterministic validator + CI |
| Golden-set groundedness | **≥ 0.95** | eval gate |
| Retrieval recall@10 (any gold chunk) | **≥ 0.90** | eval gate |
| False-answer rate on unanswerable set | **≤ 5%** | eval gate |
| p95 end-to-end latency (real providers) | **≤ 6 s** | load test / dashboard |
| Ingest of the full 38-document corpus | **≤ 3 min** | ingest report |
| Idempotent re-ingest embedding calls | **0** | integration test |
| Unit + integration test suite | **green, no network** | CI |

These are commitments for the build. They are deliberately absent from the README until they are
actually measured; no invented numbers.

---

## Definition of done (syllabus mapping)

- [ ] **Real document set ingested (chunk → embed → pgvector).**
      Evidence: `ingest_runs` report, `documents`/`chunks` counts, zero-call re-ingest test, and a
      full `make ingest` transcript against the 38-file corpus.
- [ ] **Query endpoint returning grounded answers with citations.**
      Evidence: `POST /v1/query` with validated `1..n` markers, resolved citation objects, abstention
      path, citation-validity test, and the golden-set report.
- [ ] **Failure handling from topic 19 applied.**
      Evidence: retry wrapper with jitter + `Retry-After`, circuit breakers, deadlines, idempotent
      ingestion, degraded modes, and the fault-injection test matrix.
- [ ] **Hand-written throughout.**
      Evidence: no RAG framework, no ORM, no generated scaffolding; raw SQL; commit history;
      `docs/decisions.md` ADR-012 and the review checklist.
- [ ] **A hiring manager can run it from the README.**
      Evidence: fresh-machine Docker transcript, seeded corpus, no undocumented steps, hosted demo
      link (optional but recommended).

---

## Build order

`M0 design` (this folder) → `M1 skeleton + DB` → `M2 corpus + chunker` → `M3 embeddings + ingest`
→ `M4 retrieval` → `M5 answer + citations` → `M6 API + UI` → `M7 resilience` → `M8 evaluation`
→ `M9 docs + demo + deploy`. Exit criteria per milestone are in
[`docs/milestones.md`](docs/milestones.md). Do not start M5 before M3's idempotency tests pass;
do not start M8 before the answer path has a stable contract.

---

## Non-goals for v1

- Multi-tenant accounts, SSO, per-user document permissions.
- Hybrid BM25+dense fusion and a learned reranker (Phase 4 topics 30–31; interfaces left open).
- Agentic tools, web browsing, or write actions.
- Fine-tuning, custom embedding training, or a GPU stack.
- A distributed job queue or multi-region deployment.
- Perfect groundedness. The service measures and reports it; it does not claim to solve it.

---

## Hand-written policy

Application code is authored by hand: no LangChain, LlamaIndex, RAG frameworks, ORMs, scaffolding
generators, or copy-pasted tutorial projects. Infrastructure libraries are allowed where they are
not the subject being demonstrated: FastAPI, Pydantic, psycopg, the provider SDK/HTTP client,
uvicorn, pytest, ruff, mypy. SQL, chunking, prompt assembly, citation validation, retries, the
circuit breaker, and the evaluation runner are written and tested in this repository. Any adapted
snippet carries a source comment. See ADR-012.

---

## Licence and corpus

Application code: MIT (add `LICENSE` at implementation). The curriculum text under
`phase-*/**/*.md` remains the author's content and is included as the demo corpus; quoted
third-party material inside the notes remains under its original licence. The README must state
this explicitly so a reviewer is not misled about the corpus licence.
