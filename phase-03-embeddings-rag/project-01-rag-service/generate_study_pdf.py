#!/usr/bin/env python3
"""Generate a comprehensive PDF study guide for the Sourceline RAG project."""

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

PAGE_W, PAGE_H = letter
MARGIN = 0.75 * inch

styles = getSampleStyleSheet()

title_style = ParagraphStyle(
    "title", parent=styles["Title"], fontSize=22, leading=28,
    textColor=colors.HexColor("#1a3a5c"), spaceAfter=6,
)
subtitle_style = ParagraphStyle(
    "subtitle", parent=styles["Normal"], fontSize=12, leading=16,
    textColor=colors.HexColor("#444444"), spaceAfter=2,
)
h1 = ParagraphStyle(
    "h1", parent=styles["Heading1"], fontSize=15, leading=19,
    textColor=colors.HexColor("#1a3a5c"), spaceBefore=14, spaceAfter=6,
)
h2 = ParagraphStyle(
    "h2", parent=styles["Heading2"], fontSize=12, leading=15,
    textColor=colors.HexColor("#2e5a84"), spaceBefore=10, spaceAfter=4,
)
body = ParagraphStyle(
    "body", parent=styles["Normal"], fontSize=9.5, leading=13,
    textColor=colors.black, spaceAfter=5,
)
body_small = ParagraphStyle(
    "body_small", parent=body, fontSize=8.5, leading=11.5,
)
code = ParagraphStyle(
    "code", parent=body_small, fontName="Courier", fontSize=8, leading=10.5,
    textColor=colors.HexColor("#1a1a1a"), backColor=colors.HexColor("#f2f2f2"),
    borderPadding=4, spaceBefore=3, spaceAfter=5,
)
bullet = ParagraphStyle(
    "bullet", parent=body, fontSize=9.5, leading=12.5, spaceAfter=2,
)

def P(text, style=body):
    # reportlab's paraparser doesn't support <tt>; strip the tags (keep text).
    text = text.replace("<tt>", "").replace("</tt>", "")
    return Paragraph(text, style)

def B(text):
    return Paragraph(text, bullet)

def bullets(items, style=bullet):
    return ListFlowable(
        [ListItem(P(i, style), leftIndent=14) for i in items],
        bulletType="bullet", start="circle", leftIndent=18,
    )

def code_block(text):
    return Paragraph(text.replace(" ", "&nbsp;").replace("\n", "<br/>"), code)

def section_table(header, rows, widths):
    data = [header] + rows
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a3a5c")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 8.5),
        ("FONTSIZE", (0, 1), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9aa7b4")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef3f8")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]))
    return t

story = []

# ================= COVER =================
story.append(Spacer(1, 0.6 * inch))
story.append(P("Project 1 — Sourceline", title_style))
story.append(P("A Production-Grade, Hand-Written RAG Service", subtitle_style))
story.append(Spacer(1, 0.15 * inch))
story.append(HRFlowable(width="100%", thickness=1.2, color=colors.HexColor("#1a3a5c")))
story.append(Spacer(1, 0.15 * inch))
story.append(P(
    "A RAG service over a real document set: grounded answers with line-level citations. "
    "Ingests a technical curriculum, chunks and embeds it into PostgreSQL + pgvector, retrieves "
    "the passages that support an answer, and returns a concise response where every factual "
    "sentence carries a citation resolving to a file, heading, and line range.", body
))
story.append(Spacer(1, 0.15 * inch))
story.append(P("<b>Repository:</b> phase-03-embeddings-rag/project-01-rag-service", body))
story.append(P("<b>Language:</b> Python 3.12 &nbsp;|&nbsp; <b>Stack:</b> FastAPI, psycopg 3, pgvector, tiktoken, httpx, React 18 + Vite", body))
story.append(P("<b>Policy:</b> Hand-written throughout — no RAG frameworks, no ORMs, no generated scaffolding", body))
story.append(Spacer(1, 0.25 * inch))
story.append(P("Contents", h2))
story.append(bullets([
    "1. Project overview & purpose",
    "2. Architecture at a glance",
    "3. Phase-by-phase build (M1–M9)",
    "4. Data model (PostgreSQL + pgvector)",
    "5. Ingestion pipeline (discover → hash → plan → chunk → embed → upsert → prune)",
    "6. Retrieval & answering pipeline (7 stages)",
    "7. Resilience & failure handling (topic 19)",
    "8. API contract",
    "9. Evaluation harness",
    "10. Configuration, local run & deployment",
    "11. Offline providers & the React frontend",
    "12. Key module walkthrough",
    "13. Testing strategy",
    "14. Study notes: how to learn from this project",
]))
story.append(PageBreak())

# ================= 1. OVERVIEW =================
story.append(P("1. Project Overview & Purpose", h1))
story.append(P(
    "Sourceline answers questions about a 28-topic AI-engineering curriculum stored in the same "
    "repository. The corpus is real (38 Markdown documents, ~83k words, ~594 KB) rather than a toy "
    "fixture, so every citation can be opened in the same checkout at the same commit. This gives a "
    "reviewer a uniquely verifiable demo and realistic retrieval problems: exact API names, acronyms, "
    "code blocks, tables, near-duplicate explanations across topics, and questions spanning notes.", body
))
story.append(P("What the service does:", body))
story.append(bullets([
    "<b>Ingests</b> the curriculum with a structural Markdown chunker, embeds batches, and upserts into "
    "pgvector <b>idempotently</b>: re-running on unchanged documents makes zero embedding calls.",
    "<b>Answers</b> <tt>POST /v1/query</tt> with prose plus structured citations (marker, doc_id, heading, lines, URL).",
    "<b>Abstains</b> with a machine-readable reason when retrieval finds no evidence above the calibrated floor.",
    "<b>Exposes diagnostics</b> behind <tt>?debug=1</tt>: retrieved candidates, dedupe/budget drops, token accounting, per-stage latency.",
    "<b>Applies topic-19 failure handling</b> to every outbound call: error classification, bounded retries with full jitter + Retry-After, per-attempt deadlines, circuit breakers, idempotent ingestion, degraded modes.",
    "<b>Runs offline</b>: deterministic local providers (hashed embedder + extractive answerer) plus a React UI served by FastAPI, so the demo works with no API key.",
]))
story.append(P("Quality targets (measured after implementation):", body))
story.append(section_table(
    ["Metric", "Target", "Where enforced"],
    [
        ["Citation validity on answered responses", "100%", "deterministic validator + CI"],
        ["Golden-set groundedness", "≥ 0.95", "eval gate"],
        ["Retrieval recall@10 (any gold chunk)", "≥ 0.90", "eval gate"],
        ["False-answer rate on unanswerable set", "≤ 5%", "eval gate"],
        ["p95 end-to-end latency (real providers)", "≤ 6 s", "load test / dashboard"],
        ["Ingest of the 38-doc corpus", "≤ 3 min", "ingest report"],
        ["Idempotent re-ingest embedding calls", "0", "integration test"],
    ],
    [2.6*inch, 0.9*inch, 2.6*inch],
))
story.append(PageBreak())

# ================= 2. ARCHITECTURE =================
story.append(P("2. Architecture at a Glance", h1))
story.append(P(
    "One process, one connection pool, no dependency-injection framework. Layers flow one way: "
    "<tt>api → services → domain/persistence/providers</tt>. The domain layer imports only stdlib.", body
))
story.append(code_block(
    "Browser / curl\n"
    "      │  HTTPS + JSON\n"
    "      ▼\n"
    "┌──────────────────────────────┐   ┌────────────────────────────────┐\n"
    "│ FastAPI                      │   │ Ingestion CLI / admin job      │\n"
    "│ middleware: request-id,      │   │ walk → parse → chunk → embed   │\n"
    "│ rate limit, error envelope   │   │ → upsert → prune               │\n"
    "│ /v1/query  /v1/documents     │   └───────────────┬────────────────┘\n"
    "│ /v1/ready  /metrics          │                   │\n"
    "└───────┬──────────────┬───────┘                   ▼\n"
    "        │              │          PostgreSQL 16 + pgvector\n"
    "        ▼              ▼      documents · chunks · ingest_runs ·\n"
    "┌────────────────┐    │      query_logs · index_state · migrations\n"
    "│ QueryService   │    │      HNSW index · FTS fallback\n"
    "│ embed → search │    │\n"
    "│ → assemble →   │    └────────────────────────────────┘\n"
    "│ LLM → validate │\n"
    "└───┬────────┬───┘\n"
    "    │        │\n"
    "    ▼        ▼\n"
    "┌─────────┐ ┌──────────┐   both behind one resilience layer:\n"
    "│Embedding│ │ Chat LLM │   retry · backoff+jitter · Retry-After ·\n"
    "│provider │ │ provider │   circuit breaker · deadline · bulkhead\n"
    "└─────────┘ └──────────┘\n"
))
story.append(P("Trust boundaries: provider keys and admin token are environment-only; no secrets in the DB; "
               "questions are hashed by default; answers are hashed by default.", body_small))
story.append(PageBreak())

# ================= 3. PHASES =================
story.append(P("3. Phase-by-Phase Build (M1–M9)", h1))
story.append(P(
    "Each phase maps one-to-one to a milestone. A phase starts only when the previous phase's exit "
    "criteria are demonstrated with evidence. Commit rhythm follows the milestone sequence.", body
))
story.append(section_table(
    ["Phase", "Milestone", "Outcome", "Key deliverables"],
    [
        ["1", "M1 Skeleton/DB", "Runnable skeleton, config, migrations, health/ready, logging, Docker",
         "config.py, db/migrations, migrate CLI, create_app, /v1/health, /v1/ready, Dockerfile, compose"],
        ["2", "M2 Corpus/Chunker", "Deterministic discovery, manifest, structural chunker, token counter",
         "domain/corpus.py, domain/chunking.py, domain/tokens.py, build_corpus_snapshot.py"],
        ["3", "M3 Embed/Ingest", "Providers, idempotent ingestion, embedding, upsert/prune, run reports",
         "providers/, resilience/, persistence/, services/ingest.py, ingest CLI"],
        ["4", "M4 Retrieval", "Vector retrieval, filters, profile guard, deterministic ordering",
         "services/query.py retrieval stage, HNSW SQL, profile guard"],
        ["5", "M5 Answer/Citations", "Prompt assembly, structured generation, citations, abstention",
         "domain/prompt.py, domain/citations.py, domain/abstention.py, domain/validation.py"],
        ["6", "M6 API/UI", "Public API surface, documents/citations/stats, auth, demo UI",
         "routes_query.py, routes_documents.py, routes_admin.py, app wiring"],
        ["7", "M7 Resilience", "Shared resilience layer wired into providers and ingestion/query",
         "classifier, retry, breaker, deadline, rate limit, chaos tests"],
        ["8", "M8 Evaluation", "Golden harness, datasets, attribution, reports",
         "eval.py, eval_runner.py, evals/datasets/"],
        ["9", "M9 Polish", "Observability, metrics, retention, CI, runbook, final acceptance",
         "observability/metrics.py, observability/timing.py, maintenance.py"],
    ],
    [0.5*inch, 1.0*inch, 1.9*inch, 2.7*inch],
))
story.append(Spacer(1, 6))
story.append(P(
    "Cross-cutting rules: write the failing test first; keep layers one-way; no RAG framework / no ORM; "
    "offline by default (fakes in unit/contract/chaos tests); commit locally per phase with a message "
    "explaining the why.", body_small))
story.append(PageBreak())

# ================= 4. DATA MODEL =================
story.append(P("4. Data Model (PostgreSQL 16 + pgvector)", h1))
story.append(P(
    "Hand-written SQL through psycopg 3 — no ORM. All identifiers snake_case; timestamps timestamptz UTC; "
    "hashes lowercase hex SHA-256. Forward-only schema; destructive changes need a backup and migration.", body
))
story.append(P("Entity overview:", body))
story.append(code_block(
    "documents 1 ── n chunks\n"
    "    │              │\n"
    "    │              └── embedding vector(1536) ── HNSW index\n"
    "    │              └── FTS index (lexical fallback)\n"
    "    │\n"
    "    ├── n ingest_runs   (no FK — logs survive pruning)\n"
    "    └── n query_logs    (no FK — store IDs as text/JSON)\n"
    "\n"
    "index_state (single row) ── active profile, build status, counts\n"
    "schema_migrations      ── applied migration versions (checksummed)\n"
    "idempotency_keys       ── admin reindex replay protection\n"
))
story.append(section_table(
    ["Table", "Purpose", "Key columns"],
    [
        ["documents", "One row per corpus document", "doc_id (PK), title, content_hash, chunk_count, profile_key"],
        ["chunks", "One row per text chunk with vector", "chunk_id (PK), doc_id (FK), ordinal, content, embedding, score inputs"],
        ["index_state", "Singleton readiness row", "profile_key, status (building/ready/failed), document_count, chunk_count"],
        ["ingest_runs", "Audit of each ingest run", "run_id, mode, status, stats (jsonb), error_code"],
        ["query_logs", "Diagnostic backbone per query", "request_id, question_sha256, retrieved/prompted/cited (jsonb), timings"],
        ["idempotency_keys", "Admin reindex replay protection", "key, endpoint, request_hash, response_body, expires_at"],
    ],
    [1.1*inch, 2.2*inch, 2.8*inch],
))
story.append(Spacer(1, 4))
story.append(P("Chunk identity is content-addressed:", body))
story.append(code_block(
    "chunk_id = 'c_' + substr(sha256(doc_id || '\\x1f' || heading_path || '\\x1f' || content || '\\x1f' || occurrence), 1, 24)"
))
story.append(P(
    "This makes IDs stable when unrelated sections are edited; an edit inside a chunk produces a new ID "
    "and deletes the old one. Line ranges are exact source slices (1-based, inclusive) so citations resolve "
    "back to the repository file.", body))
story.append(PageBreak())

# ================= 5. INGESTION =================
story.append(P("5. Ingestion Pipeline", h1))
story.append(P("The pipeline is deliberately boring: <b>discover → hash → plan → chunk → embed → upsert → prune → verify</b>.", body))
story.append(section_table(
    ["Stage", "What happens", "Idempotency guarantee"],
    [
        ["Discover + hash", "Walk corpus, normalise (UTF-8, BOM strip, CRLF→LF), SHA-256 each doc", "Same checkout → same order + hashes"],
        ["Plan", "Classify each doc: new / changed / unchanged / profile_changed / deleted", "Unchanged docs skipped entirely"],
        ["Chunk", "Structural Markdown chunker (H2 → H3/H4 → paragraphs)", "Exact source slices; fence/table atomic"],
        ["Embed", "Batch embeddings (64/batch) via provider", "Only new chunk IDs embedded"],
        ["Upsert", "One transaction per doc: upsert chunks, delete stale, update doc row", "Crash mid-doc rolls back; readers see prior version"],
        ["Prune", "Delete documents no longer on disk (--prune)", "Exactly the absent document's rows removed"],
        ["Verify", "Counts, profile, line slices, invariants; set index_state ready/failed", "Failed index → readiness 503"],
    ],
    [1.1*inch, 2.5*inch, 2.5*inch],
))
story.append(Spacer(1, 4))
story.append(P("Profile key (changing any component forces a full reindex):", body))
story.append(code_block(
    "markdown-h2-v1|1200|150|<embedding-model>|<dimensions>"
))
story.append(P("Exit codes: 0 success, 2 usage/config, 3 partial, 4 dependency unavailable, 5 locked, 6 invariant failure.", body_small))
story.append(PageBreak())

# ================= 6. RETRIVAL & ANSWERING =================
story.append(P("6. Retrieval & Answering Pipeline (7 Stages)", h1))
story.append(P(
    "<tt>validate → embed query → retrieve candidates → dedupe/order/budget → generate → validate → respond/abstain</tt>. "
    "No stage silently degrades into another; every fallback is labelled.", body
))
story.append(section_table(
    ["Stage", "What it does", "Failure mode"],
    [
        ["1. Validate", "NFKC normalize, collapse whitespace, length 3–2000 chars, allow-list filters", "422 validation_error"],
        ["2. Embed query", "Same model/dims as ingest; overview questions add summary/profile/overview terms; one thesaurus re-embed if the first pass misses or barely clears the floor", "503 upstream_unavailable or lexical fallback"],
        ["3. Retrieve", "HNSW cosine search with SQL filters; candidate_k=40 over-fetches; a scoped summary also fetches the document's opening chunks by position", "Empty index → 503 index_not_ready"],
        ["4. Dedupe/order/budget", "Exact + Jaccard-0.90 dedupe; sandwich ordering; token budget ≤ 6,000", "No block fits → abstain no_relevant_evidence"],
        ["5. Generate", "Structured JSON output; temperature=0; max 500 output tokens; one repair attempt", "Invalid after repair → abstain"],
        ["6. Validate citations", "Markers in 1..n; every factual sentence cited; coverage must be 1.0", "Invalid → repair → abstain"],
        ["7. Respond/abstain", "Answered with citations, or fixed abstention answer with closest sources", "grounded=false, abstained=true"],
    ],
    [1.0*inch, 2.7*inch, 2.4*inch],
))
story.append(Spacer(1, 4))
story.append(P("Citation truth table:", body))
story.append(section_table(
    ["Invalid marker", "Coverage 1.0", "Abstained", "grounded", "Outcome"],
    [
        ["no", "yes", "no", "true", "answered"],
        ["yes", "any", "no", "false", "repair → abstain"],
        ["no", "no", "no", "false", "repair → abstain"],
        ["no", "n/a", "yes", "false", "abstained"],
    ],
    [1.0*inch, 0.9*inch, 0.8*inch, 0.8*inch, 2.6*inch],
))
story.append(Spacer(1, 4))
story.append(P("Fallbacks (labelled in response):", body))
story.append(bullets([
    "<b>Extractive</b> (LLM unavailable): sentence selection by query overlap, heading/block facets, and thesaurus expansion; resume/document facts are framed as complete sentences by deterministic intent composers; summary questions take one substantial line per leading chunk; company/experience questions may answer from the \"Professional Experience\" heading with a dated-entry bonus; markers appended; <tt>degraded={mode:extractive}</tt>.",
    "<b>Lexical</b> (embedding unavailable): FTS <tt>ts_rank_cd</tt> fallback with separate floor; <tt>degraded={mode:lexical}</tt>.",
    "<b>Expanded query</b> (dense miss): when no chunk clears the score floor, or the best hit sits below 1.5x the floor, retry once with the thesaurus terms and merge what clears the same floor before abstaining.",
]))
story.append(PageBreak())

# ================= 7. RESILIENCE =================
story.append(P("7. Resilience & Failure Handling (Topic 19)", h1))
story.append(P(
    "The internal resilience layer (not the provider SDK) owns backoff, since <tt>SOURCELINE_PROVIDER_MAX_RETRIES=0</tt> "
    "disables SDK retries. Every outbound call is classified → retried → bounded by deadline → breaker → deadline.", body
))
story.append(section_table(
    ["Primitive", "Purpose", "Key behavior"],
    [
        ["classify", "HTTP status / exception → kind + retryable", "429/5xx transient; 401/403/400/404 never retry; Retry-After parsed"],
        ["retry", "Full jitter, deadline-aware sleeps", "base 0.4–1 s, cap 3–20 s, max 3–5 attempts"],
        ["deadline", "Monotonic time budget", "raises DeadlineExceededError when exhausted"],
        ["circuit breaker", "Per-dependency open/half-open/closed", "failure threshold → open for N seconds → half-open probe"],
        ["rate limit", "Token bucket per client", "rejects before any provider/DB work is spent"],
    ],
    [1.1*inch, 2.3*inch, 2.7*inch],
))
story.append(Spacer(1, 4))
story.append(P("Degraded modes:", body))
story.append(bullets([
    "<b>LLM down →</b> 200 extractive labelled answer, valid citations, no 500.",
    "<b>Embedding down →</b> lexical fallback labelled, or 503; no silent empty answer.",
    "<b>DB down →</b> 503 + readiness fail; no fabricated answer.",
    "<b>429 with Retry-After →</b> honoured and capped; deadline not exceeded.",
]))
story.append(PageBreak())

# ================= 8. API =================
story.append(P("8. API Contract", h1))
story.append(section_table(
    ["Endpoint", "Method", "Purpose"],
    [
        ["GET /v1/health", "GET", "Liveness; 200 without DB"],
        ["GET /v1/ready", "GET", "Readiness; 503 with machine reason when index not ready"],
        ["GET /v1/stats", "GET", "Public document/chunk counts, index status, provider mode"],
        ["POST /v1/query", "POST", "Grounded answer with citations (+ ?debug=1)"],
        ["GET /v1/documents", "GET", "List documents (phase/topic/type filters)"],
        ["GET /v1/documents/{id}", "GET", "Document detail + chunks"],
        ["POST /v1/admin/reindex", "POST", "Admin reindex (token + idempotency key)"],
        ["GET /v1/admin/runs/{id}", "GET", "Run status"],
        ["GET /v1/admin/stats", "GET", "Index + document + chunk stats"],
        ["GET /openapi.json", "GET", "Machine-readable contract (hand-maintained openapi.yaml)"],
    ],
    [2.0*inch, 0.7*inch, 3.4*inch],
))
story.append(Spacer(1, 4))
story.append(P("Response envelope (every non-2xx):", body))
story.append(code_block(
    '{"error": {"code": "...", "message": "...", "retryable": false,\n'
    '       "request_id": "req_...", "details": {}}}'
))
story.append(P("Query response shape (illustrative):", body))
story.append(code_block(
    '{"answer": "HNSW trades recall for latency ... [1][2]",\n'
    ' "citations": [{"marker":1,"doc_id":"phase-03.../topic-25/notes.md",\n'
    '   "heading":"5.3 HNSW ...","lines":[134,158],"url":"...#L134-L158"}],\n'
    ' "abstained":false,"grounded":true}'
))
story.append(PageBreak())

# ================= 9. EVALUATION =================
story.append(P("9. Evaluation Harness", h1))
story.append(P(
    "Golden-set evaluation runs offline with fake providers. Each case is attributed to a pipeline stage "
    "(retrieval / ranking / generation) using the four diagnostic sets: retrieved, prompted, cited, answer.", body
))
story.append(section_table(
    ["Metric", "Target"],
    [
        ["Citation validity (answered)", "100%"],
        ["Groundedness", "≥ 0.95"],
        ["Recall@10", "≥ 0.90"],
        ["False-answer rate", "≤ 5%"],
        ["Over-abstention rate", "≤ 5%"],
        ["p95 latency", "≤ 6 s"],
    ],
    [2.6*inch, 1.0*inch],
))
story.append(Spacer(1, 4))
story.append(P("Dataset schema (JSONL):", body))
story.append(code_block(
    '{"id": "...", "question": "...", "kind": "retrieval",\n'
    ' "gold_doc_id": "...", "gold_chunk_ids": [], "filters": {},\n'
    ' "abstain_expected": false}'
))
story.append(P("Attribution table:", body))
story.append(section_table(
    ["Symptom", "Likely cause", "Fix"],
    [
        ["Gold chunk absent from retrieved", "Retrieval miss (embedding/chunking/filters/ANN)", "Re-chunk, add hybrid/rerank, tune ef_search"],
        ["Gold retrieved, absent from prompted", "Ranking/assembly miss (dedupe/budget/floor)", "Raise budget/top_k, fix dedupe"],
        ["Gold prompted, answer wrong", "Generation miss (prompt/model)", "Tighten instructions, evaluate model"],
        ["Correct refusal to answerable", "Over-abstention / threshold", "Calibrate floor, improve recall"],
    ],
    [1.9*inch, 2.0*inch, 2.2*inch],
))
story.append(PageBreak())

# ================= 10. CONFIG & LOCAL RUN =================
story.append(P("10. Configuration, Local Run & Deployment", h1))
story.append(P("Settings read from <tt>SOURCELINE_*</tt> env vars (and optional <tt>.env</tt>) via pydantic-settings. "
               "The embedding profile key is derived, never accepted from the environment.", body))
story.append(section_table(
    ["Group", "Key variables"],
    [
        ["Core", "ENV, DATABASE_URL, ADMIN_TOKEN, LOG_LEVEL, LOG_FORMAT, PUBLIC_DEBUG"],
        ["Providers", "PROVIDER_MODE (auto|openai|local), OPENAI_API_KEY, OPENAI_BASE_URL, EMBEDDING_MODEL, CHAT_MODEL"],
        ["Retrieval", "TOP_K, CANDIDATE_K, EF_SEARCH, SCORE_FLOOR, LEXICAL_SCORE_FLOOR, CONTEXT_BUDGET_TOKENS"],
        ["Ops", "RATE_LIMIT_PER_MIN, CIRCUIT_FAILURE_THRESHOLD, RETRY_AFTER_CAP_SECONDS"],
        ["Corpus", "CORPUS_ROOT, SOURCE_BASE_URL, EXPECTED_COMMIT, CHUNKER_VERSION"],
    ],
    [1.3*inch, 4.8*inch],
))
story.append(Spacer(1, 4))
story.append(P("One-command local demo (Windows):", body))
story.append(code_block(
    "run_local.bat    # Docker DB -> migrate -> npm build -> ingest -> open http://127.0.0.1:8000/\n"
    "dev_local.bat    # API --reload + Vite dev server on :5173 (proxies /v1 -> :8000)\n"
    "stop_local.bat   # stop the app windows and the DB container (volume kept)"
))
story.append(P("The Compose database publishes host port 55432 (not 5432) so it does not collide with a "
               "host PostgreSQL install. <tt>.env</tt> and <tt>.env.example</tt> use the same port.", body_small))
story.append(Spacer(1, 4))
story.append(P("Manual path (any OS) and Docker quickstart:", body))
story.append(code_block(
    "docker compose up -d db\n"
    "cp .env.example .env   # PROVIDER_MODE=local for the offline demo, or add an API key\n"
    "python -m pip install -e \".[dev]\"\n"
    "python -m sourceline.migrate\n"
    "python -m sourceline.ingest --root ../..\n"
    "python -m uvicorn sourceline.main:app --host 127.0.0.1 --port 8000"
))
story.append(P("Runbook: migrate → ingest (changed) → start/roll API. A profile change is a maintenance window "
               "(full rebuild). Maintenance CLI handles retention (query_logs 30d, ingest_runs 90d, idempotency 24h).", body))
story.append(PageBreak())

# ================= 11. OFFLINE PROVIDERS & FRONTEND =================
story.append(P("11. Offline Providers & the React Frontend", h1))
story.append(P("Provider selection is explicit:", body))
story.append(section_table(
    ["PROVIDER_MODE", "Behaviour", "Use"],
    [
        ["auto", "OpenAI-compatible when a key is present, local otherwise", "default for .env.example"],
        ["local", "Deterministic hashed embedder + extractive answerer", "offline demo / CI"],
        ["openai", "Requires the OpenAI-compatible adapter", "production / real model"],
    ],
    [1.1*inch, 3.4*inch, 1.6*inch],
))
story.append(Spacer(1, 5))
story.append(P("<b>Local embedder.</b> <tt>providers/local.py</tt> normalises text, drops stopwords, stems simple plurals, "
               "and hashes each term into a fixed 1536-dimension signed vector (L2-normalised). The same text always "
               "maps to the same vector, so ingestion is reproducible and the demo needs no network. Cosine scores are "
               "smaller than a trained model's, so the service automatically applies a lower score floor "
               "(<tt>0.04/0.01</tt>) when the local providers are active; an explicit <tt>SCORE_FLOOR</tt> still wins.", body))
story.append(P("<b>Local answerer.</b> It parses the numbered <tt>&lt;evidence&gt;</tt> blocks, scores candidate lines and "
               "sentences against the question (heading and block facets, label lines, query expansion, bigrams), and "
               "emits an extractive answer where every sentence ends with the marker of the block it came from. Resume "
               "fragments are framed as complete sentences by deterministic intent composers (role/location, companies, "
               "skills, education, certifications, contact, projects, publications) that add grammar around the quoted "
               "facts without inventing new ones. Education answers prefer the Education section over a summary mention; "
               "broad \"key projects\" questions take one sentence per project across retrieved project chunks; project "
               "stacks format repository URLs as \"available at ...\". Pronouns follow the question or resume-like evidence, while generic "
               "documents use neutral \"The document ...\" framing. The strongest chunk may contribute several lines; "
               "any other chunk must score within 80% of it, so an answer does not trail off into unrelated projects. It "
               "abstains when nothing clears the overlap threshold. Because the facts are copied from evidence, the "
               "answer is grounded by construction - the same citation validator still runs.", body))
story.append(P("<b>Overview and history questions.</b> A summary names no token that appears verbatim, so keyword "
               "overlap cannot choose its evidence. Summary intent instead ranks blocks structurally (a "
               "Summary/Profile/About heading first, then retrieval order) and takes the most substantial line from "
               "each leading chunk — one line per chunk, so the overview is not three quotes from one row. Questions "
               "about companies, roles, or tenure accept the <tt>Professional Experience</tt> section as a structural "
               "match even without a sentence-level keyword, and dated entry lines get a bonus, so \"which companies "
               "and when\" returns the dated rows instead of abstaining. Both paths run before the overlap score and "
               "still end in the citation validator.", body))
story.append(P("<b>Profile safety.</b> <tt>PROFILE_KEY</tt> uses <tt>effective_embedding_model</tt> (e.g. "
               "<tt>local-hash-v1</tt>), so local vectors can never be silently mixed with OpenAI vectors. Switching "
               "providers is therefore detected as a profile change and requires a full reindex.", body))
story.append(Spacer(1, 4))
story.append(P("Frontend (React 18 + Vite):", body))
story.append(bullets([
    "<b>Four tabs.</b> Ask (question, scope, filters, citations, abstention card, optional debug payload), "
    "Documents (browse documents and their chunks), Upload PDF (upload, list, delete, ask this PDF), and "
    "How it works (the pipeline explained).",
    "<b>Citations and refusal are first-class UI.</b> Markers in an answer are buttons: clicking one "
    "scrolls to and highlights its card, and hovering a card highlights the matching markers. Each card "
    "shows title, path, page and section, line range, score, excerpt, and a source link. A refusal shows "
    "the typed reason and the closest sources, clearly labelled as not evidence.",
    "<b>The index is inspectable.</b> The Documents tab previews the exact indexed text of each chunk "
    "(from <tt>GET /v1/documents/{doc_key}</tt>), so extraction and chunk boundaries can be checked "
    "without opening the database.",
    "<b>Same origin in production.</b> <tt>npm run build</tt> emits <tt>../static</tt>, which FastAPI mounts at <tt>/</tt>. "
    "The dev server proxies <tt>/v1</tt> to the API. The Dockerfile builds the UI in a Node stage and copies the bundle "
    "into the Python image.",
    "<b>Live service summary.</b> The UI reads the public <tt>GET /v1/stats</tt> endpoint for document/chunk counts, "
    "index status, and the active provider mode.",
    "<b>Suggestions follow the scope.</b> The chips under the question box change with the active question scope: "
    "curriculum questions for the whole corpus, upload-oriented questions for <tt>uploads/</tt>, and for one PDF "
    "the document's section headings (from <tt>GET /v1/documents/{doc_key}</tt>) become chips such as "
    "<i>What does this document say about Technical Skills?</i>, with a generic fallback when headings are only "
    "page markers. Clicking a chip fills and focuses the question box.",
]))
story.append(Spacer(1, 4))
story.append(P("User PDF uploads (<tt>POST /v1/uploads</tt>):", body))
story.append(bullets([
    "<b>Extract, never store.</b> <tt>pypdf</tt> reads selectable text page by page; the service synthesises Markdown "
    "(<tt># Title</tt>, <tt>## Page N</tt>) and discards the raw bytes. Scanned/image-only PDFs fail with a clear "
    "422 instead of indexing empty pages — OCR is out of scope.",
    "<b>Repair before chunking.</b> NFKC normalisation, U+FFFD repair (in-word hyphen, line bullet, otherwise en dash), "
    "bullet-glyph normalisation, and line-break de-hyphenation keep words and list items intact. Recognised headings "
    "become <tt>## Page N — Section</tt>, a page starting mid-section is marked <tt>(continued)</tt>, and short "
    "contact/URL lines get a <tt>Contact:</tt> prefix so a lexical retriever can reach them.",
    "<b>Reuse the whole pipeline.</b> The synthetic Markdown becomes a normal <tt>Document</tt> with "
    "<tt>doc_id=uploads/&lt;sha&gt;-&lt;slug&gt;.pdf</tt> and <tt>doc_type=other</tt>, then the existing chunker, "
    "embedding cache, and upsert transaction run unchanged.",
    "<b>Scope with an existing filter.</b> <tt>filters.path_prefix</tt> is <tt>uploads/</tt> for all uploads or the "
    "exact doc id for one file. No new SQL filter or schema column is needed; the UI exposes the same choice as "
    "Question scope.",
    "<b>Guarded.</b> 15 MB, 150 pages, 1,000,000 extracted characters, minimum 80 characters of text. Upload and "
    "delete are open in local/test and require the admin bearer token in hosted mode; listing is public.",
    "<b>Idempotent and reversible.</b> Identical bytes hash to the same doc id and make zero embedding calls. Delete "
    "removes the document row and its chunks via <tt>ON DELETE CASCADE</tt>, then refreshes index readiness.",
]))
story.append(PageBreak())

# ================= 12. MODULES =================
story.append(P("12. Key Module Walkthrough", h1))
story.append(section_table(
    ["Module", "Layer", "Responsibility"],
    [
        ["config.py", "Foundation", "Validated settings + derived PROFILE_KEY, provider mode"],
        ["domain/corpus.py", "Domain", "Discovery, normalisation, hashing, manifest"],
        ["domain/chunking.py", "Domain", "Structural Markdown chunker, exact line slices"],
        ["domain/pdf.py", "Domain", "PDF extraction, glyph repair, section-aware Markdown Document"],
        ["domain/tokens.py", "Domain", "Pinned tiktoken counter + budget arithmetic"],
        ["domain/prompt.py", "Domain", "System prompt, sanitisation, evidence packing"],
        ["domain/citations.py", "Domain", "Marker parsing, sentence coverage, truth table"],
        ["domain/abstention.py", "Domain", "Pre/post abstention policy + fixed answer"],
        ["providers/base.py", "Providers", "EmbeddingProvider / ChatProvider protocols"],
        ["providers/local.py", "Providers", "Offline hashed embedder + section-aware extractive answerer"],
        ["providers/fake.py", "Providers", "Deterministic fakes with call counting"],
        ["providers/openai_compatible.py", "Providers", "httpx adapter for OpenAI/Azure/Ollama"],
        ["resilience/*", "Resilience", "classify, retry, deadline, breaker, rate limit"],
        ["persistence/sql.py", "Persistence", "Named parameterised SQL constants"],
        ["persistence/repositories.py", "Persistence", "Documents/chunks/index-state/query-log repos"],
        ["services/ingest.py", "Service", "Plan/diff/embed/upsert/prune, advisory lock"],
        ["services/uploads.py", "Service", "Upload validation, single-doc ingest, delete"],
        ["services/query.py", "Service", "7-stage query orchestration"],
        ["api/routes_query.py", "API", "POST /v1/query"],
        ["api/routes_uploads.py", "API", "POST/GET/DELETE /v1/uploads"],
        ["api/routes_health.py", "API", "Health, readiness, public stats"],
        ["frontend/src/App.jsx", "Frontend", "Ask / Documents / Upload / About UI with citation jumps"],
        ["eval.py", "Evaluation", "Golden harness + attribution + report"],
        ["observability/metrics.py", "Observability", "Counter/gauge/histogram registry"],
        ["maintenance.py", "Ops", "Retention + idempotency expiry"],
    ],
    [1.9*inch, 0.85*inch, 3.35*inch],
))
story.append(PageBreak())

# ================= 13. TESTING =================
story.append(P("13. Testing Strategy", h1))
story.append(section_table(
    ["Suite", "Marker", "Scope"],
    [
        ["unit", "unit", "Pure logic, offline, no external resources"],
        ["integration", "integration", "DB / filesystem repositories"],
        ["contract", "contract", "API boundary schema + error envelope"],
        ["chaos", "chaos", "Fault injection: LLM down, DB down, breaker, 429, timeout"],
        ["e2e", "e2e", "Corpus seeding → citation resolution"],
    ],
    [1.0*inch, 0.8*inch, 4.3*inch],
))
story.append(Spacer(1, 4))
story.append(P("Integration tests skip with a clear message when no database URL is configured. Unit tests use fakes; "
               "only integration tests touch PostgreSQL. The idempotency test asserts <b>zero embedding calls</b> on an "
               "unchanged corpus - the strongest idempotency proof. Offline provider tests cover determinism, vector "
               "normalisation, extractive citation markers, sentence composition and verb agreement, summary breadth "
               "selection, thesaurus query expansion, and abstention on missing evidence. PDF upload tests build "
               "a tiny valid PDF in memory and cover extraction, title/metadata, content-addressed doc ids, size/page/"
               "scanned-text rejection, profile mismatch, and the unchanged-upload zero-embedding path.", body))
story.append(PageBreak())

# ================= 14. STUDY NOTES =================
story.append(P("14. Study Notes: How to Learn From This Project", h1))
story.append(bullets([
    "<b>Read the docs before the code.</b> Each phase references blueprint documents (ingestion.md, "
    "retrieval-and-answering.md, failure-handling.md, etc.) that define exact field names, status codes, and invariants.",
    "<b>Start at M1, not M5.</b> The foundation (config, DB, migrations, health/ready) is what lets a reviewer run the "
    "service. Don't build retrieval before idempotent ingestion is proven.",
    "<b>Idempotency is the theme.</b> Zero embedding calls on unchanged corpus, one transaction per document, advisory "
    "lock, content-addressed chunk IDs — these make re-ingest fast and safe.",
    "<b>Citations are the product.</b> Every factual sentence carries a marker; validation is strict (syntactic + "
    "heuristic) because a false negative (abstain) is preferable to a false positive (uncited claim).",
    "<b>Failure handling is first-class.</b> Degraded modes are labelled, not silent. The chaos matrix proves LLM-down, "
    "DB-down, and 429 paths without real sleeps.",
    "<b>Offline by design.</b> Deterministic local providers make the demo reproducible and testable without a key; the "
    "provider mode is visible in the API and the UI, and the profile key prevents vector mixing.",
    "<b>Evaluate before tuning.</b> The M4 recall baseline is recorded before any threshold is adjusted; the test split "
    "is never tuned on.",
    "<b>Hand-written = understandable.</b> No LangChain/LlamaIndex/ORM means every SQL statement and retry policy is "
    "visible and reviewable — ideal for a portfolio or interview discussion.",
]))
story.append(Spacer(1, 10))
story.append(HRFlowable(width="100%", thickness=0.8, color=colors.HexColor("#9aa7b4")))
story.append(Spacer(1, 6))
story.append(P("Generated study guide for Sourceline (Project 1). Source: phase-03-embeddings-rag/project-01-rag-service.", body_small))
story.append(P("Built with reportlab — offline, deterministic, no external data.", body_small))

# Build PDF
doc = SimpleDocTemplate(
    "Sourceline_Project_Study_Guide.pdf",
    pagesize=letter,
    leftMargin=MARGIN, rightMargin=MARGIN,
    topMargin=0.7*inch, bottomMargin=0.7*inch,
    title="Sourceline Project 1 — Study Guide",
    author="Sourceline Project",
)
doc.build(story)
print("PDF generated: Sourceline_Project_Study_Guide.pdf")
