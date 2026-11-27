# Phase 4 - RAG Production

This directory contains the Phase 4 topics of the AI engineering learning
sequence. Each topic is self-contained with its own fixture, implementation,
tests, and recorded run output. There is no shared package; every topic runs
offline, deterministically, and stdlib-only (Python 3.12, pytest 9.1.1).

## Topics

| Topic | Title | Implementation | Tests | Recorded output | Notes |
|-------|-------|----------------|-------|-----------------|-------|
| 29 | Chunking strategies | `topic-29-chunking-strategies/implementation/chunking_lab.py` | `test_chunking_lab.py` | `chunking_lab_cmd_output.txt` | `topic-29-chunking-strategies/notes.md` |
| 30 | Hybrid search | `topic-30-hybrid-search/implementation/hybrid_search_lab.py` | `test_hybrid_search_lab.py` | `hybrid_search_lab_cmd_output.txt` | `topic-30-hybrid-search/notes.md` |
| 31 | Reranking | `topic-31-reranking/implementation/rerank_lab.py` | `test_rerank_lab.py` | `rerank_lab_cmd_output.txt` | `topic-31-reranking/notes.md` |
| 32 | Query rewriting | `topic-32-query-rewriting/implementation/query_rewrite_lab.py` | `test_query_rewrite_lab.py` | `query_rewrite_lab_cmd_output.txt` | `topic-32-query-rewriting/notes.md` |
| 33 | Metadata filtering | `topic-33-metadata-filtering/implementation/metadata_filter.py` | `test_metadata_filter.py` | `metadata_filter_cmd_output.txt` | `topic-33-metadata-filtering/notes.md` |
| 34 | Citations and grounding | `topic-34-citations-grounding/implementation/citation_lab.py` | `test_citation_lab.py` | `citation_lab_cmd_output.txt` | `topic-34-citations-grounding/notes.md` |
| 34a | Document parsing | `topic-34a-document-parsing/implementation/parse_lab.py` | `test_parse_lab.py` | `parse_lab_cmd_output.txt` | `topic-34a-document-parsing/notes.md` |
| 34b | OCR | `topic-34b-ocr/implementation/ocr_lab.py` | `test_ocr_lab.py` | `ocr_lab_cmd_output.txt` | `topic-34b-ocr/notes.md` |
| 34c | Metadata enrichment | `topic-34c-metadata-enrichment/implementation/enrich_lab.py` | `test_enrich_lab.py` | `enrich_lab_cmd_output.txt` | `topic-34c-metadata-enrichment/notes.md` |
| 34d | Parent-child retrieval | `topic-34d-parent-child-retrieval/implementation/parent_child_lab.py` | `test_parent_child_lab.py` | `parent_child_lab_cmd_output.txt` | `topic-34d-parent-child-retrieval/notes.md` |
| 34e | Corrective RAG | `topic-34e-corrective-rag/implementation/crag_lab.py` | `test_crag_lab.py` | `crag_lab_cmd_output.txt` | `topic-34e-corrective-rag/notes.md` |
| 34f | Self-RAG | `topic-34f-self-rag/implementation/selfrag_lab.py` | `test_selfrag_lab.py` | `selfrag_lab_cmd_output.txt` | `topic-34f-self-rag/notes.md` |
| 34g | Graph RAG | `topic-34g-graph-rag/implementation/graphrag_lab.py` | `test_graphrag_lab.py` | `graphrag_lab_cmd_output.txt` | `topic-34g-graph-rag/notes.md` |
| 34h | Multimodal RAG | `topic-34h-multimodal-rag/implementation/multimodal_lab.py` | `test_multimodal_lab.py` | `multimodal_lab_cmd_output.txt` | `topic-34h-multimodal-rag/notes.md` |

## Conventions

Each topic folder contains:

- `implementation/<module>.py` - the lab implementation, stdlib-only.
- `implementation/test_<module>.py` - pytest suite; run with `python -m pytest -q`.
- `implementation/<module>_cmd_output.txt` - recorded run output, ASCII only.
- `notes.md` - detailed notes: motivation, architecture, measured results,
  failure modes, production checklist, exercises, syllabus mapping, sources.

Run a single topic:

```
cd phase-04-rag-production/topic-34h-multimodal-rag/implementation
python multimodal_lab.py
python -m pytest -q
```

Run all Phase 4 topics:

```
run_topic_tests_phase4.bat
```

## Offline and deterministic

Every lab uses deterministic simulation or rule-based models instead of
external APIs. No API keys, no network, no trained models. The "embeddings" are
hashed or sparse; the "readers" are structural parsers over synthetic fixtures.
The numbers are measured from the recorded runs and are reproducible.

## ASCII-only

All recorded command output is ASCII-only (no BOM, no UTF-16, no non-ASCII
characters) to avoid Windows console mojibake. Convert any non-ASCII output
before recording.

## Project linkage

Phase 4 builds on Phase 3 (`phase-03-embeddings-rag/project-01-rag-service`),
which has chunking, tokens, and a BM2R/embedding retrieval path. Phase 4 topics
are optional modules that plug into that path: metadata filtering (33),
citations (34), parsing (34a), OCR (34b), enrichment (34c), parent-child
retrieval (34d), corrective RAG (34e), Self-RAG (34f), Graph RAG (34g), and
multimodal RAG (34h).
