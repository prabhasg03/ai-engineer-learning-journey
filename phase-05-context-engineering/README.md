# Phase 5 - Context Engineering

This directory contains the Phase 5 topics of the AI engineering learning
sequence. Each topic is self-contained with its own fixture, implementation,
tests, and recorded run output. There is no shared package; every topic runs
offline, deterministically, and stdlib-only (Python 3.12, pytest 9.1.1).

Context engineering sits between RAG and agents deliberately: retrieved
documents and tool results are what arrive IN the window, and everything in
the agents phase depends on curating it well.

## Topics

| Topic | Title | Implementation | Tests | Recorded output | Notes |
|-------|-------|----------------|-------|-----------------|-------|
| 35 | From prompt engineering to context engineering | `topic-35-from-prompt-to-context-engineering/implementation/context_budget_lab.py` | `test_context_budget_lab.py` | `context_budget_lab_cmd_output.txt` | `topic-35-from-prompt-to-context-engineering/notes.md` |
| 36 | Compaction, tool-result clearing, and context resets | `topic-36-compaction-clearing-resets/implementation/compaction_lab.py` | `test_compaction_lab.py` | `compaction_lab_cmd_output.txt` | `topic-36-compaction-clearing-resets/notes.md` |
| 37 | Just-in-time retrieval and progressive disclosure | `topic-37-just-in-time-retrieval/implementation/jit_retrieval_lab.py` | `test_jit_retrieval_lab.py` | `jit_retrieval_lab_cmd_output.txt` | `topic-37-just-in-time-retrieval/notes.md` |

## Conventions

Each topic folder contains:

- `implementation/<module>.py` - the lab implementation, stdlib-only.
- `implementation/test_<module>.py` - pytest suite; run with `python -m pytest -q`.
- `implementation/<module>_cmd_output.txt` - recorded run output, ASCII only.
- `notes.md` - detailed notes: motivation, architecture, measured results,
  failure modes, production checklist, exercises, syllabus mapping, sources.

Run a single topic:

```
cd phase-05-context-engineering/topic-35-from-prompt-to-context-engineering/implementation
python context_budget_lab.py
python -m pytest -q
```

Run all Phase 5 topics:

```
run_topic_tests_phase5.bat
```

## Offline and deterministic

Every lab uses deterministic simulation or rule-based models instead of
external APIs. No API keys, no network, no trained models. The "attention"
model is a softmax over positions; the "model" in the agent labs is a scripted
policy; the token counts are documented proxies. The numbers are measured from
the recorded runs and are reproducible.

## ASCII-only

All recorded command output is ASCII-only (no BOM, no UTF-16, no non-ASCII
characters) to avoid Windows console mojibake. Convert any non-ASCII output
before recording.

## Project linkage

Phase 5 builds on Phases 3 and 4. Project 1
(`phase-03-embeddings-rag/project-01-rag-service`) already assembles a prompt
from retrieved evidence; topic 35 shows how much more than the prompt lands in
the window, topic 36 covers what to do when a long agent transcript fills it,
and topic 37 covers fetching context on demand instead of stuffing it. The
fetch-on-demand pattern is implemented as agentic RAG in topic 43.
