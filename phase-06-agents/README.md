# Phase 6 - Agents

This directory contains the Phase 6 topics of the AI engineering learning
sequence. Each topic is self-contained with its own fixture, implementation,
tests, and recorded run output. There is no shared package; every topic runs
offline, deterministically, and stdlib-only (Python 3.12, pytest 9.1.1).

The phase starts at the smallest honest agent, built by hand before any
framework: a while-loop over a messages array with tool dispatch and explicit
stop conditions.

## Topics

| Topic | Title | Implementation | Tests | Recorded output | Notes |
|-------|-------|----------------|-------|-----------------|-------|
| 38 | The agent loop | `topic-38-the-agent-loop/implementation/agent_loop_lab.py` | `test_agent_loop_lab.py` | `agent_loop_lab_cmd_output.txt` | `topic-38-the-agent-loop/notes.md` |

## Conventions

Each topic folder contains:

- `implementation/<module>.py` - the lab implementation, stdlib-only.
- `implementation/test_<module>.py` - pytest suite; run with `python -m pytest -q`.
- `implementation/<module>_cmd_output.txt` - recorded run output, ASCII only.
- `notes.md` - detailed notes: motivation, architecture, measured results,
  failure modes, production checklist, exercises, syllabus mapping, sources.

Run a single topic:

```
cd phase-06-agents/topic-38-the-agent-loop/implementation
python agent_loop_lab.py
python -m pytest -q
```

Run all Phase 6 topics:

```
run_topic_tests_phase6.bat
```

## Offline and deterministic

Every lab uses deterministic simulation or rule-based models instead of
external APIs. No API keys, no network, no trained models. The "model" is a
scripted policy over the messages array; tools are local functions; token
counts and prices are documented proxies. The numbers are measured from the
recorded runs and are reproducible.

## ASCII-only

All recorded command output is ASCII-only (no BOM, no UTF-16, no non-ASCII
characters) to avoid Windows console mojibake. Convert any non-ASCII output
before recording.

## Project linkage

Phase 6 builds on Phase 5 (`phase-05-context-engineering`) and on tool calling
(topic 17) and failure handling (topic 19). The hand-rolled loop here is the
substrate that later topics extend: workflow vs agent (39), state and memory
(40), planning (41), multi-step tools (42), agentic RAG (43), and LangGraph
(44). It is also the base for Project 2 (AI Data Analyst).
