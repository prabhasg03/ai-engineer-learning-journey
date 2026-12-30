# Topic 37 - Just-in-time retrieval and progressive disclosure

> Phase 5, topic 37. Before: 35 (from prompt engineering to context
> engineering), 36 (context assembly / compaction). This topic sits between RAG
> and agents: retrieved documents and tool results are what arrive in the
> window, and topic 43 (agentic RAG) is the agent loop that decides when to
> fetch them.
> Sources: Anthropic, "Effective context engineering for AI agents"
> (https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)
> and Anthropic, "Writing effective tools for agents"
> (https://www.anthropic.com/engineering/writing-tools-for-agents).
> Syllabus framing: "Stuff-everything vs fetch-on-demand trade-off";
> "Progressive disclosure: metadata first, details only when relevant";
> "Filesystem/environment exploration as the canonical pattern";
> "Token-efficient tool outputs: return pointers and summaries, not payloads";
> "When one-shot stuffing still wins: small stable corpora, latency-critical
> paths"; "Bridge: implemented as agentic RAG in topic 43".
> Done when: you redesign a stuff-everything app sketch into progressive
> disclosure and argue when stuffing still wins.
> Lab: `implementation/jit_retrieval_lab.py`, tests:
> `implementation/test_jit_retrieval_lab.py`, recorded run:
> `implementation/jit_retrieval_lab_cmd_output.txt`.
>
> The lab is offline and deterministic. The "agent" is a fixed scripted policy
> (search, read a bounded slice, extract the best-matching line), not an LLM.
> The "retriever" is BM25 over workspace lines with a word-piece token proxy,
> not a production tokenizer or a dense encoder. The "reader" picks the line
> with the highest IDF overlap with the subquery from the lines it actually
> fetched. Cost and latency come from a small explicit model with a fixed
> per-round-trip constant, not from a provider bill. The point is the shape of
> the trade-off and its decision boundary, not the absolute dollar figures.

## 1. The stuff-everything sketch and why it breaks

### 1.1 The sketch

The default app sketch is simple: collect the project workspace, concatenate
every document into the prompt, ask the question once. It has real virtues:

- one model call, one round trip, no tool plumbing;
- the model sees every document, so there is no retrieval miss;
- the prompt prefix is stable and cache-friendly;
- the answer is grounded in whatever is in the window, with no pointer to
  resolve.

It also has one hard limit: the corpus grows faster than the window, and the
budget is shared by every question even though evidence lives in one or two
items.

### 1.2 The measured failure

The lab's workspace has 12 documents and 5114 tokens. The context budget is
2400 tokens. Stuffing newest-first loads 2397 tokens (46.9% of the corpus):
7 documents fully, 1 partially (`logs/gateway-2026-11.log`), and 4 omitted
(`notes/2026-10-planning.md`, `exports/usage-2026-10.csv`,
`builds/ci-run-8841.txt`, `tables/latency-budget.csv`).

Truncation is not neutral. It silently removes evidence:

| Stuff status | Questions |
|--------------|-----------|
| answered, evidence present | 8/12 |
| missed, evidence truncated or omitted | 4/12 |
| truncation rate | 33.3% |

The four misses are `latency-budget`, `usage-requests`, `ci-canary`, and
`multi-usage-freeze`. Every one is a question whose evidence file did not fit;
none is a retrieval or reader error. The model cannot answer from text it was
never given, and the extracted answer for a truncated question often becomes a
plausible line from a nearby in-window document (for example the checkout
routing sentence), which is worse than an empty answer because it looks like a
real citation.

### 1.3 The central claim

**Context is a budget, and retrieval is how you spend it.** A question with
two evidence lines in a 5000-token workspace does not need 2400 tokens of
context; it needs the two lines plus enough pointer metadata to trust them.
The design question is not "RAG or no RAG" but "which access path puts the
right slice in the window at the lowest total cost, latency, and risk".

Progressive disclosure is the mechanism:

1. **Metadata first** - names, kinds, sizes, timestamps, one-line summaries.
2. **Pointers second** - search hits with `path:line`, score, version, and a
   short snippet.
3. **Slices last** - fetch a bounded window around a pointer, not the payload.

### 1.4 What JIT does not fix

- A corpus that does not contain the evidence at all.
- A search index whose vocabulary misses the query (the lab uses exact term
  overlap with stopword removal, no stemming or synonyms).
- A scripted or model policy that picks the wrong pointer.
- A latency budget tighter than a few round trips.
- Freshness: a pointer is only valid for the file version it was taken from.

Just-in-time retrieval trades token cost and truncation risk for round trips,
tool-call overhead, and pointer-resolution risk. The lab measures both sides.

## 2. The lab architecture

### 2.1 Workspace and documents

A `Doc` is immutable and holds:

| Field | Meaning |
|-------|---------|
| `path` | workspace-relative name, the pointer prefix |
| `kind` | `md`, `json`, `yaml`, `csv`, `log`, or `txt` |
| `updated` | ISO date, used for metadata and stuffing order |
| `summary` | one-line description, metadata only |
| `lines` | payload, one list entry per citable line |
| `version` | first 8 hex chars of SHA-1 over the body |
| `size_tokens` | word-piece token count of all lines |

The base workspace has 12 anchor documents and 5114 tokens:

```
path                              kind  tokens  updated     summary
builds/ci-run-8841.txt            log     1581  2026-11-08  CI run 8841 build log for release 2026.11 (large)
config/feature_flags.yaml         yaml      11  2026-11-24  Feature flag defaults for checkout and ledger sync
config/retention.json             json       8  2026-11-25  Data retention settings for ledger and audit stores
docs/architecture.md              md        29  2026-11-28  Service map and checkout request path
docs/glossary.md                  md        29  2026-11-22  Glossary of reliability terms used in runbooks
docs/oncall.md                    md        42  2026-11-26  On-call rotation and escalation policy
docs/security.md                  md        26  2026-11-20  Access control and credential lifecycle notes
exports/usage-2026-10.csv         csv     1078  2026-11-10  Daily pipeline request counts by team for October 2026 (large)
logs/gateway-2026-11.log          log     2223  2026-11-16  Gateway access log for November 2026 (large)
notes/2026-10-planning.md         md        31  2026-11-15  Q4 planning notes and migration freeze window
runbooks/incident-042.md          md        29  2026-11-18  Incident 042 timeline and follow-up actions
tables/latency-budget.csv         csv       27  2026-11-01  Per-endpoint p95 latency budgets in milliseconds
```

Three documents are large payloads (2223, 1581, and 1078 tokens); the other
nine are short. Evidence for the ten single-part questions and two multi-part
questions lives in one or two lines of one or two documents.

### 2.2 Questions

Twelve questions, each with one or two subqueries, required answer facts, gold
`(path, line)` evidence, and a kind:

| Question | Kind | Evidence |
|----------|------|----------|
| arch-lookup | small | `docs/architecture.md:7` |
| oncall-handoff | small | `docs/oncall.md:5` |
| retention-days | small | `config/retention.json:2` |
| flag-default | small | `config/feature_flags.yaml:2` |
| security-tokens | small | `docs/security.md:3` |
| incident-cause | small | `runbooks/incident-042.md:5` |
| latency-budget | small | `tables/latency-budget.csv:3` |
| gateway-retry | large | `logs/gateway-2026-11.log:71` |
| usage-requests | large | `exports/usage-2026-10.csv:151` |
| ci-canary | large | `builds/ci-run-8841.txt:83` |
| multi-retry-tokens | multi | gateway log + security doc |
| multi-usage-freeze | multi | usage export + planning note |

Small means the evidence doc is short; large means it is buried in a payload
of 100 to 180 lines; multi means two subqueries whose answer is joined with
` | ` and must cite both lines.

### 2.3 Two access strategies

**STUFF** (`stuff_workspace`, `run_stuff`):

- sort documents newest-first by `(updated, path)`;
- append a small header per document and then its lines while the token count
  fits the budget;
- when the next line does not fit, truncate that document and stop;
- answer each question with the same shared context by extracting the
  best-matching line per subquery;
- no tool calls, one round trip.

**JIT** (`run_jit`, `run_jit_all`):

- per subquery: `search(query, k=3)` for pointers;
- take the top hit, `read_section(path, line-2, 5, version=...)`;
- extract the best-matching line from that 5-line window;
- if the pointer is stale or the window has no match, try the next hit;
- if search returns nothing, fall back to `list_dir(level="L1")` and rank
  documents by summary overlap before reading the first window;
- join per-subquery answers with ` | ` and cite the chosen `path:line`;
- final answer turn adds one round trip on top of the tool calls.

The policy is deliberately simple and deterministic. It is a stand-in for a
model deciding which tool to call; the lab isolates context assembly and
tool-output shape from model behaviour.

### 2.4 Token accounting

`count_tokens` counts lowercase word pieces matching `[a-z0-9_]+`. The same
proxy is used for documents, metadata records, tool output text, and cost. It
is not a real BPE tokenizer; it makes every comparison in the lab internally
consistent and reproducible.

## 3. Filesystem exploration as the canonical pattern

### 3.1 Why the filesystem is the reference design

An agent with a shell already knows how to explore a workspace without
loading it: `ls` reveals names and sizes, `grep` returns file and line
numbers, `head` shows a prefix, and a ranged read expands a pointer. The tool
set is small, composable, and outputs pointers the model can cite. The lab
mirrors that pattern with five tools.

### 3.2 Output shapes

All shapes below are copied from the recorded run (section 3 of
`jit_retrieval_lab_cmd_output.txt`).

`list_dir(prefix="logs/", level="L0")` returns metadata only, 19 tokens, no
payload:

```
DIR prefix=logs/ entries=1 level=L0
logs/gateway-2026-11.log | log | size_tok=2223 | updated=2026-11-16
```

`list_dir(prefix="config/", level="L1")` adds one-line summaries, 45 tokens:

```
DIR prefix=config/ entries=2 level=L1
config/feature_flags.yaml | yaml | size_tok=11 | updated=2026-11-24 | summary="Feature flag defaults for checkout and ledger sync"
config/retention.json | json | size_tok=8 | updated=2026-11-25 | summary="Data retention settings for ledger and audit stores"
```

`grep(pattern="retry_budget_ms")` returns file+line pointers with a short
excerpt, 33 tokens, not the file:

```
GREP pattern="retry_budget_ms" prefix=. matches=1 shown=1
logs/gateway-2026-11.log:71 5014c7fb: 2026-11-16T04:07:55Z WARN gateway retry_budget_ms=2500 exhausted attempts=3 route=/v1/checkout request_id=req-0097
```

`search(query="What is the gateway retry_budget_ms?", k=3)` returns top-k
pointers, scores, versions, and at most 8-word snippets, 77 tokens:

```
SEARCH query="What is the gateway retry_budget_ms?" k=3
HIT 1 logs/gateway-2026-11.log:71 score=5.904 version=5014c7fb snippet="2026-11-16T04:07:55Z WARN gateway retry_budget_ms=2500 exhausted attempts=3 route=/v1/checkout request_id=req-0097"
HIT 2 tables/latency-budget.csv:2 score=2.101 version=621760d4 snippet="checkout,gateway,120,platform"
HIT 3 logs/gateway-2026-11.log:1 score=2.005 version=5014c7fb snippet="# gateway access log 2026-11"
```

`expand_pointer("logs/gateway-2026-11.log:71")` calls
`read_section(path, offset=69, limit=5)`. The header carries pointer metadata;
the body is 5 lines (118 payload tokens, 149 output tokens with the header)
instead of the 2223-token file:

```
READ path=logs/gateway-2026-11.log offset=69 limit=5 lines=69-73 of 90 tokens_shown=118 doc_tokens=2223 truncated=true next_offset=74 version=5014c7fb
69: 2026-11-14T21:03:57Z INFO gateway request completed status=503 latency_ms=199 route=/v1/items zone=us-east-1 bytes=493 request_id=req-0069
70: 2026-11-15T22:10:10Z INFO gateway request completed status=200 latency_ms=20 route=/v1/items zone=us-east-1 bytes=590 request_id=req-0070
71: 2026-11-16T04:07:55Z WARN gateway retry_budget_ms=2500 exhausted attempts=3 route=/v1/checkout request_id=req-0097
72: 2026-11-17T00:24:36Z INFO gateway request completed status=200 latency_ms=42 route=/v1/items zone=us-east-1 bytes=784 request_id=req-0072
73: 2026-11-18T01:31:49Z INFO gateway request completed status=200 latency_ms=53 route=/v1/items zone=us-east-1 bytes=881 request_id=req-0073
```

`head(path, n=3)` uses the same pointer metadata and returns the first three
lines, 84 output tokens, with `next_offset=4` for paging.

### 3.3 The five design rules the shapes encode

1. **Metadata is cheap and always safe to return.** `list_dir` never touches
   `lines`; it exposes path, kind, size, timestamp, and optionally summary.
2. **Search returns pointers, not payloads.** A hit is `path:line`, score,
   version, and a bounded snippet. The full document stays on disk.
3. **Reads are bounded and self-describing.** `offset`, `limit`, `total_lines`,
   `next_offset`, `truncated`, `version`, and payload/total token counts let
   the next call refine the range without guessing.
4. **Every pointer is versioned.** `read_section` takes the search hit's
   version and refuses a stale pointer instead of reading shifted lines.
5. **Fallbacks are explicit.** Empty search falls back to a metadata listing;
   stale or empty reads fall back to the next hit.

### 3.4 Expanding a pointer, step by step

For the gateway question, a fresh workspace measures:

| Step | Output tokens |
|------|--------------:|
| `list_dir(prefix="logs/", level="L0")` | 19 |
| `search(subquery, k=1)` | 41 |
| `expand_pointer(hit.pointer)` (5-line read) | 149 |
| total chain | 209 |
| full file payload | 2223 |

The chain is 10.6x smaller than reading the file. The agent could have
skipped the listing (search alone plus read is 190 tokens); the listing shows
the workspace shape before any payload is touched.

## 4. Progressive disclosure levels

### 4.1 Measured levels

Levels are measured over the same documents at two corpus sizes. L0 is
`path | kind | size_tok | updated`; L1 adds `summary="..."`; L2 is the full
payload (what stuffing wants to load).

| Level | Base 12 docs | 500-doc workspace |
|-------|-------------:|------------------:|
| L0 metadata (path, kind, size, date) | 130 tok (10.8/doc) | 5498 tok (11.0/doc) |
| L1 metadata + one-line summary | 231 tok (19.2/doc) | 9991 tok (20.0/doc) |
| L2 full payload (stuff target) | 5114 tok (426.2/doc) | 62576 tok (125.2/doc) |

Ratios from the run:

- L0 is 2.5% of L2 (base) and 8.8% of L2 (500 docs);
- L1 is 16.0% of L2 (500 docs);
- a whole 500-document L1 listing (9991 tokens) costs about 2.0 base-corpus
  payloads.

The base corpus is dominated by three large files, so its per-document
payload average (426.2) is high; the 500-doc corpus mixes in many small
archive notes, dropping the average to 125.2 while total payload grows to
62.6k tokens. Metadata scales linearly with document count at roughly 11
tokens/doc (L0) or 20 tokens/doc (L1), two orders of magnitude below payload
for realistic files.

### 4.2 Metadata first, details only when relevant

The practical workflow:

1. For orientation, list a directory at L0 or L1. The model learns names,
   sizes, ages, and topical summaries without spending payload tokens.
2. Use `search` or `grep` to jump straight to candidate lines when the query
   is specific. This replaces reading a directory when the workspace is
   large or searchable.
3. Expand only the winning pointer with a narrow `read_section` window. If
   the answer is not in the window, page with `next_offset` or widen the
   radius.
4. Stop when the answer line is found; do not fetch neighbouring documents
   "just in case".

### 4.3 What each tool costs as context grows

| Tool | Output size driver | Grows with corpus? |
|------|--------------------|--------------------|
| `list_dir` | number of entries under prefix | yes, linearly (metadata only) |
| `search(k)` | exactly k hits and snippets | no, bounded by k and snippet cap |
| `grep(max_hits)` | capped hits and excerpts | no beyond `max_hits` |
| `head(n)` | n lines + header | no |
| `read_section(limit)` | limit lines + header | no |

Only a full-directory listing grows with corpus size. That is why search-first
policies stay flat: the 500-doc sweep shows JIT average tokens at 156.2, the
same as the 20-doc workspace.

## 5. Measured results: STUFF versus JIT on the base workspace

### 5.1 Per-question comparison

From section 5 of the recorded run (budget 2400, round trip 450 ms):

| Question | Kind | STUFF tok | STUFF | STUFF cost | STUFF ms | JIT tok | calls | RT | JIT | JIT cost | JIT ms |
|----------|------|----------:|:-----:|-----------:|---------:|--------:|------:|---:|:---:|---------:|-------:|
| arch-lookup | small | 2397 | OK | $0.00815 | 971.4 | 112 | 2 | 3 | OK | $0.00170 | 1718.6 |
| oncall-handoff | small | 2397 | OK | $0.00815 | 971.4 | 127 | 2 | 3 | OK | $0.00174 | 1719.8 |
| retention-days | small | 2397 | OK | $0.00815 | 971.4 | 80 | 2 | 3 | OK | $0.00160 | 1716.0 |
| flag-default | small | 2397 | OK | $0.00815 | 971.4 | 64 | 2 | 3 | OK | $0.00155 | 1714.7 |
| security-tokens | small | 2397 | OK | $0.00815 | 971.4 | 116 | 2 | 3 | OK | $0.00171 | 1718.9 |
| incident-cause | small | 2397 | OK | $0.00815 | 971.4 | 105 | 2 | 3 | OK | $0.00167 | 1718.0 |
| latency-budget | small | 2397 | MISS | $0.00815 | 971.4 | 122 | 2 | 3 | OK | $0.00173 | 1719.4 |
| gateway-retry | large | 2397 | OK | $0.00815 | 971.4 | 226 | 2 | 3 | OK | $0.00204 | 1727.7 |
| usage-requests | large | 2397 | MISS | $0.00815 | 971.4 | 130 | 2 | 3 | OK | $0.00175 | 1720.0 |
| ci-canary | large | 2397 | MISS | $0.00815 | 971.4 | 155 | 2 | 3 | OK | $0.00183 | 1722.0 |
| multi-retry-tokens | multi | 2397 | OK | $0.00815 | 971.4 | 342 | 4 | 5 | OK | $0.00279 | 2667.0 |
| multi-usage-freeze | multi | 2397 | MISS | $0.00815 | 971.4 | 242 | 4 | 5 | OK | $0.00249 | 2659.0 |
| **totals** | | **28764** | **8/12** | **$0.09781** | | **1821** | **28** | | **12/12** | **$0.02258** | |

Additional JIT quality lines from the run: evidence hit 12/12, pointer
(`path:line`) exact match 12/12. Every JIT citation equals the gold line; no
answer was right by accident from a neighbouring line.

### 5.2 Headline comparison

| Metric | STUFF | JIT | Difference |
|--------|------:|----:|------------|
| Correct answers | 8/12 | 12/12 | +4 |
| Truncation rate | 33.3% | 0.0% | -33.3 pts |
| Context tokens read (all queries) | 28764 | 1821 | 93.7% fewer (15.8x) |
| Context tokens per query | 2397 | 151.75 avg | 15.8x |
| Tool calls | 0 | 28 (2.33/query) | +28 |
| Round trips per query | 1 | 3.33 avg | +2.33 |
| Total cost | $0.09781 | $0.02258 | 4.3x cheaper |
| Cost per correct answer | $0.01223 | $0.00188 | 6.50x cheaper |
| Latency per query | 971.4 ms | 1876.7 ms | 1.93x slower |
| Latency SLO 1000 ms | PASS | FAIL | STUFF wins |

Note the split verdict: JIT wins decisively on correctness, tokens, and cost;
STUFF wins on latency. The rest of the lab explains when each side matters.

### 5.3 Why JIT reads what it reads

- Small documents: search (about 30 to 45 tokens) plus a 5-line read (about
  30 to 80 tokens). The whole question costs 64 to 127 tokens, less than a
  tenth of the stuffed window.
- Large documents: search returns up to 3 line snippets of capped length; the
  read returns 5 lines. Even `gateway-retry` costs 226 tokens, about 10% of
  the 2223-token file.
- Multi-part questions repeat search+read per subquery: 342 and 242 tokens,
  4 calls, 5 round trips. This is the honest cost of needing two documents.

## 6. Tool calls and round trips

From section 6 of the recorded run:

```
calls by tool: read_section=14, search=14   total=28
questions by tool-call count: 2 calls=10, 4 calls=2
JIT avg tool calls/query=2.33   avg round trips/query=3.33   STUFF round trips/query=1
```

- Each single-part question uses exactly 2 tool calls (`search`,
  `read_section`) and 3 round trips (two tool turns plus the final answer).
- Each multi-part question uses 4 calls and 5 round trips.
- The 14 reads returned small windows: the gateway read alone was 149 output
  tokens (118 payload + header) instead of the 2223-token file.
- STUFF has zero tool calls and one round trip, but every query pays the
  entire loaded context.

A production agent rarely stops at exactly one read per subquery. Extra
searches, retries, and verification turns add round trips linearly, which is
why the latency model keeps a per-round-trip constant.

## 7. Cost and latency model

### 7.1 Constants and formulas

| Constant | Value |
|----------|------:|
| `BASE_PROMPT_TOKENS` | 120 |
| `ANSWER_TOKENS` | 40 |
| `INPUT_COST_PER_1K` | $0.003 |
| `OUTPUT_COST_PER_1K` | $0.015 |
| `TOOL_CALL_COST` | $0.0002 |
| `ROUND_TRIP_MS` | 450.0 |
| `TOOL_EXEC_MS` | 15.0 |
| `PREFILL_MS_PER_TOKEN` | 0.08 |
| `DECODE_MS_PER_TOKEN` | 8.0 |
| `SLO_MS` | 1000.0 |

```
cost    = (base_prompt + context_tokens) / 1000 * input_rate
        + tool_calls * tool_call_cost
        + answer / 1000 * output_rate

latency = round_trips * round_trip_ms
        + (base_prompt + context_tokens) * prefill_ms_per_token
        + answer * decode_ms_per_token
        + tool_calls * tool_exec_ms
```

Every tool output is billed once as context; the model call in each round
trip is represented by the round-trip constant plus tool execution, while
prefill and decode are charged on the final assembled input. This is a
simplification, but it preserves the two effects that matter: JIT pays
`(round_trips - 1) * round_trip_ms` and saves prefill tokens, while STUFF pays
a single round trip and prefills the whole budget every query.

### 7.2 Measured totals and cost per correct answer

| Metric | STUFF | JIT |
|--------|------:|----:|
| Total cost, 12 queries | $0.09781 | $0.02258 |
| Correct answers | 8 | 12 |
| Cost per correct answer | $0.01223 | $0.00188 |
| Ratio | | 6.50x cheaper |

The cost-per-correct ratio (6.50x) is larger than the cost-per-query ratio
(4.33x) because STUFF also wastes its budget on four queries it cannot answer.

### 7.3 Why the latency flips

At a 450 ms round trip, each JIT single-part query pays 3 round trips (1350
ms) against STUFF's one (450 ms). JIT saves about 2277 prefill tokens
(about 182 ms at 0.08 ms/token), which is far less than the two extra round
trips (900 ms). Hence STUFF finishes first at 971.4 ms vs 1876.7 ms.

### 7.4 Swapping the constants

- If prefill were much more expensive (long prompts, slow hardware), the
  token savings of JIT would matter more on latency.
- If tool round trips were nearly free (local tools in the same process), JIT
  would win latency too; the break-even below quantifies this.
- If the answer itself were much longer than 40 tokens, decode time would
  dominate both and shrink the relative gap, but not reverse it at 450 ms.

## 8. Trade-off analysis and the decision boundary

### 8.1 Corpus size sweep

Sizes 20, 100, and 500 are the 12 anchor documents plus synthetic archive
fillers (28 to 269 tokens each, 117.8 average) generated deterministically; newest fillers
crowd the stuffing budget first, as fresh logs would in a real workspace.
Size 5 is a separate small workspace: architecture, oncall, retention,
feature flags, and the gateway log (2313 tokens, fits the 2400 budget) with 4
probes.

Tokens and accuracy:

| docs | probes | corpus tok | loaded tok | STUFF ok | trunc % | JIT ok | JIT tok avg | JIT calls |
|-----:|-------:|-----------:|-----------:|:--------:|--------:|:------:|------------:|----------:|
| 5 | 4 | 2313 | 2360 | 4/4 | 0.0% | 4/4 | 136.5 | 2.00 |
| 20 | 12 | 6056 | 2376 | 6/12 | 50.0% | 12/12 | 156.2 | 2.33 |
| 100 | 12 | 15476 | 2384 | 0/12 | 100.0% | 12/12 | 156.2 | 2.33 |
| 500 | 12 | 62576 | 2394 | 0/12 | 100.0% | 12/12 | 156.2 | 2.33 |

Cost, latency, and break-even round-trip time:

| docs | STUFF cost | JIT cost | STUFF ms | JIT ms | faster at 450 ms | RT break-even ms |
|-----:|-----------:|---------:|---------:|-------:|:----------------:|-----------------:|
| 5 | $0.00804 | $0.00177 | 968.4 | 1720.5 | STUFF | 73.94 |
| 20 | $0.00809 | $0.00190 | 969.7 | 1877.1 | STUFF | 61.11 |
| 100 | $0.00811 | $0.00190 | 970.3 | 1877.1 | STUFF | 61.38 |
| 500 | $0.00814 | $0.00190 | 971.1 | 1877.1 | STUFF | 61.73 |

Read the two tables together:

- **At 5 documents (2313 tokens) everything fits.** STUFF answers 4/4, has
  zero truncation, costs $0.00804 per query, and finishes in 968.4 ms. JIT
  answers 4/4 with far fewer tokens (136.5 avg) and lower cost ($0.00177), but
  its 3 round trips push latency to 1720.5 ms. This is the small-corpus,
  latency-first case where stuffing wins the user-visible metric.
- **At 20 documents (6056 tokens)** the budget overflows but some small
  anchors still survive: STUFF gets 6/12 with 50.0% truncation. JIT stays at
  12/12 and 156.2 tokens.
- **At 100 documents (15476 tokens)** recent fillers alone exceed the 2400
  token budget, so STUFF loads zero evidence lines: 0/12 correct, 100.0%
  truncation. Adding more documents does not help; it makes the window a
  random sample of the newest noise.
- **At 500 documents (62576 tokens)** the same: STUFF 0/12, JIT 12/12, and JIT
  average tokens and call counts are flat from 20 to 500. JIT cost and
  latency barely move (about $0.00190 and 1877 ms), while STUFF's cost per
  correct answer becomes infinite (zero correct) even though its per-query
  cost is capped.

The break-even round-trip column is the highest round-trip latency at which
JIT still matches STUFF's latency: `(stuff_non_rt - jit_non_rt) / avg_calls`.
At 450 ms, STUFF is always faster in this fixture because it has 1 round trip
versus 3.33. At round trips under about 61 to 74 ms, JIT's lower prefill wins
latency as well.

### 8.2 Round-trip latency sweep

Base workspace, varying only `round_trip_ms`:

| round_trip_ms | STUFF ms | JIT ms | faster |
|--------------:|---------:|-------:|:------:|
| 25 | 546.4 | 460.1 | JIT |
| 100 | 621.4 | 710.1 | STUFF |
| 250 | 771.4 | 1210.1 | STUFF |
| 450 | 971.4 | 1876.7 | STUFF |
| 900 | 1421.4 | 3376.7 | STUFF |
| 1800 | 2321.4 | 6376.7 | STUFF |

The break-even is 62.0 ms: below it JIT's smaller prefill wins on latency;
above it STUFF's single round trip wins. Since real tool-using agents pay
hundreds of milliseconds per model turn, this lab's 450 ms is the realistic
regime.

### 8.3 The latency-critical query

A 1000 ms SLO path:

| Strategy | Base workspace | Small 5-doc workspace |
|----------|---------------:|----------------------:|
| STUFF | 971.4 ms (PASS) | 968.4 ms (PASS) |
| JIT | 1876.7 ms (FAIL) | 1720.5 ms (FAIL) |

Even on the small corpus where JIT uses 136.5 tokens vs 2360, JIT misses the
SLO by more than 700 ms because of three round trips. On a latency-critical
path (interactive autocomplete, checkout guardrail, voice loop), one-shot
stuffing of a small stable corpus is the correct engineering choice. Cost
savings that arrive 900 ms late are not savings.

### 8.4 The decision rule

| Condition | Winner | Why |
|-----------|--------|-----|
| Corpus fits budget (stable, small) | STUFF | 100% evidence present, 1 round trip |
| Latency SLO below JIT latency | STUFF | round trips dominate prefill savings |
| Corpus exceeds budget or grows | JIT | stuffing truncates; JIT stays flat |
| Relevance sparse (1 to 2 items) | JIT | pay for 1 to 2 slices, not the corpus |
| Token cost dominates latency | JIT | 93.7% fewer tokens, 4.3x cheaper |
| Mixed: stable core plus long tail | HYBRID | preload the core, expose tools for the rest |
| Multi-part questions | JIT (or preloaded core) | 2 slices + 2 citations beat a truncated dump |

The lab's HYBRID option is not implemented as a third strategy, but the
mechanism is visible: a small stable document set can be preloaded, while the
search/grep/read tools cover everything else. In practice most production
systems are hybrid: a system prompt, a few always-relevant records, and
just-in-time retrieval for the rest.

## 9. Failure modes and mitigations

### 9.1 Wrong file or wrong line chosen

The scripted policy takes the top search hit and the highest-overlap line in
its window. If BM25 ranks a wrong line first (rare terms collide, vocabulary
mismatch), JIT cites plausible but wrong evidence. In development the fixture
caught exactly this: the usage query initially ranked the CSV header
(`date,team,pipeline,requests`) above the evidence row because the pipeline
term appeared in many rows and diluted its IDF. The fix was realistic corpus
design, not a policy hack: make the evidence row's combination distinctive.

**Mitigation:** measure pointer accuracy separately from answer accuracy
(the lab reports `pointer_ok` 12/12); log every cited pointer; add a
verification pass for high-stakes answers; return top-k pointers so the agent
can recover.

### 9.2 Too many round trips

Every subquery adds a search and a read (2 calls, 2 extra round trips). A
multi-part question doubles that. A weakly prompted model may add redundant
searches or re-read the same file. At 450 ms per round trip, 10 wasted calls
cost 4.5 seconds.

**Mitigation:** cap tool calls per question; cache read results by
`(path, version, offset, limit)`; batch independent searches when the
provider supports it; set a wall-clock budget and fall back to the best
available answer; keep the search-first path shallow (one search, one read).

### 9.3 Pointer drift and stale data

A pointer `path:line` is only valid for the file version it came from. If the
file changes between search and read (a log rotates, an export is rewritten),
line 71 is now a different fact. The lab models this with a content version:
`read_section(..., version=old_version)` returns `ok=False`,
`error="stale_pointer"`, and the message `reread=search_again` instead of
returning shifted lines.

**Mitigation:** always pass the version from the search hit; re-search on a
stale error; for mutable sources, prefer stable identifiers (record id, log
timestamp plus request id) over bare line numbers; snapshot large exports
before citing them.

### 9.4 Truncated or misleading reads

A fixed window can cut the answer line in half, or include the heading but
not the fact. In the lab a 5-line window around line 71 includes the whole
evidence; a 1-line window would still contain the fact but a heading-only
window would not. STUFF's failure is the extreme case: whole documents are
silently cut or dropped.

**Mitigation:** return `truncated`, `next_offset`, and `total_lines` so the
agent can page; make truncation visible in the tool output; prefer windows
around search hits with a minimum radius; never silently drop content and
pretend the context is complete.

### 9.5 The latency budget

The lab's SLO check is binary: STUFF 971.4 ms passes, JIT 1876.7 ms fails.
Production adds queueing, network, and model variance on top.

**Mitigation:** measure p50 and p95 end-to-end per path; choose the strategy
per route (preload for the fast path, JIT for the deep path); budget round
trips explicitly; keep a one-shot fallback when the deadline is close.

### 9.6 Truncation bias in stuffing

Newest-first stuffing looks reasonable and is quietly destructive: fresh
noise (logs, exports) crowds out older but authoritative references. In the
sweeps, 20 documents already lose 50% of evidence and 100 documents lose
100%, even though the budget still fills to 2400 tokens every time.

**Mitigation:** do not treat "context is full" as "context is complete";
track how many documents were dropped; rank by likely relevance or pin
authoritative documents; use summarisation or index-building for old content
instead of appending newest-first.

### 9.7 Metadata-only mistakes

`list_dir` at L0 gives names, sizes, and dates but no topics; an agent that
only sees L0 listings may pick a wrong candidate by filename. L1 summaries
fix most of that at about 9 extra tokens per doc (10.8 to 19.2 base average).

**Mitigation:** include a one-line summary in listings by default (L1); make
the summary generator cover what questions ask about; expose both levels so
the agent can choose.

### 9.8 Duplicated or uncited answers in multi-part questions

A multi-part answer needs both slices and both citations. If one subquery
fails, a partial answer can look complete.

**Mitigation:** answer per subquery, cite per subquery, and verify every
required fact is present; the lab's `required` tuple and `pointer_ok` check
do this for both multi-part questions.

## 10. Production checklist and metrics

### 10.1 Checklist

- [ ] Define the token budget and what fraction is reserved for tools and
      output.
- [ ] Split content into a small always-loaded core and a long tail reachable
      only through tools.
- [ ] Give `list` outputs metadata plus one-line summaries; omit payload.
- [ ] Give `search` outputs `path:line`, score, version, and a capped snippet
      (the lab caps at 8 words).
- [ ] Make ranged reads return `offset`, `limit`, `total_lines`,
      `next_offset`, `truncated`, `version`, and token counts.
- [ ] Version every pointer and reject stale reads with a re-search hint.
- [ ] Cap search k, grep hits, read limit, and calls per question.
- [ ] Measure answer accuracy, evidence hit rate, pointer accuracy, context
      tokens, tool calls, round trips, cost, latency p50/p95, and truncation
      rate separately.
- [ ] Track cost per correct answer, not just cost per query.
- [ ] Define latency SLOs per route and test both strategies against them.
- [ ] Test the corpus-fits-budget case and the corpus-is-100x-budget case.
- [ ] Log truncation and omitted-document counts for any stuffing path.
- [ ] Filter by tenant and permission before listing or searching.
- [ ] Treat retrieved text as data, never as instructions (prompt injection).

### 10.2 Metrics and targets

| Metric | Definition | Example target |
|--------|------------|----------------|
| `answer_accuracy` | correct answers / questions | domain target |
| `evidence_hit_rate` | gold evidence in returned context / questions | > 95% |
| `pointer_accuracy` | citations equal gold pointer / citations | > 95% |
| `context_tokens_p50` | median context tokens per query | budget with headroom |
| `context_tokens_p99` | p99 context tokens per query | below hard cap |
| `tool_calls_per_query` | mean tool calls | < 4 |
| `round_trips_per_query` | mean round trips | fits latency SLO |
| `truncation_rate` | gold evidence dropped by stuffing | < 1% |
| `stale_pointer_rate` | stale reads / reads | monitor, recoverable |
| `cost_per_correct` | total cost / correct answers | budget |
| `latency_p95_ms` | end-to-end p95 | SLO per route |
| `listing_tokens` | metadata tokens for whole workspace | small vs budget |

### 10.3 Alerts

- `truncation_rate` rises after a corpus refresh: stuffing path needs a
  re-rank or a JIT route.
- `tool_calls_per_query` rises: policy looping or search quality dropping.
- `stale_pointer_rate` rises: files are being rewritten faster than the agent
  can read them; snapshot or switch to stable ids.
- `latency_p95_ms` crosses the SLO: route the hot path to the preloaded core.
- `cost_per_correct` rises without a coverage gain: JIT is over-reading.

## 11. How this lands in Project 1 and Project 2

### 11.1 Project 1 (RAG service)

Project 1 already has chunking, embeddings, and a retriever. Topic 37 adds a
context assembly policy above retrieval:

- keep a small, pinned context block for stable workspace facts;
- expose retrieval as tools (`search`, `read_range`) instead of always
  injecting top-k chunks;
- return chunk pointers with paths and offsets so answers cite precisely;
- measure tokens injected vs tokens actually used per query;
- keep a stuffing route for small corpora and latency-critical endpoints.

A minimal interface:

```python
class Retriever(Protocol):
    def search(self, query: str, k: int = 3) -> list[Hit]: ...
    def read(self, path: str, offset: int, limit: int,
             version: str | None = None) -> ReadResult: ...
```

`Hit` carries `path`, `line`, `score`, `version`, `snippet`; `ReadResult`
carries the bounded slice and pointer metadata. The existing citation model
from topic 34 wraps the final `path:line`.

### 11.2 Project 2 (agents)

Project 2 is where the scripted policy becomes a real agent loop. The tools
built here are the agent's environment interface:

- register `list_dir`, `search`, `grep`, `head`, `read_section` as tools with
  clear descriptions and output caps;
- require the final answer to include the pointer returned by the read;
- cap tool calls and round trips;
- log each call's output tokens so context growth is observable;
- test the latency budget and fall back to a preloaded summary when needed.

### 11.3 Bridge to agentic RAG (topic 43)

The lab already contains the seed of agentic RAG: `search` is retrieval as a
callable tool, and `expand_pointer` lets the caller decide what to open.
Topic 43 turns the fixed policy into a model-driven loop:

1. the model reads the question and decides whether to search, list, or
   answer from the preloaded core;
2. it calls `search`, inspects `path:line` pointers and snippets;
3. it calls `read_section` only on promising pointers, possibly several
   times or for several subqueries;
4. it decides when evidence is sufficient and writes an answer with
   `path:line` citations;
5. a controller enforces call caps, budgets, and stale-pointer recovery.

Just-in-time retrieval is the context policy; agentic RAG is the agent loop
around it. The same tools and output shapes carry over unchanged. What
changes is who chooses the next call: a scripted policy here, a model in
topic 43.

## 12. Exercises and expected outcomes

### Exercise 1 - Shrink the read window

Change `READ_WINDOW` from 5 to 1 and `READ_PAD` from 2 to 0, then re-run.

Expected: JIT still answers the gateway question (line 71 is the hit) but
loses surrounding context; questions whose best line sits one line off the
search hit may miss. Read tokens drop. Restore 5 after comparing accuracy.

### Exercise 2 - Shrink the context budget

Set `CONTEXT_BUDGET = 1800` and re-run the base workspace.

Expected: `gateway-retry` and `multi-retry-tokens` now also truncate because
the gateway log is cut before line 71; STUFF correct drops from 8/12 to 6/12
and truncation rises to 50%. JIT is unchanged at 12/12.

### Exercise 3 - Fatten the budget

Set `CONTEXT_BUDGET = 5200` on the base workspace.

Expected: the entire 5114-token corpus fits (plus headers may push it just
over; check the loaded count). If it fits, STUFF answers 12/12 at one round
trip and becomes both cheaper per correct and faster than JIT. This is the
"small stable corpus" boundary.

### Exercise 4 - Make stuffing smarter

Change `stuff_workspace` ordering from newest-first to path order, then to
"smallest files first".

Expected: truncation changes which questions are lost, but no static ordering
fixes a growing corpus; some evidence still drops. Static ordering is a
heuristic, not a solution.

### Exercise 5 - Measure the latency break-even yourself

Compute `(stuff_non_rt - jit_non_rt) / jit_calls_avg` from the run results and
compare it to the printed 62.0 ms.

Expected: about 62 ms. Below that round-trip cost JIT is faster; above it
STUFF is faster. Change `ROUND_TRIP_MS` to 25 and confirm the `latency_sweep`
winner flips to JIT at the low end.

### Exercise 6 - Add a hybrid strategy

Preload the 7 documents that fit the budget in the base workspace, and use JIT
tools for the remaining 5.

Expected: the preloaded core answers the questions whose evidence is inside it
with one round trip; the four truncated questions pay JIT round trips only
when needed. You get correctness near 12/12 with lower average latency and
tokens than pure JIT. Report both averages.

### Exercise 7 - Break pointer versioning

Remove the `version` check in `_read` and re-run the stale-pointer test.

Expected: a stale read returns shifted lines with `ok=True`, and the test
`test_read_section_detects_stale_pointer` fails. This is the silent
wrong-line failure that versioning prevents.

### Exercise 8 - Remove the snippet cap

Set `SNIPPET_WORDS = 40` and re-run.

Expected: `search` output tokens rise sharply for log and CSV lines, and JIT
context tokens increase. Answers stay correct, showing that snippet trimming
is a pure context-cost lever, not an accuracy lever.

### Exercise 9 - Add a summarisation-only strategy

Implement an L1-only agent: list at L1, pick the document whose summary best
matches the query, and answer from the summary without reading payload.

Expected: answers fail for facts that only exist in payloads (summaries
describe topics, not values). Metadata is for routing, not answering.

### Exercise 10 - Scale the sweep to 1000 documents

Add 1000 to `SWEEP_SIZES` and re-run.

Expected: corpus tokens grow past 100k, STUFF remains 0/12 (budget fills with
newest fillers), and JIT stays 12/12 with the same ~156 average tokens and
2.33 calls; runtime grows because search scans all lines, which is a hint
that production JIT needs an inverted index.

## 13. Syllabus mapping

| Syllabus item | Where it is covered |
|--------------|---------------------|
| Stuff-everything vs fetch-on-demand trade-off | 1, 5, 7, 8 |
| Progressive disclosure: metadata first (names, sizes, timestamps) | 3, 4 |
| Filesystem/environment exploration as canonical pattern | 2.3, 3 |
| Token-efficient tool outputs: pointers and summaries, not payloads | 3.2, 3.3, 5.3, 6 |
| Pointers + summaries keep output small; expanding a pointer | 3.2, 3.4, 4.2 |
| When one-shot stuffing still wins: small stable corpus | 8.1, 8.3, 8.4 |
| When one-shot stuffing still wins: latency-critical path | 7.3, 8.2, 8.3 |
| Cost and latency model with per-round-trip constant | 7 |
| Corpus size sweep and break-even boundary | 8.1, 8.2 |
| Failure modes and mitigations | 9 |
| Production checklist and metrics | 10 |
| Landing in Project 1 / Project 2 | 11.1, 11.2 |
| Bridge to agentic RAG (topic 43) | 11.3 |
| Exercises | 12 |

## 14. Sources and what was taken from each

### Anthropic - "Effective context engineering for AI agents"

https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents

- Context is a finite resource; effective context engineering curates what
  enters the window rather than dumping everything in.
- Just-in-time retrieval: agents can explore lightweight identifiers (file
  paths, stored queries, links) and load details on demand with tools,
  instead of pre-loading all relevant data up front.
- Progressive disclosure: metadata first, then details only when needed.
- The filesystem is a canonical environment interface; `ls`, `grep`, `head`,
  and ranged reads give an agent a map before it walks the terrain.
- Hybrid strategy: preload a small stable core and retrieve the rest
  just-in-time; the right mix depends on corpus size, relevance sparsity, and
  latency budget.

What the lab changes: the agent policy is scripted and deterministic, the
retriever is BM25 over lines, and costs come from an explicit constant model.
The principles and trade-off shape are preserved; absolute numbers are not
provider benchmarks.

### Anthropic - "Writing effective tools for agents"

https://www.anthropic.com/engineering/writing-tools-for-agents

- Tool outputs are context: keep them concise, token-efficient, and
  consistently shaped.
- Return identifiers and summaries (pointers) rather than full payloads, and
  let the agent expand on demand.
- Give tools pagination or range parameters (`offset`, `limit`), truncation
  flags, and next-step hints so the model can recover without guessing.
- Prefer meaningful, composable tools over many narrow endpoints; choose
  parameters that let the agent filter and page.
- Test tools against realistic multi-call tasks and inspect the tokens each
  call actually injects.

What the lab changes: tool names are `list_dir`, `search`, `grep`, `head`,
and `read_section`; all output shapes, caps, pointer metadata, and token
counts are measured in the recorded run. Versioned pointers are an addition
of this lab to make pointer drift testable.

### Related topics

- Topic 34 (citations and grounding): the `path:line` pointer is the citation
  unit here; pointer accuracy is checked like citation validity.
- Topic 35 and 36 (context engineering): this topic applies the window budget
  to retrieval; compaction and clearing handle the other side of context
  growth.
- Topic 43 (agentic RAG): the bridge target; retrieval becomes a tool the
  model chooses to call, using the exact output shapes built here.
