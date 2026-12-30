# Topic 35 - From Prompt Engineering to Context Engineering

> Phase 5, topic 35. Before: 9 (prompts), 14 (structured outputs and tool
> schemas), 17 (tool use), 26 (the plain RAG pipeline), 27 (prompt construction
> from retrieved context). Source: Anthropic, "Effective context engineering
> for AI agents". The syllabus frames the topic as the shift from writing one
> perfect prompt to curating the optimal set of tokens at every inference.
> Lab: `implementation/context_budget_lab.py`, tests:
> `implementation/test_context_budget_lab.py`, recorded run:
> `implementation/context_budget_lab_cmd_output.txt`.
>
> **Done when:** you can define the discipline in interview form and explain
> attention budget and context rot without notes. Sections 1, 3, and 15 give
> the interview script and the no-notes explanation.
>
> The lab is offline and deterministic. It is a scale model of the composition
> problem, not a trained language model. Tokens are counted with a small regex
> tokenizer, the reader is a deterministic oracle-with-attention, and
> attention is a softmax over token positions with a U-shaped positional prior
> plus a fixed boost for a needle span. There is no model call, no network, no
> API key, and no hidden randomness. The measured numbers are reproducible on
> any Python 3.12 interpreter; they are not benchmark results from any model
> provider.

## 1. The definition shift

### 1.1 The old sentence

Prompt engineering asks:

```
How do I word the prompt so the model does the right thing?
```

That question assumes the prompt is the main variable and the rest of the
window is background. It was a reasonable default for single-turn chat. It is
the wrong frame for a support agent, a RAG service, or a tool-using loop.

### 1.2 The new sentence

**Context engineering is the discipline of curating the optimal set of tokens
that enter the model's context window at every inference.**

The operative words:

- **optimal set**, not maximal set. More tokens can lower quality and always
  raise cost and latency.
- **every inference**, not once at the start. In a loop the window changes on
  every tool call, every retrieval, every turn. The curation decision is
  repeated.
- **tokens that enter the window**, from every source: system prompt, tool and
  MCP schemas, retrieved documents, message history, tool results, and the
  user question itself.
- **smallest possible set of high-signal tokens**, the guiding principle.

Prompt engineering is still necessary. It just moves down one layer: it owns
the instruction layer inside a window whose other contents are usually
larger, staler, or noisier than the prompt.

### 1.3 Interview form: the 60-second answer

> **Q: What is context engineering?**
>
> Context engineering is the discipline of curating the optimal set of tokens
> that enter the model's context window at every inference. Prompt
> engineering asks what to tell the model; context engineering asks what
> deserves to be in the window right now from every source - system prompt,
> tool and MCP schemas, retrieved documents, message history, and tool results
> - and where it should sit. The goal is the smallest possible set of
> high-signal tokens for the task, not a single perfect prompt. The reason is
> the attention budget: the window can be far below the hard token limit and
> still lose facts buried in the middle under filler, a failure called context
> rot. Practically it is a stack of four layers: prompt, context, harness, and
> loop.

### 1.4 Interview follow-ups

**Q: How is that different from prompt engineering?**

> Prompt engineering is the wording of the instruction layer. Context
> engineering treats the entire window as a budgeted artifact and makes an
> explicit decision about every component at each step. In the lab the system
> prompt is 1,022 of 4,897 tokens in the stuffed window, only 20.9 percent;
> the other 3,875 tokens are uncurated tools, history, docs, and tool results.
> A better prompt cannot repair the other 79.1 percent.

**Q: What is an attention budget?**

> The model has a finite capacity to attend to tokens in the window at each
> step. Every token competes for some of that attention. A fact the answer
> depends on is in the window only if it wins enough attention; adding
> unrelated tokens dilutes the share available to it. Context rot is the
> measurable consequence: recall of the same fact degrades as the window
> fills, even when the total stays below the hard token limit.

**Q: What is context rot?**

> Context rot is the degradation of recall and reasoning as the context grows
> or fills with low-signal tokens. It is not a cliff at the token limit; it is
> a gradient. In the lab's attention model a 6-token needle is recalled at
> every depth from a 512-token window (11/11 depth positions) but only at the
> edges from a 7,680-token window (4/11 positions, edge mean attention 0.3698
> against 0.1268 in the middle). The hard limit is 8,192 tokens; rot starts far
> below it.

**Q: Why does this matter more now?**

> Long-running agents accumulate tool results, retrieval, and history across
> many steps. The window becomes a working set, not a single prompt. Costs and
> latency scale with input tokens. And failures are silent: the fact is
> present, the model just stops using it reliably. That is why curation is
> measured with evals instead of judged by reading the prompt.

**Q: What are the four layers?**

> Prompt, context, harness, loop. Prompt is what the model is asked to do.
> Context is which tokens from every source occupy this window. Harness is
> what tools exist, what schemas cost, and how results are trimmed or cleared.
> Loop is when to retrieve, compact, reset, or stop across steps. See section
> 11 for the full map.

### 1.5 The sentence in the other direction

A useful compression for review:

```
prompt engineering : one message, worded well
context engineering: one inference, with the right tokens and nothing else
```

The output of context engineering is not a prompt. It is a **window**: an
ordered, budgeted, measured set of tokens built for one inference from a set
of candidate sources.

## 2. Why the discipline shifted

### 2.1 From one message to a working set

Four changes moved the bottleneck:

1. **Tools and MCP schemas.** A tool-using agent carries schemas for every
   tool it can call. Twelve verbose schemas are 881 tokens in the lab before a
   single user fact is added. The schema set is a context cost that buys
   capability, not answer content.
2. **RAG became normal.** Retrieved documents are now the largest single
   component: 1,965 tokens, 40.1 percent of the stuffed window in the lab.
   Retrieval decides candidates; composition decides what actually enters.
3. **Multi-turn and multi-step state.** Histories and tool results accumulate.
   The lab's 16-turn support history is 591 tokens; the three raw tool
   results are 425 tokens. In a real loop both grow every iteration.
4. **Long context did not remove the middle.** Larger windows raise the hard
   limit, not necessarily the reliability of any given fact inside them.

### 2.2 The silent failure mode

A wrong answer often leaves a visible trace: a fetch error, a blank page, a
raised exception. Context rot does not. The evidence is in the window; the
retrieval hit rate is 100 percent; the prompt is clear; and the answer still
misses the buried fact. That is why the discipline needs a budget and an
eval, not a strong opinion about prompt phrasing.

### 2.3 The guiding principle

```
smallest possible set of high-signal tokens
```

Both halves matter. "Smallest possible" attacks dilution and cost. "High
signal" forbids cutting the evidence the answer needs. The lab's curated
window is the smallest set that keeps every required fact: 242.2 tokens per
query on average against 4,894.6 for the stuffed window, and it answers 10/10
against 3/10. Over-pruning is tested in Exercise 3 and fails loudly in the
lab's output ("insufficient evidence; missed: ...").

## 3. Everything in the window besides your prompt

### 3.1 The inventory

For the Lumen Cloud support agent scenario, a stuffed window is composed of
six named components in a fixed order:

| Component | What it holds | Stuffed tokens (rate-limit task) | Share |
|---|---|---:|---:|
| `system_prompt` | role, rules, tool policy, escalation routing, response format | 1,022 | 20.9% |
| `tool_schemas` | 12 verbose tool schemas with purpose, parameters, returns, notes, contract | 881 | 18.0% |
| `message_history` | 16 turns of customer conversation with pinned facts | 591 | 12.1% |
| `retrieved_docs` | 8 policy documents in full | 1,965 | 40.1% |
| `tool_results` | 3 raw tool results: account, usage, ticket | 425 | 8.7% |
| `question` | the current support question | 13 | 0.3% |
| **TOTAL** | | **4,897** | **100.0%** |

At 4,897 tokens this is 59.8 percent of the 8,192-token hard budget. It is not
a stress test at the limit; it is a plausible default when nobody curates.

### 3.2 Prompt-only mindset versus context-engineered curation

The same task ("What is the API rate limit for Acme's Scale plan project?")
under two mindsets:

| Component | Prompt-only: stuffed tokens | Share | Cost | Context-engineered: curated tokens | Share | Cost |
|---|---:|---:|---:|---:|---:|---:|
| `system_prompt` | 1,022 | 20.9% | $0.00307 | 82 | 32.8% | $0.00025 |
| `tool_schemas` | 881 | 18.0% | $0.00264 | 18 | 7.2% | $0.00005 |
| `message_history` | 591 | 12.1% | $0.00177 | 105 | 42.0% | $0.00032 |
| `retrieved_docs` | 1,965 | 40.1% | $0.00590 | 32 | 12.8% | $0.00010 |
| `tool_results` | 425 | 8.7% | $0.00128 | 0 | 0.0% | $0.00000 |
| `question` | 13 | 0.3% | $0.00004 | 13 | 5.2% | $0.00004 |
| **TOTAL** | **4,897** | **100.0%** | **$0.01469** | **250** | **100.0%** | **$0.00075** |

The prompt-only column puts effort into a 1,022-token prompt and leaves 3,875
tokens of uncurated payload (79.1 percent of the window). The curated column
is 250 tokens total, 19.6x smaller, with 7,942 tokens of headroom, and its
largest component is now the 105-token compacted history, not the prompt.

Note the paradox in the curated column: the system prompt is only 32.8
percent of the curated window yet it is 82 tokens instead of 1,022. Trimming
the prompt matters, but it is not the main saving. The main savings come from
the components a prompt-only mindset never looks at.

### 3.3 Where tokens hide in real systems

- **Tool schemas**: each parameter description, enum, example, and error
  contract is billed on every call. Twelve tools at roughly 70 tokens each is
  already 881 tokens with contract boilerplate.
- **Retrieved documents**: top-k retrieval stuffed in full is the biggest
  single line. The lab's 8 docs are 1,965 tokens; only one 32-token excerpt is
  needed for the rate-limit task.
- **Message history**: repeated pleasantries, pasted logs, and resolved
  tangents stay in the window unless compacted. The lab's stale turns carry
  five durable facts that fit in 105 tokens as a pinned digest plus the last
  two turns.
- **Tool results**: raw payloads contain fields no one needs for the answer.
  Account raw is 152 tokens and summary is 29; usage raw is 159 and summary
  23; ticket raw is 179 and summary 18.
- **The question itself**: tiny in this lab (13 tokens), but it must not be
  crowded out; it is the query the model is trying to answer.

## 4. The lab architecture

### 4.1 Records

The module is built from frozen dataclasses:

| Record | Purpose |
|---|---|
| `Needle` | the exact fact phrase a query needs, plus its answer string |
| `Query` | name, question, needles, answer, relevant tools/docs/results |
| `ToolSpec` | tool name, terse short schema for curated windows, verbose schema for stuffed |
| `Doc` | doc id, title, full body, high-signal excerpt |
| `Turn` | role, text, optional pinned fact kept by history compaction |
| `ToolResult` | call id, raw payload, one-line summary |
| `Component` | one named window component and its text |
| `Window` | mode, query name, ordered components; renders and tokenizes |
| `BudgetLine` | component tokens, budget share, input cost |
| `NeedleRecall` | whether the needle was found, its start/length, attention, recalled flag |
| `QueryResult` | answer, correct flag, tokens, costs, latency, fill, per-needle recalls |
| `RotPoint` | rot curve point: fill, recalled depths, middle attention, mean attention |
| `DepthPoint` | position table point: depth, start token, attention, recalled flag |
| `LeverRow` | component, lever description, stuffed/curated/saved tokens, saved percent |
| `Layer` | order, name, owner, scope, artifact, failure_if_ignored |

### 4.2 Tokenizer

`tokenize(text)` uses the regex `[a-z0-9]+(?:[._/-][a-z0-9]+)*` on lowercased
text. It drops punctuation, keeps dates such as `2026-11-01` and numbers such
as `2.1` as single tokens, and strips trailing punctuation. This matters more
than it looks: an early version used whitespace splitting, so `incident.` did
not match the needle `incident` and six needles silently reported "not found".
The notes call that out in Exercise 7 because real tokenizers have the same
class of mismatch against string search.

`count_tokens(text)` is `len(tokenize(text))`. It is a transparent proxy, not
a provider tokenizer. All comparisons in the lab use the same proxy for both
sides.

### 4.3 Window assembly

`build_stuffed_window(query)`:

```
system_prompt   = VERBOSE_SYSTEM_PROMPT (all sections)
tool_schemas    = 12 verbose schemas + shared contract line
message_history = all 16 turns verbatim
retrieved_docs  = all 8 documents, full bodies
tool_results    = all 3 raw results
question        = "question: " + query.question
```

`build_curated_window(query)`:

```
system_prompt   = TRIMMED_SYSTEM_PROMPT (eight essential lines)
tool_schemas    = query.relevant_tools (3 of 12), terse one-line schemas
message_history = pinned digest from all turns + last 2 turns
retrieved_docs  = query.relevant_docs (0 or 1), excerpt only
tool_results    = query.relevant_results (0 or 1), one-line summary
question        = unchanged
```

Components always appear in the same order so the inventory table and the
lever table reconcile one-to-one. Empty curated components are kept with
zero tokens rather than omitted, which is why the curated rate-limit window
shows `tool_results` at 0 tokens.

### 4.4 Attention model

The model is deliberately small and explainable:

```
prior(x) = 0.5 * exp(-x / 0.18) + 0.5 * exp(-(1 - x) / 0.18)
logit(j) = 1.0 * ln(prior(j / (N - 1)) + eps) + signal(j)
P(j)     = exp(logit(j)) / sum_k exp(logit(k))
recall   = P(needle span) = sum_{j in needle} P(j)
```

- `N` is the total number of tokens in the assembled window.
- `x` is the relative position `j / (N - 1)` in `[0, 1]`.
- `prior(x)` is a U-shaped positional prior: a primacy lobe decaying from the
  start plus a recency lobe decaying from the end, each with width 0.18 of the
  window.
- `signal(j)` is `+6.0` for tokens inside the needle span and `0` for every
  other token.
- A fact is **recalled** when its attention mass is at least `0.25`.

Why this produces context rot: filler tokens each contribute
`exp(1.0 * ln(prior(x))) = prior(x)` to the softmax denominator. The integral
of `prior(x)` over `[0, 1]` is about 0.179, so the filler mass grows roughly
linearly with `N`. The needle mass is fixed in position and length. As `N`
grows, share falls. A middle-position needle has the smallest `prior`, so it
rots first; needles near either edge keep the largest prior and survive
longest.

Why this produces lost-in-the-middle: `prior(0.5)` is `0.0622` while
`prior(0.05)` is about `0.381`. The edge gets roughly six times the prior
weight of the middle before any needle bonus is applied.

What it is not: a transformer, a head-level attention analysis, or a claim
about any specific model. It is a one-line dilution + position prior model
that makes the two failure modes measurable and reproducible. The notes treat
the absolute threshold as a lab parameter, not a universal constant.

### 4.5 Reader and evaluator

`evaluate_query(window, query)` tokenizes the rendered window, locates every
required needle span with `find_span`, computes its softmax attention mass,
and marks the query correct only if every needle is found and recalled.
Otherwise the answer string is `insufficient evidence; missed: <labels>`.
This isolates composition from generation quality: a correct answer here
means "the evidence was in the window and won enough attention", not "the
model wrote a nice sentence".

### 4.6 Cost and latency model

| Quantity | Formula | Value in lab |
|---|---|---|
| Input cost | `tokens / 1000 * 0.003` | $0.003 per 1K input tokens |
| Output cost | `24 / 1000 * 0.015` | $0.00036 fixed per query |
| Total cost | input + output | |
| Latency | `80 + tokens / 1000 * 120 + 24 * 12` ms | 80 ms base + 120 ms/1K prefill + 12 ms per output token |

Every query has the same 24-token answer, so cost and latency differences
between modes come from input length. The model is linear on purpose: it
makes token savings legible as dollars and milliseconds, and it is the first
thing to replace with provider measurements in production.

### 4.7 Scenario content

- **Account**: Acme Logistics, `acct-8841`, Scale plan, region `eu-west`.
- **Tools**: 12 (lookup_account, search_runbooks, get_usage, get_ticket,
  create_ticket, update_ticket, list_invoices, issue_refund, rotate_api_key,
  list_webhooks, replay_webhook, schedule_maintenance). Relevant shortlist is
  3 per query.
- **Docs**: 8 (refund policy, SLA and service credits, API key rotation, data
  residency, API rate limits, SSO setup, onboarding, webhooks). Only docs 2-5
  contain needles; 6-8 are realistic filler that still consumes tokens and
  attention.
- **History**: 16 turns with five pinned facts (plan and region, key rotation,
  SSO requirement, active users, DPA signature).
- **Tool results**: `call-account`, `call-usage`, `call-ticket` with raw
  payloads and one-line summaries.

### 4.8 Ten evaluation queries

| Query | Needle (required fact) | Curated source |
|---|---|---|
| `rate-limit` | `600 requests per minute` | doc-api-rate-limits excerpt |
| `sla-credit-window` | `within 14 days of the incident` | doc-sla-credits excerpt |
| `renewal-date` | `contract renews on 2026-11-01` | call-account summary |
| `usage-overage` | `2.1 million overage requests` | call-usage summary |
| `key-rotation-grace` | `valid for 24 hours after rotation` | doc-key-rotation excerpt |
| `dpa-signed` | `DPA addendum was signed on 2026-10-02` | pinned history digest |
| `active-users` | `180 active users out of 250 seats` | pinned history digest |
| `data-region` | `primary data is stored in Frankfurt` | doc-data-residency excerpt |
| `uptime-sla` | `99.9 percent uptime SLA` | doc-sla-credits excerpt |
| `open-ticket` | `ticket T-4471 is open at severity 2` | call-ticket summary |

Note that `key-rotation-grace` is answered in the baseline too only if the key
rotation doc sits in the recency lobe; in the measured run it lands at
attention 0.18 and misses. The three baseline hits are the three tool-result
queries placed last, in the recency lobe.

## 5. Measured results: inventory

The recorded run is `implementation/context_budget_lab_cmd_output.txt`. Every
number in this section is copied from it.

### 5.1 Setup (output section 1)

```
scenario: Lumen Cloud support agent, account acct-8841 (Acme Logistics)
hard window budget: 8192 tokens
input price: $0.0030/1K tokens; output price: $0.0150/1K tokens
fixed answer length: 24 tokens
latency estimate: 80 ms + 120 ms/1K input + 12 ms/output token
eval queries: 10
```

### 5.2 Stuffed versus curated for the rate-limit task (output section 2)

| Component | Stuffed | Share | Cost | Curated | Share | Cost |
|---|---:|---:|---:|---:|---:|---:|
| `system_prompt` | 1,022 | 20.9% | $0.00307 | 82 | 32.8% | $0.00025 |
| `tool_schemas` | 881 | 18.0% | $0.00264 | 18 | 7.2% | $0.00005 |
| `message_history` | 591 | 12.1% | $0.00177 | 105 | 42.0% | $0.00032 |
| `retrieved_docs` | 1,965 | 40.1% | $0.00590 | 32 | 12.8% | $0.00010 |
| `tool_results` | 425 | 8.7% | $0.00128 | 0 | 0.0% | $0.00000 |
| `question` | 13 | 0.3% | $0.00004 | 13 | 5.2% | $0.00004 |
| **TOTAL** | **4,897** | **59.8% of budget** | **$0.01469** | **250** | **3.1% of budget** | **$0.00075** |

Headline from the run: prompt-only system prompt is 1,022 tokens (20.9
percent of the stuffed window); the other 3,875 tokens are uncurated payload.
The curated window is 250 tokens total with 7,942 tokens of headroom, 19.6x
smaller.

## 6. Measured results: attention budget and context rot

### 6.1 Model parameters (output section 3)

```
prior(x) = 0.5*exp(-x/0.18) + 0.5*exp(-(1-x)/0.18), logit = 1.0*ln(prior) + signal
needle span: 6 tokens with signal +6.0; recall when attention >= 0.25
```

### 6.2 Rot curve as the window fills

A 6-token needle is placed at each of 11 depths
`0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95` inside a
window of the stated fill. "Depth recall" is how many of those 11 positions
clear the 0.25 threshold; "middle attn" is attention at depth 0.50.

| Fill tokens | Fill % of 8,192 | Depth recall | Middle attention | Mean attention |
|---:|---:|---:|---:|---:|
| 512 | 6.2% | 11/11 | 0.6214 | 0.7851 |
| 1,024 | 12.5% | 11/11 | 0.4506 | 0.6573 |
| 2,048 | 25.0% | 11/11 | 0.2907 | 0.5054 |
| 3,072 | 37.5% | 8/11 | 0.2146 | 0.4145 |
| 4,096 | 50.0% | 8/11 | 0.1701 | 0.3528 |
| 5,120 | 62.5% | 6/11 | 0.1409 | 0.3077 |
| 6,144 | 75.0% | 6/11 | 0.1202 | 0.2732 |
| 7,168 | 87.5% | 4/11 | 0.1048 | 0.2458 |
| 7,680 | 93.8% | 4/11 | 0.0985 | 0.2341 |
| 8,192 | 100.0% | 4/11 | 0.0929 | 0.2235 |

Reading the curve:

- Recall is non-increasing as fill grows: 11, 11, 11, 8, 8, 6, 6, 4, 4, 4.
- The middle position is the first to fail: at 2,048 tokens (25.0 percent of
  the limit) its attention is 0.2907 and still recalled; at 3,072 tokens
  (37.5 percent) it is 0.2146 and missed.
- At 6,144 tokens (75.0 percent of the limit), only 6 of 11 depths are still
  recalled. At 93.8 percent, only 4 of 11 remain, and those are the two edge
  pairs.
- Every row is at or below the hard limit. Context rot is not overflow; it is
  dilution inside a legal window.

### 6.3 Position effects: primacy, recency, lost in the middle

At a fixed fill of 7,680 tokens, a 6-token needle at each depth (output
section 4):

| Depth | Start token | Attention | Recalled |
|---:|---:|---:|:---:|
| 0.05 | 384 | 0.4012 | OK |
| 0.10 | 768 | 0.3377 | OK |
| 0.20 | 1,536 | 0.2303 | MISS |
| 0.30 | 2,304 | 0.1552 | MISS |
| 0.40 | 3,072 | 0.1123 | MISS |
| 0.50 | 3,840 | 0.0985 | MISS |
| 0.60 | 4,607 | 0.1125 | MISS |
| 0.70 | 5,375 | 0.1556 | MISS |
| 0.80 | 6,143 | 0.2309 | MISS |
| 0.90 | 6,911 | 0.3384 | OK |
| 0.95 | 7,295 | 0.4020 | OK |

Edge mean attention over the four depths `0.05, 0.10, 0.90, 0.95` is 0.3698;
middle mean over `0.30..0.70` is 0.1268. The edge is 2.9x the middle. This is
the lab's measured version of primacy/recency and lost-in-the-middle.

The small asymmetry between 0.05 (0.4012) and 0.95 (0.4020) comes from a
6-token span starting at a rounded token index: the span's centre is slightly
past the nominal depth at the end. The test allows 1 percent tolerance.

### 6.4 What this predicts for the stuffed window

At 4,897 tokens (59.8 percent fill), the stuffed window's layout is roughly:

- system prompt: 0.00 to 0.21 of the window (primacy region, but no needles);
- tool schemas: 0.21 to 0.39 (no needles);
- history: 0.39 to 0.51 (history needles, attention around 0.15-0.18, missed);
- docs: 0.51 to 0.91 (doc needles around 0.54-0.81, attention 0.11-0.21, missed);
- tool results: 0.91 to 1.00 (recency region, attention 0.37-0.58, recalled).

That predicts 3/10 correct for stuffed: the three tool-result queries
(`renewal-date`, `usage-overage`, `open-ticket`). The measured run agrees.

## 7. Measured results: curated versus stuffed

### 7.1 Per-query trace (output section 5)

| Query | Stuffed | Stuffed tokens | Stuffed attention | Curated | Curated tokens | Curated attention | Curated cost | Curated latency |
|---|---|---:|---:|:---:|---:|---:|---:|---:|
| `rate-limit` | MISS | 4,897 | 0.18 | OK | 250 | 0.89 | $0.00111 | 398.0 ms |
| `sla-credit-window` | MISS | 4,899 | 0.16 | OK | 262 | 0.93 | $0.00115 | 399.4 ms |
| `renewal-date` | OK | 4,891 | 0.37 | OK | 228 | 0.94 | $0.00104 | 395.4 ms |
| `usage-overage` | OK | 4,896 | 0.41 | OK | 235 | 0.93 | $0.00106 | 396.2 ms |
| `key-rotation-grace` | MISS | 4,896 | 0.18 | OK | 253 | 0.94 | $0.00112 | 398.4 ms |
| `dpa-signed` | MISS | 4,895 | 0.15 | OK | 232 | 0.84 | $0.00106 | 395.8 ms |
| `active-users` | MISS | 4,892 | 0.18 | OK | 230 | 0.85 | $0.00105 | 395.6 ms |
| `data-region` | MISS | 4,892 | 0.21 | OK | 243 | 0.94 | $0.00109 | 397.2 ms |
| `uptime-sla` | MISS | 4,893 | 0.11 | OK | 256 | 0.88 | $0.00113 | 398.7 ms |
| `open-ticket` | OK | 4,895 | 0.58 | OK | 233 | 0.95 | $0.00106 | 396.0 ms |

Every curated query has attention at least 0.84 (it can sit in a small window
without losing the fact). Every stuffed miss has attention at most 0.21, below
the 0.25 threshold. The stuffed misses are exactly the facts in the middle:
five documents and two history facts. The stuffed hits are the three facts in
the recent tool results.

### 7.2 Summary table (output section 6)

| Metric | Stuffed | Curated | Ratio |
|---|---:|---:|---:|
| Answer correct | 3/10 | 10/10 | |
| Accuracy | 30.0% | 100.0% | 3.33x |
| Tokens per query | 4,894.6 | 242.2 | 20.21x |
| Total tokens (10 queries) | 48,946 | 2,422 | |
| Max window fill | 59.8% | 3.2% | |
| Total cost (10 queries) | $0.15044 | $0.01087 | 13.84x |
| Cost per query | $0.01504 | $0.00109 | 13.84x |
| Cost per correct answer | $0.05015 | $0.00109 | 46.15x |
| Latency per query | 955.4 ms | 397.1 ms | 2.41x |
| All windows within budget | True | True | |

Observations:

- Curated uses 20.21x fewer input tokens and is 13.84x cheaper per query.
- Curated latency is 2.41x lower in the linear model. Decode time for the
  24-token answer (288 ms) is fixed, so the ratio is smaller than the token
  ratio; prefill is 587.4 ms stuffed versus 29.1 ms curated.
- Cost per correct answer improves 46.15x: the stuffed window pays to carry
  evidence it then fails to recall.
- The baseline max fill is 59.8 percent of the hard budget. It never overflows
  and still misses 7 of 10. This is the central measured claim of the lab.

### 7.3 Why curated wins on both axes

The usual trade-off is quality against cost: send less and risk missing
evidence. Curated wins on both because the baseline is not merely large, it
is badly composed. It contains every required fact already, so no recall
capability is added; the facts are simply diluted and placed in the middle.
Curation removes filler and moves the remaining facts into a short window.
The lab's general point is not "always cut tokens"; it is that **unmeasured
stuffing is a quality tax and a cost tax at once**.

## 8. Curation levers and their trade-offs

### 8.1 Measured lever savings (output section 7)

Token totals summed across all 10 queries, each lever applied in its
component:

| Component | Stuffed tokens | Curated tokens | Saved | Saved % | Lever |
|---|---:|---:|---:|---:|---|
| `system_prompt` | 10,220 | 820 | 9,400 | 92.0% | trim verbose prompt to essential rules |
| `tool_schemas` | 8,810 | 183 | 8,627 | 97.9% | shortlist 3 of 12 tools and use terse schemas |
| `message_history` | 5,910 | 1,050 | 4,860 | 82.2% | compact stale turns into pinned facts + last 2 turns |
| `retrieved_docs` | 19,650 | 181 | 19,469 | 99.1% | prune to the high-signal doc excerpt |
| `tool_results` | 4,250 | 82 | 4,168 | 98.1% | keep only relevant calls and one-line summaries |
| `question` | 106 | 106 | 0 | 0.0% | unchanged |
| **TOTAL** | **48,946** | **2,422** | **46,524** | **95.1%** | |

The savings reconcile exactly with the totals: 48,946 - 2,422 = 46,524.

### 8.2 Lever 1: trim the system prompt

Stuffed prompt is 1,022 tokens; curated prompt is 82. It keeps role, source
disciplines, exactness, safety boundaries, and the JSON answer contract, and
drops repeated tone advice, long escalation matrices, and formatting
restatements.

Trade-off: prompts often carry non-negotiable compliance, safety, or output
schema details. Dropping a line can change behaviour in edge cases. The lever
is not "shorten the prompt blindly"; it is "remove restatement, keep
load-bearing rules, and verify with evals". When a rule is load-bearing, keep
it pinned at the top where primacy applies rather than duplicating it in
five places.

### 8.3 Lever 2: shortlist tools and terse schemas

Stuffed has 12 verbose schemas plus a repeated contract line (881 tokens in
the rate-limit task, 8,810 summed across queries because every query sees all
12). Curated shows only the 3 tools relevant to the query with one-line
schemas (18 tokens for rate-limit, 183 summed across queries; 97.9 percent
saved).

Trade-offs:

- Shortlists can hide the one tool the model needed. In a real agent, keep a
  discovery path (search tools by name, or a compact catalogue) rather than
  deleting the long tail.
- Terse schemas can lose parameter constraints and error semantics. Keep
  required/optional, types, units, and side-effect warnings; drop marketing
  prose and duplicated examples.
- Shortlist selection can be rule-based per task intent, as in this lab, or
  model-selected from a tool index. Measure tool-selection accuracy, not only
  token savings.

### 8.4 Lever 3: prune retrieved documents

The stuffed window carries all 8 documents in full (1,965 tokens per query;
19,650 summed across queries). Curated carries at most one excerpt (32 tokens
for the rate-limit task; 181 summed across queries; 99.1 percent saved).

Trade-offs:

- Pruning is lossy. If the required fact is in the dropped document, the
  answer becomes "insufficient evidence". Exercise 3 measures this failure
  directly.
- Excerpts can remove qualifiers attached to the fact. Keep the sentence with
  the fact and its conditions; drop surrounding onboarding and marketing.
- Multi-hop questions may need two excerpts. The lab's curated queries are
  single-fact by design; a real pipeline must size the evidence budget by
  expected hop count and keep citation ids stable after pruning.

### 8.5 Lever 4: compact history

Stuffed history is 16 turns (591 tokens per query; 5,910 summed). Curated
history is a pinned digest of five durable facts plus the last two turns (105
tokens; 1,050 summed; 82.2 percent saved).

Trade-offs:

- Compaction is lossy. The digest keeps exact numbers, dates, and ids
  (`180 active users out of 250 seats`, `DPA addendum was signed on
  2026-10-02`); dropping those would lose answers.
- Stale facts can conflict with fresh tool results. Pin facts with their
  source and age; prefer fresh tool output when they disagree.
- The lab's pinned digest is hand-authored. In production, a compaction step
  writes the digest (topic 36), and its recall must be evaluated separately
  from the retriever.

### 8.6 Lever 5: trim tool results

Stuffed carries three raw results (425 tokens per query; 4,250 summed).
Curated keeps only the relevant call's one-line summary (0 to 29 tokens; 82
summed; 98.1 percent saved).

Trade-offs:

- Raw results are often the citation source. A summary must preserve exact
  values, ids, status, and pointers to the raw record so the answer remains
  auditable.
- Stale or re-fetchable results should be cleared rather than summarised
  (topic 36). The lab keeps no stale results in curated windows.
- Trimming too aggressively can drop a caveat that changes the answer. Keep
  the field names that carry conditions (`contract renews on ...`, `severity
  2`, `overage requests`).

### 8.7 Cross-lever interactions

The lever table sums component savings, but the quality effect is
interactive. Removing docs alone can reveal an excerpt in a slightly shorter
window; removing tools and prompt as well moves it further from the middle
and shrinks the denominator. That is why the lab's advice is to measure the
whole window on a query set, not to optimise one component in isolation.

### 8.8 Ordering as a lever (not counted in the savings table)

The components are ordered so the question is last (recency), the system
prompt is first (primacy), and tool results sit near the end. This ordering is
not neutral: in the stuffed window the three tool-result queries are the only
ones that pass because they sit in the recency lobe. Reordering components
can change which facts survive without changing token count at all
(Exercise 2). Production ordering should be tested like any other lever:
put the current question and the highest-signal facts where the model attends
best, and never rely on middle placement for critical evidence.

## 9. Why the lab is a scale model

### 9.1 What is real in the lab

- **The accounting.** Every token in every component is counted, priced, and
  reconciled. The stuffed window is 4,897 tokens; the curated window for the
  same task is 250. The lever table sums to the totals.
- **The composition problem.** The same six sources a production agent window
  has are present: system prompt, tool schemas, history, retrieved docs, tool
  results, question.
- **The failure boundary.** Evidence present in the window can still be
  missed because of dilution and position. Stuffed answers 3/10 while
  containing every required fact; curated answers 10/10 while containing only
  the required facts.
- **The trade-offs.** Each lever is lossy in some way; the exercises break
  each one and measure the consequence.

### 9.2 What is simplified

| Real system | Lab stand-in | Why it is acceptable |
|---|---|---|
| Model tokenizer | regex tokenizer | deterministic, inspectable, same units both sides |
| Transformer attention | softmax over positions with U-shaped prior | isolates dilution and position from generation quality |
| Model reading the answer | oracle-with-attention | a correct answer means the fact was in the window and recalled |
| Hand-authored curations | rule-based relevant tools/docs/results per query | isolates composition from retrieval quality |
| Provider token prices | flat $0.003/1K in, $0.015/1K out | linear, easy to replace with measured prices |
| Provider latency | linear prefill + fixed decode | shows the shape of the trade-off, not a latency SLO |
| Prompt compaction | hand-written pinned digest | topic 36 replaces it with a compaction step |

### 9.3 How to run and read the output

```
cd phase-05-context-engineering/topic-35-from-prompt-to-context-engineering/implementation
python context_budget_lab.py
python -m pytest -q
```

Nine numbered output sections:

1. Scenario and window budget: constants and the 10 questions.
2. Window inventory: stuffed versus curated for the rate-limit task.
3. Attention budget and context rot: the rot curve from 512 to 8,192 tokens.
4. Position effects: attention-by-depth table at 7,680 tokens.
5. Curated versus stuffed per query: status, tokens, attention, cost, latency.
6. Summary: correctness, tokens, cost, latency, ratios.
7. Curation levers: token savings summed over all queries.
8. Layer-stack map: prompt, context, harness, loop.
9. Takeaways: four measured sentences.

The test suite has 24 tests. It checks the cost and latency math, tokenizer
behaviour, budget-line sums, window token counts, needle presence in both
windows, rot curve monotonicity, the U-shaped position table, curated versus
stuffed correctness and token counts, lever reconciliation, layer ordering,
run result consistency, and ASCII-only printed output.

### 9.4 Design notes worth stealing

- **Keep a per-component inventory.** If you cannot name the token cost of
  every component, you cannot find the bloat.
- **Evaluate the window, not the retriever alone.** The stuffed baseline has
  100 percent needle presence and 30 percent correctness. Retrieval metrics
  would call that perfect.
- **Make the curated window answerable.** Every curated query includes exactly
  the needle it needs; no query wins by accident.
- **Print the ratios.** 20.21x fewer tokens and 3/10 -> 10/10 correctness make
  the lesson legible in one line.

## 10. Failure modes and mitigations

### 10.1 Prompt-only mindset

The team rewrites the system prompt repeatedly while all other components
grow unchecked. In the lab the prompt is 20.9 percent of the stuffed window;
79.1 percent is payload nobody is curating.

**Mitigation:** account for the whole window per query, publish the component
breakdown, and put budget owners on each component.

### 10.2 Context rot below the hard limit

The window is at 59.8 percent of the limit, every token fits, and 7 of 10
answers miss because evidence is diluted and in the middle.

**Mitigation:** treat fill as a soft budget with a knee, not just a hard cap.
Track recall against fill on a needle eval, and alert when the window grows
past the measured knee on the query mix.

### 10.3 Lost in the middle

The same fact recalled at depth 0.05 (attention 0.4012) or 0.90 (0.3384) can
fail at depth 0.50 (0.0985). Long retrieved documents put key sentences in
the middle by construction.

**Mitigation:** put high-signal facts and the question near the edges; lead
with the answer-bearing excerpt; summarise or drop the middle of long docs;
test ordering changes with the position table.

### 10.4 Over-pruning drops the needed fact

If the relevant doc excerpt is removed for `rate-limit`, the query returns
`insufficient evidence; missed: rate limit`. Token savings look great and
accuracy falls.

**Mitigation:** prune by signal with a recall-first check; keep a golden set
of facts per query; only prune what the grader proves irrelevant; measure
accuracy and tokens together.

### 10.5 Stale or conflicting history

The customer said one thing earlier; a fresh tool result says another. If
both are in the window with equal weight, the model may quote the stale one.

**Mitigation:** timestamp facts, pin source and age, prefer fresh tool
results, and let compaction replace stale claims with a note plus a pointer.

### 10.6 Compaction loss

The pinned digest keeps numbers, dates, and ids, not full chat. A fact that
only existed in a dropped turn is gone unless the digest captured it.

**Mitigation:** evaluate compaction on fact recall, not on summary fluency;
keep exact values; keep a pointer to the raw transcript when allowed.

### 10.7 Tool shortlist hides the right tool

Three of twelve tools are shown. If the query intent is misclassified, the
needed tool is absent and the agent stalls or substitutes a write tool.

**Mitigation:** keep a tool-discovery path, log shortlist decisions, measure
tool-selection accuracy, and never shortlist away safety controls such as
confirmation hooks.

### 10.8 Terse schemas lose constraints

Short schemas save tokens but can drop required/optional, units, side-effect
warnings, or error semantics. A tool call then fails validation or performs
the wrong write.

**Mitigation:** keep types, required fields, units, and side-effect flags;
drop prose and duplicated examples; test schema shortening against
function-call validity.

### 10.9 Raw tool result bloat

Raw payloads contain fields no answer needs and can carry untrusted text.
They grow the window and can inject instructions.

**Mitigation:** return summaries plus pointers, keep exact ids and values for
citations, treat output as data, and clear stale re-fetchable results
(topic 36).

### 10.10 Token accounting mismatch

The lab's first whitespace tokenizer attached sentence punctuation to words
(`incident.`), so six needles reported "not found". A real provider tokenizer
can also disagree with a local counter, especially on JSON, code, and
non-English text.

**Mitigation:** use one tokenizer consistently, normalize text before fact
matching, leave a safety margin below the hard limit, and monitor provider
usage against local estimates.

### 10.11 The attention model is only a model

The softmax prior is a teaching instrument. A real model's attention heads,
training, and instruction tuning do not reduce to one curve. The lab does not
predict exact behaviour on any provider's model.

**Mitigation:** use the lab to form and communicate hypotheses; validate them
on your own model with a needle-by-depth evaluation (vary fill and position on
real queries) and with end-to-end answer accuracy.

### 10.12 Evaluation is in-sample

The docs, queries, needles, and curations were written together. A 10/10
curated result proves the mechanism works, not that the rules generalise.

**Mitigation:** hold out documents and queries; write curations before seeing
the test items; report per-source and per-depth accuracy; re-run when docs,
tools, or model versions change.

## 11. The layer-stack map: prompt -> context -> harness -> loop

### 11.1 The four layers

The stack is cumulative. Each layer owns a different decision and has a
different failure mode when ignored. The dataclass `Layer` in the lab stores
`order`, `name`, `owner`, `scope`, `artifact`, and `failure_if_ignored`; the
recorded run renders it in output section 8.

| Order | Layer | Owner | Scope (decision) | Example artifact | If ignored |
|---:|---|---|---|---|---|
| 1 | `prompt` | prompt author / product | What the model is asked to do: role, rules, answer contract, tone. | system prompt + JSON answer schema (answer, sources, missing_evidence) | A polished prompt over a polluted window still misses middle evidence. |
| 2 | `context` | context engineer / retrieval + memory pipeline | Which tokens from every source occupy the window at this inference, and where. | budgeted window plan: per-component token caps, pruning, ordering, needle placement | Context rot, filler dilution, stale facts, budget spill, lost-in-the-middle. |
| 3 | `harness` | agent / platform engineer | What tools exist, what their schemas cost, what results return, how results are cleared or compacted, permissions. | tool shortlist, terse schemas, trimmed result summaries, compaction and clearing hooks | Schema bloat, raw payload dumps, stale tool output, over-broad tool permissions. |
| 4 | `loop` | orchestration / system owner | When to retrieve again, compact, reset, stop, or escalate across turns and tool calls. | loop policy: per-iteration budget check, iteration cap, compaction trigger, context reset with handoff notes | Unbounded window growth, repeated stale context, no reset path, runaway cost. |

### 11.2 How the stack shows up in the lab

- **Prompt** is `VERBOSE_SYSTEM_PROMPT` (1,022 tokens) versus
  `TRIMMED_SYSTEM_PROMPT` (82 tokens). Changing it alone does not fix a
  stuffed window.
- **Context** is `build_stuffed_window` versus `build_curated_window`, the
  inventory table, the attention model, and the ordering of the six
  components.
- **Harness** is the tool schema set (12 verbose versus 3 terse), the raw
  versus summarized tool results, and the policy that results can be trimmed
  or cleared.
- **Loop** is outside the single-window lab; it is where topics 36 and 37
  live. The lab's `compacted session notes` and `relevant_tools` shortlist are
  hand-authored snapshots of decisions a loop would make on each step. The
  loop layer asks when to invoke those decisions again, when to re-retrieve,
  and when to reset.

### 11.3 Reading the stack upward and downward

- **Upward**: a loop that never compacts or resets produces a context problem
  no prompt can fix; a context plan with no harness support (raw 50 KB tool
  payloads) cannot keep windows small; a harness with no context budget leaks
  every schema and result into the window.
- **Downward**: a prompt change is cheap to test but only changes layer 1. A
  context or harness change is where the 95.1 percent token saving in the lab
  came from. A loop change (topic 36) is where multi-turn agents stay inside
  the budget at step 20.

## 12. Production checklist and observability

### 12.1 Checklist before shipping an inference path

1. **Inventory every component**: system prompt, tool/MCP schemas, retrieved
   documents, message history, tool results, current question, any scratchpad
   or memory block.
2. **Set a soft budget and a hard budget** below the provider limit. The lab's
   baseline sits at 59.8 percent and already rots; pick the knee from your own
   eval, not from the maximum window size.
3. **Define the evidence contract**: every answer must name the fact and its
   source; dropped evidence should produce an explicit "insufficient
   evidence" path, not a confident guess.
4. **Curate with measured levers**: trim prompt restatement, shortlist tools,
   prune docs to high-signal excerpts, compact history into pinned facts plus
   recent turns, trim tool results to summaries with pointers.
5. **Place high-signal facts deliberately**: current question near the end,
   instructions at the start, critical evidence away from deep middle. Test
   the ordering.
6. **Treat all payloads as untrusted data**: retrieved docs, ticket replies,
   and tool output must never act as instructions; isolate them and sanitise
   before assembly.
7. **Keep identifiers and exact values through curation**: invoice ids,
   ticket ids, dates, limits, and units survive compaction and trimming so
   citations remain valid.
8. **Evaluate on a held-out query mix**: per source, per depth, per query
   type; compare curated against a stuffed baseline, not against a feeling.
9. **Instrument cost and latency per query**, including output reserve, so a
   lever that saves input tokens but increases retries is visible.
10. **Re-run the eval when the model, tokenizer, tools, or corpus change**;
    attention behaviour is not stationary across model versions.

### 12.2 Observability metrics

| Metric | Definition | Example target |
|---|---|---|
| `window_tokens_p50` / `p95` | total input tokens per inference | below soft budget |
| `window_fill_pct` | tokens / hard budget | p95 below the measured knee |
| `component_tokens` | tokens per component (system, tools, docs, history, results, question) | each within its cap |
| `tool_schema_tokens` | schema tokens exposed per call | bounded; shortlist active |
| `tools_exposed` | number of tool schemas in the window | 3-8 typical |
| `retrieved_docs_in_window` / `retrieved_doc_tokens` | docs and tokens kept after pruning | evidence budget respected |
| `history_turns` / `history_tokens` | verbatim turns and compacted digest | bounded per step |
| `tool_result_tokens` | raw versus trimmed result size | trimmed by default |
| `compaction_ratio` | tokens before / after compaction | tracked per step |
| `needle_recall_at_fill` | recall of known facts by position and fill | no drop below target |
| `evidence_present_rate` | required facts present in window | near 100% |
| `evidence_recalled_rate` | required facts recalled by eval | track against present rate |
| `answer_correct_rate` | end-to-end correctness on golden set | domain target |
| `insufficient_evidence_rate` | explicit missing-evidence answers | stable, not spiking silently |
| `cost_per_query_usd` | input + output cost per inference | budget |
| `cost_per_correct_usd` | total cost / correct answers | budget |
| `latency_p95_ms` | prefill + decode + overhead | SLO |
| `trimmed_or_dropped_count` | items pruned or cleared per call | tracked for audit |
| `token_estimate_error_pct` | provider count vs local count | under margin |

### 12.3 Alerts

- Window fill p95 rises above the knee after a prompt or tool change.
- `component_tokens` for docs, tools, or tool results jumps without a shift
  in task mix.
- `evidence_present_rate` stays flat but `evidence_recalled_rate` falls:
  classic rot or bad ordering.
- `evidence_present_rate` falls: pruning, retrieval, or compaction is too
  aggressive.
- `cost_per_correct_usd` rises while `cost_per_query_usd` falls: cheaper
  windows are answering less.
- `trimmed_or_dropped_count` spikes after a harness update.
- `token_estimate_error_pct` grows: tokenizer or payload shape changed.

### 12.4 Evaluation sets

1. **Window inventory golden set**: a sample of real tasks with the expected
   component sizes and the correct answer-bearing fact.
2. **Needle-by-depth set**: the same fact placed at several positions and
   fills to measure primacy, recency, and rot on the real model.
3. **Stuffed versus curated A/B set**: 10-30 queries from each task family,
   scored on correctness, tokens, cost, and latency.
4. **Pruning regression set**: queries whose evidence lives in one doc or one
   turn, to catch over-pruning.
5. **Compaction recall set**: facts that must survive a summary (numbers,
   dates, ids, constraints).
6. **Injection and hygiene set**: retrieved text and tool outputs that try to
   act as instructions or break delimiters.

## 13. How this lands in Project 1 and Project 2

### 13.1 Project 1: Sourceline RAG service prompt assembly

Project 1
(`phase-03-embeddings-rag/project-01-rag-service`) already has the right raw
materials:

- `src/sourceline/domain/prompt.py` builds the system prompt from
  `SYSTEM_TEMPLATE`, sanitises evidence, and assembles the user message with
  `<context>`, `<evidence>`, and `<question>`.
- `src/sourceline/domain/tokens.py` has `TokenBudget` and `pack_blocks` for
  the instruction, evidence, question, answer reserve, and overhead budget.
- `src/sourceline/services/query.py` runs retrieval and generation.
- `src/sourceline/domain/citations.py` and the observability modules track
  citations and metrics.

Context engineering adds a thin, testable layer on top:

1. **A `WindowInventory` record** in `domain/prompt.py` (or a new
   `domain/context_budget.py`): counts for system prompt, evidence blocks,
   question, template overhead, and (when tools or history exist) tool
   schemas, history, and tool results. Return it alongside the built prompt
   from the query service and log it per request.
2. **A hard cap plus a soft warning threshold** on the assembled window.
   Project 1 already reserves answer tokens and packs evidence; extend the
   budget object with a `soft_limit` below the provider hard limit and emit a
   metric when the window crosses it.
3. **A curated-vs-stuffed eval** in `evals/`: take existing queries, build a
   stuffed prompt (more docs, less pruning, longer prompt) and the current
   curated prompt, and compare correctness, tokens, cost, and citation
   validity. The lab's `evaluate_query` and `LeverRow` are the model.
4. **A needle-by-depth regression test** for prompt assembly: place a known
   evidence block among N filler blocks at the start, middle, and end of
   `<context>`; check that the assembled order keeps high-signal evidence
   away from deep middle and that citations still point at the right marker.
   The existing `pack_evidence`/`pack_blocks` layer is where ordering lives.
5. **A prompt-budget test in CI**: assert that the system prompt token count
   does not creep (the lab's 1,022 -> 82 trim is a 92.0 percent saving), and
   that tool/history/result blocks are bounded if Project 1 adds them.
6. **Keep the safety and grounding contracts intact**: `sanitise_evidence`,
   marker assignment after pruning, and abstention on missing evidence map to
   the lab's "insufficient evidence" path. A smaller window is not allowed
   to drop citations or escape untrusted text.

Migration order: instrument first (visibility), add the soft budget and eval
harness (measurement), then prune/trim with CI regression tests, and only
then tighten caps.

### 13.2 Project 2: the AI Data Analyst agent

Project 2 (`project-02`, built in Phase 6) is an agent with SQL, Python
analysis, RAG, and charting tools. It is exactly where the single-window lab
stops being enough:

| Layer | Project 2 instance | Curation move |
|---|---|---|
| Prompt | system prompt, analysis conventions, output schema | define the contract once; do not repeat it in every tool result |
| Context | schema descriptions, SQL results, Python stdout, RAG docs, chart specs, user question, run history | budget per component; send previews and pointers, not full DataFrames or full notebooks |
| Harness | SQL/Python/RAG/chart tool schemas, HITL gate for destructive operations, result formatting | shortlist tools per task phase; return row counts, column types, sample rows, and an artifact pointer; trim stack traces to the failing frame |
| Loop | think -> act -> observe -> repeat, iteration caps, compaction, reset, escalation | budget check before every model call; compact old tool outputs; pin filters, date ranges, KPIs, and the user's question; reset with a handoff note when the window nears the knee |

Concrete Project 2 practices:

- **Pin the analytical contract**: question, grain, filters, date range, and
  metric definitions survive compaction as a short digest.
- **Preview tool results**: a SQL tool returns `rows`, `columns`, `dtypes`,
  `head(5)`, and a result-set id, not 10,000 rows. Python returns summary
  output and artifact paths, not full stdout.
- **Clear stale re-fetchable outputs** (topic 36): a schema dump or query
  result from five steps ago can be re-fetched; keep the record that it
  happened plus a pointer.
- **Shortlist tools by phase**: exploration may show SQL and schema tools;
  charting phase adds chart tools; no need to carry every schema at once if
  the harness supports dynamic tool exposure.
- **Measure per iteration**: tokens, component mix, fill percent, tool calls,
  cost, and correctness on a fixed set of analysis questions. The stuffed
  baseline fails in the same way: facts from early steps or RAG docs are
  still in the window but sit in the middle and stop being used.
- **Second pass inside an agent harness SDK**: note what the harness gives
  you (tool schema management, compaction hooks, trace logs) and what it
  costs (opaque prompts, hidden context, less control over exact tokens).
  Keep the lab's inventory and layer map as the mental model when reading the
  harness trace.

## 14. Exercises with expected outcomes

### Exercise 1 - Add one irrelevant document to the curated window

Add a second, unrelated doc (for example `doc-sso-setup`) to the curated
`relevant_docs` of `rate-limit` and re-run.

Expected: token count and cost rise for that query; the answer stays correct
because the curated window is small and both excerpts are near an edge.
Then repeat until the curated window grows past a few thousand tokens and
watch the middle document's attention fall below 0.25. The lesson: every
irrelevant token is a small tax today and a recall risk as the window grows.

### Exercise 2 - Reorder the stuffed window

Move `retrieved_docs` to the end (after `tool_results`) in
`build_stuffed_window` and re-run.

Expected: the five document needles move into the recency lobe and their
attention rises; some document queries start passing, while the history
needles remain buried and the tool-result queries may fall into the middle
and miss. Correctness changes without any change in token count. Reordering
is a real lever and must be tested.

### Exercise 3 - Break pruning

Remove `doc-api-rate-limits` from the `rate-limit` query's `relevant_docs`
and re-run.

Expected: `rate-limit` flips from OK to MISS with answer
`insufficient evidence; missed: rate limit`; curated drops from 10/10 to
9/10 while tokens fall further. This is the over-pruning failure: cheaper
and wrong. Restore the doc.

### Exercise 4 - Tighten the recall threshold

Set `RECALL_THRESHOLD = 0.35` in the lab and re-run.

Expected: the rot curve loses depths at lower fill; the position table marks
fewer depths recalled at 7,680 tokens; stuffed correctness can only fall.
Curated attention on every query is at least 0.84, so curated should remain
10/10. This shows that curated windows have margin against a stricter reader
while stuffed windows do not.

### Exercise 5 - Weaken the needle signal

Set `SIGNAL_BOOST = 5.0` and re-run.

Expected: attention is lower everywhere, rot arrives at smaller fills, and up
to two stuffed hits may flip to misses. Curated answers should still pass
because its window is small; check the exact list in output section 5.
Restore `6.0`.

### Exercise 6 - Grow history

Duplicate five old turns with new filler text, or add 20 stale turns to
`HISTORY`, and re-run.

Expected: stuffed tokens rise and history needles lose still more attention
(they are already missed); curated tokens barely move because compaction
keeps only the pinned digest plus the last two turns. The rot curve itself is
independent of the scenario and does not change. This isolates why history
compaction is a scalable lever while "just send more turns" is not.

### Exercise 7 - Break the tokenizer

Replace `tokenize` with `text.lower().split()` and re-run.

Expected: needles ending at a sentence boundary (`within 14 days of the
incident.`, `...180 active users out of 250 seats.`) report "not found" and
attention 0.00; curated correctness collapses even though the fact is visibly
present. Restore the regex tokenizer. Lesson: accounting and matching
normalisation are part of the pipeline, not an implementation detail.

### Exercise 8 - Ablate the levers one at a time

For a chosen query, build intermediate windows that apply exactly one lever
from the stuffed baseline: only the trimmed prompt, only the 3-tool
shortlist, only the pruned doc excerpt, only the compacted history, only the
trimmed result. Compute tokens and needle attention for each.

Expected: token savings rank roughly docs > tools > prompt > history > results
for that query depending on which sources it uses, but needle attention often
stays below threshold until enough total fill is removed. Curation is a
whole-window property, not one magic component.

### Exercise 9 - Move the question

Move the `question` component from the end to just after `system_prompt` and
re-run.

Expected: no needle attention changes in the lab because the question text is
not a needle and the softmax competes over all tokens, but the stuffed query
fill barely moves. In a real model, question position and recency can affect
instruction following; this exercise marks the boundary of what the lab's
attention model measures (position of needles) versus what it does not
(instruction salience).

### Exercise 10 - Change the answer reserve

Set `ANSWER_TOKENS = 60` and re-run.

Expected: output cost rises to $0.00090 per query and latency rises by 432 ms
for both modes; cost ratios shrink because fixed output cost now dominates
the curated window's cost. The relative token and prefill savings do not
change. Lesson: context engineering reduces input cost and prefill latency,
but output reserve is a separate budget line that must be planned alongside
it.

## 15. Syllabus checklist, no-notes explanation, interview card, and sources

### 15.1 Syllabus checklist mapping

| Syllabus item | Where covered |
|---|---|
| Definition shift: curating the optimal set of tokens at every inference, not writing one perfect prompt | 1.1-1.5, 2.1, 3.2, 9.2 |
| Everything landing in the window besides your prompt: system prompt, tool/MCP schemas, retrieved documents, message history, tool results | 2.2, 3.1-3.3, 4.3, 5.2, 7.2 |
| Attention budget and context rot: recall degrades as the window fills even below the limit | 1.4, 4.4, 6.1-6.4, 10.2 |
| Guiding principle: smallest possible set of high-signal tokens | 1.2, 3.2, 7.3, 8, 9.4, 10.4 |
| The layer-stack map: prompt -> context -> harness -> loop | 1.4, 11.1-11.3, output section 8 |
| Done when: define the discipline in interview form and explain attention budget and context rot without notes | 1.3-1.4, 15.2-15.3 |
| Curation levers and trade-offs | 8.2-8.8, 10.4-10.9 |
| Failure modes and mitigations | 10.1-10.12 |
| Production checklist and observability | 12.1-12.4 |
| Project integration | 13.1-13.2 |
| Exercises with expected outcomes | 14 (Exercises 1-10) |

### 15.2 Explain attention budget and context rot without notes

If someone wakes you up and asks, say it in this order:

1. **What the window is.** A finite set of tokens the model sees at one
   inference. It is not just the prompt: system prompt, tool schemas,
   retrieved docs, history, tool results, and the question all share it.
2. **The attention budget.** Every token competes for a limited amount of
   attention. The model does not read the window uniformly; position matters
   (primacy and recency beat the middle) and filler dilutes the share any one
   fact can win.
3. **The softmax picture.** Give each token a prior weight that is high at
   the start and end of the window and low in the middle, give the fact span a
   signal boost, and put everything in one softmax. Filler tokens add mass to
   the denominator. More filler means smaller share for the fact. That is
   dilution in one line.
4. **Context rot.** The measured result: recall of the same fact falls as the
   window fills, even when the total stays under the hard limit. In the lab,
   depth recall goes from 11/11 at 512 tokens to 4/11 at 8,192; the middle
   position misses starting at 3,072 tokens (37.5 percent of the limit).
5. **Why position matters.** At 7,680 tokens, edge depths average 0.3698
   attention and middle depths 0.1268. Facts at the start and end survive;
   facts in the middle rot first.
6. **The response.** Curate the smallest high-signal set: inventory every
   component, trim the prompt, shortlist tools, prune docs to excerpts, compact
   history into pinned facts plus recent turns, trim tool results to summaries,
   order evidence deliberately, and measure recall against fill on a golden
   set. In the lab that moves 3/10 stuffed at 4,897 tokens to 10/10 curated at
   242 tokens on average, 20.21x fewer tokens and 13.84x cheaper.
7. **The stack.** Prompt -> context -> harness -> loop. Prompt is wording;
   context is what is in the window and where; harness is tools, schemas,
   result handling, and hooks; loop is when to retrieve, compact, reset, stop,
   and escalate.

### 15.3 Interview card (short form)

```
CONTEXT ENGINEERING = curating the optimal, smallest high-signal token set at every inference.

WINDOW = system prompt + tool/MCP schemas + retrieved docs + history + tool results + question
STUFFED LAB WINDOW = 4,897 tokens (59.8% of 8,192), prompt only 20.9%; 3/10 correct
CURATED LAB WINDOW = 250 tokens on the rate-limit task; avg 242.2; 10/10 correct
COST = 20.21x fewer tokens, 13.84x cheaper, 2.41x lower estimated latency
ROT = 11/11 depths recalled at 512 tokens -> 4/11 at 8,192; middle misses at 3,072 (37.5%)
POSITION = at 7,680 tokens, edge mean 0.3698 vs middle 0.1268
LEVERS = prompt trim, tool shortlist, doc pruning, history compaction, tool result trimming
PRINCIPLE = smallest possible set of high-signal tokens (not smallest at any cost)
STACK = prompt -> context -> harness -> loop
```

### 15.4 What was taken from the syllabus and the Anthropic article

Source: Anthropic, "Effective context engineering for AI agents",
https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents

Used for:

- The definition shift from prompt engineering (writing one perfect prompt)
  to context engineering (curating the optimal set of tokens at every
  inference).
- The inventory of everything that lands in the context window besides the
  prompt: system prompt, tool and MCP schemas, retrieved documents, message
  history, tool results.
- The attention-budget framing: a finite budget of attention; tokens compete
  for it; the goal is the smallest possible set of high-signal tokens.
- Context rot: recall and reasoning degrade as the window fills with
  low-signal content, even below the hard limit.
- The layer-stack view of prompt, context, harness, and loop as separate
  ownership layers, and the practical advice to iterate on context with
  evals rather than vibes.

The lab does not reproduce any Anthropic benchmark, prompt, or model result.
It translates those ideas into a deterministic accounting and attention
model and a reproducible support-agent scenario.

### 15.5 Supporting sources and prerequisites

- **Lost in the Middle (Liu et al., 2023, arXiv:2307.03172)** - used for the
  primacy/recency versus deep-middle empirical pattern that the U-shaped
  positional prior stands in for. The lab's position table is a model of the
  pattern, not a rerun of that paper.
- **Topic 9 (prompts) and topic 14 (structured outputs / tool schemas)** -
  the prompt, answer contract, and schema-as-token-cost background.
- **Topic 17 (tool use)** - what tool schemas and tool results are, and why
  tool output lands in the window.
- **Topic 26 (RAG pipeline)** - retrieval produces candidates; this topic
  decides which of them occupy the window.
- **Topic 27 (prompt construction from retrieved context)** - the budgeted
  prompt assembler (`TokenBudget`, `pack_blocks`, ordering, sanitisation,
  citation markers) that the context layer extends to every component.
- **Topic 34 (citations and grounding)** - evidence must remain auditable
  after pruning and trimming; the markers and quotes must survive curation.
- **Topic 36 (forward reference: compaction, tool-result clearing, context
  resets)** - the loop-layer primitives that turn one curated window into a
  long-running agent that stays curated.
- **Topic 37 (forward reference: just-in-time retrieval and progressive
  disclosure)** - the alternative to stuffing: fetch on demand, return
  pointers and summaries, disclose details only when relevant.

### 15.6 One-paragraph summary

Context engineering is the discipline of curating the optimal set of tokens
that enter the model's window at every inference, replacing the prompt-only
mindset with an explicit inventory of every component: system prompt, tool
and MCP schemas, retrieved documents, message history, tool results, and the
question. The reason is the attention budget: a softmax-style competition in
which filler dilutes any fact's share and middle positions lose to primacy
and recency, so recall degrades as the window fills even below the hard
limit - context rot. The lab composes a 4,897-token stuffed support-agent
window (59.8 percent of the 8,192 budget, prompt only 20.9 percent of it) and
a 242.2-token curated window on average from the same facts, and measures
3/10 correct for stuffed against 10/10 for curated, 20.21x fewer tokens,
13.84x cheaper, 2.41x less estimated latency, and cost per correct answer
improved 46.15x. Depth recall falls from 11/11 positions at 512 tokens to
4/11 at 8,192; at 7,680 tokens edge attention averages 0.3698 versus 0.1268
in the middle. Curation levers - prompt trim, tool shortlist, doc pruning,
history compaction, tool-result trimming - save 95.1 percent of tokens but
each is lossy, so they must be measured on a held-out golden set. The stack
is prompt -> context -> harness -> loop; Project 1 gains a window inventory,
soft budget, and needle-by-depth evals around its existing prompt assembler,
and Project 2 applies the same discipline per iteration with tool schema
shortlists, result previews with pointers, pinned analytical contracts, and
loop-level compaction and resets.

