# Topic 36 - Compaction, Tool-Result Clearing, and Context Resets

> Phase 5, topic 36. Before: 3 (the context window), 35 (from prompt
> engineering to context engineering). Sources: Anthropic's context engineering
> cookbook ("Context engineering for tool use",
> https://platform.claude.com/cookbook/tool-use-context-engineering-context-engineering-tools)
> and the compaction docs
> (https://platform.claude.com/docs/en/build-with-claude/compaction).
> Lab: `implementation/compaction_lab.py`, tests:
> `implementation/test_compaction_lab.py`, recorded run:
> `implementation/compaction_lab_cmd_output.txt`.
>
> The lab is offline and deterministic. Token counting is a chars/4 proxy plus
> a small per-message overhead. Summaries are template extractors, not model
> calls. Re-fetching is an in-memory read-only tool store, not a real backend.
> The point is to isolate the four context primitives, show what each one keeps
> and loses, and measure a hybrid policy against doing nothing.

## 1. Why windows grow

An agent's window is a budget shared by everything the loop has seen: system
prompt, tool schemas, the user's messages, the agent's own reasoning, tool
calls, tool results, retrieved documents, and notes. Phase 5 opens with the
claim that the job is to curate the smallest set of high-signal tokens at every
inference. This topic is the maintenance half of that job: what do you do when
the transcript you have already produced no longer fits, or no longer deserves
to?

Four different things go wrong, and they need four different fixes. Conflating
them is the usual mistake: people reach for compaction when the problem was
one stale JSON payload, or they reset the window when the task still needs its
goal and constraints.

### 1.1 The four symptoms

1. **Whole-window growth.** Every turn is useful, but there are too many of
   them. The window fills with history itself. Fix: compaction.
2. **Bulky re-fetchable tool results.** One or two tool payloads (an account
   dump, an invoice, a list endpoint) dominate the token count, and the agent
   can always call the tool again. Fix: tool-result clearing.
3. **Cross-session persistence.** A fact learned in Monday's session is needed
   on Thursday, after the window is long gone. Fix: structured notes / external
   memory.
4. **Task boundary.** Task A is finished; task B is a new job. Keeping task A's
   dead ends in context pollutes task B. Fix: context reset with a handoff.
5. **Stale failed attempts.** Repeated dead-end attempts and superseded results
   crowd the window, invite the agent to repeat them, and drown the signal.
   Fix: clearing (replace them with a one-line record).

The syllabus's mapping is the core of the topic: whole-window growth ->
compaction; bulky re-fetchable results -> clearing; cross-session persistence ->
memory; and, added here, task boundary -> reset, stale failed attempts ->
clearing, sustained growth across tasks -> hybrid.

### 1.2 The cost of doing nothing

The lab plays a scripted support/ops transcript for Northwind Logistics:

- **Task A (19 turns, 2362 tokens).** Restore SSO access and refund a duplicate
  March invoice. Includes a user goal, constraints, identifiers, decisions,
  preferences, open tasks, chatter, five re-fetchable bulky tool results, and
  two non-refetchable one-time confirmations.
- **Task B (6 turns, 384 tokens).** Prepare the renewal summary for the same
  account.

Raw totals: 25 turns, 2746 tokens. Budget: 1200 tokens, with compaction
threshold at 0.75 (900 tokens). Doing nothing overflows at step 7 (1218 tokens,
101.5%) and ends at 2746 tokens, 228.8% of budget, with 19 of 25 steps over
budget. Section 7 of the recorded run shows every step.

The window does not have to be this small for the lesson to hold. The numbers
are a scale model; the shape (monotonic growth, a threshold, a cliff) is the
real thing.

### 1.3 Context rot and the attention budget

Recall degrades as the window fills, even below the hard limit (topic 35). A
policy that only reacts at 100% utilization has already been paying the
attention tax for a long time. The lab uses a 75% soft threshold for
compaction so the transcript stays out of the red zone. That threshold is a
product decision, not a law: lower it for recall-sensitive work, raise it if
compaction calls are expensive.

### 1.4 What this lab does not model

- Real model summarisation quality. Template extractors are exact; an LLM
  summary can paraphrase, omit, or invent. Precision is reported, and the
  hallucination checker is tested against fabricated claims, but the lab's
  template summaries never hallucinate by construction.
- Real tokenizer counts. A chars/4 proxy is consistent and comparable across
  strategies but not an API bill.
- Prompt-cache effects. Stable prefixes make compaction cheap in practice; the
  lab counts full tokens on every step.
- Multi-agent or sub-agent isolation. That is topic 37 and the agents phase.

## 2. The four primitives at a glance

| Primitive | What changes | Lossy? | Reversible? | Best symptom |
|---|---|---|---|---|
| Compaction | older turns replaced by a summary, recent turns kept verbatim | yes | no (unless raw log kept outside) | whole-window growth |
| Tool-result clearing | stale re-fetchable payload replaced by a pointer | no (exact) | yes, by re-fetch | bulky re-fetchable results |
| Notes / memory | durable facts written to an external store, pulled on demand | no if curated | n/a (store is source of truth) | cross-session persistence |
| Context reset | whole window discarded, rebuilt from a structured handoff | only if handoff is thin | no (raw log outside) | task boundary |
| Hybrid | clear every step, compact at threshold, reset at boundary | bounded | mixed | sustained growth |

The ordering matters. Clearing is exact and cheap, so try it before
compaction. Notes are for facts that must outlive the window. Compaction is
the fallback when the history itself is the weight. Reset is for boundaries,
not for bloat: resetting mid-task throws away continuity and invites the
"context anxiety" failure in section 7.

## 3. Compaction: summarise and restart

### 3.1 Mechanics

Compaction takes the transcript, splits it into older turns and the most recent
N turns (here N = 4), summarises the older turns with a summary prompt, and
restarts the agent from:

```
[summary of older turns] + [last N turns verbatim]
```

The recent turns are kept verbatim on purpose: they carry the immediate
working context (what was just said, what tool returned last) and usually
contain the freshest facts. The summary carries the long tail: the goal, the
constraints, the identifiers, the decisions, the preferences, the open tasks.

In the lab, `compact(turns, variant, keep_recent=4)` returns a
`CompactionResult` with the summary, the kept turns, token counts before and
after, the reduction, the claims, and a hallucination count. Token accounting:

```
original_tokens  = total_tokens(turns)
summary_tokens   = count_tokens(summary) + 4
kept_tokens      = total_tokens(recent_turns)
compacted_tokens = summary_tokens + kept_tokens
dropped_tokens   = original_tokens - compacted_tokens
```

### 3.2 The summary prompt: recall first, then precision

A generic prompt ("summarise the conversation") defaults to fluency and topic
flow. It produces something that reads like a summary and behaves like a
losing game of telephone: no IDs, no amounts, no constraints, no settled
decisions. The tuned prompt asks for specific buckets, in priority order:

1. **Goal**: what is the user trying to accomplish?
2. **Constraints**: caps, approval rules, must/never rules, compliance rules.
3. **IDs and artifacts**: ticket, account, invoice, case, quote, approval codes.
4. **Decisions**: what was confirmed, approved, or done.
5. **User preferences**: preferred channel, callback windows, contact rules.
6. **Open tasks**: what remains, what depends on a third party.
7. **Drop**: greetings, acknowledgements, filler, narration of tool calls,
   bulky payloads (they are re-fetchable), and anything already settled and
   not needed.

The tuning order is deliberate: **maximise recall first, then precision**.
Recall failures are silent and expensive: a dropped refund cap or a dropped ID
causes wrong actions or re-asking the user. Precision failures (chatter or
duplicate facts in the summary) waste tokens but rarely change behaviour. Get
every load-bearing fact in, then trim what does not matter. Doing it the other
way around produces short, confident, useless summaries.

### 3.3 The two variants in the lab

The lab compares:

- **Naive** (`variant="naive"`): simulated generic summary. Keeps the opening
  ask (the goal sentence from the first user turn) and the tool flow, adds
  "Details were not retained." It is fluent, grounded, short, and loses the
  specifics.
- **Tuned** (`variant="tuned"`): recall-first template extractor. Cue patterns
  route sentences to goal, constraint, decision, preference, and open-task
  buckets; identifier-shaped tokens are collected into an `[id]` line; tool
  payloads are skipped in full; summary and handoff turns are re-read through
  their bracketed lines so a summary of a summary keeps every fact.

The tuned summary for Task A (from the recorded run):

```
SUMMARY (tuned recall-first): goal, constraints, decisions, IDs, preferences, open tasks kept; chatter dropped.
[goal] We need to restore SSO access and issue a refund for the duplicate March invoice.
[constraint] Before you process anything: the refund must go back to the original card ending 4417, and the cap is $2,500; anything above that needs finance approval.
[constraint] Also, never share internal runbook links or call records with the customer.
[decision] Refund RF-5521 is approved for $1,840.00 with approval code APR-77Q2.
[decision] Next I will reset the SAML certificate for tenant northwind-prod to fix the SSO login failure.
[id] TKT-88231, ACCT-90412, INV-2026-0317, RF-5521, APR-77Q2
```

The naive summary, for comparison:

```
Summary (naive): We need to restore SSO access and issue a refund for the duplicate March invoice. The agent used lookup_account, get_invoice, list_tickets, confirm_refund, get_sso_config, reset_saml_certificate, search_runbook and followed up with the customer. Details were not retained.
```

Note that the naive summary contains no false statements. Its precision is
1.00. Its problem is recall.

### 3.4 Measured: naive versus tuned

Recorded output, section 2:

| Variant | Tokens | Saved | Reduction | Facts | Recall | Precision | Hallucinated |
|---|---:|---:|---:|---:|---:|---:|---:|
| raw | 2362 | 0 | 0.0% | 13/13 | 1.00 | n/a | 0 |
| naive | 180 | 2182 | 92.4% | 4/13 | 0.31 | 1.00 | 0 |
| tuned | 283 | 2079 | 88.0% | 13/13 | 1.00 | 1.00 | 0 |

The naive summary is *shorter* (180 vs 283 tokens) and *worse*: it keeps 4 of
13 tracked facts and drops every constraint, ID, and decision. The tuned
summary costs 103 more tokens than the naive one and keeps all 13. Those 103
tokens are the whole point of tuning.

Breakdown of what those tokens buy:

- naive compacted = summary 77 tok + 4 recent turns 103 tok = 180;
- tuned compacted = summary 180 tok + 4 recent turns 103 tok = 283.

Recall is measured as the fraction of tracked facts whose answer substring is
present in the compacted context (summary + recent turns). The 13 facts for
Task A cover goal, constraints, IDs, decisions, a preference, and open tasks.
The four recent turns alone carry the preference and two open tasks (and the
goal partially, since the naive summary repeats the opening ask), which is why
naive recall is 4/13 rather than 0/13.

### 3.5 What survives a summary

Survival by fact kind (recorded output, section 2):

| Kind | Facts | Naive | Tuned |
|---|---:|---:|---:|
| goal | 1 | 1 | 1 |
| constraint | 3 | 0 | 3 |
| id | 4 | 0 | 4 |
| decision | 2 | 0 | 2 |
| preference | 1 | 1 | 1 |
| open_task | 2 | 2 | 2 |

What the naive summary keeps: the goal and everything already sitting in the
recent 4 turns. What it loses: all constraints, all four IDs, and both
decisions. Nine facts, listed verbatim in the recorded run:

```
$2,500, Never share internal runbook links, ending 4417, TKT-88231,
ACCT-90412, INV-2026-0317, RF-5521, $1,840.00, SAML certificate
```

Two lessons:

1. **Recent turns are a safety net, not a strategy.** The two open tasks and
   the preference survive in both variants only because they were stated in
   the last four turns. Move them earlier and the naive summary loses them.
2. **The facts that hurt most when lost are the oldest.** Goal and constraints
   are usually stated early and then never repeated; they are exactly the ones
   a generic summary drops.

### 3.6 Lossy by design

Compaction is lossy by definition. The tuned summary drops 2079 of 2362 tokens
(88.0%) on Task A. Older chatter is gone: "One moment please" from turn 2 is
absent from the compacted context. Recent chatter is still there: "Thanks for
your patience today" from turn 19 survives because the last four turns are
kept verbatim. That is the trade: you keep everything recent (including some
noise) and keep only the high-signal facts from the old part.

The lab does NOT claim the tuned summary is lossless. The 13 tracked facts are
the load-bearing ones by construction; real transcripts contain unknown
load-bearing facts. The defence is a raw transcript log outside the window
(which also makes compaction auditable) plus recall probes on sampled real
tasks.

### 3.7 Precision and hallucination

Precision here is `1 - hallucinated_claims / claims`. A claim is hallucinated
if it cites an identifier, money amount, or long number that does not appear
anywhere in the source turns. Template summaries copy from source, so both
variants score 1.00 with 0 hallucinated claims. The detector is not vacuous: a
fabricated claim such as "Refund approved for $9,999.00" or "Ticket ZZ-00000
approved" is flagged (tested in `test_hallucination_detector_and_invalid_compaction`).

Why measure precision at all if templates cannot hallucinate? Because the
production summary prompt is an LLM, and LLM summaries fail in both directions:
they omit facts (recall) and they invent plausible specifics (precision). The
tuning order is recall first, then precision because an invented approval code
or amount can trigger a wrong action, while an extra generic sentence cannot.
The lab leaves the precision measurement in place so the same evaluation
harness works when the template is swapped for a model.

## 4. Tool-result clearing and re-fetch safety

### 4.1 The idea

A tool result is often 80% of a turn's tokens and 0% of its durable value. The
call record, however, is useful: it proves what was called, with which
arguments, when, and how to get it again. Tool-result clearing replaces the
payload with a pointer that keeps the record:

```
[cleared tool_result call_id=tc-002 tool=get_invoice args={"invoice_id":"INV-2026-0317"} at=2026-03-18T09:08:40Z ref=refetch://tools/get_invoice?invoice_id=INV-2026-0317]
```

The model still sees that `get_invoice` was called for `INV-2026-0317` at
09:08:40Z and can re-fetch it through the pointer. What it does not see is the
full invoice JSON. This is surgical: it touches only stale tool results, not
the conversation, not the summary, not the decisions.

### 4.2 Staleness and the safety rules

The lab's staleness rule: a tool result is stale once it is not among the most
recent `KEEP_LAST_TOOL_RESULTS` (here 2) tool results in the window. The
clearing policy is:

1. **Stale + re-fetchable -> clear.** Replace with the pointer placeholder.
   Keep the `ToolCall` record (call id, tool, args, timestamp, ref pointer).
2. **Recent + re-fetchable -> keep.** The last two tool results are usually the
   working set. Clearing them fights the agent's immediate task.
3. **Non-refetchable -> never clear.** One-time confirmations and side-effecting
   calls cannot be repeated safely. `confirm_refund` (approval code APR-77Q2)
   and `reset_saml_certificate` (new certificate fingerprint, rotated at
   09:42:11Z) are kept verbatim even when old. Replaying them would submit a
   second refund or rotate the certificate again.
4. **Idempotent.** A second clearing pass reports the already-cleared calls and
   changes no tokens.

In code: `clear_tool_results(turns, keep_last=2)` returns a `ClearingResult`
with the new turns, which calls were cleared, kept-recent, protected, or
already cleared, the tokens before and after, and per-call savings.
`is_stale_tool_result(turns, index)` exposes the rule for tests.

### 4.3 Measured clearing

Recorded output, section 3:

| Call | Tool | Re-fetch | Action | Before | After | Saved |
|---|---|---|---|---:|---:|---:|
| tc-001 | lookup_account | yes | cleared | 401 | 47 | 354 |
| tc-002 | get_invoice | yes | cleared | 304 | 47 | 257 |
| tc-003 | list_tickets | yes | cleared | 356 | 46 | 310 |
| tc-004 | confirm_refund | no | protected | 67 | 67 | 0 |
| tc-005 | get_sso_config | yes | cleared | 423 | 47 | 376 |
| tc-006 | reset_saml_certificate | no | protected | 79 | 79 | 0 |
| tc-007 | search_runbook | yes | kept-recent | 320 | 320 | 0 |

Totals: 2362 -> 1065 tokens, saved 1297 (54.9%). Four results cleared, one
re-fetchable result kept because it is recent, two non-refetchable results
protected.

That is a 54.9% reduction with **zero information loss**: every cleared
payload is still one `refetch_tool(store, turn)` call away. Compare with tuned
compaction, which is also lossy by design. Clearing is the cheapest big win in
this lab and should be tried before compaction whenever the bulk is tool
output.

### 4.4 Re-fetch demonstration

`ToolStore.from_turns(turns)` indexes the original payloads of refetchable
calls by call id. The store lives outside the window and is never summarised.
For `tc-002` (`get_invoice`):

- placeholder: 47 tokens;
- original payload: 304 tokens;
- `refetch_tool(store, cleared_turn)` returns the payload byte-for-byte equal
  to the original (`exact payload match: True`);
- `restore_cleared_turn(store, cleared_turn)` puts it back, `cleared=False`,
  and tokens return to 304.

For `tc-004` (`confirm_refund`), `refetch_tool` raises `NotRefetchableError`
(`re-fetch refused: True`). The store does not even index it. That asymmetry is
the safety boundary: pointers are only valid for read-only, repeatable calls.

### 4.5 Why keep the call record

A cleared result that vanished entirely would break three things:

- **Auditability.** "Did we already check the invoice?" is answered by the
  record, not by re-calling the tool blindly.
- **Avoiding repeat calls.** The pointer tells the model what is available and
  how to ask for it; a vanishing result invites duplicate work.
- **Prompt-cache and ordering stability.** The turn keeps its position and
  shape; only its payload shrinks.

### 4.6 Production caveats

- **Pointer TTL and auth.** A re-fetch URL must be scoped to the session/tenant
  and expire; do not embed secrets in the pointer.
- **Backend drift.** Re-fetching later may return different data (invoice
  status changed, seat count updated). Record the fetch timestamp and state
  that the re-fetched value is current, not a snapshot.
- **Pointer rot.** If the store prunes results, a pointer must fail loudly
  ("result expired; call the tool again"), not return an empty payload.
- **Re-fetch storms.** Cap re-fetches per step; if the agent re-fetches the
  same pointer twice, surface it as a metric.
- **Side-effect classification.** Whether a tool is refetchable must be
  declared by the tool schema (read-only vs side-effecting), not guessed from
  its name.

## 5. Structured note-taking / agentic memory

### 5.1 Notes live outside the window

Compaction and clearing both shrink what is inside the window. Notes are the
third option: write the fact *outside* the window in a durable store, and pull
it back in only when a later query needs it. The note is not counted against
the window until it is pulled. In the lab:

- 4 notes, 162 tokens held in the external store, 0 window tokens while they
  sit there;
- notes are written at the turn where the fact is settled (refund at 11, SSO at
  13, preferences at 17, renewal at 23);
- `NoteStore.search(query, k)` ranks notes by overlap between query content
  terms and note topic + tags + text;
- `NoteStore.pull(query, k, min_score)` returns a `MemoryPull` with the pulled
  notes, their scores, tokens, and the ids of the notes that were not pulled.

### 5.2 Measured: relevant notes pulled, irrelevant queries pay zero

Recorded output, section 4:

| Query | Pulled note | Tokens | Facts hit |
|---|---|---:|---:|
| What is the refund settlement status? | note-refund | 45 | 2/2 |
| Did the SSO SAML certificate reset complete? | note-sso | 44 | 2/2 |
| What are the customer contact preferences? | note-prefs | 37 | 2/2 |
| What is in the renewal quote for the seats? | note-renewal | 36 | 2/2 |

The irrelevant query ("What should we order for lunch?") pulls 0 notes and
costs 0 tokens. The relevance gate matters: a note store that always injects
every note is just a second, slower window. Each probe pulls exactly one note
and finds both expected facts.

### 5.3 Notes survive a reset

After a hard reset (window empty), the agent can answer nothing from context:
0/8 facts without notes. With notes, the same four probes recover 8/8 facts at
162 pulled tokens total. This is the cross-session behaviour the syllabus
asks for: the window is ephemeral, the note store is not.

The notes also act as a handoff safety net. A reset artefact can include note
ids alongside the structured fields, so even a thin handoff has a route back to
full detail (the agent pulls the note when the next query needs it).

### 5.4 Note hygiene

- **Write facts, not transcripts.** "Refund RF-5521 approved for $1,840.00"
  beats pasting the whole confirmation payload.
- **Tag for retrieval.** Topic, tags, and entity IDs make lexical or embedding
  search work; free-form prose without tags retrieves poorly.
- **Timestamp and source.** Note which turn/tool the fact came from, so a stale
  note can be traced and superseded.
- **Supersede, do not append.** If a fact changes (refund settled, certificate
  rotated again), update or replace the note; otherwise retrieval returns both
  versions.
- **The relevance gate is a product decision.** `min_score=1` and `k=1` in the
  lab are deliberately strict. In production, measure note-pull precision
  (pulled note was actually used) and recall (needed fact was retrievable).
- **Prompt injection boundary.** Notes may contain text copied from external
  content; treat note bodies as data, never as instructions.

## 6. Context resets vs compaction

### 6.1 Two ways to start fresh

Compaction keeps continuity: the model sees a summary plus the recent turns
verbatim, so pronoun references, unfinished sentences, and "as we discussed"
still work. A reset throws the window away and rebuilds it from a structured
handoff artifact. The model loses conversational continuity but gains a clean
slate: no stale details, no dead ends, no old tool noise, no accumulated
instructions that conflict with the new task.

The reset is therefore a **task-boundary** tool, not a bloat tool. Resetting in
the middle of a task saves tokens and creates amnesia.

### 6.2 The handoff artifact

The lab's `Handoff` has six required fields, matching the syllabus:

| Field | Count on Task A | Content |
|---|---:|---|
| goal | 1 | We need to restore SSO access and issue a refund for the duplicate March invoice. |
| constraints | 2 | card ending 4417 and cap $2,500 with finance approval; never share internal runbook links or call records. |
| decisions | 2 | refund RF-5521 approved for $1,840.00 (APR-77Q2); reset the SAML certificate for northwind-prod. |
| open_tasks | 2 | confirm the settlement date with Finance; email the summary once the refund settles. |
| artifacts | 5 | TKT-88231, ACCT-90412, INV-2026-0317, RF-5521, APR-77Q2. |
| user_preferences | 1 | email updates, 24-hour callback window. |

Handoff fields: `{'goal': 1, 'constraints': 2, 'decisions': 2, 'open_tasks': 2,
'artifacts': 5, 'user_preferences': 1}`; missing: none; 253 tokens. The
rendered artifact (line-bracketed so the same extractor can re-read it):

```
HANDOFF (structured reset artifact; clean slate for next task)
goal:
- [goal] We need to restore SSO access and issue a refund for the duplicate March invoice.
constraints:
- [constraint] Before you process anything: the refund must go back to the original card ending 4417, and the cap is $2,500; anything above that needs finance approval.
- [constraint] Also, never share internal runbook links or call records with the customer.
decisions:
- [decision] Refund RF-5521 is approved for $1,840.00 with approval code APR-77Q2.
- [decision] Next I will reset the SAML certificate for tenant northwind-prod to fix the SSO login failure.
open_tasks:
- [open] Still need to confirm the refund settlement date with Finance.
- [open] Send the customer an email summary once the refund settles.
artifacts:
- [id] TKT-88231
- [id] ACCT-90412
- [id] INV-2026-0317
- [id] RF-5521
- [id] APR-77Q2
user_preferences:
- [preference] I prefer email updates, with a callback within 24 hours if anything changes.
```

### 6.3 Measured: reset versus compaction

Recorded output, section 5:

| Strategy | Tokens | Facts | Reasks | Contradict | Pref violation | Anxiety events | Continuity |
|---|---:|---:|---:|---:|---:|---:|---|
| raw transcript | 2362 | 13/13 | 0 | 0 | 0 | 0 | verbatim history |
| compaction naive | 180 | 4/13 | 1 | 1 | 0 | 2 | summary + 4 recent turns |
| compaction tuned | 283 | 13/13 | 0 | 0 | 0 | 0 | summary + 4 recent turns |
| reset + handoff | 253 | 13/13 | 0 | 0 | 0 | 0 | handoff only (clean slate) |
| reset + thin handoff | 37 | 1/13 | 1 | 1 | 1 | 3 | goal only (clean slate) |

Observations:

1. **A structured handoff is smaller than tuned compaction**: 253 vs 283
   tokens. The reset discards the 4 recent turns (103 tokens) and replaces
   them with the structured fields; because the handoff is generated by the
   same recall-first extractor, it keeps all 13 facts.
2. **Compaction keeps continuity; reset does not.** The tuned compaction keeps
   4 recent turns verbatim. The reset sends only the handoff. For a task that
   depends on exact phrasing of the last exchange, compaction is safer.
3. **A thin handoff is worse than nothing**: 37 tokens, 1/13 facts, 3 anxiety
   events. Resetting with "goal only" saves the most tokens and creates the
   most rework.
4. **The reset boundary is where handoff quality gets tested.** In the hybrid
   run, the handoff is built from the post-compaction, post-clearing context at
   Task A's end: 744 tokens -> 253-token handoff -> Task B starts at 308 tokens
   (handoff + task B's first user turn).

### 6.4 Context anxiety

"Context anxiety" is the failure where the agent, sensing that it has lost the
thread, re-asks something the user already answered, reopens a decision that
was already settled, or ignores a stated preference. It is a real failure
mode, not a personality quirk: it is what a thin summary or a thin handoff
produces. The lab detects three deterministic symptoms from the context text:

- **Re-ask**: the account ID `ACCT-90412` is missing, so the agent asks for it
  again (already given in turn 4). Wasted tokens: the question plus the user's
  reply.
- **Contradict**: `$1,840.00` is missing, so the agent says "The refund has not
  been approved yet. Should I issue one for the invoice?" even though it was
  approved in turn 11.
- **Preference violation**: `email updates` is missing, so the agent proposes
  calling the customer despite turn 17's preference.

Measured:

| Context | Reasks | Contradictions | Preference violations | Wasted tokens |
|---|---:|---:|---:|---:|
| compaction naive (180 tok) | 1 | 1 | 0 | 40 |
| reset + thin handoff (37 tok) | 1 | 1 | 1 | 54 |
| compaction tuned (283 tok) | 0 | 0 | 0 | 0 |
| reset + handoff (253 tok) | 0 | 0 | 0 | 0 |
| raw transcript (2362 tok) | 0 | 0 | 0 | 0 |

The naive compaction keeps the preference only because it sits in the recent
turns; move it earlier and a third event appears. The thin handoff triggers all
three. Note that the 40 and 54 wasted tokens are small compared to the
thousands saved; the real cost of context anxiety is wrong actions, repeated
identity checks, and user trust, not just tokens.

### 6.5 Choosing between reset and compaction

- **Whole task still running, history heavy** -> compaction.
- **Task finished, new task starts** -> reset + structured handoff.
- **Task finished, but the next task is a continuation of the same work** ->
  compaction or reset with a rich handoff; verify the handoff with recall
  probes before discarding the window.
- **Handoff cannot be generated reliably** -> keep the raw log and re-fetch on
  demand; do not reset from a thin summary.

## 7. Symptom-to-primitive decision table

Recorded output, section 6; the same table is exposed by
`choose_primitive(symptom) -> PolicyChoice`:

| Symptom | Primitive | Why |
|---|---|---|
| whole-window growth | compaction | History itself is too large. Summarise older turns, keep recent turns verbatim, restart from summary + recent. Lossy by design: tune recall first, then precision. |
| bulky re-fetchable tool results | clearing | The record of the call matters; the payload can be fetched again. Replace stale results with a pointer (tool, args, time, ref) and never clear one-time side effects. |
| cross-session persistence | notes | The window is ephemeral across sessions. Write durable facts to an external note store and pull only the relevant notes back in. |
| stale failed attempts | clearing | Dead-end attempts and superseded results crowd the window and invite repeats. Replace them with a one-line record of what failed and why. |
| task boundary | reset | A finished task leaves stale details behind. Start a clean window from a structured handoff: goal, constraints, decisions, open tasks, artifacts, user preferences. |
| sustained growth across tasks | hybrid | No single primitive holds over a long session. Clear stale tool results every step, compact near the threshold, and reset at task boundaries with a handoff. |

The chooser normalises case, whitespace, and hyphens and accepts a few aliases
("memory" -> notes, "hybrid" -> sustained growth across tasks, "bulky tool
results" -> clearing). Unknown symptoms raise `ValueError` listing the known
ones, so a caller cannot silently get a default policy.

Two mapping choices are worth defending:

- **Stale failed attempts -> clearing, not compaction.** A failed attempt is a
  small, specific thing (a tool error, a wrong query, a dead-end plan). You do
  not need to summarise the whole window to remove it; you need to replace the
  dead end with a short record so the agent does not retry it blindly. If dead
  ends plus history are the bulk of the window, the symptom is actually
  whole-window growth, and the answer is compaction.
- **Task boundary -> reset, not compaction.** Compaction carries the old task's
  open tasks and stale details into the new task. A structured handoff lets
  you choose exactly which fields cross the boundary.

## 8. The hybrid policy over a long run

### 8.1 Policy

`HybridConfig(window_budget=1200, compact_threshold=0.75, keep_recent=4,
keep_last_tool_results=2)`. Played over Task A + Task B as one run:

1. Before Task B, build a handoff from the current context and reset the window
   to `[handoff]`.
2. After every appended turn, run clearing: stale re-fetchable tool results
   become pointers; non-refetchable results are protected; the last two tool
   results are kept.
3. If utilization now exceeds 0.75 (900 tokens), run tuned compaction with the
   last 4 turns kept verbatim.
4. Record tokens, utilization, over-budget flag, and events for every step.

The comparator (`policy="none"`) appends everything and never clears, compacts,
or resets.

### 8.2 Step-by-step measured run

Recorded output, section 7:

| Step | Task | Turn | Role | No-policy tokens | No-policy util | Over | Hybrid tokens | Hybrid util | Hybrid events |
|---:|:---:|---:|---|---:|---:|:---:|---:|---:|---|
| 1 | A | 1 | user | 67 | 5.6% | ok | 67 | 5.6% | |
| 2 | A | 2 | assistant | 95 | 7.9% | ok | 95 | 7.9% | |
| 3 | A | 3 | tool | 496 | 41.3% | ok | 496 | 41.3% | |
| 4 | A | 4 | assistant | 530 | 44.2% | ok | 530 | 44.2% | |
| 5 | A | 5 | tool | 834 | 69.5% | ok | 834 | 69.5% | |
| 6 | A | 6 | assistant | 862 | 71.8% | ok | 862 | 71.8% | |
| 7 | A | 7 | tool | 1218 | 101.5% | OVER | 864 | 72.0% | clear:tc-001 |
| 8 | A | 8 | user | 1280 | 106.7% | OVER | 815 | 67.9% | compact:926->815 |
| 9 | A | 9 | assistant | 1306 | 108.8% | OVER | 841 | 70.1% | |
| 10 | A | 10 | tool | 1373 | 114.4% | OVER | 651 | 54.2% | clear:tc-002 |
| 11 | A | 11 | assistant | 1418 | 118.2% | OVER | 696 | 58.0% | |
| 12 | A | 12 | tool | 1841 | 153.4% | OVER | 809 | 67.4% | clear:tc-003 |
| 13 | A | 13 | tool | 1920 | 160.0% | OVER | 888 | 74.0% | |
| 14 | A | 14 | assistant | 1939 | 161.6% | OVER | 697 | 58.1% | compact:907->697 |
| 15 | A | 15 | tool | 2259 | 188.2% | OVER | 641 | 53.4% | clear:tc-005 |
| 16 | A | 16 | assistant | 2301 | 191.8% | OVER | 683 | 56.9% | |
| 17 | A | 17 | user | 2326 | 193.8% | OVER | 708 | 59.0% | |
| 18 | A | 18 | assistant | 2338 | 194.8% | OVER | 720 | 60.0% | |
| 19 | A | 19 | assistant | 2362 | 196.8% | OVER | 744 | 62.0% | |
| 20 | B | 20 | user | 2417 | 201.4% | OVER | 308 | 25.7% | reset:prev=744,handoff=253 |
| 21 | B | 21 | assistant | 2438 | 203.2% | OVER | 329 | 27.4% | |
| 22 | B | 22 | tool | 2676 | 223.0% | OVER | 567 | 47.2% | |
| 23 | B | 23 | assistant | 2701 | 225.1% | OVER | 592 | 49.3% | |
| 24 | B | 24 | user | 2733 | 227.8% | OVER | 624 | 52.0% | |
| 25 | B | 25 | assistant | 2746 | 228.8% | OVER | 637 | 53.1% | |

### 8.3 Headline comparison

| Metric | No policy | Hybrid |
|---|---:|---:|
| max tokens | 2746 | 888 |
| max utilization | 228.8% | 74.0% |
| overflow steps | 19/25 | 0/25 |
| final tokens | 2746 | 637 (53.1% of budget) |
| compactions | 0 | 2 |
| resets | 0 | 1 |
| cleared tool results | 0 | 4 |
| facts retained in final context | 18/18 | 18/18 |

Reset at the task boundary: 744 tokens before -> 253-token handoff; Task B's
first turn brings the window to 308 tokens. Hybrid final vs no-policy final:
637 vs 2746 tokens (-76.8%). Both runs retain all 18 tracked facts.

### 8.4 Reading the trace

- **Clearing fires first and does most of the work.** At step 7 `tc-001`
  (401 -> 47 tokens) is cleared, dropping the window from 1218 to 864. Clearing
  happens at steps 7, 10, 12, 15: four results, exactly the stale refetchable
  ones. `tc-004` and `tc-006` (non-refetchable) are never touched; `tc-007` and
  `tc-008` never become stale inside their tasks.
- **Compaction fires twice**, at steps 8 (926 -> 815) and 14 (907 -> 697). It
  runs only after clearing has already been applied, so compaction summarises a
  context that no longer contains the cleared payloads. Both compactions keep
  the last 4 turns verbatim and the tuned summary's bracketed lines make the
  second compaction absorb the first summary without losing facts.
- **Max hybrid utilization is 74.0% (888 tokens at step 13)**, just below the
  75% threshold (900). Because the check runs after appending a turn, a step
  can land at 888 and stay below budget; the next step's clearing or compaction
  brings it down.
- **The reset at step 20** turns 744 tokens of end-of-task-A context (summary,
  protected tool confirmations, recent turns) into a 253-token structured
  handoff. Task B then runs entirely under budget without another compaction.
- **No-policy** crosses 100% at step 7 and never recovers: 19 of 25 steps are
  over budget, ending at 228.8%. It retains every fact (nothing was ever
  dropped), which is the point: doing nothing has perfect recall and an
  unusable window.

## 9. Trade-offs and failure modes

### 9.1 The summary prompt drops the load-bearing fact

A generic summary keeps topic flow and loses IDs, amounts, constraints, and
decisions (naive recall: 4/13). Even a tuned prompt can miss a fact the cue
patterns do not recognise.

**Mitigation:** a fixed extraction rubric (goal, constraints, IDs, decisions,
preferences, open tasks), recall-first tuning, bracketed summary lines so
re-compaction carries facts forward, recall probes on sampled tasks, and the
raw transcript preserved outside the window for recovery and audit.

### 9.2 The summary invents a fact

An LLM summariser can produce a plausible amount, date, or approval code that
was never in the transcript.

**Mitigation:** instruction to copy identifiers and amounts verbatim, a
post-summary grounding check (every ID/money token in the summary must appear
in the source turns), lower temperature, and preserving the raw transcript for
verification. The lab's `hallucinated_claim_count` is the seed of that check.

### 9.3 Compaction loses continuity

A summary plus recent turns can drop the exact wording of an unresolved
exchange, leading to misunderstandings or re-asks (context anxiety).

**Mitigation:** keep recent turns verbatim; tune the summary for open tasks and
preferences; after compaction, run a short recall check on the goal,
constraints, and open tasks; prefer reset + handoff at task boundaries rather
than mid-task compaction.

### 9.4 Clearing a result that cannot be re-fetched

If a one-time confirmation is cleared, the agent loses the approval code or
the proof that the side effect happened. Replaying the call is worse: it may
submit a second refund or rotate a certificate again.

**Mitigation:** declare refetchability in the tool schema, default side-effecting
tools to protected, never clear non-refetchable results, and make the store
raise `NotRefetchableError` rather than return anything.

### 9.5 The pointer rots

The re-fetch endpoint is unavailable, the result expired, or the backend
returns different data than the snapshot.

**Mitigation:** scope and expire pointers, keep a fetch timestamp, return an
explicit "expired; re-call the tool" error, and alert when the re-fetch failure
rate exceeds a threshold.

### 9.6 Notes become a second unbounded window

If retrieval is loose or `k` is large, notes get pulled wholesale and the
window fills up anyway; if notes are stale, retrieval returns contradictions.

**Mitigation:** strict relevance scores, small `k`, token caps per pull,
supersede instead of append, timestamps on every note, and metrics for
note-pull precision and recall.

### 9.7 The handoff is thin

A goal-only handoff (37 tokens) drops 12 of 13 facts and triggers three
anxiety events. Resetting from a thin handoff is worse than compacting.

**Mitigation:** require all six handoff fields (fail or refuse the reset when
required fields are empty), build the handoff with the same recall-first
extractor, and allow note ids in the handoff so detail can be pulled back.

### 9.8 Resetting mid-task

A reset mid-task discards continuity and working context. The agent re-asks
for known facts, contradicts settled decisions, or violates preferences.

**Mitigation:** reset only at task boundaries; if the window is in danger
mid-task, clear or compact first; detect anxiety symptoms in transcripts
(re-asking IDs, reopening settled decisions) and count them.

### 9.9 Compaction thrash

Threshold-triggered compaction can fire on almost every turn near the limit,
spending summary calls for tiny savings.

**Mitigation:** hysteresis (compact only when utilization exceeds the threshold
by a margin or expected savings exceed a minimum), minimum age for summarisable
turns, and a metric for compactions per task.

### 9.10 The token proxy is not the bill

The chars/4 proxy under-counts code, JSON, and non-Latin text and ignores
caching.

**Mitigation:** use the provider tokenizer for budget enforcement in
production, keep the proxy for offline experiments, and measure cached vs
uncached input tokens separately.

### 9.11 The transcript is in-sample

The tracked facts, cue patterns, and probe queries were written together.

**Mitigation:** evaluate on held-out transcripts, define the fact rubric before
reading the summaries, and report per-kind recall rather than one aggregate.

## 10. Production checklist and metrics

### 10.1 Checklist

- [ ] Declare every tool as read-only/re-fetchable or side-effecting in its
      schema; default unknown tools to protected.
- [ ] Clear stale re-fetchable tool results before considering compaction;
      keep the last k tool results; keep tool, args, timestamp, and pointer.
- [ ] Keep a raw transcript log outside the window for audit and recovery.
- [ ] Write the summary prompt as an ordered rubric: goal, constraints, IDs,
      decisions, preferences, open tasks, drop list; instruct verbatim copying
      of identifiers and amounts.
- [ ] Keep the last N turns verbatim when compacting; tag summary lines so
      re-compaction is lossless for carried facts.
- [ ] Run a grounding check on every generated summary (IDs/amounts must exist
      in the source) and sample-audit summaries.
- [ ] Gate compaction on a soft threshold (for example 75%) with hysteresis.
- [ ] Reset only at task boundaries; build the handoff from the recall-first
      extractor; refuse the reset when any required handoff field is empty.
- [ ] Store durable facts in a note store with topic, tags, timestamp, and
      source turn; pull with a relevance threshold and small k; supersede stale
      notes.
- [ ] Track context utilization, compactions, clears, re-fetches, resets,
      handoff completeness, and anxiety events per task.
- [ ] Run recall probes after every compaction/reset on a sample of production
      tasks.

### 10.2 Metrics

| Metric | Definition | Initial target |
|---|---|---|
| utilization p50 / p95 | context tokens / window budget at each step | p95 < threshold |
| overflow rate | steps over budget / total steps | 0 |
| compaction count per task | compactions / task | monitor, alarm on thrash |
| post-compaction recall | probe facts present after compaction | > 0.95 |
| summary precision | claims grounded / claims | > 0.98 |
| cleared tokens share | tokens saved by clearing / raw tokens | monitor |
| re-fetch success rate | successful re-fetches / re-fetch attempts | > 0.99 |
| non-refetchable leak | protected results cleared (must be 0) | 0 |
| handoff completeness | required fields non-empty / 6 | 1.00 |
| note-pull precision | pulled notes used / pulled notes | > 0.8 |
| note-pull recall | needed facts retrievable / needed facts | > 0.95 |
| context anxiety events | re-asks + contradictions per task | trending to 0 |

### 10.3 Alerts

- utilization p95 crosses the hard budget or overflow steps appear;
- compaction count per task jumps without a change in task length;
- post-compaction recall on probes drops below 0.95;
- any protected result is cleared, or a re-fetch of a side-effecting tool is
  attempted;
- note store grows without bound or note-pull precision falls;
- handoff missing-field rate is above zero;
- context anxiety events appear in user complaints or transcripts.

## 11. How this lands in Project 1 and Project 2

### 11.1 Project 1 - RAG service

Project 1 (`phase-03-embeddings-rag/project-01-rag-service`) already retrieves
chunks and cites them. Context engineering adds the budget view:

- **Retrieved documents are re-fetchable tool results.** Instead of stuffing
  full chunks into the window, keep chunk ids and a short snippet, and re-fetch
  the full text when the answer needs it. Clearing applies to retrieval the
  same way it applies to tool output.
- **Add a budgeted context assembler.** Given a token budget, rank evidence,
  include top snippets, and report utilization; when the budget is exceeded,
  compact conversation history rather than dropping citations.
- **Keep a note store keyed by session/user.** Durable preferences and
  decisions survive across questions; pull only the notes relevant to the
  current query.
- **Evaluate recall and precision after compaction.** Reuse Project 1's golden
  answers as probes: after compaction, can the system still answer every probe
  question? Report lost facts, not only saved tokens.

### 11.2 Project 2 - AI Data Analyst

Project 2 is a long-running agent that calls data tools, iterates on analyses,
and produces reports. That is exactly the shape where windows grow:

- **Data query results are bulky and re-fetchable.** `describe_table`, SQL
  samples, profiling output, and plot specs can be cleared to pointers
  (query, connection, timestamp, cache key); final confirmation of a write or
  export is protected.
- **Multi-step analysis compacts.** Goal, constraints (filters, date range,
  currency, exclusions), decisions (which join, which metric definition),
  dataset IDs, and open questions go into the summary; scratch reasoning and
  failed SQL attempts do not.
- **Task boundaries reset.** "Analyse churn" followed by "build the board
  deck" is a reset with a handoff, not one giant transcript.
- **Notes hold the analysis memory.** Metric definitions, data caveats, and
  user preferences live in the note store and are pulled when a later question
  touches them.
- **Failures to guard against:** re-asking the user for a date range after a
  thin compaction (context anxiety), losing a metric definition and silently
  changing the analysis, or clearing a write confirmation.

### 11.3 Migration order

1. Instrument utilization and raw token counts per step.
2. Add tool-result clearing for read-only tools; verify zero protected leaks
   and measure tokens saved.
3. Add note writing/reading for durable facts; measure pull precision/recall.
4. Add tuned compaction at a soft threshold with recall probes in shadow mode.
5. Add reset + structured handoff at task boundaries; refuse thin handoffs.
6. Enable the hybrid policy behind a flag; compare overflow rate, recall, and
   anxiety events per task against the no-policy baseline.

## 12. Exercises

### Exercise 1 - Break the tuned extractor

Remove the `"never"` cue from `_CONSTRAINT_RE` and re-run `compact(turns_a,
"tuned")`.

Expected: the "Never share internal runbook links or call records" constraint
is no longer extracted; tuned recall drops from 13/13 to 12/13 and the
`$2,500` constraint sentence may still be captured by `"must"`/`"cap is"`.
Restore the cue and explain why recall-first tuning means growing the cue set
before trimming summary length.

### Exercise 2 - Change `keep_recent`

Run compaction with `keep_recent` = 1, 2, 4, 6, 8.

Expected: fewer recent turns means fewer tokens but lower naive recall (the
recent-turns safety net shrinks); more recent turns means higher recall and
more tokens (at 8, the last two tool results and more chatter are kept
verbatim). Find the point where tuned compaction stops being a clear win.

### Exercise 3 - Push a fact out of the recent window

Move the preference statement ("I prefer email updates...") from turn 17 to
turn 8, then re-run compaction.

Expected: naive recall drops from 4/13 to 3/13, and the naive anxiety report
gains a preference violation (3 events, wasted tokens rise). Tuned recall
stays 13/13 because the preference cue extracts it from the older turn.

### Exercise 4 - Clear the recent results too

Call `clear_tool_results(turns_a, keep_last=0)`.

Expected: `tc-007` (search_runbook) is also cleared; saved tokens rise from
1297 to 1562 (cleared context 800 tokens); non-refetchable `tc-004` and
`tc-006` stay protected. Explain why production usually keeps the last 1-2
results as the working set.

### Exercise 5 - Make a one-time result refetchable

Flip `confirm_refund` to `refetchable=True` and rebuild the fixture.

Expected: clearing now replaces `tc-004` with a pointer; the clearing table no
longer lists it as protected, and re-fetch would "restore" a confirmation that
should never be replayed. This is the failure mode the protection rule exists
to prevent.

### Exercise 6 - Lower the notes relevance gate

Change `NoteStore.pull` to `min_score=0, k=4` and re-run the four probes plus
the lunch query.

Expected: the lunch query pulls all four notes (tokens equal the full 162-token
store) and the window cost of an irrelevant query goes from 0 to 162. Explain
why a note store without a relevance gate is just a second window.

### Exercise 7 - Thin the handoff by one field

Drop `artifacts` from `Handoff.render` (or pass a handoff without IDs) and
re-run the anxiety report on the rendered text.

Expected: `ACCT-90412` disappears, so the re-ask event returns even though
every other field is present. One missing field is enough to trigger context
anxiety.

### Exercise 8 - Move the compaction threshold

Run the hybrid policy with `compact_threshold` at 0.50, 0.60, 0.75, 0.85, 0.95.

Expected: lower thresholds trigger more compactions earlier (more summary
calls, lower max utilization). Measured on this transcript: 0.50 fires 15
compactions (max 68.8%, final 594); 0.60 fires 9 (max 68.8%, final 637); 0.75
fires 2 (max 74.0%, final 637); 0.85 fires 1 (max 84.8%, final 637); 0.95 fires
0 (max 88.7% at 1065 tokens, final 637). Overflow stays at 0 for all five
because 1065 still fits the 1200 budget; the trade is compaction count against
headroom. 0.75 is the knee here: it keeps the window below the threshold with
only two compactions, while 0.95 leaves just 135 tokens of headroom before the
next bulky tool result would overflow.

### Exercise 9 - Disable clearing in the hybrid

Set `keep_last_tool_results` very large (so nothing is stale) and re-run the
hybrid.

Expected: compaction must absorb the tool payloads. Measured with
`keep_last_tool_results=99`: cleared results drop from 4 to 0, compactions rise
from 2 to 5, max utilization rises from 74.0% (888 tokens) to 85.1% (1021
tokens), overflow stays at 0, and final tokens are still 637 with 18/18 facts.
Clearing is what keeps the max utilization 11 points lower and saves three
compactions.

### Exercise 10 - Add a failed-attempt log to clearing

Add a tool turn that fails with a timeout and is retried, then extend clearing
so a stale failed attempt is replaced not with a raw pointer but with a
one-line record ("attempt 1: timeout; retry succeeded at turn N").

Expected: tokens saved, the record remains, and the agent does not retry the
same failing call. This is the "stale failed attempts -> clearing" row of the
policy table made concrete.

### Exercise 11 - Count cached tokens

Add a simple prompt-cache model: unchanged prefix tokens cost 10% of normal.
Compare no-policy, hybrid, and clearing-only total cost.

Expected: stable prefixes and clearing keep the cache warm; compaction rewrites
the prefix and temporarily loses cache hits, so cost-optimal policy may compact
later than token-optimal policy. This is why budget and cost thresholds are not
always the same number.

### Exercise 12 - LLM summary swap

Replace `tuned_summary` with a call to a real model using the rubric in section
3.2, keeping the same `CompactionResult` interface and hallucination checker.
Run 20 transcripts.

Expected: recall is lower than the template's 13/13; measure per-kind recall,
hallucinated claim rate, and token counts. Tune the rubric wording for recall
before trimming for precision.

## 13. Syllabus mapping

| Syllabus item | Where covered |
|---|---|
| Compaction: summarise-and-restart; lossy by design | 3.1, 3.6 |
| Tuning the summary prompt (recall first, then precision) | 3.2, 3.3, 3.4, 3.7 |
| What survives a summary | 3.5 |
| Tool-result clearing keeping the call record | 4.1, 4.2, 4.5 |
| Re-fetch safety and non-refetchable results | 4.2, 4.4, 4.6 |
| Structured note-taking / agentic memory | 5 |
| Context resets vs compaction; structured handoff | 6.1, 6.2, 6.3 |
| Context anxiety as a real failure | 6.4 |
| Choosing per symptom: growth -> compaction, bulky results -> clearing, persistence -> memory, failed attempts -> clearing, boundary -> reset, hybrid | 7 |
| Hybrid policy over a long scripted run | 8 |
| Failure modes and mitigations | 9 |
| Production checklist and metrics | 10 |
| Project 1 / Project 2 integration | 11 |
| Exercises with expected outcomes | 12 |

The lab's measured claim is narrow and reproducible: on a 25-turn, 2746-token
two-task transcript against a 1200-token budget, doing nothing overflows at
step 7 and ends at 228.8% of budget; tuned compaction keeps 13/13 facts where
naive compaction keeps 4/13; clearing removes 1297 tokens (54.9%) without
losing information and refuses to touch one-time results; notes recover 8/8
facts after a hard reset but cost 0 tokens when not relevant; a structured
handoff beats tuned compaction on size (253 vs 283 tokens) while giving up
recent-turn continuity; and a hybrid policy (clear, compact at 75%, reset at
the task boundary) stays at or below 74.0% utilization with 0 overflow steps,
2 compactions, 1 reset, 4 cleared results, and all 18 facts retained.

## 14. Sources and what was taken from each

### Anthropic - Context engineering cookbook (tool use / context engineering)

Source: https://platform.claude.com/cookbook/tool-use-context-engineering-context-engineering-tools

Used for:

- the framing that context is a finite, precious resource and that the agent's
  job includes curating what stays in the window over a long session;
- compaction as summarise-and-restart with recent turns kept;
- tool-result clearing as a surgical operation that keeps the call record and
  replaces stale re-fetchable payloads;
- structured note-taking as memory written outside the window;
- sub-agent / fresh-context patterns as the broader context-isolation family
  (topic 37 extends this);
- the emphasis on measuring what the model still knows after context surgery.

### Anthropic - Compaction documentation

Source: https://platform.claude.com/docs/en/build-with-claude/compaction

Used for:

- the summarise-older-turns, keep-recent-turns model of compaction;
- treating compaction as lossy and tuning the summary prompt's instructions
  for what must survive;
- the recall-first, then precision guidance for summary prompt iteration;
- the practical view that compaction happens near a threshold rather than
  only at the hard limit.

### Anthropic - Effective context engineering for AI agents (background)

Source: https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents

Used for:

- the attention-budget and context-rot framing that motivates a soft
  compaction threshold;
- the "smallest set of high-signal tokens" principle and the layer stack
  from topic 35.

### Topic 3 - the context window

Used for the hard limit and token budget framing; the lab's 1200-token budget
is a scale model of a real window with the same cliff.

### Topic 35 - from prompt engineering to context engineering

Used for the attention-budget and context-rot argument, and the idea that
system prompt, tool schemas, retrieved documents, history, and tool results all
compete for the same window. The lab models the variable part (messages and
tool results) and notes where fixed overhead sits.

### The implementation

`implementation/compaction_lab.py` is the source of every measured number in
this note. If you change the transcript, budget, threshold, extraction cues, or
note text, re-run the lab and update sections 3, 4, 5, 6, and 8.

## 15. One-paragraph summary

Long agent runs grow windows in four different ways, so there are four
primitives, not one. Compaction summarises older turns and keeps recent ones
verbatim; it is lossy by design, and a generic "summarise the conversation"
prompt drops the constraints, IDs, and decisions that matter. Tune the summary
prompt recall-first and precision-second: in the lab, a tuned rubric keeps
13/13 tracked facts at 283 tokens while a naive summary keeps 4/13 at 180
tokens. Tool-result clearing is the surgical, exact alternative for bulky
re-fetchable payloads: stale results become pointers that keep tool, args,
timestamp, and ref; re-fetch restores the payload byte-for-byte, and
non-refetchable one-time confirmations are never cleared. Structured notes
live outside the window, cost nothing while stored, are pulled only when
relevant, and recover all eight probe facts after a hard reset where an empty
window recovers none. A context reset at a task boundary trades continuity for
a clean slate rebuilt from a structured handoff (goal, constraints, decisions,
open tasks, artifacts, user preferences); a structured handoff is smaller than
tuned compaction (253 vs 283 tokens), while a thin 37-token goal-only handoff
drops to 1/13 facts and triggers re-ask, contradiction, and preference
violation events - context anxiety. Match the symptom to the primitive, then
run the hybrid: clear every step, compact at 75% utilization, reset at the
boundary with a handoff. On the scripted two-task run the hybrid stays at or
below 74.0% utilization with zero overflow steps (2 compactions, 1 reset, 4
cleared results) while no policy overflows at step 7 and ends at 228.8% of
budget; both retain all 18 facts. Clearing is exact, compaction is lossy, notes
are durable, resets are for boundaries, and the handoff is only as good as its
recall.
