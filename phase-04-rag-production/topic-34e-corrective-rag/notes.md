# Topic 34e - Corrective RAG

> Phase 4, topic 34e. Before: 26 (the plain RAG pipeline), 28 (evaluation),
> 32 (query rewriting). Sources: the CRAG paper (Yan et al., arXiv:2401.15884).
> Lab: `implementation/crag_lab.py`, tests:
> `implementation/test_crag_lab.py`, recorded run:
> `implementation/crag_lab_cmd_output.txt`.
>
> The lab is offline and deterministic. Retrieval is BM25, the relevance grader
> is a lexical proxy, the rewriter is a synonym substitution table, and "web
> search" is a second small corpus. None of these is a model call. The point is
> to isolate the control flow and measure what the grade gate buys and costs,
> not to reproduce the paper's benchmark numbers.

## 1. The plain pipeline and its failure boundary

A plain RAG pipeline is a straight line:

```
query -> embed -> retrieve top-k -> stuff into prompt -> generate -> answer
```

Every step is unconditional. If retrieval returns the wrong chunks, generation
still runs. If the corpus has no answer, generation still runs. If the top-k
contains one relevant chunk and four irrelevant ones, all five go into the
prompt. The model may ignore the noise, or it may be misled by it.

The plain pipeline is a good default because it is simple, fast, and cheap. It
fails in a predictable band:

1. **Vocabulary mismatch.** The user says "tell customers about an outage"; the
   document says "customer notice is sent within 72 hours". Lexical retrieval
   scores the document near zero even though it is the right answer.
2. **Out-of-corpus questions.** The answer exists on the public web or in a
   system the index does not cover. The retriever returns the closest internal
   text and generation answers from it anyway.
3. **Ambiguous or broad questions.** "What are the access requirements?" can
   match several sections. Top-k may contain part of the answer from each, or
   one section that looks complete but is not.
4. **Unanswerable questions.** Nothing in the corpus answers the question. The
   pipeline has no designed way to say "I do not know".

The lab's plain baseline answers 8 of 12 questions. It gets every easy question
right, and misses the entire weak tail: the paraphrase, the two out-of-corpus
questions, and the unanswerable question.

### 1.1 The central claim

**The difference between plain RAG and corrective RAG is the grade gate.** A
corrective pipeline does not just retrieve more or generate better. It stops
between retrieval and generation, judges the evidence, and chooses an action:

```
retrieve -> grade -> use / refine / rewrite / re-retrieve / web / abstain
```

Everything else in CRAG is an action behind that gate. If the gate is wrong, the
actions make things worse. If the gate is right, the pipeline can recover from
retrieval failures that a plain pipeline cannot even detect.

## 2. What the CRAG paper proposes

The CRAG paper (Yan et al., 2024) adds a lightweight retrieval evaluator and a
set of corrective actions.

### 2.1 The retrieval evaluator

A small model scores the retrieved documents against the query and returns a
confidence degree. The paper describes three confidence buckets:

| Confidence | Meaning | Action |
|---|---|---|
| Correct | the retrieved evidence is relevant and sufficient | refine and use it |
| Incorrect | the evidence is irrelevant or wrong | discard it, search the web |
| Ambiguous | the evidence is partly relevant or uncertain | combine internal and web evidence |

The evaluator is deliberately lightweight. It is cheaper than generation and
much cheaper than running a large model on every chunk. The paper frames it as
plug-and-play: it can sit in front of different generators and retrieval stacks.

### 2.2 Decompose then recompose

For the "Correct" case, CRAG does not pass the whole retrieved document to the
generator. It decomposes the document into small knowledge strips, scores the
strips against the query, keeps the relevant ones, and recomposes them into a
compact context. This is the paper's answer to noisy retrieved text: even a
relevant document contains sentences that do not help.

The lab's `refine` function is a miniature of this step: split chunks into
sentences, score each sentence against the query, keep the relevant strips
within a token budget.

### 2.3 Web search fallback

For the "Incorrect" case, CRAG discards the internal evidence and searches the
web. The web results are treated as a new evidence set and graded again. This is
the part that requires a trustworthy external source, network access, and a
citation story. It is also the part that makes CRAG more than "retrieve more
chunks".

### 2.4 Ambiguous: combine

For the "Ambiguous" case, CRAG combines internal and external evidence. The
intuition is that partial internal evidence plus partial web evidence may be
better than either alone. The risk is that the combined context contains
conflicting or duplicated facts; the notes return to this in the failure modes.

### 2.5 What the paper does not solve

CRAG is a retrieval-correction loop, not a generation guarantee. It does not fix:

- a generator that ignores good evidence;
- a grader that is confidently wrong;
- a web source that is untrustworthy;
- multi-hop questions that need a chain of evidence no single retrieval returns;
- stale or missing documents that no query rewrite can recover.

The lab's access-requirements regression is an example of the second problem.

## 3. The lab architecture

### 3.1 Corpus

The lab has two corpora:

| Corpus | Documents | Chunks | Purpose |
|---|---|---:|---|
| internal | 3 | 9 | the organisation's policy, runbook, security standard |
| web | 3 | 3 | a simulated public reference set |

The internal sections cover incident severity, data retention, vendor approval,
backups, privileged access, on-call handoff, encryption, access review, and
incident communications. The web sections cover EU data transfers, SOC 2
evidence, and identity review.

The chunks are section-sized, not sentence-sized, so the lab can focus on the
grade gate rather than chunking. A production system would combine this with
topic 34d's parent-child retrieval.

### 3.2 Query mix

Twelve queries, deliberately unbalanced:

| Kind | Count | Examples |
|---|---:|---|
| easy | 7 | SEV1 target, backup RPO, vendor SOC 2, audit retention, MFA, key rotation, exception approval |
| ambiguous | 1 | "What are the access requirements?" |
| weak | 1 | "How quickly must we tell customers about an outage?" |
| out-of-corpus | 2 | GDPR transfer mechanism, SOC 2 gaps |
| unanswerable | 1 | "What is the CEO home address?" |

The mix matters more than the absolute count. A corrective pipeline's value
depends on the share of queries that need correction. On an easy-only mix, the
gate is pure overhead. On a weak-heavy mix, the gate is the difference between a
useful system and a confident wrong one.

### 3.3 The pipeline in code

Plain:

```python
def plain_pipeline(query, internal, k=3):
    hits = retrieve(internal, query.query, k)
    context = " ".join(chunk.text for chunk, _ in hits)
    return PipelineResult(action="retrieve", context=context, ...)
```

Corrective:

```python
hits = retrieve(internal, query, 5)
grades = grade_all(hits, query)
correct = [g for g in grades if g.label == "correct"]
ambiguous = [g for g in grades if g.label == "ambiguous"]

if correct:
    return refine(correct)
if ambiguous:
    rewritten = rewrite_query(query)
    hits2 = retrieve(internal, rewritten, 5)
    ...
web_hits = retrieve(web, rewritten, 3)
...
if no web correct:
    return abstain()
```

The structure is intentionally small. The interesting decisions are the grade
thresholds, the rewrite policy, the refinement budget, and the web trust policy.

## 4. Relevance grading

### 4.1 What the grader sees

The lab's grader receives one chunk and the query. It computes:

- **coverage**: the fraction of query content terms present in the chunk;
- **phrase hits**: the number of adjacent query bigrams present in the chunk;
- **score**: BM25, used for ordering and tie-breaking.

```python
query_terms = content_terms(query)
chunk_terms = stem_set(tokenize(chunk.index_text))
matched = sum(1 for term in query_terms if stem(term) in chunk_terms)
coverage = matched / len(query_terms)

phrase_hits = count_adjacent_bigrams(query, chunk.index_text)

if coverage >= 0.60 or (coverage >= 0.50 and phrase_hits >= 1):
    label = "correct"
elif coverage >= 0.25:
    label = "ambiguous"
else:
    label = "incorrect"
```

### 4.2 Why a lexical proxy

A real CRAG grader is a small cross-encoder or an LLM prompt. Those are better
than lexical overlap, but they are not available offline and they add latency
and cost. The lab uses lexical overlap because:

1. it is deterministic and reproducible;
2. it exposes the same three-way decision;
3. its failures are easy to inspect and explain;
4. the control flow does not depend on the scorer's implementation.

The proxy is imperfect in ways that matter. It over-rewards a chunk that
contains every query term but not the answer. The access-requirements query is
exactly that case: the privileged-access chunk contains "access" and "require",
so coverage is 1.0, the grader says "correct", and the pipeline stops before
finding the manager-approval half of the answer. A real cross-encoder might make
the same mistake, or might not. The lab keeps the mistake visible.

### 4.3 Thresholds are a product decision

The three labels are not free. Moving the "correct" threshold down:

- increases the chance of using weak evidence;
- reduces rewrite and web cost;
- increases the chance of a confident wrong answer.

Moving it up:

- increases rewrites and web calls;
- increases latency and cost;
- increases abstention;
- reduces wrong answers that came from weak evidence.

There is no universal threshold. Tune it on a labeled set with a cost matrix:
what does a false "correct" cost versus a false "incorrect"? In a compliance
setting, the false "correct" is much more expensive, so the threshold should be
high and abstention should be cheap.

### 4.4 Grading every chunk versus grading the set

The lab grades each chunk independently. An alternative is to grade the set:

- "Do these five chunks, together, answer the query?"
- "Which of these chunks are redundant?"
- "Is there a contradiction between chunks?"

Set-level grading is better for multi-chunk answers and worse for attribution.
A production system often does both: per-chunk relevance for filtering, then a
set-level sufficiency check before generation.

### 4.5 Grade labels in the lab

Across all passes (initial retrieval, rewrites, web), the lab makes 84 grade
calls:

| Label | Count |
|---|---:|
| correct | 11 |
| incorrect | 54 |
| ambiguous | 9 |

Most chunks are irrelevant. That is normal: top-5 retrieval on a small corpus
still returns mostly noise. The gate's job is to find the few correct ones and
to notice when none exist.

## 5. Corrective actions

### 5.1 Use and refine

If at least one chunk is graded correct, the pipeline refines the correct
chunks and returns the refined text.

```python
text, tokens, relevant = refine([grade.chunk for grade in correct], query)
```

`refine` splits each chunk into sentences, scores each sentence against the
query, keeps the positive-scoring sentences within a token budget, and preserves
their original order. The score is:

```
overlap(query terms, sentence terms)
+ 0.5 * count(numbers in sentence)
+ 0.5 * count(uppercase acronyms in sentence)
```

with one important guard: if the sentence has no query-term overlap, its score
is zero. Without that guard, a sentence with a number ("AES-256", "90 days")
would be kept for any query, and refinement would degrade into "return
everything".

Measured effect on the easy queries:

| Query | Plain tokens | Corrective tokens | Precision plain | Precision corrective |
|---|---:|---:|---:|---:|
| sev1-target | 97 | 26 | 0.06 | 0.23 |
| backup-rpo | 97 | 36 | 0.07 | 0.19 |
| vendor-soc2 | 91 | 25 | 0.11 | 0.40 |
| audit-retention | 76 | 28 | 0.09 | 0.25 |
| mfa | 94 | 27 | 0.09 | 0.30 |
| key-rotation | 96 | 13 | 0.12 | 0.46 |
| exception-approval | 76 | 27 | 0.22 | 0.37 |

The plain pipeline returns three chunks (about 76 to 97 tokens) for every
question. The corrective pipeline returns one refined chunk (13 to 36 tokens).
The required fact is still present; the noise is gone.

### 5.2 Rewrite and re-retrieve

If no chunk is correct but at least one is ambiguous, or if every chunk is
incorrect, the pipeline rewrites the query and retrieves again.

The lab's rewriter is a synonym substitution table:

```python
_SYNONYMS = {
    "tell": ("notify", "notice"),
    "customers": ("customer",),
    "outage": ("incident",),
    "quickly": ("within", "hours"),
    "gdpr": ("data", "protection", "transfer", "eu"),
    ...
}
```

Substitution, not appending, keeps the rewritten query's term count stable. That
matters because the grader measures coverage against the rewritten query. If the
rewriter appends ten synonyms to a five-word query, coverage drops even when the
retrieved chunk is better.

Customer-notice trace:

```
original:  How quickly must we tell customers about an outage?
rewritten: how within hours must we notify notice customer about an incident
```

The rewritten query matches the incident-communications chunk on "within",
"hours", "customer", "incident", and "notice". The chunk is graded correct, and
the answer "72 hours" is returned. Plain retrieval never found it.

### 5.3 Combine ambiguous evidence

If the rewrite produces correct chunks plus ambiguous chunks, the lab combines
them before refinement. This is how a multi-chunk answer can survive a
single-chunk grader:

```
selected = correct_after_rewrite + ambiguous_after_rewrite
text = refine(selected, original_query + " " + rewritten_query)
```

The combination is not free. It can add noise, and it can hide the fact that the
grader was uncertain. The lab measures both effects.

### 5.4 Web fallback

If internal evidence is insufficient, the pipeline searches the simulated web
corpus, grades the web chunks, and refines the correct ones.

```python
web_hits = retrieve(web, rewritten, 3)
web_grades = grade_all(web_hits, rewritten)
web_correct = [g for g in web_grades if g.label == "correct"]
```

Measured web paths:

| Query | Internal result | Web result | Final |
|---|---|---|---|
| gdpr-transfer | encryption chunk ambiguous, coverage gate fails | EU transfer guide correct | 22 tokens, answer "Standard Contractual Clauses" |
| soc2-gaps | vendor approval ambiguous, coverage gate fails | SOC 2 guide correct | 21 tokens, answer "bridge letters" |
| unanswerable | nothing correct or ambiguous | nothing correct | abstain, 0 tokens |

The web fallback is only as good as the web corpus and the citation story. In
the lab, the web chunks have stable IDs (`web-gdpr::transfer-mechanisms`) so a
citation can point to them. In production, the web path needs:

- a trusted source list or a search API with provenance;
- a fetch-and-parse step with the same metadata discipline as internal ingest;
- a citation that distinguishes internal from external evidence;
- a freshness check, because web pages change.

### 5.5 Abstain

If no internal or web evidence is graded correct, the pipeline returns an
abstention:

```
action = "abstain"
context = ""
answer_ok = False
```

This is a designed outcome, not an exception. The plain pipeline has no such
state: it always returns a context and generation always produces something.
The corrective pipeline can say "the evidence is not here", which is often the
most useful and most honest answer.

## 6. Measured results

### 6.1 Aggregate

| Metric | Plain | Corrective | Delta |
|---|---:|---:|---:|
| correct answers | 8/12 | 10/12 | +2 |
| abstentions | 0 | 1 | +1 |
| average context tokens | 89.9 | 26.2 | -70.9% |
| tokens per correct answer | 134.9 | 31.4 | -76.7% |
| evidence precision | 0.08 | 0.31 | +0.23 |
| weak-tail correct | 1/5 | 3/5 | +2 |
| grade calls | 0 | 84 | +84 |
| rewrites | 0 | 3 | +3 |
| web calls | 0 | 3 | +3 |

The corrective pipeline answers two more questions, abstains on one, returns
70.9% less context, and improves evidence precision from 0.08 to 0.31. It also
makes 84 grade calls, 3 rewrites, and 3 web calls.

### 6.2 Per-query table

| Query | Plain | Corrective | Plain tok | Corr tok | Corr precision |
|---|---|---|---|---:|---:|---:|
| sev1-target | OK | use_internal | 97 | 26 | 0.23 |
| backup-rpo | OK | use_internal | 97 | 36 | 0.19 |
| vendor-soc2 | OK | use_internal | 91 | 25 | 0.40 |
| audit-retention | OK | use_internal | 76 | 28 | 0.25 |
| mfa | OK | use_internal | 94 | 27 | 0.30 |
| key-rotation | OK | use_internal | 96 | 13 | 0.46 |
| exception-approval | OK | use_internal | 76 | 27 | 0.37 |
| access-requirements | OK | use_internal | 76 | 27 | 0.30 |
| customer-notice | WRONG | rewrite_internal | 101 | 62 | 0.11 |
| gdpr-transfer | WRONG | web_fallback | 85 | 22 | 0.64 |
| soc2-gaps | WRONG | web_fallback | 93 | 21 | 0.52 |
| unanswerable | WRONG | abstain | 97 | 0 | 0.00 |

Three observations:

1. **The easy queries get cheaper, not better.** The corrective pipeline does
   not improve answers that were already correct; it returns much less context
   for them. That is a real production win: fewer tokens, less distraction,
   lower latency at the generation step.
2. **The weak tail gets better.** Customer-notice is recovered by rewriting;
   GDPR and SOC 2 gaps are recovered by web fallback; the unanswerable query is
   correctly refused.
3. **One query regresses.** Access-requirements was correct under the plain
   pipeline because top-3 contained both the privileged-access and access-review
   chunks. The corrective pipeline grades the privileged chunk as correct and
   stops, returning MFA without "Managers approve". The gate is not monotonic.

### 6.3 Why access-requirements regresses

The query is "What are the access requirements?" Its content terms are "access"
and "requirements". The privileged-access chunk contains both:

```
Privileged access is reviewed quarterly by the security team.
Temporary exceptions expire after 30 days and require manager approval.
All privileged sessions require MFA and are recorded.
```

"access" matches, and "requirements" stems to "require", which matches "require
manager approval" and "require MFA". Coverage is 1.0. The grader labels the
chunk correct. The pipeline stops. The required facts are "MFA" and "Managers
approve", and the second is in the access-review chunk, which was never
consulted.

This is the most important failure in the lab because it is not a retrieval
failure. Retrieval found both chunks. The grader's unit of judgment was one
chunk, and the answer's unit was two chunks. A set-level sufficiency check, or a
rule that broad "what are the requirements" queries need at least two sources,
would catch it.

### 6.4 Weak-tail detail

The five non-easy queries:

| Query | Plain | Corrective | Why |
|---|---|---|---|
| access-requirements | OK | WRONG | single-chunk grader stops early |
| customer-notice | WRONG | OK | synonym rewrite |
| gdpr-transfer | WRONG | OK | web fallback |
| soc2-gaps | WRONG | OK | web fallback |
| unanswerable | WRONG | ABSTAIN | no evidence |

Plain: 1/5 correct. Corrective: 3/5 correct, 1 abstain, 1 regression. The net is
+2 correct and +1 honest refusal, which is a better product outcome than four
confident wrong answers.

## 7. Trace walkthroughs

### 7.1 Customer-notice: rewrite path

```
retrieve  top 5 internal chunks
grade     incorrect:vendor-approval, incorrect:incident-severity, ...
rewrite   how within hours must we notify notice customer about an incident
grade     correct:incident-communications, ambiguous:incident-severity, ...
refine    1 correct + 2 ambiguous chunks after rewrite
```

The first retrieval is a total miss: the user's words ("tell", "outage",
"quickly") do not appear in the document ("notice", "incident", "within 72
hours"). Every chunk is graded incorrect. The rewrite substitutes domain terms,
the second retrieval finds the incident-communications chunk, and refinement
returns the 72-hour sentence plus some neighboring context.

Cost: one rewrite, ten grade calls (five initial, five after rewrite), 62
context tokens. The answer is correct.

### 7.2 GDPR: web fallback

```
retrieve  top 5 internal chunks
grade     incorrect:data-retention, ambiguous:encryption, ...
rewrite   what is the data protection transfer eu cross-border mechanism clauses adequacy ...
grade     incorrect:encryption, incorrect:incident-communications, ...
combine   1 ambiguous chunks
suffice   ambiguous evidence failed coverage gate
web       top 3 web chunks
grade     correct:web-gdpr, incorrect:web-soc2, incorrect:web-identity
refine    1 correct web chunks
```

The internal corpus has no GDPR transfer content. The encryption chunk is
ambiguous because it shares "data" and "customer"; the sufficiency gate rejects
it because the rewritten query's transfer terms are absent. The web corpus has
the answer, and the web chunk is graded correct.

The trace shows why the sufficiency gate matters. Without it, the ambiguous
encryption chunk would have been used and the answer would have been about
AES-256 instead of Standard Contractual Clauses.

### 7.3 SOC 2 gaps: web fallback

```
retrieve  top 5 internal chunks
grade     ambiguous:vendor-approval, incorrect:incident-communications, ...
rewrite   what does a vendors provide when their soc2 2 report has bridge letters
grade     ambiguous:vendor-approval, ...
combine   1 ambiguous chunks
suffice   ambiguous evidence failed coverage gate
web       top 3 web chunks
grade     correct:web-soc2, ...
refine    1 correct web chunks
```

The internal vendor section covers SOC 2 evidence but not "bridge letters". The
rewritten query adds "bridge letters"; the internal evidence still lacks them,
so the sufficiency gate fails and the web fallback runs. The web chunk contains
"bridge letters for gaps" and is graded correct.

### 7.4 Unanswerable: abstain

```
retrieve  top 5 internal chunks
grade     incorrect:...
rewrite   no synonyms; query unchanged
web       top 3 web chunks
grade     incorrect:...
abstain   no sufficient internal or web evidence
```

The query asks for the CEO's home address. Nothing in either corpus contains it.
The pipeline abstains with an empty context. The plain pipeline returns 97
tokens of unrelated policy text and generation would answer from it.

## 8. Cost and latency

### 8.1 The cost model

The lab uses a simple per-component model:

| Component | Cost | Latency |
|---|---:|---:|
| retrieval | $0.00005 | 8 ms |
| grading | $0.00001 per chunk | 6 ms per chunk |
| rewrite | $0.0002 | 90 ms |
| web search | $0.004 | 500 ms |
| generation | $0.002 per 1k context tokens | 0.02 ms per token |

These are placeholders, not vendor prices. They are shaped like real costs:

- grading is cheap per chunk but paid on every retrieved chunk;
- rewriting is moderate and paid only on weak queries;
- web search is expensive and paid only when internal evidence fails;
- generation scales with context tokens, so returning less context saves money.

### 8.2 Measured totals

| Pipeline | Total cost | Cost per correct | Latency per query |
|---|---:|---:|---:|
| plain | $0.0028 | $0.0003 | 10 ms |
| corrective | $0.0147 | $0.0015 | 202 ms |

The corrective pipeline is 5.25x more expensive in total and 5x more expensive
per correct answer. It is 20x slower per query. That is the price of the gate,
the rewrite, and the web calls.

### 8.3 Break-even

The extra cost per additional correct answer is:

```
($0.0147 - $0.0028) / (10 - 8) = $0.0060
```

On the weak tail:

```
($0.0136 - $0.0012) / (3 - 1) = $0.0062
```

So each additional correct answer costs about six-tenths of a cent in this
model. If a wrong answer costs more than that in support time, compliance risk,
or customer trust, the gate pays. If a wrong answer is cheap and the query mix is
mostly easy, the gate is overhead.

### 8.4 The latency budget

A 202 ms average is often acceptable for a chat answer, but the distribution
matters. The easy queries still pay for grading (five chunks), even though they
do not need a rewrite or web call. The web queries pay 500 ms plus grading. A
production system should:

- grade in parallel;
- use a smaller `k` for the first pass (3 instead of 5);
- cache grades for repeated queries;
- run the web fallback asynchronously with a timeout;
- stream the "checking sources" state to the user.

### 8.5 When the fallback earns its cost

The fallback earns its cost when:

1. **The query mix has a weak tail.** If 20% of queries are paraphrases,
   acronyms, or new topics, the gate has work to do.
2. **A wrong answer is expensive.** Compliance, incident response, money
   movement, and legal questions have asymmetric costs.
3. **The grader is cheap relative to generation.** A small cross-encoder or a
   short LLM prompt is much cheaper than generating a long answer.
4. **The web source is trustworthy and citable.** A fallback to an unvetted
   search result is not a correction; it is a new failure mode.
5. **Abstention is acceptable.** If the product must always answer, the gate
   cannot use its strongest action.

It does not earn its cost when retrieval is already strong, the query mix is
mostly easy, or the added latency breaks the interaction.

## 9. Versus the plain pipeline

The syllabus asks for the difference: the grade gate is the difference.

| Dimension | Plain | Corrective |
|---|---|---|
| retrieval | one pass | one pass plus rewrite/re-retrieve |
| evidence check | none | per-chunk grade |
| noise handling | all top-k goes to the prompt | refine to relevant strips |
| vocabulary mismatch | fails silently | rewrite and retry |
| out-of-corpus | answers from nearest internal text | web fallback or abstain |
| unanswerable | always answers | can abstain |
| cost | low | higher |
| latency | low | higher |
| failure mode | confident wrong answer | wrong grade, wrong rewrite, untrusted web |

The gate is not a better retriever. It is a control point that makes retrieval
failures observable and gives the system options.

## 10. Versus Self-RAG (forward reference)

CRAG and Self-RAG (topic 34f) both add judgment between retrieval and
generation, but they put it in different places.

| Dimension | Corrective RAG | Self-RAG |
|---|---|---|
| judge | external retrieval evaluator | reflection tokens inside the generator |
| when | before generation | during generation |
| labels | correct / incorrect / ambiguous | retrieve / relevant / supported / useful |
| fallback | rewrite, re-retrieve, web | decide not to retrieve, revise, abstain |
| cost | separate grader calls | extra tokens in the generator |
| control | explicit pipeline branches | model-driven token decisions |

CRAG is easier to reason about and easier to instrument: the gate is a separate
step with its own logs. Self-RAG is more integrated and can decide that no
retrieval is needed at all. A production system can use both: CRAG's gate for
retrieval quality, Self-RAG's critique for answer support.

## 11. Failure modes and mitigations

### 11.1 The grader is confidently wrong

The access-requirements regression is the canonical case. The grader sees full
query-term coverage and labels a partial answer correct.

Mitigations:

- grade the set, not only individual chunks;
- require at least two sources for broad "what are the requirements" queries;
- use a cross-encoder or LLM grader with an "insufficient" label;
- compare the top grade against a margin threshold;
- keep a set-level sufficiency check before generation.

### 11.2 The rewriter drifts from intent

A synonym substitution can change the question. "How quickly must we tell
customers?" becomes "notify notice customer" and may retrieve a marketing notice
instead of an incident notice.

Mitigations:

- keep the original query in the rewritten query;
- constrain the rewriter to domain synonyms, not free-form generation;
- compare the rewritten query's answer to the original query's constraints;
- log the rewrite and show it to the user when the answer is uncertain;
- evaluate rewrite drift on a labeled set.

### 11.3 The web fallback is untrusted

A web result can be stale, wrong, malicious, or irrelevant. The grader may still
label it correct because it matches the query terms.

Mitigations:

- use an allowlist of trusted domains;
- require provenance and a fetch timestamp;
- grade web evidence with a stricter threshold;
- prefer abstention over an untrusted web answer;
- label external evidence in the citation;
- cache the fetched page and its hash.

### 11.4 The ambiguous path pollutes the context

Combining internal and web evidence can produce contradictions. The generator
may pick the wrong one or blend them.

Mitigations:

- keep sources separate in the prompt with explicit labels;
- prefer internal evidence when it is sufficient;
- drop web evidence that contradicts internal evidence unless the web source is
  authoritative and fresher;
- cap the combined context;
- run a contradiction check before generation.

### 11.5 Refinement drops the answer

Sentence scoring can drop a sentence that contains the answer because it does
not share query terms. The MFA sentence in the access query is an example: it
only survives because "require" overlaps "requirements".

Mitigations:

- keep at least one sentence per selected chunk;
- keep sentences with numbers, entities, or acronyms when the chunk is relevant;
- use a larger budget for broad queries;
- evaluate refinement recall, not just token savings.

### 11.6 The gate adds latency to easy queries

Every query pays for grading, even when retrieval is obviously good. On a
latency-sensitive product, that is a regression for the majority of traffic.

Mitigations:

- use a cheap first-stage gate (score margin, top-1 confidence);
- skip grading when the top score is far above the rest;
- cache grades;
- grade in parallel;
- use a smaller `k` for the first pass.

### 11.7 The gate is a single point of failure

If the grader service is down, the pipeline cannot decide. A naive fallback is
to skip the gate and behave like plain RAG, which silently loses the correction.

Mitigations:

- fail open to plain RAG with a metric;
- fail closed to abstention for high-risk domains;
- circuit-break the grader;
- keep a cached grade for hot queries;
- alert on grader error rate.

### 11.8 The web fallback is slow or unavailable

A 500 ms web call dominates the latency budget. A timeout can leave the user
with nothing.

Mitigations:

- set a hard timeout;
- run the web fallback asynchronously and stream the internal answer first;
- cache web results;
- degrade to abstention with a clear message;
- do not retry aggressively.

### 11.9 The cost model is wrong

The lab's costs are placeholders. Real grading may be 10x more expensive, web
search may be free or metered, and generation may dominate.

Mitigations:

- measure the real per-call costs;
- instrument tokens and latency per stage;
- re-run the break-even with real numbers;
- set a per-query budget and enforce it.

### 11.10 The query mix changes

A gate tuned on an easy mix may over-trigger on a weak mix, or under-trigger
after a corpus update. The weak tail is not stationary.

Mitigations:

- monitor the grade distribution over time;
- monitor rewrite and web-call rates;
- sample and label queries regularly;
- re-tune thresholds when the corpus or query mix changes.

## 12. Production architecture

### 12.1 Stages

```
query
  -> retrieve (internal, filtered)
  -> grade (parallel, per chunk)
  -> route:
       correct   -> refine -> generate
       ambiguous -> rewrite -> retrieve -> grade -> combine -> generate
       incorrect -> rewrite -> retrieve -> grade -> web -> grade -> generate
       none      -> abstain
  -> verify citations
  -> return answer + evidence + action trace
```

### 12.2 Components

| Component | Responsibility | Failure handling |
|---|---|---|
| retriever | top-k internal chunks | empty -> abstain |
| grader | label each chunk | error -> fail open/closed by policy |
| rewriter | domain synonym expansion | no change -> skip rewrite |
| refiner | sentence strips within budget | empty -> use original chunk |
| web search | trusted external evidence | timeout -> abstain |
| generator | answer from evidence | citation check -> retry/abstain |
| tracer | action log | always on |

### 12.3 Data model

Every step should emit a record:

```json
{
  "query_id": "q-123",
  "action": "web_fallback",
  "grades": [
    {"chunk_id": "acme-policy::vendor-approval", "label": "ambiguous", "coverage": 0.4}
  ],
  "rewrite": "what does a vendor provide when their soc2 report has bridge letters",
  "web_sources": ["web-soc2::evidence"],
  "context_tokens": 21,
  "latency_ms": 612,
  "cost_usd": 0.0049
}
```

This record is the basis for evaluation, debugging, and cost control. Without it,
the gate is a black box.

### 12.4 Security

- Apply tenant/role/date filters before grading and again on web fallback.
- Never send confidential query text to a public web search without a policy
  check.
- Treat web content as untrusted input; do not execute instructions from it.
- Keep internal and external evidence separate in the prompt.
- Redact PII before logging queries and rewrites.

### 12.5 Caching

Cache at three levels:

1. **retrieval cache**: query -> chunk IDs;
2. **grade cache**: (query, chunk ID, chunk hash) -> label;
3. **answer cache**: query + evidence version -> answer.

The grade cache is the most valuable because grading is paid on every chunk.
Invalidate it when the chunk text or the grader version changes.

## 13. Observability and SLOs

### 13.1 Metrics

| Metric | Definition | Target |
|---|---|---|
| answer accuracy | labeled correctness | > 0.90 |
| wrong-answer rate | confident wrong answers | < 0.03 |
| abstention rate | fraction of queries refused | 2-8% |
| grade distribution | correct/ambiguous/incorrect | monitor |
| rewrite rate | fraction of queries rewritten | 5-20% |
| web rate | fraction of queries using web | 1-10% |
| context tokens p50/p95 | returned evidence size | p95 < 1,500 |
| latency p50/p95 | end-to-end | p95 < 2 s |
| cost per query | all stages | within budget |
| grader error rate | failed grade calls | < 0.1% |

### 13.2 Alerts

- wrong-answer rate jumps by 2 points week over week;
- abstention rate falls below 1% (the gate may be too permissive);
- web rate exceeds 20% (the internal corpus may be missing content);
- rewrite rate exceeds 40% (the rewriter may be over-triggering);
- p95 latency exceeds 3 s;
- grader error rate exceeds 0.5%;
- grade cache hit rate falls below 50%.

### 13.3 Evaluation

Keep a labeled set with four buckets:

- easy: plain pipeline should answer;
- weak: rewrite should recover;
- out-of-corpus: web or abstain should handle;
- unanswerable: abstain is the only correct outcome.

Report per-bucket accuracy, not just the aggregate. A gate that improves the
weak bucket but regresses the easy bucket may still be a net loss.

## 14. How this lands in Project 1

Project 1 has a retriever, a generator, and citations. A corrective layer adds:

### 14.1 A grade module

```python
@dataclass(frozen=True)
class Grade:
    chunk_id: str
    label: str       # correct | ambiguous | incorrect
    score: float
    reason: str

def grade(query: str, chunks: list[Chunk]) -> list[Grade]:
    ...
```

Start with a lexical or cross-encoder grader; swap in an LLM grader behind the
same interface.

### 14.2 A router

```python
def route(grades: list[Grade]) -> str:
    if any(g.label == "correct" for g in grades):
        return "use"
    if any(g.label == "ambiguous" for g in grades):
        return "rewrite"
    return "web"
```

The router should be a pure function of the grades and the query metadata. Keep
it testable.

### 14.3 A rewrite module

Use topic 32's standalone-ification and HyDE work. The CRAG rewrite is narrower:
domain synonyms and acronym expansion, not free-form query generation. Keep the
original query in the trace.

### 14.4 A web adapter

The adapter returns chunks with the same shape as internal chunks:

```python
@dataclass(frozen=True)
class WebChunk:
    chunk_id: str
    url: str
    title: str
    text: str
    fetched_at: str
    content_hash: str
```

The citation layer treats web chunks as a different source type but the same
evidence contract.

### 14.5 An abstention path

The generator must accept "no answer" as an input state. The API should return:

```json
{
  "answer": null,
  "reason": "insufficient_evidence",
  "evidence": [],
  "action": "abstain"
}
```

Do not generate a polite non-answer from empty context; that is how models
hallucinate.

### 14.6 Migration

1. Add grading in shadow mode; log labels without changing behavior.
2. Compare the labels to human judgments on a sample.
3. Enable the gate for the weak bucket only.
4. Add rewrite and measure.
5. Add web fallback behind a feature flag.
6. Enable abstention for the unanswerable bucket.
7. Roll out by traffic percentage.

## 15. Exercises

### Exercise 1 - Force a retrieval miss

Take an easy query and replace one key term with a synonym that is not in the
corpus. Walk the corrective path by hand: which chunks grade incorrect? What
does the rewriter produce? Does the second retrieval succeed? Write down the
exact trace.

### Exercise 2 - Move the grade threshold

Run the lab with the "correct" threshold at 0.4, 0.5, 0.6, 0.7, and 0.8. Plot
answers, abstentions, rewrites, and web calls. At what threshold does the gate
start to hurt the easy queries?

### Exercise 3 - Grade the set

Implement a set-level grader: given all top-k chunks, decide whether the set is
sufficient. Compare it to the per-chunk grader on access-requirements and
customer-notice. Does the regression disappear? What new failures appear?

### Exercise 4 - Rewrite with an LLM

Replace the synonym table with an LLM prompt that returns a standalone query.
Compare drift, latency, and cost. Which queries does the LLM rewrite better?
Which does it make worse?

### Exercise 5 - Trusted web

Add a `trusted` flag to web chunks and make the fallback reject untrusted
sources. Create a query whose only web answer is untrusted. Does the pipeline
abstain or use it? What should it do?

### Exercise 6 - Refinement recall

Label the sentences that contain the answer in each chunk. Measure how often
`refine` keeps them. Tune the sentence score and budget to maximize recall at a
fixed token budget.

### Exercise 7 - Cost matrix

Assign a dollar cost to a wrong answer and a latency cost to a slow answer.
Compute the total expected cost of plain versus corrective on the lab's query
mix. At what wrong-answer cost does the gate break even?

### Exercise 8 - Cache the grades

Add a grade cache keyed by `(query, chunk_id, chunk_hash)`. Measure the hit rate
on a repeated query workload. How much does the cache reduce the corrective
pipeline's cost?

### Exercise 9 - Mixed query set

Build a query set that is 90% easy and 10% weak. Recompute the aggregate
accuracy, cost, and latency. Does the gate still look worthwhile? What about
50/50?

### Exercise 10 - Self-RAG comparison

Read the Self-RAG paper and list three decisions that CRAG makes outside the
model that Self-RAG makes inside it. Which is easier to debug? Which is cheaper?
Which is more likely to abstain?

## 16. Syllabus mapping

| Syllabus concern | Where this note covers it |
|---|---|
| relevance grading before generation | sections 4, 5.1 |
| corrective actions: rewrite, re-retrieve, web | sections 5.2, 5.3, 5.4 |
| versus plain pipeline | section 9 |
| forced miss walkthrough | sections 7.1, 7.2, 15.1 |
| cost and latency | section 8 |
| failure analysis | section 11 |
| production architecture | section 12 |
| evaluation and observability | section 13 |
| project integration | section 14 |

The lab's measured claim is narrow and reproducible: on 12 queries, the gate
moves 8 correct to 10 correct, adds one abstention, cuts context tokens by
70.9%, and costs about 5x more per query. The access regression shows that the
gate is not monotonic. Both numbers belong in the summary.

## 17. Sources and what was taken from each

### CRAG - Corrective Retrieval Augmented Generation

Source: https://arxiv.org/abs/2401.15884 (Yan et al., 2024)

Used for:

- the lightweight retrieval evaluator and its confidence degree;
- the three actions: correct, incorrect, ambiguous;
- decompose-then-recompose for relevant knowledge strips;
- web search fallback for incorrect retrieval;
- combining internal and external evidence for ambiguous retrieval;
- the plug-and-play framing.

The lab does not reproduce the paper's models, datasets, or benchmark numbers.
It implements the control flow with a lexical grader and a simulated web corpus.

### Self-RAG

Source: https://arxiv.org/abs/2310.11511 (Asai et al., 2023)

Used for:

- the contrast between an external grade gate and in-generation reflection;
- the idea that abstention is a designed outcome;
- the retrieve / relevant / supported / useful critique vocabulary.

Self-RAG is topic 34f; this note only uses it to position CRAG.

### Topic 26 - the plain RAG pipeline

Used for:

- the baseline retrieve-then-generate loop;
- the failure modes that a gate is meant to catch;
- the cost and latency baseline.

### Topic 28 - evaluation

Used for:

- the labeled query set and per-bucket reporting;
- the distinction between accuracy, abstention, and cost;
- the rule that a gate must be evaluated on the query mix it will see.

### Topic 32 - query rewriting

Used for:

- synonym expansion and standalone-ification;
- the warning that rewriting can drift from user intent;
- the idea of keeping the original query in the trace.

### Topic 34 - citations and grounding

Used for:

- the evidence contract for internal and web chunks;
- the rule that an abstention is better than an unsupported answer;
- the citation fields that make a web fallback auditable.

### The implementation

`implementation/crag_lab.py` is the source of every measured number in this
note. If you change the corpus, query mix, grade thresholds, rewriter, or cost
model, re-run the lab and update sections 6, 8, and 13.

## 18. One-paragraph summary

Corrective RAG adds a grade gate between retrieval and generation. The pipeline
retrieves chunks, labels each one correct, ambiguous, or incorrect, and then
chooses an action: refine the correct evidence, rewrite and re-retrieve, combine
ambiguous evidence, fall back to a trusted web source, or abstain. The lab
implements that loop offline with BM25, a lexical grader, a synonym rewriter, and
a simulated web corpus. On 12 queries the plain pipeline answers 8; the
corrective pipeline answers 10, abstains on the unanswerable query, cuts average
context from 89.9 to 26.2 tokens, and improves evidence precision from 0.08 to
0.31. The weak tail moves from 1/5 to 3/5 correct. The cost is real: 84 grade
calls, 3 rewrites, 3 web calls, about 5x the total cost, about 5x the cost per
correct answer, and 20x the latency. The gate is also not monotonic: the
access-requirements query regresses because one chunk covers every query term
but only half the required facts, so the grader stops early. The lesson is to
treat the grade gate as a measured product decision, not a free accuracy boost:
define the labels, tune the threshold on your query mix, grade the set when
answers span chunks, keep the web source trustworthy, and make abstention a
first-class outcome.
