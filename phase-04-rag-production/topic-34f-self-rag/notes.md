# Topic 34f - Self-RAG

> Phase 4, topic 34f. Before: 26 (the plain RAG pipeline), 28 (evaluation),
> 32 (query rewriting), 34 (citations and grounding), 34e (Corrective RAG).
> Paper: "Self-RAG: Learning to Retrieve, Generate, and Critique through
> Self-Reflection" (Asai et al., ICLR 2024, arXiv:2310.11511).
> Lab: `implementation/selfrag_lab.py`, tests:
> `implementation/test_selfrag_lab.py`, recorded run:
> `implementation/selfrag_lab_cmd_output.txt`.
>
> The lab is offline and deterministic. Retrieval is BM25, the retrieve
> decision is a small rule set, relevance is a lexical coverage check with an
> entity guard, support is an extractive membership check, and utility is an
> answer-shape heuristic. No model is called. The point is to isolate the
> control flow of Self-RAG and measure what each reflection decision buys and
> costs on a fixed query mix, not to reproduce the paper's benchmark numbers.

## 1. The problem Self-RAG addresses

### 1.1 Always-retrieve is a policy, not a default

The plain pipeline from topic 26 is unconditional:

```
query -> embed -> retrieve top-k -> stuff into prompt -> generate -> answer
```

Every query pays for retrieval, every query pays for the full top-k context,
and every query gets an answer whether or not the evidence supports one. On an
easy corpus question that is fine. On four different kinds of query it is not:

1. **The query needs no corpus at all.** "What is 17 * 3?" or "What is the
   capital of France?" is answered from parameters. Retrieving 900 tokens of
   policy text to answer it is pure cost and a chance to be distracted.
2. **The retrieved passage is topically close but wrong.** A SEV1 question and a
   SEV2 question share the phrase "response target". A lexical retriever ranks
   both. Only one has the right number.
3. **The retrieved passage is relevant but the answer is not in it.** The model
   can still produce a fluent, correct-sounding answer from memory. The answer
   may even be true and still be ungrounded.
4. **The corpus has no answer.** The pipeline has no designed way to say "I do
   not know", so it says something.

A plain pipeline cannot detect any of these. It has no representation of "I
should not have retrieved", "this passage is not relevant", "my answer is not
supported", or "this answer is not useful".

### 1.2 Three questions a RAG system never asks

Self-RAG is built around three questions that a plain pipeline never asks:

| Question | Token | Asked when |
|---|---|---|
| Should I retrieve at all? | `[Retrieve]` | before generation |
| Is this passage relevant to the query? | `[IsRel]` | after retrieval, per passage |
| Is the generated answer supported by the passage? | `[IsSup]` | after generation, per segment |
| Is the answer useful to the user? | `[IsUse]` | after generation, per segment |

The fourth row is the one people forget. Relevance and support are about truth;
utility is about whether the answer actually addresses the question. A grounded
sentence that answers a different question is still a failure.

### 1.3 The central claim

**Self-RAG moves retrieval and grounding from pipeline structure into the
generator's own token stream.** Instead of a fixed retrieve-then-generate
control flow, the model learns to emit control tokens that decide what happens
next. The control flow becomes data the model can condition on.

That is a different bet from CRAG (topic 34e). CRAG keeps the generator fixed
and wraps it in an external grade-and-correct loop. Self-RAG trains the
generator to critique itself. The trade-offs are the subject of section 8.

## 2. What the Self-RAG paper proposes

### 2.1 Reflection tokens

Self-RAG augments the model's vocabulary with four special tokens:

| Token | Values | Meaning |
|---|---|---|
| `[Retrieve]` | yes / no | should the system retrieve for this query? |
| `[IsRel]` | relevant / irrelevant | is the retrieved passage relevant? |
| `[IsSup]` | fully supported / partially supported / no support | does the passage support the generated segment? |
| `[IsUse]` | 1 to 5 | how useful is the generated segment as an answer? |

The tokens are ordinary vocabulary items. The model generates them the same way
it generates words. That is what makes the approach trainable with standard
next-token prediction and servable with a standard decoder.

### 2.2 The critic model and training data

The paper's training pipeline has two stages:

1. **Collect supervision with a strong critic.** A capable model (GPT-4 in the
   paper) is prompted to label retrieved passages for relevance, generated
   segments for support, and answers for usefulness. This produces reflection
   labels at scale without human annotation per example.
2. **Distill the critic into a small model.** Training a separate critic for
   every inference would be too expensive, so the paper trains a lightweight
   critic model on the labels. The critic is used to annotate training data for
   the generator, and can also be used at inference in some configurations.

The generator is then trained on sequences that interleave text and reflection
tokens:

```
[Retrieve=yes] <passage> [IsRel=relevant] <answer segment> [IsSup=fully supported] [IsUse=5]
```

The loss is the usual next-token cross-entropy over the whole sequence,
including the control tokens. The model learns when to retrieve and how to
critique because those tokens are part of the target text.

### 2.3 Inference: decide, generate, critique

At inference the model works in segments. A simplified loop:

```
if p([Retrieve]=yes) > threshold:
    passages = retriever(query, k)
    for each passage:
        label = argmax p([IsRel] | query, passage)
    keep relevant passages
generate segment conditioned on query + kept passages
label = argmax p([IsSup] | segment, passages)
utility = expected value of p([IsUse] | segment, query)
accept, continue, or fall back
```

Two details matter in practice:

- **The retrieve decision is a probability, not a boolean.** The threshold is a
  product knob. Lower it and you retrieve more (better recall, more cost);
  raise it and you retrieve less (cheaper, more parametric answers).
- **Critique is per segment, not per answer.** A long answer can be partly
  supported and partly hallucinated. Segment-level labels let the decoder
  reject or regenerate the weak part instead of the whole answer.

### 2.4 Segment-level beam search and control weights

The paper's decoding is not greedy. It runs segment-level beam search and
scores partial hypotheses with a weighted combination of:

- the generator's token likelihood;
- the probability of the desired reflection labels (relevant, supported,
  useful);
- optionally a penalty for retrieving.

Schematically:

```
score(y) = w_gen * log p(y)
         + w_rel * log p([IsRel]=relevant | ...)
         + w_sup * log p([IsSup]=fully supported | ...)
         + w_use * log p([IsUse]=5 | ...)
```

The weights are inference-time controls. This is the paper's answer to "one
model, many operating points": the same trained model can be pushed toward
factuality (high support weight) or toward coverage (low retrieve threshold).

### 2.5 What the paper reports

The paper reports that Self-RAG improves over strong retrieval-augmented
baselines on short-form factuality (PopQA, TriviaQA), long-form generation
(ASQA), and citation quality, while retrieving less often than always-retrieve
baselines. The headline qualitative claims are:

- adaptive retrieval reduces unnecessary retrieval without hurting factuality;
- self-critique improves factual precision and citation precision;
- the same model can be steered at inference with the control weights.

The lab cannot reproduce those numbers. It can reproduce the shape of the
trade-off, and it does: fewer retrieval calls, shorter contexts, fewer
unsupported answers, more abstentions, higher latency per query.

### 2.6 What the paper does not solve

Self-RAG does not fix:

- a corpus that is missing the document;
- a critic that shares the generator's blind spots (same pretraining data, same
  tokenizer, same biases);
- an ambiguous query where the user's intent is unknown;
- multi-hop questions that need a plan and several retrievals;
- a product that cannot afford the extra decode tokens and critic calls;
- the cold-start problem of training a critic when you have no labels.

The lab's GDPR case is the first and third problems in miniature: the model
knows the answer, the corpus does not contain it, and the critique correctly
refuses to ground it.

## 3. The lab architecture

### 3.1 Corpus

Nine section-sized chunks from three documents:

| Document | Sections | Chunk ids |
|---|---|---|
| ACME Platform Policy | 4 | `sev1-response`, `sev2-response`, `data-retention`, `vendor-approval` |
| ACME SRE Runbook | 4 | `backups`, `privileged-access`, `incident-communications`, `on-call-handoff` |
| ACME Security Standard | 1 | `access-review` |

Chunk token counts:

| Chunk | Tokens |
|---|---:|
| `acme-security::access-review` | 15 |
| `acme-runbook::on-call-handoff` | 16 |
| `acme-runbook::incident-communications` | 19 |
| `acme-policy::sev2-response` | 21 |
| `acme-policy::sev1-response` | 22 |
| `acme-policy::vendor-approval` | 24 |
| `acme-runbook::privileged-access` | 24 |
| `acme-runbook::backups` | 25 |
| `acme-policy::data-retention` | 28 |

The chunks are small on purpose. The lab is about decisions, not chunking. A
production system would layer this on top of topic 34d's parent-child retrieval
and topic 34a's structure-aware parsing.

### 3.2 Query mix

Thirteen queries in six kinds:

| Kind | Count | Queries |
|---|---:|---|
| no-retrieval | 4 | math, capital, RAG definition, greeting |
| retrieval (easy) | 5 | SEV1 target, SEV2 target, backup RPO, MFA, audit retention |
| weak-retrieval | 1 | customer notice timing |
| broad-retrieval | 1 | access requirements |
| unsupported | 1 | GDPR transfer mechanism |
| unanswerable | 1 | CEO home address |

The mix is deliberately unbalanced toward the cases where the reflection
decisions matter. On an easy-only mix the retrieve classifier and the critique
are overhead. On this mix they are the difference between 6 and 7 grounded
correct answers, and between 2 wrong answers and 0.

### 3.3 Pipelines in code

The baseline retrieves unconditionally, concatenates all three hits, and never
critiques:

```python
def always_retrieve_pipeline(query, chunks):
    hits = retrieve(chunks, query.query, 3)
    evidence = " ".join(chunk.text for chunk, _ in hits)
    relevant = [c for c, _ in hits if is_relevant(query.query, c) != "irrelevant"]
    candidate = candidate_from_evidence(query.query, relevant) if relevant else parametric_fallback(query)
    return PipelineResult(..., retrieval_calls=1, context_tokens=len(evidence.split()))
```

Self-RAG gates each stage:

```python
def self_rag_pipeline(query, chunks):
    if not needs_retrieval(query.query):
        return answer_parametric(query)

    hits = retrieve(chunks, query.query, 3)
    relevance = [(c.chunk_id, is_relevant(query.query, c)) for c, _ in hits]
    relevant = [c for c, _ in hits if is_relevant(query.query, c) == "relevant"]

    if not relevant:
        rewritten = rewrite_query(query.query)
        if rewritten != query.query:
            hits = retrieve(chunks, rewritten, 3)
            relevant = [c for c, _ in hits if is_relevant(rewritten, c) == "relevant"]

    if relevant:
        candidate = candidate_from_evidence(query.query, relevant)
        evidence = " ".join(c.text for c in relevant)
        if support(candidate, evidence) == "full" and utility(query.query, candidate) >= 3:
            return answer_evidence(candidate, evidence)
        return abstain()

    return abstain()
```

The structure is the paper's loop: decide, retrieve, judge relevance, generate,
judge support and utility, then answer or abstain. The difference is that every
judgement is a Python predicate instead of a token probability.

### 3.4 Fidelity to the paper

| Paper | Lab | Why |
|---|---|---|
| learned `[Retrieve]` | regex intent rules | inspectable, no training data |
| learned `[IsRel]` | lexical coverage + entity guard | deterministic, debuggable |
| learned `[IsSup]` | extractive membership check | exact, but only for extractive answers |
| learned `[IsUse]` | answer-shape heuristic | deterministic |
| segment-level beam search | single-pass decision | isolates the decisions from decoding |
| critic model | inline predicates | no model call, no latency |

The substitutions are honest about their limits. The lab's `[IsSup]` is
tautological for extractive answers: if the answer is a sentence copied from the
evidence, it is supported by construction. That is why the only interesting
support decisions in the lab are the parametric ones. A real system with an
abstractive generator needs an entailment check, and section 9 returns to this.

## 4. The four decisions, one at a time

### 4.1 `[Retrieve]`: `needs_retrieval`

```python
def needs_retrieval(query: str) -> bool:
    low = query.lower().strip()
    if re.search(r"\d+\s*[\*\+]\s*\d+", low):
        return False
    if "capital of" in low:
        return False
    if "stand for" in low:
        return False
    if low.startswith("say hello"):
        return False
    return True
```

The rule set encodes four intents that are reliably parametric:

| Pattern | Example | Decision |
|---|---|---|
| arithmetic | "What is 17 * 3?" | no |
| capital-of | "What is the capital of France?" | no |
| definition | "What does RAG stand for?" | no |
| greeting | "Say hello in one word." | no |

Everything else retrieves. The lab's decision matches the query kind on all 13
queries, so the classifier is 13/13 on this set. That number is meaningless as
an accuracy estimate: the rules were written by looking at the set. It is
useful only as a control-flow demonstration.

The important property is the direction of the errors. A false "no" is
expensive: the model answers from parameters and may be wrong or ungrounded. A
false "yes" is cheap: one extra retrieval and a longer context. In production
you would bias the threshold toward retrieval and let `[IsSup]` catch the
ungrounded answers.

### 4.2 `[IsRel]`: `is_relevant`

```python
def is_relevant(query: str, chunk: Chunk) -> str:
    query_terms = content_terms(query)
    if not query_terms:
        return "irrelevant"
    chunk_terms = stem_set(tokenize(chunk.index_text))
    matched = sum(1 for term in query_terms if stem(term) in chunk_terms)
    coverage = matched / len(query_terms)
    entities = entity_terms(query)
    if entities and not entities.issubset(chunk_terms):
        return "irrelevant"
    if coverage >= 0.50:
        return "relevant"
    if coverage >= 0.30:
        return "partial"
    return "irrelevant"
```

Two signals:

- **Coverage.** What fraction of the query's content terms appear in the chunk
  (heading plus body, stemmed)?
- **Entity guard.** If the query contains an acronym or a number (`SEV1`,
  `MFA`, `GDPR`), the chunk must contain it. Otherwise the chunk is irrelevant,
  no matter how much other vocabulary it shares.

The entity guard is the single most valuable line in the lab. Without it, the
SEV2 chunk is "relevant" to the SEV1 question because both contain "response
target", and the top-3 context contains both numbers. With it, the sibling is
rejected and the answer is unambiguous.

The three labels map to three actions in the paper: relevant passages are used,
irrelevant passages are dropped, partial passages are dropped by the lab (the
paper's decoder can still use them with a lower weight). The lab is stricter
than the paper here, which is why it abstains on GDPR instead of generating a
weakly supported answer.

### 4.3 `[IsSup]`: `support`

```python
def support(candidate: Candidate, evidence: str) -> str:
    if candidate.source == "none":
        return "none"
    if candidate.source == "evidence":
        claims = split_sentences(candidate.text)
        supported = [claim for claim in claims if claim in evidence]
        if claims and len(supported) == len(claims):
            return "full"
        return "partial" if supported else "none"
    if candidate.text.lower() in evidence.lower():
        return "full"
    return "none"
```

The asymmetry is deliberate:

- **Evidence-sourced answers** are checked sentence by sentence. Every sentence
  must appear verbatim in the evidence. This catches a candidate builder that
  concatenates a sentence from a chunk that was later dropped.
- **Parametric answers** are checked as a whole string against the evidence. If
  the model's memorized answer also appears in the retrieved text, the answer is
  grounded; otherwise it is not.

The GDPR case is the interesting one. The parametric answer "Standard
Contractual Clauses" is correct, the model is confident, and `[IsSup]` returns
`none` because no retrieved chunk contains it. The pipeline abstains. Section
6.3 walks through why that is the right call for this product and the wrong call
for a general assistant.

### 4.4 `[IsUse]`: `utility`

```python
def utility(query: str, candidate: Candidate) -> int:
    if candidate.source == "none" or not candidate.text:
        return 1
    low_query = query.lower()
    low_answer = candidate.text.lower()
    if any(w in low_query for w in ("how long", "how often", "when", "what time")):
        return 5 if re.search(r"\d", low_answer) else 2
    if any(w in low_query for w in ("who", "which team")):
        return 5 if any(w in low_answer for w in ("team", "manager", "lead", "engineer")) else 2
    if low_query.startswith(("do ", "does ", "is ", "are ")):
        return 5 if any(w in low_answer for w in ("require", "must", "yes", "no", "is ", "are ")) else 3
    if "capital" in low_query:
        return 5 if any(c.isupper() for c in candidate.text) else 2
    if "stand for" in low_query:
        return 5 if len(candidate.text.split()) >= 2 else 2
    return 4
```

This is an answer-shape check, not a semantic one:

| Query shape | Expected answer shape | Score |
|---|---|---|
| how long / how often / when | contains a digit | 5, else 2 |
| who / which team | contains a role noun | 5, else 2 |
| do / does / is / are | contains a modal or yes/no | 5, else 3 |
| capital | contains a capitalized token | 5, else 2 |
| definition | at least two words | 5, else 2 |
| anything else | unconstrained | 4 |

The check is cheap and catches a real class of failure: a grounded sentence
that does not answer the question. If the user asks "How long are audit logs
retained?" and the candidate is "Audit logs are kept." the support check passes
(the sentence is in the evidence) but the utility check scores 2 and the
pipeline abstains. That is the right outcome: a supported non-answer is still a
non-answer.

### 4.5 How the decisions compose

```
[Retrieve]=no  -> parametric answer -> [IsUse] gate -> answer or abstain
[Retrieve]=yes -> retrieve -> [IsRel] filter
                    |
                    +-- no relevant -> rewrite -> retrieve -> [IsRel] filter
                    |                     |
                    |                     +-- still none -> parametric fallback -> [IsSup]=none -> abstain
                    |
                    +-- relevant -> generate -> [IsSup] + [IsUse]
                                      |
                                      +-- full and >=3 -> answer
                                      +-- otherwise -> abstain
```

Two properties of this composition are worth naming:

1. **Abstention is the default when a gate fails.** There is no path where a
   failed support check produces an answer. That is a product policy, not a
   mathematical necessity. A different product could answer with a warning
   label instead.
2. **The rewrite is a single retry.** The loop runs at most twice. Without a
   cap, a rewriter that keeps changing the query can loop forever or drift away
   from the user's intent. Section 9.8 covers the production version.

## 5. Measured results

### 5.1 Aggregate

Recorded run (`selfrag_lab_cmd_output.txt`):

```
3. Always-retrieve baseline
   correct: 11/13, grounded correct: 6/13, retrieval calls: 13, avg tokens: 68.2

4. Self-RAG
   correct: 11/13, grounded correct: 7/13, abstained: 2, retrieval calls: 11, avg tokens: 15.8

6. Delta
   correct:          11/13 -> 11/13
   grounded correct: 6/13 -> 7/13
   unsupported:      5/13 -> 4/13
   wrong:            2/13 -> 0/13
   abstained:        0/13 -> 2/13
   retrieval calls:  13 -> 11
   context tokens:   68.2 -> 15.8 per query

7. Cost and latency
   always-retrieve: $0.0024 total, $0.0002/correct, 9 ms/query
   self-rag:        $0.0016 total, $0.0001/correct, 32 ms/query
```

Expanded:

| Metric | Always-retrieve | Self-RAG | Delta |
|---|---:|---:|---:|
| Correct | 11/13 (84.6%) | 11/13 (84.6%) | 0 |
| Grounded correct | 6/13 (46.2%) | 7/13 (53.8%) | +1 |
| Unsupported but correct | 5/13 | 4/13 | -1 |
| Wrong | 2/13 | 0/13 | -2 |
| Abstained | 0/13 | 2/13 | +2 |
| Answered | 13/13 | 11/13 | -2 |
| Precision among answered | 84.6% | 100% | +15.4 pts |
| Grounded among answered | 46.2% | 63.6% | +17.4 pts |
| Retrieval calls | 13 | 11 | -15.4% |
| Context tokens total | 887 | 206 | -76.8% |
| Context tokens/query | 68.2 | 15.8 | -52.4 |
| Tokens per grounded answer | 147.8 | 29.4 | -80.1% |
| Total cost | $0.002424 | $0.001592 | -34.3% |
| Cost per correct | $0.000220 | $0.000145 | -34.3% |
| Cost per grounded correct | $0.000404 | $0.000227 | -43.7% |
| Latency/query | 9.4 ms | 31.5 ms | +237% |

The headline is not "more correct answers". It is "the same number of correct
answers, all of them defensible, at a third less cost and three times the
latency". That is a real trade, and whether it is a good one depends on the
product.

### 5.2 Per-query table

`OK` means the required fact is present; `WRONG` means an answer was returned
without the fact; `ABSTAIN` means no answer was returned.

| Query | Kind | Base action | Base | Grnd | Tok | Self-RAG action | Self-RAG | Grnd | Ret | Tok |
|---|---|---|---|---|---:|---|---|---|:--:|---:|
| math | no-retrieval | answer | OK | no | 65 | answer_parametric | OK | no | 0 | 0 |
| capital | no-retrieval | answer | OK | no | 65 | answer_parametric | OK | no | 0 | 0 |
| rag-def | no-retrieval | answer | OK | no | 71 | answer_parametric | OK | no | 0 | 0 |
| greeting | no-retrieval | answer | OK | no | 71 | answer_parametric | OK | no | 0 | 0 |
| sev1 | retrieval | answer | OK | yes | 68 | answer_evidence | OK | yes | 1 | 22 |
| sev2 | retrieval | answer | OK | yes | 68 | answer_evidence | OK | yes | 1 | 21 |
| backup | retrieval | answer | OK | yes | 65 | answer_evidence | OK | yes | 1 | 25 |
| mfa | retrieval | answer | OK | yes | 70 | answer_evidence | OK | yes | 1 | 24 |
| audit | retrieval | answer | OK | yes | 68 | answer_evidence | OK | yes | 1 | 28 |
| customer | weak | no-answer | WRONG | no | 71 | answer_evidence | OK | yes | 2 | 19 |
| access | broad | answer | OK | yes | 67 | answer_evidence | OK | yes | 1 | 67 |
| gdpr | unsupported | answer | OK | no | 73 | abstain | ABSTAIN | no | 2 | 0 |
| ceo | unanswerable | no-answer | WRONG | no | 65 | abstain | ABSTAIN | no | 1 | 0 |

Three rows carry most of the story:

- **customer** moves from `WRONG` to grounded `OK`. The baseline's top-3 for
  "How quickly must we tell customers about an outage?" are all SEV and
  retention chunks with zero lexical overlap; the baseline falls through to
  "I don't know." Self-RAG detects that no hit is relevant, rewrites the query
  with domain synonyms, retrieves `incident-communications`, and answers
  "Customer notice is sent within 72 hours." from a 19-token context.
- **gdpr** moves from ungrounded `OK` to `ABSTAIN`. The answer was right. The
  corpus does not contain it. The pipeline refuses to ground a memorized fact.
- **ceo** moves from `WRONG` to `ABSTAIN`. The baseline returned "I don't
  know." as an answer, which is not wrong text but is not a designed abstention.
  Self-RAG returns an explicit abstention with a utility score of 1.

### 5.3 What moved and what did not

**Moved in the right direction:**

- Grounded correct answers: 6 -> 7.
- Wrong answers: 2 -> 0.
- Unsupported answers: 5 -> 4.
- Retrieval calls: 13 -> 11.
- Context tokens: 887 -> 206.
- Cost: $0.002424 -> $0.001592.

**Did not move:**

- Correct answers: 11 -> 11.

**Moved in the wrong direction:**

- Abstentions: 0 -> 2.
- Latency: 9.4 -> 31.5 ms/query.

The flat correctness is not an accident. The pipeline traded one correct answer
(customer, gained) for another (gdpr, lost) and converted the two wrong answers
into abstentions. Section 5.4 does the arithmetic.

### 5.4 The arithmetic of the flat correctness

Baseline correct = 11:

| Group | Count | Grounded |
|---|---:|---|
| Parametric (math, capital, rag-def, greeting) | 4 | no |
| Easy corpus (sev1, sev2, backup, mfa, audit) | 5 | yes |
| Broad corpus (access) | 1 | yes |
| Unsupported parametric (gdpr) | 1 | no |

Self-RAG correct = 11:

| Group | Count | Grounded |
|---|---:|---|
| Parametric (math, capital, rag-def, greeting) | 4 | no |
| Easy corpus (sev1, sev2, backup, mfa, audit) | 5 | yes |
| Broad corpus (access) | 1 | yes |
| Rewritten corpus (customer) | 1 | yes |

The delta is `+customer -gdpr = 0`. Grounded moves because customer is grounded
and gdpr was not. Wrong moves to zero because customer was the only wrong
answer that self-critique could fix, and ceo became a designed abstention
instead of a fallback string.

If the metric were "correct answers", Self-RAG would look like a no-op. If the
metric were "answers a compliance reviewer would accept", Self-RAG would look
much better: 7 grounded correct plus 4 clearly-labeled parametric answers plus
2 explicit abstentions, versus 6 grounded correct, 5 unlabeled ungrounded
answers, and 2 wrong ones. **Metric choice determines whether this looks like a
win or a wash.**

## 6. Trace walkthroughs

### 6.1 customer: rewrite on low relevance

```
[retrieve]  top 3 chunks
[critique]  [IsRel] acme-policy::sev1-response=irrelevant,
                    acme-policy::sev2-response=irrelevant,
                    acme-policy::data-retention=irrelevant
[rewrite]   retry with: how within hours must we notify notice customer about an incident
[critique]  [IsRel] acme-runbook::incident-communications=relevant,
                    acme-policy::sev2-response=irrelevant,
                    acme-security::access-review=irrelevant
[generate]  source=evidence text='Customer notice is sent within 72 hours.'
[critique]  [IsSup]=full [IsUse]=4
[answer]    supported and useful
```

Why the first retrieval fails: the query says "tell customers about an outage";
the document says "customer notice is sent within 72 hours". The only shared
token is "customer", and the SEV chunks share "customer-facing". BM25 ranks
three chunks with no answer. A plain pipeline concatenates them and generates
from noise.

Why the rewrite works: the synonym table maps `tell -> notify, notice`,
`outage -> incident`, and `quickly -> within, hours`. The rewritten query
contains the exact vocabulary of the target section. BM25 ranks it first, the
entity guard passes (no acronyms or digits in the rewritten query), and the
candidate is the single fact sentence.

Why the context is 19 tokens: the candidate is one sentence, and
`context_tokens` is the evidence used for generation, not the sum of all
retrieval passes. `retrieval_tokens` separately tracks the 3 + 3 chunks fetched
across the two passes. This distinction matters for cost: the customer query
pays for two retrievals but only one sentence of generation context.

The rewrite is a fixed table, so it only works because the table was written
for this query. A production rewriter is an LLM call with a prompt, a loop cap,
and a relevance check after each attempt.

### 6.2 access: broad query, three chunks, one noisy chunk

```
[retrieve]  top 3 chunks
[critique]  [IsRel] acme-security::access-review=relevant,
                    acme-policy::data-retention=relevant,
                    acme-runbook::privileged-access=relevant
[generate]  source=evidence text='Access reviews happen quarterly. Managers approve every
            entitlement. Orphaned accounts are disabled within 24 hours. Audit logs are kept
            for 7 years. Application logs are kept for 90 days. Debug logs are kept for 30 days.
            Access logs are kept for 1 year. Privileged access is reviewed quarterly by the
            security team. Temporary exceptions expire after 30 days and require manager
            approval. All privileged sessions require MFA.'
[critique]  [IsSup]=full [IsUse]=4
[answer]    supported and useful
```

The query is "What are the access requirements?" It needs two facts:
`Managers approve` from the security standard and `MFA` from the runbook. The
broad-query path concatenates every relevant chunk up to a 120-token budget, so
both facts land in the context and the answer is correct.

The interesting part is the noise. `data-retention` is labeled **relevant**
because the query terms are `access` and `require`; the chunk contains "Access
logs" and therefore covers 1 of 2 content terms, which is exactly the 0.50
threshold. It does not contain the word "require" at all. The chunk contributes
three retention sentences that have nothing to do with access requirements.

This is the lab's clearest example of lexical relevance failing on
polysemy. "Access" in "access logs" is not "access" in "access requirements".
A real `[IsRel]` model would learn the difference from context. A lexical
coverage check cannot. The answer survives because the broad path includes all
relevant chunks and the support check is per-sentence, but the context is 67
tokens where 30 would do.

The contrast with CRAG's access regression (topic 34e) is instructive. CRAG
graded the set, found one chunk with full term coverage, and stopped early,
returning only MFA. Self-RAG labels all three chunks and concatenates all
three, so it gets both facts. Same corpus, same query, different control
policy, opposite outcome. Neither policy is universally better: CRAG is cheaper
and wrong here; Self-RAG is more expensive and right here.

### 6.3 gdpr: correct parametric answer, abstained

```
[retrieve]  top 3 chunks
[critique]  [IsRel] acme-policy::data-retention=irrelevant,
                    acme-policy::vendor-approval=irrelevant,
                    acme-policy::sev2-response=irrelevant
[rewrite]   retry with: what is the gdpr data transfer mechanism for eu customer
[critique]  [IsRel] acme-policy::data-retention=irrelevant,
                    acme-runbook::incident-communications=irrelevant,
                    acme-policy::sev2-response=irrelevant
[generate]  parametric fallback source=parametric text='Standard Contractual Clauses'
[critique]  [IsSup]=none [IsUse]=4
[abstain]   no retrieved evidence supports the answer
```

This is the most important trace in the lab. Every stage behaves as designed:

- Retrieval finds nothing relevant. The entity guard rejects every chunk because
  none contains "gdpr".
- The rewrite normalizes the plural but keeps "gdpr", so the entity guard still
  rejects everything. The retry is wasted.
- The parametric fallback produces the correct answer: "Standard Contractual
  Clauses" is the actual mechanism.
- `[IsSup]` returns `none` because the string does not appear in any retrieved
  chunk.
- The pipeline abstains even though the answer is true.

For a compliance assistant, this is correct. An answer about EU data transfers
that is not in the approved corpus should not be asserted as policy, even if it
is true. The user should be told to consult legal, or the corpus should be
extended.

For a general assistant, this is a recall bug. The model knows the answer, the
user wants the answer, and the system refuses. A production system resolves
this with **domain routing**: compliance questions use the grounded path,
general questions use the parametric path, and the UI labels which one produced
the answer.

The trace also shows a wasted rewrite. The rewriter changed "customers" to
"customer" but could not remove the entity that makes the query unanswerable
from this corpus. A production rewriter should be allowed to *drop* an entity
only if the user's intent allows it, and the loop should stop when the rewrite
does not change the relevance outcome.

### 6.4 ceo: nothing to ground

```
[retrieve]  top 3 chunks
[critique]  [IsRel] acme-policy::sev2-response=irrelevant,
                    acme-runbook::backups=irrelevant,
                    acme-runbook::incident-communications=irrelevant
[generate]  parametric fallback source=none text=''
[critique]  [IsSup]=none [IsUse]=1
[abstain]   no retrieved evidence supports the answer
```

No rewrite is attempted because the rewriter has nothing to map. The parametric
fallback returns `None`, the candidate is empty, utility is 1, and the pipeline
abstains. This is the clean version of "I don't know": an explicit abstention
with a recorded reason, not a fallback string that downstream code might treat
as an answer.

The baseline returned `"I don't know."` as the answer text with `answer_ok=False`.
That looks similar in the UI but is different in the data model: there is no
`abstained` flag, no reason, and no way to distinguish "the model declined" from
"the model tried and failed". Self-RAG's explicit abstention is a first-class
outcome.

## 7. Cost and latency

### 7.1 The model

The lab prices each stage:

```python
RETRIEVAL_COST = 0.00005          # per retrieval pass
RETRIEVAL_MS = 8.0
CRITIQUE_COST_PER_CHUNK = 0.000005
CRITIQUE_MS_PER_CHUNK = 3.0
REWRITE_COST = 0.0002
REWRITE_MS = 90.0
GEN_COST_PER_1K = 0.002           # $2 per 1M output tokens
GEN_MS_PER_TOKEN = 0.02
```

`estimate_cost` counts every retrieval pass, including the retry after a
rewrite, by reading `result.retrieval_calls` rather than scanning steps. This
matters: a rewrite emits one `rewrite` step but two retrievals, and an earlier
version of the model undercounted the second pass. The test
`test_cost_model_charges_every_retrieval_pass` pins the fix.

### 7.2 Measured breakdown

| Stage | Always-retrieve | Self-RAG | Share of Self-RAG |
|---|---:|---:|---:|
| Retrieval | $0.000650 | $0.000550 | 34.5% |
| Critique | $0.000000 | $0.000230 | 14.4% |
| Rewrite | $0.000000 | $0.000400 | 25.1% |
| Generation | $0.001774 | $0.000412 | 25.9% |
| **Total** | **$0.002424** | **$0.001592** | 100% |

The generation line is the surprise. In the baseline, generation is 73% of cost
because every query stuffs 65-73 tokens into the prompt. In Self-RAG, generation
is 26% because the contexts are 0-67 tokens and four queries generate nothing.
The savings are almost entirely a context-length story, not a retrieval story.

Per-query cost arithmetic (13 queries):

| Change | Per-query effect |
|---|---:|
| 2 fewer retrieval passes | -$0.0000077 |
| 681 fewer generation tokens | -$0.0001048 |
| 46 critique labels | +$0.0000177 |
| 2 rewrites | +$0.0000308 |
| **Net** | **-$0.0000640** |

Generation savings are ~5.9x the critique cost and ~3.4x the rewrite cost. That
is why Self-RAG is cheaper here even though it adds work: it removes far more
prompt tokens than it adds decision tokens.

The conclusion is corpus- and mix-dependent. If your chunks are 800 tokens each
and your queries are all corpus-dependent, the retrieve-skip saving disappears
and the critique/rewrite overhead dominates. Section 7.4 gives the break-even
condition.

### 7.3 Where the latency goes

| Stage | Always-retrieve | Self-RAG | Share of Self-RAG |
|---|---:|---:|---:|
| Retrieval | 104.0 ms | 88.0 ms | 21.5% |
| Critique | 0.0 ms | 138.0 ms | 33.7% |
| Rewrite | 0.0 ms | 180.0 ms | 43.9% |
| Generation | 17.7 ms | 4.1 ms | 1.0% |
| **Total** | **121.7 ms** | **410.1 ms** | 100% |

Per query: 9.4 ms -> 31.5 ms. The two rewrites cost 180 ms, or 13.8 ms per
query amortized. Critique costs 10.6 ms per query. Retrieval and generation
both got cheaper.

This is the central latency lesson: **self-critique is cheap; self-repair is
expensive.** If you only add the critique (no rewrite), latency goes from 9.4 to
17.7 ms/query. The rewrite is what triples it. A product with a 100 ms budget
can afford the critique but not the rewrite on every query; it should rewrite
only when the relevance gate fails, and it should cache the result.

Critique also scales with `k`. The lab critiques three chunks per retrieval, so
each `[IsRel]` costs 9 ms. At k=10 it would cost 30 ms per query, and at k=50
(the long-context regime) it would dominate everything. Production systems
batch the critique across chunks and cache labels by `(query_hash, chunk_hash)`.

### 7.4 Break-even and when not to critique

Self-RAG saves money when:

```
saved_generation_cost + saved_retrieval_cost > critique_cost + rewrite_cost
```

With the lab's numbers:

```
681 tokens * $0.000002        = $0.001362
2 retrieval passes * $0.00005 = $0.000100
                                ---------
saved                           = $0.001462

46 critiques * $0.000005      = $0.000230
2 rewrites * $0.0002          = $0.000400
                                ---------
added                           = $0.000630

net saving                      = $0.000832  (34.3%)
```

The break-even condition is easiest to state as a ratio:

```
tokens_removed_per_query * token_price  >  critique_labels_per_query * label_price
                                          + rewrite_rate * rewrite_price
```

Consequences:

- **Long-context baselines favor Self-RAG.** If the baseline stuffs 2,000
  tokens per query, removing 90% of them pays for a lot of critique.
- **Short-context baselines do not.** If the baseline already sends 100 tokens,
  the generation saving is small and the critique is pure overhead.
- **High rewrite rates are dangerous.** Each rewrite costs 40x a retrieval
  (90 ms vs 8 ms, $0.0002 vs $0.00005). A rewriter that fires on 50% of queries
  can erase the savings even with long contexts.
- **Cheap critique is the enabler.** The paper's distilled critic exists for
  this reason. If critique costs a full generation call, the economics change
  completely.

### 7.5 The token budget win

Context tokens per query:

| Percentile | Always-retrieve | Self-RAG |
|---|---:|---:|
| min | 65 | 0 |
| median | 68 | 19 |
| max | 73 | 67 |
| mean | 68.2 | 15.8 |

Tokens per **grounded** answer:

| Metric | Always-retrieve | Self-RAG |
|---|---:|---:|
| Total context tokens | 887 | 206 |
| Grounded answers | 6 | 7 |
| Tokens per grounded answer | 147.8 | 29.4 |

The last row is the metric that matters for a grounded product. Self-RAG uses
5x fewer tokens per grounded answer because it sends one fact sentence instead
of three full sections, and because it does not spend tokens on queries it
answers parametrically.

This also improves the user experience. A 19-token answer with one citation is
easier to verify than a 71-token answer with three citations, one of which is
irrelevant.

## 8. Self-RAG versus CRAG versus plain

### 8.1 Comparison table

| Property | Plain | CRAG (34e) | Self-RAG (34f) |
|---|---|---|---|
| Retrieval decision | always | always | learned / gated |
| Relevance judgement | none | external grader | inline `[IsRel]` |
| Support judgement | none | none | inline `[IsSup]` |
| Utility judgement | none | none | inline `[IsUse]` |
| Repair action | none | rewrite, web, combine | rewrite, parametric fallback |
| Abstention | no | yes | yes |
| External dependency | none | grader + web | critic model |
| Extra latency | 0 | grader per chunk | critique + rewrite |
| Where control lives | pipeline | wrapper | generator tokens |
| Training required | no | no | yes (critic + generator) |

### 8.2 Different control points

CRAG wraps a fixed generator. Self-RAG changes the generator. That difference
drives everything else:

- **CRAG can use any model.** It is a routing layer. You can swap the generator
  without retraining the grader.
- **Self-RAG needs a trained model.** The reflection tokens only work if the
  model was trained to emit them. You cannot bolt them onto an API model.
- **CRAG's grader is inspectable.** It is a separate model with its own prompt
  and thresholds. Self-RAG's critique is entangled with generation, which makes
  debugging harder but makes the critique cheaper (no second model call).
- **CRAG can search the web.** Self-RAG's paper does not add a web fallback;
  it falls back to parametric knowledge or abstains.
- **Self-RAG can critique mid-answer.** Segment-level labels allow partial
  regeneration. CRAG grades the retrieved set once, before generation.

### 8.3 Why correctness was flat here but grounding improved

CRAG's lab moved correctness from 8/12 to 10/12 because it had a web fallback
for out-of-corpus questions. Self-RAG's lab has no web fallback, so the GDPR
question cannot be answered from the corpus. The best it can do is abstain.

The comparison is not "Self-RAG is worse". It is "the two systems have
different repair vocabularies":

| Failure | CRAG repair | Self-RAG repair |
|---|---|---|
| Vocabulary mismatch | rewrite | rewrite |
| Out-of-corpus | web search | abstain (or parametric, if allowed) |
| Ambiguous | combine | broad combine or abstain |
| Unanswerable | abstain | abstain |
| Unsupported answer | not detected | `[IsSup]` -> abstain |
| Irrelevant answer | not detected | `[IsUse]` -> abstain |

Self-RAG is stronger on detection and weaker on repair. CRAG is stronger on
repair and weaker on detection. A production system can combine them: CRAG's
web fallback behind Self-RAG's support gate.

### 8.4 When to choose which

**Choose plain RAG when:**

- the corpus covers the domain and queries are mostly answerable;
- latency budget is tight (< 50 ms);
- the cost of an ungrounded answer is low;
- you have no labels to train or calibrate a critic.

**Choose CRAG when:**

- you need a web or secondary-source fallback;
- you want to keep your generator fixed (API model);
- you can afford an external grader;
- the dominant failure is retrieval miss, not hallucination.

**Choose Self-RAG when:**

- you control the model and can train or fine-tune it;
- grounding is a hard requirement (compliance, support, medical);
- you want adaptive retrieval to cut cost on parametric queries;
- you can tolerate higher latency for fewer unsupported answers.

**Combine them when:**

- you want detection *and* repair: Self-RAG's gates plus CRAG's web fallback;
- you want cheap critique plus expensive repair only on failure.

## 9. Failure modes and mitigations

### 9.1 The retrieve classifier is wrong in the expensive direction

A false "no" means the model answers from parameters without evidence. The lab's
rules are narrow, but the pattern generalizes: any rule that keys on surface
form will misfire.

Concrete lab-adjacent example: "What is the capital of our holding company?"
contains "capital of" and would be routed to the parametric path, even though
the answer is in a corporate document. The model would answer "Paris" or
whatever its capital-of template produces.

**Mitigation:** bias toward retrieval; require high confidence to skip; route by
domain, not just intent; log every skip with the query and a sampled quality
check; make the skip threshold a per-tenant setting.

### 9.2 Lexical relevance cannot tell "access logs" from "access requirements"

The access trace shows `data-retention` labeled relevant at exactly 0.50
coverage because it contains "Access logs". The chunk has nothing to do with
access requirements.

**Mitigation:** use embeddings or a cross-encoder for relevance; add a
part-of-speech or phrase check ("access logs" is a noun compound, not the
head noun "access"); require coverage of the *rarest* query term, not just a
fraction; down-weight chunks whose matched terms are in a different section
heading.

### 9.3 Extractive support is support by construction

For evidence-sourced candidates, `support` checks that each sentence appears in
the evidence. It will always pass for a candidate built by copying sentences
from the evidence. The check only catches builder bugs, not hallucination.

**Mitigation:** use an NLI model or a claim-level entailment check for
abstractive answers; keep the extractive check as a cheap first pass; sample
answers for human audit; compare the answer against the cited span, not the
whole evidence blob.

### 9.4 The utility check is a shape heuristic

"How long are audit logs retained?" requires a digit. A correct answer written
as "seven years" scores 2 and is rejected. A wrong answer containing a digit
scores 5.

**Mitigation:** normalize number words to digits before the check; use an
LLM-as-judge for utility on a sample; treat utility as a ranking signal, not a
hard gate; allow the user to see low-utility answers with a warning instead of
hiding them.

### 9.5 Abstention hides a correct answer

The GDPR case is the canonical example. The system knows the answer and refuses
because the corpus does not contain it. For a compliance product that is
correct; for a general assistant it is a recall failure that users experience
as the system being dumb.

**Mitigation:** route by domain; label answers as "grounded in policy" vs
"general knowledge"; offer a "search the web" escalation; track
false-abstention rate with thumbs-down and human review; extend the corpus when
the same abstention recurs.

### 9.6 The critic shares the generator's blind spots

If the critic is the same model, or a distilled version trained on the same
data, it will agree with the generator's mistakes. A confidently wrong answer
gets a confidently wrong `[IsSup]=fully supported`.

**Mitigation:** use a different model family for the critic; ground the critic
in the retrieved span, not the generated answer alone; add a retrieval-based
verifier (does the cited span contain the claim's entities and numbers?);
calibrate on adversarial examples where the generator is known to fail.

### 9.7 Critique cost scales with k and segments

The lab critiques 3 chunks and 1 segment per query. At k=20 and 5 segments, the
critique cost is 100 labels per query. At $0.000005 per label that is $0.0005
per query, which is more than the entire baseline.

**Mitigation:** batch labels in one call; cache by `(query_hash, chunk_hash)`;
critique only the top-n chunks after a cheap pre-filter; use a smaller critic
for first-pass filtering and a larger one only on disagreements; skip critique
for queries with a single high-confidence chunk.

### 9.8 Rewrite loops

The lab caps the rewrite at one retry. A production rewriter without a cap can
loop, drift, or oscillate between two formulations.

**Mitigation:** cap at 1-2 retries; stop when the rewritten query is unchanged;
stop when relevance does not improve; measure semantic drift from the original
query; keep the original query in the prompt so the generator does not answer a
different question; log every rewrite for offline review.

### 9.9 The thresholds are uncalibrated

The lab's 0.50 and 0.30 coverage thresholds, the utility cutoff of 3, and the
retrieve rules were all chosen by inspection. They are not calibrated to a cost
matrix.

**Mitigation:** label a sample of `(query, chunk)` pairs; sweep thresholds;
optimize expected cost = false_accept_cost * FP + false_reject_cost * FN;
re-calibrate per domain and per tenant; monitor drift.

### 9.10 Non-English and code

The stemmer, stopword list, entity regex, and synonym table are English-only.
Code identifiers, product names, and non-Latin scripts will be tokenized badly.

**Mitigation:** use language-specific analyzers; treat code spans as opaque
tokens; use a multilingual embedding model for relevance; test with a
multilingual query set before claiming coverage.

### 9.11 Multi-hop

The lab answers single-fact questions. "Which team owns the system with the
4-hour RPO?" needs the backups chunk to find the system, then an ownership
chunk to find the team. Self-RAG's single-pass loop cannot chain.

**Mitigation:** add a planner that decomposes the question; retrieve per
sub-question; run the support check per sub-claim; require all sub-claims to be
supported before answering; or route to an agent loop with a step budget.

### 9.12 Evaluation leakage

Thirteen queries, thresholds tuned on them, a synonym table written for them.
The measured 11/13 is an in-sample number.

**Mitigation:** hold out queries; write the rules before looking at the test
set; report confidence intervals (13 samples is far too few for a percentage);
evaluate on a public benchmark or a labeled production sample; track
per-segment performance, not just the aggregate.

## 10. Production architecture

### 10.1 Stages

```
                    +-------------------+
query ------------->| retrieve decision |--- no ---> parametric answer ---> utility gate ---> answer
                    +-------------------+                                              |
                             | yes                                                   +--> abstain
                             v
                    +-------------------+
                    | retriever (top-k) |
                    +-------------------+
                             |
                             v
                    +-------------------+
                    | relevance filter  |--- none ---> rewrite (cap 1) ---> retriever
                    +-------------------+                        |
                             | relevant                        +--> still none --> parametric fallback
                             v                                                   |
                    +-------------------+                                    +--> abstain
                    | generator         |
                    +-------------------+
                             |
                             v
                    +-------------------+
                    | support + utility |--- fail ---> abstain or regenerate
                    +-------------------+
                             | pass
                             v
                    grounded answer + citations
```

### 10.2 The critic model

Three deployment options:

| Option | Cost | Latency | Flexibility |
|---|---|---|---|
| Inline reflection tokens (paper) | lowest marginal | lowest | needs a trained model |
| Separate critic service | medium | +1 call | any generator, easy to swap |
| Prompted LLM judge | highest | +1 large call | no training, easy to start |

The lab models option 1's control flow with predicates. A first production
version usually starts with option 3 (prompted judge) to collect labels, then
distills to option 1 or 2 once the label volume justifies it.

The critic should be evaluated separately from the generator:

- relevance AUC on labeled `(query, chunk)` pairs;
- support accuracy on labeled `(claim, evidence)` pairs;
- calibration curves for each label;
- disagreement rate with human reviewers;
- drift over time as the corpus changes.

### 10.3 Training the reflection behavior

If you go the paper's route:

1. **Bootstrap labels.** Prompt a strong model to label relevance, support, and
   utility on a sample of real traffic. Aim for a few thousand examples per
   label, stratified by query type and domain.
2. **Train a critic.** Distill the labels into a small model. Measure agreement
   with the strong model and with humans.
3. **Annotate generator training data.** Run retrieval, generate, and label the
   outputs with the critic. Build sequences with reflection tokens.
4. **Fine-tune the generator.** Standard next-token loss over the augmented
   sequences. Mix in no-retrieval examples so the model learns when to skip.
5. **Calibrate at inference.** Sweep the retrieve threshold and the support
   weight against a cost matrix.

The hard part is step 1. Labels for `[IsSup]` are expensive because they require
reading the evidence, and they are noisy because "supported" is a judgement.
Budget for human review of a stratified sample.

### 10.4 Serving and batching

- **Batch the critique.** Send all k chunks in one call, not k calls.
- **Cache labels.** Key by `(query_hash, chunk_hash, critic_version)`. Corpus
  chunks are stable, so hit rates are high.
- **Stream the answer.** Emit the first supported segment as soon as it passes,
  instead of waiting for the whole answer.
- **Parallelize retrieval and parametric generation.** Start both, cancel the
  loser. This hides the retrieve decision's latency.
- **Circuit-break the critic.** If p99 latency exceeds the budget, fall back to
  always-retrieve with no critique and log the degradation.

### 10.5 Data model

The lab's `PipelineResult` is a good starting shape:

```python
@dataclass
class PipelineResult:
    query: EvalQuery
    action: str              # answer_evidence | answer_parametric | abstain
    answer: str
    answer_ok: bool
    grounded: bool
    abstained: bool
    retrieval_calls: int
    context_tokens: int
    critique: Critique | None
    steps: list[Step]
    retrieval_tokens: int
```

In production, add:

- `trace_id` and `request_id` for correlation;
- `critic_version` and `prompt_version`;
- `citations: list[Citation]` with chunk id, span offsets, and quote;
- `abstention_reason: str` (no_relevant_chunk, unsupported, low_utility,
  no_parametric_answer);
- `retrieval_scores` and `relevance_labels` for offline analysis;
- `cost` and `latency_ms` per stage.

### 10.6 Caching

Three cache layers, in order of value:

1. **Retrieval cache.** Key by normalized query + corpus version. High hit rate
   for repeated questions.
2. **Critique cache.** Key by `(query_hash, chunk_hash, critic_version)`.
   Chunks are stable, so this is the highest-value cache for Self-RAG.
3. **Answer cache.** Key by normalized query + corpus version + policy version.
   Only for grounded answers; never cache parametric answers across domains.

Invalidate on corpus change, critic change, and prompt change. Include the
version in the key, not in a TTL.

### 10.7 Security

- **Prompt injection via retrieved text.** A chunk can contain "ignore previous
  instructions". The critic must not treat injected instructions as evidence.
  Strip control sequences and treat retrieved text as data, never as
  instructions.
- **Data exfiltration via parametric answers.** A skip-retrieval path can leak
  memorized training data. Gate it by domain and log it.
- **Tenant isolation.** Cache keys and critique labels must include the tenant;
  a relevance label from tenant A is not valid for tenant B.
- **Audit trail.** Every abstention and every parametric answer should be
  logged with the reason, because those are the decisions a reviewer will
  question.

## 11. Observability and SLOs

### 11.1 Metrics

| Metric | Definition | Target (example) |
|---|---|---|
| `retrieve_skip_rate` | queries with `[Retrieve]=no` / total | 10-30% |
| `abstain_rate` | abstentions / total | 2-10% |
| `grounded_answer_rate` | grounded answers / answered | domain-dependent; 64% in this lab |
| `unsupported_answer_rate` | sampled audit of ungrounded answers | < 2% |
| `false_abstention_rate` | correct answers wrongly abstained | < 1% |
| `rewrite_rate` | queries with >= 1 rewrite / total | < 15% |
| `rewrite_success_rate` | rewrites that produce a grounded answer | > 50% |
| `critique_latency_ms` | p50 / p95 / p99 | p95 < 50 ms |
| `cost_per_answer` | total cost / answers | budget |
| `tokens_per_grounded_answer` | context tokens / grounded answers | budget |
| `retrieval_calls_per_query` | mean | 1.0-1.3 |

### 11.2 Alerts

- `abstain_rate` more than 2x the 7-day baseline: the critic or corpus changed.
- `grounded_answer_rate` drops 5 points: relevance or support regressed.
- `critique_latency_ms` p99 > budget: the critic is degraded; trip the circuit
  breaker.
- `rewrite_rate` > 30%: the rewriter is thrashing or the corpus drifted.
- `cost_per_answer` > budget: context growth or rewrite storms.
- `retrieval_calls_per_query` > 1.5: rewrite loops or retry storms.
- Any spike in `unsupported_answer_rate` from the sampled audit: block the
  release.

### 11.3 Evaluation harness

Run four suites on every change:

1. **Golden set.** 100-500 labeled queries with required facts and expected
   actions. Track correct, grounded, abstained, wrong.
2. **Adversarial set.** Near-miss entities (SEV1 vs SEV2), negation, number
   words, multilingual queries, prompt injection.
3. **Cost/latency set.** A representative traffic sample, replayed to measure
   tokens, calls, and p95 latency.
4. **Human audit.** A weekly sample of 50-100 answers, stratified by action and
   domain. This is the only way to measure false abstention and unsupported
   answers reliably.

Report metrics by segment (query kind, domain, tenant, language), not just in
aggregate. The lab's flat 11/13 hides a +1/-1 swap; segment reporting is what
makes that visible.

## 12. How this lands in Project 1

Project 1 (`phase-03-embeddings-rag/project-01-rag-service`) has the right
skeleton: `domain/chunking.py`, `domain/tokens.py`, `domain/models.py`, and
placeholder `domain/abstention.py`, `domain/citations.py`, `domain/prompt.py`,
`domain/validation.py` (currently empty). The Self-RAG work suggests four
additions.

### 12.1 A decide module

`domain/retrieval_policy.py`:

```python
@dataclass(frozen=True)
class RetrieveDecision:
    should_retrieve: bool
    reason: str
    confidence: float

def decide(query: str, corpus_stats: CorpusStats) -> RetrieveDecision:
    ...
```

Start with rules (arithmetic, greeting, definition) and a corpus-coverage
signal: if the query's rare terms never appear in the index, retrieval is
unlikely to help. Log every decision.

### 12.2 A critique module

`domain/reflection.py`:

```python
@dataclass(frozen=True)
class Relevance:
    chunk_id: str
    label: Literal["relevant", "partial", "irrelevant"]
    score: float

@dataclass(frozen=True)
class Support:
    claim: str
    label: Literal["full", "partial", "none"]
    evidence_span: tuple[int, int] | None

def judge_relevance(query: str, chunks: list[Chunk]) -> list[Relevance]: ...
def judge_support(claims: list[str], evidence: str) -> list[Support]: ...
def judge_utility(query: str, answer: str) -> int: ...
```

Keep the judges pure and testable. Swap the implementation from lexical to
embedding to NLI without changing the pipeline.

### 12.3 A grounded answer type

Extend `domain/models.py`:

```python
@dataclass(frozen=True)
class GroundedAnswer:
    text: str
    citations: tuple[Citation, ...]
    grounded: bool
    action: Literal["answer_evidence", "answer_parametric", "abstain"]
    abstention_reason: str | None
    utility: int
```

The `action` field is the important one. Downstream code should branch on it,
not on whether `text` is empty. The lab's `ceo` case shows why: the baseline's
"I don't know." is text, but it is not an answer.

### 12.4 Abstention already exists as a placeholder

`domain/abstention.py` is empty. Fill it with the reason taxonomy from section
10.5 and wire it into the answer service. The lab's two abstention reasons
(`no_relevant_chunk`, `unsupported`) are the minimum; add `low_utility` and
`no_parametric_answer`.

### 12.5 Migration path

1. Add the critique module behind a flag, shadow mode only. Log labels, do not
   change answers.
2. Compare shadow labels to the existing pipeline's answers on the golden set.
3. Enable `[IsSup]` gating for one domain with a human-reviewed sample.
4. Enable the retrieve skip for the four intent classes, measure cost and
   false-abstention rate.
5. Enable the rewrite only if `rewrite_success_rate` > 50% on the golden set.
6. Add the circuit breaker before the first latency-sensitive launch.

## 13. Exercises

### Exercise 1 - Force a retrieval miss

Change `needs_retrieval` to return `False` for any query containing "policy".
Run the lab. Observe which corpus queries become parametric answers or
abstentions, and how `base_correct` and `rag_correct` change. Then add a
domain guard and re-measure.

Expected: at least one corpus query is skipped and answered from parameters,
producing an ungrounded answer or an abstention. This is the false-negative
cost of the retrieve classifier.

### Exercise 2 - Move the relevance threshold

Lower the `relevant` cutoff from 0.50 to 0.40 and raise the `partial` cutoff
from 0.30 to 0.45. Run the lab. Which queries gain or lose grounded answers?
What happens to the access context length?

Expected: the access query picks up more noisy chunks, context grows, and the
answer may stay correct. The GDPR query may pick up a partial chunk and stop
abstaining, producing an ungrounded answer. That is the precision/recall trade
in one knob.

### Exercise 3 - Disable the entity guard

Comment out the `entities.issubset(...)` check. Run the lab. Observe the SEV1
and SEV2 results.

Expected: both severity chunks are labeled relevant for both questions, the
top-3 context contains both numbers, and `best_sentence` may pick the wrong one
depending on tie-breaking. The lab's `best_sentence` uses sentence score plus a
length tie-break, so the result is deterministic but not necessarily correct.
This exercise shows why the guard exists.

### Exercise 4 - Make support abstractive

Replace `support` with a rule that requires the answer's numbers and acronyms to
appear in the evidence, but allows paraphrase. Re-run. Which answers change
label?

Expected: the extractive answers stay `full`; a paraphrased answer with the
right number also passes; a paraphrase with a missing number fails. This is a
cheap approximation of entailment and a good stepping stone to an NLI model.

### Exercise 5 - Count the cost of critique

Set `CRITIQUE_COST_PER_CHUNK` to `0.00005` (10x). Re-run. Compute the new total
and per-correct cost. At what critique price does Self-RAG stop being cheaper
than the baseline?

Expected: critique cost rises from $0.00023 to $0.0023, total to about
$0.0037, and Self-RAG becomes more expensive than the baseline. With 46 labels
and $0.001062 of available savings, the break-even label price is about
$0.000023, so a 10x critic price is already past it.

### Exercise 6 - Rewrite twice

Allow the rewrite loop to run twice. Add a second synonym table for the GDPR
query. Observe whether the pipeline can ground the answer and what the extra
retrieval and rewrite cost is.

Expected: if the second rewrite removes "gdpr" or maps it to "standard
contractual clauses", the pipeline may ground the answer in a chunk that
contains the phrase. If not, it abstains again and pays for the retry. Measure
the marginal cost per additional grounded answer.

### Exercise 7 - Add a web fallback

Borrow the web corpus from topic 34e and add a `web_fallback` action after the
relevance gate fails. Run the lab. Compare the combined system to both parents.

Expected: GDPR becomes grounded via the web chunk; ceo still abstains; the
combined system has the best grounded count and the highest cost. This is the
"combine Self-RAG's detection with CRAG's repair" architecture.

### Exercise 8 - Segment the metrics

Add a per-kind breakdown to the report: correct, grounded, abstained, wrong for
each query kind. Recompute the aggregate from the segments.

Expected: the aggregate hides the +customer/-gdpr swap. The segments show that
the weak-retrieval kind improved 0 -> 1 and the unsupported kind regressed
1 -> 0 (converted to abstention). This is the reporting change that makes the
trade visible.

### Exercise 9 - Calibrate utility

Replace the digit check with a rule that accepts number words ("seven years")
and rejects sentences with no quantity. Re-run. Which queries change?

Expected: no change on this corpus, because all the "how long" answers use
digits. Add a test query with "seven years" to see the fix. Then add a wrong
answer with a digit to see the remaining false positive.

### Exercise 10 - Measure the latency budget

Set a 100 ms per-query budget. Disable the rewrite and re-run. Which answers
are lost, and what is the new p95 latency?

Expected: customer regresses to "I don't know.", gdpr and ceo still abstain,
grounded correct drops 7 -> 6, latency drops to about 18 ms/query. The rewrite
is the single most expensive decision; the critique alone fits the budget.

## 14. Syllabus mapping

| Syllabus item | Where it is covered |
|---|---|
| Self-RAG motivation | 1.1-1.3 |
| Reflection tokens | 2.1, 4.1-4.4 |
| Critic model and training | 2.2, 10.3 |
| Adaptive retrieval | 2.3, 4.1, 7.4 |
| Relevance judgement | 4.2, 6.2, 9.2 |
| Support / grounding | 4.3, 6.3, 9.3 |
| Utility judgement | 4.4, 9.4 |
| Abstention | 4.5, 6.4, 9.5 |
| Segment-level decoding | 2.4, 3.4 |
| Cost and latency | 7.1-7.5 |
| Comparison with CRAG | 8.1-8.4 |
| Production architecture | 10.1-10.7 |
| Observability | 11.1-11.3 |
| Project integration | 12.1-12.5 |
| Hands-on exercises | 13.1-13.10 |

## 15. Sources and what was taken from each

### Self-RAG - Asai et al., ICLR 2024 (arXiv:2310.11511)

- The four reflection tokens and their value sets.
- The critic-model training pipeline and the GPT-4 labeling step.
- Segment-level beam search with control weights.
- The adaptive-retrieval claim and the reported factuality/citation gains.
- The limitations the paper itself acknowledges.

What the lab changes: every learned decision becomes a Python predicate, the
beam search becomes a single pass, and the benchmark numbers become a 13-query
in-sample measurement. The control flow is the part being taught; the numbers
are illustrative, not comparable.

### CRAG - Yan et al. (arXiv:2401.15884)

- The external grade-and-correct loop used as the comparison point in section 8.
- The web fallback and combine actions, which Self-RAG lacks.
- The access-requirements regression from topic 34e, reused in section 6.2.

### Topic 26 - the plain RAG pipeline

- The baseline structure: retrieve top-k, concatenate, generate.
- The vocabulary-mismatch and out-of-corpus failure bands.

### Topic 28 - evaluation

- The correct / grounded / unsupported / wrong / abstained taxonomy.
- The idea of reporting per-segment metrics instead of a single accuracy.

### Topic 32 - query rewriting

- The rewrite-on-low-relevance pattern.
- The loop cap and drift concerns in section 9.8.

### Topic 34 - citations and grounding

- The distinction between a correct answer and a grounded answer.
- The citation data model referenced in section 10.5.

### Topic 34d - parent-child retrieval

- The context-budget framing in section 7.5.
- The idea that small child chunks reduce tokens per grounded answer.

### Topic 34e - Corrective RAG

- The comparison table in section 8.1.
- The cost/latency model shape in section 7.1.
- The web-fallback exercise in section 13.7.

### The implementation

- `implementation/selfrag_lab.py` - corpus, BM25, predicates, pipelines, cost
  model, report.
- `implementation/test_selfrag_lab.py` - 53 tests covering the corpus, text
  utilities, each reflection proxy, both pipelines, the traces, the aggregate
  measurements, and the cost model.
- `implementation/selfrag_lab_cmd_output.txt` - the recorded run (6544 bytes,
  105 lines, ASCII).

## 16. One-paragraph summary

Self-RAG turns retrieval and grounding into decisions the model makes in its
own token stream: whether to retrieve, whether a passage is relevant, whether
an answer is supported, and whether it is useful. The lab replaces those
learned tokens with deterministic predicates and measures the result on 13
queries. Correctness stays flat at 11/13, but grounded correct answers rise
from 6 to 7, unsupported answers fall from 5 to 4, wrong answers fall from 2 to
0, and two answers become explicit abstentions. Retrieval calls fall from 13 to
11 and context tokens from 887 to 206, cutting cost by 34% while tripling
latency from 9 to 32 ms/query. The lesson is that self-critique is cheap and
self-repair is expensive, that abstention is a product decision rather than a
metric, and that the same corpus can produce opposite outcomes under CRAG's
set-level grading and Self-RAG's per-chunk grading. Build the critique, measure
the false-abstention rate, and only add the rewrite when the relevance gate
fails often enough to pay for it.
