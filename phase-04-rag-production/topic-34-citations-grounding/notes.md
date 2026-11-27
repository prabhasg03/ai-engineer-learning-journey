# Topic 34 — Citations and grounding

**Phase:** 4 (RAG that survives production) · **Before:** Topic 27
**Sources:** [Anthropic — Citations](https://platform.claude.com/docs/en/build-with-claude/citations) · [Tian Pan — Why Your RAG Citations Are Lying](https://tianpan.co/blog/2026-04-23-rag-citations-post-hoc-rationalization)
**Implementation:** [`implementation/citation_lab.py`](implementation/citation_lab.py) · **Tests:** [`implementation/test_citation_lab.py`](implementation/test_citation_lab.py) · **Recorded run:** [`implementation/citation_lab_cmd_output.txt`](implementation/citation_lab_cmd_output.txt)

**Done when:** answers carry span-level citations you have verified against sources, and weak evidence produces abstention instead of invention.

**Short answer:** a citation is a **pointer plus an entailment claim**, and both halves must be checked. A pointer is valid only when the quoted text is exactly the source slice at the recorded offsets; an entailment is valid only when the cited span actually supports the sentence, with no uncited sentence contradicting it. On the lab fixture, 10 claims produce 5 supported, 2 contradicted, and 3 unsupported; citation precision is 0.500, citation recall 0.400, faithfulness 0.750, and the answer is not grounded. The failures are not exotic: a swapped number, a universal claim cited to an exception, a real quote at the wrong offsets, a cherry-picked span, and a true claim that survives removal of its evidence. The last one is the important one: **output-level checking cannot distinguish a faithful citation from a post-hoc rationalization**. You need a probe that removes the evidence and asks whether the answer changes.

---

## 1. Why citations are a product requirement

A RAG answer without citations asks the user to trust the system. A RAG answer with citations asks the user to trust a **claim about provenance**. That is a stronger promise and a more dangerous one, because a polished citation UI suppresses verification. The more convincing the footnote, the less likely anyone clicks it.

Three product requirements follow:

1. **Every factual claim is attributable.** If the system cannot point at a source span, it should not assert the claim.
2. **The pointer is exact.** "See the handbook" is not a citation. A page number, a character range, or a block index is.
3. **Weak evidence produces abstention.** "I don't know" is a correct answer. An invented answer with a real-looking citation is worse than no answer, because it launders a hallucination through the appearance of evidence.

These are not "nice-to-have" quality improvements. In regulated settings they are the difference between a product that can be deployed and one that cannot. In ordinary settings they are the difference between a user who can check and a user who cannot.

### 1.1 The trust asymmetry

A correct citation is cheap to produce and easy to ignore. A wrong citation is cheap to produce and hard to detect. The user sees a sentence, a superscript, and a highlighted passage. They do not see:

- whether the passage was retrieved for this query or attached afterwards,
- whether the passage supports the sentence or merely shares its topic,
- whether another passage in the same document contradicts it,
- whether the model used the passage at all.

The asymmetry is why citations must be **verified by the system**, not merely rendered by the UI.

---

## 2. Correctness is not faithfulness

The source article draws a line that most RAG products blur:

| Property | Question | How to measure |
|---|---|---|
| **Correctness** | Does the cited document support the statement? | NLI: does passage P entail claim C? |
| **Faithfulness** | Did the model actually derive the claim from the cited document? | Perturbation: remove the passage; does the claim survive? |

A post-rationalized citation can be **correct** and still **unfaithful**. The passage really does support the claim, but the model generated the claim from parametric memory and then found a compatible passage. The output is indistinguishable from a faithful citation. The chain of trust is a lie of omission: the user assumes the evidence drove the answer, and it did not.

The article reports that recent benchmarks find between 50% and 90% of LLM responses are not fully supported — and sometimes contradicted — by the sources they cite, and that on adversarial evaluation sets up to 57% of citations from state-of-the-art models are unfaithful. Those numbers are the article's summary of the literature, not a measurement in this lab; treat them as a warning, not a benchmark.

### 2.1 Why the architecture bakes in the lie

The dominant pattern is:

```
retrieve -> generate -> cite
```

or even:

```
generate -> retrieve -> cite
```

By the time the citation step runs, the generator has already chosen its tokens from a blend of instructions, parametric memory, and loosely attended context. The citer can only similarity-match each sentence to the nearest retrieved chunk. "Nearest" is not "causal".

The article describes two architectures:

- **G-Cite (generation-time citation):** the model commits to evidence during decoding. On FEVER it reached 94% correctness with 27% coverage.
- **P-Cite (post-hoc citation):** a separate step assigns citations to already-written text. It reached 75% correctness with 75% coverage.

Coverage is what marketing wants: every sentence gets a footnote. Precision is what users need. The trade-off is structural, not a prompt-tuning problem.

### 2.2 The chunk/sentence granularity mismatch

A retriever returns a 512-token chunk. A generator writes a sentence. A citer pins the chunk ID to the sentence. The chunk contains twelve claims; maybe one supports the sentence. The user clicks, lands on a paragraph containing the keyword, and files the claim as grounded.

This is why span-level citation matters. A chunk-level pointer is a **search result**, not a citation. The unit of attribution must be the smallest unit the user can verify: a sentence, a table row, a code line, or an explicit block.

### 2.3 The faithfulness probe

The lab implements the simplest possible probe:

```python
class ParametricMemory:
    facts: set[str]
    def would_generate(self, claim: str) -> bool:
        return claim.strip().lower() in {fact.strip().lower() for fact in self.facts}
```

For each supported claim, ask: **if the cited evidence were removed, would the same claim still be generated?** If yes, the citation is post-hoc. The probe is a simulation, not a real mechanistic interpretability method, but it captures the right counterfactual. In production you can approximate it with:

- **Evidence ablation:** regenerate with the cited chunk removed. If the answer is unchanged, the chunk was decorative.
- **Counterfactual evidence:** replace the cited chunk with a contradictory one. If the answer does not change, the model was not using it.
- **Attention/attribution:** inspect cross-attention or use an attribution method; expensive and model-specific.
- **Generation-time citation:** force the model to emit citation tokens as it writes (G-Cite). This makes the causal link structural rather than inferred.

The lab's measured result: `c-supported` is faithful, `c-memory` is not, even though both are supported by their cited spans. That is the distinction the rest of the topic builds on.

---

## 3. Span-level attribution: the data contract

### 3.1 Offsets, not strings

A citation should carry:

```python
@dataclass(frozen=True)
class Citation:
    doc_id: str
    start: int       # inclusive
    end: int         # exclusive
    quoted_text: str
```

The contract:

```
0 <= start < end <= len(source)
source[start:end] == quoted_text
```

The lab enforces both checks:

```python
quote_ok = citation.quoted_text in doc.text
evidence = doc.slice(citation.start, citation.end)
span_ok = evidence == citation.quoted_text
```

Why both? They fail differently:

- **Fabricated quote:** `quote_ok = False`, `span_ok = False`. The model invented text that is not in the source.
- **Wrong offsets:** `quote_ok = True`, `span_ok = False`. The quote is real, but the pointer is wrong. A user who clicks lands on the wrong passage.
- **Truncated quote:** the quote is a prefix of the span, or the span is a prefix of the quote. Decide whether partial matches are acceptable; the lab requires exact equality.

The lab's fixture includes all three: a valid citation, a real quote at offsets `0..10` (wrong), and a fabricated quote.

### 3.2 Character offsets vs page numbers vs block indices

Different source types need different coordinates:

| Source | Coordinate | Notes |
|---|---|---|
| Plain text | Character range, 0-indexed, exclusive end | What the lab uses |
| PDF | Page number, 1-indexed, exclusive end | Anthropic's citation format |
| HTML | DOM path or character range in extracted text | Preserve the extraction version |
| DOCX | Paragraph/run index or character range | Conversion loses layout |
| Custom content | Block index, 0-indexed, exclusive end | Best for transcripts/lists |
| Tables | Row/column range plus page | A table cell is a span |
| Images | Bounding box plus page | Anthropic cannot cite images; ColPali-style systems can return a region |

Anthropic's Citations API makes the trade-off explicit:

- **Plain text documents** are automatically chunked into sentences; citations return `char_location` with 0-indexed, exclusive-end character indices.
- **PDF documents** are text-extracted and sentence-chunked; citations return page numbers, 1-indexed, exclusive end.
- **Custom content documents** are not chunked further; citations return content-block indices.
- **Document indices** are 0-indexed across all document blocks in the request.
- `title` and `context` are passed to the model but are **not citable**; only text inside `source` is citable.
- Claude can cite text but **not images**; a scanned PDF with no extractable text cannot be cited.
- Citations and structured outputs are **incompatible**; enabling both returns a 400. The workaround is line-per-field output and parsing citations per line.
- Enabling citations adds a small input-token cost (system prompt + chunking), but `cited_text` does not count toward output tokens and is not re-counted when passed back.
- The API guarantees valid pointers to the provided documents; it does not guarantee that every claim has a citation. The docs explicitly say "the API doesn't guarantee either" for field values and citations in the structured-extraction pattern.

The API's design lesson: **choose the citation granularity at document construction time**. If you put each RAG chunk in its own plain-text document, the model can cite sentences within that chunk. If you put the whole corpus in one document, the citation may point at a sentence in a different chunk, which is harder to map back to your retrieval unit.

### 3.3 Mapping citations back to retrieval units

A citation points at a source span. Your system needs to map that span to:

- the chunk that was retrieved,
- the document version that was indexed,
- the page/section for display,
- the tenant/permission scope that allowed it.

Store the mapping at ingest:

```
source_span (doc_id, start, end)
    -> chunk_id
    -> parent_section
    -> index_version
    -> source_version
```

If the source is re-parsed, offsets change. A citation from an old index version must either be re-mapped or invalidated. The lab keeps offsets within a single immutable `Doc`; production needs versioned documents.

### 3.4 Rendering

A citation marker is not enough. Render:

```
Standard returns are accepted within 30 days. [1]

[1] returns:0-67 "Standard returns are accepted within 30 days in original packaging."
```

The user can see the document, the exact offsets, and the quoted span. If the UI only shows a document title, the user cannot verify the claim without reading the whole document.

The lab's `render_answer` emits markers and a reference list with `doc_id:start-end` and the quote. It does not verify at render time; verification happens in the audit pipeline before the answer is shown.

---

## 4. The verification pipeline

The lab's pipeline has five stages:

```
claim decomposition
    -> citation resolution (offsets + quote)
    -> entailment proxy (support / contradict / neutral)
    -> counter-evidence search (cherry-picking)
    -> faithfulness probe (post-hoc)
    -> answer decision (answer / partial / abstain)
```

### 4.1 Claim decomposition

An answer sentence can contain multiple claims:

> "Standard returns are accepted within 30 days, but phones have a 7 day window."

That is two claims with different evidence. A citation attached to the sentence may support one and not the other. Production systems should decompose into atomic claims before verification:

- one verifiable assertion per claim,
- preserve the claim's subject, predicate, object, quantities, and polarity,
- keep a pointer from the claim back to the answer span.

The lab takes claims as input (the fixture is already decomposed) to isolate the verification mechanics. The source article's minimal eval pipeline does the same: decompose, extract cited span, run NLI, roll up precision/recall.

### 4.2 Citation resolution

For each claim, resolve every citation:

```python
quote_ok = quoted_text in doc.text
span_ok = doc.slice(start, end) == quoted_text
```

If the quote is real but the offsets are wrong, use the quote for the support check but mark the pointer invalid. If the quote is fabricated, there is no evidence to check; the citation fails.

### 4.3 Entailment: the lab's proxy

A real system uses an NLI model (or a strong LLM judge) to classify `SUPPORTS` / `CONTRADICTS` / `NEUTRAL`. The lab uses a deterministic proxy so the mechanics are inspectable and the tests are fast:

```
coverage = |claim content terms ∩ evidence content terms| / |claim content terms|
entity overlap = claim entities ∩ evidence entities
number conflict = claim has numbers, evidence has numbers, disjoint,
                  and (coverage >= 0.3 or entity overlap)
negation conflict = claim polarity != evidence polarity and entity overlap
quantifier conflict = claim universal ("every"/"all") and evidence restrictive ("only"/"except")
score = coverage (+0.1 for exact phrase)
label = CONTRADICTS if any conflict
        SUPPORTS if coverage >= 0.60 and entity overlap
        NEUTRAL otherwise
```

The proxy catches:

- **Number swaps:** claim "10 business days" vs evidence "5 business days" → `CONTRADICTS`.
- **Negation flips:** claim "SSO is not available" vs evidence "SSO is available" → `CONTRADICTS`.
- **Quantifier overreach:** claim "every plan" vs evidence "Enterprise plan only" → `CONTRADICTS`.
- **Wrong document:** claim about rate limits vs returns evidence → low coverage, no shared entity → `NEUTRAL`.
- **Unrelated evidence:** battery warranty claim vs refund evidence → `NEUTRAL`.

It does **not** catch:

- semantic entailment without lexical overlap ("a fortnight" vs "14 days"),
- causal claims ("hardware failure" vs "timezone bug") where the vocabulary differs,
- implicit contradictions that require world knowledge,
- claims that are true but not entailed by the cited span.

That is why the notes call it a proxy, not an NLI model. The tests assert the failures it is designed to catch, not general natural-language inference.

### 4.4 Counter-evidence search (cherry-picking)

A cited span can support a claim while another span in the same document contradicts it. The lab's example:

> Claim: "Returns are accepted within 30 days for phones."
> Cited: "Standard returns are accepted within 30 days in original packaging."
> Uncited: "Phones have a 7 day return window and must have activation lock removed."

The cited span supports the first half of the claim; the uncited sentence contradicts the scope. A span-level checker says `SUPPORTS`. The counter-evidence search finds the phone sentence and flags the claim as not grounded.

Algorithm:

```
for each sentence in the cited document:
    skip sentences overlapping the cited span
    if support_score(claim, sentence) == CONTRADICTS
       and entity_terms(claim) ∩ entity_terms(sentence):
        flag as counter-evidence
```

The entity-overlap guard prevents false positives: a sentence about a different product with a different number is not counter-evidence for this claim. The lab's `c-cherry` claim is labeled `SUPPORTS` by the span checker but rejected by the audit because of counter-evidence.

Cherry-picking is a **selection** failure, not a generation failure. The retriever returned the right document; the pipeline selected the supportive sentence and ignored the exception. Fixes:

- retrieve the whole section, not just the best sentence;
- require the generator to cite all relevant spans, not one;
- run counter-evidence search over the same document/section;
- prefer chunks that contain exceptions and qualifiers.

### 4.5 Faithfulness probe

For every supported claim, ask whether the claim survives removal of the cited evidence. The lab's `ParametricMemory` is a stand-in for the model's parametric knowledge:

```python
memory = ParametricMemory({"Enterprise invoices are net 30."})
```

`c-memory` is supported by its cited span and is also in memory. The probe marks it unfaithful: the model would have said it anyway. `c-supported` is not in memory; the probe marks it faithful.

Production approximations:

- **Ablation:** regenerate with the chunk removed; compare.
- **Counterfactual:** replace the chunk with a contradiction; compare.
- **Attribution:** measure the chunk's influence on the output tokens.
- **Generation-time citation:** make the causal link explicit.

The probe is not free. Ablation doubles generation cost. Counterfactual generation is even more expensive. Use it on a sample, not every query, and use it to calibrate the cheaper checks.

### 4.6 Answer decision

The lab's policy:

```python
keep = [
    claim for claim in claims
    if claim.supported
    and claim.faithful is not False
    and claim.best_score >= threshold
]
if not keep: ABSTAIN
elif len(keep) < len(claims): PARTIAL
else: ANSWER
```

The default threshold is 0.55. The decision reasons are specific:

- post-hoc → "supported claim was cited post-hoc; evidence did not cause the answer",
- cherry-picking → "cited span supports the claim but uncited counter-evidence contradicts it",
- invalid offsets → "citation does not point at the quoted source span",
- otherwise → "no supported claim (labels=...; best-score=...)".

Specific reasons matter for debugging and for user-facing explanations. "I couldn't find enough evidence" is better than "I don't know", and much better than a confident wrong answer.

---

## 5. Failure taxonomy

| Failure | What it looks like | Detection | Fix |
|---|---|---|---|
| **Fabricated quote** | Quote not in source | `quote_ok = False` | Reject; regenerate with stricter prompt |
| **Wrong offsets** | Real quote, wrong pointer | `span_ok = False` | Re-map; store offsets at ingest |
| **Wrong document** | Claim cited to a topically related doc | Low coverage, no shared entity | Require entity overlap; rerank by claim |
| **Number swap** | 10 days vs 5 days | Number conflict | Extract quantities; compare exactly |
| **Negation flip** | "not available" vs "available" | Polarity conflict | NLI or rule check |
| **Quantifier overreach** | "every plan" vs "Enterprise only" | Universal/restrictive conflict | NLI; scope-aware prompts |
| **Cherry-picking** | Supportive span cited, exception ignored | Counter-evidence search | Retrieve full section; multi-span citation |
| **Post-hoc citation** | True claim, evidence not used | Faithfulness probe | Generation-time citation; ablation |
| **Stale citation** | Source updated, offsets moved | Version mismatch | Version documents; invalidate old citations |
| **Overcitation** | Every sentence cited, many irrelevant | Precision metric | Require claim-specific support |
| **Undercitation** | Key claims have no citation | Recall metric | Claim decomposition + coverage check |
| **Citation laundering** | Hallucination wrapped in a real link | Claim-level entailment | Never trust the link alone |
| **UI-only grounding** | Highlight looks right, span does not entail | Audit pipeline | Verify before render |

### 5.1 The "real quote, wrong claim" failure

This is the most common and most damaging. The quote is real, the document is relevant, and the claim is subtly different from what the quote says. Examples:

- Quote: "Refunds are issued within 5 business days **after the warehouse accepts the return**."
  Claim: "Refunds are issued within 5 business days."
  The claim drops the condition. It is not false, but it is incomplete in a way that changes the customer's expectation.
- Quote: "SSO is available on the Enterprise plan **only**."
  Claim: "SSO is available on Enterprise and Business plans."
  The claim adds a plan.
- Quote: "The incident deleted 12 hours of audit logs **for three EU tenants**."
  Claim: "The incident deleted 12 hours of audit logs for all tenants."
  The claim generalizes.

Entailment must be directional: the cited span must entail the claim, not the other way around. A claim that is weaker than the span is supported; a claim that is stronger is not. The lab's coverage heuristic approximates this, but a real NLI model is better at detecting added conditions and generalized scope.

### 5.2 The "citation to the retrieval chunk" failure

If the citation points at a 512-token chunk, the user cannot tell which sentence supports the claim. The fix is span-level citation, not chunk-level. If the model cannot produce a span, the fallback is a sentence-level quote extracted and verified by the system, not a chunk ID.

### 5.3 The "citation after the fact" failure

The generator writes the answer, then a citer finds passages. The citer optimizes for similarity, not causality. The fix is architectural: generate with citations enabled, or force the model to quote before it asserts. A prompt that says "cite your sources" does not fix the causal gap; it just makes the decoration more convincing.

### 5.4 The "no citation needed" failure

Not every sentence needs a citation. Transitions, definitions, and arithmetic do not. But every **external factual claim** does. A policy that requires a citation on every sentence produces overcitation and noise; a policy that requires none produces ungrounded prose. Define the citable-claim class explicitly.

### 5.5 The "citation as a security boundary" failure

A citation is not an access control. If the retrieved context contains a document the user is not allowed to see, citing it leaks the content. Scope filtering (Topic 33) must run before retrieval and before citation rendering. The citation should carry the same tenant/ACL scope as the source.

---

## 6. Grounding as a product requirement

### 6.1 The three user-facing states

| State | When | UI |
|---|---|---|
| **ANSWER** | Every claim supported, faithful, above threshold | Answer + span citations |
| **PARTIAL** | Some claims supported; others not | Supported claims only + "I couldn't verify X" |
| **ABSTAIN** | No claim meets the bar | "I don't have enough evidence" + suggested next step |

The lab implements all three. The important design choice is that `PARTIAL` is not a failure; it is an honest answer. A system that can only answer or refuse will either over-answer or over-refuse.

### 6.2 The abstention threshold

The threshold trades false answers against abstention rate. The lab's sweep (per claim, threshold 0.30–0.80):

```
threshold  answer  partial  abstain  label-acc
     0.30       3        0        7      0.900
     0.40       3        0        7      0.900
     0.50       3        0        7      0.900
     0.55       3        0        7      0.900
     0.60       3        0        7      0.900
     0.70       3        0        7      0.900
     0.80       2        0        8      0.900
```

The step at 0.80 is the paraphrase claim with score 0.75. Below 0.80 it is answered; at 0.80 it abstains. The label accuracy is flat because the fixture's claims are either clearly supported or clearly not; a real distribution has a middle band where the threshold matters.

Calibrate the threshold on a labelled set:

- **False-answer rate:** fraction of answered claims that are unsupported.
- **Abstention rate:** fraction of supported claims that are refused.
- **Coverage:** fraction of queries with at least one answered claim.

Choose the operating point from the product's cost asymmetry. A medical or legal product should tolerate more abstention; a brainstorming tool can tolerate more risk.

### 6.3 The abstention copy

Bad: "I don't know."
Better: "I couldn't find a source that supports this. The closest document is X, but it does not address Y."
Best: "I found evidence for A (cite), but not for B. I can answer A; B needs a different source."

The lab's `Decision.reason` is the machine-readable version of this. The UI should translate it, not dump it.

### 6.4 Groundedness metrics as SLAs

| Metric | Definition | Example target |
|---|---|---|
| Citation precision | Valid, supporting citations / all citations | > 0.95 |
| Citation recall | Claims with ≥1 supporting citation / all claims | > 0.90 |
| Faithfulness rate | Supported claims that depend on evidence / supported claims | > 0.95 |
| Grounded answer rate | Answers with all claims supported and faithful / answers | > 0.85 |
| Abstention rate | Abstained queries / all queries | Product-specific |
| False-answer rate | Answered queries with an unsupported claim / answered queries | < 0.02 |
| Span validity | Citations with exact offsets / all citations | 1.00 |

These are not all measurable from logs alone. Precision/recall need a labelled sample or an NLI judge; faithfulness needs ablation or generation-time citation. Budget for a human audit of a random sample each week.

### 6.5 The audit trail

For each answer, store:

- the claim list and answer spans,
- the citation list (doc_id, offsets, quote),
- the retrieval scores and chunk IDs,
- the support label and score per claim,
- the counter-evidence found,
- the faithfulness probe result,
- the decision and reason,
- the model/prompt/index versions.

If a user reports a wrong answer, you need to reconstruct which evidence was cited and whether it was used. Without the audit trail, you can only guess.

---

## 7. The lab, measured

### 7.1 Fixture

Five documents (`returns`, `api`, `security`, `billing`, `incident`) and ten claims covering:

| Claim | Expected | Failure |
|---|---|---|
| `c-supported` | SUPPORTS | none |
| `c-phone` | SUPPORTS | none |
| `c-number` | CONTRADICTS | 10 days vs 5 days |
| `c-negation` | CONTRADICTS | "every plan" vs "Enterprise only" |
| `c-fabricated` | NEUTRAL | real quote, wrong offsets |
| `c-wrong-doc` | NEUTRAL | rate-limit claim cited to returns |
| `c-cherry` | CONTRADICTS | supportive span, uncited phone exception |
| `c-memory` | SUPPORTS | true, but post-hoc (in parametric memory) |
| `c-weak` | NEUTRAL | battery warranty vs refund evidence |
| `c-paraphrase` | SUPPORTS | lexical paraphrase, score 0.75 |

### 7.2 Claim audit

```
claim          label        score  span quote  faith  reasons
c-supported    SUPPORTS      1.00  True  True    yes  claim depends on the cited evidence
c-phone        SUPPORTS      1.00  True  True    yes  claim depends on the cited evidence
c-number       CONTRADICTS   0.25  True  True      -  number conflict: claim=['10'] evidence=['5']
c-negation     CONTRADICTS   0.25  True  True      -  universal claim vs restrictive evidence
c-fabricated   NEUTRAL       1.00 False  True      -  at least one citation has invalid offsets
c-wrong-doc    NEUTRAL       0.00  True  True      -  no shared entity
c-cherry       SUPPORTS      0.83  True  True    yes  claim depends on the cited evidence; 1 uncited sentence(s) contradict the claim
c-memory       SUPPORTS      1.00  True  True     NO  claim survives removal of the cited evidence (post-hoc citation)
c-weak         NEUTRAL       0.00  True  True      -  no shared entity
c-paraphrase   SUPPORTS      0.75  True  True    yes  claim depends on the cited evidence
```

### 7.3 Answer-level metrics

```
citation precision = 0.500  (valid spans / all citations)
citation recall    = 0.400  (supported claims / all claims)
faithfulness       = 0.750  (supported claims that need the evidence)
grounded           = False
labels             = {'SUPPORTS': 5, 'CONTRADICTS': 2, 'NEUTRAL': 3}
```

Why precision is 0.500 and not 1.000: only 5 of 10 citations are valid and supporting. `c-fabricated` has a real quote but invalid offsets; `c-wrong-doc` and `c-weak` are valid pointers to irrelevant evidence; `c-number` and `c-negation` are valid pointers to contradicting evidence. The metric counts only citations that are both well-formed and supporting.

Why recall is 0.400: 4 of 10 claims have at least one supporting citation (`c-supported`, `c-phone`, `c-cherry`, `c-memory`, `c-paraphrase` — actually 5; the audit's `supported` property excludes `c-cherry` because of counter-evidence, so 4/10). This is the right behavior: a claim with counter-evidence is not grounded even if its cited span supports it.

Why faithfulness is 0.750: among the 4 supported-and-grounded claims, 3 depend on evidence; `c-memory` does not.

### 7.4 Abstention decisions

```
c-supported    ANSWER   all claims supported and faithful
c-phone        ANSWER   all claims supported and faithful
c-number       ABSTAIN  no supported claim (labels=CONTRADICTS; best-score=0.25)
c-negation     ABSTAIN  no supported claim (labels=CONTRADICTS; best-score=0.25)
c-fabricated   ABSTAIN  citation does not point at the quoted source span
c-wrong-doc    ABSTAIN  no supported claim (labels=NEUTRAL; best-score=0.00)
c-cherry       ABSTAIN  cited span supports the claim but uncited counter-evidence contradicts it
c-memory       ABSTAIN  supported claim was cited post-hoc; evidence did not cause the answer
c-weak         ABSTAIN  no supported claim (labels=NEUTRAL; best-score=0.00)
c-paraphrase   ANSWER   all claims supported and faithful
```

This is the table that matters for product behavior. Every failure mode produces a distinct reason, and none of them produces a confident wrong answer.

### 7.5 What the lab does not prove

- The support proxy is lexical; it is not an NLI model. A real paraphrase with no shared terms would be misclassified.
- The faithfulness probe is a memory lookup, not a causal intervention. It demonstrates the concept, not a production measurement.
- The fixture is ten claims. The precision/recall numbers are illustrative, not benchmark estimates.
- The threshold sweep is flat because the fixture has no borderline claims except the 0.75 paraphrase.
- The lab does not test citation **recall** against a hidden set of all true claims; it tests whether the supplied claims have supporting citations.

The notes state these limits so the numbers are not over-read.

---

## 8. Production architecture

### 8.1 Generation-time citation

The strongest fix is to make citation part of generation:

- The model sees documents with stable IDs and span offsets.
- It emits citation tokens or structured citation objects as it writes.
- The system validates the pointers and the support before rendering.

Anthropic's Citations API is this pattern at the provider level: documents are supplied with `citations.enabled = true`, the API chunks them, and the response interleaves text blocks with citation objects. The API guarantees valid pointers; your system still needs to check entailment and faithfulness.

### 8.2 Post-hoc citation with verification

If you cannot change the generator, verify the post-hoc citations:

1. Decompose the answer into claims.
2. For each claim, retrieve candidate spans (not just the top chunk).
3. Run NLI: `SUPPORTS` / `CONTRADICTS` / `NEUTRAL`.
4. Reject claims with no supporting span.
5. Search for counter-evidence in the same document.
6. Run a faithfulness probe on a sample.
7. Abstain or return partial.

This is the lab's pipeline. It is more expensive than a similarity match, and it is the minimum for a product that claims to be grounded.

### 8.3 Structured output conflict

Anthropic's docs are explicit: citations and structured outputs are incompatible. If you need both, use line-per-field output and parse citations per line, or run citations in a separate pass. Do not assume you can get a JSON object with a `citations` array and a strict schema in one call.

### 8.4 Caching and cost

- Cache the source documents, not the citation blocks.
- Apply `cache_control` to document blocks to reduce repeated input cost.
- `cited_text` is free on output and on subsequent turns; use it for display, but verify it.
- Budget for the verification pass: NLI per claim, counter-evidence search per claim, ablation on a sample.

### 8.5 Human audit

Automated metrics are necessary but not sufficient. A weekly sample of 50 answers, read by a human, catches:

- claims that are technically supported but misleading,
- missing context that changes the answer,
- citations that are valid but irrelevant,
- UI issues that make verification hard.

Record the audit results and feed them back into the eval set.

### 8.6 The eval set

Build a set of queries with:

- gold answer claims,
- gold supporting spans,
- adversarial variants (number swaps, negation flips, cherry-picks),
- unanswerable queries that must abstain,
- multi-document questions that require multiple citations.

The lab's fixture is a miniature version. The source article's minimal pipeline is the same shape: decompose, extract span, NLI, precision/recall.

---

## 9. Failure modes and mitigations (extended)

| Failure | Symptom | Mitigation |
|---|---|---|
| Citation points at a chunk, not a span | User cannot verify the sentence | Span-level offsets; quote extraction |
| Quote is real but offsets are wrong | Click lands on the wrong passage | Store offsets at ingest; verify `source[start:end]` |
| Quote is fabricated | Text not in source | `quote_ok` check; reject |
| Claim is stronger than the span | Added condition/scope | Directional entailment; NLI |
| Claim is weaker than the span | Incomplete but true | Accept, but check whether the omission misleads |
| Number/unit mismatch | 5 days vs 10 days; $5 vs €5 | Extract quantities and units; compare |
| Negation/quantifier mismatch | "all" vs "only"; "not" vs "is" | NLI; rule checks |
| Cherry-picked span | Exception ignored | Counter-evidence search; full-section retrieval |
| Post-hoc citation | Evidence not used | Ablation/counterfactual; generation-time citation |
| Stale source | Offsets moved after re-ingest | Version documents; invalidate citations |
| Cross-tenant citation | User sees another tenant's text | Scope filter before retrieval; RLS |
| Overcitation | Every sentence has a link | Require claim-specific support; precision metric |
| Undercitation | Key claims lack links | Claim decomposition; recall metric |
| Citation laundering | Hallucination with a real link | Claim-level entailment; never trust the link |
| UI-only grounding | Highlight looks plausible | Verify before render |
| Structured output conflict | 400 from the API | Line-per-field output or separate pass |
| Scanned PDF has no text | No citable spans | OCR (Topic 34b) or image citation (34h) |

### 9.1 The "citation is a ranking feature" trap

Some teams boost documents that are easy to cite, or prefer shorter chunks because they produce cleaner quotes. That optimizes the citation metric at the expense of answer quality. Citations should be a **constraint** on the answer, not a retrieval objective.

### 9.2 The "quote the whole chunk" trap

Quoting a 512-token chunk is technically a citation, but it does not tell the user which sentence supports the claim. Prefer the smallest span that entails the claim, with enough surrounding context to be intelligible.

### 9.3 The "no abstention" trap

A system that always answers will always have a citation for something. The citation may be irrelevant, contradictory, or fabricated. Abstention is the only honest response when the evidence is weak, and it must be designed, tested, and measured.

---

## 10. Production checklist

### 10.1 Ingest

- [ ] Store source documents immutably with a version ID.
- [ ] Store character offsets (or page/block coordinates) for every chunk.
- [ ] Store the mapping from source span → chunk → parent section.
- [ ] Preserve the extraction method and parser version.
- [ ] Keep the original source for re-verification.
- [ ] Handle tables, code, and lists as spans, not flattened prose.

### 10.2 Generation

- [ ] Decide generation-time vs post-hoc citation explicitly.
- [ ] Supply documents with stable IDs and citation coordinates.
- [ ] Ask for claim-level citations, not document-level links.
- [ ] Do not mix citable and non-citable documents in one request if the API forbids it.
- [ ] Handle the structured-output incompatibility.

### 10.3 Verification

- [ ] Check `quote_ok` and `span_ok` for every citation.
- [ ] Run entailment per claim (NLI or a documented proxy).
- [ ] Search for counter-evidence in the cited document.
- [ ] Run a faithfulness probe on a sample.
- [ ] Decompose multi-claim sentences.
- [ ] Reject claims with no supporting span.
- [ ] Record the audit trail.

### 10.4 Product

- [ ] Define ANSWER / PARTIAL / ABSTAIN behavior.
- [ ] Calibrate the abstention threshold.
- [ ] Render exact spans, not just document titles.
- [ ] Explain abstention with a next step.
- [ ] Do not let citations cross tenant/ACL boundaries.
- [ ] Measure precision, recall, faithfulness, and false-answer rate.
- [ ] Audit a human sample weekly.

### 10.5 Operations

- [ ] Version prompts, models, parsers, and index.
- [ ] Invalidate citations when a source changes.
- [ ] Monitor citation validity rate and abstention rate.
- [ ] Alert on a spike in invalid offsets or unsupported claims.
- [ ] Keep an adversarial eval set (number swaps, negation, cherry-picks).

---

## 11. How this lands in Project 1

Project 1 already has the right primitives:

- `src/sourceline/domain/citations.py` builds citation objects with document and chunk identifiers.
- `src/sourceline/domain/abstention.py` implements an evidence threshold and an abstention decision.
- `src/sourceline/domain/prompt.py` instructs the model to answer only from context and to cite.
- `src/sourceline/services/query.py` assembles the context, calls the generator, and validates the response.
- `tests/unit/test_citations.py` and `tests/e2e/test_unanswerable.py` cover citation shape and abstention.

The Phase 4 upgrade is the verification layer:

1. Add character offsets to the citation object (currently chunk-level).
2. Add a `verify_citation` step that checks `source[start:end] == quote`.
3. Add a claim-level support check and a counter-evidence search.
4. Add a faithfulness probe on a sample (ablation).
5. Split the answer decision into ANSWER / PARTIAL / ABSTAIN with distinct reasons.
6. Add citation precision/recall to the eval report.

Topics 34a–34h feed this layer: parsing preserves the spans, OCR recovers text for scanned pages, enrichment adds the metadata, parent-child retrieval returns enough context to verify, and corrective/self-RAG decide when to abstain.

---

## 12. Exercises

1. **Add a real NLI model** (e.g. a small DeBERTa MNLI checkpoint) behind the `support_score` interface. Compare its labels with the proxy on the fixture. Where do they disagree?
2. **Implement claim decomposition** with a rule-based splitter (conjunctions, commas, relative clauses) and a model-based splitter. Measure how many multi-claim sentences the rule-based version misses.
3. **Run an ablation probe** with a real generator: answer with and without the cited chunk. Compute the fraction of claims that survive removal.
4. **Add a counter-evidence search across documents**, not just the cited one. Does it find contradictions the single-document search misses?
5. **Calibrate the threshold** on a labelled set of 200 claims. Plot false-answer rate vs abstention rate and choose an operating point.
6. **Add table citations**: a claim about a table cell should cite the row, column, and page. Implement the coordinates and verify them.
7. **Test the structured-output conflict** with a real API: enable citations and request JSON. Confirm the 400 and implement the line-per-field workaround.
8. **Build an adversarial set** of 20 claims: number swaps, negation flips, quantifier overreach, cherry-picks, fabricated quotes, post-hoc truths. Measure precision/recall before and after verification.

---

## 13. Syllabus mapping

| Syllabus checkbox | Where this note covers it |
|---|---|
| Span-level attribution back to source chunks | §3 (offsets, coordinates, mapping), §8.1 (generation-time) |
| Fake-citation failure modes; verifying cited spans exist | §5 (taxonomy), §4.2–4.4 (verification), §7 (measured) |
| Answer abstention when evidence is weak | §6 (three states, threshold), §7.4 (decisions) |
| Groundedness as a product requirement, not a nice-to-have | §1 (why), §6.4 (SLAs), §10 (checklist) |

---

## 14. Sources and what was taken from each

### Anthropic — Citations

Used for:

- The three-stage model: provide documents + enable citations, the API chunks them, the response interleaves citations.
- Document types and coordinates: plain text (sentence chunking, 0-indexed character ranges, exclusive end), PDF (page numbers, 1-indexed, exclusive end), custom content (block indices, no further chunking).
- Document indices are 0-indexed across all document blocks.
- `title` and `context` are not citable; only `source` text is.
- Claude can cite text but not images; a scanned PDF with no extractable text cannot be cited.
- Citations and structured outputs are incompatible (400 error); the line-per-field workaround.
- Token costs: slight input increase; `cited_text` does not count toward output tokens and is not re-counted on subsequent turns.
- Prompt caching applies to document blocks, not citation blocks.
- The API guarantees valid pointers but does not guarantee that every field/claim has a citation.
- The reliability/quality claims versus prompt-based citation.

### Tian Pan — Why Your RAG Citations Are Lying

Used for:

- The correctness vs faithfulness distinction.
- The claim that 50–90% of responses are not fully supported and up to 57% of citations on adversarial sets are unfaithful (reported as the article's summary of the literature).
- The generate-then-cite architecture and the post-hoc rationalization failure.
- G-Cite vs P-Cite results on FEVER (94% correctness / 27% coverage vs 75% / 75%).
- The chunk-level retrieval + sentence-level citation mismatch.
- The minimal citation-faithfulness eval: decompose claims, extract the cited span, run NLI (SUPPORTS/CONTRADICTS/NEUTRAL), roll up citation precision and recall.
- The observation that polished citation UI suppresses verification.

### The implementation

`implementation/citation_lab.py` is the source for the span checks, the support proxy, the counter-evidence search, the faithfulness probe, the abstention policy, and the measured numbers. `implementation/citation_lab_cmd_output.txt` is the recorded run. `implementation/test_citation_lab.py` contains 31 tests covering offsets, fabricated quotes, number/negation/quantifier conflicts, cherry-picking, post-hoc detection, metrics, abstention, threshold sweep, and rendering.

---

## 15. One-paragraph summary

A citation is a pointer plus an entailment claim. The pointer is valid only if the quoted text is exactly the source slice at the recorded offsets; the entailment is valid only if the cited span supports the sentence, with no uncited sentence contradicting it, and the model actually used the span. Correctness and faithfulness are different properties: a post-hoc citation can be correct and still lie about causation. On the lab fixture, ten claims yield citation precision 0.500, recall 0.400, faithfulness 0.750, and an ungrounded answer; the failures include a swapped number, a universal claim cited to an exception, a real quote at wrong offsets, a cherry-picked span, and a true claim that survives removal of its evidence. The verification pipeline is: decompose claims, resolve offsets and quotes, run entailment, search for counter-evidence, probe faithfulness, then decide ANSWER / PARTIAL / ABSTAIN with a specific reason. Groundedness is a product requirement, not a UI feature: it needs span-level data at ingest, generation-time or verified post-hoc citation, calibrated abstention, and an audit trail that lets you reconstruct why a claim was shown. A link is not evidence. A verified span that actually caused the sentence is.
