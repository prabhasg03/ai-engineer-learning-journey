# Topic 34c - Metadata enrichment at ingest

> Phase 4, topic 34c. Before: 26, 33. Sources: Anthropic contextual retrieval,
> ParadeDB hybrid search manual. Lab: `implementation/enrich_lab.py`, tests:
> `implementation/test_enrich_lab.py`, recorded run:
> `implementation/enrich_lab_cmd_output.txt`.
>
> The lab is offline and deterministic. The "LLM-generated" contextual prefix is
> a rule-based stand-in that uses the same ingredients a good prompt would use:
> title, document type, effective date, section path, and key terms. The notes
> distinguish what the lab measures from what a real LLM would add.

## 1. Enrichment is an ingest decision

A chunk is not just text. It is a record with a lifecycle:

```
source -> parser -> section -> chunk -> metadata -> context -> embedding -> index
```

Every field you attach at ingest is a field retrieval can later filter on, a
citation can later display, or a policy can later enforce. Every field you fail
to attach is a capability you cannot add at query time without re-ingesting.

The three consumers of enrichment:

1. **Filtering (topic 33).** Tenant, permissions, dates, document type, and
   section restrict the candidate set before scoring.
2. **Citations and grounding (topic 34).** Source URI, page/section, chunk ID,
   and text hash let the answer point to evidence and let a verifier check it.
3. **Abstention and self-critique (topic 34f).** If the filtered candidate set is
   empty, that is evidence for abstaining, not a reason to relax the filter.

The lab makes the ingest contract concrete: 5 documents, 20 chunks, 3 tenants,
3 document types, 3 roles, 14 metadata fields. Then it measures what happens
when retrieval ignores the fields, filters after ranking, filters before
ranking, and adds a contextual prefix.

### 1.1 The central claim

**Ingest decides what retrieval can use.** If the tenant is not on the chunk,
the query layer cannot enforce isolation without a join that may be slow or
wrong. If the effective date is not on the chunk, the query layer cannot answer
"what was the policy in 2023?" without guessing from filenames. If the section
path is not on the chunk, a citation cannot say where the answer came from.

## 2. What to attach

### 2.1 Identity

| Field | Example | Why |
|---|---|---|
| `doc_id` | `acme-policy` | stable document identity across versions |
| `chunk_id` | `acme-policy#01` | stable citation target |
| `chunk_index` | `1` | order within the document |
| `text_hash` | `b0dd9c...` | dedupe, cache key, drift detection |
| `schema_version` | `1` | evolve the contract without ambiguity |

`chunk_id` must be stable across re-ingests of unchanged content. A random UUID
per ingest breaks citations and cache hits. Derive it from `doc_id` plus a
stable section key or content hash plus index.

### 2.2 Source and lineage

| Field | Example | Why |
|---|---|---|
| `source` | `s3://acme/policies/incident.md` | open the original |
| `source_type` | `pdf`, `docx`, `html`, `email` | parser selection and trust |
| `parser_version` | `parse-3.2` | reproducibility |
| `ocr_engine` / `ocr_version` | `tesseract-5.4` | 34b provenance |
| `ingested_at` | `2026-11-25T10:00:00Z` | audit |
| `doc_version` | `7` or git SHA | distinguish revisions |

Lineage is what makes a citation verifiable. A citation that says "somewhere in
the handbook" is not a citation. `doc_id` + `section_path` + `chunk_index` +
`text_hash` is.

### 2.3 Tenancy and permissions

| Field | Example | Why |
|---|---|---|
| `tenant` | `acme` | hard isolation boundary |
| `roles` | `["support", "sre", "admin"]` | coarse access control |
| `classification` | `internal`, `confidential` | handling policy |
| `acl_version` | `42` | detect stale permissions |

Tenant must be a normalized, validated identifier, not a display name. Roles
should be a closed set or an externally validated group list. Permissions belong
on the chunk or on a document record the chunk inherits; do not rely on the
prompt to enforce them.

### 2.4 Time

| Field | Example | Why |
|---|---|---|
| `effective` | `2025-01-01` | when the rule starts |
| `superseded` | `2024-12-31` | when the rule stops |
| `as_of` (query) | `2025-06-01` | point-in-time retrieval |
| `timezone` | `UTC` | disambiguate midnight |

Store ISO dates or timestamps. Decide whether `effective` and `superseded` are
inclusive, and test the boundary. A policy that is effective on 1 January must
be retrievable on 1 January.

### 2.5 Structure

| Field | Example | Why |
|---|---|---|
| `section_path` | `["Incident Severity", "SEV1 Response"]` | hierarchical context |
| `section` | `SEV1 Response` | display and filter |
| `heading_level` | `2` | structure-aware chunking |
| `parent_chunk_id` | `acme-policy#00` | parent-child retrieval (34d) |

The path is not decoration. It is the cheapest contextual prefix you can add,
and it powers filters such as "only the Data Retention section".

### 2.6 Document type and business metadata

| Field | Example | Why |
|---|---|---|
| `doc_type` | `policy`, `runbook`, `ticket` | route queries and parsers |
| `department` | `security`, `sre` | scoping |
| `owner` | `security-team` | escalation and freshness |
| `language` | `en` | analyzer and OCR language |
| `tags` | `["retention", "audit"]` | lightweight facets |

Every extra field is a maintenance cost. Add fields because a query or a policy
needs them, not because they are easy to extract.

## 3. The metadata contract

Metadata without validation is a suggestion. The lab defines 14 fields and a
validator:

```
chunk_id, doc_id, tenant, source, doc_type, effective, superseded,
roles, classification, section_path, section, chunk_index, token_count, text_hash
```

Validated rules:

- required fields are present and non-empty;
- `tenant` matches `^[a-z][a-z0-9-]{2,31}$`;
- `doc_type` is in a closed enum;
- `effective` and `superseded` parse as ISO dates;
- `roles` is a non-empty list of non-empty strings;
- `section_path` is a non-empty list of strings;
- `chunk_index` is a non-negative integer;
- `text_hash` is 64 lowercase hexadecimal characters.

Measured validation results:

| Broken example | Errors |
|---|---:|
| missing tenant | 1 (`tenant is required`) |
| `doc_type = "memo"` | 1 (`doc_type must be one of [...]`) |
| `effective = "2025-13-40"` | 1 (`effective must be an ISO date string`) |
| empty roles | 2 (`roles is required`, list rule) |
| `text_hash = "abc"` | 1 (`text_hash must be a 64-character ... digest`) |

All 20 lab chunks pass validation. In production, validation failure should
quarantine the chunk, not index it with nulls. A null tenant is worse than a
missing document: it can silently appear in every tenant's results or disappear
from all of them.

### 3.1 Schema evolution

Add `schema_version` and `pipeline_version` before you need them. When the
contract changes:

1. bump the schema version;
2. write a migration for existing chunks;
3. re-index or dual-write;
4. keep the old index readable until the migration passes.

Do not change the meaning of a field in place. `effective` changing from a date
to a timestamp silently breaks every filter.

### 3.2 Where metadata comes from

- **Parser:** headings, section paths, page numbers, tables.
- **File system / CMS:** owner, source, created/modified dates, doc type.
- **Identity provider:** tenant, roles, groups, classification.
- **Content extraction:** dates, IDs, amounts, entities, language.
- **Human curation:** corrections, tags, retention class.

Content-extracted metadata is the least reliable. A regex that finds a date in
prose is not the same as the document's effective date. Prefer authoritative
systems for compliance fields; use extraction only for hints.

## 4. Tenant, permissions, and security

### 4.1 Tenant isolation

Tenant is a hard boundary, not a ranking hint. Every query must carry a tenant
and every candidate set must be filtered by it. The lab's unfiltered baseline
demonstrates the failure:

- query `audit-globex` top-1 is `acme-policy#04`;
- query `eu-globex` top-1 is `acme-policy#00`;
- query `privileged-initech` top-1 is `acme-policy#08`.

Three of fourteen queries leak another tenant's chunk into the top position.
In a real system that is a data breach, even if the text is similar.

Mitigations, in order of strength:

1. Physically separate indexes per tenant (strongest, highest cost).
2. Partition the index by tenant and enforce the partition at query time.
3. Pre-filter the candidate set by tenant before scoring.
4. Post-filter results and never return a chunk whose tenant differs.

Do not rely on (4) alone. It wastes candidate slots, can leak counts or timing,
and fails open if the filter is forgotten on a new endpoint.

### 4.2 Roles and ACLs

The lab uses role intersection:

```
allowed = bool(set(chunk.roles) & set(query.roles))
```

This is coarse but sufficient to show the failure. `sev2-escalation` in the
unfiltered baseline returns `acme-runbook#00`, a runbook restricted to
`sre`/`admin`, for a `support` query. That is a role leak.

Production concerns:

- roles change more often than documents; store `acl_version`;
- group membership should be resolved at query time, not baked into the chunk;
- deny by default when the role set is empty or unknown;
- audit every denied request;
- test with a user who has no roles and a user with all roles.

### 4.3 Classification and PII

`classification` drives handling, not ranking:

- `public`: can be cited broadly;
- `internal`: tenant members;
- `confidential`: named roles plus audit;
- `restricted`: human approval.

If OCR or extraction pulls PII into chunk text, the metadata must mark it so the
retention and redaction jobs can find it. A contextual prefix that repeats PII
increases the blast radius; treat prefixes as document content.

## 5. Dates and document lifecycle

### 5.1 Effective windows

The lab's predicate:

```
effective <= as_of and (superseded is None or superseded >= as_of)
```

This supports point-in-time questions:

- `sev1-old` at `2023-06-01` returns the 2023 policy (`2 hours`), not the 2025
  policy (`15 minutes`);
- the same query at `2025-06-01` returns the current policy.

The unfiltered baseline at `2023-06-01` returns `acme-policy#00`, the 2025
policy, because it has no date filter. That is a "not yet effective" violation,
counted separately from tenant and role leaks.

### 5.2 Inclusive boundaries

Decide and test:

- is a document effective on its `effective` date? (usually yes);
- is it still valid on its `superseded` date? (usually yes, then invalid the
  next day);
- what timezone is midnight?
- do amendments inherit the parent's window or define their own?

A one-day boundary bug is invisible in casual testing and fatal in compliance.

### 5.3 Versions and tombstones

When a document is replaced:

- keep the old chunks with `superseded`;
- index the new chunks with `effective`;
- do not delete history unless retention policy requires it;
- tombstone deletions explicitly so a stale cache cannot resurrect them.

A search for "the policy in force on date X" must be answerable without a
database restore.

## 6. Document type and section paths

### 6.1 Why doc type matters

`policy`, `runbook`, `ticket`, and `faq` answer different questions:

- a policy states rules and dates;
- a runbook states procedures and rotations;
- a ticket states a one-off exception;
- an FAQ states a simplified explanation.

The lab filters `privileged-initech` to `ticket`, `sev1-limit` to `policy`, and
`oncall-handoff` to any type. The unanswerable example filters to `runbook` and
finds zero candidates for "SEV1 response limit": the runbook pages people, it
does not state the limit. Zero candidates is the correct outcome and an
abstention signal, not a reason to drop the filter.

### 6.2 Section paths as free context

A heading path is a compact, human-authored description of the chunk:

```
["Incident Severity", "SEV2 Response"]
```

It tells the reader (and the retriever) that "The limit is 60 minutes" is about
SEV2, not SEV1. The lab's structured variant prefixes this path and jumps from
11/14 to 14/14 correct, with MRR 0.667 to 0.964. That is the cheapest enrichment
in the entire topic.

### 6.3 Structure drift

Heading paths change when:

- the parser changes (34a);
- the author renames a section;
- the document is converted from DOCX to PDF;
- boilerplate removal deletes a heading.

Version the parser and store the raw heading text. Do not assume `section_path`
is stable across re-ingests; use it for retrieval, not as a primary key.

## 7. Contextual prefixes

### 7.1 The Anthropic pattern

Anthropic's contextual retrieval prepends a short, chunk-specific context before
embedding:

```
<context>
This chunk is from ACME's incident severity policy, section "SEV2 Response".
It states the response-time target for SEV2 incidents.
</context>
<chunk>
The limit is 60 minutes.
</chunk>
```

The context is generated by an LLM that sees the whole document and the chunk.
It disambiguates pronouns, situates the chunk in the document, and adds terms
that the chunk itself lacks. Anthropic reports reducing failed retrievals by 49%
with contextual embeddings, and by 67% when combined with contextual BM25.

Those numbers are a vendor benchmark on their corpus. They are a reason to test
the pattern, not a guarantee.

### 7.2 Why it helps retrieval

A chunk is often lexically incomplete:

- "It goes to the Director of SRE." - what is "it"?
- "They are kept for 7 years." - what is "they"?
- "The limit is 60 minutes." - which limit?

A heading path fixes some of this. A contextual prefix can fix more:

```
ACME Incident and Data Policy (policy, tenant acme, effective 2025-01-01).
Section: Incident Severity > SEV2 Response. Key terms: 60 minutes.
```

Now the chunk contains `SEV2`, `response`, `policy`, and `60 minutes`, so a query
about the SEV2 limit can match it.

### 7.3 The lab generator

`build_context` is deterministic:

1. document title, type, tenant, effective date;
2. section path;
3. optional sibling headings;
4. key terms extracted from the body (severities, durations, AES, regions).

Sample:

```
raw        ( 5 tokens): The limit is 60 minutes.
structured (16 tokens): [ACME Incident and Data Policy > Incident Severity > SEV2 Response]
                       The limit is 60 minutes.
context    (20 tokens): ACME Incident and Data Policy (policy, tenant acme,
                       effective 2025-01-01). Section: Incident Severity >
                       SEV2 Response. Key terms: 60 minutes.
contextual (25 tokens): <context>
                       The limit is 60 minutes.
```

This is not an LLM. It cannot resolve "it" from world knowledge, infer an owner,
or paraphrase. It can only expose fields the ingest pipeline already has. That is
enough to measure the mechanics: added tokens, added match terms, and the
retrieval delta.

### 7.4 Measured retrieval effect

Pre-filter, 14 queries, 3 results:

| variant | correct | MRR | mean tokens/chunk |
|---|---:|---:|---:|
| raw body | 11/14 | 0.667 | 5.8 |
| structured (title + path) | 14/14 | 0.964 | 15.6 |
| contextual (context + body) | 14/14 | 0.964 | 23.2 |
| contextual + sibling headings | 14/14 | 0.893 | 25.4 |

Three findings:

1. **Structure is the big win.** The heading path alone fixes the pronoun-only
   chunks (SEV2 limit, application logs, US region, on-call handoff).
2. **Contextual parity on structured docs.** Once the path is present, the
   generated context adds no retrieval accuracy on this corpus. It costs 7.6
   tokens per chunk (23.2 vs 15.6).
3. **Sibling headings pollute.** Adding "Related sections: SEV1 Response,
   Escalation" to the SEV2 chunk injects other sections' terms, and vice versa.
   Correctness stays 14/14 but MRR drops from 0.964 to 0.893 because the wrong
   sibling sometimes ranks first.

Finding 3 is the most useful. A context generator that guesses related material
can hurt ranking even when every sentence is true. Context is not free; it
changes the term distribution.

### 7.5 When contextual prefixes earn their cost

Use them when:

- chunks are lexically incomplete (pronouns, ellipsis, tables, transcripts);
- the source has no reliable headings;
- the embedding model benefits from explicit situation (domain-specific terms);
- retrieval failures are dominated by ambiguity, not by missing documents;
- you can cache generated contexts and re-use them across re-ingests.

Skip them when:

- headings already carry the section signal;
- the corpus is small and filters already narrow the candidates;
- the added tokens push chunks past the embedding model's effective window;
- the LLM cost or latency dominates the ingest budget;
- a hallucinated context would be worse than no context.

### 7.6 Prompt design for a real LLM

A production prompt should:

- include the full document (or a large window) and the chunk;
- ask for 1-2 sentences, not a summary of the chunk;
- forbid facts not present in the document;
- mention the document title, section, and purpose;
- avoid repeating the chunk verbatim;
- cap output tokens (50-100);
- return plain text, not JSON, unless you need fields;
- be versioned and stored with the chunk.

Example instruction:

```
You are situating a chunk for a search index. Given the document and the chunk,
write one short sentence that explains what the chunk is about, which section it
belongs to, and any entity it refers to. Do not add facts that are not in the
document. Do not repeat the chunk. Maximum 40 words.
```

Evaluate the generator separately:

- hallucination rate (claims not supported by the document);
- pronoun resolution accuracy;
- token length distribution;
- retrieval delta with and without the prefix;
- cost per 1,000 chunks.

### 7.7 Cost and caching

The lab's cost model for 100,000 chunks:

- 2,000 document tokens per call;
- 6 chunk tokens;
- 100 prompt tokens;
- 17 output context tokens;
- $3/M input tokens, $15/M output tokens.

Results:

| Path | Cost |
|---|---:|
| uncached | $657 |
| prompt-cached document prefix | $117 |
| generated context tokens | 1,700,000 |

The output tokens are only 1.7M; the input document dominates. Prompt caching is
the difference between a $657 job and a $117 job. Cache the document prefix, and
cache the generated context by `(text_hash, document_version, prompt_version)` so
an unchanged chunk is never re-contextualized.

Prices are parameters, not a quote. The model also ignores retries, cache writes,
rate limits, and human review of hallucinated contexts.

### 7.8 Context is not metadata

A contextual prefix is text that goes into the embedding. Metadata is structured
data that goes into filters and citations. Do not blur them:

- tenant, roles, dates belong in metadata, not in a sentence;
- "this is the 2025 policy" can appear in both;
- a filter must never parse the context string;
- a citation must point to the source, not to the generated context.

Keeping them separate lets you change the context generator without changing the
security model.

## 8. Enrichment feeds filtering (topic 33)

### 8.1 Three placements

The lab compares:

1. **Unfiltered:** rank all chunks, return top 3.
2. **Post-filter:** rank all, take top 2, then drop disallowed chunks.
3. **Overscan then filter:** rank top 8, filter, return top 3.
4. **Pre-filter:** filter the candidate set, then rank, return top 3.

### 8.2 Measured results

| strategy | correct | MRR | scope violations | leaks | future | avg returned | avg scanned |
|---|---:|---:|---:|---:|---:|---:|---:|
| unfiltered | 9/14 | 0.452 | 5 | 3 | 1 | 3.0 | 3.0 |
| post-filter (k=2) | 8/14 | 0.500 | 0 | 0 | 0 | 1.4 | 2.0 |
| overscan-filter (8) | 10/14 | 0.643 | 0 | 0 | 0 | 2.4 | 8.0 |
| pre-filter raw | 11/14 | 0.667 | 0 | 0 | 0 | 2.9 | 8.3 |
| pre-filter structured | 14/14 | 0.964 | 0 | 0 | 0 | 2.9 | 8.3 |
| pre-filter contextual | 14/14 | 0.964 | 0 | 0 | 0 | 2.9 | 8.3 |

Reading the table:

**Unfiltered** returns the right answer 9 times and violates scope 5 times:
3 tenant leaks, 1 role leak, 1 not-yet-effective result. It looks decent on
accuracy and is unacceptable on security.

**Post-filter (k=2)** eliminates violations but returns only 1.4 chunks on
average and drops to 8/14 correct. The candidate slots were spent on chunks the
user cannot see. This is the classic "filter after ANN" failure: recall collapses
when the filter is selective.

**Overscan (8)** recovers to 10/14 by scanning more candidates, at 8 scans per
query. It is a patch, not a design.

**Pre-filter raw** reaches 11/14 with 8.3 scans: it never wastes a slot, but the
raw chunk text is lexically incomplete.

**Pre-filter structured/contextual** reaches 14/14. The filter is not the only
fix; the chunk text has to carry the terms the query uses.

### 8.3 Selectivity and scan budget

The candidate counts in the lab:

| query group | candidates |
|---|---:|
| acme policy (current) | 10 |
| acme policy + runbook | 13 |
| globex policy | 3 |
| acme 2023 policy | 2 |
| initech ticket | 2 |
| acme runbook for a policy question | 0 |

A selective filter (2 candidates) is cheap to scan but leaves little room for
ranking errors. A broad filter (13 candidates) gives the ranker more choices but
costs more. Pre-filtering makes the cost explicit: you scan every allowed chunk.

In a vector index, pre-filtering may require a filtered ANN search or an exact
scan. Topic 33 covers the selectivity budget: at high selectivity, post-filtering
fails; at low selectivity, pre-filtering is cheap. The right choice depends on
the filter, not on taste.

### 8.4 Post-filtering is a security smell

Even when post-filtering returns no leaks, it:

- spends top-k slots on invisible chunks;
- can reveal the existence or count of other tenants' documents through result
  counts or latency;
- fails open if a new endpoint forgets the filter;
- makes recall depend on how many disallowed chunks happen to rank high.

Prefer pre-filtering or physical partition. If you must post-filter, overscan and
then enforce a hard assertion that every returned chunk passes the predicate.

### 8.5 Filter composition

The lab predicate composes four independent checks:

```
tenant == query.tenant
AND roles intersect
AND effective <= as_of
AND (superseded is null OR superseded >= as_of)
AND (doc_type is null OR doc_type == query.doc_type)
```

Order matters for performance, not semantics: tenant first (most selective),
then roles, then dates, then type. Push the cheapest, most selective predicates
into the index. In SQL, this is a `WHERE` clause on indexed columns; in a vector
store, it is a filter expression evaluated before or during ANN.

### 8.6 Empty candidate sets

`sev1-runbook-miss` filters to `doc_type=runbook` and finds 0 candidates. That is
correct: the runbook does not state the SEV1 limit. The system should abstain or
say "not found in the runbook", not silently drop the doc-type filter and answer
from a policy.

An empty filtered set is a feature. It tells the abstention layer (34f) that the
scope has no evidence.

## 9. Enrichment feeds citations (topic 34)

A citation needs:

- a stable chunk ID;
- the source URI;
- the section path and page/box if available;
- the text hash of the cited text;
- the document version and effective date.

With metadata, a citation can render as:

```
[ACME Incident and Data Policy, section "SEV2 Response", effective 2025-01-01]
The limit is 60 minutes.
```

Without metadata, it renders as "a document somewhere". The lab's `Chunk`
carries all of these fields, and `text_hash` lets a verifier detect that the
cited text changed.

### 9.1 Grounding across versions

If the answer cites the 2025 policy, the citation must not resolve to the 2023
archive. Store `doc_id`, `effective`, and `superseded` on the citation. A
point-in-time answer can then show both the rule and the version.

### 9.2 Citations and contextual prefixes

Cite the **body**, not the generated context. The context is a retrieval aid; it
may contain a paraphrase or a hallucination. The body is the evidence. The lab's
`raw_text()` is the citation target; `contextual_text()` is the retrieval text.

## 10. Enrichment feeds abstention (topic 34f)

Abstention needs signals:

- no candidate passed the filter;
- candidates exist but none contain the answer;
- the best candidate has low confidence;
- the source is stale or low quality (34b);
- the question requires a document type that is absent.

The lab provides the first signal directly (`missing_pool == []`) and the second
through `answer-bearing` counts. In production, store these signals with the
query trace so the abstention decision is explainable.

## 11. The lab architecture

### 11.1 Corpus

Five documents:

| doc_id | tenant | type | effective | roles |
|---|---|---|---|---|
| acme-policy | acme | policy | 2025-01-01 | support, sre, admin |
| acme-policy-old | acme | policy | 2023-01-01 (superseded 2024-12-31) | support, sre, admin |
| globex-policy | globex | policy | 2024-06-01 | support, admin |
| acme-runbook | acme | runbook | 2025-03-15 | sre, admin |
| initech-ticket | initech | ticket | 2025-02-10 | support, admin |

Twenty sections, deliberately pronoun-heavy:

- "The limit is 15 minutes." / "The limit is 60 minutes."
- "It goes to the Director of SRE."
- "They are kept for 7 years." / "They are kept for 90 days."
- "It stays in Frankfurt." / "It stays in Virginia."
- "It happens every Monday at 09:00 UTC."

The pronouns are the point: raw chunks lack the terms a query uses, so the
heading path and context have something to fix.

### 11.2 Enrichment

`enrich_document` creates one chunk per section and attaches the 14-field
metadata record. `enrich_corpus` flattens the documents.

`build_context` produces the prefix. `include_siblings` is off by default; the
lab turns it on for one comparison to measure pollution.

### 11.3 Retrieval

`BM25` is the same small implementation used in 34a/34b. It is a proxy for the
lexical half of hybrid search. The lab does not implement dense embeddings, so
the contextual-prefix effect is measured on term matching, not on vector
geometry. A real contextual-embedding experiment should repeat this with the
actual embedding model.

`evaluate_strategy` implements the four placements and records:

- correct at top-1 (expected doc and answer in the body);
- MRR over the returned list;
- scope violations, split into tenant/role/date/type;
- average returned and scanned counts.

### 11.4 Tests

31 tests cover:

- corpus shape and chunk IDs;
- metadata schema and validation failures;
- context generation and sibling option;
- text variants and token growth;
- the filter predicate and scope violation labels;
- candidate counts for every query group;
- BM25 ranking;
- all four retrieval placements;
- contextual parity and sibling pollution;
- cost model scaling;
- end-to-end invariants.

Run:

```
cd phase-04-rag-production/topic-34c-metadata-enrichment/implementation
python -m pytest -q test_enrich_lab.py
python enrich_lab.py
```

Expected: `31 passed`, exit code 0.

## 12. Failure modes and mitigations

### 12.1 Missing tenant

Symptom: a chunk is visible to every tenant or to none.
Mitigation: required field, validation, default deny, physical partition where
possible, tests with a two-tenant fixture.

### 12.2 Wrong tenant from a join

Symptom: chunks inherit the tenant of the uploader, not the document owner.
Mitigation: derive tenant from the authoritative document record, not from the
session; assert at index time; audit cross-tenant joins.

### 12.3 Role drift

Symptom: a user gains a role but cannot see new documents until re-ingest.
Mitigation: resolve group membership at query time; store role names, not user
IDs; version ACLs.

### 12.4 Date boundary bugs

Symptom: the old policy is returned the day after it is superseded, or the new
one is missing on its effective date.
Mitigation: inclusive/exclusive decisions documented and tested; UTC; explicit
timezone in the source.

### 12.5 Missing effective date

Symptom: all documents look current; point-in-time queries are impossible.
Mitigation: require a date for policy-like types; fall back to file modification
time only as a last resort and flag it.

### 12.6 Section path drift

Symptom: citations point to a renamed section; filters return nothing.
Mitigation: store the raw heading and the parser version; treat the path as
descriptive, not as a key.

### 12.7 Context hallucination

Symptom: the prefix says "effective 2024" when the document says 2025; the
embedding now carries a false fact.
Mitigation: constrain the prompt, verify dates/IDs against metadata, reject
contexts with unsupported numbers, store the generator version.

### 12.8 Context pollution

Symptom: adding related sections improves recall but lowers MRR; the wrong
sibling ranks first.
Mitigation: measure MRR, not just recall; include siblings only when the chunk
is pronoun-heavy; weight the body above the context if the engine supports it.

### 12.9 Prefix token bloat

Symptom: chunks exceed the embedding window; cost rises without retrieval gain.
Mitigation: cap context tokens; measure delta per token; drop low-value fields;
cache and re-use.

### 12.10 Stale context cache

Symptom: the document changed but the prefix is old; the chunk text and context
disagree.
Mitigation: key the cache on `text_hash` + document version + prompt version;
invalidate on parser or prompt change.

### 12.11 Filter selectivity collapse

Symptom: post-filter returns 0-1 results on narrow tenants.
Mitigation: pre-filter, partition, or overscan; measure recall at the real
selectivity, not on an unfiltered benchmark.

### 12.12 Metadata that lies

Symptom: `classification=public` on a confidential document; `doc_type=policy`
on a ticket.
Mitigation: authoritative source, human review for high-risk fields, sampled
audits, never infer compliance metadata from an LLM without verification.

### 12.13 Enrichment at query time

Symptom: every query calls an LLM to generate context; latency and cost explode.
Mitigation: enrich at ingest, cache, version. Query-time enrichment is only for
query rewriting (32), not chunk context.

## 13. Production architecture

### 13.1 Ingest stages

```
parse (34a) -> structure -> chunk (29) -> metadata extraction -> validation
  -> contextual prefix (optional, cached) -> embed -> index
  -> provenance store
```

Metadata extraction and validation should be a separate, testable stage. Do not
bury tenant/date logic inside a parser.

### 13.2 Storage layout

Option A: one table/index per tenant.

- strongest isolation;
- simplest filters;
- more operational overhead;
- cross-tenant analytics is hard.

Option B: shared index with tenant partition key.

- efficient;
- requires discipline;
- one missing predicate is a breach.

Option C: shared index, tenant in metadata, mandatory query middleware.

- easiest to start;
- weakest guarantee;
- use only with a hard assertion layer and tests.

### 13.3 Indexing

- index tenant, doc_type, effective, superseded, and roles;
- store section_path as an array or a normalized path;
- store text_hash for dedupe and drift;
- keep the body and the contextual text separately; embed the contextual text,
  cite the body;
- keep a raw metadata JSON blob for forward compatibility.

### 13.4 Enrichment pipeline

- run context generation only for chunks that need it (pronoun-heavy, no path);
- batch requests; cap output tokens;
- validate generated context (length, no new numbers, no new entities);
- cache by content hash;
- sample and review;
- record cost per 1,000 chunks.

### 13.5 Access control

- enforce tenant at the storage layer if possible;
- pass roles from the identity provider, not the client;
- deny by default;
- log the filter predicate with each query;
- test with synthetic tenants and roles in CI.

### 13.6 Observability

Track:

- chunks with missing/invalid metadata (should be zero);
- filter selectivity per query (candidates / total);
- empty-result rate by tenant and doc type;
- cross-tenant assertion failures (should be zero);
- context tokens per chunk and enrichment cost;
- retrieval metrics with and without contextual prefixes;
- stale-cache hits after document updates.

### 13.7 Re-enrichment

When metadata or context logic changes:

1. version the pipeline;
2. re-enrich a sample;
3. compare retrieval and scope metrics;
4. backfill in the background;
5. keep the old index until the new one passes.

Do not re-enrich everything in place without a rollback path.

## 14. Production checklist

### 14.1 Schema

- [ ] Required fields are enforced at write time.
- [ ] Tenant, doc type, dates, roles, and hash have validators.
- [ ] `schema_version` and `pipeline_version` exist.
- [ ] Unknown fields are preserved or rejected deliberately.
- [ ] Metadata is serializable (JSON) and queryable.

### 14.2 Security

- [ ] Tenant is mandatory on every chunk and every query.
- [ ] Roles are resolved from the identity provider.
- [ ] Default deny for missing roles/tenant.
- [ ] Pre-filter or physical partition, not post-filter alone.
- [ ] Cross-tenant tests run in CI.
- [ ] Classification and PII are marked and handled.

### 14.3 Dates

- [ ] Effective and superseded are ISO dates/timestamps.
- [ ] Inclusive boundaries are documented and tested.
- [ ] Timezone is explicit.
- [ ] Old versions are retained as history, not deleted.
- [ ] Point-in-time queries return the right version.

### 14.4 Structure and context

- [ ] Section paths come from the parser, with parser version.
- [ ] Chunk IDs are stable across unchanged re-ingests.
- [ ] Contextual prefixes are optional and measured.
- [ ] Context tokens are capped.
- [ ] Context hallucination checks exist.
- [ ] Sibling/related context is tested for pollution.
- [ ] Body and context are stored separately; citations use the body.

### 14.5 Operations

- [ ] Enrichment happens at ingest, not query time.
- [ ] Context generation is cached by content hash.
- [ ] Cost per 1,000 chunks is monitored.
- [ ] Empty filtered sets route to abstention.
- [ ] Re-enrichment is versioned and reversible.
- [ ] Retrieval is evaluated with filters at realistic selectivity.

## 15. How this lands in Project 1

Project 1 already has chunks, citations, and abstention. Topic 34c adds the
metadata layer that connects them.

### 15.1 Chunk model

Add to the chunk record:

```
tenant, source_uri, doc_type, effective, superseded, roles,
classification, section_path, chunk_index, text_hash,
schema_version, pipeline_version
```

Keep the body and the contextual text separate:

```
body: str
context: str | None
embedding_text: str  # context + body, used at embed time
```

### 15.2 Retrieval

- Build the filter predicate once and reuse it for every retriever (BM25, dense,
  hybrid).
- Apply the filter before scoring; if the vector store requires post-filter,
  overscan and assert.
- Return the metadata with each hit so citations can render.
- If the filtered set is empty, return an abstention signal, not an unfiltered
  answer.

### 15.3 Citations

`src/sourceline/domain/citations.py` should carry:

- `doc_id`, `chunk_id`, `source_uri`;
- `section_path`, `effective`, `superseded`;
- `text_hash`;
- the quoted body span.

A citation verifier can then re-open the source and check the hash.

### 15.4 Abstention

`src/sourceline/domain/abstention.py` should treat:

- empty filtered candidate set -> `NO_EVIDENCE`;
- candidates but no answer-bearing chunk -> `NO_ANSWER`;
- stale/superseded source -> `STALE_EVIDENCE`;
- low OCR confidence (34b) -> `LOW_QUALITY_SOURCE`.

### 15.5 Ingest order

```
parse -> structure -> chunk -> metadata -> validate -> context -> embed -> index
```

If validation fails, quarantine. Do not index partial metadata and hope the query
layer fills it in.

## 16. Exercises

### Exercise 1 - Add a schema version

Add `schema_version` and `pipeline_version` to the metadata record and validator.
Re-run the tests.

Expected outcome: 16 fields, validation still 20/20, and a test that rejects an
unknown schema version.

### Exercise 2 - Add classification filtering

Add `classification` to `QueryContext` and require `internal` or `public` for a
`support` role. Add a confidential runbook and prove it is excluded.

Expected outcome: candidate counts drop for the support queries; `sre` still sees
the runbook; a test asserts no confidential chunk for support.

### Exercise 3 - Vary post-filter depth

Run the post-filter with k = 1, 2, 3, 5, 8. Plot correct answers and average
returned.

Expected outcome: recall rises with k, but so does the number of scanned
disallowed chunks. At k=8, post-filter approaches overscan but still spends slots
on invisible content.

### Exercise 4 - Duplicate bodies across tenants

Add a third tenant with the same "privileged access" body. Prove that neither
tenant sees the other's chunk and that the answers are identical but the
citations differ.

Expected outcome: tenant isolation is independent of text similarity; a test
asserts `tenant` on every returned chunk.

### Exercise 5 - Date boundaries

Test `as_of` on the effective date, the day before, the superseded date, and the
day after. Decide inclusive/exclusive semantics and encode them in tests.

Expected outcome: no off-by-one; a table of expected doc IDs per date.

### Exercise 6 - Ablate the context

Generate four variants: path only, title + path, path + key terms, full context.
Measure correct, MRR, and tokens.

Expected outcome: path is the biggest win; title/key terms add little on this
corpus; full context costs the most. This is the evidence you need to justify
the generator.

### Exercise 7 - Re-enrichment cost

Assume 30% of chunks change each month. Extend `enrichment_cost` to include
re-enrichment over 12 months with prompt caching and a context cache. Compare
with full re-enrichment.

Expected outcome: content-hash caching dominates; prompt caching helps the first
pass, context caching helps every subsequent pass.

### Exercise 8 - Real LLM context

Replace `build_context` with a call to a local model or an API, using the prompt
in section 7.6. Measure:

- hallucination rate on 50 chunks;
- token length;
- retrieval delta;
- cost.

Expected outcome: a more fluent context, but also a new failure mode. Do not
ship it without the validation in section 12.7.

## 17. Syllabus mapping

| Syllabus item | Where it is covered | Evidence |
|---|---|---|
| What to attach: source, date, tenant/permissions, section/headings, doc type | Sections 2, 3, 4, 5, 6 | 14-field schema, 20/20 valid, sample metadata printed |
| Contextual prefixes: LLM-generated chunk context before embedding (Anthropic pattern) | Section 7; `build_context` | 5.8 -> 23.2 mean tokens; 11/14 -> 14/14 correct; cost $657 vs $117 cached |
| Enrichment feeds filtering (33) and citations (34) - ingest decides what retrieval can use | Sections 8, 9, 10 | unfiltered 9/14 with 5 scope violations; pre-filter 14/14 with 0 |
| Exercise: enrich one document set and prove a filtered query respects the new fields | Sections 8, 14, 16 | `audit-globex` candidates all globex; `sev1-old` returns only the 2023 policy; unanswerable runbook query has 0 candidates |

Done-when check:

- [x] Chunks carry tenant/source/date/section/doc-type metadata.
- [x] Filtered search returns correctly scoped results because of it.
- [x] Contextual prefixes are implemented and measured.
- [x] Enrichment is connected to filtering, citations, and abstention.

## 18. Sources and what was taken from each

### Anthropic - contextual retrieval

Source: https://www.anthropic.com/engineering/contextual-retrieval

Used for:

- the contextual-prefix pattern: prepend a short chunk-specific context before
  embedding;
- the ingredients of a good context: document title, section, entities, purpose;
- the reported retrieval-failure reductions (49%, and 67% with contextual
  embeddings plus contextual BM25);
- the cost/latency trade-off and the role of prompt caching;
- the warning that the context must be generated from the document, not invented.

The lab's `build_context` is a deterministic subset of this pattern: it uses the
title, type, date, section path, and key terms. It deliberately does not call an
LLM, and the notes separate the measured mechanics from the vendor benchmark.

### ParadeDB - hybrid search in PostgreSQL, the missing manual

Source: https://www.paradedb.com/blog/hybrid-search-in-postgresql-the-missing-manual

Used for:

- the idea that filters and ranking are one query plan, not two independent
  steps;
- pre-filter vs post-filter behavior and the cost of each;
- combining lexical and vector scores in a single engine;
- the practical warning that selective filters change recall and latency;
- the value of keeping metadata in the same store as the index.

The lab implements the filter placement comparison in pure Python with BM25. It
does not reproduce ParadeDB's SQL or its vector index; it isolates the placement
decision.

### Topic 33 - metadata filtering

Used for:

- the selectivity budget and the post-filter recall collapse;
- the distinction between pre-filter, post-filter, and overscan;
- the SQL/JSON predicate shape that the lab's `allowed` function mirrors.

### Topic 34 - citations and grounding

Used for:

- the fields a citation needs: doc_id, chunk_id, section, text hash;
- the rule that citations point to the body, not the generated context;
- the connection between missing evidence and abstention.

### Topic 34f - Self-RAG (forward reference)

Used for:

- the idea that an empty filtered candidate set is a designed abstention signal;
- the distinction between "no evidence" and "bad answer".

### Topic 29 - chunking

Used for:

- chunk IDs and section boundaries;
- the rule that chunking and metadata are one ingest decision.

### The implementation

`implementation/enrich_lab.py` is the source of every measured number in this
note. If you change the corpus, context generator, filter, or retrieval
strategy, re-run the lab and update sections 3, 7, 8, and 11.

## 19. One-paragraph summary

Metadata enrichment is how ingest decides what retrieval can do later. Attach
identity, source, tenant, roles, dates, document type, and section path to every
chunk, validate the schema, and enforce tenant/role/date filters before scoring.
The lab shows the stakes: unfiltered retrieval answers 9 of 14 questions but
commits 5 scope violations, including 3 cross-tenant leaks; post-filtering
removes the leaks but returns only 1.4 chunks per query and drops to 8 of 14;
pre-filtering with structured chunks reaches 14 of 14. Contextual prefixes add
situating text before embedding: 5.8 body tokens become 23.2 contextual tokens,
costing about $657 per 100k chunks uncached ($117 with prompt caching). On this
structured corpus the heading path already captures the gain (14/14, MRR 0.964),
and adding sibling headings actually lowers MRR to 0.893 by injecting other
sections' terms. The lesson is not "always add context" or "never add context";
it is to attach the fields retrieval needs, measure the prefix on your own
corpus, and keep the body as the citation target.
