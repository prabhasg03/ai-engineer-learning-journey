# Topic 34g - Graph RAG

> Phase 4, topic 34g. Before: 26 (the plain RAG pipeline), 30 (retrieval
> quality), 34 (citations). Sources: "From Local to Global: A Graph RAG
> Approach to Query-Focused Summarization" (Edge et al., Microsoft Research,
> arXiv:2404.16130) and the `microsoft/graphrag` repository. The syllabus notes
> that the repo is largely in maintenance mode: read it for patterns, build
> small.
> Lab: `implementation/graphrag_lab.py`, tests:
> `implementation/test_graphrag_lab.py`, recorded run:
> `implementation/graphrag_lab_cmd_output.txt`.
>
> The lab is offline and deterministic. Extraction is a gazetteer plus cue
> phrases, not an LLM. Community detection is greedy modularity, not Leiden.
> Summaries are templates, not generated prose. The point is the retrieval
> architecture and its cost shape, not a reproduction of the paper's indexing
> pipeline.

## 1. Why a graph?

### 1.1 The multi-hop failure

Vector and lexical retrieval both score a passage against a query. That works
when the answer is *in* one passage. It fails when the answer requires joining
two passages through an entity that the query never names:

```
Which team owns the system that stores audit logs?
```

The corpus says:

```
The Ledger database stores audit logs.
The Ledger database is owned by the Data Platform team.
```

No single sentence contains both "audit logs" and "Data Platform team". A
top-1 retriever returns the first sentence and stops. A top-3 retriever may
return both, but only if the second sentence ranks highly enough, and the
generator then has to notice the join on its own. The lab measures both:

| Retrieval | Multi-hop correct |
|---|---:|
| BM25 top-1 | 0/9 |
| BM25 top-3 context | 0/9 |
| BM25 top-6 context | 2/9 |
| Graph local search | 9/9 |

The top-6 number is the honest one: more context does recover some multi-hop
questions. But it recovers them by accident, it grows the prompt, and it still
misses 6 of 9. The graph recovers them by construction: the path is the answer.

### 1.2 The global synthesis failure

A second failure is the opposite shape. The question is not "find the fact" but
"summarise across the corpus":

```
What are the main operational risks across the incidents?
How is ownership distributed across the teams?
Which policies govern customer data?
```

No passage contains the answer. The answer is an aggregation over many
passages. Top-k retrieval returns k fragments and the generator has to invent
the aggregation. If k is small, it misses evidence; if k is large, the prompt
explodes and the generator loses the thread.

GraphRAG's answer is to pre-compute community summaries at ingest time, then
map-reduce over them at query time. The lab implements a small version and
measures the cost: 278 summary tokens read per global query, 39-99 tokens in
the final answer.

### 1.3 The central claim

**A graph turns retrieval from "find a similar passage" into "find a path or a
summary".** That is a different index with different failure modes:

- it can answer questions no single passage answers;
- it can explain the answer as a path (which is a citation);
- it costs more to build, because extraction is per-sentence work;
- it fails silently when an edge is missing, because there is no fuzzy match to
  fall back on.

The lab's `sh-replication` query is the clean demonstration of the last point:
the corpus says "The Ledger database is replicated to the EU region", BM25 finds
that sentence, and the graph cannot answer because no `replicated_to` cue was
extracted. A missing edge is a hole, not a low score.

### 1.4 What a graph does not fix

- A corpus that does not contain the fact.
- An extraction model that misses relations.
- Ambiguous entity names ("Mercury" the planet vs the project).
- Temporal facts (who owned the service *last quarter*).
- Permission boundaries (the graph must be filtered per tenant before search).
- The cost of re-extracting when documents change.

Graph RAG is an additional index, not a replacement for text retrieval. The
production answer is almost always hybrid.

## 2. What Microsoft GraphRAG proposes

### 2.1 Ingest: entities, relations, claims

GraphRAG runs an LLM over each source chunk with an extraction prompt. The
prompt asks for:

- **entities**: name, type, description, optional aliases;
- **relationships**: source, target, description, weight/strength;
- **claims/covariates**: factual statements attached to entities (dates,
  quantities, statuses).

The outputs are deduplicated and merged into a graph. Entity resolution is a
hard sub-problem: the same team can appear as "Payments", "Payments team", and
"PAY". The paper's pipeline uses an LLM-assisted merge step; production systems
usually add embedding similarity and rules.

The lab replaces the LLM with a gazetteer and a cue table. That is a real
simplification: it cannot extract a relation the cue table does not know, which
is exactly the failure the lab demonstrates.

### 2.2 Communities and summaries

GraphRAG runs hierarchical community detection (Leiden) on the entity graph.
Each community gets an LLM-generated summary describing its entities and the
relationships among them. Summaries exist at multiple levels, from small
tight clusters to the whole graph.

The summary is the unit of global retrieval. Instead of retrieving passages,
global search retrieves community summaries and reduces over them. This is what
makes "what are the main themes?" answerable at all.

### 2.3 Local search

Local search is entity-centric:

1. Link the query to one or more entities.
2. Pull the entity's description, relationships, and claims.
3. Expand to neighbours (and optionally their neighbours).
4. Rank the collected facts against the query.
5. Generate an answer with citations back to the source chunks.

Local search is for fact lookup and short chains. It is cheap relative to
global search because it touches one neighbourhood, not the whole graph.

### 2.4 Global search

Global search is map-reduce:

1. Select a community level.
2. For each community summary, generate a partial answer to the query (map).
3. Rank partial answers by helpfulness.
4. Combine the top partial answers into a final answer (reduce).

The paper's motivation is query-focused summarization: questions whose answers
are distributed across the corpus. The cost is proportional to the number of
communities, which is why global search is the expensive mode.

### 2.5 Cost structure

The paper is explicit that indexing is expensive: every chunk goes through an
LLM for extraction, and every community goes through an LLM for summarization.
For a large corpus this can be hundreds or thousands of dollars before the
first query. The query-time cost is lower for local search and higher for
global search.

The lab's cost model mirrors the shape:

| Stage | Lab price | Real-world driver |
|---|---|---|
| Extraction | $0.0002/sentence | chunk count x extraction prompt tokens |
| Community summary | $0.0005/community | community count x summary prompt tokens |
| Local query | $0.0003 + generation | entity expansion + answer tokens |
| Global query | $0.0001/community + $0.0004 + generation | map over all summaries + reduce |

### 2.6 Repo status and what to take

The `microsoft/graphrag` repository is largely in maintenance mode as of the
syllabus's verification date. That does not make the pattern obsolete; it means
you should read the code for the shape of the pipeline rather than expect a
fast-moving dependency. The durable ideas are:

- extraction produces a typed graph with provenance;
- communities plus summaries make global questions tractable;
- local and global search are different query planners over the same index;
- the index is expensive, so build it only where the query mix justifies it.

## 3. The lab architecture

### 3.1 Corpus

Fourteen short documents, 52 sentences, covering services, systems, teams,
people, policies, and incidents:

| Group | Documents | Example facts |
|---|---|---|
| Services | 3 | Payments API, Billing Worker, Search API |
| Systems | 3 | Ledger database, Vector store, Invoice queue |
| Teams | 3 | Payments, Discovery, Data Platform |
| Policies | 3 | PCI, Audit, Data Retention |
| Incidents | 2 | Incident 1042, Incident 1043 |

The corpus is authored so that multi-hop chains cross document boundaries. That
is the point: the facts needed for one answer live in different files.

### 3.2 Graph schema

Nodes are canonical entity names with a type:

| Type | Count | Examples |
|---|---:|---|
| Team | 5 | Payments team, Discovery team, Data Platform team, Security team, Compliance team |
| Person | 4 | Dana Ruiz, Priya Nair, Sam Okafor, Marcus Webb |
| Service | 3 | Payments API, Billing Worker, Search API |
| System | 3 | Ledger database, Vector store, Invoice queue |
| Policy | 3 | PCI policy, Audit policy, Data Retention policy |
| Incident | 2 | Incident 1042, Incident 1043 |
| DataAsset | 3 | audit logs, embeddings, card data |

Edges are typed triples with provenance:

```python
@dataclass(frozen=True)
class Edge:
    subject: str
    relation: str
    object: str
    doc_id: str
    sentence: str
```

Relations: `owned_by`, `led_by`, `reports_to`, `depends_on`, `stores`,
`governed_by`, `applies_to`, `on_call_for`, `mitigated_by`, `root_cause`,
`handles`, `reads_from`.

Attributes are node properties that are not edges:

| Node | Attribute | Value |
|---|---|---|
| Ledger database | rpo | 4 hours |
| PCI policy | requirement | tokenization of card data |
| Audit policy | requirement | 7-year retention of audit logs |
| Data Retention policy | requirement | 90-day retention of application logs |
| Incident 1042 | kind | a latency regression in Payments API |
| Incident 1043 | kind | a stale embedding issue in Search API |

### 3.3 Extraction

Extraction is three passes over each sentence:

1. **Gazetteer mentions.** Find canonical entity names and aliases.
2. **Cue triples.** For each relation cue, take the nearest entity before and
   after the cue and emit a triple, reversing direction when the cue is active
   voice.
3. **Attributes and special cases.** RPO, requirement, incident kind, and the
   two root-cause phrasings.

The gazetteer has 24 entries but the graph has 23 nodes. `application logs` is
in the gazetteer and appears only inside a requirement value, so it never
becomes a node. That is a useful reminder: **the graph is a view over extracted
facts, not a copy of the entity list.**

### 3.4 Query mix

Sixteen queries:

| Kind | Count | Purpose |
|---|---:|---|
| multi-hop | 9 | chains of 2 hops, one alias-heavy paraphrase |
| single-hop | 4 | attribute lookup, on-call, replication gap |
| global | 3 | synthesis over communities |

The mix is deliberately weighted toward multi-hop, because that is where the
graph is supposed to earn its build cost. A realistic mix would have many more
single-hop questions, where BM25 is cheaper and just as good.

### 3.5 Fidelity to GraphRAG

| Paper | Lab | Why |
|---|---|---|
| LLM extraction | gazetteer + cues | deterministic, inspectable |
| LLM entity merge | alias table | small corpus, no ambiguity |
| Leiden communities | greedy modularity | 23 nodes, no hierarchy needed |
| LLM summaries | templates over edges | deterministic, no hallucination |
| LLM local answer | path rendering | isolates retrieval from generation |
| LLM map-reduce | fact selection + join | isolates retrieval from generation |
| vector + graph | BM25 + graph | stdlib only |

The substitutions change the absolute numbers, not the control flow. The lab is
a scale model of the architecture.

## 4. Extraction in detail

### 4.1 Gazetteer and alias resolution

```python
class Gazetteer:
    def __init__(self, specs):
        self.alias_to_name = {}
        for spec in specs:
            for alias in spec.aliases:
                self.alias_to_name[alias] = spec.name
        aliases = sorted(self.alias_to_name, key=lambda a: (-len(a), a))
        pattern = "|".join(re.escape(alias) for alias in aliases)
        self._regex = re.compile(rf"\b({pattern})\b", re.IGNORECASE)
```

Longest alias first matters. `pci` and `pci policy` both map to `PCI policy`;
the longer alternative must win at the same start position, or "PCI policy"
would be read as "PCI" followed by "policy". The same applies to `ledger` vs
`ledger database` and `audit logs` vs `audit log`.

Alias resolution is what makes the paraphrase query work:

```
Which team is accountable for the ledger that stores the audit trail?
```

`ledger` -> Ledger database, `audit trail` -> audit logs. BM25 sees neither
"audit trail" nor "accountable" in the corpus and fails. The graph links both
and walks the same two-hop path as the literal query.

### 4.2 Cue-based triples

```python
CUES = (
    (" owned by ", "owned_by", False),
    (" owns ", "owned_by", True),
    (" led by ", "led_by", False),
    (" leads ", "led_by", True),
    ...
)
```

`reversed=False` means the entity before the cue is the subject. For passive
voice:

```
Payments API is a service owned by the Payments team.
              ^^^^^^^^^^^^^^^^^^^^^^^^^
left = Payments API, right = Payments team -> (Payments API, owned_by, Payments team)
```

For active voice:

```
The Payments team owns Payments API.
                 ^^^^
left = Payments team, right = Payments API, reversed -> (Payments API, owned_by, Payments team)
```

Canonicalizing the direction is what lets both phrasings produce the same edge
and dedupe.

Using `" owned by "` rather than `" is owned by "` matters: the corpus says
"is a service owned by", so the longer cue would miss it. Cues should be the
smallest stable phrase, not a full grammatical template.

### 4.3 Reverse cues

Five relations have both directions in the corpus:

| Passive | Active | Relation |
|---|---|---|
| X is owned by Y | Y owns X | owned_by |
| X is led by Y | Y leads X | led_by |
| X is governed by Y | Y governs X | governed_by |

The `reversed` flag flips subject and object. Without it, half the corpus would
produce edges pointing the wrong way, and path search would walk from a team to
its service when the query asks the opposite.

### 4.4 Root-cause special cases

The corpus has two phrasings:

```
The root cause of Incident 1042 was the Ledger database.
A missing index in the Ledger database caused Incident 1042.
```

Both should produce `(Incident 1042, root_cause, Ledger database)`. The general
cue table cannot handle them because the subject and object are not adjacent to
a single verb in the same order. The lab special-cases the two patterns with
regexes, then canonicalizes both entities through the gazetteer.

This is honest about LLM extraction: a model would handle both phrasings and
many more. A cue table handles exactly what it was taught. The lab's coverage
number (36 of 52 sentences produce a triple) is a reminder that extraction is
never complete.

### 4.5 Attributes versus relations

An attribute is a property of one node, not a link between two:

```
The Ledger database has a recovery point objective of 4 hours.
```

Representing this as `(Ledger database, rpo, "4 hours")` would make "4 hours" a
node, which is wrong: it is a value, not an entity. The lab stores it in
`graph.attributes[node][name]`.

Attributes are used two ways:

- as an **answer**: "What is the RPO of the Ledger database?" -> `4 hours`;
- as a **filter**: "Which team owns the system with a 4-hour RPO?" -> start at
  the Ledger, then walk `owned_by`.

That second use is the one people forget. A number in a query is often a
selector, not the thing being asked for.

### 4.6 Dedupe and provenance

The graph dedupes on `(subject, relation, object)` and keeps the first
provenance. The first occurrence wins, which matters for the incident kind:

```
Incident 1042 was a latency regression in Payments API.   <- kind = latency regression
Incident 1042 was mitigated by Dana Ruiz.                 <- also matches "was ..."
```

If the second sentence overwrote the attribute, the global risk summary would
say "Incident 1042 kind is mitigated by Dana Ruiz", which is nonsense. The lab's
`add_attribute` keeps the first value. In a real system, the extraction schema
would distinguish `kind` from `mitigated_by` so the collision could not happen.

### 4.7 Coverage

36 of 52 sentences produce at least one triple. The rest are:

- descriptive sentences with no relation cue ("Payments API handles card data"
  does produce an edge, but "Search API returns results from the Vector store"
  also does);
- sentences whose relation is not in the cue table (the replication sentence);
- duplicate phrasings whose edge was already added (dedupe drops them).

Coverage is the first number to watch in production. A graph with 70% coverage
looks fine in aggregate and fails on the 30% of questions that hit a hole.

## 5. Local search

### 5.1 Entity linking

```python
seeds = graph.gazetteer.link(query.query)
```

The seed is the entity the query names. For "Which team owns the system that
stores audit logs?", the seed is `audit logs`. For "Who leads the team that
owns the Ledger database?", the seed is `Ledger database`.

If the query names no entity, local search returns `no_path`. That is the
correct behaviour: without an anchor there is nothing to walk from. Global
search handles anchorless questions.

### 5.2 Path enumeration

```python
def walk(node, nodes, edges):
    if edges:
        results.append(Path(nodes, edges))
    if len(edges) >= max_hops:
        return
    for edge in graph.adj[node]:
        other = edge.other(node)
        if other in nodes:
            continue
        walk(other, nodes + (other,), edges + (edge,))
```

Depth-first, no repeated nodes, max 3 hops, capped at 2000 paths. On a 23-node
graph this is instant. On a production graph with millions of edges it is not:
you need a planner that follows only the relations the query asks for, plus a
budget.

The lab's small graph makes exhaustive enumeration possible, which is useful
for teaching and dangerous as a production pattern. Section 12.4 describes the
planner you would actually build.

### 5.3 Path scoring

```python
score = 0
if terminal_type == expected_type:
    score += 100
for edge in path.edges:
    if edge.relation in query_cues:
        score += 20
extra = {edge.relation for edge in path.edges} - query_cues
score -= 30 * len(extra)
if not extra:
    score += 60
score -= 2 * len(path.edges)
```

Four signals:

1. **Answer type.** A "which team" question wants a Team terminal. A Person
   terminal gets -40, a Team gets +100. This is the strongest signal.
2. **Relation match.** Each edge whose relation appears in the query adds 20.
3. **No detours.** If the path uses a relation the query never asked for, each
   extra relation costs 30. A path that uses exactly the asked-for relations
   gets a 60-point bonus.
4. **Brevity.** Each hop costs 2, so shorter paths win ties.

The detour penalty is what fixes the lab's first bug. Without it, the path

```
audit logs <-stores- Ledger database <-applies_to- Audit policy <-owned_by- Compliance team
```

beats the correct

```
audit logs <-stores- Ledger database <-owned_by- Data Platform team
```

because the longer path matches more relation cues (stores, applies_to,
owned_by) and more query terms ("audit" appears in "Audit policy"). The query
asks for "team owns the system that stores", not "policy". The extra-relation
penalty encodes that.

This is a general lesson: **path scoring must penalize relations the user did
not ask for, or the graph will happily answer a different question.**

### 5.4 Answer typing

`expected_type` reads the question word and noun:

| Query shape | Expected terminal |
|---|---|
| who ... | Person |
| which team ... | Team |
| which policy ... | Policy |
| which service ... | Service |
| which system ... | System |
| recovery point objective / rpo | Value |
| require | Value |

Type checking is cheap and catches most wrong paths. It is also brittle: "Who
owns the Payments API?" expects a Person, but the answer is a Team. The lab
would score the Team terminal at -40 and might pick a worse path. A production
system needs a type hierarchy (`Team` is a kind of `Owner`) or a learned answer
type classifier.

### 5.5 Attribute queries and filters

```python
if attribute is not None and expected == "Value":
    # answer with the attribute value, preferring the named entity
elif attribute is not None:
    # use the attribute as a seed filter, then walk
```

Two behaviours:

- `sh-rpo`: "What is the RPO of the Ledger database?" -> answer `4 hours`,
  0 hops.
- `mh-rpo-team`: "Which team owns the system with a 4-hour RPO?" -> seed the
  Ledger, walk `owned_by`, answer `Data Platform team`, 1 hop.

The first is a lookup; the second is a join. Same attribute, different role.

The PCI query shows why seed preference matters:

```
What does the PCI policy require?
```

Three policies have a `requirement` attribute. Without seed preference, the
alphabetically first (`Audit policy`) wins and the answer is "7-year retention
of audit logs". With seed preference, `PCI policy` wins and the answer is
"tokenization of card data". **Always prefer the entity the user named over the
first match in the index.**

### 5.6 Worked traces

**mh-audit-team** (2 hops):

```
seeds = (audit logs,)
Ledger database stores audit logs.
Ledger database owned by Data Platform team.
-> Data Platform team
```

**mh-report-chain** (2 hops):

```
seeds = (Data Platform team,)
Data Platform team led by Sam Okafor.
Sam Okafor reports to Marcus Webb.
-> Marcus Webb
```

**mh-incident-team** (2 hops):

```
seeds = (Incident 1042,)
Incident 1042 root cause Ledger database.
Ledger database owned by Data Platform team.
-> Data Platform team
```

Each trace is a citation: the edges name the source sentences, so the UI can
show the two documents the answer came from. That is the graph's grounding
advantage over a similarity score.

## 6. Communities and global search

### 6.1 Why communities

Global questions need a summary of the whole corpus. Summarising every sentence
at query time is too expensive. GraphRAG pre-computes summaries of dense
subgraphs (communities) at ingest time, then retrieves summaries instead of
sentences.

The intuition: a community is a coherent topic. Its summary is a compressed
view of that topic. A global question is answered by combining the summaries
whose topics match.

### 6.2 Greedy modularity

The lab uses Clauset-Newman-Moore greedy modularity:

```
start: every node is its own community
repeat:
    find the pair of communities whose merge increases modularity the most
    if the best gain is <= 0: stop
    merge them
```

The gain for merging communities `a` and `b` is:

```
delta_Q = e_ab / m - (degree_a * degree_b) / (2 * m^2)
```

where `e_ab` is the number of edges between them, `degree_a` is the sum of
degrees in `a`, and `m` is the total edge count. The implementation recomputes
from scratch each round; at 23 nodes that is fine, at 10 million edges it is
not (use Leiden or Louvain with local moves).

Result on the lab graph:

| Community | Entities | Internal edges | Summary tokens |
|---|---:|---:|---:|
| 0 | 8 | 8 | 99 |
| 1 | 8 | 12 | 81 |
| 2 | 7 | 13 | 98 |

The three communities correspond roughly to:

- the Ledger / Data Platform / Compliance cluster;
- the Payments / PCI / Billing cluster;
- the Discovery / Vector / Retention cluster.

That is a sensible partition of the authored corpus, which is a weak but real
sanity check.

### 6.3 Summaries

```python
head = f"Community {i} covers {', '.join(members[:6])}."
facts = " ".join(edge.render() for edge in edges[:8])
text = f"{head} Key facts: {facts}"
text += " Attributes: " + " ".join(attribute_facts[:3])
```

Each summary is 81-99 tokens. The real GraphRAG summary is generated prose and
is longer; the lab's template is deterministic and keeps the retrieval signal
(entity names and relation phrases) intact.

Templates have a cost: they read like database dumps, not summaries. For a
global question like "what are the main risks?", a template that lists every
incident fact works, but a template that lists every `owned_by` edge does not
prioritise. The lab compensates by ranking facts at query time.

### 6.4 Map-reduce

```python
# map: score every community against the query
scored = [(overlap(query_terms, community.summary), community) for community in communities]

# reduce: rank facts from all communities by overlap, then fill a token budget
facts = [...]
picked = fill_budget(facts, budget=100)
answer = " ".join(picked)
```

Two design choices:

1. **Read all summaries, not top-k.** The lab's `map_tokens` is the sum of all
   community tokens (278). This is the honest cost of global search: you cannot
   know which community is relevant without reading them all. A production
   system can use embeddings to shortlist communities, at the risk of missing
   one.
2. **Rank facts globally, not per community.** The reducer sees facts from
   every community and picks the best ones for the query. That is closer to the
   paper's reduce step than concatenating per-community answers.

The token budget (100) is the knob between coverage and cost. At 40 tokens the
risk answer loses one of the two incidents; at 100 it keeps both.

### 6.5 Worked global queries

**gl-risks** ("What are the main operational risks across the incidents?"):

```
Incident 1042 kind is a latency regression in Payments API.
Incident 1042 root cause Ledger database.
Incident 1043 kind is a stale embedding issue in Search API.
Incident 1043 root cause Vector store.
... (39 tokens)
```

The answer contains both incidents because both communities' summaries mention
"incident". If the incidents had been described with different vocabulary
("outage" vs "incident"), the overlap would have failed. That is a real
weakness of lexical map-reduce.

**gl-ownership** ("How is ownership distributed across the teams?"):

```
Audit policy owned by Compliance team.
Billing Worker owned by Payments team.
Data Platform team led by Sam Okafor.
Discovery team led by Priya Nair.
...
```

68 tokens, includes the three teams. Note the noise: "Audit policy owned by
Compliance team" is ownership, but not service ownership. The query did not say
"service ownership", so the graph cannot tell. A typed answer ("ownership of
what?") would fix it.

**gl-policies** ("Which policies govern customer data?"):

```
Search API governed by Data Retention policy.
Vector store governed by Data Retention policy.
Billing Worker governed by PCI policy.
...
```

99 tokens. The query says "customer data"; the graph has `card data`, `audit
logs`, and `embeddings`, not "customer data". The answer is correct by
coincidence of policy names, not by a data-classification edge. A richer schema
(`policy -> data_class -> asset`) would make this precise.

## 7. Measured results

### 7.1 Aggregate

Recorded run:

```
4. BM25 baseline (top-1 answer)
   correct top-1: 3/16, top-3 context: 3/16, top-6 context: 6/16

5. Graph local search
   correct: 12/13

6. Graph global search
   correct: 3/3

7. Hybrid router (local for local, global for global)
   correct: 15/16
```

| System | Correct | Accuracy |
|---|---:|---:|
| BM25 top-1 | 3/16 | 18.8% |
| BM25 top-3 context | 3/16 | 18.8% |
| BM25 top-6 context | 6/16 | 37.5% |
| Graph local (local queries) | 12/13 | 92.3% |
| Graph global (global queries) | 3/3 | 100% |
| Hybrid router | 15/16 | 93.8% |

The one miss is deliberate: `sh-replication` has no extracted edge.

### 7.2 Per-query table

BM25 `tok` is the top-3 context; graph `tok` is the rendered path or answer.
They are not the same unit, which is the point: the graph sends the chain, not
the neighbourhood.

| Query | Kind | BM25 | BM25 tok | Graph | Graph answer | Graph tok | Hops |
|---|---|---|---:|---|---|---:|---:|
| mh-audit-team | multi | MISS | 21 | OK | Data Platform team | 12 | 2 |
| mh-ledger-lead | multi | MISS | 20 | OK | Sam Okafor | 14 | 2 |
| mh-payments-policy | multi | MISS | 30 | OK | PCI policy | 12 | 2 |
| mh-rpo-team | multi | MISS | 33 | OK | Data Platform team | 7 | 1 |
| mh-incident-team | multi | MISS | 27 | OK | Data Platform team | 13 | 2 |
| mh-billing-lead | multi | MISS | 23 | OK | Dana Ruiz | 12 | 2 |
| mh-audit-policy-owner | multi | MISS | 23 | OK | Compliance team | 12 | 2 |
| mh-report-chain | multi | MISS | 29 | OK | Marcus Webb | 13 | 2 |
| mh-audit-trail | multi | MISS | 24 | OK | Data Platform team | 12 | 2 |
| sh-rpo | single | OK | 30 | OK | 4 hours | 6 | 0 |
| sh-pci | single | MISS | 22 | OK | tokenization of card data | 8 | 0 |
| sh-oncall | single | OK | 27 | OK | Dana Ruiz | 7 | 1 |
| sh-replication | single | OK | 24 | MISS | Audit policy | 6 | 1 |
| gl-risks | global | MISS | 22 | OK | two incident summaries | 39 | 0 |
| gl-ownership | global | MISS | 27 | OK | ownership facts | 68 | 0 |
| gl-policies | global | MISS | 21 | OK | policy facts | 99 | 0 |

Three rows carry the story:

- **mh-audit-team**: BM25 returns the stores sentence and stops. The graph
  returns the two-hop chain and the team.
- **sh-pci**: BM25 returns "The PCI policy applies to Payments API" because
  "applies" outranks "requires" for the query terms. The graph returns the
  attribute value because it knows the policy has a requirement.
- **sh-replication**: BM25 wins. The graph has no `replicated_to` edge. This is
  the extraction-gap failure, and it is in the table on purpose.

### 7.3 By kind

| Kind | BM25 top-1 | BM25 top-6 | Graph local | Graph global | Hybrid |
|---|---:|---:|---:|---:|---:|
| single-hop | 3/4 | 4/4 | 3/4 | 3/4 | 3/4 |
| multi-hop | 0/9 | 2/9 | 9/9 | 9/9 | 9/9 |
| global | 0/3 | 0/3 | 0/3 | 3/3 | 3/3 |

Notes:

- Graph-global on multi-hop is an ablation. It answers 9/9 because the facts
  are in the community summaries, but it reads 278 summary tokens per query to
  do it. The router uses local search for those questions.
- Graph-local on global is 0/3 because there is no entity seed. That is the
  correct failure: a global question needs a different planner.
- BM25 top-6 recovers 2 of 9 multi-hop questions but still cannot synthesise
  across incidents.

### 7.4 What the numbers say

The graph's advantage is concentrated exactly where the theory says it should
be:

- multi-hop: 0/9 -> 9/9;
- global: 0/3 -> 3/3;
- single-hop: 3/4 -> 3/4 (no gain, and the graph costs more).

The hybrid is not "graph replaces RAG". It is "graph handles the questions that
text retrieval structurally cannot, and text retrieval handles the rest".

The lab's 15/16 is an in-sample number on an authored corpus with a gazetteer
that knows every entity. It is not an accuracy estimate. The value is in the
failure it preserves (`sh-replication`) and in the cost shape.

## 8. Cost and latency

### 8.1 Model

```python
EXTRACT_COST_PER_SENTENCE = 0.0002
EXTRACT_MS_PER_SENTENCE = 60.0
SUMMARY_COST_PER_COMMUNITY = 0.0005
SUMMARY_MS_PER_COMMUNITY = 200.0
BM25_QUERY_COST = 0.00005
BM25_MS = 8.0
LOCAL_GEN_COST = 0.0003
LOCAL_GEN_MS = 150.0
GLOBAL_MAP_COST_PER_COMMUNITY = 0.0001
GLOBAL_MAP_MS_PER_COMMUNITY = 40.0
GLOBAL_REDUCE_COST = 0.0004
GLOBAL_REDUCE_MS = 180.0
GEN_COST_PER_1K = 0.002
GEN_MS_PER_TOKEN = 0.02
```

### 8.2 Ingest

```
ingest: $0.0119 one-time, 3720 ms (52 sentences, 3 communities)
```

Breakdown:

| Component | Cost | Latency |
|---|---:|---:|
| 52 extraction calls | $0.0104 | 3120 ms |
| 3 community summaries | $0.0015 | 600 ms |
| **Total** | **$0.0119** | **3720 ms** |

At 52 sentences this is trivial. At 1 million sentences it is $200 and 16.7
hours of extraction, before deduplication and entity resolution. That is the
real reason GraphRAG is not a default: the index is a batch job, not a
per-query cost.

### 8.3 Query

| Mode | Cost for 16 queries | Per query | Tokens/query | Latency/query |
|---|---:|---:|---:|---:|
| BM25 | $0.001606 | $0.000100 | 25.2 | 8.5 ms |
| Hybrid | $0.006680 | $0.000418 | 21.2 | 178.6 ms |

The hybrid is 4.2x the cost and 21x the latency. Most of the latency is the
simulated generation call (150 ms local, 180 ms reduce), not traversal. On a
real system, the graph traversal is microseconds; the LLM calls dominate, just
as they do in text RAG.

### 8.4 Amortization

```
amortised at    100 queries: $0.000119/query ingest + $0.000418/query answer
amortised at   1000 queries: $0.000012/query ingest + $0.000418/query answer
amortised at  10000 queries: $0.000001/query ingest + $0.000418/query answer
```

The build cost is negligible above a few thousand queries. Below that, it
dominates:

- 10 queries: $0.00119/query ingest, 12x the answer cost;
- 100 queries: $0.000119/query ingest, 28% of the answer cost;
- 1000 queries: $0.000012/query ingest, 3% of the answer cost.

The break-even against the per-query cost gap (hybrid - BM25 = $0.000318) is
about 37 queries. That is a low bar, which is why graph indexes are attractive
for high-value, low-volume corpora (compliance, org charts, incident
postmortems) and unattractive for high-volume chat.

### 8.5 Cost per correct answer

| System | Cost | Correct | Cost/correct |
|---|---:|---:|---:|
| BM25 top-1 | $0.001606 | 3 | $0.000535 |
| Hybrid | $0.006680 | 15 | $0.000445 |

The hybrid is cheaper per *correct* answer despite being 4x more expensive per
query, because it answers 5x more questions. This is the metric that matters
for a product, and it is the one a per-query cost review will miss.

### 8.6 The global-search tax

Each global query reads all 278 summary tokens. Three global queries read 834
tokens. If the corpus had 100 communities of 100 tokens each, every global
query would read 10,000 tokens before generating anything. That is the scaling
problem: global search is linear in the number of communities.

Mitigations:

- hierarchical summaries (read the top level first, drill down only where
  relevant);
- embedding-based community shortlisting;
- cached partial answers per community;
- route global questions to a cheaper model.

## 9. Ablations

### 9.1 One hop instead of three

```
local 1-hop: 5/13 local queries
```

A one-hop search can answer direct relations (`sh-oncall`, `mh-rpo-team`) and
attributes, but it cannot chain ownership to leadership or incident to owner.
The multi-hop questions need depth 2. Depth 3 adds cost and path explosion
without helping this corpus.

### 9.2 No global router

```
local on global: 0/3
```

Local search has no seed for "what are the main risks?" and returns `no_path`.
That is the correct behaviour, and it is why the router exists.

### 9.3 Larger k

```
bm25 top-6: 6/16
```

Top-6 doubles BM25's accuracy and still loses to the graph on multi-hop. It also
grows the context: the top-6 prompts are 2x the top-3 prompts. This is the
classic recall/context trade. The graph wins by retrieving a path, not a
neighbourhood.

### 9.4 No alias resolution

If `ledger` did not map to `Ledger database`, the `mh-audit-trail` query would
have no seed and return `no_path`. Alias resolution is doing real work on the
paraphrase query; it is also a source of false links ("ledger" could mean an
accounting ledger in another corpus).

### 9.5 No type constraint

Without the expected-type bonus, the path scorer prefers longer paths that match
more query terms. The `mh-audit-team` query returns Compliance team instead of
Data Platform team. Type constraints and detour penalties are what keep the
search honest.

## 10. Failure modes and mitigations

### 10.1 Missing edge

The `sh-replication` case. The fact is in the corpus, BM25 finds it, the graph
cannot answer. A missing edge is silent: there is no low score to threshold, no
empty result to flag. The path search simply finds a different path and answers
confidently.

**Mitigation:** measure extraction coverage per relation type; sample
uncovered sentences; add a text-retrieval fallback when the graph's best path
score is below a threshold; log queries where graph and BM25 disagree.

### 10.2 Wrong edge

A cue can attach the wrong entities:

```
The Payments team owns Payments API and Billing Worker.
```

A nearest-entity extractor may produce only one of the two edges, or attach the
wrong object. The graph then answers with a half-truth.

**Mitigation:** extract per conjunct, not per sentence; validate with a second
extractor; require the edge's source span to contain both entities; review a
sample of high-degree edges.

### 10.3 Entity resolution errors

`ledger` might be the Ledger database or an accounting ledger. `Dana` might be
Dana Ruiz or another Dana. The lab's gazetteer is unambiguous; production is
not.

**Mitigation:** require type compatibility, use context windows, keep a
canonical entity registry with aliases and disambiguation rules, and surface
low-confidence links to a human.

### 10.4 Relation direction errors

If `owned_by` is reversed, every ownership query returns the wrong side. The
lab canonicalizes direction in the extractor, but a new cue can still be added
with the wrong flag.

**Mitigation:** unit-test every cue in both voices; assert that inverse
relations are symmetric (`X owned_by Y` <=> `Y owns X`); render the edge in
natural language in review tools.

### 10.5 Community collapse

Greedy modularity can put almost everything in one community if the graph is
densely connected. Then global search degenerates to reading one huge summary,
and the map-reduce has nothing to reduce.

**Mitigation:** use hierarchical Leiden; set a resolution parameter; cap
community size; monitor community size distribution; fall back to text
retrieval when there are fewer than two communities.

### 10.6 Summary hallucination

An LLM-generated summary can assert a relation that is not in the graph. Global
search then answers from the summary and cites nothing.

**Mitigation:** ground every summary sentence in an edge id; validate summaries
against the graph with an entailment check; keep templates for high-stakes
domains; show the underlying edges in the UI.

### 10.7 Global cost

Global search reads every summary. On a large corpus this is the dominant cost.

**Mitigation:** hierarchical levels, embedding shortlists, cached partial
answers, and a hard budget on map tokens. Route only genuinely global questions
to global search.

### 10.8 Graph drift

Documents change, the graph does not. An ownership transfer is a new edge and a
stale old edge. Path search may return the old owner.

**Mitigation:** version edges with valid-from/valid-to; re-extract on document
change; expire edges; prefer the newest provenance when two edges conflict.

### 10.9 Over-constrained path search

The detour penalty can be too strong. A query that asks for "the team that
supports the service" may need a relation (`supports`) that is not in the query
cue table, so every path looks like a detour.

**Mitigation:** treat the cue set as a soft prior, not a hard filter; allow one
unmatched relation at a penalty; learn relation weights from click data.

### 10.10 Evaluation leakage

The gazetteer knows every entity in the corpus, the cues were written against
the corpus, and the queries were written against the graph. The 15/16 is
in-sample.

**Mitigation:** hold out documents and queries; write cues before seeing the
test set; measure extraction on unseen text; report per-relation precision and
recall, not just end-to-end accuracy.

## 11. Graph RAG versus vector RAG versus hybrid

### 11.1 Comparison

| Property | Vector/BM25 RAG | Graph RAG | Hybrid |
|---|---|---|---|
| Unit of retrieval | passage | path or community summary | both |
| Multi-hop | accidental | by construction | by construction |
| Global synthesis | poor | designed for it | designed for it |
| Build cost | low (embed once) | high (extract + summarise) | high |
| Query cost | low | medium (local) / high (global) | medium |
| Explainability | similarity score | path of edges | both |
| Failure mode | wrong passage | missing edge | router mistakes |
| Freshness | re-embed changed docs | re-extract changed docs | both |
| Best at | fact lookup, paraphrase | ownership, hierarchy, themes | mixed workloads |

### 11.2 When graphs win

- **Ownership and hierarchy.** "Who owns what, who reports to whom, which team
  is responsible for which system."
- **Multi-hop chains.** The answer requires joining two or three facts that no
  passage contains together.
- **Global synthesis.** "What are the themes, risks, or dependencies across the
  corpus?"
- **Alias-heavy paraphrases.** The graph's entity resolution absorbs vocabulary
  the retriever would miss.
- **Auditability.** A path is a citation a reviewer can follow.

### 11.3 When graphs lose

- **Single-fact lookup.** BM25 is already right and 20x cheaper.
- **Tiny corpora.** The build cost dominates; a 20-document corpus does not need
  a graph.
- **Fast-changing data.** Re-extraction is expensive and stale edges are worse
  than stale embeddings.
- **Unstructured prose.** If there are few entities and relations, the graph is
  mostly empty.
- **Extraction-hostile domains.** Tables, PDFs, code, and multilingual text need
  the parsing work from topics 34a-34b before extraction can succeed.

### 11.4 The router

The hybrid router is three lines:

```python
def hybrid_search(graph, communities, query):
    if query.kind == "global":
        return global_search(graph, communities, query)
    return local_search(graph, query)
```

In production the router is a classifier, not a label:

- if the query names an entity and asks for a relation -> local;
- if the query asks for themes, risks, counts, or "across" -> global;
- if the graph has no seed or the path score is low -> fall back to text;
- if the graph and text disagree -> return both with a warning or escalate.

The router's errors are the system's errors. Measure them separately.

## 12. Production architecture

### 12.1 Ingest pipeline

```
documents
  -> parse (34a) and OCR (34b)
  -> chunk
  -> extract entities, relations, claims (LLM + schema)
  -> resolve entities (rules + embeddings + LLM adjudication)
  -> build graph with provenance
  -> detect communities (Leiden, hierarchical)
  -> summarise communities (LLM, grounded in edge ids)
  -> index: graph store + summary store + text index
```

Every stage needs an idempotency key and a version. Re-running extraction on
the same document should replace, not duplicate.

### 12.2 Graph store

Options:

| Store | Strength | Weakness |
|---|---|---|
| Postgres tables (`nodes`, `edges`) | transactional, familiar, cheap | multi-hop queries are recursive CTEs |
| Neo4j / Memgraph | native traversal, Cypher | operational overhead |
| Neptune / TigerGraph | managed, scale | cost, vendor lock-in |
| In-memory (NetworkX) | fast to build | not durable, not concurrent |

For most RAG products, Postgres is enough: the graph is small (thousands to
millions of edges) and the queries are 1-3 hops. Use a real graph database when
traversal depth or fan-out grows.

Schema:

```sql
nodes(id, canonical_name, type, aliases, tenant_id, valid_from, valid_to)
edges(id, subject_id, relation, object_id, doc_id, sentence_id, confidence,
      valid_from, valid_to)
attributes(node_id, name, value, doc_id, sentence_id, confidence)
communities(id, level, member_ids, summary, summary_tokens)
```

### 12.3 Entity resolution

The hard part. A practical pipeline:

1. **Normalize** case, punctuation, and whitespace.
2. **Block** candidates by shared tokens and type.
3. **Score** with string similarity plus embedding similarity plus context.
4. **Auto-merge** above a high threshold; **auto-reject** below a low one.
5. **Adjudicate** the middle with an LLM or a human queue.
6. **Version** merges so they can be undone.

Keep the alias table as data, not code. New aliases arrive with every document.

### 12.4 Query planner

The lab enumerates all paths up to depth 3. Production cannot. A planner:

1. Classifies the question (local vs global, expected answer type).
2. Links entities with confidence scores.
3. Maps question phrases to candidate relations.
4. Generates a traversal plan: `start -> relation -> ... -> answer_type`.
5. Executes with a node/edge budget and a timeout.
6. Falls back to text retrieval if the plan finds nothing.

The plan is also the explanation shown to the user.

### 12.5 Serving

- **Cache** entity links, paths, and community summaries by version.
- **Batch** local searches for the same entity neighbourhood.
- **Stream** the answer and the path as soon as the terminal node is known.
- **Circuit-break** global search: if map tokens exceed the budget, fall back to
  a text summary or a smaller community level.
- **Rate-limit** global search per tenant; it is the expensive mode.

### 12.6 Security

- **Tenant isolation.** The graph must be filtered before traversal, not after.
  A path through another tenant's node is a data leak.
- **Permission-aware edges.** An edge can be visible while its provenance
  sentence is not; cite only what the user may see.
- **Prompt injection.** Extracted text can contain instructions. Treat it as
  data; never let a summary instruct the planner.
- **Audit.** Log every path and every summary used, with document ids.

## 13. Observability and SLOs

### 13.1 Metrics

| Metric | Definition | Target (example) |
|---|---|---|
| `extraction_coverage` | sentences with >= 1 triple / sentences | > 70% |
| `edge_precision` | sampled edges that are correct | > 95% |
| `entity_merge_error_rate` | sampled merges that are wrong | < 2% |
| `local_path_found_rate` | local queries with a path | > 80% |
| `local_answer_correct_rate` | sampled local answers | domain target |
| `global_map_tokens` | summary tokens read per global query | budget |
| `router_misroute_rate` | sampled queries sent to the wrong mode | < 5% |
| `graph_staleness_days` | age of the oldest unrefreshed edge | < 7 |
| `fallback_rate` | graph queries that fell back to text | < 20% |
| `p95_local_latency_ms` | local search p95 | < 300 |
| `p95_global_latency_ms` | global search p95 | < 2000 |

### 13.2 Alerts

- `extraction_coverage` drops 10 points after a parser change.
- `fallback_rate` spikes: the graph is missing edges or the router is broken.
- `global_map_tokens` exceeds budget: community count grew.
- `entity_merge_error_rate` rises: a new document introduced ambiguous names.
- `graph_staleness_days` exceeds the SLA.
- Any path that crosses a tenant boundary: page immediately.

### 13.3 Evaluation

Four suites:

1. **Extraction golden set.** Sentences with labeled triples, per relation.
2. **Local QA set.** Multi-hop questions with expected paths and answers.
3. **Global QA set.** Synthesis questions with expected facts and a factuality
   rubric.
4. **Router set.** Queries labeled local/global/fallback.

Report per relation and per query kind. Aggregate accuracy hides the missing
edge.

## 14. How this lands in Project 1

Project 1 (`phase-03-embeddings-rag/project-01-rag-service`) has chunking,
tokens, and a BM25/embedding retrieval path. The graph work suggests an
optional module, not a rewrite.

### 14.1 A graph module

`domain/graph.py`:

```python
@dataclass(frozen=True)
class Triple:
    subject: str
    relation: str
    object: str
    doc_id: str
    sentence_id: str

@dataclass
class KnowledgeGraph:
    edges: list[Triple]
    attributes: dict[str, dict[str, str]]

    def neighbours(self, node: str) -> list[Triple]: ...
    def paths(self, start: str, max_hops: int) -> list[list[Triple]]: ...
```

Keep it storage-agnostic. The lab's `Graph` is a good shape.

### 14.2 An extractor interface

```python
class Extractor(Protocol):
    def extract(self, chunk: Chunk) -> list[Triple]: ...
```

Ship two implementations: the gazetteer/cue extractor (cheap, deterministic,
for tests and small corpora) and an LLM extractor (accurate, expensive, for
production). The interface lets you swap them without touching search.

### 14.3 A local-search path

Add a `GraphRetriever` alongside the existing text retriever:

```python
class GraphRetriever:
    def retrieve(self, query: str, k: int = 5) -> list[RetrievedPath]: ...
```

`RetrievedPath` carries the edges, the rendered facts, and the source chunk ids.
That makes it compatible with the existing citation model from topic 34.

### 14.4 A router

`domain/router.py`:

```python
def choose_mode(query: str, graph: KnowledgeGraph) -> str:
    if is_global_question(query):
        return "global"
    if graph.link(query):
        return "local"
    return "text"
```

Start with rules, log every decision, and only then train a classifier.

### 14.5 Migration

1. Build the graph offline for one corpus (org chart or policy docs).
2. Shadow-run local search on production queries; compare to text retrieval.
3. Enable it for queries where the graph finds a path and text retrieval's top
   score is low.
4. Add global search for a small set of analyst questions.
5. Keep text retrieval as the fallback forever.

## 15. Exercises

### Exercise 1 - Extract a 10-node graph

Take three documents from your own domain. Write a gazetteer of 10 entities and
five cues. Build the graph and print the triples. Measure how many sentences
produced a triple.

Expected: coverage around 30-50% on prose, higher on structured docs. The
uncovered sentences are your extraction backlog.

### Exercise 2 - Run one multi-hop query

Write a question that needs two edges and no single sentence answers. Run BM25
top-1 and graph local search. Compare the answer and the tokens.

Expected: BM25 returns one hop; the graph returns the chain. If BM25 already
answers, your question is not multi-hop.

### Exercise 3 - Break an edge

Delete the `owned_by` edge from Ledger database to Data Platform team. Re-run
`mh-audit-team`. What does the graph answer now?

Expected: a different path (probably Compliance team via the Audit policy) or
`no_path`. The failure is silent, which is the lesson.

### Exercise 4 - Reverse a cue

Change the `owns` cue's `reversed` flag to `False`. Re-run the ownership
queries. Which answers flip?

Expected: ownership edges point the wrong way, and "which team owns X" returns
X instead of the team. Add an assertion that inverse relations are symmetric.

### Exercise 5 - Move the detour penalty

Set the extra-relation penalty to 0 and re-run. Which query regresses?

Expected: `mh-audit-team` returns Compliance team again, because the longer path
matches more cues. Restore the penalty and explain why it is needed.

### Exercise 6 - Change the community resolution

Merge the three communities into one by hand (or set the modularity resolution
so high that no merge is positive). Re-run global search. What happens to
`map_tokens` and to the risk answer?

Expected: one community, 278 tokens in one summary, and the risk answer may
still work but loses the map-reduce structure. Global search degenerates to
reading one big summary.

### Exercise 7 - Shrink the global budget

Set the global token budget to 30. Re-run `gl-risks`. Which incident is lost?

Expected: one of the two incident kinds falls outside the budget. The answer is
partially correct, which is worse than an abstention. Add a completeness check.

### Exercise 8 - Add a relation

Add a `replicated_to` cue and a `Region` entity type. Re-extract. Re-run
`sh-replication`. What changes?

Expected: the graph now answers "EU region" and the extraction-gap failure
disappears. This is the cheapest way to see the graph improve: add the relation
the query needs.

### Exercise 9 - Measure cost per correct answer

Compute cost/correct for BM25, local-only, global-only, and hybrid. Which is
cheapest? Which is best?

Expected: BM25 is cheapest per query but worst per correct answer; hybrid is
best per correct answer; global-only is the most expensive. The metric changes
the ranking.

### Exercise 10 - Add a text fallback

If local search returns `no_path` or a low path score, fall back to BM25. Add a
`fallback` mode. Re-run all 16 queries. What is the new accuracy and cost?

Expected: `sh-replication` is recovered by the fallback, and accuracy goes to
16/16 at a small cost. This is the production shape: graph first, text as the
safety net.

## 16. Syllabus mapping

| Syllabus item | Where it is covered |
|---|---|
| Entities + relations extracted at ingest | 2.1, 4.1-4.6 |
| Community summaries for global questions | 2.2, 6.1-6.4 |
| Local vs global search | 2.3-2.4, 5, 6, 11.4 |
| When graphs win | 11.2 |
| When graphs lose | 11.3, 10.1-10.9 |
| Cost and build complexity | 8.2-8.6 |
| Exercise: 10-node graph and a multi-hop query | 15.1-15.2 |
| Citations and grounding | 5.6, 12.6 |
| Parsing and OCR linkage | 11.3, 12.1 |
| Project integration | 14.1-14.5 |

## 17. Sources and what was taken from each

### From Local to Global - Edge et al., arXiv:2404.16130

- The entity/relation/claim extraction stage and its cost.
- Hierarchical community detection and community summaries.
- Local search as entity-centric neighbourhood expansion.
- Global search as map-reduce over community summaries.
- The query-focused summarization framing.

What the lab changes: LLM extraction becomes a gazetteer and cue table, Leiden
becomes greedy modularity, generated summaries become templates, and the
map-reduce answer becomes fact selection. The architecture is preserved; the
absolute numbers are not comparable.

### microsoft/graphrag repository

- The pipeline shape: extract, merge, cluster, summarise, query.
- The distinction between local and global search modes.
- The provenance requirement: every edge and summary should trace to a source.
- The operational warning: indexing is a batch job with real cost.

The syllabus notes the repo is largely in maintenance mode. Read it for
patterns; do not treat it as a fast-moving dependency.

### Topic 26 - the plain RAG pipeline

- The BM25 baseline and the retrieve-then-generate structure.
- The vocabulary-mismatch failure that the alias query exploits.

### Topic 30 - retrieval quality

- The recall@k framing used in the top-1/top-3/top-6 comparison.
- The idea that more context is not free.

### Topic 34 - citations and grounding

- The requirement that a graph answer cite the edges and source sentences.
- The `RetrievedPath` shape in section 14.3.

### Topic 34a - document parsing

- The ingest pipeline in section 12.1: parse before extracting.
- The reminder that tables and PDFs need structure-aware parsing.

### Topic 34d - parent-child retrieval

- The context-budget framing for path rendering.
- The idea that a small, precise context beats a large neighbourhood.

### The implementation

- `implementation/graphrag_lab.py` - corpus, gazetteer, extraction, graph,
  BM25, local search, communities, global search, router, cost model, report.
- `implementation/test_graphrag_lab.py` - 53 tests covering the corpus,
  gazetteer, extraction, graph invariants, BM25, query analysis, path search,
  communities, global search, the router, and the aggregates.
- `implementation/graphrag_lab_cmd_output.txt` - the recorded run (7727 bytes,
  ASCII).

## 18. One-paragraph summary

Graph RAG turns retrieval into path finding and summary selection. The lab
builds a 23-node, 36-edge graph from 52 sentences with a gazetteer and a cue
table, then answers three kinds of question: single-hop lookups, two-hop chains,
and global synthesis. BM25 top-1 gets 3 of 16; top-6 gets 6; the hybrid router
gets 15, missing only a query whose relation was never extracted. The graph
answers 9 of 9 multi-hop questions that text retrieval structurally cannot, and
3 of 3 global questions that no passage contains, while using fewer tokens per
answer. It costs 4.2x more per query and 21x the latency, and its build is a
one-time $0.0119 and 3.7 seconds for this corpus. The lesson is not "graphs beat
vectors"; it is that graphs own a specific region of the query space (chains,
ownership, hierarchy, themes), text owns the rest, and the router that chooses
between them is the part you have to measure.
