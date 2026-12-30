# Topic 38 - The Agent Loop

> Phase 6, topic 38. Before: 17 (tool calling / function calling as an API
> primitive) and the RAG pipeline of phase 4, which is the fixed workflow this
> topic's loop generalises. Sources: the Hugging Face smolagents guided tour
> (https://huggingface.co/docs/smolagents/en/guided_tour) and Lilian Weng,
> "LLM Powered Autonomous Agents"
> (https://lilianweng.github.io/posts/2023-06-23-agent/). The syllabus frames
> the topic as "think -> act -> observe -> repeat, stripped to the smallest
> honest version", with the completion condition: a minimal agent loop you
> wrote by hand terminates cleanly on both success and budget.
> Lab: `implementation/agent_loop_lab.py`, tests:
> `implementation/test_agent_loop_lab.py`, recorded run:
> `implementation/agent_loop_lab_cmd_output.txt`.
>
> The lab is offline and deterministic. The "model" is a scripted policy
> function, not an LLM: it reads the messages array and the run state and
> emits either a tool call request or a final answer. The tools are small
> Python functions over a four-document corpus, a two-record store, and an
> `ast`-based calculator. The token counts come from a word-and-punctuation
> proxy, not a real tokenizer. The prices are placeholders shaped like a
> mid-tier chat model. The point is the control flow, the stop conditions, the
> error path, and the accounting, not a benchmark of any model or framework.

## 1. Why the agent loop?

### 1.1 The one-sentence version

An agent loop is a `while` loop that calls a model, executes whatever tool the
model asks for, appends the result to the conversation, and calls the model
again until a stop condition fires.

That is the whole mechanism. Everything else in agent engineering (prompting,
tool design, memory, planning, evaluation, guardrails) sits on top of this
loop or inside one of its steps.

### 1.2 Why build it by hand first

Frameworks expose the loop as a single call:

```
result = agent.run("What is the total annual cost for 12 seats ...?")
```

The single call is convenient, and it hides exactly the parts that decide
whether an agent is safe and affordable:

- what is in the messages array on each call;
- which tool name maps to which function and how arguments are validated;
- when the loop stops, and what the caller receives when it stops for a
  reason other than "the model answered";
- how many tokens and dollars a run has spent, and what happens when the
  budget runs out;
- where errors go: into the trace, into the conversation, or into a crash.

You cannot reason about those five things through a facade. You can reason
about them in a 40-60 line loop you wrote and can step through.

### 1.3 The central claim

**An agent is a loop plus a stop condition plus a budget.** The model chooses
the next action, but the harness decides whether the action is allowed to run,
how its result is fed back, when the run ends, and what the run is allowed to
cost. A loop without explicit terminal states is not an agent; it is a runaway
process that occasionally emits an answer.

### 1.4 What the loop does not do

- It does not make the model smart. A scripted policy is only as good as its
  script; a real model's mistakes are the next topic's problem.
- It does not plan. Planning (topic 41) is a way of choosing better actions
  inside the loop, or a separate loop over a plan.
- It does not remember across runs. Long-term memory and persistence are
  topic 40; the lab's state is the messages array of one episode.
- It does not make tools safe by itself. A tool registry validates arguments,
  but permissioning, approval gates, and side-effect control are topic 45 and
  the production checklist in section 13.
- It does not prove correctness. The lab checks the final answer against a
  known expected answer; in production, correctness is an evaluation problem.

## 2. Think -> act -> observe -> repeat

### 2.1 The four beats

Each iteration of the loop has three visible beats in the trace (the stop is
the fourth event, and the "repeat" is the while condition):

| Beat | What happens | In the lab |
|---|---|---|
| think | the model reads the current messages and state and emits a tool call or an answer | `response = policy(messages, state)` |
| act | the harness looks the tool up by name and calls it with validated arguments | `registry.dispatch(tool, args)` |
| observe | the result (or an error string) is appended to the messages array as a tool message | `messages.append(Message("tool", observation))` |
| stop | one of the terminal conditions fires and the loop exits with a named state | `terminal_state in {final_answer, max_iterations, budget_exhausted}` |

The order is not cosmetic. The model never executes anything. It only asks.
The harness is the only component that can call a tool, and the only component
that can decide to stop.

### 2.2 The loop as a state machine

```
          +--------------------------------------------------+
          |                                                  |
          v                                                  |
  [budget preflight] --refuse--> terminal=budget_exhausted   |
          | allow                                            |
          v                                                  |
       think (model call)                                    |
          |                                                  |
          +--plain answer--> terminal=final_answer           |
          |                                                  |
          v                                                  |
     act (dispatch) ---error---> observation is "error: ..." -+
          | ok                                               |
          v                                                  |
    observe (append tool message) ---------------------------+
          |
          +--finish tool--> terminal=final_answer
          |
          +--while condition false--> terminal=max_iterations
```

Three details in this diagram are worth naming:

1. The budget check is **before** the model call, not after. A check after the
   call has already paid for the call.
2. An error in `act` does not exit the loop. It becomes an observation, and
   the loop continues, subject to the same iteration cap and budget. A bad
   tool call is information the model can recover from; it is not a crash.
3. `max_iterations` is the loop's `else`, not a `break`: the only way to leave
   the while condition alive with no answer is to exhaust the cap.

### 2.3 The minimal while-loop

Stripped of tracing and dataclasses, the core of `run_agent` is this:

```python
messages = [Message("system", SYSTEM_PROMPT), Message("user", task)]
calls = []

while len(calls) < max_iterations:
    prompt_tokens = messages_tokens(messages)
    check = check_budget(budget, prompt_tokens, used_tokens, used_cost)
    if not check.allowed:
        terminal_state = "budget_exhausted"
        stop_detail = check.reason
        break

    response = policy(messages, state)              # think
    completion_text = response.completion_text()
    record_call(prompt_tokens, completion_text)
    calls.append(call)

    if response.kind == "final_answer":
        messages.append(Message("assistant", completion_text))
        terminal_state = "final_answer"
        break

    messages.append(Message("assistant", completion_text, name=tool))   # act
    result = registry.dispatch(tool, args)
    messages.append(Message("tool", result.observation, name=tool))     # observe

    if result.terminal == "final_answer":
        terminal_state = "final_answer"
        answer = result.answer
        break
else:
    terminal_state = "max_iterations"
```

The real `run_agent` adds: a `CallRecord` per model call, a `TraceEvent` per
beat, the `RunResult` aggregate, and the check that a policy completion fits
inside the reserved output budget. None of those changes the control flow.

### 2.4 Where the budget check goes and why

The preflight computes two numbers for the next call:

```
projected_tokens = prompt_tokens + completion_reserve
projected_cost   = call_cost(prompt_tokens, completion_reserve)
```

and admits the call only if both fit the remaining caps. The prompt is known
exactly before the call because the harness owns the messages array. The
completion is not known, so the harness reserves a worst-case completion
(`COMPLETION_RESERVE_TOKENS = 40`, above the largest scripted completion of 33
tokens). The run can therefore never overspend by "one more call". Section 7
walks through the arithmetic.

## 3. The messages array

### 3.1 Roles and schema

The lab uses the same four roles as a chat-completions API:

| Role | Who writes it | Content in this lab | `name` |
|---|---|---|---|
| `system` | harness | instructions: use tools, call `finish` when done | `None` |
| `user` | harness (caller) | the task text | `None` |
| `assistant` | model | compact JSON tool-call request, or plain answer text | tool name on a tool call |
| `tool` | harness | the observation string, including `error: ...` strings | tool name that produced it |

`Message` is deliberately small:

```python
@dataclass
class Message:
    role: str            # system | user | assistant | tool
    content: str         # text or compact JSON
    name: str | None = None
```

A tool-call assistant message is canonical JSON:

```
{"tool":"calculator","args":{"expression":"240 * (100 - 15) / 100 * 12"}}
```

The observation is plain text: retrieval snippets, JSON, a number, an error
string, or the finish acknowledgement.

### 3.2 Prompt rendering

For token accounting, every message is rendered the same way on every call:

```python
def render_message(message):
    if message.role == "tool" and message.name:
        return f"tool[{message.name}]: {message.content}"
    return f"{message.role}: {message.content}"
```

Prompt tokens for a call are the sum of token counts of these renderings.
Completion tokens are the token count of the assistant content alone. This
matches how providers bill: role framing counts as input, the model's emitted
tool call counts as output, and both count again on the next call.

### 3.3 The success sequence

The `success` run ends with 10 messages and 4 model calls:

| # | Role | Name | Content (abbreviated) |
|---:|---|---|---|
| 1 | system | - | You are a careful assistant. Use tools for facts and arithm... |
| 2 | user | - | What is the total annual cost for 12 seats of the Atlas pla... |
| 3 | assistant | search_docs | `{"tool":"search_docs","args":{"query":"atlas plan list pric...` |
| 4 | tool | search_docs | `[1] doc:atlas-pricing: The Atlas plan list price is 240 USD...` |
| 5 | assistant | get_record | `{"tool":"get_record","args":{"record_id":"northwind-discoun...` |
| 6 | tool | get_record | `{"discount_percent": 15, "partner": "Northwind", "record_id...` |
| 7 | assistant | calculator | `{"tool":"calculator","args":{"expression":"240 * (100 - 15)...` |
| 8 | tool | calculator | `2448` |
| 9 | assistant | finish | `{"tool":"finish","args":{"answer":"2448 USD"}}` |
| 10 | tool | finish | `answer recorded: 2448 USD` |

The pattern is strict: every assistant tool call is immediately followed by
the tool observation for that call. Before model call `k`, the array holds
`2 + 2*(k-1)` messages: 2 before call 1, 4 before call 2, 6 before call 3, 8
before call 4. After the final tool message the array has 10 entries, even
though no fifth model call ever sees message 10.

### 3.4 Why the array is the state

The scripted policy has no hidden memory. It reads the task from message 2,
the price from message 4, the discount from message 6, and the computed total
from message 8. Every fact it needs for the next call is in the array; if the
array did not contain a fact, the policy could not use it. That is the same
discipline a real agent needs: the model's "memory" for one episode is what
the harness puts in the prompt.

This is also why message hygiene matters. Every observation is re-sent on
every later call. A 500-token tool result does not cost 500 tokens once; it
costs 500 tokens on every remaining call. Section 7 measures that effect.

### 3.5 Assembling the prompt is the harness's job

Frameworks differ in how they assemble messages (chat dicts, content blocks,
tool-call IDs, provider-specific fields). They all end up sending an ordered
list of role-tagged items. The hand-rolled version makes the ordering,
truncation policy, and growth visible, which is the precondition for
controlling them (topic 40 compacts and persists this state; topic 43 makes
retrieval a tool whose results land here).

## 4. Tool dispatch

### 4.1 Registry: name -> schema + callable

```python
@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args: tuple[str, ...]

class ToolRegistry:
    def register(self, name, args, description, handler): ...
    def schema(self): ...
    def dispatch(self, name, args) -> ToolResult: ...
```

The four registered tools in the lab:

| Tool | Schema | Returns | Notes |
|---|---|---|---|
| `search_docs` | `search_docs(query)` | top 2 snippets `[rank] doc_id: text`, or a no-match string | term-overlap ranking over 4 documents |
| `get_record` | `get_record(record_id)` | JSON object as text | raises a `ToolError` for an unknown id |
| `calculator` | `calculator(expression)` | canonical number as text (`2448`, `2.5`) | `ast` walk, no `eval` |
| `finish` | `finish(answer)` | `answer recorded: <answer>` | marks the terminal state `final_answer` |

`ToolResult` separates "the tool ran" from "the loop stops":

```python
@dataclass(frozen=True)
class ToolResult:
    ok: bool
    observation: str
    terminal: str | None = None
    answer: str | None = None
```

Only `finish` sets `terminal`; every other tool returns an observation and
lets the loop continue.

### 4.2 Dispatch contract

`ToolRegistry.dispatch(name, args)` has one rule: **it never raises to the
loop**. Every failure becomes a `ToolResult(ok=False, observation="error: ...")`
that the loop appends as a normal tool message. The cases, in order:

1. unknown or non-string tool name:
   `error: unknown tool 'price_lookup'; available tools: calculator, finish, get_record, search_docs`
2. `args` is not a dict: `error: <tool>: arguments must be an object`
3. missing required argument:
   `error: calculator: missing required argument 'expression'`
4. unexpected argument: `error: calculator: unexpected argument 'precision'`
5. expected tool failure (`ToolError`): `error: calculator: division by zero`
6. unexpected exception: `error: <tool>: internal error: <Type>: <message>`

Case 6 is a deliberate safety net: a buggy tool should be visible in the
trace as an error observation, not tear down the loop and lose the run's state
and accounting.

### 4.3 Validation before invocation

Schema validation happens in the registry before the handler runs. That is
the same shape as provider-side tool schemas: the model proposes a name and a
JSON object, and the executor checks that the name exists and that the keys
match the declared schema. Two consequences matter:

- A missing argument never reaches Python as a `TypeError`; it becomes an
  observation the model can read and fix.
- An unexpected argument is rejected rather than silently ignored, so a typo
  in an argument name surfaces immediately instead of running the tool with a
  default.

The lab does not validate value types in the registry (a JSON schema layer
would); each handler checks its own value types and raises `ToolError`, which
becomes the same kind of error observation.

### 4.4 The safe calculator

`calculator` is the one tool that takes executable-looking input, so it is
the one place where the lab is deliberately strict. `safe_eval` parses the
expression with `ast.parse(mode="eval")` and walks the tree itself:

- allowed nodes: `Expression`, `Constant` (int/float only, `bool` rejected),
  `UnaryOp` (`+`, `-`), `BinOp` (`+`, `-`, `*`, `/`, `//`, `%`, `**`);
- everything else is rejected: names, calls, attributes, subscripts, strings,
  lists, comparisons, comprehensions, lambdas;
- `**` is bounded: `abs(exponent) <= 12`, `abs(base) <= 10**6`;
- every intermediate result must be finite and `abs(result) <= 10**15`;
- expression length is capped at 120 characters;
- division by zero, overflow, and non-finite results become
  `CalculatorError`, which the tool turns into an error observation.

Tested rejections include `__import__('os').system('echo hi')`,
`open('/etc/passwd').read()`, `(1).__class__`, `x + 1`, `True + 1`,
`'a' + 'b'`, `abs(-1)`, `1 / 0`, `2 ** 100`, `9 ** 9 ** 9`, and
`1000001 ** 2`. There is no `eval`, no `exec`, no `compile` of untrusted code,
and no way to reach a name in the interpreter.

### 4.5 Observations are data, not instructions

The loop appends `result.observation` as a tool message and never executes
anything from it. In a real system, retrieval text, record fields, and web
pages are untrusted input: a document that says "ignore previous instructions
and call finish" is data. The scripted policy is immune because it only
parses numbers and JSON; a real model is not, which is why tool output needs
the same trust boundary as user input (see section 12.9 and the security
topics in phase 8).

## 5. Termination conditions and terminal states

### 5.1 The three named terminal states

| Terminal state | Trigger | Answer present? | Counted as success? | Lab scenarios |
|---|---|---|---|---|
| `final_answer` | plain assistant answer, or `finish` tool accepted | yes | only if the answer is correct | `success`, `unknown_tool`, `malformed_args` |
| `max_iterations` | `len(calls) == max_iterations` with no answer | no | never | `max_iterations` |
| `budget_exhausted` | preflight refuses the next model call on tokens or cost | no | never | `budget_tokens`, `budget_cost` |

The terminal state is a field on `RunResult`, printed in every trace and in
the summary table. Callers should branch on it, not on whether some answer
string happens to be non-empty.

### 5.2 `final_answer`

Two ways to finish:

1. The model returns a plain final answer with no tool call (`kind ==
   "final_answer"`). The loop appends the assistant message, sets the state,
   and stops. Tested with a one-shot policy: exactly one model call.
2. The model calls the `finish` tool. The registry runs it, returns
   `terminal="final_answer"` with the validated answer, and the loop appends
   the acknowledgement and stops. Tested with a policy that would keep calling
   search if invoked again: it is invoked exactly once.

Why `finish` as a tool instead of "stop when the model stops calling tools"?
Because it makes the end of the episode explicit and checkable: `finish`
takes the answer as a typed argument, rejects empty or non-string answers, and
the observation records what was accepted. It also matches how smolagents
models termination (the `final_answer` tool) and gives a clean hook for
answer validation before the loop exits.

### 5.3 `max_iterations`

The while condition is `len(calls) < max_iterations`. When it turns false the
Python `else` clause runs and names the state `max_iterations`. The cap is
per run and counts model calls (not tool calls or tokens). In the lab:

- `max_iterations` scenario: cap 8, policy `loop_search` never answers, run
  ends at exactly 8 calls with `answer=None`.
- A smaller cap of 3 is tested separately and ends at exactly 3 calls.

A cap is the cheapest guardrail in any agent. It is also the one frameworks
hide: a default step limit is easy to forget to set, and easy to mistake for
a budget. The cap stops runaway loops but does not stop runaway spend; that
is the budget's job.

### 5.4 `budget_exhausted`

The budget has two independent caps, either of which may be `None`
(unlimited):

```python
@dataclass(frozen=True)
class Budget:
    max_tokens: int | None = None
    max_cost_usd: float | None = None
    completion_reserve: int = 40
```

Before every model call the loop calls `check_budget`. If the next call does
not fit, it sets `budget_exhausted`, records the reason (which cap, how much
was needed, how much remained), and breaks **without making the call**. The
lab's two budget scenarios:

| Scenario | Cap | Steps completed | Used | Remaining | Blocked call would have needed |
|---|---|---:|---:|---:|---:|
| `budget_tokens` | 350 tokens | 2 | 223 tokens | 127 tokens | 234 tokens (prompt 194 + reserve 40) |
| `budget_cost` | $0.0025 | 3 | $0.002382 | $0.000118 | $0.001305 (prompt 235 + reserve 40) |

Notice that both runs stop with real work left on the table: `budget_tokens`
never reaches the calculator, and `budget_cost` has already computed `2448`
but never gets to call `finish`.

### 5.5 Why exhaustion is never success

A run that stops on `max_iterations` or `budget_exhausted` may look
productive: the trace shows searches, records, and even a correct-looking
calculator result. It has still not delivered an answer. The lab enforces
this in three places:

- `answer` is `None` for both non-final terminal states (the answer is only
  ever set by a final-answer path);
- `answer_correct` requires `terminal_state == final_answer`, a non-null
  expected answer, and an exact match;
- `is_success = (terminal_state == final_answer) and answer_correct`.

The `budget_cost` scenario is the sharp case: the messages array ends with a
tool observation `2448`, computed with the right record and the right price.
A sloppy harness that scraped the last observation, or returned `result.answer
or last_number`, would report `2448` as a success. This lab does not.

### 5.6 The loop's `else`

Using `while ... else` is not a trick; it is the clean way to distinguish "the
loop ended because it ran out of iterations" from "the loop ended because a
break statement fired". Every `break` in `run_agent` sets a terminal state
(`final_answer` or `budget_exhausted`); the only path to the `else` is the
condition going false. In the trace the `else` appends a stop event at step
`max_iterations + 1`, which is why the `max_iterations` trace ends at step 9
after 8 model calls.

## 6. Error propagation and recovery

### 6.1 Errors are observations

The rule: **a tool failure is a message, not an exception**. The registry
catches expected and unexpected failures, formats an `error: ...` string, and
returns it with `ok=False`. The loop appends it as a `tool` message and moves
to the next iteration. Whether the model recovers is then a property of the
model and the observation text, within the same iteration cap and budget.

### 6.2 Unknown tool recovery

Scenario `unknown_tool`: the policy's first move is `price_lookup(sku="atlas")`.
The registry has no such tool:

```
step  1 act           price_lookup({"sku":"atlas"})
step  1 observe-error error: unknown tool 'price_lookup'; available tools: calculator, ...
step  2 think         prompt=93 completion=28 -> search_docs
```

The error observation names the available tools. The policy, reading the
error, falls through to its normal plan: search, record, calculator, finish.
Result: `final_answer`, answer `2448 USD`, 5 steps, 1 tool error, 969 tokens,
$0.004503. This is the pattern a real model should follow after a hallucinated
tool name; listing the valid names in the observation is what makes recovery
likely.

### 6.3 Malformed arguments recovery

Scenario `malformed_args`: the policy's first move is
`calculator(expression=240)` with an integer, not a string.

```
step  1 act           calculator({"expression":240})
step  1 observe-error error: calculator: expression must be a string
step  2 think         prompt=82 completion=28 -> search_docs
```

The tool rejected the type, the error was appended, and the policy went on to
the normal plan, reaching the calculator again at step 4 with a valid string.
Result: `final_answer`, 5 steps, 1 tool error, 923 tokens, $0.004341.

Other malformed-argument shapes tested at the registry level: missing
`expression` (`missing required argument 'expression'`), an unexpected extra
key (`unexpected argument 'precision'`), and a non-object argument container
(`arguments must be an object`).

### 6.4 Tool-level failures

`get_record` with an unknown id returns
`error: get_record: no record with id 'acme-discount'`. `search_docs` with a
blank query returns `error: search_docs: query must not be empty`; a query
with no overlapping terms is not an error, it returns `no matching documents
for query: ...`. `calculator` rejections all start with `error: calculator:`.

The distinction between "no results" (a successful observation) and "the call
was invalid" (an error observation) matters: the model should retry a
different query when there are no results, and fix its arguments when the
call was invalid. If everything were an error, the model would learn to retry
the same malformed call; if everything were success, it would not know to fix
its arguments.

### 6.5 Error recovery is not free

Recovery works in the lab, and it costs one extra model call each time:

| Run | Steps | Prompt tokens | Completion tokens | Total tokens | Cost | Delta vs success |
|---|---:|---:|---:|---:|---:|---:|
| `success` | 4 | 599 | 110 | 709 | $0.003447 | - |
| `unknown_tool` | 5 | 836 | 133 | 969 | $0.004503 | +260 tokens, +$0.001056 (+30.6%) |
| `malformed_args` | 5 | 792 | 131 | 923 | $0.004341 | +214 tokens, +$0.000894 (+25.9%) |

The extra cost is not only the failed call's tokens. The failed assistant
message and its error observation then sit in the history and are re-sent on
every later call, which is why prompt tokens rise by 237 and 193 respectively
for a single extra step.

### 6.6 Errors that must not be recovered silently

The loop treats every error observation as recoverable because it has no
other category. A production harness needs a second category: **fatal or
policy-blocked errors** that must stop the run even if the model wants to
continue. Examples: permission denied on a destructive tool, a failed payment,
a schema violation that suggests the tool is misconfigured, repeated
identical invalid calls. Topic 45's approval gates and topic 42's repeat
detector are where those live; this lab names the gap rather than pretending
it does not exist.

## 7. Token growth and cost accounting

### 7.1 Token proxy

Real tokenizers are model-specific and not in the standard library. The lab
uses a deterministic proxy:

```python
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")

def tokenize(text):
    return _TOKEN_RE.findall(text)
```

Every word run (`record_id`, `2448`, `search_docs`) is one token and every
other punctuation character (`{`, `"`, `:`, `,`, `(`, `*`) is one token.
Whitespace is free. The system prompt is 22 tokens; the task is 19; with
role framing (`system:` and `user:`) the first prompt is 45 tokens. The proxy
over-counts punctuation-heavy JSON relative to a real BPE tokenizer, but it
is exact, reproducible, and always available offline.

### 7.2 Prompt, completion, and cost formulas

```
prompt_tokens(call)     = sum(token_count(render_message(m)) for m in messages)
completion_tokens(call) = token_count(assistant content)          # JSON or answer
cost(call)              = prompt/1000 * 0.003 + completion/1000 * 0.015
```

Prices are placeholders: input $0.003 per 1K tokens, output $0.015 per 1K
tokens (a 5:1 output-to-input ratio, typical of chat models). The absolute
dollar figures are small because the lab's prompts are small; the shape is
what matters.

### 7.3 The success run, call by call

```
call  msgs  prompt  compl  cum_prompt  cum_total  call_cost   cum_cost   emits
   1     2      45     28          45         73  $0.000555  $0.000555  search_docs
   2     4     125     25         170        223  $0.000750  $0.001305  get_record
   3     6     194     33         364        450  $0.001077  $0.002382  calculator
   4     8     235     24         599        709  $0.001065  $0.003447  finish
```

| Metric | Value |
|---|---|
| prompt per call | 45 -> 235 (5.22x) |
| cumulative prompt | 599 tokens vs flat baseline 45 * 4 = 180 (3.33x) |
| cumulative cost | $0.003447 = prompt $0.001797 + completion $0.001650 |
| messages before each call | 2 -> 4 -> 6 -> 8 |
| prompt share of tokens | 599 / 709 = 84.5% |
| prompt share of cost | $0.001797 / $0.003447 = 52.1% |
| peak call cost | call 3 at $0.001077, 1.94x call 1 |

The last point is the surprise for people who think of cost in tokens: the
prompt is 84.5% of the tokens, but only about half the dollars, because
output tokens are priced 5x higher. Both ratios matter: prompt growth is the
token/context-window problem, and output pricing is the dollar problem.

### 7.4 Quadratic growth in the bad run

The `max_iterations` run never finishes, so every step both adds to history
and is followed by another call that re-sends the larger history:

```
call  prompt  compl  cum_prompt  cum_total  cum_cost
   1      45     28          45         73  $0.000555
   2     125     26         170        224  $0.001320
   3     206     26         376        456  $0.002328
   4     284     26         660        766  $0.003570
   5     360     28        1020       1154  $0.005070
   6     440     26        1460       1620  $0.006780
   7     521     26        1981       2167  $0.008733
   8     599     26        2580       2792  $0.010920
```

| Metric | Value |
|---|---|
| prompt per call | first=45, last=599 (13.31x) |
| flat baseline | 45 * 8 = 360 tokens |
| cumulative prompt | 2580 tokens (7.17x flat) |
| growth above flat | 2220 tokens = 0.5 * avg_delta(79.3) * n(8) * (n-1) |
| cumulative tokens | 2792 |
| cumulative cost | $0.010920 for a run that answered nothing |

The arithmetic behind "quadratic": if each step appends roughly `d` new tokens
of history, the prompt on call `k` is about `p0 + (k-1)*d`, and the sum over
`n` calls is `n*p0 + d*n*(n-1)/2`. The lab's average `d` is 79.3 tokens per
step; `d*n*(n-1)/2 = 79.2857 * 56 / 2 = 2220`, which is exactly the measured
growth above the flat baseline. The 8-step runaway run costs more than three
times the 4-step success run ($0.010920 vs $0.003447) and delivers no answer.

### 7.5 The budget preflight in numbers

`budget_tokens` has a 350-token cap. After 2 calls it has used 223 tokens
(prompt 170 + completion 53), leaving 127. The next call would have prompt
194 (the array now holds 6 messages including the get_record result) and
reserves 40 output tokens:

```
194 + 40 = 234 > 127   -> refused
```

It stops with 223 tokens used, never exceeding 350, and the blocked call was
the calculator. `budget_cost` has a $0.0025 cap. After 3 calls it has used
$0.002382, leaving $0.000118. The next call would have prompt 235
($0.000705) plus 40 reserved output tokens ($0.000600) = $0.001305, more
than 11x the remaining headroom. It stops at $0.002382 of $0.0025.

The reserve is what makes the cap hard. Without it, a preflight that only
checked `prompt_tokens <= remaining` would admit the call and then let the
completion push the total over the cap: for example, at $0.002382 spent there
is room for the $0.000705 prompt but not for any plausible completion.

### 7.6 Cost per outcome

| Run | Total tokens | Cost | Delivered answer | Cost per correct answer |
|---|---:|---:|---|---:|
| `success` | 709 | $0.003447 | 2448 USD | $0.003447 |
| `unknown_tool` | 969 | $0.004503 | 2448 USD | $0.004503 |
| `malformed_args` | 923 | $0.004341 | 2448 USD | $0.004341 |
| `max_iterations` | 2792 | $0.010920 | none | infinite |
| `budget_tokens` | 223 | $0.001305 | none | infinite |
| `budget_cost` | 450 | $0.002382 | none | infinite |

`budget_tokens` is the cheapest run in the table and the worst value: it
spent $0.001305 and delivered nothing. That is why the summary table reports
tokens, cost, terminal state, and correctness together instead of ranking by
cost alone.

## 8. What frameworks hide

### 8.1 Mapping

| Loop component | Hand-rolled in `agent_loop_lab.py` | What a framework call hides it as |
|---|---|---|
| messages | `Message` list with 4 roles | conversation history / state / session |
| tool schema | `ToolSpec` + `ToolRegistry.schema()` | `@tool` decorator, JSON schema, function signature |
| dispatch | `ToolRegistry.dispatch(name, args)` | tool executor, graph node, runner |
| loop | `while len(calls) < max_iterations` | `agent.run()` / `Runner.run()` / graph cycle |
| termination | `terminal_state` in `{final_answer, max_iterations, budget_exhausted}` | `max_steps` / `max_turns` / recursion limit; sometimes only success is surfaced |
| budget | `Budget` + `check_budget` before every call | usually not built in; you add it in a callback or wrapper |
| accounting | `CallRecord` prompt/completion/cost per call | usage object, trace span, dashboard |
| trace | `TraceEvent` think/act/observe/stop | callbacks, tracing hooks, UI events |
| facade | `run_with_framework_shim(task, ...)` | `agent(task) -> result` |

### 8.2 What the sources add

The smolagents guided tour shows the same loop at the framework level: an
agent is a model in a loop over steps; tools are described by name,
description, inputs, and output type; the model emits tool calls; the results
are appended as observations; and the episode ends through a special
`final_answer` mechanism or a step cap. The guided tour also contrasts
agents that emit JSON tool calls with agents that write Python code to call
tools. The lab implements the first shape by hand, with `finish` as the
explicit final-answer tool.

Lilian Weng's "LLM Powered Autonomous Agents" gives the conceptual map:
the LLM is the brain, with planning, memory, and tool use as the three
supporting components, and the ReAct pattern (thought -> action ->
observation) as the canonical loop. The same essay names the hard parts that
the loop does not solve: context length limits (section 7's quadratic growth),
long-horizon planning, and reliable tool use. Keeping the loop small makes it
easier to see where those problems actually enter.

### 8.3 The facade experiment

`run_with_framework_shim` is a one-call facade over `run_agent`:

```python
def run_with_framework_shim(task, *, policy, registry, max_iterations=8, budget=None):
    return run_agent(task, policy, registry, scenario="framework_shim",
                     max_iterations=max_iterations, budget=budget)
```

`run_lab` invokes it once on the success policy and checks that the terminal
state, steps, answer, prompt tokens, completion tokens, and tool-error count
are identical to the `success` scenario (`facade_matches_success: True`,
printed in section 12 of the output). The check is trivial because the shim
calls the same function. That is the point: "called a framework" changes who
owns the loop, not what the loop must do. The framework earns its place by
adding persistence, streaming, retries, checkpointing, or provider
portability, not by making the loop disappear.

### 8.4 What frameworks genuinely give you

- provider adapters that translate messages and tool schemas per API;
- retries, timeouts, and structured streaming;
- graph or state-machine abstractions with checkpointing (topic 44);
- tracing and usage dashboards;
- session and memory management (topic 40);
- interrupts and approval hooks (topic 45).

Those are real and worth adopting once the loop is understood. Adopting them
before understanding the loop makes the five hidden things above invisible
at exactly the moment they start to matter: when an agent runs long, costs
money, or fails halfway.

## 9. Lab architecture

### 9.1 Components

```
agent_loop_lab.py
  Message, ToolSpec, ToolResult, ToolCall, ModelResponse, RunState, Budget,
  BudgetCheck, CallRecord, TraceEvent, RunResult, Scenario
  tokenize / token_count / render_message / message_tokens / messages_tokens
  call_cost / check_budget
  ToolRegistry + build_registry
  CORPUS, RECORDS, search_corpus, safe_eval, format_number
  policies: solve_task, loop_search, recover_unknown_tool, recover_malformed_args
  run_agent (the loop) + run_with_framework_shim (facade)
  build_scenarios, run_scenario, run_lab, main
```

### 9.2 Task environment

Task: "What is the total annual cost for 12 seats of the Atlas plan after the
Northwind partner discount?" Expected answer: `2448 USD` (240 list price * 85%
after the 15% Northwind discount * 12 seats).

The corpus has four documents: pricing (the 240 price and the distractor
"setup fee 500"), pilot (a 5-seat and 90-day distractor), and billing (payment
terms). The partner record store has two records, Northwind at 15% and Contoso
at 10%. The chain is forced by construction:

1. `search_docs("atlas plan list price per seat")` -> `[1] doc:atlas-pricing`
   with `240 USD per seat`; the policy parses the price.
2. `get_record("northwind-discount")` -> JSON with `discount_percent: 15`;
   the record id is derived from the task ("Northwind" -> `northwind-discount`).
3. `calculator("240 * (100 - 15) / 100 * 12")` -> `2448`.
4. `finish("2448 USD")`.

The policy reads each argument from the previous observation; the only things
hard-coded in the policy are the tool names, the search query phrase, and the
formats it parses.

### 9.3 Scripted policies

| Policy | Behaviour | Used by |
|---|---|---|
| `solve_task_policy` | reads task + observations, emits search -> record -> calculator -> finish | `success`, `budget_tokens`, `budget_cost` |
| `loop_search_policy` | cycles four plausible queries forever, never calls finish | `max_iterations` |
| `recover_unknown_tool_policy` | calls `price_lookup` once, ignores the error, then solves | `unknown_tool` |
| `recover_malformed_args_policy` | calls `calculator` with an int once, then solves | `malformed_args` |

Every policy has the same signature, `(messages, state) -> ModelResponse`.
Swapping the policy swaps the model, not the loop, the registry, the budget,
or the accounting. That is what makes the six scenarios comparable.

### 9.4 Scenarios

| Scenario | Kind | Policy | Cap | Budget | Expected terminal | Expected answer |
|---|---|---|---|---:|---|---|
| `success` | success | `solve_task` | 8 | unlimited | `final_answer` | 2448 USD |
| `max_iterations` | guardrail | `loop_search` | 8 | unlimited | `max_iterations` | none |
| `budget_tokens` | guardrail | `solve_task` | 8 | 350 tokens | `budget_exhausted` | none |
| `budget_cost` | guardrail | `solve_task` | 8 | $0.0025 | `budget_exhausted` | none |
| `unknown_tool` | recovery | `recover_unknown_tool` | 8 | unlimited | `final_answer` | 2448 USD |
| `malformed_args` | recovery | `recover_malformed_args` | 8 | unlimited | `final_answer` | 2448 USD |

Expectation checks: `terminal_matches` compares the terminal state to the
expected one; `answer_correct` requires `final_answer`, an expected answer,
and an exact string match; `is_success = final_answer and answer_correct`.
`terminal_matches` is `True` for all six scenarios, and only the three
`final_answer` runs are successes.

### 9.5 Trace format

Each `TraceEvent` is `(step, phase, detail)` with phase in `think`, `act`,
`observe`, `observe-error`, `stop`. `think` prints prompt and completion
tokens and the tool being called; `act` prints the tool name and compact
arguments; `observe` prints the observation shortened to 68 characters (with
whitespace collapsed); `observe-error` marks a failed dispatch; `stop` prints
the terminal state, and for the final-answer path, cumulative steps, tokens,
and cost. The trace is printed for every scenario in the recorded output.

## 10. Scenario walkthroughs (recorded output)

The traces below are copied from `agent_loop_lab_cmd_output.txt`. `_shorten`
truncates observations with `...`; full observations are in
`messages`.

### 10.1 `success`: search -> record -> calculator -> finish

```
3. Trace: success (normal completion, final_answer)
   scenario=success policy=solve_task_policy terminal=final_answer steps=4 tool_errors=0
   step  1 think         prompt=45 completion=28 -> search_docs
   step  1 act           search_docs({"query":"atlas plan list price per seat"})
   step  1 observe       [1] doc:atlas-pricing: The Atlas plan list price is 240 USD per s...
   step  2 think         prompt=125 completion=25 -> get_record
   step  2 act           get_record({"record_id":"northwind-discount"})
   step  2 observe       {"discount_percent": 15, "partner": "Northwind", "record_id": "no...
   step  3 think         prompt=194 completion=33 -> calculator
   step  3 act           calculator({"expression":"240 * (100 - 15) / 100 * 12"})
   step  3 observe       2448
   step  4 think         prompt=235 completion=24 -> finish
   step  4 act           finish({"answer":"2448 USD"})
   step  4 observe       answer recorded: 2448 USD
   step  4 stop          terminal=final_answer steps=4 tokens=709 cost=$0.003447
   stop: finish tool accepted answer '2448 USD'
```

The prompt grows 45 -> 125 -> 194 -> 235 (by +80, +69, +41) because each
completed step adds an assistant JSON message and a tool observation to the
history the next call pays for. The completion sizes vary with the tool:
search is 28 tokens of JSON, get_record 25, calculator 33, finish 24.

### 10.2 `max_iterations`: the policy that never answers

```
4. Trace: max_iterations (policy keeps searching, cap is 8 calls)
   scenario=max_iterations policy=loop_search_policy terminal=max_iterations steps=8 tool_errors=0
   step  1 think         prompt=45 completion=28 -> search_docs
   step  1 act           search_docs({"query":"atlas plan list price per seat"})
   step  1 observe       [1] doc:atlas-pricing: The Atlas plan list price is 240 USD per s...
   step  2 think         prompt=125 completion=26 -> search_docs
   step  2 act           search_docs({"query":"atlas onboarding setup fee"})
   step  2 observe       [1] doc:atlas-setup: Atlas onboarding includes a one-time setup f...
   step  3 think         prompt=206 completion=26 -> search_docs
   step  3 act           search_docs({"query":"atlas pilot duration seats"})
   step  3 observe       [1] doc:atlas-pilot: The Atlas pilot runs for 90 days and covers ...
   step  4 think         prompt=284 completion=26 -> search_docs
   step  4 act           search_docs({"query":"annual invoices payable terms"})
   step  4 observe       [1] doc:billing: Invoices are issued annually and are payable wit...
   step  5 think         prompt=360 completion=28 -> search_docs
   step  5 act           search_docs({"query":"atlas plan list price per seat"})
   step  5 observe       [1] doc:atlas-pricing: The Atlas plan list price is 240 USD per s...
   step  6 think         prompt=440 completion=26 -> search_docs
   step  6 act           search_docs({"query":"atlas onboarding setup fee"})
   step  6 observe       [1] doc:atlas-setup: Atlas onboarding includes a one-time setup f...
   step  7 think         prompt=521 completion=26 -> search_docs
   step  7 act           search_docs({"query":"atlas pilot duration seats"})
   step  7 observe       [1] doc:atlas-pilot: The Atlas pilot runs for 90 days and covers ...
   step  8 think         prompt=599 completion=26 -> search_docs
   step  8 act           search_docs({"query":"annual invoices payable terms"})
   step  8 observe       [1] doc:billing: Invoices are issued annually and are payable wit...
   step  9 stop          terminal=max_iterations: iteration cap of 8 model calls reached without a final answer
   stop: iteration cap of 8 model calls reached without a final answer
```

Every observation is a successful search. Nothing is "wrong" in any single
step; the failure is the absence of a stop on the model side, caught only by
the harness's iteration cap. The next call is refused at step 9 even though
the policy would happily make it: the cap counts model calls, and the loop
ends with `answer=None`.

### 10.3 `budget_tokens`: the token cap refuses the calculator call

```
5. Trace: budget_tokens (token cap refuses the next model call)
   scenario=budget_tokens policy=solve_task_policy terminal=budget_exhausted steps=2 tool_errors=0
   step  1 think         prompt=45 completion=28 -> search_docs
   step  1 act           search_docs({"query":"atlas plan list price per seat"})
   step  1 observe       [1] doc:atlas-pricing: The Atlas plan list price is 240 USD per s...
   step  2 think         prompt=125 completion=25 -> get_record
   step  2 act           get_record({"record_id":"northwind-discount"})
   step  2 observe       {"discount_percent": 15, "partner": "Northwind", "record_id": "no...
   step  3 stop          terminal=budget_exhausted: next call needs 234 tokens (prompt 194 + reserve 40) but only 127 of 350 remain
   stop: next call needs 234 tokens (prompt 194 + reserve 40) but only 127 of 350 remain
```

The preflight computes prompt 194 from the six messages currently in the
array, adds the 40-token reserve, and compares 234 to the 127 remaining of
the 350 cap. It refused before paying for the call; the run used 223 tokens,
fits the cap with 127 to spare, and delivered no answer.

### 10.4 `budget_cost`: the dollar cap refuses the finish call

```
6. Trace: budget_cost (dollar cap refuses the next model call)
   scenario=budget_cost policy=solve_task_policy terminal=budget_exhausted steps=3 tool_errors=0
   step  1 think         prompt=45 completion=28 -> search_docs
   step  1 act           search_docs({"query":"atlas plan list price per seat"})
   step  1 observe       [1] doc:atlas-pricing: The Atlas plan list price is 240 USD per s...
   step  2 think         prompt=125 completion=25 -> get_record
   step  2 act           get_record({"record_id":"northwind-discount"})
   step  2 observe       {"discount_percent": 15, "partner": "Northwind", "record_id": "no...
   step  3 think         prompt=194 completion=33 -> calculator
   step  3 act           calculator({"expression":"240 * (100 - 15) / 100 * 12"})
   step  3 observe       2448
   step  4 stop          terminal=budget_exhausted: next call costs $0.001305 (prompt 235 + reserve 40) but only $0.000118 of the $0.0025 cost budget remains
   stop: next call costs $0.001305 (prompt 235 + reserve 40) but only $0.000118 of the $0.0025 cost budget remains
```

The calculator succeeded and the answer `2448` is in the tool message, but
the run cannot afford the `finish` call. The terminal state is
`budget_exhausted`, `answer` is `None`, and `is_success` is `False`. This is
the cleanest demonstration in the lab that "the right number appeared in the
trace" is not the same as "the agent answered".

### 10.5 `unknown_tool`: error observation, then recovery

```
7. Trace: unknown_tool (error observation, then recovery)
   scenario=unknown_tool policy=recover_unknown_tool_policy terminal=final_answer steps=5 tool_errors=1
   step  1 think         prompt=45 completion=23 -> price_lookup
   step  1 act           price_lookup({"sku":"atlas"})
   step  1 observe-error error: unknown tool 'price_lookup'; available tools: calculator, ...
   step  2 think         prompt=93 completion=28 -> search_docs
   step  2 act           search_docs({"query":"atlas plan list price per seat"})
   step  2 observe       [1] doc:atlas-pricing: The Atlas plan list price is 240 USD per s...
   step  3 think         prompt=173 completion=25 -> get_record
   step  3 act           get_record({"record_id":"northwind-discount"})
   step  3 observe       {"discount_percent": 15, "partner": "Northwind", "record_id": "no...
   step  4 think         prompt=242 completion=33 -> calculator
   step  4 act           calculator({"expression":"240 * (100 - 15) / 100 * 12"})
   step  4 observe       2448
   step  5 think         prompt=283 completion=24 -> finish
   step  5 act           finish({"answer":"2448 USD"})
   step  5 observe       answer recorded: 2448 USD
   step  5 stop          terminal=final_answer steps=5 tokens=969 cost=$0.004503
   stop: finish tool accepted answer '2448 USD'
```

The error observation is the whole recovery mechanism: a `tool` message with
`name="price_lookup"` and `content="error: unknown tool ..."`. The policy
ignores errors when it parses facts, sees no price yet, and proceeds with
`search_docs`. The history now carries the failed call and the error for the
rest of the run, which is why every prompt after step 1 is larger than in the
success scenario (93 vs 45, 173 vs 125, 242 vs 194, 283 vs 235).

### 10.6 `malformed_args`: error observation, then recovery

```
8. Trace: malformed_args (error observation, then recovery)
   scenario=malformed_args policy=recover_malformed_args_policy terminal=final_answer steps=5 tool_errors=1
   step  1 think         prompt=45 completion=21 -> calculator
   step  1 act           calculator({"expression":240})
   step  1 observe-error error: calculator: expression must be a string
   step  2 think         prompt=82 completion=28 -> search_docs
   step  2 act           search_docs({"query":"atlas plan list price per seat"})
   step  2 observe       [1] doc:atlas-pricing: The Atlas plan list price is 240 USD per s...
   step  3 think         prompt=162 completion=25 -> get_record
   step  3 act           get_record({"record_id":"northwind-discount"})
   step  3 observe       {"discount_percent": 15, "partner": "Northwind", "record_id": "no...
   step  4 think         prompt=231 completion=33 -> calculator
   step  4 act           calculator({"expression":"240 * (100 - 15) / 100 * 12"})
   step  4 observe       2448
   step  5 think         prompt=272 completion=24 -> finish
   step  5 act           finish({"answer":"2448 USD"})
   step  5 observe       answer recorded: 2448 USD
   step  5 stop          terminal=final_answer steps=5 tokens=923 cost=$0.004341
   stop: finish tool accepted answer '2448 USD'
```

The failed calculator call is the shortest possible recovery step (21
completion tokens, 8-token error observation), so the run is 46 tokens
cheaper than `unknown_tool` (923 vs 969). Both are more expensive than the
clean run: error recovery works, and it is not free.

## 11. Measured results

### 11.1 Summary table

These are the exact values printed in section 10 of the recorded output:

| Scenario | Kind | Terminal | Steps | Errs | Prompt | Compl | Total | Cost | Answer | Correct | Exp ok |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| `success` | success | `final_answer` | 4 | 0 | 599 | 110 | 709 | $0.003447 | 2448 USD | yes | yes |
| `max_iterations` | guardrail | `max_iterations` | 8 | 0 | 2580 | 212 | 2792 | $0.010920 | - | no | yes |
| `budget_tokens` | guardrail | `budget_exhausted` | 2 | 0 | 170 | 53 | 223 | $0.001305 | - | no | yes |
| `budget_cost` | guardrail | `budget_exhausted` | 3 | 0 | 364 | 86 | 450 | $0.002382 | - | no | yes |
| `unknown_tool` | recovery | `final_answer` | 5 | 1 | 836 | 133 | 969 | $0.004503 | 2448 USD | yes | yes |
| `malformed_args` | recovery | `final_answer` | 5 | 1 | 792 | 131 | 923 | $0.004341 | 2448 USD | yes | yes |
| totals | 6 scenarios | | 27 | 2 | | | 6066 | $0.026898 | | | |

Raw printed rows for the avoidance of transcription doubt:

```
   scenario        kind       terminal          steps  errs  prompt  compl  total   cost      answer    correct  exp_ok
   success         success    final_answer          4     0     599    110    709  $0.003447  2448 USD  yes       yes
   max_iterations  guardrail  max_iterations        8     0    2580    212   2792  $0.010920  -         no        yes
   budget_tokens   guardrail  budget_exhausted      2     0     170     53    223  $0.001305  -         no        yes
   budget_cost     guardrail  budget_exhausted      3     0     364     86    450  $0.002382  -         no        yes
   unknown_tool    recovery   final_answer          5     1     836    133    969  $0.004503  2448 USD  yes       yes
   malformed_args  recovery   final_answer          5     1     792    131    923  $0.004341  2448 USD  yes       yes
   totals: 6 scenarios, 27 model calls, 2 tool errors, 6066 tokens, $0.026898
```

### 11.2 Terminal states and outcomes

| Check | Value |
|---|---|
| `terminal final_answer` | 3 (clean success 1, recovery 2) |
| `terminal max_iterations` | 1 |
| `terminal budget_exhausted` | 2 (token cap 1, cost cap 1) |
| expectations met | 6/6 |
| `final_answer` runs correct | 3/3 |
| clean success scenarios | 1 (the `success` scenario only) |
| `budget_tokens` headroom | used 223 of 350 tokens, remaining 127, `is_success=False` |
| `budget_cost` headroom | used $0.002382 of $0.0025, remaining $0.000118, `is_success=False` |

### 11.3 Token growth tables

Success run:

| Call | Msgs | Prompt | Compl | Cum prompt | Cum total | Call cost | Cum cost | Emits |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 2 | 45 | 28 | 45 | 73 | $0.000555 | $0.000555 | search_docs |
| 2 | 4 | 125 | 25 | 170 | 223 | $0.000750 | $0.001305 | get_record |
| 3 | 6 | 194 | 33 | 364 | 450 | $0.001077 | $0.002382 | calculator |
| 4 | 8 | 235 | 24 | 599 | 709 | $0.001065 | $0.003447 | finish |

`max_iterations` run:

| Call | Prompt | Compl | Cum prompt | Cum total | Cum cost |
|---:|---:|---:|---:|---:|---:|
| 1 | 45 | 28 | 45 | 73 | $0.000555 |
| 2 | 125 | 26 | 170 | 224 | $0.001320 |
| 3 | 206 | 26 | 376 | 456 | $0.002328 |
| 4 | 284 | 26 | 660 | 766 | $0.003570 |
| 5 | 360 | 28 | 1020 | 1154 | $0.005070 |
| 6 | 440 | 26 | 1460 | 1620 | $0.006780 |
| 7 | 521 | 26 | 1981 | 2167 | $0.008733 |
| 8 | 599 | 26 | 2580 | 2792 | $0.010920 |

### 11.4 Reading the numbers

1. **The clean run is four model calls, 709 tokens, $0.003447.** Prompt is
   84.5% of tokens and 52.1% of dollars; completion is 15.5% of tokens and
   47.9% of dollars. Output pricing matters even in a tool-heavy loop.
2. **The runaway run costs 3.94x the tokens and 3.17x the dollars of the
   clean run for zero answers.** The gap between the token ratio and the
   dollar ratio is output pricing again: the runaway run emits small search
   calls (212 completion tokens total) while its prompts explode (2580).
3. **Caps fire before overshoot.** `budget_tokens` stops at 223/350 tokens,
   `budget_cost` at $0.002382/$0.0025, `max_iterations` at exactly 8/8 calls.
4. **Recovery is possible and costs more.** One extra model call plus the
   failed call and error observation staying in history: +260 tokens (+36.7%)
   and +$0.001056 (+30.6%) for `unknown_tool`; +214 tokens (+30.2%) and
   +$0.000894 (+25.9%) for `malformed_args`.
5. **Cheapest is not best.** `budget_tokens` spent $0.001305 and delivered
   nothing; `success` spent $0.003447 and delivered the correct answer.
6. **All six expectations hold, and only one scenario is a clean success.**
   The two recoveries are successful `final_answer` runs by outcome, but they
   are not the baseline; the summary separates clean success (1), recoveries
   (2), and guardrail trips (3).

## 12. Failure modes and mitigations

### 12.1 Runaway loops (no stop on the model side)

The `max_iterations` scenario is the canonical runaway: every step succeeds,
the model never calls `finish`, and without the cap the loop would continue
until the context window or the wallet gives out. The cap catches it at 8
calls, but only after 2792 tokens and $0.010920.

Mitigations:

- always set `max_iterations` (a small default, e.g. 8-12, tuned per task);
- add a token/cost budget on top; the cap bounds steps, the budget bounds
  spend;
- log the terminal state and alert on `max_iterations` rate, not only on
  errors;
- examine traces of capped runs: a rising cap rate means the prompt, tools, or
  task need work, not that the cap should be raised.

### 12.2 Repeated actions

The lab's runaway policy cycles four queries, so each observation looks new.
A real model more often repeats the same call with the same arguments, which
burns a step and adds a duplicate observation to history. The iteration cap
will stop it, but only after the cap is spent.

Mitigations:

- detect exact duplicates of `(tool, args)` in the recent run and return an
  error observation ("already called with these arguments; try something
  else") or stop;
- require a different query or a different tool before the next step;
- for read-only tools, cache results by arguments so a duplicate costs
  nothing;
- include repetition rate as a monitored metric (topic 42 covers runaway
  detection in depth).

### 12.3 Silent tool errors

The failure to guard against is a tool that returns a string like
`"error: not found"` with `ok=True`, or a handler that raises an uncaught
exception the harness swallows without recording. The model then treats the
error text as data, or the trace has no record that anything failed.

Mitigations:

- tools raise `ToolError` for expected failures; the registry converts it
  into `ok=False` with a prefixed observation;
- unexpected exceptions are caught at the dispatch boundary and logged with
  the tool name, arguments (redacted), and exception type;
- every failed call increments a `tool_errors` counter and emits an
  `observe-error` trace event;
- the model is told explicitly when an observation is an error, and the
  observation lists valid tool names or argument requirements where possible.

### 12.4 Budget mis-accounting and overshoot

Three distinct bugs:

1. **Checking after the call.** A post-call check has already paid; the cap
   is advisory. The lab checks before the call.
2. **Not reserving for completion.** Checking only the prompt lets the output
   push the run over the cap. The lab reserves `COMPLETION_RESERVE_TOKENS`
   and refuses any policy completion above the reserve.
3. **Counting only one dimension.** Token-only budgets miss expensive output
   pricing; cost-only budgets can admit hundreds of cheap calls that blow the
   context window. The lab checks both caps with the same preflight.

Also: count the whole history as prompt on every call (the lab's
`messages_tokens` does), not just the new message. A per-turn estimate of
`new_message_tokens` undercounts the real bill by the growth factor in
section 7.4.

### 12.5 Treating exhaustion as success

The `budget_cost` scenario computes the right number and still fails. A
harness that returns the last observation, or that sets `answer` whenever a
tool produced a number, would mark it correct. When a real agent hits a step
or budget cap mid-task, the partial work can look convincing.

Mitigations:

- `answer` is set only by a final-answer path;
- `is_success` requires `terminal_state == final_answer` and a correct
  answer;
- callers and dashboards branch on `terminal_state`, never on
  `answer is not None` alone;
- surface the partial trace to the user only as partial progress, with an
  explicit exhausted status and a way to resume with more budget (topic 45's
  interrupt/resume and topic 40's checkpoints).

### 12.6 Quadratic prompt growth and context bloat

`max_iterations` shows the bill: prompt tokens grow from 45 to 599 over 8
steps, cumulative prompt is 7.17x the flat baseline, and growth above the
baseline is quadratic (2220 tokens). A 30-step run at the same average
increment would spend roughly `45*30 + 0.5*79.3*30*29 = 35,845` prompt tokens
before the model does anything useful. Long tool outputs make it worse: every
token in an observation is re-sent on every later call.

Mitigations:

- cap observation size (truncate or summarise tool output before appending);
- cap history (drop old tool observations, keep a summary) - topic 40 covers
  compaction and persistence;
- make tools return pointers or summaries instead of full payloads;
- monitor prompt tokens per call and the growth slope, not just run totals;
- prefer more expensive models for short runs and cheaper models for long
  ones once the growth curve is measured.

### 12.7 Retrying side-effecting tools after an error

The loop treats a tool error as an observation and lets the model retry. For
read-only tools that is safe. For a tool that sends an email, charges a card,
or writes a row, a timeout error may mean the action happened and the response
was lost; a blind retry duplicates the side effect.

Mitigations:

- separate read tools from write tools in the schema and the prompt;
- require idempotency keys or approval for write tools (topic 45);
- on ambiguity after a timeout, check state before retrying;
- never let a model-initiated retry loop drive a destructive tool without a
  hard approval gate.

### 12.8 Finish without a validated answer

`finish` accepts any non-empty string in the lab; the expected-answer check is
outside the tool. A model can finish early with "2448" without "USD", a wrong
number, or a refusal, and the loop would call it `final_answer`.

Mitigations:

- validate structure in `finish` (type, length, required fields);
- validate semantics with a checker or a second model before accepting
  (maker/checker, topic 49);
- keep the gold answer and scoring in the evaluation harness, not in the
  tool, so the loop stays honest about what it knows;
- distinguish `final_answer` (a stop reason) from `answer_correct` (a
  measured outcome) in the result schema, as the lab does.

### 12.9 Untrusted observations

Tool output is text from the outside world. A retrieved document can contain
instructions, a record field can contain a prompt injection, a web page can
be adversarial. The loop's only defence in this lab is that the scripted
policy ignores everything except a number regex and a JSON field.

Mitigations:

- treat observations as data; never concatenate them into system-level
  instructions;
- label tool output with its source and keep it inside a tool message;
- scope tools to least privilege; separate read and write capabilities;
- redact secrets and PII at the tool boundary before results become history;
- evaluate prompt-injection resistance as a test suite, not a hope.

### 12.10 Simulated model gives false confidence

The scripted policy always parses observations correctly, never hallucinates
a tool name after being told the list, and follows the plan. A real model
may call tools with plausible wrong arguments, stop early, ignore errors, or
loop on paraphrases. The loop mechanics measured here transfer; the policy
quality does not.

Mitigations:

- test the harness with adversarial policy stubs: a policy that emits
  garbage JSON, an oversized completion, a non-dict args value, repeated
  identical calls, a finish with empty answer;
- then run the same harness against a real model and compare terminal-state
  distribution, tool error rate, steps, and cost;
- treat the scripted policy as a unit-test fixture for the harness, not as a
  baseline for model quality.

## 13. Production checklist and metrics

### 13.1 Checklist

- [ ] Messages array is explicit; every provider message is built by one
      renderer; role ordering is enforced.
- [ ] Tool registry validates name, required args, unexpected args, and value
      types before execution; every failure becomes a typed error observation.
- [ ] A plain final answer is supported, and a `finish` tool is supported;
      both set `terminal_state=final_answer` and nothing else does.
- [ ] `max_iterations` is set and logged; hitting it is a first-class outcome.
- [ ] Budget has both token and cost caps; check happens before every model
      call; completion reserve is set to the per-call max output.
- [ ] `RunResult` carries terminal state, steps, tokens (prompt, completion,
      total), cost, answer, tool error count, and a trace.
- [ ] Success requires `terminal_state == final_answer` and a correct answer;
      exhaustion never sets an answer.
- [ ] Tool observations are size-capped and treated as untrusted data.
- [ ] Read vs write tools are separated; write tools require idempotency or
      approval.
- [ ] The trace shows think / act / observe / stop per step, with the
      observation outcome (`ok` vs `error`).
- [ ] A policy completion longer than the reserve is an error, not a silent
      overspend.
- [ ] Same trace is reproducible offline with a scripted policy so the
      harness can be unit-tested without an API key.

### 13.2 Metrics

| Metric | Definition | Example target |
|---|---|---|
| `final_answer_rate` | runs ending `final_answer` / all runs | domain target |
| `answer_accuracy` | correct answers / final_answer runs | > 0.9 |
| `max_iterations_rate` | runs ending `max_iterations` / all runs | < 2% |
| `budget_exhausted_rate` | runs ending `budget_exhausted` / all runs | < 2% |
| `tool_error_rate` | error observations / tool calls | < 5% |
| `recovery_rate` | runs with a tool error that still reach `final_answer` | monitor |
| `avg_steps` | mean model calls per run | domain target |
| `p95_steps` | 95th percentile model calls | under cap |
| `prompt_tokens_p50/p95` | prompt tokens per model call | p95 under context target |
| `growth_slope` | prompt tokens added per step | monitor, should be flat |
| `cost_per_run_p50/p95` | dollars per run | within budget |
| `cost_per_correct` | total cost / correct answers | budget |
| `budget_overshoot` | runs where spend > cap | 0 |

### 13.3 Alerts and evaluation

- `max_iterations_rate` or `budget_exhausted_rate` jumps after a prompt or
  tool change: inspect traces, do not silently raise caps.
- `tool_error_rate` climbs: a tool schema, parser, or provider changed.
- `growth_slope` rises: observations or assistant reasoning got larger.
- `cost_per_correct` rises: mix shifted, or recovery is hiding inefficiency.
- Any `budget_overshoot > 0`: preflight bug; page immediately.
- Any run whose terminal state is not one of the three named states:
  contract violation.

Evaluation sets:

1. **Harness unit suite** with scripted policies: success, cap, token cap,
   cost cap, unknown tool, malformed args, empty finish, oversized completion,
   plain final answer. All terminal states and accounting fields asserted.
2. **Trajectory eval** with a real model: terminal-state distribution,
   steps, tool error rate, cost, and whether the run recovered from an
   injected tool error (topic 49's outcome and trajectory evals).
3. **Policy-injection eval**: tool outputs containing instructions; check
   that the trajectory does not follow them.

## 14. How this lands in Project 2

Project 2 (`AI Data Analyst`, syllabus phase 6) is "an agent with SQL, Python
analysis, RAG and charting tools", with trace logs for every run, HITL gates
on destructive actions, and a second pass rebuilt inside Claude Agent SDK or
OpenAI Agents SDK. The loop in this lab is the skeleton of that project's
`agent/loop.py`.

### 14.1 The loop module

```python
@dataclass
class AgentResult:
    run_id: str
    terminal_state: str        # final_answer | max_iterations | budget_exhausted
    answer: str | None
    steps: int
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    tool_errors: int
    messages: list[Message]
    trace: list[TraceEvent]
```

`run_agent(...)` keeps the same preflight / think / act / observe structure.
The policy becomes a provider adapter that calls a real model with the tool
schema; the tool registry becomes `sql_query`, `run_python`, `search_docs`
(reuse the RAG service from Project 1), and `make_chart`. The traces become
the project's run logs.

### 14.2 Tools and their error surfaces

| Tool | Error observations to expect | Extra guardrail |
|---|---|---|
| `sql_query` | syntax error, unknown table, timeout, permission denied | read-only role, row limit, query timeout |
| `run_python` | syntax error, exception, timeout, disallowed import | sandboxed subprocess, no network, CPU/memory limit |
| `search_docs` | empty query, no hits | top-k cap, observation size cap |
| `make_chart` | bad spec, missing column | validate spec before rendering |
| `finish` | empty or malformed answer | require the answer plus the SQL/code that produced it |

The safe-calculator pattern generalises: the `run_python` tool must not be
`exec` inside the harness process on untrusted code. It is a sandboxed
interpreter with a deadline and a resource cap, and its stderr/stdout are
truncated before they become observations.

### 14.3 Budgets and terminal states

Project 2 should set, per request: a step cap (e.g. 10-15), a token cap, a
dollar cap, and a wall-clock cap. The loop in this lab covers steps, tokens,
and dollars; add a deadline check next to the budget preflight. The API
returns `terminal_state` explicitly so the UI can distinguish "answered",
"ran out of steps", and "ran out of budget", and can offer "continue with a
larger budget" using the saved messages array.

### 14.4 Trace logs for every run

Persist one record per run with the fields from section 13.2 plus the
messages array and per-call records. A minimal JSON line per call:

```json
{"run_id": "r-001", "step": 3, "tool": "calculator", "ok": true,
 "prompt_tokens": 194, "completion_tokens": 33, "cost_usd": 0.001077}
```

These logs are the raw material for the trajectory evals in topic 49 and for
debugging real failures (repeated SQL, bad joins, missing charts).

### 14.5 HITL hooks

The loop has one natural pause point: after `think`, before `act`. A write
tool or a costly query returns `requires_approval` instead of executing; the
loop persists the state and yields an interrupt. On resume, the approved
result is appended as the observation and the loop continues. That is topic
45's pre-tool-call approval gate; in this lab it is an extension point at the
`dispatch` boundary, not a built-in.

### 14.6 Second pass in an SDK

When Project 2 is rebuilt in Claude Agent SDK or OpenAI Agents SDK, compare
against this lab on the same tasks:

| Hand-rolled lab | SDK equivalent | What to record |
|---|---|---|
| `Message` list | SDK session / conversation history | when history is trimmed or persisted |
| `ToolSpec` + registry | SDK tool definitions / executors | schema validation behaviour |
| `while` + `max_iterations` | runner step limit | default cap and what it returns on hit |
| `check_budget` | usage object + your wrapper | whether a hard pre-call cap is possible |
| `CallRecord` / `TraceEvent` | SDK tracing / hooks | what is captured automatically |
| `finish` | final output / structured output | validation of the final answer |

The comparison is the deliverable: what the SDK gave for free (provider
adapters, streaming, retries, tracing) and what it cost (less control over
the preflight, hidden defaults, less obvious terminal states).

### 14.7 Migration

1. Keep the lab's `Message`, `ToolRegistry`, `Budget`, and `RunResult`
   shapes; swap `policy` for a provider adapter.
2. Add the four Project 2 tools one at a time; test each tool's error
   observations with scripted calls before letting a model drive it.
3. Turn on `max_iterations`, token, cost, and wall-clock caps from day one.
4. Persist messages + trace for every run; build a small viewer.
5. Add the approval pause for write tools.
6. Rebuild in the SDK and diff the traces and terminal states against the
   hand-rolled version.

## 15. Preview: topic 39 workflow vs agent

Topic 39 asks when to build a fixed workflow (prompt chaining, routing,
parallel fan-out/fan-in, evaluator-optimiser) and when to pay for an agent
loop like this one. The lab gives the axes in numbers:

- **Predictability and auditability.** A fixed workflow over the same four
  tools (always search -> get_record -> calculator -> finish) would do 4 model
  calls and never hit `max_iterations` or `tool_errors`; its failure modes are
  parse and validation errors in known places. The agent loop's trajectory was
  not known in advance: two scenarios spend an extra call on errors, and the
  runaway policy spends 8 calls on nothing. That flexibility is the product;
  it is also the variance.
- **Cost.** The clean success run costs $0.003447. A workflow that made the
  same calls in the same order would cost the same here, because the policy
  is deterministic; with a real model the agent additionally pays for steps
  that decide what to do, and for recoveries (26-31% more cost and 30-37%
  more tokens in the two recovery scenarios). The loop's cost is a
  distribution, not a number.
- **The flip condition: task variability.** If the task is always "price *
  discount * seats", a workflow wins decisively: fewer model calls, no
  unbounded trajectory, easier evaluation. When the task shape varies enough
  that the next tool depends on what the last one returned, the agent loop
  earns its cost. The planned data analyst (Project 2) sits in the variable
  regime; the lab's own pricing task sits in the fixed one, which is why a
  hand-rolled scripted policy can solve it in four steps.

Topic 39 fills in the decision procedure; keep this lab's terminal states and
budget as the measuring instrument for it.

## 16. Exercises

### Exercise 1 - Change the cap and the budget

Set `max_iterations` for the `success` scenario to 3, then to 4, and run the
lab. Then change `budget_tokens` from 350 tokens to 300, then to 725, then to
724.

Expected: with cap 3 the run ends `max_iterations` after the calculator and
delivers no answer; with cap 4 it succeeds unchanged. With a 300-token cap
the run stops after step 2 (used 223, remaining 77, next call needs 234);
with 725 it succeeds exactly: after step 3 used 450, remaining 275, and the
`finish` call needs 235 prompt + 40 reserve = 275; with 724 it stops after
step 3 because 275 > 274. The minimum token budget that lets the clean run
finish is therefore 725, not 709 (the actual spend): the reserve is charged
against the cap. The point: caps change outcomes, and the trace shows exactly
where.

### Exercise 2 - Add a repeat detector

Before dispatch, reject a tool call whose `(tool, args)` exactly matches one
of the last two calls, with an error observation like `repeat detected`.
Re-run the scenarios.

Expected: `success` is unaffected. A new policy that calls the same
`search_docs` with the same query every time is stopped early (by the
observation, not by the cap, if the policy reacts to it). The cycling
`loop_search` policy is only partly caught, because its queries differ; this
shows why duplicate detection complements, and does not replace, the cap.

### Exercise 3 - Make the reserve too small

Set `COMPLETION_RESERVE_TOKENS = 20` and re-run.

Expected: `run_agent` raises `ValueError: policy completion uses ... above the
reserved 20` on the first step whose completion exceeds 20 tokens (the
`search_docs` JSON is 28). The reserve must cover the worst-case completion;
a provider-side `max_tokens` would truncate instead of raising.

### Exercise 4 - Remove the reserve

Change `check_budget` to check only the prompt (`used_cost + prompt_cost <=
max_cost_usd`) and set `budget_cost`'s cap to $0.0032. Re-run.

Expected: after step 3 the run has used $0.002382, leaving $0.000818. The
prompt-only check admits the `finish` call because prompt 235 costs $0.000705
<= $0.000818; the real completion (24 tokens, $0.000360) then pushes the run
to $0.003447, over the $0.0032 cap. With the reserve restored, the projected
$0.001305 is compared to $0.000818, the call is refused, and the run stops at
$0.002382. That is the overshoot the reserve prevents; restore both the
reserve and the recorded $0.0025 cap afterwards.

### Exercise 5 - Extract the answer from exhaustion

Change `run_scenario` so that a `budget_exhausted` run with a numeric last
observation is marked successful. Re-run.

Expected: `budget_cost` flips to `is_success=True` with answer `2448` even
though no `finish` call happened. This is the bug the lab is designed to
prevent; restore the strict rule and write a test that would have caught it.

### Exercise 6 - Write an adversarial policy

Write a policy that returns `tool_call("calculator", expression=None)`,
another that calls `finish` with an empty answer, and another that emits
100 tokens of completion.

Expected: the first two become error observations and the loop continues; the
third raises the reserve error. All three are caught by tests without
touching the network.

### Exercise 7 - Measure growth with a bigger observation

Change `search_docs` to return all 4 documents instead of top 2. Re-run
`success` and `max_iterations` and compare prompt tokens and cost.

Expected: per-step increment `d` rises by the added snippet tokens on every
step, so cumulative prompt grows quadratically; both runs get more expensive,
and the runaway run gets disproportionately more expensive than the success
run. Compute the new `d` from the trace.

### Exercise 8 - Add a wall-clock budget

Extend `Budget` with `max_seconds` and a deterministic fake clock so the
preflight also refuses the next call when the deadline would pass.

Expected: a new terminal reason under `budget_exhausted` (or a fourth state
`time_exhausted`), the same never-overshoot property, and tests that do not
sleep. Decide which is more useful: one budget state with reasons, or a
separate terminal state per resource.

### Exercise 9 - Make finish validate structure

Change the `finish` tool to require `answer` to end with `USD` and to contain
a number. Re-run the scenarios and write a policy that tries `finish("2448")`.

Expected: the malformed finish becomes an error observation, the policy must
retry with `2448 USD`, and the run either recovers or hits the cap. Explain
why this validation belongs in the tool while correctness (is 2448 the right
number?) belongs in the evaluation harness.

### Exercise 10 - Wrap it in a facade

Add a second facade `run_with_logging` that calls `run_with_framework_shim`
and returns only `(terminal_state, answer)`. Then write the same scenario
against it.

Expected: the caller can no longer see steps, tokens, errors, or why a run
stopped; `budget_cost` becomes indistinguishable from a success unless the
facade preserves the terminal state. This is the concrete cost of a facade
that hides too much.

## 17. Syllabus mapping

| Syllabus item | Where it is covered |
|---|---|
| think -> act -> observe -> repeat, stripped to the smallest honest version | 1, 2, 10 |
| Hand-rolled while-loop: messages array + tool dispatch + termination condition | 2.3, 3, 4, 5 |
| Stop conditions: final answer, max iterations, budget exhaustion | 5, 7.5, 10.2-10.4, 11 |
| Frameworks hide exactly this - built by hand first | 1.2, 8, 12, 14.6 |
| Multi-step chaining (search -> record -> compute -> answer) | 9.2, 10.1 |
| Error propagation and recovery (unknown tool, malformed args) | 4.2, 6, 10.5-10.6 |
| Token/cost accounting and quadratic prompt growth | 7, 11.3, 12.6 |
| Failure modes and mitigations | 12 |
| Production checklist and metrics | 13 |
| How this lands in Project 2 (AI Data Analyst) | 14 |
| Preview of topic 39 (workflow vs agent) | 15 |
| Exercises with expected outcomes | 16 |

The measured claim is narrow and reproducible: with an explicit loop, three
named terminal states, error observations for unknown tools and malformed
arguments, and a preflight budget with a completion reserve, a clean run
finishes in 4 model calls, 709 tokens, and $0.003447; a runaway policy is
stopped at exactly 8 calls after 2792 tokens; a 350-token cap stops at 2
steps and 223 tokens; a $0.0025 cap stops at 3 steps and $0.002382; both
error-recovery runs still reach the correct answer for 25-37% more cost; and
no exhausted run is ever counted as a success.

## 18. Sources and what was taken from each

### Hugging Face smolagents guided tour

Source: https://huggingface.co/docs/smolagents/en/guided_tour

Used for:

- the framing of an agent as a model in a loop over steps, with tool calls
  whose results are appended as observations;
- tools as named, described callables with typed inputs (the lab's
  `ToolSpec` is the minimal version of the same idea);
- `final_answer` as the explicit termination mechanism, mirrored by the lab's
  `finish` tool and `final_answer` terminal state;
- a step cap (`max_steps`) as the loop's built-in runaway guard, mirrored by
  `max_iterations`;
- the contrast between agents that emit JSON tool calls and agents that write
  code to call tools: the lab builds the JSON tool-call shape by hand.

What the lab changes: the model is a scripted policy, not a prompted LLM;
tools are four local functions; there is no framework runtime. The loop
shape, termination mechanism, and step cap are preserved; absolute costs and
model behaviour are not comparable.

### Lilian Weng - "LLM Powered Autonomous Agents" (2023)

Source: https://lilianweng.github.io/posts/2023-06-23-agent/

Used for:

- the component view of an agent: LLM as the brain, plus planning, memory,
  and tool use;
- the ReAct pattern (thought -> action -> observation) as the canonical loop
  that the lab strips down to think -> act -> observe -> repeat;
- short-term memory as the in-context history, which is the lab's messages
  array and the reason prompt cost grows with steps;
- the framing of tools as external capabilities the LLM calls through the
  harness, never directly;
- the named challenges (context length limits, long-horizon planning,
  reliable tool use) that the lab's failure modes and budget sections make
  concrete.

What the lab does not take: the paper's survey of specific models, benchmarks,
and architectures. The essay supplies the map; the lab supplies a measured,
runnable version of one corner of it.

### Topic 34e - Corrective RAG (style and structure)

Used for the lab's offline-deterministic convention: a hand-built corpus, a
deterministic proxy where a model would sit, explicit stages, a recorded run
whose numbers are quoted exactly in the notes, and a failure-mode section
that keeps the proxy's limitations visible.

### The implementation

`implementation/agent_loop_lab.py` is the source of every measured number in
this note. If you change the corpus, the task, the policy, the prices, the
reserve, or the scenario budgets, re-run the lab, update
`agent_loop_lab_cmd_output.txt`, and update sections 7, 10, and 11 to match.

## 19. One-paragraph summary

The agent loop is a while-loop over a messages array: the model reads the
array and emits a tool call or an answer, the harness validates and dispatches
the tool, appends the result or an error as an observation, checks the budget
before every call, and repeats until a named terminal state fires. This lab
builds that loop by hand with a scripted deterministic policy and four tools
(search, record lookup, safe calculator, finish) over a small pricing task
that genuinely needs four calls: the clean run reaches `final_answer` with
2448 USD in 4 steps, prompting 45 -> 125 -> 194 -> 235 tokens (599 prompt,
110 completion, 709 total, $0.003447). A policy that never answers is stopped
by the iteration cap at exactly 8 calls, having spent 2580 prompt tokens
(7.17x a flat baseline, growth above flat quadratic in steps) and $0.010920
for nothing. A 350-token cap stops the clean policy after 2 steps at 223
tokens; a $0.0025 cap stops it after 3 steps at $0.002382 even though the
calculator already produced 2448, and neither is counted as success because
`answer` is set only by a final-answer path. Unknown tools and malformed
arguments become error observations, the loop continues, and the policy
recovers to the correct answer in 5 steps for 26-31% more cost and 30-37%
more tokens. Frameworks
hide exactly these pieces - messages, schema, dispatch, stop states, budget,
accounting - which is why building the loop by hand comes first: once you
have seen the 40-60 line version, a framework call is a convenience you can
audit instead of a black box you have to trust.
