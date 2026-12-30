"""Topic 38 - The agent loop lab.

A hand-rolled, offline agent loop, stripped to the smallest honest version:

    think -> act -> observe -> repeat

The model is a deterministic scripted policy, not an LLM.  It reads the
messages array and the run state and emits either a tool call request or a
final answer.  The loop is a plain while-loop over a messages array with a
tool registry, explicit termination conditions, a token/cost budget checked
before every model call, and a per-step trace.

What the lab measures:

* a multi-step task that genuinely needs search -> record lookup -> calculator
  -> finish (four model calls, no shortcut);
* three named terminal states:
    final_answer       - finish tool accepted an answer
    max_iterations     - the loop hit the step cap without an answer
    budget_exhausted   - the next model call would not fit the token/cost cap
* error recovery when the scripted model calls an unknown tool or sends
  malformed arguments: the error is an observation, not a crash, and the loop
  continues within its limits;
* prompt token growth: the whole messages array is re-sent on every model
  call, so cumulative input tokens (and cost) grow quadratically with steps.

Run:

    python agent_loop_lab.py

ASCII-only output.
"""

from __future__ import annotations

import ast
import json
import math
import operator
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Constants: roles, terminal states, prices, caps
# ---------------------------------------------------------------------------

ROLE_SYSTEM = "system"
ROLE_USER = "user"
ROLE_ASSISTANT = "assistant"
ROLE_TOOL = "tool"

TERMINAL_FINAL_ANSWER = "final_answer"
TERMINAL_MAX_ITERATIONS = "max_iterations"
TERMINAL_BUDGET_EXHAUSTED = "budget_exhausted"

# Placeholder prices shaped like a mid-tier chat model, not vendor quotes.
INPUT_COST_PER_1K = 0.003
OUTPUT_COST_PER_1K = 0.015

# Worst-case completion a single model call is allowed to produce.  The
# budget preflight reserves this many output tokens before every call, so the
# run can never overshoot its token or cost cap by "one more call".
COMPLETION_RESERVE_TOKENS = 40

DEFAULT_MAX_ITERATIONS = 8
OBSERVE_WIDTH = 68

TASK = (
    "What is the total annual cost for 12 seats of the Atlas plan "
    "after the Northwind partner discount?"
)
EXPECTED_ANSWER = "2448 USD"

SYSTEM_PROMPT = (
    "You are a careful assistant. Use tools for facts and arithmetic. "
    "When you have the answer, call finish."
)

# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass
class Message:
    """One entry of the messages array.

    ``content`` is plain text for system/user/tool messages and a compact
    JSON tool-call payload for assistant messages.  ``name`` is the tool name
    for tool results and tool-call messages, else ``None``.
    """

    role: str
    content: str
    name: str | None = None


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args: tuple[str, ...]


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    observation: str
    terminal: str | None = None
    answer: str | None = None


@dataclass(frozen=True)
class ToolCall:
    tool: str
    args: dict[str, object]


@dataclass(frozen=True)
class ModelResponse:
    """What the scripted model emits for one call."""

    kind: str  # "tool_call" | "final_answer"
    tool_call: ToolCall | None = None
    answer: str | None = None

    def completion_text(self) -> str:
        if self.kind == "final_answer":
            return self.answer or ""
        if self.tool_call is None:
            raise ValueError("tool_call response requires a ToolCall")
        payload = {"tool": self.tool_call.tool, "args": self.tool_call.args}
        return json.dumps(payload, separators=(",", ":"))


def tool_call(tool: str, **args: object) -> ModelResponse:
    return ModelResponse(kind="tool_call", tool_call=ToolCall(tool, dict(args)))


def final_answer(answer: str) -> ModelResponse:
    return ModelResponse(kind="final_answer", answer=answer)


@dataclass
class RunState:
    """Read-only-ish view of the run handed to the policy on every call."""

    task: str
    max_iterations: int
    budget: Budget
    iteration: int = 0  # model calls already made before this one


@dataclass
class CallRecord:
    step: int
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    kind: str  # "tool_call" | "final_answer"
    tool: str | None
    args: dict[str, object] = field(default_factory=dict)
    completion: str = ""
    observation: str = ""
    observation_ok: bool = True
    messages_in_prompt: int = 0


@dataclass
class TraceEvent:
    step: int
    phase: str  # think | act | observe | observe-error | stop
    detail: str


@dataclass(frozen=True)
class BudgetCheck:
    allowed: bool
    prompt_tokens: int
    reserve_tokens: int
    projected_tokens: int
    projected_cost_usd: float
    token_remaining: int | None
    cost_remaining_usd: float | None
    reason: str


@dataclass
class RunResult:
    scenario: str
    policy: str
    terminal_state: str
    answer: str | None
    steps: int
    tool_calls: int
    tool_errors: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float
    max_iterations: int
    budget: Budget
    messages: list[Message]
    calls: list[CallRecord]
    trace: list[TraceEvent]
    stop_detail: str
    scenario_kind: str = ""
    expected_terminal: str = ""
    expected_answer: str | None = None
    terminal_matches: bool = False
    answer_correct: bool = False
    is_success: bool = False


@dataclass(frozen=True)
class Scenario:
    name: str
    kind: str  # success | guardrail | recovery
    policy_name: str
    max_iterations: int
    budget: Budget
    expected_terminal: str
    expected_answer: str | None
    note: str


# ---------------------------------------------------------------------------
# Token accounting: deterministic tokenizer and message serialization
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")


def tokenize(text: str) -> list[str]:
    """Deterministic token proxy: word runs plus single punctuation marks."""
    return _TOKEN_RE.findall(text)


def token_count(text: str) -> int:
    return len(tokenize(text))


def render_message(message: Message) -> str:
    """Canonical prompt rendering of one message (role framing included)."""
    if message.role == ROLE_TOOL and message.name:
        return f"tool[{message.name}]: {message.content}"
    return f"{message.role}: {message.content}"


def message_tokens(message: Message) -> int:
    return token_count(render_message(message))


def messages_tokens(messages: Sequence[Message]) -> int:
    """Prompt tokens for a model call: every message re-sent, role included."""
    return sum(message_tokens(message) for message in messages)


def call_cost(prompt_tokens: int, completion_tokens: int) -> float:
    return (
        prompt_tokens / 1000.0 * INPUT_COST_PER_1K
        + completion_tokens / 1000.0 * OUTPUT_COST_PER_1K
    )


# ---------------------------------------------------------------------------
# Budget: preflight before every model call
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Budget:
    """Hard caps for one run.  ``None`` means that dimension is unlimited.

    ``completion_reserve`` is the worst-case completion of the next call.  A
    call is admitted only if prompt + reserve fit both remaining caps.
    """

    max_tokens: int | None = None
    max_cost_usd: float | None = None
    completion_reserve: int = COMPLETION_RESERVE_TOKENS

    def token_limit(self) -> float:
        return math.inf if self.max_tokens is None else float(self.max_tokens)

    def cost_limit(self) -> float:
        return math.inf if self.max_cost_usd is None else float(self.max_cost_usd)


def check_budget(
    budget: Budget,
    prompt_tokens: int,
    used_tokens: int,
    used_cost_usd: float,
) -> BudgetCheck:
    """Admit or refuse the next model call without overshooting either cap."""
    reserve = budget.completion_reserve
    projected_tokens = prompt_tokens + reserve
    projected_cost = call_cost(prompt_tokens, reserve)

    token_remaining = (
        None if budget.max_tokens is None else budget.max_tokens - used_tokens
    )
    cost_remaining = (
        None
        if budget.max_cost_usd is None
        else budget.max_cost_usd - used_cost_usd
    )

    token_ok = token_remaining is None or projected_tokens <= token_remaining
    cost_ok = cost_remaining is None or projected_cost <= cost_remaining + 1e-12

    reason = "ok"
    if not token_ok:
        reason = (
            f"next call needs {projected_tokens} tokens "
            f"(prompt {prompt_tokens} + reserve {reserve}) but only "
            f"{max(0, token_remaining or 0)} of {budget.max_tokens} remain"
        )
    elif not cost_ok:
        reason = (
            f"next call costs ${projected_cost:.6f} "
            f"(prompt {prompt_tokens} + reserve {reserve}) but only "
            f"${max(0.0, cost_remaining or 0.0):.6f} of the "
            f"${budget.max_cost_usd:.4f} cost budget remains"
        )

    return BudgetCheck(
        allowed=token_ok and cost_ok,
        prompt_tokens=prompt_tokens,
        reserve_tokens=reserve,
        projected_tokens=projected_tokens,
        projected_cost_usd=projected_cost,
        token_remaining=token_remaining,
        cost_remaining_usd=cost_remaining,
        reason=reason,
    )


# ---------------------------------------------------------------------------
# Tool registry and dispatch
# ---------------------------------------------------------------------------


class ToolError(ValueError):
    """Expected tool failure: becomes an error observation, never a crash."""


ToolHandler = Callable[[dict[str, object]], str]


def _error(message: str) -> ToolResult:
    return ToolResult(ok=False, observation=f"error: {message}")


class ToolRegistry:
    """name -> (schema, handler).  ``dispatch`` never raises to the loop."""

    def __init__(self) -> None:
        self._specs: dict[str, ToolSpec] = {}
        self._handlers: dict[str, ToolHandler] = {}

    def register(
        self, name: str, args: tuple[str, ...], description: str, handler: ToolHandler
    ) -> None:
        if name in self._specs:
            raise ValueError(f"tool already registered: {name}")
        self._specs[name] = ToolSpec(name, description, args)
        self._handlers[name] = handler

    def schema(self) -> list[ToolSpec]:
        return [self._specs[name] for name in sorted(self._specs)]

    def tool_names(self) -> list[str]:
        return sorted(self._specs)

    def dispatch(self, name: object, args: object) -> ToolResult:
        if not isinstance(name, str) or name not in self._handlers:
            available = ", ".join(self.tool_names())
            return _error(
                f"unknown tool {name!r}; available tools: {available}"
            )
        if not isinstance(args, dict):
            return _error(f"{name}: arguments must be an object")
        spec = self._specs[name]

        missing = [arg for arg in spec.args if arg not in args]
        if missing:
            noun = "argument" if len(missing) == 1 else "arguments"
            listed = ", ".join(repr(arg) for arg in missing)
            return _error(f"{name}: missing required {noun} {listed}")
        unexpected = sorted(str(key) for key in args if key not in spec.args)
        if unexpected:
            noun = "argument" if len(unexpected) == 1 else "arguments"
            listed = ", ".join(repr(arg) for arg in unexpected)
            return _error(f"{name}: unexpected {noun} {listed}")

        try:
            output = self._handlers[name](args)
        except ToolError as exc:
            return _error(f"{name}: {exc}")
        except Exception as exc:  # defensive: a tool bug is an observation too
            return _error(f"{name}: internal error: {type(exc).__name__}: {exc}")

        if name == "finish":
            return ToolResult(
                ok=True,
                observation=f"answer recorded: {output}",
                terminal=TERMINAL_FINAL_ANSWER,
                answer=output,
            )
        return ToolResult(ok=True, observation=output)


# ---------------------------------------------------------------------------
# Task environment: tiny corpus, record store, safe calculator
# ---------------------------------------------------------------------------

CORPUS: tuple[tuple[str, str], ...] = (
    (
        "doc:atlas-pricing",
        "The Atlas plan list price is 240 USD per seat per year.",
    ),
    (
        "doc:atlas-setup",
        "Atlas onboarding includes a one-time setup fee of 500 USD for annual plans.",
    ),
    (
        "doc:atlas-pilot",
        "The Atlas pilot runs for 90 days and covers up to 5 seats.",
    ),
    (
        "doc:billing",
        "Invoices are issued annually and are payable within 30 days.",
    ),
)

RECORDS: dict[str, dict[str, object]] = {
    "northwind-discount": {
        "record_id": "northwind-discount",
        "partner": "Northwind",
        "discount_percent": 15,
        "valid_until": "2026-12-31",
    },
    "contoso-discount": {
        "record_id": "contoso-discount",
        "partner": "Contoso",
        "discount_percent": 10,
        "valid_until": "2026-06-30",
    },
}

_STOP_WORDS = frozenset(
    "a an the is are was were be of for to and in on per with what how does do "
    "after before at by from".split()
)


def _search_terms(text: str) -> set[str]:
    terms: set[str] = set()
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if word in _STOP_WORDS:
            continue
        if len(word) > 3 and word.endswith("s"):
            word = word[:-1]
        terms.add(word)
    return terms


def search_corpus(query: str, k: int = 2) -> list[tuple[str, str, int]]:
    """Return up to k (doc_id, text, overlap) hits, best first."""
    terms = _search_terms(query)
    scored: list[tuple[int, str, str]] = []
    for doc_id, text in CORPUS:
        overlap = len(terms & _search_terms(text))
        if overlap > 0:
            scored.append((overlap, doc_id, text))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [(doc_id, text, score) for score, doc_id, text in scored[:k]]


def _tool_search_docs(args: dict[str, object]) -> str:
    query = args["query"]
    if not isinstance(query, str):
        raise ToolError("query must be a string")
    if not query.strip():
        raise ToolError("query must not be empty")
    hits = search_corpus(query, k=2)
    if not hits:
        return f"no matching documents for query: {query!r}"
    return " ".join(
        f"[{rank}] {doc_id}: {text}"
        for rank, (doc_id, text, _score) in enumerate(hits, start=1)
    )


def _tool_get_record(args: dict[str, object]) -> str:
    record_id = args["record_id"]
    if not isinstance(record_id, str):
        raise ToolError("record_id must be a string")
    record = RECORDS.get(record_id)
    if record is None:
        raise ToolError(f"no record with id {record_id!r}")
    return json.dumps(record, sort_keys=True)


# --- safe calculator -------------------------------------------------------

MAX_EXPRESSION_LENGTH = 120
MAX_ABS_EXPONENT = 12
MAX_ABS_POW_BASE = 10**6
MAX_ABS_RESULT = 10**15

_BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


class CalculatorError(ValueError):
    """Rejected or failed arithmetic expression."""


def _eval_node(node: ast.AST) -> int | float:
    if isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise CalculatorError(
                f"disallowed literal of type {type(value).__name__}"
            )
        return value

    if isinstance(node, ast.UnaryOp):
        op = _UNARY_OPS.get(type(node.op))
        if op is None:
            raise CalculatorError(f"disallowed unary operator {type(node.op).__name__}")
        operand = _eval_node(node.operand)
        if isinstance(node.op, ast.USub):
            return -operand
        return +operand

    if isinstance(node, ast.BinOp):
        op = _BINARY_OPS.get(type(node.op))
        if op is None:
            raise CalculatorError(f"disallowed operator {type(node.op).__name__}")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > MAX_ABS_EXPONENT:
                raise CalculatorError(
                    f"exponent {right} exceeds the limit of {MAX_ABS_EXPONENT}"
                )
            if abs(left) > MAX_ABS_POW_BASE:
                raise CalculatorError(
                    f"base {left} exceeds the limit of {MAX_ABS_POW_BASE}"
                )
        result = op(left, right)
        if not math.isfinite(result) or abs(result) > MAX_ABS_RESULT:
            raise CalculatorError(f"result {result} is out of the allowed range")
        return result

    raise CalculatorError(f"disallowed syntax: {type(node).__name__}")


def safe_eval(expression: str) -> int | float:
    """Evaluate arithmetic with ast only: no names, calls, attributes, exec."""
    if not isinstance(expression, str):
        raise CalculatorError("expression must be a string")
    text = expression.strip()
    if not text:
        raise CalculatorError("expression must not be empty")
    if len(text) > MAX_EXPRESSION_LENGTH:
        raise CalculatorError(
            f"expression is too long (max {MAX_EXPRESSION_LENGTH} characters)"
        )
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise CalculatorError(f"invalid syntax: {exc.msg}") from None
    except ValueError as exc:
        raise CalculatorError(f"invalid expression: {exc}") from None
    try:
        value = _eval_node(tree.body)
    except CalculatorError:
        raise
    except ZeroDivisionError:
        raise CalculatorError("division by zero") from None
    except OverflowError:
        raise CalculatorError("numeric overflow") from None
    except (TypeError, ValueError) as exc:
        raise CalculatorError(str(exc)) from None
    if not math.isfinite(value):
        raise CalculatorError(f"result {value} is not finite")
    return value


def format_number(value: int | float) -> str:
    """Canonical short numeric string: 2448.0 -> '2448', 2.5 -> '2.5'."""
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        return format(round(value, 6), ".6f").rstrip("0").rstrip(".")
    return str(value)


def _tool_calculator(args: dict[str, object]) -> str:
    expression = args["expression"]
    if not isinstance(expression, str):
        raise ToolError("expression must be a string")
    try:
        value = safe_eval(expression)
    except CalculatorError as exc:
        raise ToolError(str(exc)) from None
    return format_number(value)


def _tool_finish(args: dict[str, object]) -> str:
    answer = args["answer"]
    if not isinstance(answer, str):
        raise ToolError("answer must be a string")
    answer = answer.strip()
    if not answer:
        raise ToolError("answer must not be empty")
    return answer


def build_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        "search_docs",
        ("query",),
        "top 2 snippets from the local corpus",
        _tool_search_docs,
    )
    registry.register(
        "get_record",
        ("record_id",),
        "JSON record from the partner record store",
        _tool_get_record,
    )
    registry.register(
        "calculator",
        ("expression",),
        "safe arithmetic: + - * / // % ** only",
        _tool_calculator,
    )
    registry.register(
        "finish",
        ("answer",),
        "stop the loop with the final answer",
        _tool_finish,
    )
    return registry


# ---------------------------------------------------------------------------
# Scripted policies: the deterministic stand-in for an LLM
# ---------------------------------------------------------------------------

Policy = Callable[[list[Message], RunState], ModelResponse]

LOOP_QUERIES: tuple[str, ...] = (
    "atlas plan list price per seat",
    "atlas onboarding setup fee",
    "atlas pilot duration seats",
    "annual invoices payable terms",
)


def _is_error(observation: str) -> bool:
    return observation.startswith("error:")


def _first_user_message(messages: Sequence[Message]) -> Message | None:
    for message in messages:
        if message.role == ROLE_USER:
            return message
    return None


def _tool_messages(
    messages: Sequence[Message],
    name: str | None = None,
    ok_only: bool = False,
) -> list[Message]:
    selected = [
        message
        for message in messages
        if message.role == ROLE_TOOL and (name is None or message.name == name)
    ]
    if ok_only:
        selected = [m for m in selected if not _is_error(m.content)]
    return selected


def solve_task_policy(messages: list[Message], state: RunState) -> ModelResponse:
    """The well-behaved scripted model.

    It reads the user task, the current messages, and emits exactly one tool
    call per turn.  Every argument after the first comes from an observation:
    the seat count and partner come from the user message, the price comes
    from search_docs, the discount comes from get_record.
    """
    user = _first_user_message(messages)
    task = user.content if user is not None else state.task

    seat_match = re.search(r"(\d+)\s+seats?", task, re.IGNORECASE)
    seats = int(seat_match.group(1)) if seat_match else 12
    partner_match = re.search(
        r"after the ([A-Za-z0-9]+) partner discount", task, re.IGNORECASE
    )
    partner = partner_match.group(1).lower() if partner_match else "northwind"
    record_id = f"{partner}-discount"

    price: int | None = None
    for message in _tool_messages(messages, name="search_docs", ok_only=True):
        match = re.search(r"list price is (\d+) USD per seat", message.content)
        if match:
            price = int(match.group(1))
            break

    discount: int | None = None
    for message in _tool_messages(messages, name="get_record", ok_only=True):
        try:
            data = json.loads(message.content)
        except json.JSONDecodeError:
            continue
        value = data.get("discount_percent")
        if isinstance(value, int):
            discount = value

    total: str | None = None
    for message in _tool_messages(messages, name="calculator", ok_only=True):
        total = message.content.strip()
        break

    if price is None:
        return tool_call("search_docs", query="atlas plan list price per seat")
    if discount is None:
        return tool_call("get_record", record_id=record_id)
    if total is None:
        expression = f"{price} * (100 - {discount}) / 100 * {seats}"
        return tool_call("calculator", expression=expression)
    return tool_call("finish", answer=f"{total} USD")


def loop_search_policy(messages: list[Message], state: RunState) -> ModelResponse:
    """A policy that never answers: it always asks for another search.

    It cycles through plausible sub-questions, so this is the 'keeps looking
    and never converges' failure rather than a stuck duplicate call.
    """
    index = len(_tool_messages(messages)) % len(LOOP_QUERIES)
    return tool_call("search_docs", query=LOOP_QUERIES[index])


def recover_unknown_tool_policy(
    messages: list[Message], state: RunState
) -> ModelResponse:
    """First calls a tool that does not exist, then reads the error and recovers."""
    if not _tool_messages(messages):
        return tool_call("price_lookup", sku="atlas")
    return solve_task_policy(messages, state)


def recover_malformed_args_policy(
    messages: list[Message], state: RunState
) -> ModelResponse:
    """First sends a wrong-typed argument, then reads the error and recovers."""
    if not _tool_messages(messages, name="calculator"):
        return tool_call("calculator", expression=240)  # wrong type: int, not str
    return solve_task_policy(messages, state)


POLICIES: dict[str, Policy] = {
    "solve_task": solve_task_policy,
    "loop_search": loop_search_policy,
    "recover_unknown_tool": recover_unknown_tool_policy,
    "recover_malformed_args": recover_malformed_args_policy,
}


# ---------------------------------------------------------------------------
# The loop: think -> act -> observe -> repeat
# ---------------------------------------------------------------------------


def run_agent(
    task: str,
    policy: Policy,
    registry: ToolRegistry,
    *,
    scenario: str = "adhoc",
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    budget: Budget | None = None,
    system_prompt: str = SYSTEM_PROMPT,
) -> RunResult:
    """Run one agent episode until a named terminal state.

    Terminal states:
      final_answer      - the model returned a plain answer, or finish was
                          dispatched and accepted
      max_iterations    - the while-loop ran out of iterations
      budget_exhausted  - the budget preflight refused the next model call

    The budget preflight reserves ``budget.completion_reserve`` tokens for the
    next completion, so a run can never spend past its cap.
    """
    budget = budget or Budget()
    messages: list[Message] = [
        Message(ROLE_SYSTEM, system_prompt),
        Message(ROLE_USER, task),
    ]
    calls: list[CallRecord] = []
    trace: list[TraceEvent] = []
    state = RunState(task=task, max_iterations=max_iterations, budget=budget)

    answer: str | None = None
    stop_detail = ""
    terminal_state = TERMINAL_MAX_ITERATIONS

    while len(calls) < max_iterations:
        step = len(calls) + 1
        used_tokens = sum(c.prompt_tokens + c.completion_tokens for c in calls)
        used_cost = sum(c.cost_usd for c in calls)

        # --- budget preflight BEFORE the model call ----------------------
        prompt_tokens = messages_tokens(messages)
        check = check_budget(budget, prompt_tokens, used_tokens, used_cost)
        if not check.allowed:
            terminal_state = TERMINAL_BUDGET_EXHAUSTED
            stop_detail = check.reason
            trace.append(
                TraceEvent(step, "stop", f"terminal={terminal_state}: {check.reason}")
            )
            break

        # --- think: one model call over the whole messages array ---------
        state.iteration = len(calls)
        response = policy(list(messages), state)
        completion_text = response.completion_text()
        completion_tokens = token_count(completion_text)
        if completion_tokens > budget.completion_reserve:
            raise ValueError(
                f"policy completion uses {completion_tokens} tokens, above the "
                f"reserved {budget.completion_reserve}"
            )
        call = CallRecord(
            step=step,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=call_cost(prompt_tokens, completion_tokens),
            kind=response.kind,
            tool=response.tool_call.tool if response.tool_call else None,
            args=dict(response.tool_call.args) if response.tool_call else {},
            completion=completion_text,
            messages_in_prompt=len(messages),
        )
        calls.append(call)
        cumulative_tokens = used_tokens + prompt_tokens + completion_tokens
        cumulative_cost = used_cost + call.cost_usd

        # terminal: plain text final answer, no tool involved
        if response.kind == "final_answer":
            trace.append(
                TraceEvent(
                    step,
                    "think",
                    f"prompt={prompt_tokens} completion={completion_tokens} "
                    f"-> final_answer",
                )
            )
            messages.append(Message(ROLE_ASSISTANT, completion_text))
            answer = response.answer or ""
            terminal_state = TERMINAL_FINAL_ANSWER
            stop_detail = f"model returned a final answer: {answer!r}"
            trace.append(
                TraceEvent(
                    step,
                    "stop",
                    f"terminal={terminal_state} steps={len(calls)} "
                    f"tokens={cumulative_tokens} cost=${cumulative_cost:.6f}",
                )
            )
            break

        assert response.tool_call is not None
        trace.append(
            TraceEvent(
                step,
                "think",
                f"prompt={prompt_tokens} completion={completion_tokens} "
                f"-> {response.tool_call.tool}",
            )
        )
        # The assistant tool-call message becomes part of history.
        messages.append(
            Message(ROLE_ASSISTANT, completion_text, name=response.tool_call.tool)
        )

        # --- act: look the tool up by name and dispatch -------------------
        trace.append(
            TraceEvent(
                step,
                "act",
                f"{response.tool_call.tool}({_format_args(response.tool_call.args)})",
            )
        )
        result = registry.dispatch(response.tool_call.tool, response.tool_call.args)

        # --- observe: append the tool result and feed it back -------------
        messages.append(
            Message(ROLE_TOOL, result.observation, name=response.tool_call.tool)
        )
        call.observation = result.observation
        call.observation_ok = result.ok
        phase = "observe" if result.ok else "observe-error"
        trace.append(TraceEvent(step, phase, _shorten(result.observation, OBSERVE_WIDTH)))

        if result.terminal == TERMINAL_FINAL_ANSWER:
            answer = result.answer
            terminal_state = TERMINAL_FINAL_ANSWER
            stop_detail = f"finish tool accepted answer {answer!r}"
            trace.append(
                TraceEvent(
                    step,
                    "stop",
                    f"terminal={terminal_state} steps={len(calls)} "
                    f"tokens={cumulative_tokens} cost=${cumulative_cost:.6f}",
                )
            )
            break
    else:
        terminal_state = TERMINAL_MAX_ITERATIONS
        stop_detail = (
            f"iteration cap of {max_iterations} model calls reached "
            f"without a final answer"
        )
        trace.append(
            TraceEvent(
                max_iterations + 1,
                "stop",
                f"terminal={terminal_state}: {stop_detail}",
            )
        )

    prompt_tokens = sum(c.prompt_tokens for c in calls)
    completion_tokens = sum(c.completion_tokens for c in calls)
    total_tokens = prompt_tokens + completion_tokens

    return RunResult(
        scenario=scenario,
        policy=getattr(policy, "__name__", type(policy).__name__),
        terminal_state=terminal_state,
        answer=answer,
        steps=len(calls),
        tool_calls=sum(1 for c in calls if c.kind == "tool_call"),
        tool_errors=sum(
            1 for c in calls if c.observation and not c.observation_ok
        ),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        cost_usd=sum(c.cost_usd for c in calls),
        max_iterations=max_iterations,
        budget=budget,
        messages=messages,
        calls=calls,
        trace=trace,
        stop_detail=stop_detail,
    )


def run_with_framework_shim(
    task: str,
    *,
    policy: Policy,
    registry: ToolRegistry,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    budget: Budget | None = None,
) -> RunResult:
    """Framework-style one-call facade: ``agent(task) -> result``.

    This is a shim over the same run_agent loop.  It exists to name what a
    framework call hides: the messages array, the dispatch table, the loop,
    the budget preflight, and the terminal-state handling.
    """
    return run_agent(
        task,
        policy,
        registry,
        scenario="framework_shim",
        max_iterations=max_iterations,
        budget=budget,
    )


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------


def build_scenarios() -> list[Scenario]:
    return [
        Scenario(
            name="success",
            kind="success",
            policy_name="solve_task",
            max_iterations=8,
            budget=Budget(),
            expected_terminal=TERMINAL_FINAL_ANSWER,
            expected_answer=EXPECTED_ANSWER,
            note="search -> record -> calculator -> finish",
        ),
        Scenario(
            name="max_iterations",
            kind="guardrail",
            policy_name="loop_search",
            max_iterations=8,
            budget=Budget(),
            expected_terminal=TERMINAL_MAX_ITERATIONS,
            expected_answer=None,
            note="policy keeps searching and never answers",
        ),
        Scenario(
            name="budget_tokens",
            kind="guardrail",
            policy_name="solve_task",
            max_iterations=8,
            budget=Budget(max_tokens=350),
            expected_terminal=TERMINAL_BUDGET_EXHAUSTED,
            expected_answer=None,
            note="token cap too small to finish the task",
        ),
        Scenario(
            name="budget_cost",
            kind="guardrail",
            policy_name="solve_task",
            max_iterations=8,
            budget=Budget(max_cost_usd=0.0025),
            expected_terminal=TERMINAL_BUDGET_EXHAUSTED,
            expected_answer=None,
            note="dollar cap too small to finish the task",
        ),
        Scenario(
            name="unknown_tool",
            kind="recovery",
            policy_name="recover_unknown_tool",
            max_iterations=8,
            budget=Budget(),
            expected_terminal=TERMINAL_FINAL_ANSWER,
            expected_answer=EXPECTED_ANSWER,
            note="calls price_lookup, reads the error, then solves",
        ),
        Scenario(
            name="malformed_args",
            kind="recovery",
            policy_name="recover_malformed_args",
            max_iterations=8,
            budget=Budget(),
            expected_terminal=TERMINAL_FINAL_ANSWER,
            expected_answer=EXPECTED_ANSWER,
            note="sends calculator expression=240 (int), reads the error, then solves",
        ),
    ]


def run_scenario(scenario: Scenario, registry: ToolRegistry | None = None) -> RunResult:
    if registry is None:
        registry = build_registry()
    policy = POLICIES[scenario.policy_name]
    result = run_agent(
        TASK,
        policy,
        registry,
        scenario=scenario.name,
        max_iterations=scenario.max_iterations,
        budget=scenario.budget,
    )
    result.scenario_kind = scenario.kind
    result.expected_terminal = scenario.expected_terminal
    result.expected_answer = scenario.expected_answer
    result.terminal_matches = result.terminal_state == scenario.expected_terminal
    result.answer_correct = (
        result.terminal_state == TERMINAL_FINAL_ANSWER
        and scenario.expected_answer is not None
        and result.answer == scenario.expected_answer
    )
    result.is_success = (
        result.terminal_state == TERMINAL_FINAL_ANSWER and result.answer_correct
    )
    return result


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def _format_args(args: dict[str, object]) -> str:
    return json.dumps(args, separators=(",", ":"), sort_keys=True)


def _shorten(text: str, width: int = OBSERVE_WIDTH) -> str:
    flat = " ".join(text.split())
    if len(flat) <= width:
        return flat
    return flat[: width - 3] + "..."


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"


def _print_trace(result: RunResult, title: str) -> None:
    print(title)
    print(
        f"   scenario={result.scenario} policy={result.policy} "
        f"terminal={result.terminal_state} steps={result.steps} "
        f"tool_errors={result.tool_errors}"
    )
    for event in result.trace:
        print(f"   step {event.step:>2} {event.phase:<13} {event.detail}")
    print(f"   stop: {result.stop_detail}")
    print()


def _print_messages(result: RunResult) -> None:
    print(f"   messages array after the run ({len(result.messages)} messages)")
    for index, message in enumerate(result.messages, start=1):
        name = message.name or "-"
        content = _shorten(message.content, 62)
        print(f"   {index:>2} {message.role:<9} {name:<12} {content}")
    print()


# ---------------------------------------------------------------------------
# Lab report
# ---------------------------------------------------------------------------


def run_lab() -> dict[str, object]:
    registry = build_registry()
    scenarios = build_scenarios()
    results: dict[str, RunResult] = {
        scenario.name: run_scenario(scenario, build_registry())
        for scenario in scenarios
    }
    success = results["success"]

    # Minimal framework-style facade over the exact same loop, run once as an
    # equivalence check: a one-call facade returns the same measured run.
    facade = run_with_framework_shim(
        TASK, policy=POLICIES["solve_task"], registry=build_registry()
    )
    facade_matches_success = (
        facade.terminal_state,
        facade.steps,
        facade.answer,
        facade.prompt_tokens,
        facade.completion_tokens,
        facade.tool_errors,
    ) == (
        success.terminal_state,
        success.steps,
        success.answer,
        success.prompt_tokens,
        success.completion_tokens,
        success.tool_errors,
    )

    terminal_counts = Counter(result.terminal_state for result in results.values())
    summary = {
        "total_scenarios": len(scenarios),
        "clean_success": sum(
            1
            for result in results.values()
            if result.scenario_kind == "success" and result.is_success
        ),
        "recoveries_succeeded": sum(
            1
            for result in results.values()
            if result.scenario_kind == "recovery" and result.is_success
        ),
        "guardrails_tripped": sum(
            1
            for result in results.values()
            if result.scenario_kind == "guardrail" and result.terminal_matches
        ),
        "terminal_final_answer": terminal_counts.get(TERMINAL_FINAL_ANSWER, 0),
        "terminal_max_iterations": terminal_counts.get(TERMINAL_MAX_ITERATIONS, 0),
        "terminal_budget_exhausted": terminal_counts.get(
            TERMINAL_BUDGET_EXHAUSTED, 0
        ),
        "expectations_met": sum(
            1 for result in results.values() if result.terminal_matches
        ),
        "final_answer_correct": sum(
            1 for result in results.values() if result.answer_correct
        ),
        "total_tokens_all_scenarios": sum(
            result.total_tokens for result in results.values()
        ),
        "total_cost_all_scenarios": sum(
            result.cost_usd for result in results.values()
        ),
        "facade_matches_success": facade_matches_success,
    }

    print("=" * 78)
    print("TOPIC 38 - THE AGENT LOOP LAB (offline deterministic simulation)")
    print("=" * 78)
    print()

    # -- 1. environment ---------------------------------------------------
    print("1. Task environment, tools, and placeholder prices")
    print(f"   task: {TASK}")
    print(f"   expected answer: {EXPECTED_ANSWER}")
    print(f"   corpus: {len(CORPUS)} documents (search_docs returns top 2 by term overlap)")
    for doc_id, text in CORPUS:
        print(f"     {doc_id:<18} {text}")
    print(f"   records: {len(RECORDS)} partner records (get_record returns JSON)")
    for record_id in sorted(RECORDS):
        print(
            f"     {record_id:<18} "
            f"{json.dumps(RECORDS[record_id], sort_keys=True)}"
        )
    print("   tools (name -> schema from ToolRegistry.schema()):")
    for spec in registry.schema():
        signature = f"{spec.name}({', '.join(spec.args)})"
        print(f"     {signature:<28} {spec.description}")
    print(
        f"   prices (placeholder): input ${INPUT_COST_PER_1K:.3f}/1K tokens, "
        f"output ${OUTPUT_COST_PER_1K:.3f}/1K tokens"
    )
    print(
        f"   completion reserve per model call: {COMPLETION_RESERVE_TOKENS} tokens "
        f"(worst-case output held back by the budget preflight)"
    )
    print(
        f"   token proxy: word runs plus single punctuation marks "
        f"(system prompt = {token_count(SYSTEM_PROMPT)} tokens)"
    )
    print()

    # -- 2. skeleton ------------------------------------------------------
    print("2. The hand-rolled loop (abbreviated skeleton of run_agent)")
    print("   messages = [Message('system', system_prompt), Message('user', task)]")
    print("   while len(calls) < max_iterations:")
    print("       prompt_tokens = messages_tokens(messages)")
    print("       check = check_budget(budget, prompt_tokens, used_tokens, used_cost)")
    print("       if not check.allowed:")
    print("           terminal_state = 'budget_exhausted'; break     # before the call")
    print("       response = policy(messages, state)                 # think")
    print("       completion_text = response.completion_text()")
    print("       record_call(prompt_tokens, completion_text)        # tokens + cost")
    print("       if response.kind == 'final_answer':")
    print("           messages.append(Message('assistant', completion_text))")
    print("           terminal_state = 'final_answer'; break")
    print("       messages.append(Message('assistant', completion_text))  # act")
    print("       result = registry.dispatch(tool, args)")
    print("       messages.append(Message('tool', result.observation))    # observe")
    print("       if result.terminal == 'final_answer':")
    print("           terminal_state = 'final_answer'; answer = result.answer; break")
    print("   else:")
    print("       terminal_state = 'max_iterations'      # cap reached, no answer")
    print("   # every call also appends think / act / observe events to the trace")
    print()

    # -- 3. success trace + messages --------------------------------------
    _print_trace(
        success,
        "3. Trace: success (normal completion, final_answer)",
    )
    _print_messages(success)

    # -- 4. max_iterations trace ------------------------------------------
    _print_trace(
        results["max_iterations"],
        "4. Trace: max_iterations (policy keeps searching, cap is 8 calls)",
    )

    # -- 5. budget tokens trace -------------------------------------------
    _print_trace(
        results["budget_tokens"],
        "5. Trace: budget_tokens (token cap refuses the next model call)",
    )

    # -- 6. budget cost trace ---------------------------------------------
    _print_trace(
        results["budget_cost"],
        "6. Trace: budget_cost (dollar cap refuses the next model call)",
    )

    # -- 7. unknown tool trace --------------------------------------------
    _print_trace(
        results["unknown_tool"],
        "7. Trace: unknown_tool (error observation, then recovery)",
    )

    # -- 8. malformed args trace ------------------------------------------
    _print_trace(
        results["malformed_args"],
        "8. Trace: malformed_args (error observation, then recovery)",
    )

    # -- 9. token growth and cost -----------------------------------------
    print("9. Token growth and cost accounting")
    print("   success: each model call re-sends the whole messages array")
    print(
        "   call  msgs  prompt  compl  cum_prompt  cum_total  "
        "call_cost   cum_cost   emits"
    )
    cumulative_prompt = 0
    cumulative_total = 0
    cumulative_cost = 0.0
    for call in success.calls:
        cumulative_prompt += call.prompt_tokens
        cumulative_total += call.prompt_tokens + call.completion_tokens
        cumulative_cost += call.cost_usd
        emits = call.tool or call.kind
        print(
            f"   {call.step:>4}  {call.messages_in_prompt:>4}  "
            f"{call.prompt_tokens:>6}  {call.completion_tokens:>5}  "
            f"{cumulative_prompt:>10}  {cumulative_total:>9}  "
            f"${call.cost_usd:.6f}  ${cumulative_cost:.6f}  {emits}"
        )
    first = success.calls[0]
    last = success.calls[-1]
    flat_baseline = first.prompt_tokens * success.steps
    print(
        f"   prompt per call: {first.prompt_tokens} -> {last.prompt_tokens} "
        f"({last.prompt_tokens / first.prompt_tokens:.2f}x); "
        f"cumulative prompt {success.prompt_tokens} vs flat {flat_baseline} "
        f"({success.prompt_tokens / flat_baseline:.2f}x)"
    )
    print(
        f"   cumulative cost ${success.cost_usd:.6f} = "
        f"prompt ${success.prompt_tokens / 1000 * INPUT_COST_PER_1K:.6f} + "
        f"completion ${success.completion_tokens / 1000 * OUTPUT_COST_PER_1K:.6f}"
    )
    print("   messages before each call: "
          + " -> ".join(str(c.messages_in_prompt) for c in success.calls))
    print()

    loop_run = results["max_iterations"]
    print(
        f"   max_iterations: fixed search policy, cap {loop_run.max_iterations}, "
        f"unlimited budget"
    )
    print("   call  prompt  compl  cum_prompt  cum_total  cum_cost")
    cumulative_prompt = 0
    cumulative_total = 0
    cumulative_cost = 0.0
    for call in loop_run.calls:
        cumulative_prompt += call.prompt_tokens
        cumulative_total += call.prompt_tokens + call.completion_tokens
        cumulative_cost += call.cost_usd
        print(
            f"   {call.step:>4}  {call.prompt_tokens:>6}  "
            f"{call.completion_tokens:>5}  {cumulative_prompt:>10}  "
            f"{cumulative_total:>9}  ${cumulative_cost:.6f}"
        )
    first_prompt = loop_run.calls[0].prompt_tokens
    last_prompt = loop_run.calls[-1].prompt_tokens
    n = loop_run.steps
    prompt_sum = loop_run.prompt_tokens
    extra_over_first = prompt_sum - n * first_prompt
    avg_delta = 2.0 * extra_over_first / (n * (n - 1)) if n > 1 else 0.0
    print(
        f"   prompt per call: first={first_prompt} last={last_prompt} "
        f"({last_prompt / first_prompt:.2f}x); flat baseline "
        f"{first_prompt}*{n}={n * first_prompt}; "
        f"cumulative prompt={prompt_sum} ({prompt_sum / (n * first_prompt):.2f}x flat)"
    )
    print(
        f"   growth above flat = {extra_over_first} tokens = "
        f"0.5 * avg_delta({avg_delta:.1f}) * n({n}) * (n-1) = "
        f"{0.5 * avg_delta * n * (n - 1):.1f}: quadratic in the number of steps"
    )
    print(
        f"   cumulative tokens {loop_run.total_tokens}, "
        f"cost ${loop_run.cost_usd:.6f} for a run that answered nothing"
    )
    print()

    # -- 10. summary table ------------------------------------------------
    print("10. Summary table")
    print(
        "   scenario        kind       terminal          steps  errs  "
        "prompt  compl  total   cost      answer    correct  exp_ok"
    )
    for scenario in scenarios:
        result = results[scenario.name]
        answer_text = result.answer if result.answer is not None else "-"
        print(
            f"   {result.scenario:<15} {result.scenario_kind:<10} "
            f"{result.terminal_state:<17} {result.steps:>5}  "
            f"{result.tool_errors:>4}  {result.prompt_tokens:>6}  "
            f"{result.completion_tokens:>5}  {result.total_tokens:>5}  "
            f"${result.cost_usd:.6f}  {answer_text:<9} "
            f"{_yes_no(result.answer_correct):<9} {_yes_no(result.terminal_matches)}"
        )
    print(
        f"   totals: {len(scenarios)} scenarios, "
        f"{sum(r.steps for r in results.values())} model calls, "
        f"{sum(r.tool_errors for r in results.values())} tool errors, "
        f"{summary['total_tokens_all_scenarios']} tokens, "
        f"${summary['total_cost_all_scenarios']:.6f}"
    )
    print()

    # -- 11. terminal states and outcomes ---------------------------------
    print("11. Terminal states and outcomes")
    print(
        f"   terminal final_answer     : {summary['terminal_final_answer']}  "
        f"(clean success {summary['clean_success']}, "
        f"recovery {summary['recoveries_succeeded']})"
    )
    print(
        f"   terminal max_iterations   : {summary['terminal_max_iterations']}"
    )
    print(
        f"   terminal budget_exhausted : {summary['terminal_budget_exhausted']}  "
        f"(token cap 1, cost cap 1)"
    )
    print(f"   expectations met          : {summary['expectations_met']}/{len(scenarios)}")
    print(
        f"   final_answer runs correct : {summary['final_answer_correct']}"
        f"/{summary['terminal_final_answer']} (must be {summary['terminal_final_answer']})"
    )
    print(
        f"   clean success scenarios   : {summary['clean_success']} "
        f"(the 'success' scenario only)"
    )
    for name in ("budget_tokens", "budget_cost"):
        result = results[name]
        if result.budget.max_tokens is not None:
            print(
                f"   {name}: used {result.total_tokens} of "
                f"{result.budget.max_tokens} tokens "
                f"(remaining {result.budget.max_tokens - result.total_tokens}); "
                f"is_success={result.is_success}"
            )
        if result.budget.max_cost_usd is not None:
            print(
                f"   {name}: used ${result.cost_usd:.6f} of "
                f"${result.budget.max_cost_usd:.4f} "
                f"(remaining ${result.budget.max_cost_usd - result.cost_usd:.6f}); "
                f"is_success={result.is_success}"
            )
    print(
        "   exhaustion is never success: max_iterations and budget_exhausted "
        "runs have answer=None and is_success=False"
    )
    print()

    # -- 12. what frameworks hide -----------------------------------------
    print("12. What frameworks hide (and what this lab keeps explicit)")
    print("   component     hand-rolled here                       facade hides it as")
    print("   messages      Message list, 4 roles                  conversation / state")
    print("   tool schema   ToolSpec + ToolRegistry.schema()       @tool / JSON schema")
    print("   dispatch      ToolRegistry.dispatch(name, args)      tool executor / node")
    print("   loop          while len(calls) < max_iterations      agent.run() / Runner.run()")
    print("   termination   final_answer | max_iterations |        max_turns / recursion_limit")
    print("                 budget_exhausted")
    print("   budget        Budget + check_budget per call         usually not built in")
    print("   accounting    CallRecord prompt/completion/cost      usage object / trace")
    print("   trace         TraceEvent think/act/observe/stop      callbacks / tracing hooks")
    print("   facade        run_with_framework_shim(task, ...)     agent(task) -> result")
    print("   budget preflight, applied BEFORE every model call:")
    print("     tokens: prompt_tokens + completion_reserve <= max_tokens - used_tokens")
    print("     cost:   used_cost + call_cost(prompt, reserve) <= max_cost_usd")
    print(
        f"   facade check: run_with_framework_shim returns the same terminal, "
        f"steps, answer, tokens, and tool errors as 'success': "
        f"{_yes_no(facade_matches_success)}"
    )
    print()
    print("=" * 78)

    return {
        "scenarios": scenarios,
        "results": results,
        "success": success,
        "facade": facade,
        "facade_matches_success": facade_matches_success,
        "summary": summary,
    }


def main() -> None:
    run_lab()


if __name__ == "__main__":
    main()
