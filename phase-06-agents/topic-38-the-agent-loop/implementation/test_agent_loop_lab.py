"""Tests for Topic 38 - The agent loop lab."""

from __future__ import annotations

import json

import pytest

import agent_loop_lab as lab


@pytest.fixture(scope="module")
def registry() -> lab.ToolRegistry:
    return lab.build_registry()


@pytest.fixture(scope="module")
def scenarios() -> list[lab.Scenario]:
    return lab.build_scenarios()


@pytest.fixture(scope="module")
def result() -> dict[str, object]:
    return lab.run_lab()


@pytest.fixture(scope="module")
def runs(result: dict[str, object]) -> dict[str, lab.RunResult]:
    return result["results"]  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Core loop: success path and message sequence
# ---------------------------------------------------------------------------


def test_success_scenario_terminates_with_final_answer_and_correct_answer(
    runs: dict[str, lab.RunResult],
) -> None:
    run = runs["success"]
    assert run.terminal_state == lab.TERMINAL_FINAL_ANSWER
    assert run.terminal_matches is True
    assert run.answer == "2448 USD"
    assert run.answer_correct is True
    assert run.is_success is True
    assert run.steps == 4
    assert run.tool_calls == 4
    assert run.tool_errors == 0
    assert [call.tool for call in run.calls] == [
        "search_docs",
        "get_record",
        "calculator",
        "finish",
    ]


def test_success_messages_have_expected_role_sequence(
    runs: dict[str, lab.RunResult],
) -> None:
    run = runs["success"]
    roles = [message.role for message in run.messages]
    assert roles == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
        "tool",
    ]
    assert run.messages[0].role == "system"
    assert run.messages[1].role == "user"
    assert run.messages[1].content == lab.TASK
    assert [m.name for m in run.messages if m.role == "assistant"] == [
        "search_docs",
        "get_record",
        "calculator",
        "finish",
    ]
    assert [m.name for m in run.messages if m.role == "tool"] == [
        "search_docs",
        "get_record",
        "calculator",
        "finish",
    ]
    # every assistant tool call is immediately followed by its tool result
    for index in range(2, len(run.messages), 2):
        assistant = run.messages[index]
        observation = run.messages[index + 1]
        assert assistant.role == "assistant"
        assert observation.role == "tool"
        assert assistant.name == observation.name
    # observations carry the chained facts the policy reads back
    assert "240 USD per seat" in run.messages[3].content
    assert "discount_percent" in run.messages[5].content
    assert run.messages[7].content == "2448"
    assert "2448 USD" in run.messages[9].content
    # assistant payloads are JSON tool-call requests
    for index in (2, 4, 6, 8):
        payload = json.loads(run.messages[index].content)
        assert set(payload) == {"tool", "args"}


# ---------------------------------------------------------------------------
# Tool dispatch
# ---------------------------------------------------------------------------


def test_tool_dispatch_returns_expected_values(registry: lab.ToolRegistry) -> None:
    search = registry.dispatch(
        "search_docs", {"query": "atlas plan list price per seat"}
    )
    assert search.ok is True
    assert "[1] doc:atlas-pricing:" in search.observation
    assert "240 USD per seat" in search.observation
    assert search.terminal is None

    record = registry.dispatch("get_record", {"record_id": "northwind-discount"})
    assert record.ok is True
    data = json.loads(record.observation)
    assert data["discount_percent"] == 15
    assert data["partner"] == "Northwind"

    calc = registry.dispatch(
        "calculator", {"expression": "240 * (100 - 15) / 100 * 12"}
    )
    assert calc.ok is True
    assert calc.observation == "2448"

    finish = registry.dispatch("finish", {"answer": "2448 USD"})
    assert finish.ok is True
    assert finish.terminal == lab.TERMINAL_FINAL_ANSWER
    assert finish.answer == "2448 USD"
    assert finish.observation == "answer recorded: 2448 USD"


def test_finish_dispatch_and_validation(registry: lab.ToolRegistry) -> None:
    empty = registry.dispatch("finish", {"answer": "   "})
    assert empty.ok is False
    assert empty.terminal is None
    assert empty.answer is None
    assert empty.observation == "error: finish: answer must not be empty"

    wrong_type = registry.dispatch("finish", {"answer": 2448})
    assert wrong_type.ok is False
    assert wrong_type.observation == "error: finish: answer must be a string"


def test_unknown_tool_returns_error_observation_not_exception(
    registry: lab.ToolRegistry,
) -> None:
    outcome = registry.dispatch("price_lookup", {"sku": "atlas"})
    assert outcome.ok is False
    assert outcome.terminal is None
    assert outcome.observation.startswith("error: unknown tool 'price_lookup'")
    assert "calculator, finish, get_record, search_docs" in outcome.observation


def test_malformed_arguments_return_error_observations(
    registry: lab.ToolRegistry,
) -> None:
    missing = registry.dispatch("calculator", {})
    assert missing.ok is False
    assert missing.observation == (
        "error: calculator: missing required argument 'expression'"
    )

    unexpected = registry.dispatch(
        "calculator", {"expression": "1 + 1", "precision": 2}
    )
    assert unexpected.ok is False
    assert "unexpected argument 'precision'" in unexpected.observation

    not_an_object = registry.dispatch("calculator", ["1 + 1"])
    assert not_an_object.ok is False
    assert "arguments must be an object" in not_an_object.observation


# ---------------------------------------------------------------------------
# Error recovery scenarios
# ---------------------------------------------------------------------------


def test_unknown_tool_scenario_recovers_and_continues(
    runs: dict[str, lab.RunResult],
) -> None:
    run = runs["unknown_tool"]
    assert run.terminal_state == lab.TERMINAL_FINAL_ANSWER
    assert run.answer == "2448 USD"
    assert run.answer_correct is True
    assert run.is_success is True
    assert run.terminal_matches is True
    assert run.steps == 5
    assert run.tool_errors == 1

    error_events = [e for e in run.trace if e.phase == "observe-error"]
    assert len(error_events) == 1
    assert "unknown tool 'price_lookup'" in error_events[0].detail

    error_index = next(
        index
        for index, message in enumerate(run.messages)
        if message.role == "tool" and message.content.startswith("error:")
    )
    assert run.messages[error_index - 1].role == "assistant"
    assert run.messages[error_index - 1].name == "price_lookup"
    # the loop continued: next assistant turn is the recovery search
    assert run.messages[error_index + 1].role == "assistant"
    assert run.messages[error_index + 1].name == "search_docs"
    assert run.calls[0].observation_ok is False
    assert run.calls[1].observation_ok is True


def test_malformed_args_scenario_recovers_and_continues(
    runs: dict[str, lab.RunResult],
) -> None:
    run = runs["malformed_args"]
    assert run.terminal_state == lab.TERMINAL_FINAL_ANSWER
    assert run.answer == "2448 USD"
    assert run.is_success is True
    assert run.terminal_matches is True
    assert run.steps == 5
    assert run.tool_errors == 1

    first_assistant = run.messages[2]
    assert first_assistant.role == "assistant"
    assert first_assistant.name == "calculator"
    assert '"expression":240' in first_assistant.content
    first_tool = run.messages[3]
    assert first_tool.role == "tool"
    assert first_tool.content == "error: calculator: expression must be a string"
    assert run.calls[0].observation_ok is False
    assert run.calls[1].tool == "search_docs"
    assert run.calls[4].tool == "finish"
    assert run.messages[-1].content == "answer recorded: 2448 USD"


# ---------------------------------------------------------------------------
# Iteration cap
# ---------------------------------------------------------------------------


def test_max_iterations_terminates_at_cap(
    runs: dict[str, lab.RunResult], registry: lab.ToolRegistry
) -> None:
    run = runs["max_iterations"]
    assert run.terminal_state == lab.TERMINAL_MAX_ITERATIONS
    assert run.terminal_matches is True
    assert run.steps == run.max_iterations == 8
    assert len(run.calls) == 8
    assert run.answer is None
    assert run.answer_correct is False
    assert run.is_success is False
    assert run.tool_calls == 8
    assert all(call.tool == "search_docs" for call in run.calls)
    assert all(call.kind == "tool_call" for call in run.calls)
    # the policy cycles through four sub-questions, twice each
    assert [call.args["query"] for call in run.calls] == list(lab.LOOP_QUERIES) * 2
    assert run.trace[-1].phase == "stop"
    assert lab.TERMINAL_MAX_ITERATIONS in run.trace[-1].detail

    # a smaller cap is honored too: the loop never exceeds it
    smaller = lab.run_agent(
        lab.TASK,
        lab.POLICIES["loop_search"],
        registry,
        max_iterations=3,
    )
    assert smaller.terminal_state == lab.TERMINAL_MAX_ITERATIONS
    assert smaller.steps == 3
    assert len(smaller.calls) == 3
    assert len(smaller.messages) == 2 + 2 * 3
    assert smaller.total_tokens < run.total_tokens


# ---------------------------------------------------------------------------
# Budget caps
# ---------------------------------------------------------------------------


def test_budget_tokens_exhausted_before_overshoot(
    runs: dict[str, lab.RunResult],
) -> None:
    run = runs["budget_tokens"]
    budget = run.budget
    assert budget.max_tokens == 350
    assert budget.max_cost_usd is None
    assert run.terminal_state == lab.TERMINAL_BUDGET_EXHAUSTED
    assert run.terminal_matches is True
    assert run.total_tokens <= budget.max_tokens
    assert run.steps < run.max_iterations
    assert run.steps == 2
    assert run.answer is None
    assert run.answer_correct is False
    assert run.is_success is False
    assert "tokens" in run.stop_detail
    assert "budget_exhausted" in run.trace[-1].detail

    # the loop stopped exactly before the call that would not have fit
    blocked = lab.check_budget(
        budget,
        lab.messages_tokens(run.messages),
        run.total_tokens,
        run.cost_usd,
    )
    assert blocked.allowed is False
    assert blocked.projected_tokens > blocked.token_remaining
    assert run.total_tokens + blocked.projected_tokens > budget.max_tokens
    # the calculator was never reached; no finish was attempted
    assert not any(call.tool in ("calculator", "finish") for call in run.calls)


def test_budget_cost_exhausted_before_overshoot(
    runs: dict[str, lab.RunResult],
) -> None:
    run = runs["budget_cost"]
    budget = run.budget
    assert budget.max_cost_usd == 0.0025
    assert budget.max_tokens is None
    assert run.terminal_state == lab.TERMINAL_BUDGET_EXHAUSTED
    assert run.terminal_matches is True
    assert run.cost_usd <= budget.max_cost_usd + 1e-12
    assert run.steps < run.max_iterations
    assert run.steps == 3
    assert run.answer is None
    assert run.answer_correct is False
    assert run.is_success is False
    assert "cost" in run.stop_detail

    blocked = lab.check_budget(
        budget,
        lab.messages_tokens(run.messages),
        run.total_tokens,
        run.cost_usd,
    )
    assert blocked.allowed is False
    assert run.cost_usd + blocked.projected_cost_usd > budget.max_cost_usd

    # the calculator produced 2448, but the answer was never delivered
    assert run.messages[-1].role == "tool"
    assert run.messages[-1].name == "calculator"
    assert run.messages[-1].content == "2448"
    assert not any(message.name == "finish" for message in run.messages)


def test_check_budget_boundaries() -> None:
    unlimited = lab.Budget()
    decision = lab.check_budget(unlimited, 10_000, 10**9, 1e9)
    assert decision.allowed is True
    assert decision.token_remaining is None
    assert decision.cost_remaining_usd is None

    # prompt 60 + reserve 40 = 100 fits exactly; prompt 61 + 40 = 101 does not
    tight = lab.Budget(max_tokens=100)
    assert lab.check_budget(tight, 60, 0, 0.0).allowed is True
    blocked = lab.check_budget(tight, 61, 0, 0.0)
    assert blocked.allowed is False
    assert blocked.projected_tokens == 101
    assert blocked.token_remaining == 100
    assert "101 tokens" in blocked.reason
    # tokens already spent count against the cap
    assert lab.check_budget(tight, 60, 1, 0.0).allowed is False

    # reserve 40 output tokens costs $0.0006; prompt 40 adds $0.00012
    cheap = lab.Budget(max_cost_usd=0.0007)
    assert lab.check_budget(cheap, 0, 0, 0.0).allowed is True
    cost_blocked = lab.check_budget(cheap, 40, 0, 0.0)
    assert cost_blocked.allowed is False
    assert abs(cost_blocked.projected_cost_usd - 0.00072) < 1e-12
    assert "cost" in cost_blocked.reason


# ---------------------------------------------------------------------------
# Stop immediately on a final answer
# ---------------------------------------------------------------------------


def test_plain_final_answer_stops_after_one_model_call(
    registry: lab.ToolRegistry,
) -> None:
    invocations = {"count": 0}

    def one_shot(messages: list[lab.Message], state: lab.RunState) -> lab.ModelResponse:
        invocations["count"] += 1
        return lab.final_answer("2448 USD")

    run = lab.run_agent(lab.TASK, one_shot, registry, max_iterations=10)
    assert invocations["count"] == 1
    assert run.steps == 1
    assert run.terminal_state == lab.TERMINAL_FINAL_ANSWER
    assert run.answer == "2448 USD"
    assert run.tool_calls == 0
    assert run.tool_errors == 0
    assert [message.role for message in run.messages] == [
        "system",
        "user",
        "assistant",
    ]
    assert run.messages[-1].content == "2448 USD"
    assert f"terminal={lab.TERMINAL_FINAL_ANSWER}" in run.trace[-1].detail


def test_finish_tool_stops_without_extra_model_calls(
    registry: lab.ToolRegistry,
) -> None:
    invocations = {"count": 0}

    def finish_first(
        messages: list[lab.Message], state: lab.RunState
    ) -> lab.ModelResponse:
        invocations["count"] += 1
        if invocations["count"] == 1:
            return lab.tool_call("finish", answer="done")
        return lab.tool_call("search_docs", query="should never be sent")

    run = lab.run_agent(lab.TASK, finish_first, registry, max_iterations=10)
    assert invocations["count"] == 1
    assert run.steps == 1
    assert run.terminal_state == lab.TERMINAL_FINAL_ANSWER
    assert run.answer == "done"
    assert run.tool_calls == 1
    assert [message.role for message in run.messages] == [
        "system",
        "user",
        "assistant",
        "tool",
    ]
    assert run.messages[-1].content == "answer recorded: done"
    assert run.trace[-1].phase == "stop"


# ---------------------------------------------------------------------------
# Token and cost accounting
# ---------------------------------------------------------------------------


def test_token_count_proxy_is_deterministic() -> None:
    assert lab.token_count("") == 0
    assert lab.token_count("a  b") == 2
    assert lab.token_count("a b, c") == 4
    assert lab.token_count("record_id") == 1
    assert lab.tokenize("240 * (100 - 15)") == [
        "240",
        "*",
        "(",
        "100",
        "-",
        "15",
        ")",
    ]
    text = '{"tool":"finish","args":{"answer":"2448 USD"}}'
    assert lab.token_count(text) == lab.token_count(text) == 24


def test_token_accounting_matches_message_sizes(
    runs: dict[str, lab.RunResult],
) -> None:
    run = runs["success"]
    # replay prompt growth: call k sees system + user + (k-1) assistant/tool pairs
    for index, call in enumerate(run.calls):
        seen = run.messages[: 2 + 2 * index]
        assert call.messages_in_prompt == len(seen)
        assert call.prompt_tokens == lab.messages_tokens(seen)
        assert call.prompt_tokens == sum(lab.message_tokens(m) for m in seen)
        assistant_message = run.messages[2 + 2 * index]
        assert assistant_message.role == "assistant"
        assert call.completion == assistant_message.content
        assert call.completion_tokens == lab.token_count(assistant_message.content)
    assert run.prompt_tokens == sum(c.prompt_tokens for c in run.calls) == 599
    assert run.completion_tokens == sum(c.completion_tokens for c in run.calls) == 110
    assert run.total_tokens == run.prompt_tokens + run.completion_tokens == 709
    # the final messages array also holds the last tool result, appended after
    # the last model call, so it is bigger than the last prompt
    assert lab.messages_tokens(run.messages) > run.calls[-1].prompt_tokens


def test_prompt_tokens_grow_with_history(runs: dict[str, lab.RunResult]) -> None:
    run = runs["success"]
    prompts = [call.prompt_tokens for call in run.calls]
    assert prompts == [45, 125, 194, 235]
    assert prompts == sorted(prompts)
    assert prompts[-1] > prompts[0]
    assert [call.messages_in_prompt for call in run.calls] == [2, 4, 6, 8]

    loop_run = runs["max_iterations"]
    loop_prompts = [call.prompt_tokens for call in loop_run.calls]
    assert loop_prompts[0] == 45
    assert loop_prompts[-1] == 599
    assert all(later > earlier for earlier, later in zip(loop_prompts, loop_prompts[1:]))
    # cumulative prompt is superlinear: far above n * first_prompt
    assert loop_run.prompt_tokens == 2580
    assert loop_run.prompt_tokens > 7 * loop_run.steps * loop_prompts[0]


def test_cost_accounting_matches_totals(runs: dict[str, lab.RunResult]) -> None:
    for name, run in runs.items():
        expected = lab.call_cost(run.prompt_tokens, run.completion_tokens)
        assert abs(run.cost_usd - expected) < 1e-12, name
        assert run.total_tokens == run.prompt_tokens + run.completion_tokens
        for call in run.calls:
            per_call = lab.call_cost(call.prompt_tokens, call.completion_tokens)
            assert abs(call.cost_usd - per_call) < 1e-12
        assert abs(run.cost_usd - sum(c.cost_usd for c in run.calls)) < 1e-12
    assert abs(runs["success"].cost_usd - 0.003447) < 1e-9
    assert abs(runs["max_iterations"].cost_usd - 0.010920) < 1e-9


# ---------------------------------------------------------------------------
# Safe calculator
# ---------------------------------------------------------------------------


def test_calculator_evaluates_arithmetic_safely(registry: lab.ToolRegistry) -> None:
    assert lab.format_number(lab.safe_eval("240 * (100 - 15) / 100 * 12")) == "2448"
    assert lab.safe_eval("2 + 3 * 4") == 14
    assert lab.safe_eval("(2 + 3) * 4") == 20
    assert lab.safe_eval("10 / 4") == 2.5
    assert lab.safe_eval("7 // 2") == 3
    assert lab.safe_eval("7 % 3") == 1
    assert lab.safe_eval("2 ** 3") == 8
    assert lab.safe_eval("-5 + 2") == -3
    assert lab.safe_eval("-(2 + 3)") == -5
    assert lab.format_number(2.5) == "2.5"
    assert lab.format_number(10 / 3) == "3.333333"
    assert lab.format_number(4.0) == "4"

    outcome = registry.dispatch("calculator", {"expression": "1 + 2 * 3"})
    assert outcome.ok is True
    assert outcome.observation == "7"


@pytest.mark.parametrize(
    ("expression", "fragment"),
    [
        ("__import__('os').system('echo hi')", "disallowed"),
        ("open('/etc/passwd').read()", "disallowed"),
        ("(1).__class__", "disallowed"),
        ("x + 1", "disallowed"),
        ("True + 1", "disallowed literal"),
        ("'a' + 'b'", "disallowed literal"),
        ("[1, 2, 3]", "disallowed"),
        ("abs(-1)", "disallowed"),
        ("1 / 0", "division by zero"),
        ("5 % 0", "division by zero"),
        ("2 ** 100", "exponent"),
        ("9 ** 9 ** 9", "exponent"),
        ("1000001 ** 2", "base"),
        ("", "must not be empty"),
        ("1 +", "invalid syntax"),
        ("1" * 200, "too long"),
    ],
)
def test_calculator_rejects_unsafe_or_invalid_expressions(
    expression: str, fragment: str
) -> None:
    with pytest.raises(lab.CalculatorError) as excinfo:
        lab.safe_eval(expression)
    assert fragment in str(excinfo.value)


def test_calculator_tool_turns_rejections_into_error_observations(
    registry: lab.ToolRegistry,
) -> None:
    for expression in ("1 / 0", "__import__('os').system('echo hi')", "x + 1"):
        outcome = registry.dispatch("calculator", {"expression": expression})
        assert outcome.ok is False
        assert outcome.observation.startswith("error: calculator: ")
        assert outcome.terminal is None

    wrong_type = registry.dispatch("calculator", {"expression": 240})
    assert wrong_type.ok is False
    assert wrong_type.observation == "error: calculator: expression must be a string"


def test_record_and_search_tool_edge_cases(registry: lab.ToolRegistry) -> None:
    missing = registry.dispatch("get_record", {"record_id": "acme-discount"})
    assert missing.ok is False
    assert missing.observation == (
        "error: get_record: no record with id 'acme-discount'"
    )

    blank = registry.dispatch("search_docs", {"query": "   "})
    assert blank.ok is False
    assert "query must not be empty" in blank.observation

    no_hits = registry.dispatch("search_docs", {"query": "zzzqqq"})
    assert no_hits.ok is True
    assert no_hits.observation.startswith("no matching documents")

    ranking = lab.search_corpus("atlas plan list price per seat")
    assert ranking[0][0] == "doc:atlas-pricing"
    assert ranking[0][2] == 5
    assert len(ranking) == 2


# ---------------------------------------------------------------------------
# run_lab aggregates
# ---------------------------------------------------------------------------


def test_run_lab_returns_all_scenarios_with_consistent_counts(
    result: dict[str, object],
    runs: dict[str, lab.RunResult],
    scenarios: list[lab.Scenario],
) -> None:
    names = [
        "success",
        "max_iterations",
        "budget_tokens",
        "budget_cost",
        "unknown_tool",
        "malformed_args",
    ]
    assert [scenario.name for scenario in scenarios] == names
    assert list(runs) == names
    assert result["success"] is runs["success"]

    summary = result["summary"]
    assert summary["total_scenarios"] == 6
    assert summary["clean_success"] == 1
    assert summary["recoveries_succeeded"] == 2
    assert summary["guardrails_tripped"] == 3
    assert summary["terminal_final_answer"] == 3
    assert summary["terminal_max_iterations"] == 1
    assert summary["terminal_budget_exhausted"] == 2
    assert summary["expectations_met"] == 6
    assert summary["final_answer_correct"] == 3
    assert summary["facade_matches_success"] is True
    assert summary["total_tokens_all_scenarios"] == 6066
    assert abs(summary["total_cost_all_scenarios"] - 0.026898) < 1e-9
    # exactly one scenario is the clean success case
    assert len([scenario for scenario in scenarios if scenario.kind == "success"]) == 1

    for scenario in scenarios:
        run = runs[scenario.name]
        assert run.terminal_matches is True
        assert run.steps == len(run.calls)
        assert run.tool_calls == sum(1 for call in run.calls if call.kind == "tool_call")
        assert run.prompt_tokens == sum(call.prompt_tokens for call in run.calls)
        assert run.completion_tokens == sum(
            call.completion_tokens for call in run.calls
        )
        assert run.total_tokens == run.prompt_tokens + run.completion_tokens
        assert run.tool_errors == sum(
            1 for call in run.calls if call.observation and not call.observation_ok
        )
        assert len(run.messages) == 2 + 2 * run.tool_calls
        assert run.trace[0].phase == "think"
        assert run.trace[-1].phase == "stop"

    facade = result["facade"]
    assert isinstance(facade, lab.RunResult)
    assert facade.scenario == "framework_shim"
    assert facade.steps == 4
    assert facade.answer == "2448 USD"
    assert facade.prompt_tokens == runs["success"].prompt_tokens
    assert facade.completion_tokens == runs["success"].completion_tokens


def test_only_final_answer_runs_are_successful(runs: dict[str, lab.RunResult]) -> None:
    successful = sorted(name for name, run in runs.items() if run.is_success)
    assert successful == ["malformed_args", "success", "unknown_tool"]
    correct = sorted(name for name, run in runs.items() if run.answer_correct)
    assert correct == successful

    for name in ("max_iterations", "budget_tokens", "budget_cost"):
        run = runs[name]
        assert run.terminal_state in (
            lab.TERMINAL_MAX_ITERATIONS,
            lab.TERMINAL_BUDGET_EXHAUSTED,
        )
        assert run.answer is None
        assert run.answer_correct is False
        assert run.is_success is False
        assert not any(
            message.role == "assistant" and message.name == "finish"
            for message in run.messages
        )
    for name in ("success", "unknown_tool", "malformed_args"):
        run = runs[name]
        assert run.terminal_state == lab.TERMINAL_FINAL_ANSWER
        assert run.answer == lab.EXPECTED_ANSWER
        assert run.tool_errors <= 1

    # recovery costs one extra model call and one extra error observation
    success = runs["success"]
    for name in ("unknown_tool", "malformed_args"):
        run = runs[name]
        assert run.steps == success.steps + 1
        assert run.tool_errors == 1
        assert run.total_tokens > success.total_tokens
        assert run.cost_usd > success.cost_usd
    # an exhausted run that never answers still spent real tokens and dollars
    assert runs["budget_tokens"].total_tokens < success.total_tokens
    assert runs["max_iterations"].total_tokens > 3 * success.total_tokens
