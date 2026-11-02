from __future__ import annotations

import pytest

from sourceline.config import Settings
from sourceline.domain.tokens import (
    TokenBudget,
    count_tokens,
    ensure_embedding_limit,
    pack_blocks,
    truncate_tokens,
)
from sourceline.errors import ValidationError


def test_count_tokens_is_positive():
    assert count_tokens("hello world") > 0


def test_budget_from_settings_uses_documented_reservations():
    settings = Settings(_env_file=None, ENV="test")
    budget = TokenBudget.from_settings(settings)
    assert budget.total == 6000
    assert budget.answer_reserve == 700
    assert budget.evidence_budget == 4700


def test_budget_components_must_leave_room():
    with pytest.raises(ValidationError):
        TokenBudget(
            total=100, answer_reserve=10, instructions=60, question=20, overhead=20
        )


def test_remaining_evidence_grows_when_actual_instructions_are_smaller():
    budget = TokenBudget(total=6000, answer_reserve=700)
    assert (
        budget.remaining_for_evidence(actual_instructions=100) > budget.evidence_budget
    )


def test_pack_blocks_skips_oversized_but_keeps_fitting_blocks():
    packed = pack_blocks(
        [("small", "short evidence"), ("huge", "word " * 5000)],
        budget_tokens=20,
    )
    assert [block_id for block_id, _text in packed.selected] == ["small"]
    assert [block_id for block_id, _text in packed.skipped] == ["huge"]
    assert packed.used_tokens <= 20
    assert packed.abstained is False


def test_pack_blocks_abstains_when_nothing_fits():
    packed = pack_blocks([("huge", "word " * 5000)], budget_tokens=1)
    assert packed.selected == ()
    assert packed.abstained is True


def test_embedding_limit_fails_closed():
    with pytest.raises(ValidationError):
        ensure_embedding_limit("word " * 9000)


def test_truncate_tokens_respects_limit():
    text = "one two three four five six seven eight nine ten"
    truncated = truncate_tokens(text, 3)
    assert count_tokens(truncated) <= 3
    assert len(truncated) < len(text)
