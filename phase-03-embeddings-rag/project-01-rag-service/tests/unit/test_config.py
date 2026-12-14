from __future__ import annotations

import pytest
from pydantic import ValidationError

from sourceline.config import Settings, load_config

BASE = dict(
    _env_file=None,
    ENV="local",
    PROVIDER_MODE="openai",
    DATABASE_URL="postgresql://sourceline:sourceline@127.0.0.1:5432/sourceline",
    ADMIN_TOKEN="admin-token",
)


def make_settings(**overrides):
    values = {**BASE, **overrides}
    return Settings(**values)


def test_profile_key_default_matches_contract():
    settings = make_settings()
    assert settings.PROFILE_KEY == (
        "markdown-h2-v1|1200|150|text-embedding-3-small|1536"
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"CHUNKER_VERSION": "markdown-h2-v2"},
        {"CHUNK_TARGET_CHARS": 1400},
        {"CHUNK_OVERLAP_CHARS": 200},
        {"EMBEDDING_MODEL": "nomic-embed-text"},
        {"EMBEDDING_DIMENSIONS": 768},
    ],
)
def test_profile_key_changes_with_each_component(overrides):
    assert make_settings(**overrides).PROFILE_KEY != make_settings().PROFILE_KEY


def test_evidence_budget_is_derived():
    settings = make_settings()
    assert settings.evidence_context_budget == 4700
    assert settings.TOTAL_TOKEN_BUDGET == 6000
    assert settings.ANSWER_RESERVE_BUDGET == 700
    assert settings.EMBEDDING_DIMS == 1536
    assert settings.LLM_MODEL == "gpt-4.1-mini"


def test_hosted_public_debug_is_rejected():
    with pytest.raises(ValidationError):
        make_settings(ENV="hosted", PUBLIC_DEBUG=True, DAILY_BUDGET_USD=5)


def test_hosted_requires_a_daily_budget():
    with pytest.raises(ValidationError):
        make_settings(ENV="hosted", DAILY_BUDGET_USD=0)


def test_provider_sdk_retries_must_be_zero():
    with pytest.raises(ValidationError):
        make_settings(PROVIDER_MAX_RETRIES=1)


def test_top_k_cannot_exceed_candidate_k():
    with pytest.raises(ValidationError):
        make_settings(TOP_K=20, CANDIDATE_K=10)


def test_chunk_target_cannot_exceed_max():
    with pytest.raises(ValidationError):
        make_settings(CHUNK_TARGET_CHARS=2000, CHUNK_MAX_CHARS=1800)


def test_impossible_budget_is_rejected():
    with pytest.raises(ValidationError):
        make_settings(CONTEXT_BUDGET_TOKENS=1000, ANSWER_RESERVE_TOKENS=700)


def test_empty_max_index_age_becomes_none():
    assert make_settings(MAX_INDEX_AGE_SECONDS="").MAX_INDEX_AGE_SECONDS is None


def test_cors_origins_are_parsed():
    settings = make_settings(CORS_ORIGINS="https://a.example, https://b.example")
    assert settings.cors_origins == ("https://a.example", "https://b.example")


def test_load_config_accepts_overrides():
    settings = load_config(_env_file=None, ENV="test", OPENAI_API_KEY="")
    assert settings.ENV == "test"
    assert settings.is_test is True


def test_local_mode_uses_local_models_in_profile_key():
    settings = make_settings(PROVIDER_MODE="local")
    assert settings.use_local_providers is True
    assert settings.effective_embedding_model == "local-hash-v1"
    assert settings.effective_chat_model == "local-extractive-v1"
    assert settings.PROFILE_KEY == "markdown-h2-v1|1200|150|local-hash-v1|1536"


def test_auto_mode_without_key_uses_local_providers():
    settings = make_settings(PROVIDER_MODE="auto", OPENAI_API_KEY="")
    assert settings.use_local_providers is True
    assert settings.provider_label == "local"


def test_auto_mode_with_key_uses_openai_providers():
    settings = make_settings(PROVIDER_MODE="auto", OPENAI_API_KEY="sk-test")
    assert settings.use_local_providers is False
    assert settings.provider_label == "openai-compatible"


def test_hosted_mode_rejects_local_providers():
    with pytest.raises(ValidationError):
        make_settings(
            ENV="hosted",
            PROVIDER_MODE="local",
            DAILY_BUDGET_USD=5,
        )


def test_local_mode_uses_lower_default_score_floor():
    settings = make_settings(PROVIDER_MODE="local")
    assert settings.effective_score_floor == 0.04
    assert settings.effective_lexical_score_floor == 0.01


def test_openai_mode_keeps_calibrated_score_floor():
    settings = make_settings(PROVIDER_MODE="openai", OPENAI_API_KEY="sk-test")
    assert settings.effective_score_floor == 0.20
    assert settings.effective_lexical_score_floor == 0.05


def test_explicit_local_score_floor_is_respected():
    settings = make_settings(
        PROVIDER_MODE="local",
        SCORE_FLOOR=0.12,
        LEXICAL_SCORE_FLOOR=0.03,
    )
    assert settings.effective_score_floor == 0.12
    assert settings.effective_lexical_score_floor == 0.03
