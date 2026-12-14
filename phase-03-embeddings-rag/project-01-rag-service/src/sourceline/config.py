"""Configuration for Sourceline.

Settings are read from ``SOURCELINE_*`` environment variables (and an optional local ``.env``).
The embedding profile key is *derived* from the chunker version, chunk sizes, embedding model, and
embedding dimensions. It is never accepted from the environment.

Field names and defaults mirror ``.env.example`` and ``docs/deployment-and-runbook.md``. If those
documents change, change this module in the same commit.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Literal, Self

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_CHUNKER_VERSION = "markdown-h2-v1"
DEFAULT_CHUNK_TARGET_CHARS = 1200
DEFAULT_CHUNK_OVERLAP_CHARS = 150
DEFAULT_CHUNK_MAX_CHARS = 1800
DEFAULT_EMBEDDING_DIMENSIONS = 1536

# Calibrated defaults. Real embeddings use the 0.20 floor. The deterministic local demo
# embedder produces hashed bag-of-words cosine scores that are far smaller, so it uses a
# lower floor; both are applied only when the operator leaves SCORE_FLOOR unset.
DEFAULT_SCORE_FLOOR = 0.20
DEFAULT_LEXICAL_SCORE_FLOOR = 0.05
LOCAL_SCORE_FLOOR = 0.04
LOCAL_LEXICAL_SCORE_FLOOR = 0.01

# Fixed prompt-overhead allocations. They are not operator-tunable: only the total context budget and
# the answer reserve are configuration. Keeping these constants out of the environment prevents a
# deployment from accidentally making the evidence budget negative.
INSTRUCTIONS_BUDGET_TOKENS = 400
QUESTION_BUDGET_TOKENS = 100
OVERHEAD_BUDGET_TOKENS = 100


class Settings(BaseSettings):
    """Validated application settings."""

    model_config = SettingsConfigDict(
        env_prefix="SOURCELINE_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Core
    ENV: Literal["local", "test", "hosted"] = "local"
    DATABASE_URL: str = "postgresql://sourceline:sourceline@127.0.0.1:5432/sourceline"
    ADMIN_TOKEN: str = ""
    QUERY_API_KEY: str = ""
    PUBLIC_DEBUG: bool = False
    LOG_QUESTIONS: bool = False
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: Literal["json", "console"] = "json"

    # Providers (OpenAI-compatible)
    # ``auto`` (default) uses OpenAI-compatible providers when a key is present and the
    # deterministic local providers otherwise. ``local`` forces the offline providers, which is
    # what the one-command demo launcher uses so it works without an API key.
    PROVIDER_MODE: Literal["auto", "openai", "local"] = "auto"
    OPENAI_API_KEY: str = ""
    OPENAI_BASE_URL: str = "https://api.openai.com/v1"
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    EMBEDDING_DIMENSIONS: int = DEFAULT_EMBEDDING_DIMENSIONS
    CHAT_MODEL: str = "gpt-4.1-mini"
    CHAT_TEMPERATURE: float = 0.0
    CHAT_MAX_OUTPUT_TOKENS: int = 500
    EMBED_TIMEOUT_SECONDS: float = 3.0
    CHAT_TIMEOUT_SECONDS: float = 20.0
    PROVIDER_MAX_RETRIES: int = 0
    TOKENIZER_ENCODING: str = "o200k_base"

    # Retrieval and answer budget
    TOP_K: int = 8
    CANDIDATE_K: int = 40
    EF_SEARCH: int = 80
    # None means "use the provider-aware default" (0.20 for real embeddings, 0.04 for the
    # deterministic local demo embedder). An explicit value always wins.
    SCORE_FLOOR: float | None = None
    LEXICAL_FALLBACK: bool = True
    LEXICAL_SCORE_FLOOR: float | None = None
    CONTEXT_BUDGET_TOKENS: int = 6000
    ANSWER_RESERVE_TOKENS: int = 700
    MAX_WORDS: int = 200
    REQUEST_DEADLINE_SECONDS: int = 30

    # Corpus and chunking
    CORPUS_ROOT: str = "../.."
    SOURCE_BASE_URL: str = ""
    EXPECTED_COMMIT: str = ""
    MAX_INDEX_AGE_SECONDS: int | None = None
    CHUNKER_VERSION: str = DEFAULT_CHUNKER_VERSION
    CHUNK_TARGET_CHARS: int = DEFAULT_CHUNK_TARGET_CHARS
    CHUNK_OVERLAP_CHARS: int = DEFAULT_CHUNK_OVERLAP_CHARS
    CHUNK_MAX_CHARS: int = DEFAULT_CHUNK_MAX_CHARS
    EMBED_BATCH_SIZE: int = 64

    # Ops and safety
    RATE_LIMIT_PER_MIN: int = 60
    RATE_LIMIT_BURST: int = 10
    QUERY_CONCURRENCY_PER_IP: int = 5
    QUERY_CONCURRENCY_GLOBAL: int = 8
    ADMIN_RATE_LIMIT_PER_MIN: int = 10
    MAX_BODY_BYTES: int = 32768
    # PDF upload limits. Uploads are extracted into the same encoded/indexed space as the
    # corpus, so the limits bound parsing work and embedding cost, not disk storage.
    MAX_UPLOAD_BYTES: int = 15 * 1024 * 1024
    MAX_UPLOAD_PAGES: int = 150
    DAILY_BUDGET_USD: float = 0.0
    TRUST_PROXY: bool = False
    CORS_ORIGINS: str = ""
    DB_POOL_MIN: int = 2
    DB_POOL_MAX: int = 10
    RETRY_AFTER_CAP_SECONDS: int = 30
    CIRCUIT_FAILURE_THRESHOLD: int = 5
    CIRCUIT_OPEN_SECONDS: int = 30
    METRICS_ENABLED: bool = True
    OTEL_ENABLED: bool = False

    @field_validator("MAX_INDEX_AGE_SECONDS", mode="before")
    @classmethod
    def _empty_index_age_is_none(cls, value: Any) -> Any:
        """Treat an empty env value (as shipped in ``.env.example``) as "disabled"."""
        if value == "":
            return None
        return value

    @field_validator("LOG_LEVEL")
    @classmethod
    def _valid_log_level(cls, value: str) -> str:
        normalized = value.upper()
        if normalized not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError(
                "SOURCELINE_LOG_LEVEL must be DEBUG, INFO, WARNING, ERROR, or CRITICAL."
            )
        return normalized

    @field_validator("PROVIDER_MAX_RETRIES")
    @classmethod
    def _sdk_retries_disabled(cls, value: int) -> int:
        if value != 0:
            raise ValueError(
                "SOURCELINE_PROVIDER_MAX_RETRIES must be 0; retries belong to the internal "
                "resilience layer, not the provider SDK."
            )
        return value

    @model_validator(mode="after")
    def _validate_ranges_and_budgets(self) -> Self:
        if self.EMBEDDING_DIMENSIONS <= 0:
            raise ValueError("SOURCELINE_EMBEDDING_DIMENSIONS must be positive.")
        if not 1 <= self.TOP_K <= 20:
            raise ValueError("SOURCELINE_TOP_K must be between 1 and 20.")
        if not self.TOP_K <= self.CANDIDATE_K <= 100:
            raise ValueError("SOURCELINE_CANDIDATE_K must be >= TOP_K and <= 100.")
        if self.EF_SEARCH < 1:
            raise ValueError("SOURCELINE_EF_SEARCH must be >= 1.")
        if self.SCORE_FLOOR is not None and not 0.0 <= self.SCORE_FLOOR <= 1.0:
            raise ValueError("SOURCELINE_SCORE_FLOOR must be between 0 and 1.")
        if (
            self.LEXICAL_SCORE_FLOOR is not None
            and not 0.0 <= self.LEXICAL_SCORE_FLOOR <= 1.0
        ):
            raise ValueError("SOURCELINE_LEXICAL_SCORE_FLOOR must be between 0 and 1.")
        if not 40 <= self.MAX_WORDS <= 400:
            raise ValueError("SOURCELINE_MAX_WORDS must be between 40 and 400.")
        if self.CONTEXT_BUDGET_TOKENS <= self.ANSWER_RESERVE_TOKENS + (
            INSTRUCTIONS_BUDGET_TOKENS + QUESTION_BUDGET_TOKENS + OVERHEAD_BUDGET_TOKENS
        ):
            raise ValueError(
                "SOURCELINE_CONTEXT_BUDGET_TOKENS must leave room for evidence after the answer "
                "reserve and fixed prompt overhead."
            )
        if self.CHUNK_TARGET_CHARS < 1:
            raise ValueError("SOURCELINE_CHUNK_TARGET_CHARS must be positive.")
        if not 0 <= self.CHUNK_OVERLAP_CHARS < self.CHUNK_TARGET_CHARS:
            raise ValueError(
                "SOURCELINE_CHUNK_OVERLAP_CHARS must be >= 0 and smaller than the target size."
            )
        if self.CHUNK_TARGET_CHARS > self.CHUNK_MAX_CHARS:
            raise ValueError(
                "SOURCELINE_CHUNK_TARGET_CHARS must not exceed SOURCELINE_CHUNK_MAX_CHARS."
            )
        if self.EMBED_BATCH_SIZE < 1:
            raise ValueError("SOURCELINE_EMBED_BATCH_SIZE must be positive.")
        if self.DB_POOL_MIN < 1 or self.DB_POOL_MIN > self.DB_POOL_MAX:
            raise ValueError(
                "Database pool sizes must satisfy 1 <= SOURCELINE_DB_POOL_MIN <= "
                "SOURCELINE_DB_POOL_MAX."
            )
        if self.REQUEST_DEADLINE_SECONDS < 1:
            raise ValueError("SOURCELINE_REQUEST_DEADLINE_SECONDS must be positive.")
        if self.MAX_UPLOAD_BYTES < 1024:
            raise ValueError("SOURCELINE_MAX_UPLOAD_BYTES must be at least 1024.")
        if not 1 <= self.MAX_UPLOAD_PAGES <= 1000:
            raise ValueError("SOURCELINE_MAX_UPLOAD_PAGES must be between 1 and 1000.")
        return self

    @model_validator(mode="after")
    def _hosted_safety_guards(self) -> Self:
        if self.ENV == "hosted":
            if self.PUBLIC_DEBUG:
                raise ValueError(
                    "SOURCELINE_PUBLIC_DEBUG is forbidden when SOURCELINE_ENV=hosted."
                )
            if self.DAILY_BUDGET_USD <= 0:
                raise ValueError(
                    "SOURCELINE_DAILY_BUDGET_USD must be greater than 0 when "
                    "SOURCELINE_ENV=hosted."
                )
            if self.PROVIDER_MODE != "openai" and not self.OPENAI_API_KEY:
                raise ValueError(
                    "Hosted deployments require SOURCELINE_OPENAI_API_KEY; the offline local "
                    "providers are for the demo only."
                )
        return self

    # ------------------------------------------------------------------
    # Derived values
    # ------------------------------------------------------------------
    @property
    def effective_embedding_model(self) -> str:
        """Model name actually used by the active provider."""
        return "local-hash-v1" if self.use_local_providers else self.EMBEDDING_MODEL

    @property
    def effective_chat_model(self) -> str:
        """Chat model name actually used by the active provider."""
        return "local-extractive-v1" if self.use_local_providers else self.CHAT_MODEL

    @property
    def PROFILE_KEY(self) -> str:  # noqa: N802 - stable external contract
        """The embedding profile key stored on every document, chunk, and index-state row."""
        return (
            f"{self.CHUNKER_VERSION}|{self.CHUNK_TARGET_CHARS}|{self.CHUNK_OVERLAP_CHARS}|"
            f"{self.effective_embedding_model}|{self.EMBEDDING_DIMENSIONS}"
        )

    @property
    def evidence_context_budget(self) -> int:
        """Tokens available for retrieved evidence after all fixed reservations."""
        return (
            self.CONTEXT_BUDGET_TOKENS
            - self.ANSWER_RESERVE_TOKENS
            - INSTRUCTIONS_BUDGET_TOKENS
            - QUESTION_BUDGET_TOKENS
            - OVERHEAD_BUDGET_TOKENS
        )

    @property
    def cors_origins(self) -> tuple[str, ...]:
        """CORS origins as a tuple; empty means same-origin only (the default)."""
        return tuple(
            origin.strip() for origin in self.CORS_ORIGINS.split(",") if origin.strip()
        )

    @property
    def is_test(self) -> bool:
        return self.ENV == "test"

    @property
    def use_local_providers(self) -> bool:
        """Whether to use the deterministic offline providers.

        Tests use the fake providers (which answer from a tiny fixed knowledge base); the
        local providers are a real, corpus-grounded extractive implementation used by the
        offline demo so the service works without an API key.
        """
        if self.is_test:
            return False
        if self.PROVIDER_MODE == "local":
            return True
        if self.PROVIDER_MODE == "openai":
            return False
        return not bool(self.OPENAI_API_KEY)

    @property
    def provider_label(self) -> str:
        if self.is_test:
            return "fake"
        return "local" if self.use_local_providers else "openai-compatible"

    @property
    def effective_score_floor(self) -> float:
        """Score floor used by retrieval.

        An explicit SCORE_FLOOR always wins. Otherwise the local hashed embedder uses a
        lower demo floor; real embeddings use the calibrated 0.20 floor.
        """
        if self.SCORE_FLOOR is not None:
            return self.SCORE_FLOOR
        return LOCAL_SCORE_FLOOR if self.use_local_providers else DEFAULT_SCORE_FLOOR

    @property
    def effective_lexical_score_floor(self) -> float:
        if self.LEXICAL_SCORE_FLOOR is not None:
            return self.LEXICAL_SCORE_FLOOR
        return (
            LOCAL_LEXICAL_SCORE_FLOOR
            if self.use_local_providers
            else DEFAULT_LEXICAL_SCORE_FLOOR
        )

    # Backwards-compatible aliases for the first config draft. New code should use the documented
    # names above.
    @property
    def TOTAL_TOKEN_BUDGET(self) -> int:  # noqa: N802
        return self.CONTEXT_BUDGET_TOKENS

    @property
    def ANSWER_RESERVE_BUDGET(self) -> int:  # noqa: N802
        return self.ANSWER_RESERVE_TOKENS

    @property
    def INSTRUCTIONS_BUDGET(self) -> int:  # noqa: N802
        return INSTRUCTIONS_BUDGET_TOKENS

    @property
    def QUESTION_BUDGET(self) -> int:  # noqa: N802
        return QUESTION_BUDGET_TOKENS

    @property
    def OVERHEAD_BUDGET(self) -> int:  # noqa: N802
        return OVERHEAD_BUDGET_TOKENS

    @property
    def EMBEDDING_DIMS(self) -> int:  # noqa: N802
        return self.EMBEDDING_DIMENSIONS

    @property
    def LLM_MODEL(self) -> str:  # noqa: N802
        return self.CHAT_MODEL

    @property
    def ENVIRONMENT(self) -> str:  # noqa: N802
        return self.ENV

    def require_provider_credentials(self) -> None:
        """Fail with a readable message when a real provider call is attempted without a key."""
        if self.use_local_providers:
            return
        if not self.OPENAI_API_KEY and not self.is_test:
            raise ValueError(
                "SOURCELINE_OPENAI_API_KEY is required for provider calls. Set it in .env, use "
                "SOURCELINE_PROVIDER_MODE=local, or use SOURCELINE_ENV=test with the fake provider."
            )


def load_config(**overrides: Any) -> Settings:
    """Build a :class:`Settings` instance, allowing explicit test overrides."""
    return Settings(**overrides)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings instance used by the app factory and CLIs."""
    return Settings()
