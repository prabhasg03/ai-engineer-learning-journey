"""Domain error taxonomy module for Sourceline.

Provides a precise hierarchy of typed, semantic domain exceptions that bridge
internal runtime validation or provider tracking failures smoothly over to
standardised HTTP error envelopes.
"""

from typing import Any


class SourcelineError(Exception):
    """Base application exception for all Sourceline errors.

    Guarantees structural message handling and error mapping invariants.
    """

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


# ============================================================================
# 1. Pipeline & Data Validation Anomalies
# ============================================================================


class ValidationError(SourcelineError):
    """Raised when structured JSON schemas, filters, or text strings violate bounds."""

    pass


class TokenBudgetExceededError(ValidationError):
    """Raised when prompt composition structures break token overhead ceilings."""

    pass


class CorpusError(ValidationError):
    """Raised when corpus discovery, normalisation, or hashing cannot proceed."""

    pass


class ManifestValidationError(ValidationError):
    """Raised when a corpus manifest does not satisfy the published schema."""

    pass


class ChunkingError(ValidationError):
    """Raised when Markdown cannot be chunked without breaking a structural invariant."""

    pass


# ============================================================================
# 2. System Core State Boundaries
# ============================================================================


class SystemReadyError(SourcelineError):
    """Base boundary exception tracking cluster state discrepancies."""

    pass


class IndexNotReadyError(SystemReadyError):
    """Raised when query routing targets an unbuilt, empty, or compiling vector catalog."""

    pass


class IndexProfileMismatchError(SystemReadyError):
    """Raised when active app profiles disagree with stored table keys."""

    pass


# ============================================================================
# 3. Structural Storage & Lock Failures
# ============================================================================


class PersistenceError(SourcelineError):
    """Base exception for raw relational storage tracking discrepancies."""

    pass


class LockAcquisitionError(PersistenceError):
    """Raised when an active pg_try_advisory_lock blocks a concurrent indexing pipeline."""

    pass


class MigrationChecksumError(PersistenceError):
    """Raised when local schema files disagree with remote migration logs."""

    pass


# ============================================================================
# 4. Dependency & Operational Flaws
# ============================================================================


class UpstreamDependencyError(SourcelineError):
    """Base tracking layer guarding remote provider integrations."""

    pass


class UpstreamUnavailableError(UpstreamDependencyError):
    """Raised when a circuit breaker blows or a provider remains fully unreachable."""

    pass


class DeadlineExceededError(SourcelineError):
    """Raised when a monotonic context timeline expires during processing phases."""

    pass
