"""Exception hierarchy for Vaada."""


class VaadaError(Exception):
    pass


class ValidationError(VaadaError, ValueError):
    """Input failed validation. Safe to show to the caller."""


class PlanningError(VaadaError):
    """A schedule could not be produced or failed its own invariant checks."""


class VersionConflict(VaadaError):
    """Optimistic-concurrency check failed: the plan changed since it was read."""


class ExtractionError(VaadaError):
    """Model output could not be trusted."""


class ExtractionUnavailable(ExtractionError):
    """The model service could not be reached or refused the request."""
