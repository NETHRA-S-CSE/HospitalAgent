"""Internal exceptions for HospitalAgent agents."""


class AgentError(Exception):
    """Base exception for the agentic AI layer."""

    error_code = "agent_error"


class ProviderUnavailableError(AgentError):
    """A required data or intelligence provider is unavailable."""

    error_code = "provider_unavailable"


class InvalidResourceDataError(AgentError):
    """Resource data is missing, inconsistent or invalid."""

    error_code = "invalid_resource_data"


class InvalidForecastError(AgentError):
    """A forecasting response failed validation."""

    error_code = "invalid_forecast"


class StaleResourceDataError(AgentError):
    """Resource data is no longer sufficiently current."""

    error_code = "stale_resource_data"


class OptimizationInfeasibleError(AgentError):
    """No feasible optimization plan was returned."""

    error_code = "optimization_infeasible"


class ApprovalRequiredError(AgentError):
    """An operation requires authorized human approval."""

    error_code = "approval_required"
