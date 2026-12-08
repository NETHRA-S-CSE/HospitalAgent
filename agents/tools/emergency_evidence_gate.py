"""Controlled entry point for emergency capacity assessment.

Synthetic operational decision support only.
Readiness does not authorize resource changes or execution.
"""

from datetime import datetime

from pydantic import ValidationError

from agents.core.emergency_models import (
    EmergencyEvidence,
)

from agents.core.emergency_readiness_models import (
    EmergencyFreshnessPolicy,
    EmergencyReadinessResult,
)

from agents.core.exceptions import (
    InvalidResourceDataError,
)

from agents.tools.emergency_readiness_validator import (
    EmergencyReadinessValidator,
)


class EmergencyEvidenceNotReadyError(
    InvalidResourceDataError
):
    """Valid evidence that is not ready for assessment."""

    error_code = "emergency_evidence_not_ready"

    def __init__(
        self,
        readiness: EmergencyReadinessResult,
    ):

        self.readiness = (
            EmergencyReadinessResult.model_validate(
                readiness.model_dump(mode="python")
            )
        )

        super().__init__(
            "Emergency evidence contains blocking readiness issues."
        )


class EmergencyEvidenceGate:
    """Revalidate evidence immediately before assessment."""

    def __init__(
        self,
        policy: EmergencyFreshnessPolicy | None = None,
    ):

        self.validator = EmergencyReadinessValidator(
            policy=policy,
        )

    def require_ready(
        self,
        evidence: EmergencyEvidence,
        *,
        evaluated_at: datetime | None = None,
    ) -> tuple[
        EmergencyEvidence,
        EmergencyReadinessResult,
    ]:
        """Return independent validated evidence or reject it."""

        if not isinstance(
            evidence,
            EmergencyEvidence,
        ):

            raise InvalidResourceDataError(
                "Expected an EmergencyEvidence instance."
            )

        try:

            validated = evidence.validated_copy()

            readiness = self.validator.evaluate(
                validated,
                evaluated_at=evaluated_at,
            )

        except ValidationError as exc:

            raise InvalidResourceDataError(
                "Emergency evidence failed structural validation."
            ) from exc

        if not readiness.ready:

            raise EmergencyEvidenceNotReadyError(
                readiness
            )

        return validated, readiness
