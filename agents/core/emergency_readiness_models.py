"""Internal emergency evidence readiness models.

Synthetic operational decision support only.
Freshness limits are configurable demonstration policies,
not clinically validated hospital operating standards.
"""

from typing import Literal

from pydantic import (
    AwareDatetime,
    Field,
    model_validator,
)

from agents.core.models import (
    InternalModel,
    new_id,
    utc_now,
)


ReadinessIssueCode = Literal[
    "missing_bed_assessment",
    "missing_staff_assessment",
    "missing_equipment_snapshot",
    "unknown_demand_scope",
    "invalid_evidence",
    "unusable_bed_result",
    "unusable_staff_result",
    "stale_resource_snapshot",
    "stale_forecast_evidence",
    "future_timestamp",
    "resource_observation_skew",
    "missing_required_timestamp",
    "inconsistent_timestamp_order",
]


ReadinessResource = Literal[
    "emergency",
    "bed",
    "staff",
    "equipment",
    "combined",
]


class EmergencyFreshnessPolicy(InternalModel):
    """Configurable synthetic evidence freshness policy."""

    policy_version: Literal[
        "synthetic_emergency_freshness_v1"
    ] = "synthetic_emergency_freshness_v1"

    max_resource_age_seconds: int = Field(
        default=300,
        gt=0,
        strict=True,
    )

    max_forecast_age_seconds: int = Field(
        default=900,
        gt=0,
        strict=True,
    )

    max_resource_skew_seconds: int = Field(
        default=60,
        ge=0,
        strict=True,
    )

    synthetic_only: Literal[True] = True


class EmergencyReadinessIssue(InternalModel):
    """A blocking issue identified during evidence validation."""

    code: ReadinessIssueCode

    resource: ReadinessResource

    message: str = Field(
        min_length=1,
        max_length=500,
    )

    evidence_refs: list[str] = Field(
        default_factory=list
    )

    @model_validator(mode="after")
    def validate_references(self):

        if any(
            not reference.strip()
            for reference in self.evidence_refs
        ):
            raise ValueError(
                "Readiness evidence references cannot be blank."
            )

        if len(self.evidence_refs) != len(
            set(self.evidence_refs)
        ):
            raise ValueError(
                "Duplicate readiness evidence references."
            )

        return self


class EmergencyReadinessResult(InternalModel):
    """Result of checking evidence before capacity assessment."""

    readiness_id: str = Field(
        default_factory=new_id,
        min_length=1,
    )

    evidence_id: str = Field(
        min_length=1,
    )

    department_code: str = Field(
        min_length=1,
        max_length=32,
    )

    evaluated_at: AwareDatetime = Field(
        default_factory=utc_now
    )

    policy: EmergencyFreshnessPolicy

    ready: bool = Field(
        strict=True
    )

    issues: list[EmergencyReadinessIssue] = Field(
        default_factory=list
    )

    evidence_refs: list[str] = Field(
        default_factory=list
    )

    synthetic_only: Literal[True] = True

    executable: Literal[False] = False

    execution_performed: Literal[False] = False

    resource_change_requires_approval: Literal[True] = True

    backend_revalidation_required: Literal[True] = True

    @model_validator(mode="after")
    def validate_readiness_consistency(self):

        if self.ready and self.issues:
            raise ValueError(
                "Ready evidence cannot contain blocking issues."
            )

        if not self.ready and not self.issues:
            raise ValueError(
                "Not-ready evidence requires blocking issues."
            )

        if self.ready and not self.evidence_refs:
            raise ValueError(
                "Ready evidence requires evidence references."
            )

        if any(
            not reference.strip()
            for reference in self.evidence_refs
        ):
            raise ValueError(
                "Readiness evidence references cannot be blank."
            )

        if len(self.evidence_refs) != len(
            set(self.evidence_refs)
        ):
            raise ValueError(
                "Duplicate readiness evidence references."
            )

        known_references = set(self.evidence_refs)

        for issue in self.issues:

            if not set(issue.evidence_refs).issubset(
                known_references
            ):
                raise ValueError(
                    "Readiness issue contains unknown evidence references."
                )

        return self

    @property
    def issue_count(self) -> int:

        return len(self.issues)

    @property
    def requires_evidence_refresh(self) -> bool:

        refresh_codes = {
            "stale_resource_snapshot",
            "stale_forecast_evidence",
            "future_timestamp",
            "resource_observation_skew",
            "missing_required_timestamp",
            "inconsistent_timestamp_order",
        }

        return any(
            issue.code in refresh_codes
            for issue in self.issues
        )
