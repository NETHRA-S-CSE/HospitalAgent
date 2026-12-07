"""Internal staff optimization models.

These models represent synthetic optimization requests
and hypothetical results, not executable staff allocations
or finalized cross-member integration contracts.
"""

from typing import Literal

from pydantic import (
    AwareDatetime,
    Field,
    field_validator,
    model_validator,
)

from agents.core.enums import (
    DataSource,
    StaffShift,
)

from agents.core.models import (
    InternalModel,
    new_id,
    utc_now,
)

from agents.core.staff_forecast_models import (
    StaffDemandAssessment,
)


StaffOptimizationStatus = Literal[
    "feasible",
    "infeasible",
    "insufficient_data",
]


class StaffRoleShortage(InternalModel):
    """Positive staffing shortage for one role."""

    role: str = Field(
        min_length=1,
        max_length=64,
    )

    projected_shortage: int = Field(
        gt=0,
        strict=True,
    )

    @field_validator("role")
    @classmethod
    def normalize_role(cls, value: str) -> str:

        return value.strip().casefold()


class StaffOptimizationRequest(InternalModel):
    """Request optimization for a staffing assessment."""

    assessment_id: str = Field(
        min_length=1,
    )

    snapshot_id: str = Field(
        min_length=1,
    )

    forecast_id: str = Field(
        min_length=1,
    )

    department_code: str = Field(
        min_length=1,
        max_length=32,
    )

    shift: StaffShift

    forecast_hours: int = Field(
        ge=1,
        le=24,
        strict=True,
    )

    role_shortages: list[
        StaffRoleShortage
    ] = Field(
        min_length=1,
    )

    total_projected_shortage: int = Field(
        gt=0,
        strict=True,
    )

    synthetic_only: Literal[True] = True

    @model_validator(mode="after")
    def validate_request(self):

        roles = [
            item.role
            for item in self.role_shortages
        ]

        if len(roles) != len(set(roles)):

            raise ValueError(
                "Duplicate role shortages."
            )

        expected_total = sum(
            item.projected_shortage
            for item in self.role_shortages
        )

        if self.total_projected_shortage != expected_total:

            raise ValueError(
                "Total projected shortage is inconsistent."
            )

        return self

    @classmethod
    def from_assessment(
        cls,
        assessment: StaffDemandAssessment,
    ) -> "StaffOptimizationRequest":

        assessment = (
            StaffDemandAssessment.model_validate(
                assessment.model_dump()
            )
        )

        if not assessment.optimization_required:

            raise ValueError(
                "Staff optimization requires a positive shortage."
            )

        shortages = [
            StaffRoleShortage(
                role=item.role,
                projected_shortage=(
                    item.projected_shortage
                ),
            )
            for item in assessment.role_assessments
            if item.projected_shortage > 0
        ]

        return cls(
            assessment_id=assessment.assessment_id,
            snapshot_id=assessment.snapshot_id,
            forecast_id=assessment.forecast_id,
            department_code=assessment.department_code,
            shift=assessment.shift,
            forecast_hours=assessment.forecast_hours,
            role_shortages=shortages,
            total_projected_shortage=(
                assessment.total_projected_shortage
            ),
        )


class StaffRoleCoverage(InternalModel):
    """Hypothetical shortage coverage for one role."""

    role: str = Field(
        min_length=1,
        max_length=64,
    )

    requested_shortage: int = Field(
        gt=0,
        strict=True,
    )

    covered_shortage: int = Field(
        ge=0,
        strict=True,
    )

    @field_validator("role")
    @classmethod
    def normalize_role(cls, value: str) -> str:

        return value.strip().casefold()

    @model_validator(mode="after")
    def validate_coverage(self):

        if self.covered_shortage > self.requested_shortage:

            raise ValueError(
                "Coverage cannot exceed requested shortage."
            )

        return self

    @property
    def remaining_shortage(self) -> int:

        return (
            self.requested_shortage
            - self.covered_shortage
        )


class StaffOptimizationResult(InternalModel):
    """Validated hypothetical staff optimization result."""

    optimization_id: str = Field(
        default_factory=new_id,
        min_length=1,
    )

    assessment_id: str = Field(
        min_length=1,
    )

    snapshot_id: str = Field(
        min_length=1,
    )

    forecast_id: str = Field(
        min_length=1,
    )

    department_code: str = Field(
        min_length=1,
        max_length=32,
    )

    shift: StaffShift

    forecast_hours: int = Field(
        ge=1,
        le=24,
        strict=True,
    )

    status: StaffOptimizationStatus

    role_coverage: list[
        StaffRoleCoverage
    ] = Field(
        min_length=1,
    )

    total_requested_shortage: int = Field(
        gt=0,
        strict=True,
    )

    total_covered_shortage: int = Field(
        ge=0,
        strict=True,
    )

    total_remaining_shortage: int = Field(
        ge=0,
        strict=True,
    )

    constraints: list[str] = Field(
        min_length=1,
    )

    explanation: str = Field(
        min_length=1,
        max_length=2000,
    )

    data_source: DataSource

    generated_at: AwareDatetime

    synthetic_only: Literal[True] = True

    hypothetical: Literal[True] = True

    executable: Literal[False] = False

    execution_performed: Literal[False] = False

    resource_change_requires_approval: Literal[
        True
    ] = True

    backend_revalidation_required: Literal[
        True
    ] = True

    @model_validator(mode="after")
    def validate_result(self):

        if self.data_source not in (
            DataSource.SYNTHETIC_MOCK,
            DataSource.INTELLIGENCE,
        ):

            raise ValueError(
                "Invalid staff optimization data source."
            )

        roles = [
            item.role
            for item in self.role_coverage
        ]

        if len(roles) != len(set(roles)):

            raise ValueError(
                "Duplicate role coverage records."
            )

        expected_requested = sum(
            item.requested_shortage
            for item in self.role_coverage
        )

        expected_covered = sum(
            item.covered_shortage
            for item in self.role_coverage
        )

        expected_remaining = sum(
            item.remaining_shortage
            for item in self.role_coverage
        )

        if self.total_requested_shortage != expected_requested:

            raise ValueError(
                "Total requested shortage is inconsistent."
            )

        if self.total_covered_shortage != expected_covered:

            raise ValueError(
                "Total covered shortage is inconsistent."
            )

        if self.total_remaining_shortage != expected_remaining:

            raise ValueError(
                "Total remaining shortage is inconsistent."
            )

        if self.status == "feasible":

            if any(
                item.remaining_shortage != 0
                for item in self.role_coverage
            ):

                raise ValueError(
                    "Feasible results must cover every role shortage."
                )

        else:

            if any(
                item.covered_shortage != 0
                for item in self.role_coverage
            ):

                raise ValueError(
                    "Unsuccessful results cannot claim coverage."
                )

        if any(
            not constraint.strip()
            for constraint in self.constraints
        ):

            raise ValueError(
                "Constraints cannot contain blank values."
            )

        return self

    @property
    def coverage_rate_pct(self) -> float:

        return round(
            self.total_covered_shortage
            / self.total_requested_shortage
            * 100,
            2,
        )
