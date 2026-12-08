"""Internal staffing forecast and assessment models.

These models support synthetic operational demonstrations.
They are not approved clinical staffing standards or finalized
team integration contracts.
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


def validate_assumptions(
    assumptions: list[str],
) -> None:

    if any(
        not assumption.strip()
        for assumption in assumptions
    ):

        raise ValueError(
            "Assumptions cannot contain blank values."
        )


class StaffForecastRequest(InternalModel):
    """Request staffing demand for a resource snapshot."""

    snapshot_id: str = Field(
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

    synthetic_only: Literal[True] = True


class StaffRoleRequirement(InternalModel):
    """Predicted staffing requirement for one role."""

    role: str = Field(
        min_length=1,
        max_length=64,
    )

    required_staff: int = Field(
        ge=0,
        strict=True,
    )

    @field_validator("role")
    @classmethod
    def normalize_role(cls, value: str) -> str:

        return value.strip().casefold()


class StaffForecastResult(InternalModel):
    """Validated staffing demand forecast."""

    forecast_id: str = Field(
        default_factory=new_id,
        min_length=1,
    )

    snapshot_id: str = Field(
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

    role_requirements: list[
        StaffRoleRequirement
    ] = Field(
        min_length=1,
    )

    data_source: DataSource

    generated_at: AwareDatetime

    assumptions: list[str] = Field(
        min_length=1,
    )

    synthetic_only: Literal[True] = True

    @model_validator(mode="after")
    def validate_forecast(self):

        if self.data_source not in (
            DataSource.SYNTHETIC_MOCK,
            DataSource.INTELLIGENCE,
        ):

            raise ValueError(
                "Invalid staffing forecast data source."
            )

        roles = [
            requirement.role
            for requirement in self.role_requirements
        ]

        if len(roles) != len(set(roles)):

            raise ValueError(
                "Duplicate staffing requirements."
            )

        validate_assumptions(
            self.assumptions
        )

        return self

    @property
    def total_required_staff(self) -> int:

        return sum(
            requirement.required_staff
            for requirement in self.role_requirements
        )


class StaffRoleAssessment(InternalModel):
    """Staffing requirement and coverage for one role."""

    role: str = Field(
        min_length=1,
        max_length=64,
    )

    required_staff: int = Field(
        ge=0,
        strict=True,
    )

    total_staff: int = Field(
        ge=0,
        strict=True,
    )

    available_staff: int = Field(
        ge=0,
        strict=True,
    )

    on_duty_staff: int = Field(
        ge=0,
        strict=True,
    )

    busy_staff: int = Field(
        ge=0,
        strict=True,
    )

    off_duty_staff: int = Field(
        ge=0,
        strict=True,
    )

    on_leave_staff: int = Field(
        ge=0,
        strict=True,
    )

    assumed_coverage: int = Field(
        ge=0,
        strict=True,
    )

    projected_shortage: int = Field(
        ge=0,
        strict=True,
    )

    average_workload_score: float | None = Field(
        default=None,
        ge=0,
        le=100,
        strict=True,
        allow_inf_nan=False,
    )

    @field_validator("role")
    @classmethod
    def normalize_role(cls, value: str) -> str:

        return value.strip().casefold()

    @model_validator(mode="after")
    def validate_assessment(self):

        accounted_staff = (
            self.available_staff
            + self.on_duty_staff
            + self.busy_staff
            + self.off_duty_staff
            + self.on_leave_staff
        )

        if accounted_staff != self.total_staff:

            raise ValueError(
                "Staff status counts must equal total_staff."
            )

        expected_coverage = (
            self.available_staff
            + self.on_duty_staff
            + self.busy_staff
        )

        if self.assumed_coverage != expected_coverage:

            raise ValueError(
                "Assumed coverage is inconsistent "
                "with staff status counts."
            )

        expected_shortage = max(
            0,
            self.required_staff
            - self.assumed_coverage,
        )

        if self.projected_shortage != expected_shortage:

            raise ValueError(
                "Projected shortage is inconsistent "
                "with staffing requirements."
            )

        if self.total_staff == 0:

            if self.average_workload_score is not None:

                raise ValueError(
                    "Empty roles cannot have "
                    "an average workload score."
                )

        elif self.average_workload_score is None:

            raise ValueError(
                "Non-empty roles require "
                "an average workload score."
            )

        return self


class StaffDemandAssessment(InternalModel):
    """Consolidated synthetic staffing assessment."""

    assessment_id: str = Field(
        default_factory=new_id,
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

    role_assessments: list[
        StaffRoleAssessment
    ] = Field(
        min_length=1,
    )

    total_required_staff: int = Field(
        ge=0,
        strict=True,
    )

    total_assumed_coverage: int = Field(
        ge=0,
        strict=True,
    )

    total_projected_shortage: int = Field(
        ge=0,
        strict=True,
    )

    resource_data_source: DataSource

    forecast_data_source: DataSource

    coverage_policy: Literal[
        "synthetic_assigned_coverage_v1"
    ] = "synthetic_assigned_coverage_v1"

    assumptions: list[str] = Field(
        min_length=1,
    )

    forecast_generated_at: AwareDatetime | None = None

    created_at: AwareDatetime = Field(
        default_factory=utc_now,
    )

    synthetic_only: Literal[True] = True

    @model_validator(mode="after")
    def validate_assessment(self):

        if self.resource_data_source not in (
            DataSource.SYNTHETIC_MOCK,
            DataSource.BACKEND,
        ):

            raise ValueError(
                "Invalid staff resource data source."
            )

        if self.forecast_data_source not in (
            DataSource.SYNTHETIC_MOCK,
            DataSource.INTELLIGENCE,
        ):

            raise ValueError(
                "Invalid staffing forecast data source."
            )

        roles = [
            assessment.role
            for assessment in self.role_assessments
        ]

        if len(roles) != len(set(roles)):

            raise ValueError(
                "Duplicate role assessments."
            )

        expected_required = sum(
            assessment.required_staff
            for assessment in self.role_assessments
        )

        expected_coverage = sum(
            assessment.assumed_coverage
            for assessment in self.role_assessments
        )

        expected_shortage = sum(
            assessment.projected_shortage
            for assessment in self.role_assessments
        )

        if self.total_required_staff != expected_required:

            raise ValueError(
                "Total staffing requirements are inconsistent."
            )

        if self.total_assumed_coverage != expected_coverage:

            raise ValueError(
                "Total staffing coverage is inconsistent."
            )

        if self.total_projected_shortage != expected_shortage:

            raise ValueError(
                "Total staffing shortage is inconsistent."
            )

        validate_assumptions(
            self.assumptions
        )

        return self

    @property
    def optimization_required(self) -> bool:

        return self.total_projected_shortage > 0
