"""Validated internal staff resource models for HospitalAgent.

These models are provisional agent-layer structures.
They do not replace the team's shared integration contracts.
"""

from pydantic import (
    AwareDatetime,
    Field,
    model_validator,
)

from agents.core.enums import (
    DataSource,
    StaffShift,
    StaffStatus,
)

from agents.core.models import (
    InternalModel,
    new_id,
)


class StaffResource(InternalModel):
    """Agent-facing representation of an individual staff member."""

    employee_code: str = Field(
        min_length=1,
        max_length=32,
    )

    department_code: str = Field(
        min_length=1,
        max_length=32,
    )

    role: str = Field(
        min_length=1,
        max_length=64,
    )

    shift: StaffShift

    availability_status: StaffStatus

    workload_score: float = Field(
        ge=0,
        le=100,
        strict=True,
        allow_inf_nan=False,
    )

    updated_at: AwareDatetime


class StaffRoleSummary(InternalModel):
    """Staff resource counts for one role within a shift."""

    role: str = Field(
        min_length=1,
        max_length=64,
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

    average_workload_score: float | None = Field(
        default=None,
        ge=0,
        le=100,
        strict=True,
        allow_inf_nan=False,
    )

    @model_validator(mode="after")
    def validate_staff_counts(self):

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

        if self.total_staff == 0:

            if self.average_workload_score is not None:

                raise ValueError(
                    "Empty staff groups cannot have "
                    "an average workload score."
                )

        elif self.average_workload_score is None:

            raise ValueError(
                "Non-empty staff groups require "
                "an average workload score."
            )

        return self

    @property
    def availability_rate(self) -> float | None:
        """Percentage explicitly marked available."""

        if self.total_staff == 0:

            return None

        return round(
            self.available_staff
            / self.total_staff
            * 100,
            2,
        )


class StaffCapacitySnapshot(InternalModel):
    """Validated department and shift-level staff summary."""

    snapshot_id: str = Field(
        default_factory=new_id,
        min_length=1,
    )

    department_code: str = Field(
        min_length=1,
        max_length=32,
    )

    shift: StaffShift

    total_staff: int = Field(
        ge=0,
        strict=True,
    )

    role_summaries: list[StaffRoleSummary] = Field(
        default_factory=list,
    )

    data_source: DataSource

    captured_at: AwareDatetime

    @model_validator(mode="after")
    def validate_snapshot(self):

        if self.data_source not in (
            DataSource.SYNTHETIC_MOCK,
            DataSource.BACKEND,
        ):

            raise ValueError(
                "Invalid staff resource data source."
            )

        roles = [
            summary.role.strip().casefold()
            for summary in self.role_summaries
        ]

        if len(roles) != len(set(roles)):

            raise ValueError(
                "Duplicate staff role summaries "
                "are not allowed."
            )

        accounted_staff = sum(
            summary.total_staff
            for summary in self.role_summaries
        )

        if accounted_staff != self.total_staff:

            raise ValueError(
                "Role totals must equal snapshot total_staff."
            )

        return self

    @property
    def available_staff(self) -> int:

        return sum(
            summary.available_staff
            for summary in self.role_summaries
        )

    @property
    def on_duty_staff(self) -> int:

        return sum(
            summary.on_duty_staff
            for summary in self.role_summaries
        )

    @property
    def busy_staff(self) -> int:

        return sum(
            summary.busy_staff
            for summary in self.role_summaries
        )

    @property
    def off_duty_staff(self) -> int:

        return sum(
            summary.off_duty_staff
            for summary in self.role_summaries
        )

    @property
    def on_leave_staff(self) -> int:

        return sum(
            summary.on_leave_staff
            for summary in self.role_summaries
        )

    @property
    def availability_rate(self) -> float | None:

        if self.total_staff == 0:

            return None

        return round(
            self.available_staff
            / self.total_staff
            * 100,
            2,
        )
