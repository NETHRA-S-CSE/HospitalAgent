"""Provisional internal forecasting models for HospitalAgent."""

from typing import Literal

from pydantic import (
    AwareDatetime,
    Field,
    model_validator,
)

from agents.core.enums import DataSource

from agents.core.models import (
    InternalModel,
    new_id,
    utc_now,
)


class BedForecastRequest(InternalModel):
    """Request a forecast for a specific resource snapshot."""

    snapshot_id: str = Field(min_length=1)

    department_code: str = Field(
        min_length=1,
        max_length=32,
    )

    forecast_hours: int = Field(
        ge=1,
        le=24,
        strict=True,
    )

    synthetic_only: Literal[True] = True


class BedForecastResult(InternalModel):
    """Validated additional bed demand forecast."""

    forecast_id: str = Field(
        default_factory=new_id,
        min_length=1,
    )

    snapshot_id: str = Field(min_length=1)

    department_code: str = Field(
        min_length=1,
        max_length=32,
    )

    forecast_hours: int = Field(
        ge=1,
        le=24,
        strict=True,
    )

    predicted_additional_demand: int = Field(
        ge=0,
        strict=True,
    )

    assumed_departures: Literal[0] = 0

    data_source: DataSource

    generated_at: AwareDatetime = Field(
        default_factory=utc_now
    )

    assumptions: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_source_and_assumptions(self):

        if self.data_source not in (
            DataSource.SYNTHETIC_MOCK,
            DataSource.INTELLIGENCE,
        ):
            raise ValueError(
                "Unsupported forecasting data source."
            )

        if any(
            not item.strip()
            for item in self.assumptions
        ):
            raise ValueError(
                "Forecast assumptions cannot be blank."
            )

        return self


class BedDemandAssessment(InternalModel):
    """Combined resource and forecast evidence."""

    assessment_id: str = Field(
        default_factory=new_id,
        min_length=1,
    )

    snapshot_id: str = Field(min_length=1)

    forecast_id: str = Field(min_length=1)

    department_code: str = Field(
        min_length=1,
        max_length=32,
    )

    forecast_hours: int = Field(
        ge=1,
        le=24,
        strict=True,
    )

    available_beds: int = Field(
        ge=0,
        strict=True,
    )

    predicted_additional_demand: int = Field(
        ge=0,
        strict=True,
    )

    projected_shortage: int = Field(
        ge=0,
        strict=True,
    )

    resource_data_source: DataSource

    forecast_data_source: DataSource

    assumptions: list[str] = Field(min_length=1)

    forecast_generated_at: AwareDatetime | None = None

    created_at: AwareDatetime = Field(
        default_factory=utc_now
    )

    @model_validator(mode="after")
    def validate_shortage(self):

        expected = max(
            0,
            self.predicted_additional_demand
            - self.available_beds,
        )

        if self.projected_shortage != expected:
            raise ValueError(
                "Projected shortage is inconsistent."
            )

        return self

    @property
    def optimization_required(self) -> bool:

        return self.projected_shortage > 0
