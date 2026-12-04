"""Provisional internal planning contracts."""

from typing import Literal

from pydantic import Field, model_validator

from agents.core.enums import DataSource
from agents.core.models import InternalModel, new_id


class OptimizationRequest(InternalModel):

    assessment_id: str = Field(min_length=1)
    snapshot_id: str = Field(min_length=1)
    department_code: str = Field(min_length=1)
    forecast_hours: int = Field(ge=1, le=24, strict=True)
    projected_shortage: int = Field(gt=0, strict=True)

    synthetic_only: Literal[True] = True


class OptimizationResult(InternalModel):

    optimization_id: str = Field(
        default_factory=new_id,
        min_length=1,
    )

    assessment_id: str = Field(min_length=1)
    snapshot_id: str = Field(min_length=1)
    department_code: str = Field(min_length=1)

    status: Literal[
        "feasible",
        "infeasible",
        "insufficient_data",
    ]

    requested_shortage: int = Field(gt=0, strict=True)
    covered_shortage: int = Field(ge=0, strict=True)

    constraints: list[str] = Field(min_length=1)
    explanation: str = Field(min_length=1)

    data_source: DataSource

    executable: Literal[False] = False

    @model_validator(mode="after")
    def validate_result(self):

        if self.data_source not in (
            DataSource.SYNTHETIC_MOCK,
            DataSource.INTELLIGENCE,
        ):
            raise ValueError("Unsupported optimization source.")

        if any(not c.strip() for c in self.constraints):
            raise ValueError("Blank constraint.")

        if self.covered_shortage > self.requested_shortage:
            raise ValueError("Coverage exceeds shortage.")

        if self.status == "feasible":

            if self.covered_shortage != self.requested_shortage:
                raise ValueError("Incomplete feasible result.")

        elif self.covered_shortage != 0:

            raise ValueError(
                "Unsuccessful result cannot claim coverage."
            )

        return self


class SimulationRequest(InternalModel):

    optimization_id: str = Field(min_length=1)
    assessment_id: str = Field(min_length=1)
    snapshot_id: str = Field(min_length=1)
    department_code: str = Field(min_length=1)

    forecast_hours: int = Field(ge=1, le=24, strict=True)
    baseline_shortage: int = Field(gt=0, strict=True)

    synthetic_only: Literal[True] = True


class SimulationResult(InternalModel):

    simulation_id: str = Field(
        default_factory=new_id,
        min_length=1,
    )

    optimization_id: str = Field(min_length=1)
    assessment_id: str = Field(min_length=1)
    snapshot_id: str = Field(min_length=1)
    department_code: str = Field(min_length=1)

    forecast_hours: int = Field(ge=1, le=24, strict=True)

    baseline_shortage: int = Field(gt=0, strict=True)
    simulated_shortage: int = Field(ge=0, strict=True)

    assumptions: list[str] = Field(min_length=1)
    data_source: DataSource

    hypothetical: Literal[True] = True
    execution_performed: Literal[False] = False

    @model_validator(mode="after")
    def validate_result(self):

        if self.data_source not in (
            DataSource.SYNTHETIC_MOCK,
            DataSource.INTELLIGENCE,
        ):
            raise ValueError("Unsupported simulation source.")

        if any(not a.strip() for a in self.assumptions):
            raise ValueError("Blank simulation assumption.")

        return self

    @property
    def shortage_reduction(self) -> int:

        return (
            self.baseline_shortage
            - self.simulated_shortage
        )
