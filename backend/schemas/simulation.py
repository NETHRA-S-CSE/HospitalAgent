"""Pydantic schemas for Stage 8 asynchronous SimPy digital twin simulations."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


AllocationStrategyLiteral = Literal["rule_based", "optimized", "forecast_assisted"]
SnapshotSourceLiteral = Literal["postgresql", "synthetic_dataset"]
SimulationJobStatus = Literal["queued", "running", "completed", "failed"]


class SimulationScenarioInfo(BaseModel):
    """Metadata describing an available deterministic simulation scenario."""

    scenario_id: str
    scenario_name: str
    description: str
    default_duration_hours: float


class SimulationRunRequest(BaseModel):
    """POST /api/v1/simulations/run payload."""

    model_config = ConfigDict(extra="forbid")

    scenario_name: str = Field(default="emergency_surge", min_length=1, max_length=80)
    duration_hours: float = Field(default=6.0, gt=0.5, le=168.0)
    allocation_strategy: AllocationStrategyLiteral = "optimized"
    compare_strategies: bool = False
    snapshot_source: SnapshotSourceLiteral = "postgresql"
    random_seed: int = Field(default=42, ge=0, le=1_000_000)
    arrival_rate_multiplier: float = Field(default=1.0, ge=0.5, le=3.0)
    allow_cross_dept_transfers: bool = False
    policy_source: Literal["synthetic_test_policy", "caller_approved_policy"] = (
        "synthetic_test_policy"
    )
    approved_policy: dict[str, Any] | None = None

    @field_validator("scenario_name")
    @classmethod
    def _clean_scenario(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if not cleaned:
            raise ValueError("scenario_name cannot be empty")
        return cleaned


class SimulationJobResponse(BaseModel):
    """Serialized simulation job metadata and completed results (non-executable)."""

    job_id: str
    scenario_name: str
    allocation_strategy: str
    snapshot_source: SnapshotSourceLiteral = "postgresql"
    status: SimulationJobStatus
    requested_by: str | None = None
    config: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] | None = None
    error_message: str | None = None
    synthetic_only: Literal[True] = True
    is_clinically_validated: Literal[False] = False
    executable: Literal[False] = False
    created_at: datetime
    completed_at: datetime | None = None


class SimulationCatalogResponse(BaseModel):
    """GET /api/v1/simulations payload listing available scenarios and recent jobs."""

    scenarios: list[SimulationScenarioInfo]
    recent_jobs: list[SimulationJobResponse]
    synthetic_only: Literal[True] = True
    is_clinically_validated: Literal[False] = False

