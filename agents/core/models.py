"""Validated internal models for HospitalAgent.

These models are provisional agent-layer structures.
They do not replace the team's shared integration contracts.
"""

from datetime import datetime, timezone
from typing import Literal
from uuid import uuid4

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from agents.core.enums import (
    AgentName,
    BedStatus,
    DataSource,
    EventType,
    FindingSeverity,
    FindingStatus,
)


def utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp."""

    return datetime.now(timezone.utc)


def new_id() -> str:
    """Generate an internal unique reference."""

    return str(uuid4())


class InternalModel(BaseModel):
    """Common validation configuration."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )


class HospitalEvent(InternalModel):
    """Synthetic operational event supplied to the workflow."""

    event_id: str = Field(default_factory=new_id, min_length=1)
    event_type: EventType
    department_code: str = Field(min_length=1, max_length=32)

    description: str = Field(min_length=1, max_length=500)

    forecast_hours: int = Field(
        default=6,
        ge=1,
        le=24,
        strict=True,
    )

    created_at: AwareDatetime = Field(default_factory=utc_now)

    synthetic_only: Literal[True] = True


class BedResource(InternalModel):
    """Agent-facing representation of an individual bed."""

    bed_number: str = Field(min_length=1, max_length=32)
    department_code: str = Field(min_length=1, max_length=32)
    ward_type: str = Field(min_length=1, max_length=64)

    status: BedStatus
    is_critical: bool

    updated_at: AwareDatetime


class BedCapacitySnapshot(InternalModel):
    """Validated departmental bed capacity summary."""

    snapshot_id: str = Field(default_factory=new_id, min_length=1)
    department_code: str = Field(min_length=1, max_length=32)

    total_beds: int = Field(ge=0, strict=True)
    occupied_beds: int = Field(ge=0, strict=True)
    available_beds: int = Field(ge=0, strict=True)
    reserved_beds: int = Field(ge=0, strict=True)
    maintenance_beds: int = Field(ge=0, strict=True)

    data_source: DataSource
    captured_at: AwareDatetime

    @model_validator(mode="after")
    def validate_capacity(self):
        accounted_beds = (
            self.occupied_beds
            + self.available_beds
            + self.reserved_beds
            + self.maintenance_beds
        )

        if accounted_beds != self.total_beds:
            raise ValueError(
                "Bed status counts must equal total_beds."
            )

        return self

    @property
    def occupancy_rate(self) -> float | None:
        """Occupied beds as a percentage of total beds."""

        if self.total_beds == 0:
            return None

        return round(
            self.occupied_beds / self.total_beds * 100,
            2,
        )


class AgentFinding(InternalModel):
    """Structured finding produced by a specialized agent."""

    finding_id: str = Field(default_factory=new_id, min_length=1)

    agent_name: AgentName
    department_code: str = Field(min_length=1, max_length=32)

    status: FindingStatus
    severity: FindingSeverity

    summary: str = Field(min_length=1, max_length=1000)

    evidence_refs: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)

    created_at: AwareDatetime = Field(default_factory=utc_now)


class ActionProposal(InternalModel):
    """A proposed resource change, never an execution command."""

    plan_reference: str = Field(
        default_factory=new_id,
        min_length=1,
        max_length=64,
    )

    requested_by_agent: AgentName

    department_code: str = Field(min_length=1, max_length=32)

    action_type: str = Field(min_length=1, max_length=64)

    summary: str = Field(min_length=1, max_length=255)

    reasoning: str = Field(min_length=1, max_length=2000)

    resource_references: list[str] = Field(min_length=1)
    evidence_refs: list[str] = Field(min_length=1)
    constraints: list[str] = Field(min_length=1)

    alternatives: list[str] = Field(default_factory=list)

    requires_approval: Literal[True] = True

    backend_revalidation_required: Literal[True] = True

    execution_performed: Literal[False] = False

    created_at: AwareDatetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def validate_references(self):
        for values in (
            self.resource_references,
            self.evidence_refs,
            self.constraints,
        ):
            if any(not value.strip() for value in values):
                raise ValueError(
                    "References and constraints cannot be blank."
                )

        if len(set(self.resource_references)) != len(
            self.resource_references
        ):
            raise ValueError(
                "Duplicate resource references are not allowed."
            )

        return self


class WorkflowError(InternalModel):
    """Structured, non-sensitive workflow error."""

    error_code: str = Field(min_length=1, max_length=100)

    message: str = Field(min_length=1, max_length=500)

    agent_name: AgentName | None = None

    retryable: bool = False

    created_at: AwareDatetime = Field(default_factory=utc_now)


class AgentTrace(InternalModel):
    """Operational agent activity record."""

    trace_id: str = Field(default_factory=new_id, min_length=1)

    agent_name: AgentName

    activity: str = Field(min_length=1, max_length=100)

    message: str = Field(min_length=1, max_length=500)

    created_at: AwareDatetime = Field(default_factory=utc_now)
