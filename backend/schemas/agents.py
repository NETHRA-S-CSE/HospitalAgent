"""Pydantic schemas for Stage 7 agent orchestration and activity APIs."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


AgentScope = Literal[
    "bed_agent",
    "staff_agent",
    "both",
    "orchestrator",
    "emergency_agent",
    "inventory_agent",
    "equipment_agent",
    "patient_flow_agent",
]
AgentImplementationStatus = Literal[
    "implemented",
    "implemented_deterministic",
    "deferred_placeholder",
]
AgentEventTypeLiteral = Literal[
    "resource_check",
    "bed_shortage",
    "staff_shortage",
    "emergency_surge",
    "inventory_alert",
    "equipment_alert",
    "patient_flow_alert",
]
StaffShiftLiteral = Literal["day", "evening", "night"]


class AgentCapabilityStatus(BaseModel):
    """Explicit readiness record distinguishing implemented vs deferred Member 1 modules."""

    agent_key: str
    display_name: str
    module_path: str
    status: AgentImplementationStatus
    notes: str


class AgentRunItem(BaseModel):
    """Serialized persisted record from the PostgreSQL agent_runs table."""

    id: int
    run_id: str
    agent_name: str
    department_code: str
    event_type: str
    outcome: str
    snapshot_id: str | None = None
    traces: list[dict[str, Any]] = Field(default_factory=list)
    findings: list[dict[str, Any]] = Field(default_factory=list)
    approval_action_id: int | None = None
    requested_by: str | None = None
    is_synthetic: bool = True
    created_at: datetime


class AgentActivityResponse(BaseModel):
    """GET /api/v1/agents/activity payload."""

    capabilities: list[AgentCapabilityStatus]
    recent_runs: list[AgentRunItem]
    groq_configured: bool
    synthetic_only: Literal[True] = True


class AgentAnalyzeRequest(BaseModel):
    """POST /api/v1/agents/analyze payload for running implemented Member 1 agents."""

    model_config = ConfigDict(extra="forbid")

    department_code: str = Field(..., min_length=1, max_length=32)
    agent_scope: AgentScope = "both"
    event_type: AgentEventTypeLiteral = "resource_check"
    shift: StaffShiftLiteral = "day"
    forecast_hours: int = Field(default=24, ge=1, le=24)
    description: str = Field(
        default="Synthetic operational readiness check via HospitalAgent API",
        min_length=3,
        max_length=500,
    )
    use_groq_reasoning: bool = False
    include_policy_rag: bool = True
    inventory_forecast_days: Literal[1, 3, 7] = 3
    expected_arrivals: int = Field(default=6, ge=0, le=500)
    policy_source: Literal["synthetic_test_policy", "caller_approved_policy"] = (
        "synthetic_test_policy"
    )
    approved_policy: dict[str, Any] | None = None

    @field_validator("department_code")
    @classmethod
    def normalize_department_code(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if not cleaned:
            raise ValueError("department_code cannot be empty")
        return cleaned


class AgentAnalyzeResponse(BaseModel):
    """Response from POST /api/v1/agents/analyze with non-executable findings & staged approvals."""

    event_id: str
    department_code: str
    agent_scope: AgentScope
    disposition: str | None = None
    runs: list[AgentRunItem]
    staged_approval_ids: list[int] = Field(default_factory=list)
    deferred_modules: list[str] = Field(default_factory=list)
    policy_explanation: dict[str, Any] | None = None
    groq_configured: bool
    synthetic_only: Literal[True] = True
    executable: Literal[False] = False

