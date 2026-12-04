
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


InvestigationType = Literal[
    "verify_forecast",
    "check_bed_availability",
    "check_staff_availability",
    "check_equipment_availability",
    "retrieve_approved_capacity_options",
    "request_optimization",
    "continue_monitoring",
]

RiskType = Literal[
    "capacity_shortage",
    "possible_staffing_pressure",
    "possible_equipment_pressure",
    "possible_admission_delays",
]


class LLMResourceAnalysis(BaseModel):

    model_config = ConfigDict(extra="forbid")

    department: str
    projected_shortage: int = Field(ge=0)
    risks: list[RiskType]
    investigations: list[InvestigationType]


class StructuredAnalysisResult(BaseModel):

    model_config = ConfigDict(extra="forbid")

    department: str
    total_beds: int = Field(gt=0)
    occupied_beds: int = Field(ge=0)
    available_beds: int = Field(ge=0)
    occupancy_rate: float = Field(ge=0, le=100)
    projected_shortage: int = Field(ge=0)

    status: Literal[
        "shortage_detected",
        "no_projected_shortage",
    ]

    risks: list[RiskType]
    investigations: list[InvestigationType]

    analysis_source: Literal[
        "groq",
        "deterministic_fallback",
    ]

    requires_approval: Literal[False] = False

    resource_change_requires_approval: Literal[
        True
    ] = True

    approval_authority: Literal[
        "unknown"
    ] = "unknown"

    error_code: Literal[
        "llm_failure",
        "inconsistent_response",
    ] | None = None
