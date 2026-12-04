"""Internal approval schemas for the synthetic demonstration."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ApprovalProposal(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    proposal_id: str = Field(min_length=1)

    department: str = Field(min_length=1)

    projected_shortage: int = Field(gt=0)

    proposed_action: Literal[
        "review_capacity_adjustment"
    ]

    rationale: str

    constraints: list[str]

    data_source: Literal[
        "synthetic_demo"
    ] = "synthetic_demo"

    requires_approval: Literal[True] = True


class ApprovalDecision(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        str_strip_whitespace=True,
    )

    proposal_id: str = Field(min_length=1)

    decision: Literal[
        "approve",
        "reject",
    ]

    reviewer_id: str = Field(min_length=1)

    reason: str = Field(
        min_length=1,
        max_length=500,
    )
