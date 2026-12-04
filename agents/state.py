
"""
HospitalAgent - Member 1
Internal demonstration workflow state.

This is not the finalized shared API contract.
"""

from typing import Literal, TypedDict


class DemoWorkflowState(TypedDict, total=False):
    """State shared between demonstration nodes."""

    # Input data
    department: str
    total_beds: int
    occupied_beds: int
    additional_admissions: int

    # Calculated information
    available_beds: int
    occupancy_rate: float
    projected_shortage: int

    # Validation information
    is_valid: bool
    errors: list[str]

    # Workflow output
    status: Literal[
        "invalid_input",
        "shortage_detected",
        "no_projected_shortage",
    ]

    recommendation: str
    requires_approval: bool
