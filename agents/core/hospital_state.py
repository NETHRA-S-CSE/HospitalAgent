"""Shared internal LangGraph state for HospitalAgent."""

import operator

from typing import Annotated, TypedDict

from agents.core.enums import (
    ApprovalStatus,
    WorkflowStatus,
)

from agents.core.models import HospitalEvent, new_id


class HospitalState(TypedDict, total=False):
    """Shared workflow state for the central orchestrator."""

    workflow_id: str

    event: dict

    status: str

    selected_agents: list[str]

    completed_agents: Annotated[list[str], operator.add]

    bed_snapshots: Annotated[list[dict], operator.add]

    agent_results: Annotated[list[dict], operator.add]

    findings: Annotated[list[dict], operator.add]

    proposals: Annotated[list[dict], operator.add]

    approval_status: str

    errors: Annotated[list[dict], operator.add]

    traces: Annotated[list[dict], operator.add]

    iteration_count: int


def create_initial_state(
    event: HospitalEvent | dict,
) -> HospitalState:
    """Validate an event and initialize a fresh workflow."""

    validated_event = HospitalEvent.model_validate(event)

    return HospitalState(
        workflow_id=new_id(),
        event=validated_event.model_dump(mode="json"),
        status=WorkflowStatus.INITIALIZED.value,
        selected_agents=[],
        completed_agents=[],
        bed_snapshots=[],
        agent_results=[],
        findings=[],
        proposals=[],
        approval_status=ApprovalStatus.NOT_REQUESTED.value,
        errors=[],
        traces=[],
        iteration_count=0,
    )

