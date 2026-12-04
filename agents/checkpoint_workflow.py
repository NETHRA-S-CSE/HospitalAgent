"""Persistent synthetic hospital workflow demonstration."""

import operator

from typing import Annotated
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, START, END

from agents.workflow_demo import DemoHospitalInput


class CheckpointInput(TypedDict):

    department: str
    total_beds: int
    occupied_beds: int
    additional_admissions: int


class CheckpointWorkflowState(TypedDict, total=False):

    department: str
    total_beds: int
    occupied_beds: int
    additional_admissions: int

    available_beds: int
    occupancy_rate: float
    projected_shortage: int

    status: str

    event_count: int

    event_history: Annotated[
        list[dict],
        operator.add,
    ]


def validate_event(
    state: CheckpointWorkflowState,
) -> dict:

    hospital_input = DemoHospitalInput.model_validate({
        "department": state["department"],
        "total_beds": state["total_beds"],
        "occupied_beds": state["occupied_beds"],
        "additional_admissions": (
            state["additional_admissions"]
        ),
    })

    return hospital_input.model_dump()


def calculate_resources(
    state: CheckpointWorkflowState,
) -> dict:

    total = state["total_beds"]
    occupied = state["occupied_beds"]

    available = total - occupied

    shortage = max(
        0,
        state["additional_admissions"] - available,
    )

    return {
        "available_beds": available,
        "occupancy_rate": round(
            occupied / total * 100,
            2,
        ),
        "projected_shortage": shortage,
        "status": (
            "shortage_detected"
            if shortage > 0
            else "no_projected_shortage"
        ),
    }


def record_event(
    state: CheckpointWorkflowState,
) -> dict:

    count = state.get("event_count", 0) + 1

    event = {
        "event_number": count,
        "data_source": "synthetic_demo",
        "department": state["department"],
        "total_beds": state["total_beds"],
        "occupied_beds": state["occupied_beds"],
        "available_beds": state["available_beds"],
        "additional_admissions": (
            state["additional_admissions"]
        ),
        "projected_shortage": (
            state["projected_shortage"]
        ),
        "status": state["status"],
    }

    return {
        "event_count": count,
        "event_history": [event],
    }


def build_checkpoint_workflow(checkpointer):

    graph = StateGraph(
        CheckpointWorkflowState,
        input_schema=CheckpointInput,
    )

    graph.add_node(
        "validate_event",
        validate_event,
    )

    graph.add_node(
        "calculate_resources",
        calculate_resources,
    )

    graph.add_node(
        "record_event",
        record_event,
    )

    graph.add_edge(
        START,
        "validate_event",
    )

    graph.add_edge(
        "validate_event",
        "calculate_resources",
    )

    graph.add_edge(
        "calculate_resources",
        "record_event",
    )

    graph.add_edge(
        "record_event",
        END,
    )

    return graph.compile(
        checkpointer=checkpointer
    )
