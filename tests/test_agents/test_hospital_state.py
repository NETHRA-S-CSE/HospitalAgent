import pytest

from langgraph.graph import StateGraph, START, END

from pydantic import ValidationError

from agents.core.enums import (
    ApprovalStatus,
    EventType,
    WorkflowStatus,
)

from agents.core.hospital_state import (
    HospitalState,
    create_initial_state,
)

from agents.core.models import HospitalEvent


def make_event():
    return HospitalEvent(
        event_type=EventType.BED_SHORTAGE,
        department_code="ICU",
        description="Synthetic capacity alert",
        forecast_hours=6,
    )


def test_initial_state_created():
    state = create_initial_state(make_event())

    assert state["workflow_id"]
    assert state["status"] == WorkflowStatus.INITIALIZED.value


def test_event_serialized_correctly():
    event = make_event()
    state = create_initial_state(event)

    assert state["event"]["event_id"] == event.event_id
    assert state["event"]["department_code"] == "ICU"
    assert state["event"]["event_type"] == "bed_shortage"


def test_initial_approval_status():
    state = create_initial_state(make_event())

    assert state["approval_status"] == (
        ApprovalStatus.NOT_REQUESTED.value
    )


def test_initial_collections_empty():
    state = create_initial_state(make_event())

    for field in (
        "selected_agents",
        "completed_agents",
        "bed_snapshots",
        "findings",
        "proposals",
        "errors",
        "traces",
    ):
        assert state[field] == []


def test_initial_iteration_count():
    state = create_initial_state(make_event())

    assert state["iteration_count"] == 0


def test_workflow_ids_unique():
    first = create_initial_state(make_event())
    second = create_initial_state(make_event())

    assert first["workflow_id"] != second["workflow_id"]


def test_workflow_collections_independent():
    first = create_initial_state(make_event())
    second = create_initial_state(make_event())

    first["completed_agents"].append("bed_agent")

    assert second["completed_agents"] == []


def test_dictionary_input_accepted():
    state = create_initial_state({
        "event_type": "resource_check",
        "department_code": "ER",
        "description": "Synthetic resource check",
    })

    assert state["event"]["department_code"] == "ER"


def test_invalid_event_rejected():
    with pytest.raises(ValidationError):
        create_initial_state({
            "event_type": "invalid_event",
            "department_code": "ICU",
            "description": "Invalid event",
        })


def test_internal_state_injection_rejected():
    with pytest.raises(ValidationError):
        create_initial_state({
            "event_type": "resource_check",
            "department_code": "ICU",
            "description": "Synthetic check",
            "approval_status": "approved",
        })


def test_langgraph_reducer_accumulates_results():
    def bed_node(state):
        return {
            "completed_agents": ["bed_agent"],
            "findings": [
                {"agent_name": "bed_agent"}
            ],
        }

    def staff_node(state):
        return {
            "completed_agents": ["staff_agent"],
            "findings": [
                {"agent_name": "staff_agent"}
            ],
        }

    builder = StateGraph(HospitalState)

    builder.add_node("bed", bed_node)
    builder.add_node("staff", staff_node)

    builder.add_edge(START, "bed")
    builder.add_edge(START, "staff")

    builder.add_edge("bed", END)
    builder.add_edge("staff", END)

    graph = builder.compile()

    result = graph.invoke(
        create_initial_state(make_event())
    )

    assert set(result["completed_agents"]) == {
        "bed_agent",
        "staff_agent",
    }

    assert len(result["findings"]) == 2
