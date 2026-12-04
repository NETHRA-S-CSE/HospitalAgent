"""Persistent human-in-the-loop approval demonstration."""

from uuid import uuid4

from typing_extensions import TypedDict

from pydantic import ValidationError

from langgraph.graph import StateGraph, START, END

from langgraph.types import interrupt

from agents.approval_schemas import (
    ApprovalProposal,
    ApprovalDecision,
)

from agents.workflow_demo import DemoHospitalInput


class ApprovalInput(TypedDict):

    department: str
    total_beds: int
    occupied_beds: int
    additional_admissions: int


class ApprovalState(TypedDict, total=False):

    department: str
    total_beds: int
    occupied_beds: int
    additional_admissions: int

    available_beds: int
    projected_shortage: int

    proposal: dict | None
    approval_decision: dict | None

    status: str
    error_code: str | None

    requires_approval: bool
    backend_revalidation_required: bool
    execution_performed: bool


def analyze_event(state: ApprovalState) -> dict:

    hospital_input = DemoHospitalInput.model_validate({
        "department": state["department"],
        "total_beds": state["total_beds"],
        "occupied_beds": state["occupied_beds"],
        "additional_admissions": (
            state["additional_admissions"]
        ),
    })

    available = (
        hospital_input.total_beds
        - hospital_input.occupied_beds
    )

    shortage = max(
        0,
        hospital_input.additional_admissions
        - available,
    )

    return {
        **hospital_input.model_dump(),
        "available_beds": available,
        "projected_shortage": shortage,
        "proposal": None,
        "approval_decision": None,
        "status": "analyzed",
        "error_code": None,
        "requires_approval": False,
        "backend_revalidation_required": False,
        "execution_performed": False,
    }


def route_after_analysis(state: ApprovalState) -> str:

    if state["projected_shortage"] > 0:

        return "create_proposal"

    return "no_action"


def create_proposal(state: ApprovalState) -> dict:

    proposal = ApprovalProposal(
        proposal_id=str(uuid4()),
        department=state["department"],
        projected_shortage=state["projected_shortage"],
        proposed_action="review_capacity_adjustment",
        rationale=(
            f"A synthetic shortage of "
            f"{state['projected_shortage']} bed(s) "
            f"is projected for "
            f"{state['department']}."
        ),
        constraints=[
            "Verify current resource availability.",
            "Verify staffing and equipment constraints.",
            "Obtain a feasible optimization plan.",
            "Require authenticated backend approval.",
            "Do not make clinical decisions.",
        ],
    )

    return {
        "proposal": proposal.model_dump(),
        "status": "awaiting_approval",
        "requires_approval": True,
        "execution_performed": False,
    }


def request_approval(state: ApprovalState) -> dict:

    proposal = state["proposal"]

    response = interrupt({
        "type": "hospital_resource_approval",
        "proposal": proposal,
        "message": (
            "Review this synthetic proposal "
            "and provide an approval decision."
        ),
    })

    try:

        decision = ApprovalDecision.model_validate(
            response
        )

    except ValidationError:

        return {
            "approval_decision": None,
            "error_code": "invalid_approval_decision",
        }

    if decision.proposal_id != proposal["proposal_id"]:

        return {
            "approval_decision": None,
            "error_code": "proposal_id_mismatch",
        }

    return {
        "approval_decision": decision.model_dump(),
        "error_code": None,
    }


def route_after_approval(state: ApprovalState) -> str:

    if state.get("error_code"):

        return "record_invalid_decision"

    if state["approval_decision"]["decision"] == "approve":

        return "record_approval"

    return "record_rejection"


def record_approval(state: ApprovalState) -> dict:

    return {
        "status": "approved_pending_backend_validation",
        "requires_approval": False,
        "backend_revalidation_required": True,
        "execution_performed": False,
    }


def record_rejection(state: ApprovalState) -> dict:

    return {
        "status": "rejected",
        "requires_approval": False,
        "backend_revalidation_required": False,
        "execution_performed": False,
    }


def record_invalid_decision(state: ApprovalState) -> dict:

    return {
        "status": "invalid_decision",
        "requires_approval": True,
        "backend_revalidation_required": False,
        "execution_performed": False,
    }


def no_action(state: ApprovalState) -> dict:

    return {
        "status": "no_action_required",
        "requires_approval": False,
        "backend_revalidation_required": False,
        "execution_performed": False,
    }


def build_approval_workflow(checkpointer):

    graph = StateGraph(
        ApprovalState,
        input_schema=ApprovalInput,
    )

    graph.add_node("analyze_event", analyze_event)

    graph.add_node("create_proposal", create_proposal)

    graph.add_node("request_approval", request_approval)

    graph.add_node("record_approval", record_approval)

    graph.add_node("record_rejection", record_rejection)

    graph.add_node(
        "record_invalid_decision",
        record_invalid_decision,
    )

    graph.add_node("no_action", no_action)

    graph.add_edge(START, "analyze_event")

    graph.add_conditional_edges(
        "analyze_event",
        route_after_analysis,
        {
            "create_proposal": "create_proposal",
            "no_action": "no_action",
        },
    )

    graph.add_edge(
        "create_proposal",
        "request_approval",
    )

    graph.add_conditional_edges(
        "request_approval",
        route_after_approval,
        {
            "record_approval": "record_approval",
            "record_rejection": "record_rejection",
            "record_invalid_decision": (
                "record_invalid_decision"
            ),
        },
    )

    graph.add_edge("record_approval", END)

    graph.add_edge("record_rejection", END)

    graph.add_edge("record_invalid_decision", END)

    graph.add_edge("no_action", END)

    return graph.compile(
        checkpointer=checkpointer
    )
