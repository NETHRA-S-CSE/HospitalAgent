"""Append one validated patient flow analysis to existing additive channels."""

from collections.abc import Callable
from typing import Protocol

from agents.core.enums import AgentName
from agents.core.hospital_state import HospitalState
from agents.core.patient_flow_models import PatientFlowAgentInput, PatientFlowContext
from agents.core.patient_flow_agent_models import PatientFlowAgentResult
from agents.core.models import utc_now


class PatientFlowRunner(Protocol):
    def run(self, agent_input: PatientFlowAgentInput) -> PatientFlowAgentResult | dict:
        ...


def build_patient_flow_agent_node(
    agent: PatientFlowRunner, context: PatientFlowContext | dict | None = None
) -> Callable[[HospitalState], dict]:
    bound = PatientFlowContext.model_validate(context) if context is not None else None

    def patient_flow_agent_node(state: HospitalState) -> dict:
        if state.get("selected_agents") != [AgentName.PATIENT_FLOW.value]:
            raise ValueError("PatientFlow must be selected exclusively.")
        if AgentName.PATIENT_FLOW in state.get("completed_agents", []) or any(
            record.get("agent_name") == AgentName.PATIENT_FLOW for record in state.get("agent_results", [])
        ):
            raise ValueError("PatientFlow was already analyzed.")
        if not isinstance(state.get("event"), dict) or not state["event"].get("event_id"):
            raise ValueError("Missing patient flow event identity.")
        expected = PatientFlowAgentInput(event=state.get("event"), context=bound)
        raw = agent.run(expected.model_copy(deep=True))
        result = PatientFlowAgentResult.model_validate(raw)
        if result.event != expected.event or result.context != expected.context:
            raise ValueError("PatientFlow result differs from the workflow request.")
        # Archived records can be read, but cannot stand in for a fresh live observation.
        if result.observation:
            result.observation.require_fresh(utc_now())
        return {
            "completed_agents": [AgentName.PATIENT_FLOW.value],
            "agent_results": [result.model_dump(mode="json")],
            "findings": [result.finding.model_dump(mode="json")],
            "errors": [error.model_dump(mode="json") for error in result.errors],
            "traces": [trace.model_dump(mode="json") for trace in result.traces],
        }

    return patient_flow_agent_node
