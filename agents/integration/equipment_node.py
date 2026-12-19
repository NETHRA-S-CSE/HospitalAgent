"""Append one validated equipment analysis to existing additive channels."""

from collections.abc import Callable
from typing import Protocol

from agents.core.enums import AgentName
from agents.core.exceptions import StaleResourceDataError
from agents.core.hospital_state import HospitalState
from agents.core.equipment_agent_models import EquipmentAgentInput, EquipmentContext, WINDOW
from agents.core.equipment_result import EquipmentAgentResult
from agents.core.models import utc_now


class EquipmentRunner(Protocol):
    def run(self, agent_input: EquipmentAgentInput) -> EquipmentAgentResult | dict:
        ...


def build_equipment_agent_node(
    agent: EquipmentRunner, context: EquipmentContext | dict | None = None
) -> Callable[[HospitalState], dict]:
    bound = EquipmentContext.model_validate(context) if context is not None else None

    def equipment_agent_node(state: HospitalState) -> dict:
        if state.get("selected_agents") != [AgentName.EQUIPMENT.value]:
            raise ValueError("Equipment must be selected exclusively.")
        if AgentName.EQUIPMENT in state.get("completed_agents", []) or any(
            record.get("agent_name") == AgentName.EQUIPMENT for record in state.get("agent_results", [])
        ):
            raise ValueError("Equipment was already analyzed.")
        if not isinstance(state.get("event"), dict) or not state["event"].get("event_id"):
            raise ValueError("Missing equipment event identity.")
        expected = EquipmentAgentInput(event=state.get("event"), context=bound)
        raw = agent.run(expected.model_copy(deep=True))
        result = EquipmentAgentResult.model_validate(raw)
        if result.event != expected.event or result.context != expected.context:
            raise ValueError("Equipment result differs from the workflow request.")
        # Archived records can be read, but cannot stand in for a fresh live observation.
        now = utc_now()
        if result.optimization and any(
            now - c.observed_at > WINDOW for c in result.planning_request.candidates
        ):
            raise StaleResourceDataError("Equipment candidate evidence expired.")
        if result.observation is not None and not result.observation.fresh(now):
            raise StaleResourceDataError("Equipment result is no longer current.")
        return {
            "completed_agents": [AgentName.EQUIPMENT.value],
            "agent_results": [result.model_dump(mode="json")],
            "findings": [result.finding.model_dump(mode="json")],
            "errors": [error.model_dump(mode="json") for error in result.errors],
            "traces": [trace.model_dump(mode="json") for trace in result.traces],
        }

    return equipment_agent_node
