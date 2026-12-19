"""Append one validated inventory analysis to existing additive channels."""

from collections.abc import Callable
from typing import Protocol

from agents.core.enums import AgentName
from agents.core.exceptions import StaleResourceDataError
from agents.core.hospital_state import HospitalState
from agents.core.inventory_agent_models import InventoryAgentInput, InventoryAgentResult
from agents.core.inventory_models import InventoryContext
from agents.core.models import utc_now


class InventoryRunner(Protocol):
    def run(self, agent_input: InventoryAgentInput) -> InventoryAgentResult | dict:
        ...


def build_inventory_agent_node(
    agent: InventoryRunner, context: InventoryContext | dict
) -> Callable[[HospitalState], dict]:
    bound = InventoryContext.model_validate(context)

    def inventory_agent_node(state: HospitalState) -> dict:
        if state.get("selected_agents") != [AgentName.INVENTORY.value]:
            raise ValueError("Inventory must be selected exclusively.")
        if AgentName.INVENTORY in state.get("completed_agents", []) or any(
            record.get("agent_name") == AgentName.INVENTORY for record in state.get("agent_results", [])
        ):
            raise ValueError("Inventory was already analyzed.")
        expected = InventoryAgentInput(event=state.get("event"), context=bound)
        raw = agent.run(expected.model_copy(deep=True))
        result = InventoryAgentResult.model_validate(raw)
        if result.event != expected.event or result.context != expected.context:
            raise ValueError("Inventory result differs from the workflow request.")
        # Archived records can be read, but cannot stand in for a fresh live observation.
        if result.snapshot is not None and not result.snapshot.fresh_at(utc_now()):
            raise StaleResourceDataError("Inventory result is no longer current.")
        return {
            "completed_agents": [AgentName.INVENTORY.value],
            "agent_results": [result.model_dump(mode="json")],
            "findings": [result.finding.model_dump(mode="json")],
            "errors": [error.model_dump(mode="json") for error in result.errors],
            "traces": [trace.model_dump(mode="json") for trace in result.traces],
        }

    return inventory_agent_node
