"""Shared-state integration for the Bed Management Agent."""

from collections.abc import Callable

from agents.bed_agent import BedAgent
from agents.core.enums import AgentName
from agents.core.models import HospitalEvent
from agents.core.hospital_state import HospitalState
from agents.core.bed_agent_models import BedAgentResult


def build_bed_agent_node(
    agent: BedAgent,
) -> Callable[[HospitalState], dict]:
    """Create a LangGraph-compatible Bed Agent node."""

    def bed_node(state: HospitalState) -> dict:
        """Run the Bed Agent and return only new state updates."""

        if "event" not in state:
            raise ValueError(
                "HospitalState requires an event."
            )

        if AgentName.BED.value not in state.get(
            "selected_agents", []
        ):
            raise ValueError(
                "Bed Agent was not selected for this workflow."
            )

        event = HospitalEvent.model_validate(
            state["event"]
        )

        result = agent.run(event)

        result = BedAgentResult.model_validate(
            result.model_dump()
        )

        if result.event.event_id != event.event_id:
            raise ValueError(
                "Bed Agent event reference mismatch."
            )

        if result.event.department_code != (
            event.department_code.strip().upper()
        ):
            raise ValueError(
                "Bed Agent department mismatch."
            )

        if result.event.event_type != event.event_type:
            raise ValueError(
                "Bed Agent event type mismatch."
            )

        if result.event.forecast_hours != event.forecast_hours:
            raise ValueError(
                "Bed Agent forecast horizon mismatch."
            )

        snapshots = []

        if result.snapshot is not None:
            snapshots.append(
                result.snapshot.model_dump(mode="json")
            )

        return {
            "completed_agents": [
                AgentName.BED.value
            ],
            "agent_results": [
                result.model_dump(mode="json")
            ],
            "bed_snapshots": snapshots,
            "findings": [
                result.finding.model_dump(mode="json")
            ],
            "errors": [
                error.model_dump(mode="json")
                for error in result.errors
            ],
            "traces": [
                trace.model_dump(mode="json")
                for trace in result.traces
            ],
        }

    return bed_node
