"""Append one Emergency Agent analysis to the shared hospital workflow.

EmergencyAgent already collects Bed and Staff evidence. A future orchestrator
must not schedule either child separately for the same emergency analysis
unless it implements explicit evidence reuse.
"""

from collections.abc import Callable
from typing import Protocol

from pydantic import BaseModel

from agents.core.emergency_agent_models import EmergencyAgentResult
from agents.core.emergency_models import EmergencyAgentInput, EmergencyContext
from agents.core.enums import AgentName, EventType, StaffShift
from agents.core.hospital_state import HospitalState
from agents.core.models import HospitalEvent
from agents.emergency_agent import EmergencyAgent


SAFETY_FLAGS = {
    "synthetic_only", "executable", "execution_performed", "optimization_performed",
    "resource_change_requires_approval", "backend_revalidation_required",
}


class EmergencyRunner(Protocol):
    def run(self, agent_input: EmergencyAgentInput) -> EmergencyAgentResult | dict:
        ...


def _validation_data(value):
    """Detach nested instances, including models inside ordinary dictionaries."""
    if isinstance(value, BaseModel):
        value = dict(value)
    if isinstance(value, dict):
        # Literal[True] and Literal[False] alone also accept integer 1 and 0.
        for name in SAFETY_FLAGS.intersection(value):
            if not isinstance(value[name], bool):
                raise ValueError("Safety flags must be booleans.")
        return {key: _validation_data(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_validation_data(item) for item in value]
    return value


def build_emergency_agent_node(
    agent: EmergencyRunner,
    shift: StaffShift | str,
    context: EmergencyContext | dict,
) -> Callable[[HospitalState], dict]:
    """Capture explicit validated requirements and shift for this graph."""
    validated_shift = StaffShift(shift)
    validated_context = EmergencyContext.model_validate(_validation_data(context))

    def emergency_agent_node(state: HospitalState) -> dict:
        if state.get("event") is None:
            raise ValueError("Emergency Agent node requires an event.")
        event = HospitalEvent.model_validate(_validation_data(state["event"]))
        if event.event_type != EventType.EMERGENCY_SURGE:
            raise ValueError("Emergency Agent requires an emergency surge event.")
        selected = state.get("selected_agents")
        if not isinstance(selected, list) or AgentName.EMERGENCY.value not in selected:
            raise ValueError("Emergency Agent was not selected.")

        event.department_code = event.department_code.strip().upper()
        expected = EmergencyAgentInput(
            event=event, shift=validated_shift, context=validated_context
        )
        raw = agent.run(expected.model_copy(deep=True))
        data = _validation_data(raw)
        if not isinstance(data, dict) or not SAFETY_FLAGS.issubset(data):
            raise ValueError("Emergency Agent result requires explicit safety flags.")
        result = EmergencyAgentResult.model_validate(data)
        if result.agent_input != expected:
            raise ValueError("Emergency Agent result does not match workflow input.")
        if result.reasoning_source == "groq" and (
            result.assessment is None or result.evidence is None
            or not EmergencyAgent.is_reasoning_eligible(result.evidence, result.assessment)
        ):
            raise ValueError("Ineligible external reasoning result.")

        # All six channels use operator.add. Contribute the bed observation
        # once, even for partial evidence, without registering a child run.
        bed = result.evidence.bed_result if result.evidence is not None else None
        snapshots = []
        if bed is not None and bed.snapshot is not None:
            snapshots.append(bed.snapshot.model_dump(mode="json"))
        return {
            "completed_agents": [AgentName.EMERGENCY.value],
            "agent_results": [result.model_dump(mode="json")],
            "bed_snapshots": snapshots,
            "findings": [result.finding.model_dump(mode="json")],
            "errors": [error.model_dump(mode="json") for error in result.errors],
            "traces": [trace.model_dump(mode="json") for trace in result.traces],
        }

    return emergency_agent_node
