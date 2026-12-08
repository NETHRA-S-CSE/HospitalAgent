"""Staff Agent integration with shared HospitalState."""

from collections.abc import Callable

from agents.core.enums import (
    AgentName,
    StaffShift,
)

from agents.core.models import HospitalEvent

from agents.core.hospital_state import HospitalState

from agents.core.staff_agent_models import (
    StaffAgentInput,
    StaffAgentResult,
)

from agents.staff_agent import StaffAgent

from agents.tools.staff_resource_adapter import (
    StaffResourceAdapter,
)


def build_staff_agent_node(
    agent: StaffAgent,
    shift: StaffShift | str,
) -> Callable[[HospitalState], dict]:
    """Create a Staff Agent node with an explicit shift."""

    validated_shift = StaffShift(shift)

    def staff_agent_node(
        state: HospitalState,
    ) -> dict:
        """Execute staff analysis and return partial state updates."""

        # 1. Validate required workflow context.

        if state.get("event") is None:

            raise ValueError(
                "Staff Agent node requires an event."
            )

        event = HospitalEvent.model_validate(
            state["event"]
        )

        # 2. Verify that the orchestrator selected this agent.

        if AgentName.STAFF.value not in (
            state.get("selected_agents") or []
        ):

            raise ValueError(
                "Staff Agent was not selected."
            )

        # 3. Construct the agent-specific input.

        agent_input = StaffAgentInput(
            event=event,
            shift=validated_shift,
        )

        # 4. Execute the existing Staff Agent workflow.

        raw_result = agent.run(agent_input)

        # 5. Revalidate the complete returned result.

        result_data = (
            raw_result.model_dump()
            if isinstance(
                raw_result,
                StaffAgentResult,
            )
            else raw_result
        )

        result = StaffAgentResult.model_validate(
            result_data
        )

        # 6. Verify that the result belongs to this event.

        expected_department = (
            StaffResourceAdapter.normalize_department(
                event.department_code
            )
        )

        if result.event.event_id != event.event_id:

            raise ValueError(
                "Staff Agent result event reference mismatch."
            )

        if (
            result.event.department_code
            != expected_department
        ):

            raise ValueError(
                "Staff Agent result department mismatch."
            )

        if result.event.event_type != event.event_type:

            raise ValueError(
                "Staff Agent result event type mismatch."
            )

        if (
            result.event.forecast_hours
            != event.forecast_hours
        ):

            raise ValueError(
                "Staff Agent result forecast horizon mismatch."
            )

        if result.shift != validated_shift:

            raise ValueError(
                "Staff Agent result shift mismatch."
            )

        # 7. Return only this agent's contribution.
        #
        # Shared reducers will append these records.
        # Global workflow status and approval state
        # remain under orchestrator control.

        return {
            "completed_agents": [
                AgentName.STAFF.value
            ],

            "agent_results": [
                result.model_dump(mode="json")
            ],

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

    return staff_agent_node
