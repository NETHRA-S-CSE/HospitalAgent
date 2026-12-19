"""Offline, synthetic Emergency Agent integration scenarios."""

import argparse
import json

from langgraph.graph import END, START, StateGraph

from agents.core.emergency_models import EmergencyContext
from agents.core.emergency_requirement_models import EmergencyResourceRequirements
from agents.core.enums import AgentName, StaffShift
from agents.core.exceptions import ProviderUnavailableError
from agents.core.hospital_state import HospitalState, create_initial_state
from agents.core.models import HospitalEvent
from agents.demo_staff_node import build_demo_bed_agent, build_demo_staff_agent
from agents.emergency_agent import EmergencyAgent
from agents.integration.emergency_node import build_emergency_agent_node
from agents.tools.equipment_resource_adapter import EquipmentResourceAdapter
from agents.tools.mock_equipment_provider import MockEquipmentProvider
from agents.tools.mock_provider import MockResourceProvider
from agents.tools.mock_staff_provider import MockStaffProvider

SCENARIOS = (
    "included", "additional", "no_shortage", "missing_evidence",
    "unknown_scope", "provider_failure", "groq_failure",
)


class MissingBeds(MockResourceProvider):
    def list_beds(self, department_code):
        return []


class UnavailableEquipment(MockEquipmentProvider):
    def list_equipment(self, department_code):
        raise ProviderUnavailableError("Synthetic equipment outage.")


class UnavailableReasoning:
    def reason(self, evidence):
        raise ProviderUnavailableError("Synthetic reasoning outage.")


class ExtraCoverage(MockStaffProvider):
    """Place all three synthetic MED roles on the day shift."""

    def list_staff(self, department_code, shift):
        return [
            dict(record, shift=shift)
            for original in StaffShift
            for record in super(ExtraCoverage, self).list_staff(department_code, original)
        ]


def build_demo_agent(scenario: str) -> EmergencyAgent:
    bed = build_demo_bed_agent()
    staff = build_demo_staff_agent()
    if scenario == "missing_evidence":
        bed.resources.provider = MissingBeds()
    if scenario == "no_shortage":
        staff.resources.provider = ExtraCoverage()
    equipment = (
        UnavailableEquipment() if scenario == "provider_failure" else MockEquipmentProvider()
    )
    return EmergencyAgent(
        bed_agent=bed,
        staff_agent=staff,
        equipment_resources=EquipmentResourceAdapter(equipment),
        reasoning_provider=UnavailableReasoning() if scenario == "groq_failure" else None,
    )


def build_demo_inputs(scenario: str) -> tuple[HospitalState, EmergencyContext]:
    if scenario not in SCENARIOS:
        raise ValueError("Unknown emergency demo scenario.")
    covered = scenario == "no_shortage"
    state = create_initial_state(HospitalEvent(
        event_type="emergency_surge",
        department_code="MED" if covered else "ICU",
        forecast_hours=6,
        description="Synthetic emergency surge exercise.",
    ))
    state["selected_agents"] = [AgentName.EMERGENCY.value]
    scope = {
        "included": "included_in_forecast",
        "no_shortage": "included_in_forecast",
        "unknown_scope": "unknown",
    }.get(scenario, "additional_to_forecast")
    context = EmergencyContext(
        expected_arrivals=1 if covered else 4,
        demand_scope=scope,
        resource_requirements=EmergencyResourceRequirements(
            source_reference="SYNTHETIC-SURGE",
            required_beds=1 if covered else 3,
            staff_requirements=[
                {"role": "doctor", "required_staff": 1},
                {"role": "nurse", "required_staff": 1 if covered else 2},
            ],
            equipment_requirements=(
                [{"category": "infusion_pump", "required_equipment": 1}]
                if covered else [
                    {"category": "ventilator", "required_equipment": 1},
                    {"category": "patient_monitor", "required_equipment": 2},
                ]
            ),
        ),
    )
    return state, context


def build_demo_graph(agent: EmergencyAgent, context: EmergencyContext):
    builder = StateGraph(HospitalState)
    name = AgentName.EMERGENCY.value
    builder.add_node(name, build_emergency_agent_node(agent, StaffShift.DAY, context))
    builder.add_edge(START, name)
    builder.add_edge(name, END)
    return builder.compile()


def run_scenario(scenario: str) -> HospitalState:
    state, context = build_demo_inputs(scenario)
    return build_demo_graph(build_demo_agent(scenario), context).invoke(state)


def summary(state: HospitalState) -> dict:
    result = state["agent_results"][-1]
    event = state["event"]
    return {
        "workflow_id": state["workflow_id"],
        "event_id": event["event_id"],
        "forecast_hours": event["forecast_hours"],
        "demand_scope": result["agent_input"]["context"]["demand_scope"],
        "selected_agents": state["selected_agents"],
        "completed_agents": state["completed_agents"],
        **{k: v for k, v in result["reasoning"].items() if k != "evidence_refs"},
        "reasoning_source": result["reasoning_source"],
        **{key: len(state[key]) for key in ("findings", "errors", "traces", "proposals")},
        "status": state["status"],
        "approval_status": state["approval_status"],
        **{key: result[key] for key in (
            "synthetic_only", "executable", "execution_performed",
            "optimization_performed", "resource_change_requires_approval",
            "backend_revalidation_required",
        )},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=(*SCENARIOS, "all"), default="all")
    args = parser.parse_args()
    scenarios = SCENARIOS if args.scenario == "all" else [args.scenario]
    for scenario in scenarios:
        print(json.dumps({"scenario": scenario, **summary(run_scenario(scenario))}))


if __name__ == "__main__":
    main()
