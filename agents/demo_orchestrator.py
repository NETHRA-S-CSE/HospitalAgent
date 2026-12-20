"""Run independent central orchestrator workflows using synthetic providers."""

import argparse
import json

from agents.core.enums import EventType, StaffShift
from agents.core.exceptions import ProviderUnavailableError
from agents.core.models import HospitalEvent
from agents.core.orchestrator_models import OrchestratorRequest, OrchestratorResult
from agents.demo_emergency_node import (
    ExtraCoverage, MissingBeds, UnavailableReasoning, build_demo_agent, build_demo_inputs,
)
from agents.demo_inventory_node import build_demo_inventory_agent
from agents.demo_staff_node import build_demo_bed_agent, build_demo_staff_agent
from agents.orchestrator import HospitalOrchestrator
from agents.patient_flow_agent import PatientFlowAgent
from agents.tools.mock_patient_flow_provider import (
    DEMO_POLICY, MockPatientFlowProvider, MockWaitingTimeProvider,
)
from agents.tools.patient_flow_resource_adapter import PatientFlowResourceAdapter, WaitingTimeAdapter
from agents.tools.mock_provider import MockResourceProvider


EVENTS = {
    "bed_shortage": EventType.BED_SHORTAGE,
    "staff_shortage": EventType.STAFF_SHORTAGE,
    "resource_check": EventType.RESOURCE_CHECK,
    "sufficient": EventType.RESOURCE_CHECK,
    "mixed": EventType.RESOURCE_CHECK,
    "provider_failure": EventType.RESOURCE_CHECK,
    "infeasible": EventType.STAFF_SHORTAGE,
    "groq_failure": EventType.BED_SHORTAGE,
    "inventory_alert": EventType.INVENTORY_ALERT,
    "patient_flow_alert": EventType.PATIENT_FLOW_ALERT,
}
EMERGENCIES = {
    "emergency_included": "included",
    "emergency_additional": "additional",
    "emergency_missing": "missing_evidence",
}
SCENARIOS = (*EVENTS, *EMERGENCIES)


class UnavailableBeds(MockResourceProvider):
    def list_beds(self, department_code):
        raise ProviderUnavailableError("Synthetic provider unavailable.")


def build_scenario(scenario: str) -> tuple[HospitalOrchestrator, OrchestratorRequest]:
    if scenario not in SCENARIOS:
        raise ValueError("Unknown orchestrator scenario.")
    bed = build_demo_bed_agent()
    staff = build_demo_staff_agent("infeasible" if scenario == "infeasible" else "feasible")
    emergency = build_demo_agent(EMERGENCIES.get(scenario, "additional"))

    if scenario in EMERGENCIES:
        state, context = build_demo_inputs(EMERGENCIES[scenario])
        request = OrchestratorRequest(
            event=state["event"], shift=StaffShift.DAY, emergency_context=context
        )
    else:
        event_type = EVENTS[scenario]
        request = OrchestratorRequest(
            event=HospitalEvent(
                event_type=event_type,
                department_code="MED" if scenario == "sufficient" else "ICU",
                description="Synthetic central workflow exercise.",
                forecast_hours=6,
            ),
            patient_flow_context=(
                {"policy": DEMO_POLICY, "window_hours": 6} if scenario == "patient_flow_alert" else None
            ),
            inventory_context={"forecast_days": 3} if scenario == "inventory_alert" else None,
            shift=StaffShift.DAY if event_type in (
                EventType.RESOURCE_CHECK, EventType.STAFF_SHORTAGE
            ) else None,
        )
        if scenario == "sufficient":
            staff.resources.provider = ExtraCoverage()
        elif scenario == "mixed":
            bed.resources.provider = MissingBeds()
        elif scenario == "provider_failure":
            bed.resources.provider = UnavailableBeds()
        elif scenario == "groq_failure":
            bed.reasoning_provider = UnavailableReasoning()

    return HospitalOrchestrator(
        bed_agent=bed, staff_agent=staff, emergency_agent=emergency,
        patient_flow_agent=PatientFlowAgent(
            PatientFlowResourceAdapter(MockPatientFlowProvider()), WaitingTimeAdapter(MockWaitingTimeProvider()),
        ) if scenario == "patient_flow_alert" else None,
        inventory_agent=build_demo_inventory_agent() if scenario == "inventory_alert" else None,
    ), request


def summary(scenario: str, result: OrchestratorResult) -> dict:
    return {
        "scenario": scenario,
        "workflow_id": result.workflow_id,
        "event_id": result.event.event_id,
        "event_type": result.event.event_type,
        "department_code": result.event.department_code,
        **({
            "forecast_days": result.inventory_context.forecast_days,
            "inventory_summary": result.inventory_summary.model_dump(mode="json"),
        } if result.inventory_summary else {"forecast_hours": result.event.forecast_hours}),
        "shift": result.shift,
        "selected_agents": result.selected_agents,
        "completed_agents": result.completed_agents,
        "disposition": result.disposition,
        "status": result.status,
        "shortages": result.shortages.model_dump(mode="json"),
        **({"patient_flow": result.agent_results[0].assessment.model_dump(mode="json")}
           if result.event.event_type == EventType.PATIENT_FLOW_ALERT else {}),
        "outcomes": {agent.agent_name: agent.outcome for agent in result.agent_results},
        "optional_reasoning_failed": result.optional_reasoning_failed,
        "findings": len(result.findings),
        "errors": len(result.errors),
        "traces": len(result.traces),
        "proposals": len(result.proposals),
        "approval_status": result.approval_status,
        "synthetic_only": result.synthetic_only,
        "executable": result.executable,
        "execution_performed": result.execution_performed,
        "resource_change_requires_approval": result.resource_change_requires_approval,
        "backend_revalidation_required": result.backend_revalidation_required,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=(*SCENARIOS, "all"), default="all")
    args = parser.parse_args()
    for scenario in SCENARIOS if args.scenario == "all" else [args.scenario]:
        orchestrator, request = build_scenario(scenario)
        print(json.dumps(summary(scenario, orchestrator.run(request)), allow_nan=False))


if __name__ == "__main__":
    main()
