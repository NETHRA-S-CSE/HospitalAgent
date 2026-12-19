"""Offline explicit-demand equipment scenarios. No real service calls."""

import argparse
import json
from datetime import timedelta

from agents.core.equipment_agent_models import EquipmentAgentInput
from agents.core.exceptions import ProviderUnavailableError
from agents.core.models import HospitalEvent, utc_now
from agents.demo_orchestrator import build_scenario, summary
from agents.equipment_agent import EquipmentAgent
from agents.orchestrator import HospitalOrchestrator
from agents.tools.equipment_optimization_adapter import (
    Allocation, EquipmentOptimizationAdapter, MockEquipmentOptimizationProvider,
)
from agents.tools.equipment_resource_adapter import EquipmentResourceAdapter
from agents.tools.mock_equipment_provider import MockEquipmentProvider


SCENARIOS = (
    "icu", "zero", "covered", "single", "multiple", "in_use", "maintenance_reserved",
    "empty_inventory", "missing_inventory", "missing_requirements", "stale", "invalid",
    "feasible", "infeasible", "optimization_failure", "groq_failure", "central", "emergency",
    "empty_requirements",
)
PLANNING = ("feasible", "infeasible", "optimization_failure")


class ScenarioResources(MockEquipmentProvider):
    def __init__(self, scenario):
        self.scenario = scenario

    def list_equipment(self, department_code):
        rows = super().list_equipment(department_code)
        if self.scenario == "missing_inventory":
            raise ProviderUnavailableError()
        if self.scenario == "empty_inventory":
            return []
        if self.scenario == "stale":
            rows[0]["updated_at"] -= timedelta(hours=1)
        if self.scenario == "invalid":
            rows.append(rows[0].copy())
        if self.scenario == "maintenance_reserved":
            for row in rows:
                row["status"] = "reserved" if row["category"] == "ventilator" else "maintenance"
        return rows


class FailedPlanning(MockEquipmentOptimizationProvider):
    def optimize_equipment(self, request):
        raise TimeoutError()


class FailedReasoning:
    def reason(self, payload):
        raise ProviderUnavailableError()


def build_demo_equipment_agent(scenario="icu"):
    optimizer = None
    if scenario in PLANNING:
        allocations = (Allocation(asset_tag="EQ-VENT-003", category="ventilator"),)
        provider = MockEquipmentOptimizationProvider(allocations if scenario == "feasible" else ())
        optimizer = EquipmentOptimizationAdapter(
            FailedPlanning() if scenario == "optimization_failure" else provider
        )
    return EquipmentAgent(
        EquipmentResourceAdapter(ScenarioResources(scenario)), optimizer,
        FailedReasoning() if scenario == "groq_failure" else None,
    )


def demo_input(scenario="icu"):
    demand = {"ventilator": 2, "patient_monitor": 2}
    if scenario == "zero":
        demand = {"ventilator": 0}
    elif scenario == "covered":
        demand = {"ventilator": 1}
    elif scenario in (*PLANNING, "single"):
        demand = {"ventilator": 2}
    elif scenario == "in_use":
        demand = {"patient_monitor": 1}
    elif scenario == "empty_requirements":
        demand = {}
    candidates = []
    if scenario in PLANNING:
        # Independent fixture offer. Eligibility is an explicit scenario input.
        asset = next(row for row in MockEquipmentProvider().list_equipment("ER")
                     if row["asset_tag"] == "EQ-VENT-003")
        candidates.append(dict(
            asset=asset, target_department="ICU", transfer_eligible=True,
            eligibility_ref="synthetic-offer", observed_at=utc_now(), data_source="synthetic_mock",
        ))
    return EquipmentAgentInput(
        event=HospitalEvent(event_type="equipment_alert", department_code="ICU",
                            description="Synthetic equipment review."),
        context=None if scenario == "missing_requirements" else dict(
            requirements_id="synthetic-requirements", candidates=candidates,
            requirements=[dict(category=k, required_equipment=v) for k, v in demand.items()],
        ),
    )


def run_scenario(scenario):
    agent = build_demo_equipment_agent(scenario)
    request = demo_input(scenario)
    route = {}
    if scenario in ("central", "emergency"):
        base, emergency = build_scenario("emergency_additional")
        app = HospitalOrchestrator(
            bed_agent=base._bed, staff_agent=base._staff, emergency_agent=base._emergency,
            equipment_agent=agent,
        )
        workflow = app.run(emergency if scenario == "emergency" else dict(
            event=request.event, equipment_context=request.context,
        ))
        route = summary(scenario, workflow)
        if scenario == "emergency":
            return route
        result = workflow.agent_results[0]
    else:
        result = agent.run(request)
    snapshot = result.observation.snapshot if result.observation else None
    return {
        **route, "scenario": scenario, "outcome": result.outcome,
        "source": snapshot.data_source if snapshot else None,
        "status_counts": [s.model_dump() for s in snapshot.category_summaries] if snapshot else None,
        "requirements": [r.model_dump() for r in result.context.requirements] if result.context else None,
        "assessment": [r.model_dump() for r in result.assessment.categories] if result.assessment else None,
        "shortage": result.reasoning.projected_equipment_shortage,
        "plan": result.optimization.status if result.optimization else None,
        "reasoning_source": result.reasoning_source, "finding": result.finding.summary,
        "error_codes": [e.error_code for e in result.errors],
        "activities": [t.activity for t in result.traces],
        **{key: getattr(result, key) for key in (
            "synthetic_only", "executable", "execution_performed", "optimization_performed",
            "resource_change_requires_approval", "backend_revalidation_required",
        )},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=(*SCENARIOS, "all"), default="all")
    args = parser.parse_args()
    for scenario in SCENARIOS if args.scenario == "all" else [args.scenario]:
        print(json.dumps(run_scenario(scenario), allow_nan=False))


if __name__ == "__main__":
    main()
