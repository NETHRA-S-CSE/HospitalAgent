"""Offline aggregate flow scenarios with explicit synthetic limits and mock estimates."""

import argparse
import json
from datetime import timedelta

from agents.core.models import HospitalEvent
from agents.core.patient_flow_models import PatientFlowAgentInput
from agents.demo_orchestrator import build_scenario, summary
from agents.patient_flow_agent import PatientFlowAgent
from agents.tools.mock_patient_flow_provider import (
    DEMO_POLICY, MockPatientFlowProvider, MockWaitingTimeProvider,
)
from agents.tools.patient_flow_resource_adapter import PatientFlowResourceAdapter, WaitingTimeAdapter


SCENARIOS = (
    "normal", "empty_queue", "admission", "observed_wait", "estimated_wait", "er_congestion",
    "boundary", "zero_wait", "missing_estimate", "missing_policy", "missing_observation",
    "stale", "invalid", "cleared_delay", "missing_clearance", "transfer_delay", "estimate_failure",
    "groq_failure", "central", "emergency", "partial_congestion", "queue", "observation_only",
)


class ScenarioProvider(MockPatientFlowProvider):
    def __init__(self, scenario):
        self.scenario = scenario

    def observe(self, department_code):
        if self.scenario == "missing_observation":
            return None
        data = super().observe(department_code).model_dump()
        if self.scenario == "stale":
            for item in (data, data["capacity"], data["clearance"]):
                item["observed_at"] -= timedelta(minutes=6)
        elif self.scenario == "invalid":
            data["queue_count"] = -1
        elif self.scenario == "empty_queue":
            data.update(queue_count=0, waiting_for_admission=0)
        elif self.scenario == "admission":
            data.update(queue_count=10, waiting_for_admission=9)
        elif self.scenario == "queue":
            data.update(queue_count=11)
        elif self.scenario == "boundary":
            data.update(queue_count=10, waiting_for_admission=8, observed_average_wait_minutes=60)
        elif self.scenario == "observed_wait":
            data["observed_average_wait_minutes"] = 61
        elif self.scenario == "zero_wait":
            data["observed_average_wait_minutes"] = 0
        elif self.scenario == "cleared_delay":
            data["clearance"]["delayed_count"] = 2
        elif self.scenario == "missing_clearance":
            data["clearance"] = None
        elif self.scenario == "transfer_delay":
            data["transfer_delays"] = 2
        return data


class ScenarioWait(MockWaitingTimeProvider):
    def __init__(self, scenario):
        super().__init__({"zero_wait": 0, "boundary": 60, "estimated_wait": 75}.get(scenario, 30))
        self.scenario = scenario

    def estimate(self, request):
        if self.scenario == "estimate_failure":
            raise TimeoutError()
        if self.scenario in ("missing_estimate", "partial_congestion"):
            return None
        return super().estimate(request)


class UnavailableReasoning:
    def reason(self, payload):
        raise TimeoutError()


def demo_input(scenario="normal"):
    department = "ER" if scenario in ("er_congestion", "partial_congestion", "central") else "ICU"
    return PatientFlowAgentInput(
        event=HospitalEvent(event_type="patient_flow_alert", department_code=department,
                            description="Synthetic operational flow review."),
        context=dict(policy=None if scenario == "missing_policy" else DEMO_POLICY,
                     window_hours=None if scenario == "observation_only" else 6),
    )


def build_demo_flow_agent(scenario="normal"):
    return PatientFlowAgent(
        PatientFlowResourceAdapter(ScenarioProvider(scenario)),
        WaitingTimeAdapter(ScenarioWait(scenario)),
        UnavailableReasoning() if scenario == "groq_failure" else None,
    )


def run_scenario(scenario):
    request = demo_input(scenario)
    route = {}
    if scenario in ("central", "emergency"):
        app, _ = build_scenario("patient_flow_alert")
        if scenario == "emergency":
            _, emergency = build_scenario("emergency_additional")
            return summary(scenario, app.run(emergency))
        workflow = app.run(dict(event=request.event, patient_flow_context=request.context))
        route = summary(scenario, workflow)
        result = workflow.agent_results[0]
    else:
        result = build_demo_flow_agent(scenario).run(request)
    obs = result.observation
    return {
        **route, "scenario": scenario, "department_code": result.event.department_code,
        "policy": request.context.policy.version if request.context.policy else None,
        "observation_source": obs.data_source if obs else None,
        "queue": obs.queue_count if obs else None,
        "admission": obs.waiting_for_admission if obs else None,
        "observed_minutes": obs.observed_average_wait_minutes if obs else None,
        "transfer_delays": obs.transfer_delays if obs else None,
        "cleared_delays": obs.clearance.delayed_count if obs and obs.clearance else None,
        "capacity_scope": "independent_flow_scenario" if obs and obs.capacity else None,
        "observed_available_beds": obs.capacity.available_beds if obs and obs.capacity else None,
        "window_hours": request.window,
        "estimate_source": result.estimate.data_source if result.estimate else None,
        "estimated_minutes": result.estimate.estimated_average_wait_minutes if result.estimate else None,
        "outcome": result.outcome, **result.assessment.model_dump(),
        "recommendations": result.reasoning.recommendations, "reasoning_source": result.reasoning_source,
        "error_codes": [e.error_code for e in result.errors],
        "activities": [t.activity for t in result.traces],
        **{k: getattr(result, k) for k in (
            "synthetic_only", "executable", "execution_performed", "optimization_performed",
            "resource_change_requires_approval", "backend_revalidation_required",
        )},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=(*SCENARIOS, "all"), default="all")
    args = parser.parse_args()
    for name in SCENARIOS if args.scenario == "all" else [args.scenario]:
        print(json.dumps(run_scenario(name), allow_nan=False))


if __name__ == "__main__":
    main()
