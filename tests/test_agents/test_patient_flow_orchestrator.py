"""Flow-only routing and additive reducer safety."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import timedelta
from unittest.mock import Mock, patch

import pytest
from pydantic import ValidationError

from agents.core.enums import EventType
from agents.core.exceptions import ProviderUnavailableError, StaleResourceDataError
from agents.core.hospital_state import create_initial_state
from agents.core.orchestrator_models import OrchestratorResult
from agents.demo_orchestrator import build_scenario
from agents.demo_patient_flow_node import build_demo_flow_agent, demo_input, run_scenario
from agents.integration.patient_flow_node import build_patient_flow_agent_node
from agents.orchestrator import HospitalOrchestrator
from agents.core.models import utc_now


def app(agent=None):
    return HospitalOrchestrator(
        bed_agent=Mock(), staff_agent=Mock(), emergency_agent=Mock(), patient_flow_agent=agent,
    )


def workflow(scenario):
    model = demo_input(scenario)
    return dict(event=model.event, patient_flow_context=model.context)


def initial():
    state = create_initial_state(demo_input().event)
    state["selected_agents"] = ["patient_flow_agent"]
    return state


@pytest.mark.parametrize("scenario,expected", [
    ("normal", "no_action_needed"), ("groq_failure", "no_action_needed"),
    ("er_congestion", "further_planning_required"), ("transfer_delay", "further_planning_required"),
    ("partial_congestion", "insufficient_evidence"), ("missing_policy", "insufficient_evidence"),
    ("missing_observation", "insufficient_evidence"), ("missing_clearance", "insufficient_evidence"),
    ("estimate_failure", "insufficient_evidence"), ("invalid", "analysis_failed"),
])
def test_dispositions_and_isolation(scenario, expected):
    agent = build_demo_flow_agent(scenario)
    graph = app(agent)
    with patch.object(agent, "run", wraps=agent.run) as run:
        result = graph.run(workflow(scenario))
        run.assert_called_once()
    for other in (graph._bed, graph._staff, graph._emergency):
        other.run.assert_not_called()
    assert result.selected_agents == result.completed_agents == ["patient_flow_agent"]
    assert result.disposition == expected
    assert result.optional_reasoning_failed == (scenario == "groq_failure")
    assert result.shortages.model_dump() == dict(beds=None, staff=None, equipment=None)
    assert result.inventory_summary is None and not result.bed_snapshots
    assert not result.proposals and result.approval_status == "not_requested"
    assert not result.executable and not result.execution_performed and result.iteration_count == 0
    record, = result.agent_results
    assert result.findings == [record.finding] and result.errors == record.errors
    assert result.traces == record.traces
    assert OrchestratorResult.model_validate_json(result.model_dump_json()) == result


def test_missing_dependency_and_unsupported_event_safety(monkeypatch):
    import agents.core.orchestrator_models as models
    import agents.orchestrator as module

    with pytest.raises(ProviderUnavailableError):
        app().run(workflow("normal"))
    bad = demo_input().event.model_dump(mode="json")
    bad["event_type"] = "unrecognized"
    with pytest.raises(ValidationError):
        app().run({"event": bad})
    # Exercise the empty-route guard now that every current EventType is implemented.
    routes = {**models.ROUTES, EventType.BED_SHORTAGE: ()}
    monkeypatch.setattr(models, "ROUTES", routes)
    monkeypatch.setattr(module, "ROUTES", routes)
    graph, request = build_scenario("bed_shortage")
    result = graph.run(request)
    assert result.disposition == "unsupported_event" and result.status == "initialized"
    assert not result.completed_agents and not result.findings and not result.traces


@pytest.mark.parametrize("scenario", ["inventory_alert", "emergency_included", "bed_shortage",
                                      "staff_shortage", "resource_check"])
def test_irrelevant_context(scenario):
    graph, request = build_scenario(scenario)
    with pytest.raises(ValidationError):
        graph.run(request.model_copy(update={"patient_flow_context": demo_input().context}))


@pytest.mark.parametrize("case", ["wrong", "duplicate", "prior", "missing", "multiple"])
def test_pre_invocation_guard(case):
    state = initial()
    if case == "wrong":
        state["event"]["event_type"] = "equipment_alert"
    if case == "duplicate":
        state["completed_agents"].append("patient_flow_agent")
    if case == "prior":
        state["agent_results"].append({"agent_name": "patient_flow_agent"})
    if case == "missing":
        del state["event"]["event_id"]
    if case == "multiple":
        state["selected_agents"].append("bed_agent")
    runner = Mock()
    with pytest.raises(ValueError):
        build_patient_flow_agent_node(runner, demo_input().context)(state)
    runner.run.assert_not_called()


def test_reducer_isolation_and_expired_return():
    agent = build_demo_flow_agent("estimate_failure")
    state = initial()
    before = deepcopy(state)
    node = build_patient_flow_agent_node(agent, demo_input().context)
    update = node(state)
    assert state == before and set(update) == {"completed_agents", "agent_results", "findings", "errors", "traces"}
    record = deepcopy(update["agent_results"][0])
    for key in ("findings", "traces", "errors"):
        update[key][0].clear()
    assert update["agent_results"] == [record]
    with patch("agents.integration.patient_flow_node.utc_now", return_value=utc_now() + timedelta(minutes=6)):
        with pytest.raises(StaleResourceDataError):
            node(state)


@pytest.mark.parametrize("case", ["event", "context", "mutated"])
def test_runner_result_matches_bound_request(case):
    agent = build_demo_flow_agent()
    runner = Mock()

    def respond(request):
        if case == "event":
            request.event.event_id = "replacement"
        if case == "context":
            request = request.model_copy(update={"context": None})
        result = agent.run(request)
        if case == "mutated":
            object.__setattr__(result.observation, "queue_count", False)
        return result

    runner.run.side_effect = respond
    with pytest.raises(ValueError):
        build_patient_flow_agent_node(runner, demo_input().context)(initial())


def test_parallel_context_and_emergency_isolation():
    graph, request = build_scenario("patient_flow_alert")
    _, emergency = build_scenario("emergency_additional")
    with patch.object(graph._patient_flow, "run", wraps=graph._patient_flow.run) as flow:
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(graph.run, [request, emergency, workflow("er_congestion"), request]))
        assert flow.call_count == 3
    assert len({r.workflow_id for r in results}) == 4
    assert results[1].completed_agents == ["emergency_agent"]
    assert results[1].shortages.model_dump() == dict(beds=5, staff=6, equipment=2)
    assert results[2].agent_results[0].observation.waiting_for_admission == 12
    assert results[3].disposition == "no_action_needed"
    assert run_scenario("emergency")["completed_agents"] == ["emergency_agent"]


@pytest.mark.parametrize("boundary", ["join", "return"])
def test_expiry_after_flow_node_blocks_no_action(boundary):
    graph, request = build_scenario("patient_flow_alert")
    expired = utc_now() + timedelta(minutes=6)
    times = iter([expired] if boundary == "join" else [None, expired])
    with patch("agents.orchestrator.utc_now", create=True, side_effect=lambda: next(times) or utc_now()):
        with pytest.raises(StaleResourceDataError):
            graph.run(request)
