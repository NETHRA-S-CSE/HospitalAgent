"""Standalone equipment admission and shared reducer integrity."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import timedelta
from unittest.mock import Mock, patch

import pytest
from pydantic import ValidationError

from agents.core.exceptions import ProviderUnavailableError, StaleResourceDataError
from agents.core.hospital_state import create_initial_state
from agents.core.models import utc_now
from agents.core.orchestrator_models import OrchestratorResult
from agents.demo_equipment_node import build_demo_equipment_agent, demo_input, run_scenario
from agents.demo_orchestrator import build_scenario
from agents.integration.equipment_node import build_equipment_agent_node
from agents.orchestrator import HospitalOrchestrator


def app(agent=None):
    return HospitalOrchestrator(bed_agent=Mock(), staff_agent=Mock(), emergency_agent=Mock(),
                                equipment_agent=agent)


def workflow(scenario):
    request = demo_input(scenario)
    return dict(event=request.event, equipment_context=request.context)


def initial():
    state = create_initial_state(demo_input().event)
    state["selected_agents"] = ["equipment_agent"]
    return state


@pytest.mark.parametrize("scenario,disposition,count", [
    ("icu", "further_planning_required", 3), ("covered", "no_action_needed", 0),
    ("feasible", "further_planning_required", 1), ("infeasible", "optimization_infeasible", 1),
    ("optimization_failure", "analysis_failed", 1), ("missing_inventory", "analysis_failed", None),
    ("missing_requirements", "insufficient_evidence", None), ("stale", "insufficient_evidence", None),
    ("groq_failure", "further_planning_required", 3),
])
def test_equipment_aggregation(scenario, disposition, count):
    agent = build_demo_equipment_agent(scenario)
    graph = app(agent)
    with patch.object(agent, "run", wraps=agent.run) as run:
        result = graph.run(workflow(scenario))
        run.assert_called_once()
    assert result.disposition == disposition
    assert result.selected_agents == result.completed_agents == ["equipment_agent"]
    assert result.shortages.model_dump() == dict(beds=None, staff=None, equipment=count)
    assert result.optional_reasoning_failed == (scenario == "groq_failure")
    assert result.approval_status == "not_requested" and not result.proposals
    assert not result.execution_performed and not result.executable and not result.iteration_count
    record, = result.agent_results
    assert result.findings == [record.finding] and result.traces == record.traces
    assert result.errors == record.errors
    assert OrchestratorResult.model_validate_json(result.model_dump_json()) == result


def test_legacy_configuration_and_emergency_exclusive():
    with pytest.raises(ProviderUnavailableError, match="not configured"):
        app().run(workflow("icu"))
    base, request = build_scenario("emergency_additional")
    agent = Mock()
    equipment = base._emergency._equipment_resources
    graph = HospitalOrchestrator(bed_agent=base._bed, staff_agent=base._staff,
                                 emergency_agent=base._emergency, equipment_agent=agent)
    with patch.object(equipment, "get_equipment_snapshot", wraps=equipment.get_equipment_snapshot) as read:
        result = graph.run(request)
        read.assert_called_once()
    agent.run.assert_not_called()
    assert result.completed_agents == ["emergency_agent"]
    assert run_scenario("emergency")["completed_agents"] == ["emergency_agent"]


@pytest.mark.parametrize("case", ["wrong_route", "missing_id", "duplicate", "completed", "unselected"])
def test_node_admission(case):
    state = initial()
    if case == "wrong_route":
        state["event"]["event_type"] = "inventory_alert"
    if case == "missing_id":
        del state["event"]["event_id"]
    if case == "duplicate":
        state["agent_results"].append({"agent_name": "equipment_agent"})
    if case == "completed":
        state["completed_agents"].append("equipment_agent")
    if case == "unselected":
        state["selected_agents"] = []
    runner = Mock()
    with pytest.raises(ValueError):
        build_equipment_agent_node(runner, demo_input().context)(state)
    runner.run.assert_not_called()


@pytest.mark.parametrize("case", ["event", "department", "context", "tampered", "stale"])
def test_revalidate_runner(case):
    state = initial()
    runner = Mock()
    agent = build_demo_equipment_agent()

    def respond(request):
        if case == "event":
            request.event.event_id = "replaced"
        if case == "department":
            request.event.department_code = "MED"
        if case == "context":
            request.context.requirements[0].required_equipment += 1
        result = agent.run(request)
        if case == "tampered":
            result.observation.assets[0].status = "available"
        return result

    runner.run.side_effect = respond
    node = build_equipment_agent_node(runner, demo_input().context)
    with patch("agents.integration.equipment_node.utc_now", return_value=utc_now() + timedelta(days=1)):
        with pytest.raises(StaleResourceDataError if case == "stale" else ValueError):
            node(state)
    runner.run.assert_called_once()


def test_node_reducer_isolation():
    state = initial()
    before = deepcopy(state)
    update = build_equipment_agent_node(build_demo_equipment_agent(), None)(state)
    assert state == before
    assert set(update) == {"findings", "errors", "traces", "agent_results", "completed_agents"}
    record = deepcopy(update["agent_results"][0])
    for channel in ("findings", "errors", "traces"):
        update[channel][0].clear()
    assert update["agent_results"] == [record]


def test_parallel_workflow_and_validation():
    graph = app(build_demo_equipment_agent())
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(graph.run, [workflow("icu"), workflow("covered"), workflow("single")]))
    assert [r.shortages.equipment for r in results] == [3, 0, 1]
    assert len({r.workflow_id for r in results}) == 3
    data = results[0].model_dump(mode="json")
    data["equipment_context"]["requirements"][0]["required_equipment"] += 1
    with pytest.raises(ValidationError):
        OrchestratorResult.model_validate(data)
    other, request = build_scenario("bed_shortage")
    with pytest.raises(ValidationError):
        other.run(request.model_copy(update={"equipment_context": demo_input().context}))


def test_candidate_can_expire_before_local_snapshot():
    state = initial()
    data = demo_input("feasible").context.model_dump(mode="json")
    candidate = data["candidates"][0]
    candidate["observed_at"] = candidate["asset"]["updated_at"] = utc_now() - timedelta(minutes=4)
    node = build_equipment_agent_node(build_demo_equipment_agent("feasible"), data)
    with patch("agents.integration.equipment_node.utc_now", return_value=utc_now() + timedelta(minutes=2)):
        with pytest.raises(StaleResourceDataError, match="candidate"):
            node(state)
