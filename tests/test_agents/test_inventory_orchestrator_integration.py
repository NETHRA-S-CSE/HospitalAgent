"""Check both ends of the inventory node and the central reducer join."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import timedelta
from unittest.mock import Mock, patch

import pytest
from pydantic import ValidationError

from agents.core.exceptions import ProviderUnavailableError, StaleResourceDataError
from agents.core.hospital_state import create_initial_state
from agents.core.inventory_agent_models import InventoryAgentInput, InventoryAgentResult
from agents.core.models import utc_now
from agents.core.orchestrator_models import OrchestratorRequest, OrchestratorResult
from agents.demo_inventory_node import build_demo_inventory_agent
from agents.demo_orchestrator import build_scenario
from agents.integration.inventory_node import build_inventory_agent_node
from agents.orchestrator import HospitalOrchestrator


@pytest.fixture
def request_model():
    return build_scenario("inventory_alert")[1]


@pytest.fixture
def state(request_model):
    initial = create_initial_state(request_model.event)
    initial["selected_agents"] = ["inventory_agent"]
    return initial


def test_backward_compatible_constructor_but_inventory_requires_dependency(request_model):
    app = HospitalOrchestrator(bed_agent=Mock(), staff_agent=Mock(), emergency_agent=Mock())
    with pytest.raises(ProviderUnavailableError, match="not configured"):
        app.run(request_model)


@pytest.mark.parametrize("context", [None, {}, {"forecast_days": 24}, {"forecast_hours": 3}])
def test_inventory_context_required(request_model, context):
    with pytest.raises(ValidationError):
        OrchestratorRequest(event=request_model.event, inventory_context=context)
    with pytest.raises(ValidationError):
        InventoryAgentInput(event=request_model.event, context=context)


@pytest.mark.parametrize("scenario", [
    "emergency_included", "bed_shortage", "resource_check", "staff_shortage", "patient_flow_alert",
])
def test_irrelevant_inventory_context(scenario):
    app, request = build_scenario(scenario)
    with pytest.raises(ValidationError):
        app.run(request.model_copy(update={"inventory_context": {"forecast_days": 1}}))


@pytest.mark.parametrize("case", ["missing", "wrong", "multiple", "event", "completed", "prior_result"])
def test_selection_and_replay_guards_before_invocation(state, case):
    runner = Mock()
    if case == "event":
        state["event"]["event_type"] = "bed_shortage"
    elif case == "completed":
        state["completed_agents"].append("inventory_agent")
    elif case == "prior_result":
        state["agent_results"].append({"agent_name": "inventory_agent"})
    else:
        state["selected_agents"] = {
            "missing": [], "wrong": ["staff_agent"], "multiple": ["bed_agent", "inventory_agent"],
        }[case]
    with pytest.raises(ValueError):
        build_inventory_agent_node(runner, {"forecast_days": 1})(state)
    runner.run.assert_not_called()


def test_node_channels_independent_and_context_bound(state):
    agent = build_demo_inventory_agent("partial_forecast")
    context = {"forecast_days": 7}
    node = build_inventory_agent_node(agent, context)
    context["forecast_days"] = 3
    before = deepcopy(state)
    with patch.object(agent, "run", wraps=agent.run) as run:
        update = node(state)
        run.assert_called_once()
    assert state == before
    assert set(update) == {"completed_agents", "agent_results", "errors", "traces", "findings"}
    assert update["completed_agents"] == ["inventory_agent"]
    record, = update["agent_results"]
    assert record["context"]["forecast_days"] == 7
    assert record["finding"] == update["findings"][0]
    assert record["errors"] == update["errors"] and record["traces"] == update["traces"]
    for channel in ("findings", "errors", "traces"):
        update[channel][0].clear()
    assert InventoryAgentResult.model_validate(record).summary.current_alert_sku_count == 3


@pytest.mark.parametrize("case", ["event", "context", "safety", "nested", "missing", "references"])
def test_revalidate_runner_instances(state, case):
    runner = Mock()
    agent = build_demo_inventory_agent()

    def run(request):
        if case == "context":
            request = InventoryAgentInput(event=request.event, context={"forecast_days": 3})
        if case == "event":
            request.event.event_id = "replacement"
        result = agent.run(request)
        if case == "safety":
            return result.model_copy(update={"optimization_performed": 0})
        if case == "nested":
            object.__setattr__(result.snapshot.items[0], "quantity", False)
        if case == "missing":
            data = result.model_dump()
            del data["synthetic_only"]
            return data
        if case == "references":
            result.finding.evidence_refs.clear()
        return result

    runner.run.side_effect = run
    with pytest.raises(ValueError):
        build_inventory_agent_node(runner, {"forecast_days": 7})(state)
    runner.run.assert_called_once()
    assert state["event"]["event_id"] != "replacement"


def test_node_rejects_stale_but_previously_valid_no_action(state):
    request = InventoryAgentInput(event=state["event"], context={"forecast_days": 1})
    runner = Mock()
    runner.run.return_value = build_demo_inventory_agent("sufficient").run(request)
    assert runner.run.return_value.outcome == "no_shortage"
    with patch("agents.integration.inventory_node.utc_now", return_value=utc_now() + timedelta(days=1)):
        with pytest.raises(StaleResourceDataError):
            build_inventory_agent_node(runner, request.context)(state)


def make_app(agent):
    return HospitalOrchestrator(
        bed_agent=Mock(), staff_agent=Mock(), emergency_agent=Mock(), inventory_agent=agent,
    )


@pytest.mark.parametrize("scenario,disposition,current,affected", [
    ("baseline", "further_planning_required", 3, 3),
    ("sufficient", "no_action_needed", 0, 0),
    ("zero_stock", "further_planning_required", 1, 1),
    ("forecast_shortage", "further_planning_required", 0, 1),
    ("groq_failure", "further_planning_required", 3, 3),
    ("missing_forecast", "insufficient_evidence", 3, None),
    ("partial_forecast", "insufficient_evidence", 3, None),
    ("stale_inventory", "insufficient_evidence", None, None),
    ("empty_inventory", "insufficient_evidence", 0, None),
    ("missing_inventory", "analysis_failed", None, None),
])
def test_inventory_dispositions(request_model, scenario, disposition, current, affected):
    agent = build_demo_inventory_agent(scenario)
    app = make_app(agent)
    with patch.object(agent, "run", wraps=agent.run) as run:
        result = app.run(request_model)
        run.assert_called_once()
    assert result.selected_agents == result.completed_agents == ["inventory_agent"]
    assert result.disposition == disposition and result.optional_reasoning_failed == (scenario == "groq_failure")
    assert (result.status == "no_action_required") == (scenario == "sufficient")
    assert result.shortages.model_dump() == dict(beds=None, staff=None, equipment=None)
    assert result.inventory_summary.current_alert_sku_count == current
    assert result.inventory_summary.affected_sku_count == affected
    assert not result.inventory_summary.expiry_assessment_available
    record, = result.agent_results
    assert result.findings == [record.finding] and result.errors == record.errors
    assert result.traces == record.traces and not result.bed_snapshots
    assert not result.proposals and result.approval_status == "not_requested"
    assert not result.execution_performed and not result.executable
    assert OrchestratorResult.model_validate_json(result.model_dump_json()) == result


@pytest.mark.parametrize("case", [
    "duplicate", "context", "approval", "proposals", "status", "summary", "shortages",
    "event", "forecast", "traces", "reasoning",
])
def test_central_result_rejects_tampering(request_model, case):
    result = make_app(build_demo_inventory_agent()).run(request_model)
    data = result.model_dump(mode="json")
    run = data["agent_results"][0]
    if case == "duplicate":
        data["agent_results"].append(run)
    elif case == "context":
        data["inventory_context"]["forecast_days"] = 7
    elif case == "approval":
        data["approval_status"] = "approved"
    elif case == "proposals":
        data["proposals"].append({"order": 1})
    elif case == "status":
        data["status"] = "no_action_required"
    elif case == "summary":
        data["inventory_summary"]["affected_sku_count"] = 0
    elif case == "shortages":
        data["shortages"]["equipment"] = 3
    elif case == "event":
        run["event"]["event_id"] = "other"
    elif case == "forecast":
        run["forecasts"][0]["predicted_consumption"] += 1
    elif case == "traces":
        data["traces"].pop()
    elif case == "reasoning":
        run["reasoning_source"] = "groq"
        run["snapshot"]["data_source"] = "backend"
    with pytest.raises(ValidationError):
        OrchestratorResult.model_validate(data)


def test_central_inventory_concurrent_context_and_groq(request_model):
    agent = build_demo_inventory_agent()
    agent.reasoning_provider = Mock()
    agent.reasoning_provider.reason.side_effect = lambda data: {
        k: v for k, v in data.items() if k != "synthetic_only"
    }
    app = make_app(agent)
    requests = [OrchestratorRequest(
        event=request_model.event.model_copy(update={"event_id": str(i)}),
        inventory_context={"forecast_days": days},
    ) for i, days in enumerate((1, 3, 7, 1, 7, 3))]
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(app.run, requests))
    assert len({result.workflow_id for result in results}) == len(requests)
    for request, result in zip(requests, results, strict=True):
        run, = result.agent_results
        assert run.event == request.event and run.context == request.inventory_context
        assert run.reasoning_source == "groq"
