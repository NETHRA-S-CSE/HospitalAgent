"""Inventory arithmetic, graph isolation, partial evidence and result integrity."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import timedelta
from unittest.mock import Mock, patch

import pytest
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START
from pydantic import ValidationError

from agents.core.inventory_agent_models import InventoryAgentInput, InventoryAgentResult, STEPS
from agents.core.inventory_assessment import assess_current_stock, stock_condition
from agents.core.models import utc_now
from agents.demo_inventory_node import SCENARIOS, build_demo_inventory_agent, run_scenario
from agents.inventory_agent import RECURSION_LIMIT
from agents.tools.mock_inventory_provider import MockInventoryProvider


@pytest.fixture
def inputs():
    return {
        "event": dict(event_type="inventory_alert", department_code=" er ",
                      description="Synthetic check", forecast_hours=24),
        "context": {"forecast_days": 1},
    }


@pytest.mark.parametrize("qty,threshold,condition,alert,deficit", [
    (0, 0, "zero_stock", True, 0), (0, 7, "zero_stock", True, 7),
    (2, 0, "above_threshold", False, 0), (9, 10, "below_threshold", True, 1),
    (10, 10, "at_threshold", True, 0), (11, 10, "above_threshold", False, 0),
])
def test_inclusive_threshold(qty, threshold, condition, alert, deficit):
    snapshot = MockInventoryProvider().get_snapshot()
    item = snapshot.items[0].model_copy(update={"quantity": qty, "reorder_threshold": threshold})
    row, = assess_current_stock(snapshot.model_copy(update={"items": (item,)}))
    assert row.condition == condition and row.replenishment_alert is alert
    assert row.threshold_deficit == deficit and row.projected_shortage is None
    assert stock_condition(None) == "unknown"


def test_independent_units_and_reordered_forecasts(inputs):
    agent = build_demo_inventory_agent()
    original = agent.forecasting.provider.forecast
    agent.forecasting.provider.forecast = lambda *args: original(*args)[::-1]
    result = agent.run(inputs)
    assert result.event.department_code == "ER" and result.summary.scope == "hospital_wide"
    assert result.event.forecast_hours == 24 and result.context.forecast_days == 1
    assert result.summary.affected_sku_count == result.summary.current_alert_sku_count == 3
    assert result.summary.projected_shortage_sku_count == 0
    assert not result.summary.expiry_assessment_available
    assert all(row.expiry_status == "unknown" for row in result.assessments)
    assert {row.sku: (row.condition, row.threshold_deficit, row.unit, row.predicted_consumption)
            for row in result.assessments if row.replenishment_alert} == {
        "SUP-MSK-002": ("below_threshold", 10, "boxes", 5),
        "SUP-IVF-004": ("below_threshold", 12, "bags", 2),
        "SUP-OXY-006": ("at_threshold", 0, "units", 3),
    }
    assert "projected_shortage" not in result.summary.model_dump()
    assert result.finding.evidence_refs == [
        result.snapshot.snapshot_id, *(f.forecast_id for f in result.forecasts)
    ]


@pytest.mark.parametrize("scenario,alert,shortage,affected", [
    ("zero_stock", True, 5, 1), ("forecast_shortage", False, 25, 1),
    ("sufficient", False, 0, 0), ("low_without_shortage", True, 0, 1),
])
def test_independent_demand_and_threshold(inputs, scenario, alert, shortage, affected):
    result = build_demo_inventory_agent(scenario).run(inputs)
    row, = result.assessments
    assert row.replenishment_alert is alert and row.projected_shortage == shortage
    assert result.summary.affected_sku_count == affected
    assert result.summary.projected_shortage_sku_count == int(shortage > 0)
    assert result.outcome == ("review_required" if affected else "no_shortage")


@pytest.mark.parametrize("scenario,code,coverage", [
    ("missing_forecast", "missing_forecast", 0), ("partial_forecast", "missing_forecast", 2),
    ("wrong_unit", "invalid_forecast", 0),
])
def test_missing_forecast_keeps_stock(inputs, scenario, code, coverage):
    result = build_demo_inventory_agent(scenario).run(inputs)
    assert result.errors[0].error_code == code and result.outcome == "insufficient_data"
    assert result.reasoning.recommendation == "review_and_retrieve_evidence"
    assert result.summary.current_alert_sku_count == 3
    assert result.summary.affected_sku_count is result.summary.projected_shortage_sku_count is None
    assert len(result.forecasts) == result.summary.forecasted_sku_count == coverage
    assert all(r.projected_shortage is r.predicted_consumption is r.forecast_id is None
               for r in result.assessments[coverage:])


@pytest.mark.parametrize("scenario,count,outcome", [
    ("empty_inventory", 0, "insufficient_data"), ("missing_inventory", None, "failed"),
    ("stale_inventory", None, "insufficient_data"),
])
def test_skip_forecasting_when_unavailable(inputs, scenario, count, outcome):
    agent = build_demo_inventory_agent(scenario)
    agent.forecasting.forecast = Mock(side_effect=AssertionError)
    result = agent.run(inputs)
    assert result.summary.observed_sku_count == result.summary.current_alert_sku_count == count
    assert (result.snapshot is None) == (count is None)
    assert not result.forecasts and not result.assessments and result.outcome == outcome
    assert [t.activity for t in result.traces] == list(STEPS[:2] + STEPS[5:])
    agent.forecasting.forecast.assert_not_called()


@pytest.mark.parametrize("stage", ["resources", "forecasting", "reasoning"])
@pytest.mark.parametrize("exc", [TimeoutError, RuntimeError])
def test_failure_boundary(inputs, stage, exc):
    agent = build_demo_inventory_agent()
    agent.reasoning_provider = Mock()
    method = Mock(side_effect=exc("PRIVATE"))
    if stage == "resources":
        agent.resources.provider.get_snapshot = method
    elif stage == "forecasting":
        agent.forecasting.provider.forecast = method
    else:
        agent.reasoning_provider.reason = method
    if exc is RuntimeError:
        with pytest.raises(RuntimeError, match="PRIVATE"):
            agent.run(inputs)
    else:
        result = agent.run(inputs)
        assert "PRIVATE" not in result.model_dump_json()
        assert result.errors[0].error_code == {
            "resources": "provider_unavailable", "forecasting": "forecast_unavailable",
            "reasoning": "llm_failure",
        }[stage]
        if stage != "resources":
            assert result.summary.current_alert_sku_count == 3
    method.assert_called_once()


def test_graph_is_acyclic_and_bounded(inputs):
    agent = build_demo_inventory_agent()
    edges = {(edge.source, edge.target) for edge in agent.graph.get_graph().edges}
    assert edges == {
        (START, STEPS[0]), *zip(STEPS, STEPS[1:]), (STEPS[-1], END),
        ("retrieve_inventory", "generate_reasoning"),
    }
    assert len(STEPS) < RECURSION_LIMIT <= 16
    with pytest.raises(GraphRecursionError):
        agent.graph.invoke({"agent_input": InventoryAgentInput.model_validate(inputs)},
                           config={"recursion_limit": 2})


def test_input_isolation_and_concurrency(inputs):
    agent = build_demo_inventory_agent()
    before = deepcopy(inputs)
    model = InventoryAgentInput.model_validate(inputs)
    result = agent.run(inputs)
    assert inputs == before
    assert InventoryAgentResult.model_validate_json(result.model_dump_json()) == result
    assert [t.activity for t in result.traces] == list(STEPS)
    requests = [InventoryAgentInput.model_validate({
        "event": dict(inputs["event"], event_id=str(i)), "context": {"forecast_days": days},
    }) for i, days in enumerate([1, 3, 7] * 3)] + [model, model]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(agent.run, requests))
    assert len({r.run_id for r in results}) == len({r.snapshot.snapshot_id for r in results}) == 11
    for request, output in zip(requests, results, strict=True):
        assert request.event == output.event and request.context == output.context
        assert all(f.forecast_days == request.context.forecast_days for f in output.forecasts)
    results[0].event.department_code = "SURG"
    assert requests[0].event.department_code == "ER"


@pytest.mark.parametrize("key", [
    "synthetic_only", "executable", "execution_performed", "optimization_performed",
    "resource_change_requires_approval", "backend_revalidation_required",
])
def test_safety_flags_required_and_strict(inputs, key):
    result = build_demo_inventory_agent().run(inputs)
    for value in (not getattr(result, key), int(getattr(result, key))):
        with pytest.raises(ValidationError):
            InventoryAgentResult.model_validate(result.model_copy(update={key: value}))
    data = result.model_dump()
    del data[key]
    with pytest.raises(ValidationError):
        InventoryAgentResult.model_validate(data)


@pytest.mark.parametrize("case", [
    "sku", "unit", "deficit", "shortage", "quantity", "reference", "outcome", "scope",
    "event", "trace", "expiry", "summary", "assessment_time", "forecast_time", "missing_id",
])
def test_rederive_result(inputs, case):
    result = build_demo_inventory_agent().run(inputs)
    data = result.model_dump(mode="json")
    row = data["assessments"][0]
    if case == "sku":
        row["sku"] = "SUP-MSK-002"
    elif case == "unit":
        row["unit"] = "bags"
    elif case == "deficit":
        row["threshold_deficit"] = 1
    elif case == "shortage":
        row["projected_shortage"] = 1
    elif case == "quantity":
        row["quantity"] += 1
    elif case == "reference":
        data["finding"]["evidence_refs"].reverse()
    elif case == "outcome":
        data["outcome"] = "no_shortage"
    elif case == "scope":
        data["snapshot"]["scope"] = "ICU"
    elif case == "event":
        data["event"]["event_type"] = "resource_check"
    elif case == "trace":
        data["traces"][0]["agent_name"] = "staff_agent"
    elif case == "expiry":
        data["summary"]["expiry_assessment_available"] = True
    elif case == "summary":
        data["summary"]["affected_sku_count"] = 0
    elif case == "assessment_time":
        data["assessed_at"] = result.assessed_at + timedelta(hours=1)
    elif case == "forecast_time":
        data["forecasts"][0]["generated_at"] = result.assessed_at + timedelta(seconds=1)
    elif case == "missing_id":
        del data["event"]["event_id"]
    with pytest.raises(ValidationError):
        InventoryAgentResult.model_validate(data)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_inventory_demonstrations_are_read_only(scenario):
    output = run_scenario(scenario)
    assert output["approval_status"] == "not_requested" and output["proposals"] == 0
    assert output["execution_performed"] is output["executable"] is False
    assert output["optimization_performed"] is False


@pytest.mark.parametrize("stage", ["resources", "forecasting"])
def test_provider_side_validation_is_a_structured_failure(inputs, stage):
    agent = build_demo_inventory_agent()

    def malformed(*args):
        InventoryAgentInput.model_validate({"PRIVATE": 1})

    if stage == "resources":
        agent.resources.provider.get_snapshot = malformed
    else:
        agent.forecasting.provider.forecast = malformed
    result = agent.run(inputs)
    assert "PRIVATE" not in result.model_dump_json()
    if stage == "forecasting":
        assert result.summary.current_alert_sku_count == 3
        assert result.errors[0].error_code == "invalid_forecast"
    else:
        assert result.snapshot is None and result.errors[0].error_code == "invalid_resource_data"


def test_future_timeline_rejected(inputs):
    result = build_demo_inventory_agent().run(inputs)
    with patch("agents.core.inventory_agent_models.utc_now", return_value=result.event.created_at):
        with pytest.raises(ValidationError):
            InventoryAgentResult.model_validate(result)


def test_expiring_forecast_keeps_original_observation(inputs):
    agent = build_demo_inventory_agent()
    # Supply real observation time after retrieval, then simulate delayed projection.
    times = (utc_now() + timedelta(minutes=offset) for offset in (0, 6))
    with patch("agents.inventory_agent.utc_now", side_effect=times):
        result = agent.run(inputs)
    assert result.errors[0].error_code == "invalid_forecast"
    assert result.summary.current_alert_sku_count == 3 and not result.forecasts


def test_future_event_rejected_before_agent_run(inputs):
    inputs["event"]["created_at"] = utc_now() + timedelta(minutes=2)
    with pytest.raises(ValidationError):
        InventoryAgentInput.model_validate(inputs)


def test_absent_demand_with_healthy_stock_is_incomplete(inputs):
    agent = build_demo_inventory_agent("sufficient")
    agent.forecasting.provider.forecast = Mock(return_value=None)
    result = agent.run(inputs)
    assert result.summary.current_alert_sku_count == 0
    assert result.summary.projected_shortage_sku_count is None
    assert result.reasoning.recommendation == "retrieve_missing_evidence"
    assert result.outcome == "insufficient_data" and result.errors[0].error_code == "forecast_unavailable"
