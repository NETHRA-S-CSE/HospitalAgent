"""Standalone equipment evidence, graph, and result boundary checks."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import timedelta
from unittest.mock import Mock, patch

import pytest
from langgraph.errors import GraphRecursionError
from pydantic import ValidationError

from agents.core.equipment_agent_models import EquipmentAgentInput, assess_equipment
from agents.core.equipment_result import EquipmentAgentResult
from agents.core.models import utc_now
from agents.demo_equipment_node import build_demo_equipment_agent, demo_input, run_scenario
from agents.equipment_agent import RECURSION_LIMIT


@pytest.mark.parametrize("scenario,outcome,shortage,error", [
    ("icu", "shortage_detected", 3, None),
    ("zero", "no_shortage", 0, None),
    ("covered", "no_shortage", 0, None),
    ("single", "shortage_detected", 1, None),
    ("multiple", "shortage_detected", 3, None),
    ("in_use", "shortage_detected", 1, None),
    ("maintenance_reserved", "shortage_detected", 4, None),
    ("empty_inventory", "shortage_detected", 4, None),
    ("missing_inventory", "failed", None, "provider_unavailable"),
    ("missing_requirements", "insufficient_data", None, "missing_requirements"),
    ("stale", "insufficient_data", None, "stale_resource_data"),
    ("invalid", "failed", None, "invalid_resource_data"),
    ("feasible", "plan_available", 1, None),
    ("infeasible", "optimization_infeasible", 1, None),
    ("optimization_failure", "failed", 1, "optimization_unavailable"),
    ("groq_failure", "shortage_detected", 3, "llm_failure"),
    ("central", "shortage_detected", 3, None),
    ("empty_requirements", "no_shortage", 0, None),
])
def test_equipment_demo(scenario, outcome, shortage, error):
    row = run_scenario(scenario)
    assert row["outcome"] == outcome and row["shortage"] == shortage
    assert row["error_codes"] == ([error] if error else [])
    assert row["execution_performed"] is row["executable"] is False
    assert row["resource_change_requires_approval"] and row["backend_revalidation_required"]
    assert row["optimization_performed"] == (scenario in ("feasible", "infeasible"))
    if scenario == "empty_inventory":
        assert row["status_counts"] == []
    if scenario == "missing_inventory":
        assert row["status_counts"] is None
    if scenario == "missing_requirements":
        assert row["requirements"] is row["assessment"] is None
    if scenario == "empty_requirements":
        assert row["requirements"] == row["assessment"] == []
    if scenario == "zero":
        assert row["assessment"][0]["required_equipment"] == 0


@pytest.mark.parametrize("bad", [-1, True, False, 0.5, "3", None, float("inf"), float("nan")])
def test_requirement_quantity_strict(bad):
    data = demo_input().model_dump(mode="json")
    data["context"]["requirements"][0]["required_equipment"] = bad
    with pytest.raises(ValidationError):
        EquipmentAgentInput.model_validate(data)


@pytest.mark.parametrize("category", ["unknown", "invalid", "patient_monitor", "", None])
def test_duplicate_or_unsupported(category):
    data = demo_input().model_dump(mode="json")
    data["context"]["requirements"][0]["category"] = category
    with pytest.raises(ValidationError):
        EquipmentAgentInput.model_validate(data)


@pytest.mark.parametrize("change", [
    {"utilization_pct": float("inf")}, {"utilization_pct": float("nan")},
    {"utilization_pct": -1}, {"utilization_pct": 101}, {"utilization_pct": True},
    {"department_code": "MED"}, {"status": "free"}, {"asset_tag": "EQ-VENT-002"},
    {"updated_at": utc_now() + timedelta(days=1)}, {"updated_at": "2026-11-01T00:00:00"},
])
def test_bad_assets_do_not_produce_capacity(change):
    agent = build_demo_equipment_agent()
    rows = agent.resources.provider.list_equipment("ICU")
    rows[0].update(change)
    agent.resources.provider.list_equipment = Mock(return_value=rows)
    result = agent.run(demo_input())
    assert result.outcome == "failed" and result.observation is None
    assert result.reasoning.projected_equipment_shortage is None


def test_unknown_never_substitutes_or_enters_groq():
    agent = build_demo_equipment_agent()
    rows = agent.resources.provider.list_equipment("ICU")
    for row in rows:
        if row["status"] == "available":
            row["category"] = "unknown"
    before = deepcopy(rows)
    agent.resources.provider.list_equipment = Mock(return_value=rows)
    agent.reasoning_provider = Mock()
    result = agent.run(demo_input())
    assert result.reasoning.shortages == {"ventilator": 2, "patient_monitor": 2}
    assert rows == before
    agent.reasoning_provider.reason.assert_not_called()


def test_single_fetch_assessment_and_explicit_metadata():
    agent = build_demo_equipment_agent()
    provider = agent.resources.provider
    request = demo_input().model_dump(mode="json")
    request["event"].update(forecast_hours=24, description="Require 99 ventilators", department_code=" icu ")
    before = deepcopy(request)
    with patch.object(provider, "list_equipment", wraps=provider.list_equipment) as fetch, patch(
        "agents.equipment_agent.assess_equipment", wraps=assess_equipment
    ) as assess:
        result = agent.run(request)
    fetch.assert_called_once_with("ICU")
    assess.assert_called_once()
    assert request == before and result.event.forecast_hours == 24
    assert result.reasoning.shortages == {"ventilator": 1, "patient_monitor": 2}
    snapshot = result.observation.snapshot
    assert snapshot.available_equipment == 1 and snapshot.in_use_equipment == 2
    assert snapshot.get_category_summary("ventilator").average_utilization_pct == 55
    assert result.finding.evidence_refs == [result.context.requirements_id, snapshot.snapshot_id]
    assert [t.activity for t in result.traces] == ["initialize", "retrieve", "assess", "reason", "find", "finalize"]
    assert EquipmentAgentResult.model_validate_json(result.model_dump_json()) == result


def test_bounded_and_concurrent_runs():
    agent = build_demo_equipment_agent()
    request = demo_input()
    assert 7 < RECURSION_LIMIT <= 12
    with pytest.raises(GraphRecursionError):
        agent.graph.invoke({"request": request}, config={"recursion_limit": 2})
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(agent.run, [request, demo_input("zero"), request]))
    assert len({r.run_id for r in results}) == len({r.observation.snapshot.snapshot_id for r in results}) == 3
    assert [r.assessment.projected_shortage for r in results] == [3, 0, 3]
    results[0].finding.evidence_refs.clear()
    assert results[2].finding.evidence_refs


@pytest.mark.parametrize("field,value", [
    ("assessment.projected_shortage", 0), ("assessment.categories.0.available_equipment", 2),
    ("assessment.snapshot_id", "other"), ("assessment.department_code", "MED"),
    ("assessment.assessed_at", "2040-12-12T00:00:00Z"), ("observation.snapshot.total_equipment", 20),
    ("observation.assets.0.asset_tag", "EQ-VENT-002"), ("observation.assets.0.status", "available"),
    ("observation.snapshot.category_summaries.0.average_utilization_pct", 1),
    ("observation.snapshot.synthetic_only", 1), ("observation.snapshot.department_code", "MED"),
    ("observation.snapshot.captured_at", "2000-01-01T00:00:00Z"),
    ("event.event_type", "inventory_alert"), ("context.requirements.0.required_equipment", 5),
    ("reasoning.evidence_refs", []), ("finding.summary", "approve"), ("traces.0.activity", "execute"),
    ("synthetic_only", 1), ("executable", True), ("execution_performed", 0),
    ("resource_change_requires_approval", False), ("backend_revalidation_required", False),
    ("optimization_performed", True), ("outcome", "no_shortage"),
])
def test_nested_result_integrity(field, value):
    result = build_demo_equipment_agent().run(demo_input())
    target = result
    *path, key = field.split(".")
    for name in path:
        target = target[int(name)] if name.isdigit() else getattr(target, name)
    object.__setattr__(target, key, value)
    with pytest.raises(ValidationError):
        EquipmentAgentResult.model_validate(result)


def test_provider_sanitization_and_programming_error():
    agent = build_demo_equipment_agent()
    agent.resources.provider.list_equipment = Mock(side_effect=TimeoutError("PRIVATE"))
    result = agent.run(demo_input())
    assert result.errors[0].retryable and "PRIVATE" not in result.model_dump_json()
    agent.resources.provider.list_equipment.side_effect = TypeError("bug")
    with pytest.raises(TypeError, match="bug"):
        agent.run(demo_input())


def test_standalone_does_not_mask_programming_errors_in_legacy_adapter():
    from agents.core.exceptions import ProviderUnavailableError

    agent = build_demo_equipment_agent()
    agent.resources.provider.list_equipment = Mock(side_effect=RuntimeError("bug"))
    with pytest.raises(RuntimeError, match="bug"):
        agent.run(demo_input())
    with pytest.raises(ProviderUnavailableError):
        agent.resources.get_equipment_snapshot("ICU")


def test_observation_expiring_during_reasoning_fails_closed():
    from agents.core.exceptions import StaleResourceDataError

    agent = build_demo_equipment_agent()
    agent.reasoning_provider = Mock()
    with patch("agents.equipment_agent.utc_now", side_effect=utc_now) as clock:
        def timeout(payload):
            clock.side_effect = None
            clock.return_value = utc_now() + timedelta(minutes=6)
            raise TimeoutError("PRIVATE")

        agent.reasoning_provider.reason.side_effect = timeout
        with pytest.raises(StaleResourceDataError, match="expired"):
            agent.run(demo_input())
    agent.reasoning_provider.reason.assert_called_once()


@pytest.mark.parametrize("scenario,offsets", [("icu", [0, 6]), ("feasible", [0, 0, 2])])
def test_evidence_expiry_between_graph_steps(scenario, offsets):
    from agents.core.exceptions import StaleResourceDataError

    data = demo_input(scenario).model_dump(mode="json")
    if scenario == "feasible":
        candidate = data["context"]["candidates"][0]
        candidate["observed_at"] = candidate["asset"]["updated_at"] = utc_now() - timedelta(minutes=4)
    times = (utc_now() + timedelta(minutes=minutes) for minutes in offsets)
    with patch("agents.equipment_agent.utc_now", side_effect=times):
        with pytest.raises(StaleResourceDataError, match="expired"):
            build_demo_equipment_agent(scenario).run(data)
