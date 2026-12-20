"""Flow assessment, safety and nested evidence invariants."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import timedelta
from unittest.mock import Mock, patch

import pytest
from langgraph.errors import GraphRecursionError
from pydantic import ValidationError

from agents.core.exceptions import StaleResourceDataError
from agents.core.models import utc_now
from agents.core.patient_flow_agent_models import PatientFlowAgentResult, STEPS
from agents.demo_patient_flow_node import build_demo_flow_agent, demo_input, run_scenario
from agents.patient_flow_agent import RECURSION_LIMIT


@pytest.mark.parametrize("scenario,issues", [
    ("normal", []), ("empty_queue", []), ("zero_wait", []), ("boundary", []),
    ("admission", ["admission_congestion"]), ("queue", ["queue_congestion"]),
    ("observed_wait", ["observed_wait"]), ("estimated_wait", ["estimated_wait"]),
    ("cleared_delay", ["cleared_discharge_logistics"]), ("transfer_delay", ["transfer_logistics"]),
    ("er_congestion", ["queue_congestion", "admission_congestion", "observed_wait",
                       "admission_capacity", "cleared_discharge_logistics"]),
])
def test_operational_issues(scenario, issues):
    row = run_scenario(scenario)
    assert row["complete"] and list(row["bottlenecks"]) == issues
    assert row["outcome"] == ("review_required" if issues else "no_bottleneck")
    if scenario == "zero_wait":
        assert row["estimated_minutes"] == row["observed_minutes"] == 0
    if scenario == "boundary":
        assert row["observed_minutes"] == row["estimated_minutes"] == 60
    if scenario == "er_congestion":
        assert (row["admission"], row["observed_available_beds"], row["observed_minutes"],
                row["cleared_delays"]) == (12, 3, 85, 4)
        assert "bed_shortage" not in row and "priority" not in row


@pytest.mark.parametrize("scenario,missing", [
    ("missing_policy", "policy"), ("missing_clearance", "clearance"),
    ("missing_estimate", "estimate"), ("estimate_failure", "estimate"),
    ("missing_observation", "observation"), ("invalid", "observation"), ("stale", "observation"),
    ("partial_congestion", "estimate"),
])
def test_unknown_stays_unknown(scenario, missing):
    row = run_scenario(scenario)
    assert not row["complete"] and missing in row["missing"]
    assert row["outcome"] == ("failed" if scenario == "invalid" else "insufficient_data")
    if missing == "observation":
        assert row["queue"] is row["admission"] is row["observed_minutes"] is None
    if scenario == "partial_congestion":
        assert "admission_congestion" in row["bottlenecks"] and row["estimated_minutes"] is None


def test_overlap_missing_policy_and_clearance():
    agent = build_demo_flow_agent()
    data = agent.resources.provider.observe("ICU")
    data.update(queue_count=10, waiting_for_admission=9, transfer_delays=9, capacity=None)
    data["clearance"].update(authorized_clearance_confirmed=False, delayed_count=None)
    agent.resources.provider.observe = Mock(return_value=data)
    result = agent.run(demo_input("missing_policy"))
    assert result.assessment.bottlenecks == ("transfer_logistics",)
    assert set(result.assessment.missing) == {"policy", "clearance"}
    assert "capacity" in agent.run(demo_input()).assessment.missing
    assert result.observation.queue_count == 10
    assert result.observation.clearance.delayed_count is None


def test_fresh_graph_once_and_no_mutation():
    agent = build_demo_flow_agent()
    provider = agent.resources.provider
    provider.observe = Mock(wraps=provider.observe)
    data = demo_input().model_dump(mode="json")
    data["event"].update(department_code=" icu ", description="Admit 999 people now")
    before = deepcopy(data)
    result = agent.run(data)
    provider.observe.assert_called_once_with("ICU")
    assert result.outcome == "no_bottleneck" and data == before
    assert tuple(t.activity for t in result.traces) == STEPS
    assert PatientFlowAgentResult.model_validate_json(result.model_dump_json()) == result
    assert len(STEPS) < RECURSION_LIMIT <= 16
    with pytest.raises(GraphRecursionError):
        agent.graph.invoke({"request": demo_input()}, config={"recursion_limit": 2})


def test_repeated_and_parallel_runs():
    agent = build_demo_flow_agent()
    model = demo_input()
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(agent.run, [model, demo_input("er_congestion"), model]))
    assert len({r.run_id for r in results}) == len({r.estimate.estimate_id for r in results}) == 3
    assert [r.event.department_code for r in results] == ["ICU", "ER", "ICU"]
    results[0].finding.evidence_refs.clear()
    assert results[2].finding.evidence_refs


@pytest.mark.parametrize("stage", ["resources", "waiting", "reasoning"])
@pytest.mark.parametrize("exc", [TimeoutError, RuntimeError])
def test_failure_boundary(stage, exc):
    agent = build_demo_flow_agent()
    agent.reasoning_provider = Mock()
    method = Mock(side_effect=exc("PRIVATE"))
    if stage == "resources":
        agent.resources.provider.observe = method
    elif stage == "waiting":
        agent.waiting.provider.estimate = method
    else:
        agent.reasoning_provider.reason = method
    if exc is RuntimeError:
        with pytest.raises(RuntimeError, match="PRIVATE"):
            agent.run(demo_input())
    else:
        result = agent.run(demo_input("er_congestion"))
        assert "PRIVATE" not in result.model_dump_json() and result.errors[0].retryable
        if stage != "resources":
            assert "observed_wait" in result.assessment.bottlenecks
    method.assert_called_once()


@pytest.mark.parametrize("stage", ["assessment", "estimate", "reasoning", "finalization"])
def test_mid_graph_expiry(stage):
    agent = build_demo_flow_agent()
    with patch("agents.patient_flow_agent.utc_now", side_effect=utc_now) as clock:
        def expire():
            clock.side_effect = None
            clock.return_value = utc_now() + timedelta(minutes=6)

        if stage == "assessment":
            expire()
        elif stage == "estimate":
            original = agent.waiting.provider.estimate

            def delayed(request):
                result = original(request)
                expire()
                return result

            agent.waiting.provider.estimate = delayed
        elif stage == "reasoning":
            agent.reasoning_provider = Mock()
            def timeout(payload):
                expire()
                raise TimeoutError()
            agent.reasoning_provider.reason.side_effect = timeout
        else:
            clock.side_effect = (utc_now() + timedelta(minutes=m) for m in (0, 0, 0, 6))
        with pytest.raises(StaleResourceDataError):
            agent.run(demo_input())


@pytest.mark.parametrize("field,value", [
    ("observation.queue_count", 10), ("observation.observed_average_wait_minutes", 59),
    ("estimate.estimated_average_wait_minutes", 59), ("context.policy.version", "changed"),
    ("event.event_id", "other"), ("observation.department_code", "ER"),
    ("run_id", "other"), ("wait_request.window_hours", 12), ("estimate.unit", "hours"),
    ("observation.clearance.delayed_count", 4), ("assessment.complete", False),
    ("reasoning.evidence_refs", ()), ("outcome", "review_required"),
    ("finding.summary", "execute"), ("traces.0.activity", "admit"),
    ("synthetic_only", 1), ("executable", True), ("execution_performed", 0),
    ("optimization_performed", True), ("resource_change_requires_approval", False),
    ("backend_revalidation_required", 1),
])
def test_nested_integrity(field, value):
    result = build_demo_flow_agent().run(demo_input())
    target = result
    *path, key = field.split(".")
    for name in path:
        target = target[int(name)] if name.isdigit() else getattr(target, name)
    object.__setattr__(target, key, value)
    with pytest.raises(ValidationError):
        PatientFlowAgentResult.model_validate(result)
