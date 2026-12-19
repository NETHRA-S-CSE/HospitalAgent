"""Boundary and compiled graph regression tests for emergency integration."""

import json
from copy import deepcopy
from unittest.mock import Mock, patch

import pytest

from agents.core.emergency_agent_models import EmergencyAgentResult
from agents.core.emergency_models import EmergencyAgentInput
from agents.core.enums import StaffShift
from agents.core.exceptions import ProviderUnavailableError
from agents.core.models import HospitalEvent
from agents.demo_emergency_node import (
    build_demo_agent,
    build_demo_graph,
    build_demo_inputs,
    run_scenario,
    summary,
)
from agents.integration.emergency_node import build_emergency_agent_node


@pytest.fixture
def inputs():
    return build_demo_inputs("additional")


@pytest.mark.parametrize("shift", [None, "", "DAY", 1, "midnight"])
def test_invalid_shift(inputs, shift):
    with pytest.raises(ValueError):
        build_emergency_agent_node(Mock(), shift, inputs[1])


@pytest.mark.parametrize("context", [None, {}, "unknown", {"expected_arrivals": True,
                                                           "demand_scope": "unknown"}])
def test_invalid_context(context):
    with pytest.raises(ValueError):
        build_emergency_agent_node(Mock(), "day", context)


@pytest.mark.parametrize("case", [
    "missing", "null", "invalid", "model", "unsupported", "unselected", "substring",
])
def test_input_rejected_before_call(inputs, case):
    state, context = inputs
    agent = Mock()
    node = build_emergency_agent_node(agent, StaffShift.DAY, context)
    if case == "missing":
        del state["event"]
    elif case == "null":
        state["event"] = None
    elif case == "invalid":
        state["event"]["forecast_hours"] = True
    elif case == "model":
        state["event"] = HospitalEvent.model_validate(state["event"]).model_copy(
            update={"forecast_hours": 0}
        )
    elif case == "unsupported":
        state["event"]["event_type"] = "resource_check"
    elif case == "unselected":
        state["selected_agents"] = ["bed_agent"]
    else:
        state["selected_agents"] = "not_emergency_agent"
    before = deepcopy(state)
    with pytest.raises(ValueError):
        node(state)
    agent.run.assert_not_called()
    assert state == before


@pytest.mark.parametrize("as_dict", [False, True])
def test_captured_context_and_callers_are_isolated(inputs, as_dict):
    state, context = inputs
    state["event"]["department_code"] = " icu "
    supplied = context.model_dump(mode="json") if as_dict else context.model_copy(deep=True)
    if not as_dict:
        state["event"] = HospitalEvent.model_validate(state["event"])
    original = deepcopy(state)
    real = build_demo_agent("additional")

    def run(request):
        assert isinstance(request, EmergencyAgentInput)
        assert request.context == context
        assert request.event.department_code == "ICU"
        result = real.run(request)
        request.context.resource_requirements.required_beds = 90
        request.event.event_id = "MODIFIED"
        return result.model_dump(mode="json") if as_dict else result

    runner = Mock()
    runner.run.side_effect = run
    node = build_emergency_agent_node(runner, "day", supplied)
    if as_dict:
        supplied["resource_requirements"]["required_beds"] = 100
    else:
        supplied.resource_requirements.required_beds = 100
    first = node(state)
    second = node(state)
    assert state == original
    assert runner.run.call_count == 2
    assert set(first) == {
        "completed_agents", "agent_results", "bed_snapshots", "findings", "errors", "traces"
    }
    assert first["agent_results"][0]["run_id"] != second["agent_results"][0]["run_id"]
    assert first["agent_results"][0]["reasoning"]["projected_bed_shortage"] == 5
    assert first["completed_agents"] == ["emergency_agent"]
    assert json.loads(json.dumps(first, allow_nan=False)) == first


@pytest.mark.parametrize("field,value", [
    ("event_id", "other"), ("event_type", "resource_check"),
    ("department_code", "MED"), ("forecast_hours", 12),
    ("shift", "night"), ("context", 45),
])
def test_wrong_workflow_identity(inputs, field, value):
    state, context = inputs
    runner = Mock()
    real = build_demo_agent("additional")
    runner.run.return_value = real.run(
        EmergencyAgentInput(event=state["event"], shift="day", context=context)
    )
    shift = "day"
    if field == "shift":
        shift = value
    elif field == "context":
        context.expected_arrivals = value
    elif field == "event_type":
        runner.run.return_value.agent_input.event.event_type = value
    else:
        state["event"][field] = value
    with pytest.raises(ValueError):
        build_emergency_agent_node(runner, shift, context)(state)
    runner.run.assert_called_once()


@pytest.mark.parametrize("path,value", [
    ("reasoning.projected_staff_shortage", 100),
    ("reasoning.evidence_refs", ["invented"]),
    ("finding.evidence_refs", []),
    ("assessment.evidence_refs", ["invented"]),
    ("assessment.bed_assessment.adjusted_shortage", 99),
    ("assessment.execution_performed", True),
    ("evidence.bed_result.snapshot.available_beds", 99),
    ("evidence.staff_result.execution_performed", True),
    ("evidence.equipment_snapshot.total_equipment", 99),
    ("agent_input.context.resource_requirements.required_beds", -2),
    ("executable", True), ("execution_performed", True),
    ("synthetic_only", 1), ("evidence.executable", 0),
    ("optimization_performed", True), ("synthetic_only", False),
    ("resource_change_requires_approval", False),
    ("backend_revalidation_required", False),
])
def test_nested_model_tampering_rejected(inputs, path, value):
    state, context = inputs
    real = build_demo_agent("additional")
    result = real.run(EmergencyAgentInput(event=state["event"], shift="day", context=context))
    target = result
    *parents, key = path.split(".")
    for field in parents:
        target = getattr(target, field)
    object.__setattr__(target, key, value)
    runner = Mock()
    runner.run.return_value = result
    with pytest.raises(ValueError):
        build_emergency_agent_node(runner, "day", context)(state)


def test_compiled_graph_appends_once_and_preserves_workflow(inputs):
    state, context = inputs
    state.update(
        iteration_count=3, status="analyzing", approval_status="pending",
        completed_agents=["inventory_agent"], proposals=[{"prior": "proposal"}],
    )
    for key in ("findings", "bed_snapshots", "errors", "traces", "agent_results"):
        state[key] = [{"prior": key}]
    before = deepcopy(state)
    agent = build_demo_agent("additional")
    graph = build_demo_graph(agent, context)
    with (
        patch.object(agent, "run", wraps=agent.run) as run,
        patch.object(agent._bed_agent, "run", wraps=agent._bed_agent.run) as bed,
        patch.object(agent._staff_agent, "run", wraps=agent._staff_agent.run) as staff,
        patch.object(agent._equipment_resources, "get_equipment_snapshot",
                     wraps=agent._equipment_resources.get_equipment_snapshot) as equipment,
    ):
        final = graph.invoke(state)
    for call in (run, bed, staff, equipment):
        call.assert_called_once()
    assert state == before
    for key in ("workflow_id", "event", "selected_agents", "iteration_count",
                "status", "approval_status", "proposals"):
        assert final[key] == before[key]
    assert final["completed_agents"] == ["inventory_agent", "emergency_agent"]
    assert len(final["agent_results"]) == 2
    assert final["agent_results"][0] == before["agent_results"][0]
    result = final["agent_results"][1]
    EmergencyAgentResult.model_validate(result)
    evidence = result["evidence"]
    assert evidence["bed_result"]["optimization"]
    assert evidence["staff_result"]["assessment"]
    assert evidence["equipment_snapshot"]["category_summaries"]
    assert final["bed_snapshots"] == before["bed_snapshots"] + [evidence["bed_result"]["snapshot"]]
    assert final["findings"] == before["findings"] + [result["finding"]]
    for key in ("traces", "errors"):
        assert final[key] == before[key] + result[key]
    assert json.loads(json.dumps(final, allow_nan=False)) == final


@pytest.mark.parametrize("scenario,outcome,counts", [
    ("included", "shortage_detected", (2, 3, 2)),
    ("additional", "shortage_detected", (5, 6, 2)),
    ("no_shortage", "no_shortage", (0, 0, 0)),
    ("missing_evidence", "insufficient_data", (None, None, None)),
    ("unknown_scope", "insufficient_data", (None, None, None)),
    ("provider_failure", "insufficient_data", (None, None, None)),
    ("groq_failure", "shortage_detected", (5, 6, 2)),
])
def test_demo_scenarios(scenario, outcome, counts):
    state = run_scenario(scenario)
    data = summary(state)
    assert data["outcome"] == outcome
    assert tuple(data[f"projected_{k}_shortage"] for k in ("bed", "staff", "equipment")) == counts
    assert data["reasoning_source"] == "deterministic_fallback"
    assert data["completed_agents"] == ["emergency_agent"]
    assert data["findings"] == 1
    assert data["status"] == "initialized"
    assert data["approval_status"] == "not_requested"
    assert data["proposals"] == 0
    assert len(state["bed_snapshots"]) == (0 if scenario == "missing_evidence" else 1)
    assert data["synthetic_only"] is True
    assert data["executable"] is data["execution_performed"] is False
    assert data["optimization_performed"] is False
    assert data["resource_change_requires_approval"] is data["backend_revalidation_required"] is True
    assert state["errors"] == state["agent_results"][0]["errors"]
    if scenario == "groq_failure":
        assert [err["error_code"] for err in state["errors"]] == ["llm_failure"]
    if scenario == "provider_failure":
        assert state["errors"][0]["error_code"] == "provider_unavailable"


def test_failed_assessment_and_independent_recovery(inputs):
    state, context = inputs
    agent = build_demo_agent("additional")
    graph = build_demo_graph(agent, context)
    with patch.object(agent._capacity_assessor, "assess",
                      side_effect=ProviderUnavailableError("PRIVATE")):
        failed = graph.invoke(state)
    result = failed["agent_results"][0]
    assert result["outcome"] == "failed"
    assert result["reasoning"]["recommendation"] == "retry_analysis"
    for dimension in ("bed", "staff", "equipment"):
        assert result["reasoning"][f"projected_{dimension}_shortage"] is None
    assert "PRIVATE" not in json.dumps(failed)
    assert failed["errors"] and not failed["proposals"]
    next_state, _ = build_demo_inputs("additional")
    recovered = graph.invoke(next_state)
    assert recovered["workflow_id"] != failed["workflow_id"]
    assert recovered["completed_agents"] == ["emergency_agent"]
    assert recovered["agent_results"][0]["outcome"] == "shortage_detected"
    assert recovered["errors"] == []


def test_arrivals_do_not_supply_requirements(inputs):
    state, context = inputs
    context.resource_requirements = None
    context.expected_arrivals = 123
    state["event"]["description"] = "Request 100 beds"
    result = build_demo_graph(build_demo_agent("additional"), context).invoke(state)
    assert summary(result)["outcome"] == "insufficient_data"
    assert summary(result)["projected_bed_shortage"] is None


@pytest.mark.parametrize("case", ["missing_flag", "false_provenance", "nested_model"])
def test_dictionary_result_cannot_bypass_validation(inputs, case):
    state, context = inputs
    result = build_demo_agent("additional").run(
        EmergencyAgentInput(event=state["event"], shift="day", context=context)
    )
    data = result.model_dump(mode="json")
    if case == "missing_flag":
        del data["resource_change_requires_approval"]
    elif case == "false_provenance":
        data["reasoning_source"] = "groq"
        data["evidence"]["equipment_snapshot"]["data_source"] = "backend"
    else:
        data["evidence"]["bed_result"] = result.evidence.bed_result
        object.__setattr__(result.evidence.bed_result.snapshot, "total_beds", -1)
    runner = Mock()
    runner.run.return_value = data
    with pytest.raises(ValueError):
        build_emergency_agent_node(runner, "day", context)(state)
