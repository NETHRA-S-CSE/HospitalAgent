"""Staff Agent shared-state integration tests."""

import json
from copy import deepcopy

import pytest
from pydantic import ValidationError

from agents.core.enums import StaffShift
from agents.core.staff_agent_models import StaffAgentResult
from agents.core.bed_agent_models import BedAgentResult

from agents.integration.staff_node import build_staff_agent_node

from agents.demo_staff_node import (
    build_demo_staff_agent,
    build_demo_graph,
    build_demo_state,
)


# ==================================================
# TEST HELPERS
# ==================================================


def make_state(department="ICU", hours=6, parallel=False):
    return build_demo_state(
        department=department,
        hours=hours,
        parallel=parallel,
    )


def make_node(shift="day", scenario="feasible"):
    return build_staff_agent_node(
        agent=build_demo_staff_agent(scenario=scenario),
        shift=shift,
    )


def assert_safety(result):
    assert result.executable is False
    assert result.execution_performed is False
    assert result.resource_change_requires_approval is True
    assert result.backend_revalidation_required is True


def assert_global_context(initial, final):
    for field in (
        "workflow_id",
        "event",
        "selected_agents",
        "status",
        "approval_status",
        "iteration_count",
        "proposals",
    ):
        assert final[field] == initial[field]


def get_results(state):
    return {
        result["agent_name"]: result
        for result in state["agent_results"]
    }


class RecordingAgent:

    def __init__(self, result=None):
        self.calls = []
        self.result = result
        self.agent = build_demo_staff_agent()

    def run(self, agent_input):
        self.calls.append(agent_input)

        if self.result is not None:
            return deepcopy(self.result)

        return self.agent.run(agent_input)


# ==================================================
# SHIFT VALIDATION
# ==================================================


@pytest.mark.parametrize("shift", [
    "day", "evening", "night",
])
def test_valid_shift(shift):
    assert callable(make_node(shift=shift))


@pytest.mark.parametrize("shift", [
    "", "invalid", "morning", "DAY", None, 1,
])
def test_invalid_shift(shift):
    with pytest.raises((ValueError, TypeError)):
        make_node(shift=shift)


def test_shift_required():
    with pytest.raises(TypeError):
        build_staff_agent_node(build_demo_staff_agent())


def test_enum_shift():
    update = make_node(StaffShift.DAY)(make_state())
    assert update["agent_results"][0]["shift"] == "day"


def test_explicit_shift_forwarded():
    agent = RecordingAgent()
    node = build_staff_agent_node(agent, shift="night")

    node(make_state())

    assert len(agent.calls) == 1
    assert agent.calls[0].shift == StaffShift.NIGHT


# ==================================================
# INPUT VALIDATION
# ==================================================


def test_missing_event():
    agent = RecordingAgent()
    node = build_staff_agent_node(agent, shift="day")

    with pytest.raises(ValueError, match="requires an event"):
        node({"selected_agents": ["staff_agent"]})

    assert agent.calls == []


def test_null_event():
    state = make_state()
    state["event"] = None

    with pytest.raises(ValueError):
        make_node()(state)


@pytest.mark.parametrize("selected", [
    [], ["bed_agent"], None,
])
def test_unselected_agent(selected):
    agent = RecordingAgent()
    node = build_staff_agent_node(agent, shift="day")

    state = make_state()
    state["selected_agents"] = selected

    with pytest.raises(ValueError, match="was not selected"):
        node(state)

    assert agent.calls == []


def test_missing_selection():
    state = make_state()
    state.pop("selected_agents")

    with pytest.raises(ValueError):
        make_node()(state)


def test_invalid_event():
    agent = RecordingAgent()
    node = build_staff_agent_node(agent, shift="day")

    state = make_state()
    state["event"]["forecast_hours"] = 0

    with pytest.raises(ValidationError):
        node(state)

    assert agent.calls == []


def test_unsupported_event():
    agent = RecordingAgent()
    node = build_staff_agent_node(agent, shift="day")

    state = make_state()
    state["event"]["event_type"] = "inventory_alert"

    with pytest.raises(ValidationError):
        node(state)

    assert agent.calls == []


@pytest.mark.parametrize("event_type", [
    "resource_check",
    "staff_shortage",
    "emergency_surge",
    "patient_flow_alert",
])
def test_supported_events(event_type):
    state = make_state()
    state["event"]["event_type"] = event_type

    update = make_node()(state)

    result = StaffAgentResult.model_validate(
        update["agent_results"][0]
    )

    assert result.event.event_type.value == event_type


# ==================================================
# NODE OUTPUT VALIDATION
# ==================================================


def test_partial_update_only():
    update = make_node()(make_state())

    assert set(update) == {
        "completed_agents",
        "agent_results",
        "findings",
        "errors",
        "traces",
    }


def test_completed_agent():
    update = make_node()(make_state())

    assert update["completed_agents"] == ["staff_agent"]


def test_complete_result():
    update = make_node()(make_state())

    result = StaffAgentResult.model_validate(
        update["agent_results"][0]
    )

    assert result.snapshot is not None
    assert result.assessment is not None
    assert result.optimization is not None
    assert result.reasoning is not None
    assert result.finding is not None

    assert_safety(result)


def test_input_not_mutated():
    state = make_state()
    original = deepcopy(state)

    make_node()(state)

    assert state == original


def test_event_reference():
    state = make_state()
    update = make_node()(state)

    assert (
        update["agent_results"][0]["event"]["event_id"]
        == state["event"]["event_id"]
    )


def test_department_normalization():
    update = make_node()(make_state("icu"))

    assert (
        update["agent_results"][0]["event"]["department_code"]
        == "ICU"
    )


@pytest.mark.parametrize("hours", [6, 12, 24])
def test_forecast_horizon(hours):
    update = make_node()(make_state(hours=hours))

    result = StaffAgentResult.model_validate(
        update["agent_results"][0]
    )

    assert result.event.forecast_hours == hours
    assert result.assessment.forecast_hours == hours


def test_finding_preserved():
    update = make_node()(make_state())

    assert update["findings"] == [
        update["agent_results"][0]["finding"]
    ]


def test_traces_preserved():
    update = make_node()(make_state())

    assert update["traces"]
    assert update["traces"] == (
        update["agent_results"][0]["traces"]
    )


def test_evidence_preserved():
    update = make_node()(make_state())

    result = StaffAgentResult.model_validate(
        update["agent_results"][0]
    )

    assert set(result.collect_evidence_refs()) == set(
        result.reasoning.evidence_refs
    )

    assert set(result.finding.evidence_refs) == set(
        result.reasoning.evidence_refs
    )


# ==================================================
# INVALID RESULT REJECTION
# ==================================================


def test_invalid_result():
    agent = RecordingAgent(result={"invalid": True})
    node = build_staff_agent_node(agent, shift="day")

    with pytest.raises(ValidationError):
        node(make_state())


def test_unrelated_event():
    previous = make_node()(make_state())

    agent = RecordingAgent(
        result=previous["agent_results"][0]
    )

    node = build_staff_agent_node(agent, shift="day")

    with pytest.raises(ValueError, match="event reference mismatch"):
        node(make_state())


def test_wrong_shift():
    state = make_state()
    previous = make_node("night")(state)

    agent = RecordingAgent(
        result=previous["agent_results"][0]
    )

    node = build_staff_agent_node(agent, shift="day")

    with pytest.raises(ValueError, match="shift mismatch"):
        node(state)


@pytest.mark.parametrize("field,value,message", [
    ("department_code", "ER", "department mismatch"),
    ("event_type", "staff_shortage", "event type mismatch"),
    ("forecast_hours", 12, "forecast horizon mismatch"),
])
def test_wrong_event_context(field, value, message):
    state = make_state()
    altered = deepcopy(state)
    altered["event"][field] = value

    previous = make_node()(altered)

    agent = RecordingAgent(
        result=previous["agent_results"][0]
    )

    node = build_staff_agent_node(agent, shift="day")

    with pytest.raises(ValueError, match=message):
        node(state)


@pytest.mark.parametrize("field,value", [
    ("executable", True),
    ("execution_performed", True),
    ("synthetic_only", False),
    ("resource_change_requires_approval", False),
    ("backend_revalidation_required", False),
])
def test_unsafe_result(field, value):
    state = make_state()
    update = make_node()(state)

    result = update["agent_results"][0]
    result[field] = value

    node = build_staff_agent_node(
        RecordingAgent(result=result),
        shift="day",
    )

    with pytest.raises(ValidationError):
        node(state)


def test_tampered_shortage():
    state = make_state()
    result = make_node()(state)["agent_results"][0]

    result["reasoning"]["projected_shortage"] = 99

    node = build_staff_agent_node(
        RecordingAgent(result=result),
        shift="day",
    )

    with pytest.raises(ValidationError):
        node(state)


def test_tampered_evidence():
    state = make_state()
    result = make_node()(state)["agent_results"][0]

    result["finding"]["evidence_refs"] = ["invented-id"]

    node = build_staff_agent_node(
        RecordingAgent(result=result),
        shift="day",
    )

    with pytest.raises(ValidationError):
        node(state)


# ==================================================
# STANDALONE GRAPH TESTS
# ==================================================


def test_standalone_graph():
    final = build_demo_graph(
        shift="day"
    ).invoke(make_state())

    assert final["completed_agents"] == ["staff_agent"]
    assert len(final["agent_results"]) == 1
    assert len(final["findings"]) == 1
    assert final["bed_snapshots"] == []
    assert final["errors"] == []


@pytest.mark.parametrize("scenario,expected", [
    ("feasible", "synthetic_plan_review"),
    ("infeasible", "optimization_infeasible"),
    ("insufficient_data", "insufficient_data"),
])
def test_optimization_outcomes(scenario, expected):
    final = build_demo_graph(
        shift="day",
        scenario=scenario,
    ).invoke(make_state())

    assert final["agent_results"][0]["outcome"] == expected
    assert final["completed_agents"] == ["staff_agent"]


@pytest.mark.parametrize("shift,shortage", [
    ("day", 3),
    ("evening", 5),
    ("night", 5),
])
def test_shift_shortages(shift, shortage):
    final = build_demo_graph(
        shift=shift
    ).invoke(make_state())

    result = StaffAgentResult.model_validate(
        final["agent_results"][0]
    )

    assert result.shift.value == shift
    assert result.reasoning.projected_shortage == shortage


def test_unknown_department():
    final = build_demo_graph(
        shift="day"
    ).invoke(make_state("UNKNOWN"))

    result = final["agent_results"][0]

    assert result["outcome"] == "insufficient_data"
    assert result["reasoning"]["projected_shortage"] is None
    assert final["errors"]
    assert final["errors"] == result["errors"]
    assert len(final["findings"]) == 1


def test_global_context_preserved():
    initial = make_state()
    original = deepcopy(initial)

    final = build_demo_graph(
        shift="day"
    ).invoke(initial)

    assert_global_context(original, final)
    assert initial == original


def test_no_proposals():
    final = build_demo_graph(
        shift="day"
    ).invoke(make_state())

    assert final["proposals"] == []
    assert final["approval_status"] == "not_requested"

    assert_safety(
        StaffAgentResult.model_validate(
            final["agent_results"][0]
        )
    )


def test_standalone_serialization():
    final = build_demo_graph(
        shift="day"
    ).invoke(make_state())

    assert json.loads(
        json.dumps(final, allow_nan=False)
    ) == final


# ==================================================
# PARALLEL INTEGRATION TESTS
# ==================================================


@pytest.fixture
def parallel_result():
    initial = make_state(parallel=True)
    original = deepcopy(initial)

    final = build_demo_graph(
        shift="day",
        parallel=True,
    ).invoke(initial)

    return initial, original, final


def test_parallel_completion(parallel_result):
    _, _, final = parallel_result

    assert set(final["completed_agents"]) == {
        "bed_agent", "staff_agent",
    }

    assert len(final["completed_agents"]) == 2


def test_parallel_results(parallel_result):
    _, _, final = parallel_result

    assert len(final["agent_results"]) == 2

    results = get_results(final)

    BedAgentResult.model_validate(results["bed_agent"])
    StaffAgentResult.model_validate(results["staff_agent"])


def test_parallel_shortages(parallel_result):
    _, _, final = parallel_result
    results = get_results(final)

    assert results["bed_agent"]["reasoning"]["projected_shortage"] == 2
    assert results["staff_agent"]["reasoning"]["projected_shortage"] == 3


def test_parallel_event_reference(parallel_result):
    _, original, final = parallel_result

    for result in final["agent_results"]:
        assert (
            result["event"]["event_id"]
            == original["event"]["event_id"]
        )


def test_parallel_findings(parallel_result):
    _, _, final = parallel_result

    assert len(final["findings"]) == 2

    assert {
        finding["agent_name"]
        for finding in final["findings"]
    } == {"bed_agent", "staff_agent"}


def test_parallel_snapshots(parallel_result):
    _, _, final = parallel_result
    results = get_results(final)

    assert len(final["bed_snapshots"]) == 1

    assert final["bed_snapshots"][0] == (
        results["bed_agent"]["snapshot"]
    )

    snapshot = results["staff_agent"]["snapshot"]

    assert snapshot is not None
    assert snapshot["department_code"] == "ICU"
    assert snapshot["shift"] == "day"


def test_parallel_traces(parallel_result):
    _, _, final = parallel_result

    expected = []

    for result in final["agent_results"]:
        expected.extend(result["traces"])

    assert len(final["traces"]) == len(expected)

    assert {
        trace["trace_id"] for trace in final["traces"]
    } == {
        trace["trace_id"] for trace in expected
    }


def test_parallel_no_errors(parallel_result):
    _, _, final = parallel_result

    assert final["errors"] == []


def test_parallel_context(parallel_result):
    initial, original, final = parallel_result

    assert_global_context(original, final)
    assert initial == original


def test_parallel_safety(parallel_result):
    _, _, final = parallel_result
    results = get_results(final)

    assert_safety(
        BedAgentResult.model_validate(results["bed_agent"])
    )

    assert_safety(
        StaffAgentResult.model_validate(results["staff_agent"])
    )

    assert final["proposals"] == []


def test_parallel_serialization(parallel_result):
    _, _, final = parallel_result

    assert json.loads(
        json.dumps(final, allow_nan=False)
    ) == final


@pytest.mark.parametrize("scenario,expected", [
    ("infeasible", "optimization_infeasible"),
    ("insufficient_data", "insufficient_data"),
])
def test_parallel_staff_outcomes(scenario, expected):
    final = build_demo_graph(
        shift="day",
        scenario=scenario,
        parallel=True,
    ).invoke(make_state(parallel=True))

    results = get_results(final)

    assert results["staff_agent"]["outcome"] == expected
    assert results["bed_agent"]["outcome"] == "synthetic_plan_review"
    assert len(final["completed_agents"]) == 2
    assert len(final["findings"]) == 2


def test_parallel_unknown_department():
    final = build_demo_graph(
        shift="day",
        parallel=True,
    ).invoke(make_state("UNKNOWN", parallel=True))

    assert len(final["agent_results"]) == 2
    assert len(final["findings"]) == 2
    assert final["bed_snapshots"] == []
    assert final["errors"]

    assert {
        error["agent_name"]
        for error in final["errors"]
    } == {"bed_agent", "staff_agent"}


# ==================================================
# REDUCERS AND WORKFLOW ISOLATION
# ==================================================


def test_existing_records_preserved():
    graph = build_demo_graph(shift="day")

    previous = graph.invoke(make_state())
    initial = make_state()

    for field in (
        "agent_results",
        "findings",
        "errors",
        "traces",
    ):
        initial[field] = deepcopy(previous[field])

    final = graph.invoke(initial)

    assert len(final["agent_results"]) == 2
    assert len(final["findings"]) == 2

    assert final["agent_results"][0] == (
        previous["agent_results"][0]
    )

    assert final["findings"][0] == previous["findings"][0]

    assert final["traces"][:len(previous["traces"])] == (
        previous["traces"]
    )


def test_existing_bed_snapshot_preserved():
    previous = build_demo_graph(
        shift="day",
        parallel=True,
    ).invoke(make_state(parallel=True))

    initial = make_state()

    initial["bed_snapshots"] = deepcopy(
        previous["bed_snapshots"]
    )

    final = build_demo_graph(
        shift="day"
    ).invoke(initial)

    assert final["bed_snapshots"] == previous["bed_snapshots"]


def test_independent_workflows():
    graph = build_demo_graph(shift="day")

    first = graph.invoke(make_state())
    second = graph.invoke(make_state())

    assert first["workflow_id"] != second["workflow_id"]
    assert len(first["agent_results"]) == 1
    assert len(second["agent_results"]) == 1

    assert (
        first["agent_results"][0]["run_id"]
        != second["agent_results"][0]["run_id"]
    )


def test_parallel_evidence_isolation():
    graph = build_demo_graph(
        shift="day",
        parallel=True,
    )

    first = graph.invoke(make_state(parallel=True))
    second = graph.invoke(make_state(parallel=True))

    first_refs = {
        ref
        for result in first["agent_results"]
        for ref in result["reasoning"]["evidence_refs"]
    }

    second_refs = {
        ref
        for result in second["agent_results"]
        for ref in result["reasoning"]["evidence_refs"]
    }

    assert first_refs
    assert second_refs
    assert first_refs.isdisjoint(second_refs)

    assert len(first["agent_results"]) == 2
    assert len(second["agent_results"]) == 2
