"""End-to-end workflow tests for the Staff Agent."""

from copy import deepcopy

import pytest

from pydantic import ValidationError

from agents.core.models import HospitalEvent

from agents.core.staff_agent_models import (
    StaffAgentInput,
    StaffAgentResult,
    OUTCOME_RECOMMENDATIONS,
    OUTCOME_FINDING_STATUS,
)

from agents.staff_agent import StaffAgent

from agents.tools.mock_staff_provider import (
    MockStaffProvider,
)

from agents.tools.mock_staff_forecast_provider import (
    MockStaffForecastProvider,
)

from agents.tools.mock_staff_optimization_provider import (
    MockStaffOptimizationProvider,
)

from agents.tools.staff_resource_adapter import (
    StaffResourceAdapter,
)

from agents.tools.staff_forecasting_adapter import (
    StaffForecastingAdapter,
)

from agents.tools.staff_optimization_adapter import (
    StaffOptimizationAdapter,
)


# --------------------------------------------------
# Controlled resource provider
# --------------------------------------------------

class TrackingResourceProvider(MockStaffProvider):

    def __init__(self, mode="normal"):

        self.mode = mode
        self.calls = []

    def list_staff(self, department_code, shift):

        self.calls.append(
            (department_code, shift)
        )

        if self.mode == "failure":

            raise RuntimeError(
                "Controlled resource failure."
            )

        result = super().list_staff(
            department_code,
            shift,
        )

        if self.mode == "wrong_department" and result:

            result[0]["department_code"] = "ER"

        if self.mode == "wrong_shift" and result:

            result[0]["shift"] = "night"

        if self.mode == "duplicate" and result:

            result.append(
                deepcopy(result[0])
            )

        if self.mode == "invalid_workload" and result:

            result[0]["workload_score"] = 150.0

        return result


# --------------------------------------------------
# Controlled forecast provider
# --------------------------------------------------

class TrackingForecastProvider(
    MockStaffForecastProvider
):

    def __init__(self, mode="normal"):

        self.mode = mode
        self.calls = []

    def predict_staff_demand(self, request):

        self.calls.append(
            request.model_dump(mode="json")
        )

        if self.mode == "failure":

            raise RuntimeError(
                "Controlled forecast failure."
            )

        result = super().predict_staff_demand(
            request
        )

        if self.mode == "zero_requirement":

            for role in result["role_requirements"]:

                role["required_staff"] = 0

        if self.mode == "exact_coverage":

            requirements = {
                "doctor": 1,
                "nurse": 1,
                "support": 0,
            }

            for role in result["role_requirements"]:

                role["required_staff"] = requirements[
                    role["role"]
                ]

        if self.mode == "cross_role_surplus":

            requirements = {
                "doctor": 0,
                "nurse": 2,
                "support": 0,
            }

            for role in result["role_requirements"]:

                role["required_staff"] = requirements[
                    role["role"]
                ]

        if self.mode == "wrong_snapshot":

            result["snapshot_id"] = "incorrect-snapshot"

        if self.mode == "wrong_department":

            result["department_code"] = "ER"

        if self.mode == "wrong_shift":

            result["shift"] = "night"

        if self.mode == "wrong_horizon":

            result["forecast_hours"] = 12

        if self.mode == "missing_role":

            result["role_requirements"] = [
                role
                for role in result["role_requirements"]
                if role["role"] != "nurse"
            ]

        if self.mode == "invalid_requirement":

            result["role_requirements"][0][
                "required_staff"
            ] = -1

        return result


# --------------------------------------------------
# Controlled optimization provider
# --------------------------------------------------

class TrackingOptimizationProvider(
    MockStaffOptimizationProvider
):

    def __init__(
        self,
        status="feasible",
        mode="normal",
    ):

        super().__init__(status=status)

        self.mode = mode
        self.calls = []

    def optimize_staff(self, request):

        self.calls.append(
            request.model_dump(mode="json")
        )

        if self.mode == "failure":

            raise RuntimeError(
                "Controlled optimization failure."
            )

        result = super().optimize_staff(
            request
        )

        if self.mode == "wrong_assessment":

            result["assessment_id"] = "wrong-assessment"

        if self.mode == "wrong_snapshot":

            result["snapshot_id"] = "wrong-snapshot"

        if self.mode == "wrong_forecast":

            result["forecast_id"] = "wrong-forecast"

        if self.mode == "wrong_department":

            result["department_code"] = "ER"

        if self.mode == "wrong_shift":

            result["shift"] = "night"

        if self.mode == "wrong_horizon":

            result["forecast_hours"] = 12

        if self.mode == "invented_role":

            result["role_coverage"][0]["role"] = (
                "invented-role"
            )

        if self.mode == "unsafe_execution":

            result["execution_performed"] = True

        if self.mode == "unsafe_executable":

            result["executable"] = True

        if self.mode == "unsafe_approval":

            result[
                "resource_change_requires_approval"
            ] = False

        if self.mode == "unsafe_revalidation":

            result[
                "backend_revalidation_required"
            ] = False

        return result


# --------------------------------------------------
# Test helpers
# --------------------------------------------------

def make_input(
    department="ICU",
    shift="day",
    hours=6,
    event_type="staff_shortage",
):

    return StaffAgentInput(
        event=HospitalEvent(
            event_type=event_type,
            department_code=department,
            description="Synthetic Staff Agent workflow test.",
            forecast_hours=hours,
        ),
        shift=shift,
    )


def build_agent(
    resource_mode="normal",
    forecast_mode="normal",
    optimization_status="feasible",
    optimization_mode="normal",
    use_optimizer=True,
):

    resource_provider = TrackingResourceProvider(
        mode=resource_mode
    )

    forecast_provider = TrackingForecastProvider(
        mode=forecast_mode
    )

    optimization_provider = (
        TrackingOptimizationProvider(
            status=optimization_status,
            mode=optimization_mode,
        )
    )

    optimizer = (
        StaffOptimizationAdapter(
            optimization_provider
        )
        if use_optimizer
        else None
    )

    agent = StaffAgent(
        resources=StaffResourceAdapter(
            resource_provider
        ),
        forecasts=StaffForecastingAdapter(
            forecast_provider
        ),
        optimizer=optimizer,
    )

    return (
        agent,
        resource_provider,
        forecast_provider,
        optimization_provider,
    )


def activities(result):

    return [
        trace.activity
        for trace in result.traces
    ]


def assert_safety(result):

    assert result.synthetic_only is True

    assert result.executable is False

    assert result.execution_performed is False

    assert result.resource_change_requires_approval is True

    assert result.backend_revalidation_required is True


# --------------------------------------------------
# Successful workflow tests
# --------------------------------------------------

def test_feasible_staff_workflow():

    agent, resources, forecasts, optimizer = build_agent()

    result = agent.run(
        make_input()
    )

    assert isinstance(
        result,
        StaffAgentResult,
    )

    assert result.outcome == "synthetic_plan_review"

    assert result.snapshot.total_staff == 2

    assert result.assessment.total_required_staff == 5

    assert result.assessment.total_assumed_coverage == 2

    assert result.assessment.total_projected_shortage == 3

    assert result.optimization.total_requested_shortage == 3

    assert result.optimization.total_covered_shortage == 3

    assert result.optimization.total_remaining_shortage == 0

    assert result.reasoning.projected_shortage == 3

    assert result.reasoning.recommendation == (
        "review_hypothetical_plan"
    )

    assert result.reasoning_source == (
        "deterministic_fallback"
    )

    assert len(resources.calls) == 1

    assert len(forecasts.calls) == 1

    assert len(optimizer.calls) == 1

    assert result.errors == []

    assert_safety(result)


@pytest.mark.parametrize(
    "status,outcome,covered",
    [
        (
            "feasible",
            "synthetic_plan_review",
            3,
        ),
        (
            "infeasible",
            "optimization_infeasible",
            0,
        ),
        (
            "insufficient_data",
            "insufficient_data",
            0,
        ),
    ],
)
def test_optimization_status_routing(
    status,
    outcome,
    covered,
):

    agent, _, _, optimizer = build_agent(
        optimization_status=status
    )

    result = agent.run(
        make_input()
    )

    assert result.outcome == outcome

    assert result.optimization.status == status

    assert result.optimization.total_covered_shortage == covered

    assert result.reasoning.projected_shortage == 3

    assert result.reasoning.recommendation == (
        OUTCOME_RECOMMENDATIONS[outcome]
    )

    assert result.finding.status == (
        OUTCOME_FINDING_STATUS[outcome]
    )

    assert len(optimizer.calls) == 1

    assert_safety(result)


@pytest.mark.parametrize(
    "department,shift,total,required,coverage,shortage",
    [
        ("ICU", "day", 2, 5, 2, 3),
        ("ER", "day", 3, 6, 3, 3),
        ("MED", "evening", 1, 3, 1, 2),
        ("ICU", "night", 0, 5, 0, 5),
        ("PED", "day", 1, 2, 0, 2),
    ],
)
def test_department_shift_scenarios(
    department,
    shift,
    total,
    required,
    coverage,
    shortage,
):

    agent, resources, _, _ = build_agent()

    result = agent.run(
        make_input(
            department=department,
            shift=shift,
        )
    )

    assert result.event.department_code == department

    assert result.shift == shift

    assert result.snapshot.total_staff == total

    assert result.assessment.total_required_staff == required

    assert result.assessment.total_assumed_coverage == coverage

    assert result.assessment.total_projected_shortage == shortage

    assert resources.calls == [
        (department, shift)
    ]

    assert_safety(result)


@pytest.mark.parametrize(
    "hours",
    [6, 12, 24],
)
def test_supported_forecast_horizons(hours):

    agent, _, forecasts, optimizer = build_agent()

    result = agent.run(
        make_input(hours=hours)
    )

    assert result.event.forecast_hours == hours

    assert result.assessment.forecast_hours == hours

    assert result.optimization.forecast_hours == hours

    assert forecasts.calls[0]["forecast_hours"] == hours

    assert optimizer.calls[0]["forecast_hours"] == hours


@pytest.mark.parametrize(
    "event_type",
    [
        "resource_check",
        "staff_shortage",
        "emergency_surge",
        "patient_flow_alert",
    ],
)
def test_supported_event_routing(event_type):

    agent, _, _, _ = build_agent()

    result = agent.run(
        make_input(event_type=event_type)
    )

    assert result.event.event_type == event_type

    assert result.outcome == "synthetic_plan_review"


# --------------------------------------------------
# Conditional routing tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "forecast_mode",
    [
        "zero_requirement",
        "exact_coverage",
    ],
)
def test_no_shortage_skips_optimizer(forecast_mode):

    agent, resources, forecasts, optimizer = build_agent(
        forecast_mode=forecast_mode
    )

    result = agent.run(
        make_input()
    )

    assert result.outcome == "no_shortage"

    assert result.assessment.total_projected_shortage == 0

    assert result.optimization is None

    assert result.reasoning.recommendation == (
        "continue_monitoring"
    )

    assert result.finding.severity == "info"

    assert len(resources.calls) == 1

    assert len(forecasts.calls) == 1

    assert optimizer.calls == []

    assert "optimization_completed" not in activities(
        result
    )

    assert_safety(result)


def test_shortage_without_optimizer():

    agent, _, _, optimizer = build_agent(
        use_optimizer=False
    )

    result = agent.run(
        make_input()
    )

    assert result.outcome == "shortage_detected"

    assert result.assessment.total_projected_shortage == 3

    assert result.optimization is None

    assert optimizer.calls == []

    assert result.reasoning.recommendation == (
        "request_optimization"
    )

    assert_safety(result)


def test_role_surplus_cannot_cancel_other_role_shortage():

    agent, _, _, optimizer = build_agent(
        forecast_mode="cross_role_surplus"
    )

    result = agent.run(
        make_input()
    )

    assert result.assessment.total_required_staff == 2

    assert result.assessment.total_assumed_coverage == 2

    assert result.assessment.total_projected_shortage == 1

    assert result.outcome == "synthetic_plan_review"

    assert len(optimizer.calls) == 1

    coverage = {
        role.role: role.requested_shortage
        for role in result.optimization.role_coverage
    }

    assert coverage == {
        "nurse": 1
    }


def test_empty_shift_is_valid_resource_evidence():

    agent, _, forecasts, optimizer = build_agent(
        optimization_status="insufficient_data"
    )

    result = agent.run(
        make_input(shift="night")
    )

    assert result.snapshot.total_staff == 0

    assert result.assessment.total_projected_shortage == 5

    assert result.outcome == "insufficient_data"

    assert len(forecasts.calls) == 1

    assert len(optimizer.calls) == 1

    assert result.errors == []


# --------------------------------------------------
# Resource failure and validation tests
# --------------------------------------------------

def test_resource_provider_failure():

    agent, resources, forecasts, optimizer = build_agent(
        resource_mode="failure"
    )

    result = agent.run(
        make_input()
    )

    assert result.outcome == "failed"

    assert result.snapshot is None

    assert result.assessment is None

    assert result.optimization is None

    assert result.reasoning.projected_shortage is None

    assert result.errors[0].error_code == (
        "provider_unavailable"
    )

    assert result.errors[0].retryable is True

    assert len(resources.calls) == 1

    assert forecasts.calls == []

    assert optimizer.calls == []

    assert_safety(result)


@pytest.mark.parametrize(
    "mode",
    [
        "wrong_department",
        "wrong_shift",
        "duplicate",
        "invalid_workload",
    ],
)
def test_invalid_resource_data_stops_workflow(mode):

    agent, _, forecasts, optimizer = build_agent(
        resource_mode=mode
    )

    result = agent.run(
        make_input()
    )

    assert result.outcome == "insufficient_data"

    assert result.snapshot is None

    assert result.assessment is None

    assert result.optimization is None

    assert result.errors[0].error_code == (
        "invalid_resource_data"
    )

    assert forecasts.calls == []

    assert optimizer.calls == []

    assert_safety(result)


def test_unknown_department():

    agent, _, forecasts, optimizer = build_agent()

    result = agent.run(
        make_input(department="UNKNOWN")
    )

    assert result.outcome == "insufficient_data"

    assert result.reasoning.projected_shortage is None

    assert result.errors[0].error_code == (
        "invalid_resource_data"
    )

    assert forecasts.calls == []

    assert optimizer.calls == []


# --------------------------------------------------
# Forecast failure and validation tests
# --------------------------------------------------

def test_forecast_provider_failure_preserves_snapshot():

    agent, _, forecasts, optimizer = build_agent(
        forecast_mode="failure"
    )

    result = agent.run(
        make_input()
    )

    assert result.outcome == "failed"

    assert result.snapshot.total_staff == 2

    assert result.assessment is None

    assert result.optimization is None

    assert result.reasoning.projected_shortage is None

    assert result.errors[0].error_code == (
        "provider_unavailable"
    )

    assert result.errors[0].retryable is True

    assert len(forecasts.calls) == 1

    assert optimizer.calls == []

    assert result.reasoning.evidence_refs == [
        result.snapshot.snapshot_id
    ]

    assert_safety(result)


@pytest.mark.parametrize(
    "mode",
    [
        "wrong_snapshot",
        "wrong_department",
        "wrong_shift",
        "wrong_horizon",
        "missing_role",
        "invalid_requirement",
    ],
)
def test_invalid_forecast_stops_optimization(mode):

    agent, _, _, optimizer = build_agent(
        forecast_mode=mode
    )

    result = agent.run(
        make_input()
    )

    assert result.outcome == "insufficient_data"

    assert result.snapshot is not None

    assert result.assessment is None

    assert result.optimization is None

    assert result.errors[0].error_code == (
        "invalid_forecast"
    )

    assert optimizer.calls == []

    assert_safety(result)


def test_unsupported_mock_forecast_horizon():

    agent, _, _, optimizer = build_agent()

    result = agent.run(
        make_input(hours=8)
    )

    assert result.outcome == "insufficient_data"

    assert result.snapshot is not None

    assert result.assessment is None

    assert result.errors[0].error_code == (
        "invalid_forecast"
    )

    assert optimizer.calls == []


# --------------------------------------------------
# Optimization failure and validation tests
# --------------------------------------------------

def test_optimization_failure_preserves_shortage():

    agent, _, _, optimizer = build_agent(
        optimization_mode="failure"
    )

    result = agent.run(
        make_input()
    )

    assert result.outcome == "shortage_detected"

    assert result.snapshot is not None

    assert result.assessment.total_projected_shortage == 3

    assert result.optimization is None

    assert result.reasoning.projected_shortage == 3

    assert result.errors[0].error_code == (
        "provider_unavailable"
    )

    assert result.errors[0].retryable is True

    assert len(optimizer.calls) == 1

    assert_safety(result)


@pytest.mark.parametrize(
    "mode",
    [
        "wrong_assessment",
        "wrong_snapshot",
        "wrong_forecast",
        "wrong_department",
        "wrong_shift",
        "wrong_horizon",
        "invented_role",
        "unsafe_execution",
        "unsafe_executable",
        "unsafe_approval",
        "unsafe_revalidation",
    ],
)
def test_invalid_optimization_is_rejected(mode):

    agent, _, _, optimizer = build_agent(
        optimization_mode=mode
    )

    result = agent.run(
        make_input()
    )

    assert result.outcome == "insufficient_data"

    assert result.snapshot is not None

    assert result.assessment.total_projected_shortage == 3

    assert result.optimization is None

    assert result.reasoning.projected_shortage == 3

    assert result.errors[0].error_code == (
        "invalid_staff_optimization"
    )

    assert len(optimizer.calls) == 1

    assert_safety(result)


# --------------------------------------------------
# Input validation tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "event_type",
    [
        "bed_shortage",
        "inventory_alert",
        "equipment_alert",
    ],
)
def test_unsupported_events_rejected_before_provider_calls(
    event_type,
):

    agent, resources, forecasts, optimizer = build_agent()

    data = make_input().model_dump(
        mode="json"
    )

    data["event"]["event_type"] = event_type

    with pytest.raises(ValidationError):

        agent.run(data)

    assert resources.calls == []

    assert forecasts.calls == []

    assert optimizer.calls == []


@pytest.mark.parametrize(
    "shift",
    [
        "",
        "unknown",
        "morning",
        None,
    ],
)
def test_invalid_shift_rejected(shift):

    agent, resources, _, _ = build_agent()

    data = make_input().model_dump(
        mode="json"
    )

    data["shift"] = shift

    with pytest.raises(ValidationError):

        agent.run(data)

    assert resources.calls == []


def test_missing_shift_rejected():

    agent, resources, _, _ = build_agent()

    data = make_input().model_dump(
        mode="json"
    )

    del data["shift"]

    with pytest.raises(ValidationError):

        agent.run(data)

    assert resources.calls == []


@pytest.mark.parametrize(
    "hours",
    [0, -1, 25, True, "6"],
)
def test_invalid_horizon_rejected(hours):

    agent, resources, _, _ = build_agent()

    data = make_input().model_dump(
        mode="json"
    )

    data["event"]["forecast_hours"] = hours

    with pytest.raises(ValidationError):

        agent.run(data)

    assert resources.calls == []


def test_department_normalization():

    agent, resources, _, _ = build_agent()

    result = agent.run(
        make_input(department=" icu ")
    )

    assert result.event.department_code == "ICU"

    assert resources.calls == [
        ("ICU", "day")
    ]


def test_dictionary_input_supported():

    agent, _, _, _ = build_agent()

    data = make_input().model_dump(
        mode="json"
    )

    result = agent.run(data)

    assert result.outcome == "synthetic_plan_review"


# --------------------------------------------------
# Evidence integrity tests
# --------------------------------------------------

def test_complete_evidence_chain():

    agent, _, forecasts, optimizer = build_agent()

    result = agent.run(
        make_input()
    )

    snapshot = result.snapshot

    assessment = result.assessment

    optimization = result.optimization

    assert assessment.snapshot_id == snapshot.snapshot_id

    assert optimization.snapshot_id == snapshot.snapshot_id

    assert optimization.assessment_id == assessment.assessment_id

    assert optimization.forecast_id == assessment.forecast_id

    assert forecasts.calls[0]["snapshot_id"] == (
        snapshot.snapshot_id
    )

    assert optimizer.calls[0]["assessment_id"] == (
        assessment.assessment_id
    )

    expected = [
        snapshot.snapshot_id,
        assessment.assessment_id,
        assessment.forecast_id,
        optimization.optimization_id,
    ]

    assert result.reasoning.evidence_refs == expected

    assert result.finding.evidence_refs == expected

    assert len(set(expected)) == 4


def test_optimization_request_contains_only_shortage_roles():

    agent, _, _, optimizer = build_agent()

    result = agent.run(
        make_input()
    )

    request = optimizer.calls[0]

    roles = {
        item["role"]: item["projected_shortage"]
        for item in request["role_shortages"]
    }

    assert roles == {
        "doctor": 1,
        "nurse": 2,
    }

    assert request["total_projected_shortage"] == 3

    assert result.reasoning.projected_shortage == 3


def test_workload_is_preserved():

    agent, _, _, _ = build_agent()

    result = agent.run(
        make_input()
    )

    workloads = {
        role.role: role.average_workload_score
        for role in result.assessment.role_assessments
    }

    assert workloads["doctor"] == 52.0

    assert workloads["nurse"] == 74.0

    assert workloads["support"] is None


def test_event_identifier_preserved():

    agent, _, _, _ = build_agent()

    agent_input = make_input()

    result = agent.run(agent_input)

    assert result.event.event_id == (
        agent_input.event.event_id
    )


# --------------------------------------------------
# Trace and graph structure tests
# --------------------------------------------------

def test_successful_trace_order():

    agent, _, _, _ = build_agent()

    result = agent.run(
        make_input()
    )

    assert activities(result) == [
        "resources_retrieved",
        "demand_assessed",
        "optimization_completed",
        "reasoning_generated",
        "analysis_completed",
    ]


def test_no_shortage_trace_order():

    agent, _, _, _ = build_agent(
        forecast_mode="exact_coverage"
    )

    result = agent.run(
        make_input()
    )

    assert activities(result) == [
        "resources_retrieved",
        "demand_assessed",
        "reasoning_generated",
        "analysis_completed",
    ]


def test_resource_failure_trace_order():

    agent, _, _, _ = build_agent(
        resource_mode="failure"
    )

    result = agent.run(
        make_input()
    )

    assert activities(result) == [
        "resource_provider_failed",
        "reasoning_generated",
        "analysis_completed",
    ]


def test_forecast_failure_trace_order():

    agent, _, _, _ = build_agent(
        forecast_mode="failure"
    )

    result = agent.run(
        make_input()
    )

    assert activities(result) == [
        "resources_retrieved",
        "forecast_provider_failed",
        "reasoning_generated",
        "analysis_completed",
    ]


def test_optimization_failure_trace_order():

    agent, _, _, _ = build_agent(
        optimization_mode="failure"
    )

    result = agent.run(
        make_input()
    )

    assert activities(result) == [
        "resources_retrieved",
        "demand_assessed",
        "optimization_provider_failed",
        "reasoning_generated",
        "analysis_completed",
    ]


def test_graph_contains_expected_nodes():

    agent, _, _, _ = build_agent()

    nodes = set(
        agent.graph.get_graph().nodes
    )

    assert {
        "__start__",
        "retrieve_resources",
        "assess_demand",
        "request_optimization",
        "generate_reasoning",
        "finalize_result",
        "__end__",
    } == nodes


def test_graph_contains_expected_edges():

    agent, _, _, _ = build_agent()

    edges = {
        (edge.source, edge.target)
        for edge in agent.graph.get_graph().edges
    }

    assert edges == {
        ("__start__", "retrieve_resources"),
        ("retrieve_resources", "assess_demand"),
        ("retrieve_resources", "generate_reasoning"),
        ("assess_demand", "request_optimization"),
        ("assess_demand", "generate_reasoning"),
        ("request_optimization", "generate_reasoning"),
        ("generate_reasoning", "finalize_result"),
        ("finalize_result", "__end__"),
    }


# --------------------------------------------------
# State isolation and mutation tests
# --------------------------------------------------

def test_repeated_runs_have_unique_identifiers():

    agent, _, _, _ = build_agent()

    first = agent.run(
        make_input()
    )

    second = agent.run(
        make_input()
    )

    assert first.run_id != second.run_id

    assert first.snapshot.snapshot_id != (
        second.snapshot.snapshot_id
    )

    assert first.assessment.assessment_id != (
        second.assessment.assessment_id
    )

    assert first.optimization.optimization_id != (
        second.optimization.optimization_id
    )


def test_repeated_runs_do_not_accumulate_traces():

    agent, _, _, _ = build_agent()

    first = agent.run(
        make_input()
    )

    second = agent.run(
        make_input()
    )

    assert len(first.traces) == 5

    assert len(second.traces) == 5

    assert {
        trace.trace_id
        for trace in first.traces
    }.isdisjoint({
        trace.trace_id
        for trace in second.traces
    })


def test_different_departments_do_not_share_state():

    agent, _, _, _ = build_agent()

    first = agent.run(
        make_input(department="ICU")
    )

    second = agent.run(
        make_input(
            department="MED",
            shift="evening",
        )
    )

    assert first.event.department_code == "ICU"

    assert first.assessment.total_projected_shortage == 3

    assert second.event.department_code == "MED"

    assert second.assessment.total_projected_shortage == 2

    assert set(
        first.reasoning.evidence_refs
    ).isdisjoint(
        second.reasoning.evidence_refs
    )


def test_failed_run_does_not_contaminate_next_run():

    agent, resources, _, _ = build_agent(
        resource_mode="failure"
    )

    first = agent.run(
        make_input()
    )

    resources.mode = "normal"

    second = agent.run(
        make_input()
    )

    assert first.outcome == "failed"

    assert len(first.errors) == 1

    assert second.outcome == "synthetic_plan_review"

    assert second.errors == []

    assert second.snapshot is not None


def test_successful_run_does_not_leak_into_failed_run():

    agent, resources, _, _ = build_agent()

    first = agent.run(
        make_input()
    )

    resources.mode = "failure"

    second = agent.run(
        make_input()
    )

    assert first.optimization is not None

    assert second.outcome == "failed"

    assert second.snapshot is None

    assert second.assessment is None

    assert second.optimization is None

    assert second.reasoning.evidence_refs == []


def test_input_model_not_mutated():

    agent, _, _, _ = build_agent()

    agent_input = make_input(
        department=" icu "
    )

    original = agent_input.model_dump()

    agent.run(agent_input)

    assert agent_input.model_dump() == original


def test_input_dictionary_not_mutated():

    agent, _, _, _ = build_agent()

    data = make_input().model_dump(
        mode="json"
    )

    original = deepcopy(data)

    agent.run(data)

    assert data == original


# --------------------------------------------------
# Safety and serialization tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "status",
    [
        "feasible",
        "infeasible",
        "insufficient_data",
    ],
)
def test_all_optimization_outcomes_are_non_executable(
    status,
):

    agent, _, _, _ = build_agent(
        optimization_status=status
    )

    result = agent.run(
        make_input()
    )

    assert_safety(result)

    assert result.optimization.hypothetical is True

    assert result.optimization.executable is False

    assert result.optimization.execution_performed is False


def test_no_executable_action_proposals():

    agent, _, _, _ = build_agent()

    result = agent.run(
        make_input()
    )

    data = result.model_dump(
        mode="json"
    )

    assert "proposals" not in data

    assert "approved_actions" not in data

    assert data["execution_performed"] is False


def test_no_shortage_does_not_claim_clinical_adequacy():

    agent, _, _, _ = build_agent(
        forecast_mode="exact_coverage"
    )

    result = agent.run(
        make_input()
    )

    assert "does not establish clinical staffing adequacy" in (
        result.finding.summary
    )


def test_feasible_summary_preserves_actual_staffing():

    agent, _, _, _ = build_agent()

    result = agent.run(
        make_input()
    )

    assert "Actual staffing remains unchanged" in (
        result.finding.summary
    )


def test_result_json_roundtrip():

    agent, _, _, _ = build_agent()

    result = agent.run(
        make_input()
    )

    restored = StaffAgentResult.model_validate_json(
        result.model_dump_json()
    )

    assert restored == result


def test_failed_result_json_roundtrip():

    agent, _, _, _ = build_agent(
        resource_mode="failure"
    )

    result = agent.run(
        make_input()
    )

    restored = StaffAgentResult.model_validate_json(
        result.model_dump_json()
    )

    assert restored == result


def test_agent_does_not_require_groq_credentials(
    monkeypatch,
):

    monkeypatch.delenv(
        "GROQ_API_KEY",
        raising=False,
    )

    agent, _, _, _ = build_agent()

    result = agent.run(
        make_input()
    )

    assert result.reasoning_source == (
        "deterministic_fallback"
    )

    assert result.outcome == "synthetic_plan_review"
