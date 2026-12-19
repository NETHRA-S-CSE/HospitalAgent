"""Workflow tests for the synthetic Emergency Agent."""

from contextlib import ExitStack
from copy import deepcopy
from unittest.mock import patch

import pytest

from agents.emergency_agent import EmergencyAgent

from agents.core.emergency_capacity_models import (
    EmergencyCapacityAssessment,
)

from agents.core.emergency_models import (
    EmergencyAgentInput,
    EmergencyContext,
    EmergencyEvidence,
)

from agents.core.emergency_requirement_models import (
    EmergencyResourceRequirements,
)

from agents.core.models import HospitalEvent
from agents.core.enums import StaffShift

from agents.core.exceptions import (
    InvalidResourceDataError,
    ProviderUnavailableError,
    StaleResourceDataError,
)

from agents.demo_staff_node import (
    build_demo_bed_agent,
    build_demo_staff_agent,
)

from agents.tools.equipment_resource_adapter import (
    EquipmentResourceAdapter,
)

from agents.tools.mock_equipment_provider import (
    MockEquipmentProvider,
)


RESOURCE_FIELDS = (
    "bed_result",
    "staff_result",
    "equipment_snapshot",
)

EXPECTED_ACTIVITIES = [
    "bed_evidence_collected",
    "staff_evidence_collected",
    "equipment_evidence_collected",
    "evidence_assembled",
    "capacity_assessed",
]

SECRET_DETAIL = "PRIVATE-SYNTHETIC-ERROR-DETAIL"


# ============================================================
# Fixtures and helpers
# ============================================================


@pytest.fixture
def dependencies():

    return {
        "bed_agent": build_demo_bed_agent(),
        "staff_agent": build_demo_staff_agent(
            use_groq=False,
        ),
        "equipment_resources": EquipmentResourceAdapter(
            MockEquipmentProvider()
        ),
    }


@pytest.fixture
def agent(dependencies):

    return EmergencyAgent(**dependencies)


@pytest.fixture
def agent_input():

    return EmergencyAgentInput(
        event=HospitalEvent(
            event_type="emergency_surge",
            department_code="ICU",
            description="Synthetic emergency workflow test.",
            forecast_hours=6,
        ),
        shift="day",
        context=EmergencyContext(
            expected_arrivals=4,
            demand_scope="additional_to_forecast",
            resource_requirements=EmergencyResourceRequirements(
                source_reference="EMERGENCY-WORKFLOW-TEST",
                required_beds=3,
                staff_requirements=[
                    {
                        "role": "doctor",
                        "required_staff": 1,
                    },
                    {
                        "role": "nurse",
                        "required_staff": 2,
                    },
                ],
                equipment_requirements=[
                    {
                        "category": "ventilator",
                        "required_equipment": 1,
                    },
                    {
                        "category": "patient_monitor",
                        "required_equipment": 2,
                    },
                ],
            ),
        ),
    )


def dependency_for(dependencies, resource):

    mapping = {
        "bed": (
            "bed_agent",
            "run",
            "bed_result",
        ),
        "staff": (
            "staff_agent",
            "run",
            "staff_result",
        ),
        "equipment": (
            "equipment_resources",
            "get_equipment_snapshot",
            "equipment_snapshot",
        ),
    }

    dependency, method, field = mapping[resource]

    return dependencies[dependency], method, field


def invoke(agent, agent_input):
    initial = agent.create_initial_state(agent_input)
    original = deepcopy(initial)
    final = agent.graph.invoke(initial, config={'recursion_limit': 12}, interrupt_after=['assess_capacity'])
    assert initial == original
    return final


def get_evidence(state):

    assert state["evidence"] is not None

    return EmergencyEvidence.model_validate(
        state["evidence"]
    )


def evidence_count(evidence):

    return sum(
        getattr(evidence, field) is not None
        for field in RESOURCE_FIELDS
    )


def assert_no_execution(state):

    evidence = get_evidence(state)

    assert evidence.synthetic_only is True
    assert evidence.executable is False
    assert evidence.execution_performed is False

    assert (
        evidence.resource_change_requires_approval
        is True
    )

    assert (
        evidence.backend_revalidation_required
        is True
    )

    assert state["outcome"] in (
        "no_shortage",
        "shortage_detected",
        "insufficient_data",
        "failed",
    )

    if state["outcome"] in (
        "no_shortage",
        "shortage_detected",
    ):

        assert state["assessment"] is not None

        assessment = (
            EmergencyCapacityAssessment.model_validate(
                state["assessment"]
            )
        )

        assert assessment.synthetic_only is True
        assert assessment.executable is False
        assert assessment.execution_performed is False

        assert (
            assessment.resource_change_requires_approval
            is True
        )

        assert (
            assessment.backend_revalidation_required
            is True
        )

        assert (
            assessment.evidence_id
            == evidence.evidence_id
        )

        assert (
            assessment.evidence_refs
            == evidence.collect_evidence_refs()
        )

        assert assessment.optimization_required == (
            state["outcome"] == "shortage_detected"
        )

        assert (
            state["traces"][-1]["activity"]
            == "capacity_assessed"
        )

    else:

        assert state["assessment"] is None

        assert state["errors"]

        expected_activity = (
            "capacity_assessment_blocked"
            if state["outcome"] == "insufficient_data"
            else "capacity_assessment_failed"
        )

        assert (
            state["traces"][-1]["activity"]
            == expected_activity
        )

    assert "reasoning" not in state
    assert "finding" not in state
    assert "result" not in state


def assert_missing_resource(state, field):

    evidence = get_evidence(state)

    assert state[field] is None
    assert getattr(evidence, field) is None

    for other in RESOURCE_FIELDS:

        if other != field:

            assert state[other] is not None
            assert getattr(evidence, other) is not None

    assert evidence_count(evidence) == 2

    assert len(state["errors"]) == 2
    assert len(state["traces"]) == 5

    assert state["outcome"] == "insufficient_data"
    assert state["assessment"] is None

    assert (
        state["errors"][-1]["error_code"]
        == "emergency_evidence_not_ready"
    )

    expected_issue = {
        "bed_result": "missing_bed_assessment",
        "staff_result": "missing_staff_assessment",
        "equipment_snapshot": "missing_equipment_snapshot",
    }[field]

    assert expected_issue in (
        state["errors"][-1]["message"]
    )

    assert (
        state["errors"][-1]["retryable"]
        == state["errors"][0]["retryable"]
    )

    assert_no_execution(state)


# ============================================================
# Constructor tests
# ============================================================


def test_constructor_accepts_valid_dependencies(
    dependencies,
):

    instance = EmergencyAgent(**dependencies)

    assert isinstance(instance, EmergencyAgent)
    assert instance.graph is not None


@pytest.mark.parametrize(
    "dependency_name",
    [
        "bed_agent",
        "staff_agent",
        "equipment_resources",
    ],
)
@pytest.mark.parametrize(
    "invalid_value",
    [None, object()],
)
def test_constructor_rejects_invalid_dependencies(
    dependencies,
    dependency_name,
    invalid_value,
):

    dependencies[dependency_name] = invalid_value

    with pytest.raises(TypeError):

        EmergencyAgent(**dependencies)


# ============================================================
# Initialization tests
# ============================================================


def test_initialization_accepts_model(
    agent,
    agent_input,
):

    state = agent.create_initial_state(agent_input)

    restored = EmergencyAgentInput.model_validate(
        state["agent_input"]
    )

    assert restored == agent_input

    assert state["run_id"]

    assert state["errors"] == []
    assert state["traces"] == []


def test_initialization_accepts_dictionary(
    agent,
    agent_input,
):

    state = agent.create_initial_state(
        agent_input.model_dump(mode="json")
    )

    restored = EmergencyAgentInput.model_validate(
        state["agent_input"]
    )

    assert restored == agent_input


def test_initial_states_are_independent(
    agent,
    agent_input,
):

    first = agent.create_initial_state(agent_input)
    second = agent.create_initial_state(agent_input)

    assert first["run_id"] != second["run_id"]

    assert first["errors"] is not second["errors"]
    assert first["traces"] is not second["traces"]

    assert (
        first["agent_input"]
        is not second["agent_input"]
    )


def test_initialization_preserves_original_input(
    agent,
    agent_input,
):

    original = agent_input.model_dump(mode="python")

    agent.create_initial_state(agent_input)

    assert (
        agent_input.model_dump(mode="python")
        == original
    )


# ============================================================
# Successful workflow tests
# ============================================================


def test_collects_all_resource_evidence(
    agent,
    agent_input,
):

    final = invoke(agent, agent_input)

    evidence = get_evidence(final)

    assert evidence_count(evidence) == 3

    assert final["errors"] == []

    assert_no_execution(final)


def test_preserves_event_identity(
    agent,
    agent_input,
):

    evidence = get_evidence(
        invoke(agent, agent_input)
    )

    expected = agent_input.event.event_id

    assert evidence.bed_result.event.event_id == expected
    assert evidence.staff_result.event.event_id == expected


def test_preserves_department(
    agent,
    agent_input,
):

    evidence = get_evidence(
        invoke(agent, agent_input)
    )

    assert (
        evidence.bed_result.event.department_code
        == "ICU"
    )

    assert (
        evidence.staff_result.event.department_code
        == "ICU"
    )

    assert (
        evidence.equipment_snapshot.department_code
        == "ICU"
    )


def test_preserves_staff_shift(
    agent,
    agent_input,
):

    evidence = get_evidence(
        invoke(agent, agent_input)
    )

    assert (
        evidence.staff_result.shift
        == agent_input.shift
    )


def test_preserves_forecast_horizon(
    agent,
    agent_input,
):

    evidence = get_evidence(
        invoke(agent, agent_input)
    )

    assert evidence.bed_result.event.forecast_hours == 6

    assert evidence.staff_result.event.forecast_hours == 6


def test_preserves_equipment_inventory(
    agent,
    agent_input,
):

    evidence = get_evidence(
        invoke(agent, agent_input)
    )

    assert evidence.equipment_snapshot.total_equipment == 3


def test_collects_unique_evidence_references(
    agent,
    agent_input,
):

    evidence = get_evidence(
        invoke(agent, agent_input)
    )

    references = evidence.collect_evidence_refs()

    assert len(references) == 14

    assert len(references) == len(set(references))


def test_trace_order(
    agent,
    agent_input,
):

    final = invoke(agent, agent_input)

    activities = [
        trace["activity"]
        for trace in final["traces"]
    ]

    assert activities == EXPECTED_ACTIVITIES

    assert all(
        trace["agent_name"] == "emergency_agent"
        for trace in final["traces"]
    )


def test_graph_contains_expected_nodes(
    agent,
):

    graph = agent.graph.get_graph()

    expected = {
        "initialize_workflow",
        "collect_bed_evidence",
        "collect_staff_evidence",
        "collect_equipment_evidence",
        "assemble_evidence",
        "assess_capacity",
    }

    assert expected.issubset(graph.nodes)


# ============================================================
# Provider failure tests
# ============================================================


@pytest.mark.parametrize(
    "resource",
    ["bed", "staff", "equipment"],
)
def test_provider_unavailable_isolated(
    agent,
    agent_input,
    dependencies,
    resource,
):

    dependency, method, field = dependency_for(
        dependencies,
        resource,
    )

    with patch.object(
        dependency,
        method,
        side_effect=ProviderUnavailableError(
            SECRET_DETAIL
        ),
    ):

        final = invoke(agent, agent_input)

    assert_missing_resource(final, field)

    error = final["errors"][0]

    assert error["error_code"] == "provider_unavailable"
    assert error["retryable"] is True
    assert error["agent_name"] == "emergency_agent"

    assert SECRET_DETAIL not in str(final["errors"])
    assert SECRET_DETAIL not in str(final["traces"])


@pytest.mark.parametrize(
    "resource",
    ["bed", "staff", "equipment"],
)
def test_stale_resource_error(
    agent,
    agent_input,
    dependencies,
    resource,
):

    dependency, method, field = dependency_for(
        dependencies,
        resource,
    )

    with patch.object(
        dependency,
        method,
        side_effect=StaleResourceDataError(
            SECRET_DETAIL
        ),
    ):

        final = invoke(agent, agent_input)

    assert_missing_resource(final, field)

    error = final["errors"][0]

    assert error["error_code"] == "stale_resource_data"
    assert error["retryable"] is True

    assert SECRET_DETAIL not in str(final["errors"])


@pytest.mark.parametrize(
    "resource",
    ["bed", "staff", "equipment"],
)
def test_invalid_resource_error(
    agent,
    agent_input,
    dependencies,
    resource,
):

    dependency, method, field = dependency_for(
        dependencies,
        resource,
    )

    with patch.object(
        dependency,
        method,
        side_effect=InvalidResourceDataError(
            SECRET_DETAIL
        ),
    ):

        final = invoke(agent, agent_input)

    assert_missing_resource(final, field)

    error = final["errors"][0]

    assert error["error_code"] == "invalid_resource_data"
    assert error["retryable"] is False

    assert SECRET_DETAIL not in str(final["errors"])


def test_all_providers_unavailable(
    agent,
    agent_input,
    dependencies,
):

    with ExitStack() as stack:

        for resource in ("bed", "staff", "equipment"):

            dependency, method, _ = dependency_for(
                dependencies,
                resource,
            )

            stack.enter_context(
                patch.object(
                    dependency,
                    method,
                    side_effect=ProviderUnavailableError(),
                )
            )

        final = invoke(agent, agent_input)

    evidence = get_evidence(final)

    assert evidence_count(evidence) == 0

    assert all(
        final[field] is None
        for field in RESOURCE_FIELDS
    )

    assert len(final["errors"]) == 4
    assert len(final["traces"]) == 5

    assert final["outcome"] == "insufficient_data"
    assert final["assessment"] is None

    assert [
        error["error_code"]
        for error in final["errors"]
    ] == [
        "provider_unavailable",
        "provider_unavailable",
        "provider_unavailable",
        "emergency_evidence_not_ready",
    ]

    for issue in (
        "missing_bed_assessment",
        "missing_staff_assessment",
        "missing_equipment_snapshot",
    ):

        assert issue in final["errors"][-1]["message"]

    assert all(
        error["retryable"] is True
        for error in final["errors"]
    )

    assert_no_execution(final)


# ============================================================
# Invalid response tests
# ============================================================


@pytest.mark.parametrize(
    "resource",
    ["bed", "staff", "equipment"],
)
@pytest.mark.parametrize(
    "invalid_response",
    [None, {}],
)
def test_invalid_response_type(
    agent,
    agent_input,
    dependencies,
    resource,
    invalid_response,
):

    dependency, method, field = dependency_for(
        dependencies,
        resource,
    )

    with patch.object(
        dependency,
        method,
        return_value=invalid_response,
    ):

        final = invoke(agent, agent_input)

    assert_missing_resource(final, field)

    error = final["errors"][0]

    assert error["error_code"] == "invalid_resource_data"
    assert error["retryable"] is False


# ============================================================
# Context validation tests
# ============================================================


@pytest.mark.parametrize(
    "resource",
    ["bed", "staff"],
)
def test_rejects_wrong_event_identity(
    agent,
    agent_input,
    dependencies,
    resource,
):

    baseline = get_evidence(
        invoke(agent, agent_input)
    )

    dependency, method, field = dependency_for(
        dependencies,
        resource,
    )

    original = getattr(baseline, field)

    wrong_event = original.event.model_copy(
        update={"event_id": "WRONG-EVENT-ID"}
    )

    wrong_result = original.model_copy(
        update={"event": wrong_event}
    )

    with patch.object(
        dependency,
        method,
        return_value=wrong_result,
    ):

        final = invoke(agent, agent_input)

    assert_missing_resource(final, field)

    assert (
        final["errors"][0]["error_code"]
        == "invalid_resource_data"
    )


def test_rejects_wrong_equipment_department(
    agent,
    agent_input,
    dependencies,
):

    baseline = get_evidence(
        invoke(agent, agent_input)
    )

    wrong_snapshot = (
        baseline.equipment_snapshot.model_copy(
            update={"department_code": "MED"}
        )
    )

    with patch.object(
        dependencies["equipment_resources"],
        "get_equipment_snapshot",
        return_value=wrong_snapshot,
    ):

        final = invoke(agent, agent_input)

    assert_missing_resource(
        final,
        "equipment_snapshot",
    )

    assert (
        final["errors"][0]["error_code"]
        == "invalid_resource_data"
    )


def test_rejects_wrong_staff_shift(
    agent,
    agent_input,
    dependencies,
):

    baseline = get_evidence(
        invoke(agent, agent_input)
    )

    wrong_result = baseline.staff_result.model_copy(
        update={"shift": StaffShift.NIGHT}
    )

    with patch.object(
        dependencies["staff_agent"],
        "run",
        return_value=wrong_result,
    ):

        final = invoke(agent, agent_input)

    assert_missing_resource(
        final,
        "staff_result",
    )


# ============================================================
# Recovery and programming error tests
# ============================================================


def test_recovery_does_not_retain_errors(
    agent,
    agent_input,
    dependencies,
):

    with patch.object(
        dependencies["bed_agent"],
        "run",
        side_effect=ProviderUnavailableError(),
    ):

        failed = invoke(agent, agent_input)

    recovered = invoke(agent, agent_input)

    assert len(failed["errors"]) == 2
    assert recovered["errors"] == []

    assert failed["outcome"] == "insufficient_data"
    assert failed["assessment"] is None

    assert recovered["outcome"] == "shortage_detected"
    assert recovered["assessment"] is not None

    assert_no_execution(failed)
    assert_no_execution(recovered)

    assert evidence_count(get_evidence(recovered)) == 3

    assert failed["run_id"] != recovered["run_id"]

    assert (
        get_evidence(failed).evidence_id
        != get_evidence(recovered).evidence_id
    )


def test_unexpected_programming_error_propagates(
    agent,
    agent_input,
    dependencies,
):

    with patch.object(
        dependencies["bed_agent"],
        "run",
        side_effect=RuntimeError(
            "Synthetic programming defect"
        ),
    ):

        with pytest.raises(
            RuntimeError,
            match="Synthetic programming defect",
        ):

            invoke(agent, agent_input)


def test_repeated_successful_runs_are_independent(
    agent,
    agent_input,
):

    first = invoke(agent, agent_input)
    second = invoke(agent, agent_input)

    assert first["run_id"] != second["run_id"]

    assert (
        get_evidence(first).evidence_id
        != get_evidence(second).evidence_id
    )

    assert first["errors"] == []
    assert second["errors"] == []

    assert len(first["traces"]) == 5
    assert len(second["traces"]) == 5

    assert first["outcome"] == "shortage_detected"
    assert second["outcome"] == "shortage_detected"

    assert (
        first["assessment"]["assessment_id"]
        != second["assessment"]["assessment_id"]
    )

    assert_no_execution(first)
    assert_no_execution(second)

# ============================================================
# ADDITIONAL EVIDENCE BOUNDARY TESTS
# ============================================================


@pytest.mark.parametrize(
    "invalid_input",
    [
        None,
        {},
        [],
        "invalid",
        {"event": {}, "shift": "day", "context": {}},
    ],
)
def test_rejects_malformed_emergency_input(
    agent,
    invalid_input,
):

    from pydantic import ValidationError

    with pytest.raises(ValidationError):

        agent.create_initial_state(invalid_input)


def test_rejects_unsupported_event(
    agent,
    agent_input,
):

    from pydantic import ValidationError

    payload = agent_input.model_dump(mode="python")

    payload["event"]["event_type"] = "resource_check"

    with pytest.raises(ValidationError):

        agent.create_initial_state(payload)


def test_normalizes_lowercase_department(
    agent,
    agent_input,
):

    payload = agent_input.model_dump(mode="python")

    payload["event"]["department_code"] = "icu"

    state = agent.create_initial_state(payload)

    assert (
        state["agent_input"]["event"]["department_code"]
        == "ICU"
    )

    assert payload["event"]["department_code"] == "icu"


@pytest.mark.parametrize(
    "run_id",
    [None, ""],
)
def test_rejects_missing_run_id(
    agent,
    agent_input,
    run_id,
):

    state = agent.create_initial_state(agent_input)

    state["run_id"] = run_id

    with pytest.raises(ValueError, match="run ID"):

        agent.initialize_workflow(state)


def test_confirmed_empty_equipment_inventory(
    agent,
    agent_input,
    dependencies,
):

    from agents.core.equipment_models import (
        EquipmentCapacitySnapshot,
    )

    baseline = get_evidence(
        invoke(agent, agent_input)
    )

    payload = (
        baseline.equipment_snapshot.model_dump(
            mode="python"
        )
    )

    payload["total_equipment"] = 0
    payload["category_summaries"] = []

    empty_snapshot = (
        EquipmentCapacitySnapshot.model_validate(
            payload
        )
    )

    with patch.object(
        dependencies["equipment_resources"],
        "get_equipment_snapshot",
        return_value=empty_snapshot,
    ):

        final = invoke(agent, agent_input)

    evidence = get_evidence(final)

    assert evidence_count(evidence) == 3

    assert evidence.equipment_snapshot is not None

    assert evidence.equipment_snapshot.total_equipment == 0

    assert evidence.equipment_snapshot.category_summaries == []

    assert final["errors"] == []

    assert_no_execution(final)


def test_rejects_corrupted_equipment_counts(
    agent,
    agent_input,
    dependencies,
):

    baseline = get_evidence(
        invoke(agent, agent_input)
    )

    corrupted = baseline.equipment_snapshot.model_copy(
        update={"total_equipment": 999}
    )

    with patch.object(
        dependencies["equipment_resources"],
        "get_equipment_snapshot",
        return_value=corrupted,
    ):

        final = invoke(agent, agent_input)

    assert_missing_resource(
        final,
        "equipment_snapshot",
    )

    assert (
        final["errors"][0]["error_code"]
        == "invalid_resource_data"
    )


@pytest.mark.parametrize(
    "resource",
    ["bed", "staff"],
)
def test_rejects_wrong_forecast_horizon(
    agent,
    agent_input,
    dependencies,
    resource,
):

    baseline = get_evidence(
        invoke(agent, agent_input)
    )

    dependency, method, field = dependency_for(
        dependencies,
        resource,
    )

    original = getattr(baseline, field)

    wrong_event = original.event.model_copy(
        update={"forecast_hours": 12}
    )

    wrong_result = original.model_copy(
        update={"event": wrong_event}
    )

    with patch.object(
        dependency,
        method,
        return_value=wrong_result,
    ):

        final = invoke(agent, agent_input)

    assert_missing_resource(final, field)

    assert (
        final["errors"][0]["error_code"]
        == "invalid_resource_data"
    )


@pytest.mark.parametrize(
    "resource",
    ["staff", "equipment"],
)
def test_other_programming_errors_propagate(
    agent,
    agent_input,
    dependencies,
    resource,
):

    dependency, method, _ = dependency_for(
        dependencies,
        resource,
    )

    with patch.object(
        dependency,
        method,
        side_effect=RuntimeError(
            "Unexpected programming defect"
        ),
    ):

        with pytest.raises(
            RuntimeError,
            match="Unexpected programming defect",
        ):

            invoke(agent, agent_input)


def test_assembly_rejects_conflicting_references(
    agent,
    agent_input,
):

    final = invoke(agent, agent_input)

    corrupted = deepcopy(final)

    corrupted["equipment_snapshot"]["snapshot_id"] = (
        corrupted["bed_result"]["run_id"]
    )

    update = agent.assemble_evidence(corrupted)

    assert update["evidence"] is None

    assert len(update["errors"]) == 1

    assert (
        update["errors"][0]["error_code"]
        == "invalid_emergency_evidence"
    )

    assert (
        update["traces"][-1]["activity"]
        == "evidence_assembly_failed"
    )

# ============================================================
# CAPACITY ASSESSMENT WORKFLOW TESTS
# ============================================================


def get_assessment(state):

    assert state["assessment"] is not None

    return EmergencyCapacityAssessment.model_validate(
        state["assessment"]
    )


def assert_capacity_blocked(
    state,
    error_code,
    issue_code=None,
):

    assert state["outcome"] == "insufficient_data"
    assert state["assessment"] is None

    assert state["errors"][-1]["error_code"] == error_code

    assert (
        state["traces"][-1]["activity"]
        == "capacity_assessment_blocked"
    )

    if issue_code is not None:

        assert issue_code in (
            state["errors"][-1]["message"]
        )

    assert "reasoning" not in state
    assert "finding" not in state
    assert "result" not in state


@pytest.mark.parametrize(
    "scope,expected",
    [
        ("additional_to_forecast", (5, 6, 2)),
        ("included_in_forecast", (2, 3, 2)),
    ],
)
def test_capacity_demand_scope(
    agent,
    agent_input,
    scope,
    expected,
):

    payload = agent_input.model_dump(mode="python")

    payload["context"]["demand_scope"] = scope

    final = invoke(agent, payload)

    assessment = get_assessment(final)

    actual = (
        assessment.adjusted_bed_shortage,
        assessment.total_adjusted_staff_shortage,
        assessment.total_equipment_shortage,
    )

    assert actual == expected

    assert assessment.baseline_bed_shortage == 2

    assert assessment.total_baseline_staff_shortage == 3

    assert assessment.shortage_dimensions == [
        "beds",
        "staff",
        "equipment",
    ]

    assert final["outcome"] == "shortage_detected"
    assert final["errors"] == []

    assert_no_execution(final)


def test_capacity_provenance(
    agent,
    agent_input,
):

    final = invoke(agent, agent_input)

    assessment = get_assessment(final)

    evidence = get_evidence(final)

    requirements = (
        agent_input.context.resource_requirements
    )

    assert assessment.event_id == agent_input.event.event_id

    assert assessment.context_id == (
        agent_input.context.context_id
    )

    assert assessment.requirements_id == (
        requirements.requirements_id
    )

    assert assessment.source_reference == (
        requirements.source_reference
    )

    assert assessment.department_code == "ICU"

    assert assessment.shift == agent_input.shift

    assert assessment.forecast_hours == 6

    assert assessment.evidence_id == evidence.evidence_id

    assert assessment.evidence_refs == (
        evidence.collect_evidence_refs()
    )

    assert assessment.readiness_id

    assert assessment.resolution_id


def test_capacity_unknown_demand_scope(
    agent,
    agent_input,
):

    payload = agent_input.model_dump(mode="python")

    payload["context"]["demand_scope"] = "unknown"

    final = invoke(agent, payload)

    assert_capacity_blocked(
        final,
        "emergency_evidence_not_ready",
        "unknown_demand_scope",
    )

    assert final["errors"][-1]["retryable"] is False


def test_capacity_missing_requirements(
    agent,
    agent_input,
):

    payload = agent_input.model_dump(mode="python")

    payload["context"]["resource_requirements"] = None

    final = invoke(agent, payload)

    assert_capacity_blocked(
        final,
        "invalid_resource_data",
    )


@pytest.mark.parametrize(
    "dimension",
    [
        "required_beds",
        "staff_requirements",
        "equipment_requirements",
    ],
)
def test_capacity_incomplete_requirements(
    agent,
    agent_input,
    dimension,
):

    payload = agent_input.model_dump(mode="python")

    payload["context"]["resource_requirements"][
        dimension
    ] = None

    final = invoke(agent, payload)

    assert_capacity_blocked(
        final,
        "invalid_resource_data",
    )


@pytest.mark.parametrize(
    "dimension",
    ["beds", "staff"],
)
def test_capacity_contradictory_included_demand(
    agent,
    agent_input,
    dimension,
):

    payload = agent_input.model_dump(mode="python")

    payload["context"]["demand_scope"] = (
        "included_in_forecast"
    )

    requirements = payload["context"][
        "resource_requirements"
    ]

    if dimension == "beds":

        requirements["required_beds"] = 100

    else:

        requirements["staff_requirements"][0][
            "required_staff"
        ] = 100

    final = invoke(agent, payload)

    assert_capacity_blocked(
        final,
        "invalid_resource_data",
    )


def test_capacity_missing_combined_evidence(
    agent,
    agent_input,
):

    initial = agent.create_initial_state(agent_input)

    original = deepcopy(initial)

    update = agent.assess_capacity(initial)

    assert_capacity_blocked(
        update,
        "missing_emergency_evidence",
    )

    assert initial == original


def test_capacity_rejects_malformed_evidence(
    agent,
    agent_input,
):

    state = agent.create_initial_state(agent_input)

    state["evidence"] = {}

    update = agent.assess_capacity(state)

    assert_capacity_blocked(
        update,
        "invalid_emergency_evidence",
    )


def test_capacity_rejects_mismatched_context(
    agent,
    agent_input,
):

    final = invoke(agent, agent_input)

    corrupted = deepcopy(final)

    corrupted["agent_input"]["context"][
        "context_id"
    ] = "DIFFERENT-CONTEXT-ID"

    update = agent.assess_capacity(corrupted)

    assert_capacity_blocked(
        update,
        "invalid_emergency_evidence",
    )


def test_capacity_empty_equipment_inventory(
    agent,
    agent_input,
    dependencies,
):

    from agents.core.equipment_models import (
        EquipmentCapacitySnapshot,
    )

    snapshot = dependencies[
        "equipment_resources"
    ].get_equipment_snapshot("ICU")

    payload = snapshot.model_dump(mode="python")

    payload["total_equipment"] = 0
    payload["category_summaries"] = []

    empty_snapshot = (
        EquipmentCapacitySnapshot.model_validate(
            payload
        )
    )

    with patch.object(
        dependencies["equipment_resources"],
        "get_equipment_snapshot",
        return_value=empty_snapshot,
    ):

        final = invoke(agent, agent_input)

    assessment = get_assessment(final)

    assert assessment.total_equipment_shortage == 3

    assert assessment.adjusted_bed_shortage == 5

    assert assessment.total_adjusted_staff_shortage == 6

    assert final["outcome"] == "shortage_detected"

    assert final["errors"] == []

    assert_no_execution(final)


def test_capacity_zero_equipment_demand(
    agent,
    agent_input,
):

    payload = agent_input.model_dump(mode="python")

    payload["context"]["resource_requirements"][
        "equipment_requirements"
    ] = []

    final = invoke(agent, payload)

    assessment = get_assessment(final)

    assert assessment.total_equipment_shortage == 0

    assert assessment.equipment_assessments == []

    assert assessment.shortage_dimensions == [
        "beds",
        "staff",
    ]

    assert final["errors"] == []

    assert_no_execution(final)


def test_capacity_stale_equipment_evidence(
    agent,
    agent_input,
    dependencies,
):

    from datetime import timedelta

    snapshot = dependencies[
        "equipment_resources"
    ].get_equipment_snapshot("ICU")

    stale = snapshot.model_copy(
        update={
            "captured_at": (
                snapshot.captured_at
                - timedelta(minutes=10)
            )
        }
    )

    with patch.object(
        dependencies["equipment_resources"],
        "get_equipment_snapshot",
        return_value=stale,
    ):

        final = invoke(agent, agent_input)

    assert_capacity_blocked(
        final,
        "emergency_evidence_not_ready",
        "stale_resource_snapshot",
    )

    assert final["equipment_snapshot"] is not None


def test_capacity_programming_error_propagates(
    agent,
    agent_input,
):

    with patch.object(
        agent._capacity_assessor,
        "assess",
        side_effect=RuntimeError(
            "Synthetic assessment programming defect"
        ),
    ):

        with pytest.raises(
            RuntimeError,
            match="Synthetic assessment programming defect",
        ):

            invoke(agent, agent_input)


@pytest.mark.parametrize(
    "invalid_result",
    [None, {}, "invalid"],
)
def test_capacity_invalid_assessor_result(
    agent,
    agent_input,
    invalid_result,
):

    with patch.object(
        agent._capacity_assessor,
        "assess",
        return_value=invalid_result,
    ):

        final = invoke(agent, agent_input)

    assert final["outcome"] == "failed"

    assert final["assessment"] is None

    assert final["errors"][-1]["error_code"] == (
        "invalid_emergency_assessment"
    )

    assert final["traces"][-1]["activity"] == (
        "capacity_assessment_failed"
    )

    assert_no_execution(final)


def test_capacity_provider_failure(
    agent,
    agent_input,
):

    with patch.object(
        agent._capacity_assessor,
        "assess",
        side_effect=ProviderUnavailableError(
            SECRET_DETAIL
        ),
    ):

        final = invoke(agent, agent_input)

    assert final["outcome"] == "failed"

    assert final["assessment"] is None

    assert final["errors"][-1]["error_code"] == (
        "provider_unavailable"
    )

    assert final["errors"][-1]["retryable"] is True

    assert SECRET_DETAIL not in str(final["errors"])

    assert SECRET_DETAIL not in str(final["traces"])

    assert_no_execution(final)


def test_capacity_assessment_json_roundtrip(
    agent,
    agent_input,
):

    final = invoke(agent, agent_input)

    assessment = get_assessment(final)

    restored = (
        EmergencyCapacityAssessment.model_validate_json(
            assessment.model_dump_json()
        )
    )

    assert restored == assessment

    assert restored.adjusted_bed_shortage == 5

    assert restored.total_adjusted_staff_shortage == 6

    assert restored.total_equipment_shortage == 2

# ============================================================
# FINAL CAPACITY BOUNDARY TESTS
# ============================================================


@pytest.mark.parametrize(
    "scope",
    [
        "included_in_forecast",
        "additional_to_forecast",
    ],
)
def test_capacity_complete_zero_shortage(scope):

    import runpy
    from pathlib import Path

    helpers = runpy.run_path(
        str(
            Path(__file__).with_name(
                "test_emergency_agent_models.py"
            )
        )
    )

    evidence = helpers[
        "make_zero_shortage_evidence"
    ](scope)

    from agents.demo_staff_node import (
        build_demo_bed_agent,
        build_demo_staff_agent,
    )

    from agents.tools.equipment_resource_adapter import (
        EquipmentResourceAdapter,
    )

    from agents.tools.mock_equipment_provider import (
        MockEquipmentProvider,
    )

    emergency_agent = EmergencyAgent(
        bed_agent=build_demo_bed_agent(),
        staff_agent=build_demo_staff_agent(
            use_groq=False,
        ),
        equipment_resources=EquipmentResourceAdapter(
            MockEquipmentProvider()
        ),
    )

    with (
        patch.object(
            emergency_agent._bed_agent,
            "run",
            return_value=evidence.bed_result,
        ),
        patch.object(
            emergency_agent._staff_agent,
            "run",
            return_value=evidence.staff_result,
        ),
        patch.object(
            emergency_agent._equipment_resources,
            "get_equipment_snapshot",
            return_value=evidence.equipment_snapshot,
        ),
    ):

        final = invoke(
            emergency_agent,
            evidence.agent_input,
        )

    assessment = get_assessment(final)

    assert final["outcome"] == "no_shortage"

    assert final["errors"] == []

    assert assessment.adjusted_bed_shortage == 0

    assert assessment.total_adjusted_staff_shortage == 0

    assert assessment.total_equipment_shortage == 0

    assert assessment.shortage_dimensions == []

    assert assessment.optimization_required is False

    assert_no_execution(final)


@pytest.mark.parametrize(
    "field",
    [
        "event_id",
        "evidence_id",
        "context_id",
        "department_code",
    ],
)
def test_capacity_rejects_corrupted_provenance(
    agent,
    agent_input,
    field,
):

    original_assess = agent._capacity_assessor.assess

    def corrupted_assess(evidence):

        valid = original_assess(evidence)

        replacement = (
            "ER"
            if field == "department_code"
            else "INCORRECT-PROVENANCE"
        )

        return valid.model_copy(
            update={field: replacement}
        )

    with patch.object(
        agent._capacity_assessor,
        "assess",
        side_effect=corrupted_assess,
    ):

        final = invoke(agent, agent_input)

    assert final["outcome"] == "failed"

    assert final["assessment"] is None

    assert final["errors"][-1]["error_code"] == (
        "invalid_emergency_assessment"
    )

    assert_no_execution(final)


@pytest.mark.parametrize(
    "field",
    [
        "requirements_id",
        "source_reference",
    ],
)
def test_capacity_rejects_requirement_provenance(
    agent,
    agent_input,
    field,
):

    original_assess = agent._capacity_assessor.assess

    def corrupted_assess(evidence):

        valid = original_assess(evidence)

        payload = valid.model_dump(mode="python")

        previous = payload[field]

        replacement = "INCORRECT-REQUIREMENT-PROVENANCE"

        payload[field] = replacement

        if field == "requirements_id":

            payload["evidence_refs"] = [
                replacement if ref == previous else ref
                for ref in payload["evidence_refs"]
            ]

        return EmergencyCapacityAssessment.model_validate(
            payload
        )

    with patch.object(
        agent._capacity_assessor,
        "assess",
        side_effect=corrupted_assess,
    ):

        final = invoke(agent, agent_input)

    assert final["outcome"] == "failed"

    assert final["assessment"] is None

    assert final["errors"][-1]["error_code"] == (
        "invalid_emergency_assessment"
    )

    assert_no_execution(final)


def test_capacity_mixed_readiness_retryability(
    agent,
    agent_input,
):

    payload = agent_input.model_dump(mode="python")

    payload["context"]["demand_scope"] = "unknown"

    with patch.object(
        agent._bed_agent,
        "run",
        side_effect=ProviderUnavailableError(
            SECRET_DETAIL
        ),
    ):

        final = invoke(agent, payload)

    assert_capacity_blocked(
        final,
        "emergency_evidence_not_ready",
        "unknown_demand_scope",
    )

    assert "missing_bed_assessment" in (
        final["errors"][-1]["message"]
    )

    assert final["errors"][0]["retryable"] is True

    # Corrected input is required before retrying
    # can resolve all readiness failures.

    assert final["errors"][-1]["retryable"] is False

    assert SECRET_DETAIL not in str(final["errors"])

    assert SECRET_DETAIL not in str(final["traces"])


def test_capacity_stale_snapshot_retryability(
    agent,
    agent_input,
    dependencies,
):

    from datetime import timedelta

    snapshot = dependencies[
        "equipment_resources"
    ].get_equipment_snapshot("ICU")

    stale = snapshot.model_copy(
        update={
            "captured_at": (
                snapshot.captured_at
                - timedelta(minutes=10)
            )
        }
    )

    with patch.object(
        dependencies["equipment_resources"],
        "get_equipment_snapshot",
        return_value=stale,
    ):

        final = invoke(agent, agent_input)

    assert_capacity_blocked(
        final,
        "emergency_evidence_not_ready",
        "stale_resource_snapshot",
    )

    # Refreshing stale resource observations may
    # resolve the readiness failure.

    assert final["errors"][-1]["retryable"] is True


def test_capacity_stale_forecast_evidence(
    agent,
    agent_input,
):

    from datetime import timedelta

    from agents.core.emergency_models import (
        EmergencyEvidence,
    )

    final = invoke(agent, agent_input)

    evidence = EmergencyEvidence.model_validate(
        final["evidence"]
    )

    payload = evidence.model_dump(mode="python")

    bed = payload["bed_result"]

    old_time = (
        bed["snapshot"]["captured_at"]
        - timedelta(minutes=20)
    )

    bed["snapshot"]["captured_at"] = old_time

    bed["assessment"]["forecast_generated_at"] = (
        old_time + timedelta(seconds=1)
    )

    state = deepcopy(final)

    state["evidence"] = (
        EmergencyEvidence.model_validate(
            payload
        ).model_dump(mode="json")
    )

    update = agent.assess_capacity(state)

    assert_capacity_blocked(
        update,
        "emergency_evidence_not_ready",
        "stale_forecast_evidence",
    )

    assert "stale_resource_snapshot" in (
        update["errors"][-1]["message"]
    )

# ============================================================
# NESTED CHILD FAILURE TESTS
# ============================================================


@pytest.mark.parametrize(
    "resource",
    ["bed", "staff"],
)
@pytest.mark.parametrize(
    "exception_type,child_outcome,retryable",
    [
        (
            ProviderUnavailableError,
            "failed",
            True,
        ),
        (
            InvalidResourceDataError,
            "insufficient_data",
            False,
        ),
    ],
)
def test_nested_child_failure(
    agent,
    agent_input,
    resource,
    exception_type,
    child_outcome,
    retryable,
):

    child = (
        agent._bed_agent
        if resource == "bed"
        else agent._staff_agent
    )

    method = (
        "get_bed_snapshot"
        if resource == "bed"
        else "get_staff_snapshot"
    )

    with patch.object(
        child.resources,
        method,
        side_effect=exception_type(
            SECRET_DETAIL
        ),
    ):

        final = invoke(agent, agent_input)

    field = f"{resource}_result"

    issue = f"unusable_{resource}_result"

    assert_capacity_blocked(
        final,
        "emergency_evidence_not_ready",
        issue,
    )

    assert final[field] is not None

    evidence = get_evidence(final)

    result = getattr(evidence, field)

    assert result is not None

    assert result.outcome == child_outcome

    assert result.assessment is None

    assert result.errors

    assert all(
        error.retryable == retryable
        for error in result.errors
    )

    assert result.executable is False

    assert result.execution_performed is False

    other_field = (
        "staff_result"
        if resource == "bed"
        else "bed_result"
    )

    other_result = getattr(
        evidence,
        other_field,
    )

    assert other_result is not None

    assert other_result.assessment is not None

    assert evidence.equipment_snapshot is not None

    assert len(final["errors"]) == 2

    assert final["errors"][0]["error_code"] == issue

    assert final["errors"][0]["retryable"] is retryable

    assert final["errors"][-1]["retryable"] is retryable

    assert len(final["traces"]) == 5

    assert SECRET_DETAIL not in str(final)

    assert_no_execution(final)


@pytest.mark.parametrize(
    "bed_exception,staff_exception,retryable",
    [
        (
            ProviderUnavailableError,
            ProviderUnavailableError,
            True,
        ),
        (
            ProviderUnavailableError,
            InvalidResourceDataError,
            False,
        ),
        (
            InvalidResourceDataError,
            ProviderUnavailableError,
            False,
        ),
        (
            InvalidResourceDataError,
            InvalidResourceDataError,
            False,
        ),
    ],
)
def test_nested_dual_child_failure(
    agent,
    agent_input,
    bed_exception,
    staff_exception,
    retryable,
):

    with (
        patch.object(
            agent._bed_agent.resources,
            "get_bed_snapshot",
            side_effect=bed_exception(
                SECRET_DETAIL
            ),
        ),
        patch.object(
            agent._staff_agent.resources,
            "get_staff_snapshot",
            side_effect=staff_exception(
                SECRET_DETAIL
            ),
        ),
    ):

        final = invoke(agent, agent_input)

    assert_capacity_blocked(
        final,
        "emergency_evidence_not_ready",
        "unusable_bed_result",
    )

    assert "unusable_staff_result" in (
        final["errors"][-1]["message"]
    )

    evidence = get_evidence(final)

    assert evidence.bed_result is not None

    assert evidence.staff_result is not None

    assert evidence.bed_result.assessment is None

    assert evidence.staff_result.assessment is None

    assert evidence.equipment_snapshot is not None

    assert [
        error["error_code"]
        for error in final["errors"]
    ] == [
        "unusable_bed_result",
        "unusable_staff_result",
        "emergency_evidence_not_ready",
    ]

    assert final["errors"][-1]["retryable"] is retryable

    assert len(final["traces"]) == 5

    assert SECRET_DETAIL not in str(final)

    assert_no_execution(final)


@pytest.mark.parametrize(
    "resource",
    ["bed", "staff"],
)
def test_nested_child_failure_recovery(
    agent,
    agent_input,
    resource,
):

    child = (
        agent._bed_agent
        if resource == "bed"
        else agent._staff_agent
    )

    method = (
        "get_bed_snapshot"
        if resource == "bed"
        else "get_staff_snapshot"
    )

    with patch.object(
        child.resources,
        method,
        side_effect=ProviderUnavailableError(
            SECRET_DETAIL
        ),
    ):

        failed = invoke(agent, agent_input)

    recovered = invoke(agent, agent_input)

    assert_capacity_blocked(
        failed,
        "emergency_evidence_not_ready",
        f"unusable_{resource}_result",
    )

    assert failed["errors"][-1]["retryable"] is True

    assert recovered["outcome"] == "shortage_detected"

    assert recovered["errors"] == []

    assessment = get_assessment(recovered)

    assert assessment.adjusted_bed_shortage == 5

    assert assessment.total_adjusted_staff_shortage == 6

    assert assessment.total_equipment_shortage == 2

    assert failed["run_id"] != recovered["run_id"]

    assert (
        failed["evidence"]["evidence_id"]
        != recovered["evidence"]["evidence_id"]
    )

    assert_no_execution(failed)

    assert_no_execution(recovered)


@pytest.mark.parametrize(
    "resource",
    ["bed", "staff"],
)
def test_nested_mixed_child_error_retryability(
    agent,
    agent_input,
    resource,
):

    from agents.core.models import WorkflowError

    from agents.core.staff_agent_models import (
        StaffAgentInput,
    )

    child = (
        agent._bed_agent
        if resource == "bed"
        else agent._staff_agent
    )

    method = (
        "get_bed_snapshot"
        if resource == "bed"
        else "get_staff_snapshot"
    )

    child_input = (
        agent_input.event
        if resource == "bed"
        else StaffAgentInput(
            event=agent_input.event,
            shift=agent_input.shift,
        )
    )

    # Generate a genuine retryable child failure.

    with patch.object(
        child.resources,
        method,
        side_effect=ProviderUnavailableError(
            SECRET_DETAIL
        ),
    ):

        result = child.run(child_input)

    assert result.outcome == "failed"

    assert result.errors

    assert all(
        error.retryable
        for error in result.errors
    )

    # Add a second, non-retryable error to exercise
    # the mixed-error aggregation boundary.

    permanent_error = WorkflowError(
        error_code="invalid_resource_data",
        message="Synthetic permanent validation failure.",
        agent_name=result.agent_name,
        retryable=False,
    )

    payload = result.model_dump(mode="python")

    payload["errors"].append(
        permanent_error.model_dump(
            mode="python"
        )
    )

    mixed_result = type(result).model_validate(
        payload
    )

    assert any(
        error.retryable
        for error in mixed_result.errors
    )

    assert not all(
        error.retryable
        for error in mixed_result.errors
    )

    with patch.object(
        child,
        "run",
        return_value=mixed_result,
    ):

        final = invoke(agent, agent_input)

    assert_capacity_blocked(
        final,
        "emergency_evidence_not_ready",
        f"unusable_{resource}_result",
    )

    evidence = get_evidence(final)

    retained = getattr(
        evidence,
        f"{resource}_result",
    )

    assert retained is not None

    assert len(retained.errors) == len(
        mixed_result.errors
    )

    # Retrying cannot resolve every child error.

    assert final["errors"][0]["retryable"] is False

    assert final["errors"][-1]["retryable"] is False

    assert SECRET_DETAIL not in str(final)

    assert_no_execution(final)
