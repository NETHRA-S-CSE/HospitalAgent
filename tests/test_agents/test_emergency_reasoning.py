"""Regression tests for deterministic emergency reasoning."""

import runpy

from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pytest

from pydantic import ValidationError

from agents.emergency_agent import EmergencyAgent

from agents.core.emergency_agent_models import (
    EmergencyReasoning,
    OUTCOME_RECOMMENDATIONS,
)

from agents.core.emergency_models import (
    EmergencyEvidence,
)

from agents.core.emergency_capacity_models import (
    EmergencyCapacityAssessment,
)

from agents.core.exceptions import (
    InvalidResourceDataError,
    ProviderUnavailableError,
)


HELPERS = runpy.run_path(
    str(
        Path(__file__).with_name(
            "test_emergency_agent.py"
        )
    )
)

MODEL_HELPERS = runpy.run_path(
    str(
        Path(__file__).with_name(
            "test_emergency_agent_models.py"
        )
    )
)

SECRET_DETAIL = "PRIVATE-REASONING-TEST-DETAIL"


@pytest.fixture
def agent():

    dependencies = HELPERS[
        "dependencies"
    ].__wrapped__()

    return EmergencyAgent(**dependencies)


@pytest.fixture
def agent_input():

    return HELPERS[
        "agent_input"
    ].__wrapped__()


def invoke_capacity(agent, agent_input):

    return HELPERS["invoke"](
        agent,
        agent_input,
    )


@pytest.fixture
def successful_state(agent, agent_input):

    return invoke_capacity(
        agent,
        agent_input,
    )


@pytest.fixture
def blocked_state(agent, agent_input):

    with patch.object(
        agent._bed_agent.resources,
        "get_bed_snapshot",
        side_effect=ProviderUnavailableError(
            SECRET_DETAIL
        ),
    ):

        return invoke_capacity(
            agent,
            agent_input,
        )


@pytest.fixture
def failed_state(agent, agent_input):

    with patch.object(
        agent._capacity_assessor,
        "assess",
        side_effect=ProviderUnavailableError(
            SECRET_DETAIL
        ),
    ):

        return invoke_capacity(
            agent,
            agent_input,
        )


def generate(agent, state):

    original = deepcopy(state)

    update = agent.generate_reasoning(state)

    assert state == original

    assert set(update) == {
        "reasoning",
        "reasoning_source",
        "traces",
    }

    assert update["reasoning_source"] == (
        "deterministic_fallback"
    )

    assert update["traces"][:-1] == (
        state["traces"]
    )

    assert update["traces"][-1]["activity"] == (
        "deterministic_reasoning_generated"
    )

    reasoning = EmergencyReasoning.model_validate(
        update["reasoning"]
    )

    assert reasoning.outcome == state["outcome"]

    assert reasoning.recommendation == (
        OUTCOME_RECOMMENDATIONS[
            reasoning.outcome
        ]
    )

    assert len(reasoning.evidence_refs) == len(
        set(reasoning.evidence_refs)
    )

    return reasoning


def shortage_counts(reasoning):

    return (
        reasoning.projected_bed_shortage,
        reasoning.projected_staff_shortage,
        reasoning.projected_equipment_shortage,
    )


# ============================================================
# SUCCESSFUL REASONING
# ============================================================


@pytest.mark.parametrize(
    "scope,expected",
    [
        ("additional_to_forecast", (5, 6, 2)),
        ("included_in_forecast", (2, 3, 2)),
    ],
)
def test_reasoning_shortage_counts(
    agent,
    agent_input,
    scope,
    expected,
):

    payload = agent_input.model_dump(
        mode="python"
    )

    payload["context"]["demand_scope"] = scope

    state = invoke_capacity(agent, payload)

    reasoning = generate(agent, state)

    assert reasoning.outcome == "shortage_detected"

    assert shortage_counts(reasoning) == expected

    assert reasoning.shortage_dimensions == [
        "beds",
        "staff",
        "equipment",
    ]

    assert reasoning.recommendation == (
        "request_optimization"
    )


@pytest.mark.parametrize(
    "scope",
    [
        "included_in_forecast",
        "additional_to_forecast",
    ],
)
def test_reasoning_zero_shortage(
    agent,
    scope,
):

    evidence = MODEL_HELPERS[
        "make_zero_shortage_evidence"
    ](scope)

    with (
        patch.object(
            agent._bed_agent,
            "run",
            return_value=evidence.bed_result,
        ),
        patch.object(
            agent._staff_agent,
            "run",
            return_value=evidence.staff_result,
        ),
        patch.object(
            agent._equipment_resources,
            "get_equipment_snapshot",
            return_value=evidence.equipment_snapshot,
        ),
    ):

        state = invoke_capacity(
            agent,
            evidence.agent_input,
        )

    reasoning = generate(agent, state)

    assert reasoning.outcome == "no_shortage"

    assert shortage_counts(reasoning) == (
        0, 0, 0
    )

    assert reasoning.shortage_dimensions == []

    assert reasoning.recommendation == (
        "continue_monitoring"
    )


def test_reasoning_department_and_shift(
    agent,
    successful_state,
):

    reasoning = generate(
        agent,
        successful_state,
    )

    assert reasoning.department_code == "ICU"

    assert reasoning.shift == "day"


def test_reasoning_zero_equipment_demand(
    agent,
    agent_input,
):

    payload = agent_input.model_dump(
        mode="python"
    )

    payload["context"]["resource_requirements"][
        "equipment_requirements"
    ] = []

    state = invoke_capacity(agent, payload)

    reasoning = generate(agent, state)

    assert shortage_counts(reasoning) == (
        5, 6, 0
    )

    assert reasoning.shortage_dimensions == [
        "beds",
        "staff",
    ]


# ============================================================
# UNSUCCESSFUL REASONING
# ============================================================


@pytest.mark.parametrize(
    "fixture_name,outcome,recommendation",
    [
        (
            "blocked_state",
            "insufficient_data",
            "retrieve_missing_evidence",
        ),
        (
            "failed_state",
            "failed",
            "retry_analysis",
        ),
    ],
)
def test_reasoning_unknown_counts(
    agent,
    request,
    fixture_name,
    outcome,
    recommendation,
):

    state = request.getfixturevalue(
        fixture_name
    )

    reasoning = generate(agent, state)

    assert reasoning.outcome == outcome

    assert shortage_counts(reasoning) == (
        None, None, None
    )

    assert reasoning.shortage_dimensions == []

    assert reasoning.recommendation == (
        recommendation
    )

    assert SECRET_DETAIL not in (
        reasoning.model_dump_json()
    )


@pytest.mark.parametrize(
    "include_requirements",
    [True, False],
)
def test_reasoning_without_combined_evidence(
    agent,
    agent_input,
    include_requirements,
):

    payload = agent_input.model_dump(
        mode="python"
    )

    if not include_requirements:

        payload["context"][
            "resource_requirements"
        ] = None

    state = agent.create_initial_state(
        payload
    )

    state.update(
        agent.assess_capacity(state)
    )

    reasoning = generate(agent, state)

    assert reasoning.outcome == (
        "insufficient_data"
    )

    assert shortage_counts(reasoning) == (
        None, None, None
    )

    expected_refs = [
        agent_input.context.context_id
    ]

    if include_requirements:

        expected_refs.append(
            agent_input.context
            .resource_requirements
            .requirements_id
        )

    assert reasoning.evidence_refs == (
        expected_refs
    )


# ============================================================
# EVIDENCE PROVENANCE
# ============================================================


def test_reasoning_complete_evidence_chain(
    agent,
    successful_state,
):

    evidence = EmergencyEvidence.model_validate(
        successful_state["evidence"]
    )

    assessment = (
        EmergencyCapacityAssessment.model_validate(
            successful_state["assessment"]
        )
    )

    reasoning = generate(
        agent,
        successful_state,
    )

    assert reasoning.evidence_refs == [
        evidence.evidence_id,
        *evidence.collect_evidence_refs(),
        assessment.readiness_id,
        assessment.resolution_id,
        assessment.assessment_id,
    ]


@pytest.mark.parametrize(
    "fixture_name",
    ["blocked_state", "failed_state"],
)
def test_reasoning_partial_evidence_chain(
    agent,
    request,
    fixture_name,
):

    state = request.getfixturevalue(
        fixture_name
    )

    evidence = EmergencyEvidence.model_validate(
        state["evidence"]
    )

    reasoning = generate(agent, state)

    assert reasoning.evidence_refs == [
        evidence.evidence_id,
        *evidence.collect_evidence_refs(),
    ]


# ============================================================
# INVALID INTERNAL STATES
# ============================================================


@pytest.mark.parametrize(
    "field",
    ["assessment", "evidence"],
)
def test_reasoning_rejects_missing_success_evidence(
    agent,
    successful_state,
    field,
):

    state = deepcopy(successful_state)

    state[field] = None

    with pytest.raises(
        InvalidResourceDataError,
        match="requires assessment and evidence",
    ):

        agent.generate_reasoning(state)


def test_reasoning_rejects_wrong_outcome(
    agent,
    successful_state,
):

    state = deepcopy(successful_state)

    state["outcome"] = "no_shortage"

    with pytest.raises(
        InvalidResourceDataError,
        match="contradicts assessment",
    ):

        agent.generate_reasoning(state)


def test_reasoning_rejects_unsupported_outcome(
    agent,
    successful_state,
):

    state = deepcopy(successful_state)

    state["outcome"] = "unknown_outcome"

    with pytest.raises(
        InvalidResourceDataError,
        match="Unsupported emergency reasoning outcome",
    ):

        agent.generate_reasoning(state)


@pytest.mark.parametrize(
    "outcome",
    ["insufficient_data", "failed"],
)
def test_reasoning_rejects_unsuccessful_assessment(
    agent,
    successful_state,
    outcome,
):

    state = deepcopy(successful_state)

    state["outcome"] = outcome

    with pytest.raises(
        InvalidResourceDataError,
        match="cannot claim a capacity assessment",
    ):

        agent.generate_reasoning(state)


@pytest.mark.parametrize(
    "fixture_name",
    ["blocked_state", "failed_state"],
)
def test_reasoning_requires_structured_errors(
    agent,
    request,
    fixture_name,
):

    state = request.getfixturevalue(
        fixture_name
    )

    state["errors"] = []

    with pytest.raises(
        InvalidResourceDataError,
        match="requires structured errors",
    ):

        agent.generate_reasoning(state)


def test_reasoning_rejects_evidence_context_mismatch(
    agent,
    successful_state,
):

    state = deepcopy(successful_state)

    state["agent_input"]["context"][
        "context_id"
    ] = "WRONG-CONTEXT-ID"

    with pytest.raises(
        InvalidResourceDataError,
        match="evidence context mismatch",
    ):

        agent.generate_reasoning(state)


@pytest.mark.parametrize(
    "field",
    [
        "evidence_id",
        "event_id",
        "context_id",
        "department_code",
        "source_reference",
    ],
)
def test_reasoning_rejects_assessment_provenance(
    agent,
    successful_state,
    field,
):

    state = deepcopy(successful_state)

    state["assessment"][field] = (
        "ER"
        if field == "department_code"
        else "WRONG-PROVENANCE"
    )

    with pytest.raises(
        (
            InvalidResourceDataError,
            ValidationError,
        ),
    ):

        agent.generate_reasoning(state)


def test_reasoning_rejects_malformed_assessment(
    agent,
    successful_state,
):

    state = deepcopy(successful_state)

    state["assessment"] = {}

    with pytest.raises(ValidationError):

        agent.generate_reasoning(state)


def test_reasoning_rejects_malformed_evidence(
    agent,
    successful_state,
):

    state = deepcopy(successful_state)

    state["evidence"] = {}

    with pytest.raises(ValidationError):

        agent.generate_reasoning(state)


# ============================================================
# SERIALIZATION AND ISOLATION
# ============================================================


@pytest.mark.parametrize(
    "fixture_name",
    [
        "successful_state",
        "blocked_state",
        "failed_state",
    ],
)
def test_reasoning_json_roundtrip(
    agent,
    request,
    fixture_name,
):

    state = request.getfixturevalue(
        fixture_name
    )

    reasoning = generate(agent, state)

    restored = (
        EmergencyReasoning.model_validate_json(
            reasoning.model_dump_json()
        )
    )

    assert restored == reasoning


def test_reasoning_repeatability(
    agent,
    successful_state,
):

    first = generate(
        agent,
        successful_state,
    )

    second = generate(
        agent,
        successful_state,
    )

    assert first == second


def test_reasoning_does_not_recompute_capacity(
    agent,
    successful_state,
):

    with patch.object(
        agent._capacity_assessor,
        "assess",
        side_effect=AssertionError(
            "Reasoning must not recalculate capacity."
        ),
    ) as assessor:

        reasoning = generate(
            agent,
            successful_state,
        )

    assessor.assert_not_called()

    assert shortage_counts(reasoning) == (
        5, 6, 2
    )


def test_reasoning_does_not_recollect_resources(
    agent,
    successful_state,
):

    with (
        patch.object(
            agent._bed_agent,
            "run",
        ) as bed,
        patch.object(
            agent._staff_agent,
            "run",
        ) as staff,
        patch.object(
            agent._equipment_resources,
            "get_equipment_snapshot",
        ) as equipment,
    ):

        generate(
            agent,
            successful_state,
        )

    bed.assert_not_called()

    staff.assert_not_called()

    equipment.assert_not_called()

# ============================================================
# REASONING GRAPH INTEGRATION TESTS
# ============================================================


def invoke_reasoning_graph(agent, agent_input):

    initial = agent.create_initial_state(
        agent_input
    )

    original = deepcopy(initial)

    final = agent.graph.invoke(
        initial,
        config={"recursion_limit": 12},
        interrupt_after=["generate_reasoning"],
    )

    assert initial == original

    assert final["run_id"] == initial["run_id"]

    assert final["agent_input"] == (
        initial["agent_input"]
    )

    assert final["reasoning_source"] == (
        "deterministic_fallback"
    )

    assert final["traces"][-1]["activity"] == (
        "deterministic_reasoning_generated"
    )

    assert sum(
        trace["activity"]
        == "deterministic_reasoning_generated"
        for trace in final["traces"]
    ) == 1

    assert "finding" not in final

    assert "result" not in final

    reasoning = EmergencyReasoning.model_validate(
        final["reasoning"]
    )

    assert reasoning.outcome == final["outcome"]

    assert reasoning.recommendation == (
        OUTCOME_RECOMMENDATIONS[
            final["outcome"]
        ]
    )

    if final.get("evidence") is not None:

        evidence = EmergencyEvidence.model_validate(
            final["evidence"]
        )

        assert evidence.synthetic_only is True

        assert evidence.execution_performed is False

    return final, reasoning


@pytest.mark.parametrize(
    "scope,expected",
    [
        (
            "additional_to_forecast",
            (5, 6, 2),
        ),
        (
            "included_in_forecast",
            (2, 3, 2),
        ),
    ],
)
def test_reasoning_graph_shortage(
    agent,
    agent_input,
    scope,
    expected,
):

    payload = agent_input.model_dump(
        mode="python"
    )

    payload["context"]["demand_scope"] = scope

    final, reasoning = invoke_reasoning_graph(
        agent,
        payload,
    )

    assert final["outcome"] == (
        "shortage_detected"
    )

    assert final["errors"] == []

    assert final["assessment"] is not None

    assert shortage_counts(reasoning) == expected

    assert reasoning.recommendation == (
        "request_optimization"
    )

    assert len(final["traces"]) == 6


@pytest.mark.parametrize(
    "scope",
    [
        "included_in_forecast",
        "additional_to_forecast",
    ],
)
def test_reasoning_graph_no_shortage(
    agent,
    scope,
):

    evidence = MODEL_HELPERS[
        "make_zero_shortage_evidence"
    ](scope)

    with (
        patch.object(
            agent._bed_agent,
            "run",
            return_value=evidence.bed_result,
        ),
        patch.object(
            agent._staff_agent,
            "run",
            return_value=evidence.staff_result,
        ),
        patch.object(
            agent._equipment_resources,
            "get_equipment_snapshot",
            return_value=evidence.equipment_snapshot,
        ),
    ):

        final, reasoning = invoke_reasoning_graph(
            agent,
            evidence.agent_input,
        )

    assert final["outcome"] == "no_shortage"

    assert final["errors"] == []

    assert shortage_counts(reasoning) == (
        0, 0, 0
    )

    assert reasoning.shortage_dimensions == []

    assert reasoning.recommendation == (
        "continue_monitoring"
    )


@pytest.mark.parametrize(
    "resource",
    ["bed", "staff", "equipment"],
)
def test_reasoning_graph_missing_evidence(
    agent,
    agent_input,
    resource,
):

    if resource == "bed":

        dependency = agent._bed_agent.resources

        method = "get_bed_snapshot"

    elif resource == "staff":

        dependency = agent._staff_agent.resources

        method = "get_staff_snapshot"

    else:

        dependency = agent._equipment_resources

        method = "get_equipment_snapshot"

    with patch.object(
        dependency,
        method,
        side_effect=ProviderUnavailableError(
            SECRET_DETAIL
        ),
    ):

        final, reasoning = invoke_reasoning_graph(
            agent,
            agent_input,
        )

    assert final["outcome"] == (
        "insufficient_data"
    )

    assert final["assessment"] is None

    assert final["errors"]

    assert shortage_counts(reasoning) == (
        None, None, None
    )

    assert reasoning.shortage_dimensions == []

    assert reasoning.recommendation == (
        "retrieve_missing_evidence"
    )

    assert SECRET_DETAIL not in str(final)


def test_reasoning_graph_assessor_failure(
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

        final, reasoning = invoke_reasoning_graph(
            agent,
            agent_input,
        )

    assert final["outcome"] == "failed"

    assert final["assessment"] is None

    assert final["errors"]

    assert shortage_counts(reasoning) == (
        None, None, None
    )

    assert reasoning.recommendation == (
        "retry_analysis"
    )

    assert SECRET_DETAIL not in str(final)


def test_reasoning_graph_capacity_called_once(
    agent,
    agent_input,
):

    with patch.object(
        agent._capacity_assessor,
        "assess",
        wraps=agent._capacity_assessor.assess,
    ) as assessor:

        final, reasoning = invoke_reasoning_graph(
            agent,
            agent_input,
        )

    assessor.assert_called_once()

    assert final["outcome"] == (
        "shortage_detected"
    )

    assert shortage_counts(reasoning) == (
        5, 6, 2
    )


def test_reasoning_graph_resource_collection_once(
    agent,
    agent_input,
):

    with (
        patch.object(
            agent._bed_agent,
            "run",
            wraps=agent._bed_agent.run,
        ) as bed,
        patch.object(
            agent._staff_agent,
            "run",
            wraps=agent._staff_agent.run,
        ) as staff,
        patch.object(
            agent._equipment_resources,
            "get_equipment_snapshot",
            wraps=(
                agent._equipment_resources
                .get_equipment_snapshot
            ),
        ) as equipment,
    ):

        invoke_reasoning_graph(
            agent,
            agent_input,
        )

    bed.assert_called_once()

    staff.assert_called_once()

    equipment.assert_called_once()


def test_reasoning_graph_capacity_boundary_preserved(
    agent,
    agent_input,
):

    state = invoke_capacity(
        agent,
        agent_input,
    )

    assert state["assessment"] is not None

    assert state["outcome"] == (
        "shortage_detected"
    )

    assert "reasoning" not in state

    assert "reasoning_source" not in state

    assert len(state["traces"]) == 5


def test_reasoning_graph_matches_independent_reasoning(
    agent,
    agent_input,
):

    final, reasoning = invoke_reasoning_graph(
        agent,
        agent_input,
    )

    independent = EmergencyReasoning.model_validate(
        agent.generate_reasoning(final)["reasoning"]
    )

    assert independent == reasoning


def test_reasoning_graph_recovery(
    agent,
    agent_input,
):

    with patch.object(
        agent._bed_agent.resources,
        "get_bed_snapshot",
        side_effect=ProviderUnavailableError(
            SECRET_DETAIL
        ),
    ):

        blocked, blocked_reasoning = (
            invoke_reasoning_graph(
                agent,
                agent_input,
            )
        )

    recovered, recovered_reasoning = (
        invoke_reasoning_graph(
            agent,
            agent_input,
        )
    )

    assert blocked_reasoning.outcome == (
        "insufficient_data"
    )

    assert recovered_reasoning.outcome == (
        "shortage_detected"
    )

    assert shortage_counts(blocked_reasoning) == (
        None, None, None
    )

    assert shortage_counts(recovered_reasoning) == (
        5, 6, 2
    )

    assert recovered["errors"] == []

    assert blocked["run_id"] != (
        recovered["run_id"]
    )

    assert (
        blocked["evidence"]["evidence_id"]
        != recovered["evidence"]["evidence_id"]
    )


def test_reasoning_graph_node_registered(
    agent,
):

    graph = agent.graph.get_graph()

    assert "assess_capacity" in graph.nodes

    assert "generate_reasoning" in graph.nodes

    assert "generate_finding" in graph.nodes

    assert "finalize_result" in graph.nodes

    edges = {
        (edge.source, edge.target)
        for edge in graph.edges
    }

    assert (
        "assess_capacity",
        "generate_reasoning",
    ) in edges

    assert (
        "generate_reasoning",
        "generate_finding",
    ) in edges

    assert (
        "generate_finding",
        "finalize_result",
    ) in edges

    assert (
        "finalize_result",
        "__end__",
    ) in edges
