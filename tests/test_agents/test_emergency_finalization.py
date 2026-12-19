"""Permanent finalization and public-run tests for the Emergency Agent."""

import runpy
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from agents.emergency_agent import EmergencyAgent
from agents.core.emergency_agent_models import EmergencyAgentResult
from agents.core.enums import AgentName, FindingSeverity, FindingStatus
from agents.core.exceptions import ProviderUnavailableError


HELPERS = runpy.run_path(
    str(Path(__file__).with_name("test_emergency_agent.py"))
)
MODEL_HELPERS = runpy.run_path(
    str(Path(__file__).with_name("test_emergency_agent_models.py"))
)


@pytest.fixture
def agent():
    return EmergencyAgent(**HELPERS["dependencies"].__wrapped__())


@pytest.fixture
def agent_input():
    return HELPERS["agent_input"].__wrapped__()


def test_run_returns_validated_additional_demand_result(agent, agent_input):
    result = agent.run(agent_input)

    assert isinstance(result, EmergencyAgentResult)
    assert result.run_id
    assert result.outcome == "shortage_detected"
    assert (
        result.reasoning.projected_bed_shortage,
        result.reasoning.projected_staff_shortage,
        result.reasoning.projected_equipment_shortage,
    ) == (5, 6, 2)
    assert result.reasoning.recommendation == "request_optimization"
    assert result.reasoning_source == "deterministic_fallback"
    assert result.finding.status == FindingStatus.SUCCESS
    assert result.finding.severity == FindingSeverity.WARNING
    assert result.errors == []


@pytest.mark.parametrize(
    "scope,expected",
    [
        ("included_in_forecast", (2, 3, 2)),
        ("additional_to_forecast", (5, 6, 2)),
    ],
)
def test_run_supported_demand_scopes(agent, agent_input, scope, expected):
    payload = agent_input.model_dump(mode="python")
    payload["context"]["demand_scope"] = scope

    result = agent.run(payload)

    assert result.outcome == "shortage_detected"
    assert (
        result.reasoning.projected_bed_shortage,
        result.reasoning.projected_staff_shortage,
        result.reasoning.projected_equipment_shortage,
    ) == expected


@pytest.mark.parametrize(
    "scope",
    ["included_in_forecast", "additional_to_forecast"],
)
def test_run_zero_shortage(agent, scope):
    evidence = MODEL_HELPERS["make_zero_shortage_evidence"](scope)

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
        result = agent.run(evidence.agent_input)

    assert result.outcome == "no_shortage"
    assert (
        result.reasoning.projected_bed_shortage,
        result.reasoning.projected_staff_shortage,
        result.reasoning.projected_equipment_shortage,
    ) == (0, 0, 0)
    assert result.finding.status == FindingStatus.SUCCESS
    assert result.finding.severity == FindingSeverity.INFO
    assert result.reasoning.recommendation == "continue_monitoring"


@pytest.mark.parametrize("resource", ["bed", "staff", "equipment"])
def test_run_missing_resource_evidence(agent, agent_input, resource):
    mapping = {
        "bed": (
            patch.object,
            agent._bed_agent,
            "run",
            ProviderUnavailableError("PRIVATE-BED-DETAIL"),
        ),
        "staff": (
            patch.object,
            agent._staff_agent,
            "run",
            ProviderUnavailableError("PRIVATE-STAFF-DETAIL"),
        ),
        "equipment": (
            patch.object,
            agent._equipment_resources,
            "get_equipment_snapshot",
            ProviderUnavailableError("PRIVATE-EQUIPMENT-DETAIL"),
        ),
    }
    _, target, method, exception = mapping[resource]

    with patch.object(target, method, side_effect=exception):
        result = agent.run(agent_input)

    assert result.outcome == "insufficient_data"
    assert result.assessment is None
    assert (
        result.reasoning.projected_bed_shortage,
        result.reasoning.projected_staff_shortage,
        result.reasoning.projected_equipment_shortage,
    ) == (None, None, None)
    assert result.finding.status == FindingStatus.INSUFFICIENT_DATA
    assert result.reasoning.recommendation == "retrieve_missing_evidence"
    assert result.errors
    assert "PRIVATE-" not in result.model_dump_json()


def test_run_assessment_provider_failure(agent, agent_input):
    with patch.object(
        agent._capacity_assessor,
        "assess",
        side_effect=ProviderUnavailableError("PRIVATE-ASSESSOR-DETAIL"),
    ):
        result = agent.run(agent_input)

    assert result.outcome == "failed"
    assert result.assessment is None
    assert result.finding.status == FindingStatus.FAILED
    assert result.reasoning.recommendation == "retry_analysis"
    assert result.errors[0].retryable is True
    assert "PRIVATE-" not in result.model_dump_json()


def test_run_preserves_mandatory_safety_flags(agent, agent_input):
    result = agent.run(agent_input)

    assert result.synthetic_only is True
    assert result.executable is False
    assert result.execution_performed is False
    assert result.optimization_performed is False
    assert result.resource_change_requires_approval is True
    assert result.backend_revalidation_required is True


def test_run_does_not_mutate_dictionary_input(agent, agent_input):
    payload = agent_input.model_dump(mode="python")
    original = deepcopy(payload)

    result = agent.run(payload)

    assert payload == original
    assert result.agent_input.event.department_code == "ICU"


def test_json_roundtrip_preserves_result(agent, agent_input):
    result = agent.run(agent_input)
    restored = EmergencyAgentResult.model_validate_json(
        result.model_dump_json()
    )

    assert restored == result


def test_repeated_runs_have_independent_ids(agent, agent_input):
    first = agent.run(agent_input)
    second = agent.run(agent_input)

    assert first.run_id != second.run_id
    assert first.evidence.evidence_id != second.evidence.evidence_id


def test_recovery_after_temporary_provider_failure(agent, agent_input):
    with patch.object(
        agent._capacity_assessor,
        "assess",
        side_effect=ProviderUnavailableError("temporary"),
    ):
        failed = agent.run(agent_input)

    recovered = agent.run(agent_input)

    assert failed.outcome == "failed"
    assert failed.assessment is None
    assert recovered.outcome == "shortage_detected"
    assert recovered.assessment is not None


def test_capacity_and_resource_providers_invoked_once(agent, agent_input):
    with (
        patch.object(
            agent._capacity_assessor,
            "assess",
            wraps=agent._capacity_assessor.assess,
        ) as assessor,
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
            wraps=agent._equipment_resources.get_equipment_snapshot,
        ) as equipment,
    ):
        result = agent.run(agent_input)

    assert result.outcome == "shortage_detected"
    assessor.assert_called_once()
    bed.assert_called_once()
    staff.assert_called_once()
    equipment.assert_called_once()


def test_complete_graph_trace_and_node_topology(agent, agent_input):
    result = agent.run(agent_input)
    activities = [trace.activity for trace in result.traces]

    assert activities == [
        "bed_evidence_collected",
        "staff_evidence_collected",
        "equipment_evidence_collected",
        "evidence_assembled",
        "capacity_assessed",
        "deterministic_reasoning_generated",
        "finding_generated",
        "result_finalized",
    ]

    graph = agent.graph.get_graph()
    edges = {(edge.source, edge.target) for edge in graph.edges}
    assert ("generate_reasoning", "generate_finding") in edges
    assert ("generate_finding", "finalize_result") in edges
    assert ("finalize_result", "__end__") in edges


@pytest.mark.parametrize(
    "field,value",
    [
        ("finding_status", "incorrect"),
        ("finding_agent", "bed_agent"),
        ("safety", "executable"),
        ("assessment_provenance", "wrong_evidence"),
        ("reasoning_counts", "wrong_counts"),
        ("assessment_missing", "missing"),
        ("evidence_refs", "wrong_refs"),
    ],
)
def test_result_validation_rejects_inconsistent_payload(
    agent,
    agent_input,
    field,
    value,
):
    result = agent.run(agent_input)
    payload = result.model_dump(mode="python")

    if field == "finding_status":
        payload["finding"]["status"] = "failed"
    elif field == "finding_agent":
        payload["finding"]["agent_name"] = AgentName.BED
    elif field == "safety":
        payload["executable"] = True
    elif field == "assessment_provenance":
        payload["assessment"]["evidence_id"] = "wrong-evidence"
    elif field == "reasoning_counts":
        payload["reasoning"]["projected_bed_shortage"] = 99
    elif field == "assessment_missing":
        payload["assessment"] = None
    else:
        payload["finding"]["evidence_refs"] = ["wrong-reference"]

    with pytest.raises(ValidationError):
        EmergencyAgentResult.model_validate(payload)
