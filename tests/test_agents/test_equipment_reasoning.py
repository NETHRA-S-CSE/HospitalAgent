"""Offline structured reasoning and privacy tests."""

import json
from unittest.mock import Mock, patch

import pytest
from groq import GroqError
from httpx import ReadTimeout
from langchain_core.exceptions import OutputParserException
from pydantic import ValidationError

from agents.core.equipment_result import EquipmentAgentResult
from agents.demo_equipment_node import build_demo_equipment_agent, demo_input
from agents.tools.equipment_reasoning_provider import EquipmentResponse, GroqEquipmentReasoningProvider
from agents.tools.reasoning_policy import local_evidence_collection


def acknowledge(payload):
    return {k: v for k, v in payload.items() if k != "synthetic_only"}


def test_exact_allowlist_and_reference_restoration():
    agent = build_demo_equipment_agent()
    agent.reasoning_provider = GroqEquipmentReasoningProvider()
    data = demo_input().model_dump(mode="json")
    data["event"].update(description="PRIVATE", event_id="PRIVATE-EVENT")
    data["context"]["requirements_id"] = "PRIVATE-REF"
    with patch("agents.tools.equipment_reasoning_provider.get_llm") as factory:
        structured = factory.return_value.with_structured_output
        invoke = structured.return_value.invoke
        invoke.side_effect = lambda msgs: EquipmentResponse(**acknowledge(json.loads(msgs[1].content)))
        result = agent.run(data)
        structured.assert_called_once_with(EquipmentResponse, method="json_schema")
        messages, = invoke.call_args.args
    assert all(token not in str(messages) for token in ("PRIVATE", "EQ-", "Mechanical", "Multi-Parameter"))
    assert json.loads(messages[1].content) == {
        "synthetic_only": True, "department_code": "ICU", "outcome": "shortage_detected",
        "recommendation": "review_shortage", "projected_equipment_shortage": 3,
        "shortages": {"ventilator": 1, "patient_monitor": 2},
        "evidence_refs": ["EVIDENCE-001", "EVIDENCE-002"],
    }
    assert result.reasoning_source == "groq"
    assert result.reasoning.evidence_refs == ("PRIVATE-REF", result.observation.snapshot.snapshot_id)


@pytest.mark.parametrize("change", [
    {"shortages": {"ventilator": 2, "patient_monitor": 1}},
    {"shortages": {"ventilator": 1, "wheelchair": 2}}, {"shortages": {"unknown": 3}},
    {"projected_equipment_shortage": 5}, {"projected_equipment_shortage": True},
    {"department_code": "ER"}, {"recommendation": "execute"}, {"asset_tag": "PRIVATE"},
    {"outcome": "no_shortage"}, {"evidence_refs": ["EVIDENCE-002", "EVIDENCE-001"]},
    {"evidence_refs": ["PRIVATE"]},
])
def test_mutating_provider_cannot_override(change):
    agent = build_demo_equipment_agent()
    agent.reasoning_provider = Mock()

    def mutate(payload):
        payload.update(change)
        return acknowledge(payload)

    agent.reasoning_provider.reason.side_effect = mutate
    result = agent.run(demo_input())
    assert result.reasoning_source == "deterministic_fallback"
    assert result.reasoning.shortages == {"ventilator": 1, "patient_monitor": 2}
    assert result.errors[0].error_code == "inconsistent_response"
    assert "PRIVATE" not in result.model_dump_json()


@pytest.mark.parametrize("scenario", ["missing_inventory", "missing_requirements", "empty_requirements",
                                      "feasible", "infeasible", "optimization_failure", "stale",
                                      "invalid", "backend", "department", "large"])
def test_ineligible_results_skip_reasoning(scenario):
    agent = build_demo_equipment_agent(scenario)
    request = demo_input(scenario)
    if scenario in ("backend", "department"):
        rows = agent.resources.provider.list_equipment("ICU")
        if scenario == "department":
            request.event.department_code = "OTHER"
            for row in rows:
                row["department_code"] = "OTHER"
        agent.resources.provider = Mock(data_source="backend" if scenario == "backend" else "synthetic_mock")
        agent.resources.provider.list_equipment.return_value = rows
    if scenario == "large":
        request.context.requirements[0].required_equipment = 1000002
    agent.reasoning_provider = Mock()
    result = agent.run(request)
    agent.reasoning_provider.reason.assert_not_called()
    with pytest.raises(ValidationError):
        EquipmentAgentResult.model_validate(result.model_copy(update={"reasoning_source": "groq"}))


@pytest.mark.parametrize("error", [
    GroqError("PRIVATE"), TimeoutError("PRIVATE"), ReadTimeout("PRIVATE"),
    OutputParserException("PRIVATE"), ValueError("PRIVATE"), ConnectionError("PRIVATE"),
])
def test_groq_outage_and_parser(error):
    agent = build_demo_equipment_agent()
    agent.reasoning_provider = GroqEquipmentReasoningProvider()
    with patch("agents.tools.equipment_reasoning_provider.get_llm") as factory:
        factory.return_value.with_structured_output.return_value.invoke.side_effect = error
        result = agent.run(demo_input())
    assert result.reasoning_source == "deterministic_fallback" and result.errors
    assert result.assessment.projected_shortage == 3 and "PRIVATE" not in result.model_dump_json()


def test_malformed_payload_and_local_collection():
    agent = build_demo_equipment_agent()
    agent.reasoning_provider = GroqEquipmentReasoningProvider()
    with patch("agents.tools.equipment_reasoning_provider.get_llm") as factory:
        with local_evidence_collection():
            assert agent.run(demo_input()).reasoning_source == "deterministic_fallback"
        with pytest.raises(ValidationError):
            agent.reasoning_provider.reason({"synthetic_only": True, "description": "PRIVATE"})
        factory.assert_not_called()
        factory.side_effect = ValueError("PRIVATE")
        assert agent.run(demo_input()).errors[0].error_code == "llm_failure"
