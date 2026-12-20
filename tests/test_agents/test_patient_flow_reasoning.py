"""Mocked Groq and synthetic provenance checks only."""

import json
from unittest.mock import Mock, patch

import pytest
from groq import GroqError
from langchain_core.exceptions import OutputParserException
from pydantic import ValidationError

from agents.core.patient_flow_agent_models import PatientFlowAgentResult
from agents.demo_patient_flow_node import build_demo_flow_agent, demo_input
from agents.tools.patient_flow_reasoning_provider import FlowResponse, GroqPatientFlowReasoningProvider
from agents.tools.reasoning_policy import local_evidence_collection


def reply(data):
    return {k: v for k, v in data.items() if k != "synthetic_only"}


def test_exact_external_payload_and_local_references():
    agent = build_demo_flow_agent()
    agent.reasoning_provider = GroqPatientFlowReasoningProvider()
    request = demo_input()
    request.event.description = "PRIVATE"
    request.event.event_id = "PRIVATE-EVENT"
    raw = agent.resources.provider.observe("ICU")
    raw["observation_id"] = "PRIVATE-REF"
    agent.resources.provider.observe = Mock(return_value=raw)
    with patch("agents.tools.patient_flow_reasoning_provider.get_llm") as factory:
        structured = factory.return_value.with_structured_output
        invoke = structured.return_value.invoke
        invoke.side_effect = lambda msgs: FlowResponse(**reply(json.loads(msgs[1].content)))
        result = agent.run(request)
        structured.assert_called_once_with(FlowResponse, method="json_schema")
        messages, = invoke.call_args.args
    assert "PRIVATE" not in str(messages)
    assert json.loads(messages[1].content) == {
        "synthetic_only": True, "department_code": "ICU", "outcome": "no_bottleneck",
        "bottlenecks": [], "recommendations": ["continue_monitoring"],
        "evidence_refs": [f"EVIDENCE-{i:03d}" for i in range(1, 5)],
    }
    assert result.reasoning_source == "groq" and result.reasoning.evidence_refs[0] == "PRIVATE-REF"
    assert PatientFlowAgentResult.model_validate_json(result.model_dump_json()) == result


@pytest.mark.parametrize("case", [
    "backend", "capacity", "clearance", "intelligence", "unknown_department",
    "missing_estimate", "missing_clearance", "missing_policy", "invalid", "stale",
])
def test_no_ineligible_reasoning(case):
    agent = build_demo_flow_agent(case)
    request = demo_input(case)
    if case in ("backend", "capacity", "clearance", "unknown_department"):
        raw = agent.resources.provider.observe("ICU")
        if case == "backend":
            raw["data_source"] = agent.resources.provider.data_source = "backend"
        elif case == "unknown_department":
            request.event.department_code = "OTHER"
            for item in (raw, raw["capacity"], raw["clearance"]):
                item["department_code"] = "OTHER"
        else:
            raw[case]["data_source"] = "backend"
        agent.resources.provider.observe = Mock(return_value=raw)
    if case == "intelligence":
        agent.waiting.provider.data_source = "intelligence"
    agent.reasoning_provider = Mock()
    result = agent.run(request)
    agent.reasoning_provider.reason.assert_not_called()
    if case in ("backend", "capacity", "clearance", "intelligence", "unknown_department"):
        assert result.assessment.complete
    with pytest.raises(ValidationError):
        PatientFlowAgentResult.model_validate(result.model_copy(update={"reasoning_source": "groq"}))


@pytest.mark.parametrize("change", [
    {"queue_count": 999}, {"bottlenecks": ["triage"]}, {"recommendations": ["discharge"]},
    {"department_code": " er "}, {"department_code": "ICU"}, {"evidence_refs": ["PRIVATE"]},
    {"outcome": "no_bottleneck"}, {"cleared": True}, {"bottlenecks": []},
])
def test_provider_cannot_mutate_decision(change):
    agent = build_demo_flow_agent()
    agent.reasoning_provider = Mock()

    def mutate(payload):
        payload.update(change)
        return reply(payload)

    agent.reasoning_provider.reason.side_effect = mutate
    result = agent.run(demo_input("er_congestion"))
    assert result.reasoning_source == "deterministic_fallback" and result.outcome == "review_required"
    assert result.errors[0].error_code == "inconsistent_response"
    assert "PRIVATE" not in result.model_dump_json() and "admission_congestion" in result.assessment.bottlenecks


@pytest.mark.parametrize("error", [GroqError("PRIVATE"), TimeoutError("PRIVATE"),
                                   OutputParserException("PRIVATE"), ValueError("PRIVATE")])
def test_provider_failures(error):
    agent = build_demo_flow_agent()
    agent.reasoning_provider = GroqPatientFlowReasoningProvider()
    with patch("agents.tools.patient_flow_reasoning_provider.get_llm") as factory:
        factory.return_value.with_structured_output.return_value.invoke.side_effect = error
        result = agent.run(demo_input())
    assert result.errors and result.outcome == "no_bottleneck"
    assert "PRIVATE" not in result.model_dump_json()


def test_no_client_for_malformed_payload_or_local_only():
    agent = build_demo_flow_agent()
    agent.reasoning_provider = GroqPatientFlowReasoningProvider()
    with patch("agents.tools.patient_flow_reasoning_provider.get_llm") as factory:
        with local_evidence_collection():
            assert agent.run(demo_input()).reasoning_source == "deterministic_fallback"
        with pytest.raises(ValidationError):
            agent.reasoning_provider.reason({"synthetic_only": True, "description": "PRIVATE"})
        factory.assert_not_called()


@pytest.mark.parametrize("capacity", [False, True])
@pytest.mark.parametrize("estimate", [False, True])
def test_all_complete_alias_combinations(capacity, estimate):
    agent = build_demo_flow_agent()
    request = demo_input("normal" if estimate else "observation_only")
    data = agent.resources.provider.observe("ICU")
    data["waiting_for_admission"] = 0
    if not capacity:
        data["capacity"] = None
    agent.resources.provider.observe = Mock(return_value=data)
    agent.reasoning_provider = Mock()
    agent.reasoning_provider.reason.side_effect = reply
    result = agent.run(request)
    assert result.reasoning_source == "groq"
    agent.reasoning_provider.reason.assert_called_once_with({
        "synthetic_only": True, "department_code": "ICU", "outcome": "no_bottleneck",
        "bottlenecks": [], "recommendations": ["continue_monitoring"],
        "evidence_refs": [f"EVIDENCE-{i:03d}" for i in range(1, 3 + capacity + estimate)],
    })
