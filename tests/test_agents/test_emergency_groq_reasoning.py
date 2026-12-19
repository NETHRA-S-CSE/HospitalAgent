"""Mocked and opt-in live Groq reasoning tests for the Emergency Agent."""

import json
import os
import runpy
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from groq import GroqError
from langchain_core.exceptions import (
    ModelAuthenticationError,
    ModelConnectionError,
    ModelRateLimitError,
    ModelTimeoutError,
    OutputParserException,
)

from agents.tools import emergency_reasoning_provider as groq_provider
from agents.core.emergency_agent_models import EmergencyReasoning

from agents.emergency_agent import EmergencyAgent
from agents.core.emergency_agent_models import EmergencyAgentResult
from agents.core.exceptions import ProviderUnavailableError
from agents.tools.emergency_reasoning_provider import (
    GroqEmergencyReasoningProvider,
)


HELPERS = runpy.run_path(
    str(Path(__file__).with_name("test_emergency_agent.py"))
)
MODEL_HELPERS = runpy.run_path(
    str(Path(__file__).with_name("test_emergency_agent_models.py"))
)


class ValidEmergencyProvider:
    def __init__(self):
        self.calls = []

    def reason(self, payload):
        self.calls.append(deepcopy(payload))
        response = dict(payload)
        response.pop("synthetic_only")
        return response


class InvalidEmergencyProvider:
    def __init__(self, field, value):
        self.field = field
        self.value = value
        self.calls = 0

    def reason(self, payload):
        self.calls += 1
        response = dict(payload)
        response.pop("synthetic_only")
        response[self.field] = self.value
        return response


class UnavailableEmergencyProvider:
    def __init__(self):
        self.calls = 0

    def reason(self, payload):
        self.calls += 1
        raise ProviderUnavailableError("PRIVATE-PROVIDER-DETAIL")


@pytest.fixture
def dependencies():
    return HELPERS["dependencies"].__wrapped__()


@pytest.fixture
def agent_input():
    return HELPERS["agent_input"].__wrapped__()


def make_agent(dependencies, provider=None):
    return EmergencyAgent(
        **dependencies,
        reasoning_provider=provider,
    )


def test_constructor_without_provider_remains_backward_compatible(
    dependencies,
    agent_input,
):
    result = make_agent(dependencies).run(agent_input)

    assert isinstance(result, EmergencyAgentResult)
    assert result.reasoning_source == "deterministic_fallback"


def test_valid_mock_provider_accepts_additional_demand(
    dependencies,
    agent_input,
):
    provider = ValidEmergencyProvider()
    result = make_agent(dependencies, provider).run(agent_input)

    assert result.reasoning_source == "groq"
    assert (
        result.reasoning.projected_bed_shortage,
        result.reasoning.projected_staff_shortage,
        result.reasoning.projected_equipment_shortage,
    ) == (5, 6, 2)
    assert result.reasoning.recommendation == "request_optimization"
    assert result.finding.status.value == "success"
    assert result.synthetic_only is True
    assert result.executable is False
    assert result.execution_performed is False
    assert provider.calls


@pytest.mark.parametrize(
    "scope,expected",
    [
        ("included_in_forecast", (2, 3, 2)),
        ("additional_to_forecast", (5, 6, 2)),
    ],
)
def test_valid_mock_provider_supported_demand_scopes(
    dependencies,
    agent_input,
    scope,
    expected,
):
    payload = agent_input.model_dump(mode="python")
    payload["context"]["demand_scope"] = scope

    result = make_agent(
        dependencies,
        ValidEmergencyProvider(),
    ).run(payload)

    assert result.reasoning_source == "groq"
    assert (
        result.reasoning.projected_bed_shortage,
        result.reasoning.projected_staff_shortage,
        result.reasoning.projected_equipment_shortage,
    ) == expected


def test_valid_mock_provider_zero_shortage(dependencies):
    evidence = MODEL_HELPERS["make_zero_shortage_evidence"](
        "included_in_forecast"
    )

    agent = make_agent(
        dependencies,
        ValidEmergencyProvider(),
    )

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

    assert result.reasoning_source == "groq"
    assert (
        result.reasoning.projected_bed_shortage,
        result.reasoning.projected_staff_shortage,
        result.reasoning.projected_equipment_shortage,
    ) == (0, 0, 0)
    assert result.reasoning.recommendation == "continue_monitoring"


@pytest.mark.parametrize(
    "field,value",
    [
        ("department_code", "OTHER"),
        ("shift", "night"),
        ("outcome", "failed"),
        ("projected_bed_shortage", 99),
        ("projected_staff_shortage", 99),
        ("projected_equipment_shortage", 99),
        ("shortage_dimensions", ["beds"]),
        ("recommendation", "retry_analysis"),
        ("evidence_refs", ["EVIDENCE-999"]),
    ],
)
def test_invalid_mock_responses_fall_back(
    dependencies,
    agent_input,
    field,
    value,
):
    provider = InvalidEmergencyProvider(field, value)
    result = make_agent(dependencies, provider).run(agent_input)

    assert provider.calls == 1
    assert result.reasoning_source == "deterministic_fallback"
    assert (
        result.reasoning.projected_bed_shortage,
        result.reasoning.projected_staff_shortage,
        result.reasoning.projected_equipment_shortage,
    ) == (5, 6, 2)
    assert result.errors


def test_malformed_mock_response_falls_back(dependencies, agent_input):
    class MalformedProvider:
        def reason(self, payload):
            return {"unexpected": "value"}

    result = make_agent(
        dependencies,
        MalformedProvider(),
    ).run(agent_input)

    assert result.reasoning_source == "deterministic_fallback"
    assert (
        result.reasoning.projected_bed_shortage,
        result.reasoning.projected_staff_shortage,
        result.reasoning.projected_equipment_shortage,
    ) == (5, 6, 2)


def test_unexpected_provider_fields_fall_back(dependencies, agent_input):
    class UnexpectedProvider:
        def reason(self, payload):
            response = dict(payload)
            response.pop("synthetic_only")
            response["allocation_performed"] = True
            return response

    result = make_agent(
        dependencies,
        UnexpectedProvider(),
    ).run(agent_input)

    assert result.reasoning_source == "deterministic_fallback"
    assert result.execution_performed is False
    assert result.optimization_performed is False


@pytest.mark.parametrize(
    "exception",
    [
        ProviderUnavailableError("PRIVATE"),
        TimeoutError("PRIVATE-TIMEOUT"),
    ],
)
def test_provider_exception_preserves_success(
    dependencies,
    agent_input,
    exception,
):
    class Provider:
        def reason(self, payload):
            raise exception

    result = make_agent(dependencies, Provider()).run(agent_input)

    assert result.outcome == "shortage_detected"
    assert result.reasoning_source == "deterministic_fallback"
    assert (
        result.reasoning.projected_bed_shortage,
        result.reasoning.projected_staff_shortage,
        result.reasoning.projected_equipment_shortage,
    ) == (5, 6, 2)
    assert "PRIVATE" not in result.model_dump_json()


@pytest.mark.parametrize("outcome", ["insufficient_data", "failed"])
def test_provider_not_invoked_for_unsuccessful_outcomes(
    dependencies,
    agent_input,
    outcome,
):
    provider = ValidEmergencyProvider()
    agent = make_agent(dependencies, provider)

    initial = agent.create_initial_state(agent_input)
    initial["outcome"] = outcome
    initial["errors"] = [{
        "error_code": "synthetic_test_error",
        "message": "Synthetic analysis unavailable.",
        "agent_name": "emergency_agent",
        "retryable": False,
    }]

    update = agent.generate_reasoning(initial)

    assert provider.calls == []
    assert update["reasoning_source"] == "deterministic_fallback"
    assert update["reasoning"]["projected_bed_shortage"] is None


def test_payload_excludes_sensitive_fields(dependencies, agent_input):
    provider = ValidEmergencyProvider()
    result = make_agent(dependencies, provider).run(agent_input)

    payload = provider.calls[0]
    assert "description" not in payload
    assert "source_reference" not in payload
    assert "event_id" not in payload
    assert "context_id" not in payload
    assert "employee" not in str(payload).lower()
    assert result.reasoning_source == "groq"


def test_missing_resource_evidence_does_not_invoke_provider(
    dependencies,
    agent_input,
):
    provider = ValidEmergencyProvider()
    agent = make_agent(dependencies, provider)

    with patch.object(
        agent._bed_agent,
        "run",
        side_effect=ProviderUnavailableError("PRIVATE-BED"),
    ):
        result = agent.run(agent_input)

    assert result.outcome == "insufficient_data"
    assert provider.calls == []
    assert (
        result.reasoning.projected_bed_shortage,
        result.reasoning.projected_staff_shortage,
        result.reasoning.projected_equipment_shortage,
    ) == (None, None, None)
    assert "PRIVATE-BED" not in result.model_dump_json()


@pytest.mark.skipif(
    os.getenv("RUN_GROQ_LIVE_TESTS") != "1",
    reason="Live Groq tests require explicit opt-in.",
)
def test_live_groq_emergency_reasoning(dependencies, agent_input):
    agent = make_agent(
        dependencies,
        GroqEmergencyReasoningProvider(),
    )

    result = agent.run(agent_input)

    assert result.reasoning_source == "groq", (
        "Live emergency Groq reasoning was not accepted."
    )
    assert result.outcome == "shortage_detected"


@pytest.fixture
def outbound():
    return {
        "synthetic_only": True,
        "department_code": "ICU",
        "shift": "day",
        "outcome": "shortage_detected",
        "projected_bed_shortage": 5,
        "projected_staff_shortage": 6,
        "projected_equipment_shortage": 2,
        "shortage_dimensions": ["beds", "staff", "equipment"],
        "recommendation": "request_optimization",
        "evidence_refs": ["EVIDENCE-001", "EVIDENCE-002"],
    }


@pytest.mark.parametrize("changes", [
    {"event_id": "PRIVATE"}, {"synthetic_only": 1}, {"synthetic_only": False},
    {"department_code": "PRIVATE"}, {"department_code": " ICU "}, {"shift": "late"},
    {"outcome": "failed"}, {"outcome": "no_shortage"},
    {"projected_bed_shortage": False}, {"projected_staff_shortage": 6.0},
    {"projected_equipment_shortage": "2"}, {"projected_bed_shortage": -1},
    {"projected_staff_shortage": None}, {"shortage_dimensions": ["beds", "staff"]},
    {"shortage_dimensions": ["beds", "staff", "drugs"]},
    {"recommendation": "continue_monitoring"},
    {"evidence_refs": []}, {"evidence_refs": ["PRIVATE"]},
    {"evidence_refs": ["EVIDENCE-001", "EVIDENCE-001"]},
    {"evidence_refs": ["EVIDENCE-002"]}, {"evidence_refs": ["EVIDENCE-1"]},
    {"evidence_refs": [" EVIDENCE-001 "]},
])
def test_invalid_payload_never_constructs_client(outbound, changes):
    with patch.object(groq_provider, "get_llm") as client:
        with pytest.raises(ValueError) as caught:
            GroqEmergencyReasoningProvider().reason(outbound | changes)
        assert "PRIVATE" not in str(caught.value)
        client.assert_not_called()


def test_every_payload_and_response_field_required(outbound):
    with patch.object(groq_provider, "get_llm") as client:
        for field in outbound:
            missing = dict(outbound)
            del missing[field]
            with pytest.raises(ValueError):
                GroqEmergencyReasoningProvider().reason(missing)
            if field != "synthetic_only":
                del missing["synthetic_only"]
                with pytest.raises(ValueError):
                    groq_provider.GroqEmergencyReasoningResponse.model_validate(missing)
        client.assert_not_called()


@pytest.mark.parametrize("field,value", [
    ("extra", "allocation approved"), ("projected_bed_shortage", 4),
    ("shortage_dimensions", ["beds", "staff", "triage"]),
    ("recommendation", "continue_monitoring"), ("evidence_refs", ["EVIDENCE-001"]),
    ("shift", "night"), ("department_code", "MED"),
])
def test_client_response_rechecked_against_sent_payload(outbound, field, value):
    response = dict(outbound)
    del response["synthetic_only"]
    response[field] = value
    with patch.object(groq_provider, "get_llm") as client:
        client.return_value.with_structured_output.return_value.invoke.return_value = response
        with pytest.raises(ValueError):
            GroqEmergencyReasoningProvider().reason(outbound)


def test_only_allowlisted_aliases_reach_client(dependencies, agent_input, outbound):
    agent_input.event.description = "PRIVATE-description"
    agent_input.event.event_id = "PRIVATE-event"
    agent_input.context.context_id = "PRIVATE-context"
    agent_input.context.supplied_priority_references = ["PRIVATE-priority"]
    agent_input.context.resource_requirements.source_reference = "PRIVATE-source"
    agent_input.context.resource_requirements.requirements_id = "PRIVATE-requirements"

    def invoke(messages):
        text = messages[-1].content
        sent = json.loads(text.split("\n\n")[-1])
        assert set(sent) == set(outbound)
        assert sent.pop("synthetic_only") is True
        return groq_provider.GroqEmergencyReasoningResponse.model_validate(sent)

    with patch.object(groq_provider, "get_llm") as client:
        structured = client.return_value.with_structured_output.return_value
        structured.invoke.side_effect = invoke
        result = make_agent(dependencies, GroqEmergencyReasoningProvider()).run(agent_input)
        structured.invoke.assert_called_once()
        messages = structured.invoke.call_args.args[0]
    text = messages[-1].content
    assert result.reasoning_source == "groq"
    assert result.reasoning.evidence_refs == result.collect_evidence_refs()
    for marker in ["PRIVATE", "DOC-102", "EQ-VENT-001", *result.collect_evidence_refs()]:
        assert marker not in text
    assert json.loads(text.split("\n\n")[-1])["evidence_refs"] == [
        f"EVIDENCE-{i:03d}" for i in range(1, len(result.reasoning.evidence_refs) + 1)
    ]


@pytest.mark.parametrize("source", [
    "bed_resource", "staff_resource", "equipment", "bed_forecast", "staff_forecast",
    "bed_optimization", "staff_optimization", "simulation", "mixed", "department",
    "missing_bed_timestamp", "missing_staff_timestamp",
])
def test_non_mock_provenance_preserves_valid_assessment(dependencies, agent_input, source):
    provider = ValidEmergencyProvider()
    agent = make_agent(dependencies, provider)
    result = make_agent(dependencies).run(agent_input)
    state = result.model_dump(mode="json")
    evidence = state["evidence"]
    bed = evidence["bed_result"]
    staff = evidence["staff_result"]
    if source in ("bed_resource", "staff_resource", "mixed"):
        resource = staff if source == "staff_resource" else bed
        resource["snapshot"]["data_source"] = "backend"
        resource["assessment"]["resource_data_source"] = "backend"
    if source == "equipment":
        evidence["equipment_snapshot"]["data_source"] = "backend"
    if source in ("bed_forecast", "staff_forecast", "mixed"):
        resource = bed if source == "bed_forecast" else staff
        resource["assessment"]["forecast_data_source"] = "intelligence"
    if source in ("bed_optimization", "staff_optimization"):
        resource = bed if source == "bed_optimization" else staff
        resource["optimization"]["data_source"] = "intelligence"
    if source in ("missing_bed_timestamp", "missing_staff_timestamp"):
        resource = bed if source == "missing_bed_timestamp" else staff
        resource["assessment"]["forecast_generated_at"] = None
    if source == "simulation":
        bed["simulation"]["data_source"] = "intelligence"
    if source == "department":
        state = json.loads(json.dumps(state).replace('"ICU"', '"PRIVATE"'))
    EmergencyAgentResult.model_validate(state)
    update = agent.generate_reasoning(state)
    assert not provider.calls
    assert update["reasoning_source"] == "deterministic_fallback"
    assert update["reasoning"] == state["reasoning"]
    assert "errors" not in update
    assert update["traces"][-1]["activity"] == "external_reasoning_skipped"
    assert "PRIVATE" not in update["traces"][-1]["message"]


def test_unknown_source_and_inconsistent_demand_block_before_transmission(dependencies, agent_input):
    provider = ValidEmergencyProvider()
    agent = make_agent(dependencies, provider)
    agent_input.context.demand_scope = "included_in_forecast"
    state = make_agent(dependencies).run(agent_input).model_dump(mode="json")
    unknown = deepcopy(state)
    unknown["evidence"]["equipment_snapshot"]["data_source"] = "unknown"
    with pytest.raises(ValueError):
        agent.generate_reasoning(unknown)
    for request in (state["agent_input"], state["evidence"]["agent_input"]):
        request["context"]["resource_requirements"]["required_beds"] = 999
    with pytest.raises(ValueError):
        agent.generate_reasoning(state)
    assert not provider.calls


def test_no_child_bypass_even_when_last_resource_is_backend(dependencies, agent_input):
    provider = ValidEmergencyProvider()
    bed = dependencies["bed_agent"]
    staff = dependencies["staff_agent"]
    bed.reasoning_provider = Mock()
    staff.reasoning_provider = Mock()
    equipment = dependencies["equipment_resources"]
    snapshot = equipment.get_equipment_snapshot("ICU")
    snapshot.data_source = "backend"
    with patch.object(equipment, "get_equipment_snapshot", return_value=snapshot):
        result = make_agent(dependencies, provider).run(agent_input)
    assert result.outcome == "shortage_detected"
    assert not result.errors
    assert not provider.calls
    for child in (bed, staff):
        child.reasoning_provider.reason.assert_not_called()
    # Reusing these instances outside emergency collection restores their own policy.
    bed.run(agent_input.event)
    staff.run({"event": agent_input.event, "shift": agent_input.shift})
    for child in (bed, staff):
        child.reasoning_provider.reason.assert_called_once()


@pytest.mark.parametrize("field", ["snapshot", "assessment", "optimization", "simulation"])
def test_standalone_bed_rejects_mixed_sources(dependencies, agent_input, field):
    bed = dependencies["bed_agent"]
    state = bed.run(agent_input.event).model_dump(mode="json")
    bed.reasoning_provider = Mock()
    assert bed.is_reasoning_eligible(state)
    payload = bed.build_reasoning_evidence(state)
    assert set(payload["evidence_refs"]).isdisjoint(state["reasoning"]["evidence_refs"])
    if field == "assessment":
        state[field]["forecast_data_source"] = "intelligence"
    else:
        state[field]["data_source"] = "backend"
    assert bed.generate_reasoning(state)["reasoning_source"] == "deterministic_fallback"
    bed.reasoning_provider.reason.assert_not_called()


@pytest.mark.parametrize("phase,error", [
    ("init", ValueError("PRIVATE")), ("init", GroqError("PRIVATE")),
    ("schema", ModelAuthenticationError("PRIVATE")),
    ("invoke", ModelConnectionError("PRIVATE")), ("invoke", ModelRateLimitError("PRIVATE")),
    ("invoke", ModelTimeoutError("PRIVATE")), ("invoke", TimeoutError("PRIVATE")),
    ("invoke", OutputParserException("PRIVATE")), ("invoke", ValueError("PRIVATE")),
])
def test_expected_client_failures_are_sanitized(dependencies, agent_input, phase, error):
    with patch.object(groq_provider, "get_llm") as client:
        schema = client.return_value.with_structured_output
        target = {"init": client, "schema": schema, "invoke": schema.return_value.invoke}
        target[phase].side_effect = error
        result = make_agent(dependencies, GroqEmergencyReasoningProvider()).run(agent_input)
        target[phase].assert_called_once()
    assert result.reasoning_source == "deterministic_fallback"
    assert result.outcome == "shortage_detected"
    assert result.reasoning.projected_staff_shortage == 6
    assert result.errors
    assert "PRIVATE" not in result.model_dump_json()


@pytest.mark.parametrize("error", [TypeError("bug"), RuntimeError("bug"), KeyError("bug")])
def test_unexpected_client_errors_propagate(dependencies, agent_input, error):
    with patch.object(groq_provider, "get_llm") as client:
        client.return_value.with_structured_output.return_value.invoke.side_effect = error
        with pytest.raises(type(error), match="bug"):
            make_agent(dependencies, GroqEmergencyReasoningProvider()).run(agent_input)


@pytest.mark.parametrize("case", ["model_extra", "missing", "mutated", "malformed"])
def test_injected_provider_cannot_bypass_schema(dependencies, agent_input, case):
    def reason(payload):
        del payload["synthetic_only"]
        if case == "missing":
            del payload["shortage_dimensions"]
        elif case == "model_extra":
            return EmergencyReasoning.model_validate(payload).model_copy(
                update={"approval_claim": "PRIVATE"}
            )
        elif case == "mutated":
            payload["evidence_refs"].pop()
        else:
            return "PRIVATE"
        return payload

    provider = Mock()
    provider.reason.side_effect = reason
    result = make_agent(dependencies, provider).run(agent_input)
    assert result.reasoning_source == "deterministic_fallback"
    assert result.errors[-1].error_code == "inconsistent_response"
    assert result.reasoning.evidence_refs == result.collect_evidence_refs()
    assert "PRIVATE" not in result.model_dump_json()
