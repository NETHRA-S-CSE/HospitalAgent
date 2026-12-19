"""No network except for the explicitly opted-in live test."""

import json
import os
from datetime import UTC, timedelta
from unittest.mock import Mock, patch

import pytest
from groq import GroqError
from httpx import ReadTimeout
from langchain_core.exceptions import OutputParserException
from pydantic import ValidationError

from agents.core.enums import DataSource
from agents.core.inventory_agent_models import InventoryAgentResult
from agents.demo_inventory_node import build_demo_inventory_agent
from agents.tools.inventory_reasoning_provider import (
    GroqInventoryReasoningProvider, GroqInventoryReasoningResponse,
)
from agents.tools.reasoning_policy import local_evidence_collection


@pytest.fixture
def inputs():
    return {"event": {"event_type": "inventory_alert", "description": "PRIVATE event",
                      "department_code": "ICU", "event_id": "PRIVATE-ID"},
            "context": {"forecast_days": 7}}


def acknowledge(payload):
    return {k: v for k, v in payload.items() if k != "synthetic_only"}


def test_mock_structured_request_minimizes_and_preserves_evidence(inputs):
    agent = build_demo_inventory_agent()
    agent.reasoning_provider = GroqInventoryReasoningProvider()
    snapshot = agent.resources.get_snapshot()
    object.__setattr__(snapshot.items[0], "name", "PRIVATE name")
    object.__setattr__(snapshot, "snapshot_id", "PRIVATE-ref")
    agent.resources.provider.get_snapshot = Mock(return_value=snapshot)
    with patch("agents.tools.inventory_reasoning_provider.get_llm") as get_llm:
        client = get_llm.return_value.with_structured_output
        client.return_value.invoke.side_effect = lambda msgs: GroqInventoryReasoningResponse(
            **acknowledge(json.loads(msgs[1].content))
        )
        result = agent.run(inputs)
        client.assert_called_once_with(GroqInventoryReasoningResponse, method="json_schema")
        messages, = client.return_value.invoke.call_args.args
    assert "PRIVATE" not in str(messages) and "SUP-" not in str(messages)
    assert json.loads(messages[1].content) == {
        "observed_sku_count": 8, "current_alert_sku_count": 3, "projected_shortage_sku_count": 0,
        "affected_sku_count": 3, "synthetic_only": True, "forecast_days": 7,
        "outcome": "review_required", "recommendation": "review_replenishment",
        "evidence_refs": [f"EVIDENCE-{i:03d}" for i in range(1, 10)],
    }
    assert result.reasoning_source == "groq" and not result.errors
    assert result.reasoning.evidence_refs[0] == "PRIVATE-ref"
    assert InventoryAgentResult.model_validate_json(result.model_dump_json()) == result


@pytest.mark.parametrize("change", [
    {"sku": "SUP-SUT-005"}, {"quantity": 600}, {"projected_shortage": 1},
    {"affected_sku_count": 4}, {"projected_shortage_sku_count": 1}, {"forecast_days": 3},
    {"recommendation": "purchase"}, {"evidence_refs": ["EVIDENCE-001", "PRIVATE"]},
    {"current_alert_sku_count": True}, {"outcome": "no_shortage"},
    {"execution_performed": True},
])
def test_malicious_injected_provider_cannot_change_results(inputs, change):
    agent = build_demo_inventory_agent()

    def mutate(payload):
        payload.update(change)
        return acknowledge(payload)

    agent.reasoning_provider = Mock()
    agent.reasoning_provider.reason.side_effect = mutate
    result = agent.run(inputs)
    assert result.reasoning_source == "deterministic_fallback"
    assert result.errors[0].error_code == "inconsistent_response"
    assert result.summary.affected_sku_count == 3 and result.outcome == "review_required"
    assert "PRIVATE" not in result.errors[0].message


@pytest.mark.parametrize("case", ["missing", "malformed", "instance", "aliases"])
def test_reject_mutated_structure(inputs, case):
    agent = build_demo_inventory_agent()

    def respond(payload):
        data = acknowledge(payload)
        if case == "missing":
            del data["recommendation"]
        if case == "malformed":
            return "PRIVATE"
        if case == "instance":
            return GroqInventoryReasoningResponse(**data).model_copy(update={"sku": "PRIVATE"})
        if case == "aliases":
            data["evidence_refs"].reverse()
        return data

    agent.reasoning_provider = Mock()
    agent.reasoning_provider.reason.side_effect = respond
    result = agent.run(inputs)
    assert result.reasoning_source == "deterministic_fallback"
    assert result.errors[0].error_code == "inconsistent_response"


@pytest.mark.parametrize("error,code", [
    (GroqError("SECRET"), "llm_failure"), (ReadTimeout("SECRET"), "llm_failure"),
    (OutputParserException("SECRET"), "inconsistent_response"),
    (ValueError("SECRET"), "inconsistent_response"),
])
def test_structured_provider_failures(inputs, error, code):
    agent = build_demo_inventory_agent()
    agent.reasoning_provider = GroqInventoryReasoningProvider()
    with patch("agents.tools.inventory_reasoning_provider.get_llm") as get_llm:
        get_llm.return_value.with_structured_output.return_value.invoke.side_effect = error
        result = agent.run(inputs)
    assert result.reasoning_source == "deterministic_fallback" and result.errors[0].error_code == code
    assert "SECRET" not in result.model_dump_json()


@pytest.mark.parametrize("case", [
    "backend", "department", "missing_inventory", "missing_forecast", "partial_forecast", "invalid",
])
def test_ineligible_evidence_never_sent(inputs, case):
    agent = build_demo_inventory_agent(case if case.startswith(("missing", "partial")) else "baseline")
    if case == "backend":
        agent.resources.provider.data_source = DataSource.BACKEND
    if case == "department":
        inputs["event"]["department_code"] = "OTHER"
    if case == "invalid":
        agent.forecasting.provider.data_source = DataSource.INTELLIGENCE
        agent.forecasting.provider.forecast = Mock(return_value=[{"data_source": "intelligence"}])
    agent.reasoning_provider = Mock()
    result = agent.run(inputs)
    agent.reasoning_provider.reason.assert_not_called()
    with pytest.raises(ValidationError):
        InventoryAgentResult.model_validate(result.model_copy(update={"reasoning_source": "groq"}))


def test_local_context_and_invalid_payload_do_not_initialize_client(inputs):
    agent = build_demo_inventory_agent()
    agent.reasoning_provider = GroqInventoryReasoningProvider()
    with patch("agents.tools.inventory_reasoning_provider.get_llm") as get_llm:
        with local_evidence_collection():
            assert agent.run(inputs).reasoning_source == "deterministic_fallback"
        with pytest.raises(ValidationError):
            agent.reasoning_provider.reason({"synthetic_only": True, "description": "PRIVATE"})
        get_llm.assert_not_called()


@pytest.mark.skipif(os.getenv("RUN_GROQ_LIVE_TESTS") != "1",
                    reason="Live Groq tests require explicit opt-in.")
def test_live_groq_inventory_reasoning(inputs):
    agent = build_demo_inventory_agent()
    agent.reasoning_provider = GroqInventoryReasoningProvider()
    result = agent.run(inputs)
    assert result.reasoning_source == "groq" and result.outcome == "review_required"


def test_valid_intelligence_provenance_still_ineligible(inputs):
    # Test-only date metadata. No trained model, history records or live services.
    agent = build_demo_inventory_agent("sufficient")
    original = agent.forecasting.provider.forecast

    def attested(snapshot, days):
        row, = original(snapshot, days)
        end = row.generated_at.astimezone(UTC).date()
        return [{
            **row.model_dump(), "data_source": "intelligence",
            "assumptions": ["Synthetic provider attestation test."],
            "history": {
                "consumption_ref": "test-consumption", "occupancy_ref": "test-occupancy",
                "utc_days": [end - timedelta(days=i) for i in reversed(range(31))],
            },
        }]

    provider = Mock(data_source=DataSource.INTELLIGENCE)
    provider.forecast.side_effect = attested
    agent.forecasting.provider = provider
    agent.reasoning_provider = Mock()
    result = agent.run(inputs)
    assert result.summary.complete and result.forecasts[0].data_source == DataSource.INTELLIGENCE
    assert result.reasoning_source == "deterministic_fallback" and not result.errors
    agent.reasoning_provider.reason.assert_not_called()
    with pytest.raises(ValidationError):
        InventoryAgentResult.model_validate(result.model_copy(update={"reasoning_source": "groq"}))
