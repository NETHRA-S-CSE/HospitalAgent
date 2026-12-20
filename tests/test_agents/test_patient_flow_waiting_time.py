"""Identity, replay and timing boundaries for optional mock estimates."""

from datetime import timedelta
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from agents.core.models import utc_now
from agents.core.patient_flow_models import PatientFlowContext
from agents.demo_patient_flow_node import build_demo_flow_agent, demo_input


@pytest.mark.parametrize("hours", [1, 6, 12, 24])
def test_estimation_window_independent_of_event(hours):
    data = demo_input().model_dump(mode="json")
    data["event"]["forecast_hours"] = 7
    data["context"]["window_hours"] = hours
    result = build_demo_flow_agent().run(data)
    assert result.wait_request.window_hours == result.estimate.window_hours == hours
    assert result.event.forecast_hours == 7


@pytest.mark.parametrize("hours", [0, True, "6", 1.5, 6.0, 2, 7, 25, 60])
def test_no_implicit_conversion(hours):
    with pytest.raises(ValidationError):
        PatientFlowContext(window_hours=hours)


@pytest.mark.parametrize("change", [
    {"unit": "seconds"}, {"department_code": "ICU"}, {"observation_id": "other"},
    {"request_id": "replay"}, {"estimate_id": ""}, {"window_hours": 24},
    {"generated_at": utc_now() - timedelta(days=1)}, {"generated_at": utc_now() + timedelta(days=1)},
    {"generated_at": "2026-12-01T10:00:00"}, {"data_source": "intelligence"},
    {"estimated_average_wait_minutes": True}, {"estimated_average_wait_minutes": "3"},
    {"estimated_average_wait_minutes": -1}, {"estimated_average_wait_minutes": float("inf")},
    {"estimated_average_wait_minutes": float("nan")}, {"estimated_average_wait_minutes": None},
    {"private": "PRIVATE"},
])
def test_invalid_estimate_preserves_observed_issues(change):
    agent = build_demo_flow_agent()
    provider = agent.waiting.provider
    original = provider.estimate
    provider.estimate = lambda req: original(req).model_copy(update=change)
    result = agent.run(demo_input("er_congestion"))
    assert result.estimate is None and result.outcome == "insufficient_data"
    assert result.errors[0].error_code == "invalid_forecast"
    assert "observed_wait" in result.assessment.bottlenecks
    assert "retrieve_missing_evidence" in result.reasoning.recommendations
    assert "PRIVATE" not in result.model_dump_json()


@pytest.mark.parametrize("collision", ["event_id", "run_id", "observation_id", "request_id"])
def test_estimate_cannot_collide(collision):
    agent = build_demo_flow_agent()
    provider = agent.waiting.provider
    original = provider.estimate
    provider.estimate = lambda req: original(req).model_copy(update={"estimate_id": getattr(req, collision)})
    assert agent.run(demo_input()).errors[0].error_code == "invalid_forecast"


def test_replay_and_missing_fields():
    agent = build_demo_flow_agent()
    request = demo_input()
    first = agent.run(request)
    provider = agent.waiting.provider
    provider.estimate = Mock(return_value=first.estimate)
    assert agent.run(request).estimate is None
    provider.estimate.return_value = {"unit": "minutes"}
    assert agent.run(request).errors[0].error_code == "invalid_forecast"
    provider.estimate.return_value = None
    assert agent.run(request).errors[0].error_code == "missing_estimate"
    agent.waiting = None
    assert agent.run(request).errors[0].error_code == "estimate_unavailable"


def test_estimate_optional_and_no_second_read():
    agent = build_demo_flow_agent()
    provider = agent.waiting.provider
    provider.estimate = Mock(wraps=provider.estimate)
    result = agent.run(demo_input("observation_only"))
    provider.estimate.assert_not_called()
    assert result.estimate is result.wait_request is None and result.assessment.complete
    agent.run(demo_input())
    provider.estimate.assert_called_once()


def test_shared_event_identity_preserved():
    request = demo_input()
    request.event.event_id = "E" * 129
    assert build_demo_flow_agent().run(request).wait_request.event_id == request.event.event_id
