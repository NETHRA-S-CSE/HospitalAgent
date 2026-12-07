"""Opt-in live Groq integration test."""

import os

import pytest

from agents.bed_agent import BedAgent

from agents.core.models import HospitalEvent

from agents.tools.bed_reasoning_provider import (
    GroqBedReasoningProvider,
)

from agents.tools.mock_provider import MockResourceProvider

from agents.tools.mock_forecast_provider import (
    MockForecastProvider,
)

from agents.tools.mock_planning_provider import (
    MockOptimizationProvider,
)

from agents.tools.resource_adapter import ResourceAdapter
from agents.tools.forecasting_adapter import ForecastingAdapter
from agents.tools.optimization_adapter import OptimizationAdapter


@pytest.mark.skipif(
    os.getenv("RUN_GROQ_LIVE_TESTS") != "1",
    reason="Live Groq tests are opt-in.",
)
def test_live_bed_agent_reasoning():

    agent = BedAgent(
        resources=ResourceAdapter(
            MockResourceProvider()
        ),

        forecasts=ForecastingAdapter(
            MockForecastProvider()
        ),

        optimizer=OptimizationAdapter(
            MockOptimizationProvider("feasible")
        ),

        reasoning_provider=GroqBedReasoningProvider(),
    )

    event = HospitalEvent(
        event_type="bed_shortage",
        department_code="ICU",
        description="Synthetic ICU capacity assessment.",
        forecast_hours=6,
    )

    result = agent.run(event)

    assert result.reasoning_source == "groq", (
        "Live reasoning failed: "
        + str([
            error.error_code
            for error in result.errors
        ])
    )

    assert result.outcome == "synthetic_plan_review"

    assert result.reasoning.projected_shortage == 2

    assert result.reasoning.recommendation == (
        "review_hypothetical_plan"
    )

    assert result.executable is False

    assert result.execution_performed is False

    assert not result.errors
