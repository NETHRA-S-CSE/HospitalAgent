"""Offline tests for optional Bed Agent reasoning."""

import pytest

from agents.bed_agent import BedAgent

from agents.core.models import HospitalEvent

from agents.core.bed_agent_models import (
    OUTCOME_RECOMMENDATIONS,
)

from agents.tools.mock_provider import MockResourceProvider

from agents.tools.mock_forecast_provider import (
    MockForecastProvider,
)

from agents.tools.mock_planning_provider import (
    MockOptimizationProvider,
    MockSimulationProvider,
)

from agents.tools.resource_adapter import ResourceAdapter
from agents.tools.forecasting_adapter import ForecastingAdapter
from agents.tools.optimization_adapter import OptimizationAdapter
from agents.tools.simulation_adapter import SimulationAdapter


class ValidReasoningProvider:

    def __init__(self):

        self.calls = 0
        self.last_evidence = None

    def reason(self, evidence):

        self.calls += 1
        self.last_evidence = evidence

        return {
            "department_code": evidence["department_code"],

            "outcome": evidence["outcome"],

            "projected_shortage": (
                evidence["projected_shortage"]
            ),

            "recommendation": OUTCOME_RECOMMENDATIONS[
                evidence["outcome"]
            ],

            "evidence_refs": list(
                evidence["evidence_refs"]
            ),
        }


class ModifiedReasoningProvider(
    ValidReasoningProvider
):

    def __init__(self, **changes):

        super().__init__()

        self.changes = changes

    def reason(self, evidence):

        result = super().reason(evidence)

        result.update(self.changes)

        return result


class FailingReasoningProvider:

    def reason(self, evidence):

        raise TimeoutError("Synthetic LLM timeout.")


def make_event(
    department="ICU",
    hours=6,
):

    return HospitalEvent(
        event_type="resource_check",
        department_code=department,
        description="Synthetic resource assessment.",
        forecast_hours=hours,
    )


def make_agent(
    provider=None,
    scenario="feasible",
):

    return BedAgent(
        resources=ResourceAdapter(
            MockResourceProvider()
        ),

        forecasts=ForecastingAdapter(
            MockForecastProvider()
        ),

        optimizer=OptimizationAdapter(
            MockOptimizationProvider(scenario)
        ),

        simulator=SimulationAdapter(
            MockSimulationProvider()
        ),

        reasoning_provider=provider,
    )


def test_valid_reasoning_response():

    provider = ValidReasoningProvider()

    result = make_agent(provider).run(
        make_event()
    )

    assert result.reasoning_source == "groq"

    assert result.reasoning.projected_shortage == 2

    assert provider.calls == 1

    assert not result.errors


def test_no_shortage_reasoning():

    provider = ValidReasoningProvider()

    result = make_agent(provider).run(
        make_event("MED")
    )

    assert result.reasoning_source == "groq"

    assert result.reasoning.recommendation == (
        "continue_monitoring"
    )

    assert result.reasoning.projected_shortage == 0


def test_infeasible_reasoning():

    result = make_agent(
        ValidReasoningProvider(),
        scenario="infeasible",
    ).run(make_event())

    assert result.reasoning_source == "groq"

    assert result.outcome == (
        "optimization_infeasible"
    )

    assert result.reasoning.recommendation == (
        "escalate_shortage"
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"department_code": "ER"},
        {"projected_shortage": 99},
        {"projected_shortage": None},
        {"projected_shortage": "2"},
        {"projected_shortage": -1},
        {"outcome": "no_shortage"},
        {"recommendation": "continue_monitoring"},
        {"recommendation": "transfer_patient"},
        {"evidence_refs": []},
        {"evidence_refs": ["invented-bed"]},
        {"evidence_refs": ["duplicate", "duplicate"]},
        {"execution_performed": True},
    ],
)
def test_invalid_reasoning_falls_back(changes):

    provider = ModifiedReasoningProvider(
        **changes
    )

    result = make_agent(provider).run(
        make_event()
    )

    assert result.reasoning_source == (
        "deterministic_fallback"
    )

    assert result.reasoning.projected_shortage == 2

    assert result.outcome == (
        "synthetic_plan_review"
    )

    assert result.errors[-1].error_code == (
        "inconsistent_response"
    )

    assert result.execution_performed is False


def test_reasoning_timeout():

    result = make_agent(
        FailingReasoningProvider()
    ).run(make_event())

    assert result.reasoning_source == (
        "deterministic_fallback"
    )

    assert result.errors[-1].error_code == (
        "llm_failure"
    )

    assert result.assessment.projected_shortage == 2

    assert result.optimization.status == "feasible"


def test_no_provider():

    result = make_agent().run(make_event())

    assert result.reasoning_source == (
        "deterministic_fallback"
    )

    assert not result.errors


def test_unknown_department_skips_llm():

    provider = ValidReasoningProvider()

    result = make_agent(provider).run(
        make_event("UNKNOWN")
    )

    assert provider.calls == 0

    assert result.outcome == "insufficient_data"

    assert result.reasoning.projected_shortage is None


def test_invalid_forecast_skips_llm():

    provider = ValidReasoningProvider()

    result = make_agent(provider).run(
        make_event(hours=8)
    )

    assert provider.calls == 0

    assert result.snapshot is not None

    assert result.assessment is None


def test_missing_planning_evidence_skips_llm():

    provider = ValidReasoningProvider()

    result = make_agent(
        provider,
        scenario="insufficient_data",
    ).run(make_event())

    assert provider.calls == 0

    assert result.outcome == "insufficient_data"


def test_minimal_evidence_payload():

    provider = ValidReasoningProvider()

    make_agent(provider).run(make_event())

    evidence = provider.last_evidence

    assert evidence["synthetic_only"] is True

    assert evidence["projected_shortage"] == 2

    assert "description" not in evidence

    assert "event" not in evidence

    assert "errors" not in evidence

    assert "traces" not in evidence

    assert evidence["optimization"]["executable"] is False


def test_reasoning_preserves_safety_controls():

    result = make_agent(
        ValidReasoningProvider()
    ).run(make_event())

    assert result.executable is False

    assert result.execution_performed is False

    assert result.resource_change_requires_approval

    assert result.backend_revalidation_required


def test_fallback_trace():

    result = make_agent(
        FailingReasoningProvider()
    ).run(make_event())

    activities = [
        trace.activity
        for trace in result.traces
    ]

    assert "reasoning_fallback" in activities

    assert activities[-1] == "result_finalized"


def test_evidence_references_preserved():

    result = make_agent(
        ValidReasoningProvider()
    ).run(make_event())

    assert set(result.reasoning.evidence_refs) == set(
        result.finding.evidence_refs
    )

    assert len(result.reasoning.evidence_refs) == 5
