"""Standalone Bed Management Agent demonstration."""

import argparse

from pydantic import ValidationError

from agents.bed_agent import BedAgent

from agents.tools.bed_reasoning_provider import (
    GroqBedReasoningProvider,
)

from agents.core.enums import EventType
from agents.core.models import HospitalEvent
from agents.core.exceptions import AgentError

from agents.tools.mock_provider import (
    MockResourceProvider,
)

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


def main():

    parser = argparse.ArgumentParser(
        description="HospitalAgent Bed Agent"
    )

    parser.add_argument(
        "--department",
        default="ICU",
    )

    parser.add_argument(
        "--hours",
        type=int,
        default=6,
    )

    parser.add_argument(
        "--scenario",
        choices=[
            "feasible",
            "infeasible",
            "insufficient_data",
        ],
        default="insufficient_data",
    )

    parser.add_argument(
        "--no-optimization",
        action="store_true",
    )

    parser.add_argument(
        "--no-simulation",
        action="store_true",
    )

    parser.add_argument(
        "--full",
        action="store_true",
    )

    parser.add_argument(
        "--groq",
        action="store_true",
        help="Enable optional live Groq reasoning.",
    )

    args = parser.parse_args()

    resources = ResourceAdapter(
        MockResourceProvider()
    )

    forecasts = ForecastingAdapter(
        MockForecastProvider()
    )

    optimizer = (
        None
        if args.no_optimization
        else OptimizationAdapter(
            MockOptimizationProvider(args.scenario)
        )
    )

    simulator = (
        None
        if args.no_simulation
        else SimulationAdapter(
            MockSimulationProvider()
        )
    )

    agent = BedAgent(
        resources=resources,
        forecasts=forecasts,
        optimizer=optimizer,
        simulator=simulator,

        reasoning_provider=(
            GroqBedReasoningProvider()
            if args.groq
            else None
        ),
    )

    try:

        event = HospitalEvent(
            event_type=EventType.RESOURCE_CHECK,

            department_code=args.department,

            description="Synthetic bed resource assessment.",

            forecast_hours=args.hours,
        )

        result = agent.run(event)

    except (
        ValidationError,
        AgentError,
        ValueError,
    ):

        print("Bed Agent input validation failed.")

        raise SystemExit(1)

    print("=" * 60)
    print("HospitalAgent - Bed Management Agent")
    print("=" * 60)

    print("Run ID:", result.run_id)

    print("Department:", result.event.department_code)

    print("Outcome:", result.outcome)

    if result.snapshot is not None:

        print("Total beds:", result.snapshot.total_beds)

        print("Available beds:", result.snapshot.available_beds)

        print("Occupancy rate:", result.snapshot.occupancy_rate)

    if result.assessment is not None:

        print(
            "Predicted additional demand:",
            result.assessment.predicted_additional_demand,
        )

        print(
            "Projected shortage:",
            result.assessment.projected_shortage,
        )

    if result.optimization is not None:

        print(
            "Optimization status:",
            result.optimization.status,
        )

    if result.simulation is not None:

        print(
            "Hypothetical simulated shortage:",
            result.simulation.simulated_shortage,
        )

    print(
        "Recommendation:",
        result.reasoning.recommendation,
    )

    print("Reasoning source:", result.reasoning_source)

    print("\nFinding:")
    print(result.finding.summary)

    print("\nAgent activity:")

    for trace in result.traces:

        print(
            f"- {trace.activity}: {trace.message}"
        )

    if result.errors:

        print("\nErrors:")

        for error in result.errors:

            print(
                f"- {error.error_code}: {error.message}"
            )

    print("\nExecutable:", result.executable)

    print(
        "Execution performed:",
        result.execution_performed,
    )

    if args.full:

        print("\nComplete validated result:")
        print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()

