"""Demonstrate the complete synthetic planning pipeline."""

import argparse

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

from agents.tools.optimization_adapter import (
    OptimizationAdapter,
    InvalidOptimizationResponse,
)

from agents.tools.simulation_adapter import (
    SimulationAdapter,
    InvalidSimulationResponse,
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--department", default="ICU")
    parser.add_argument("--hours", type=int, default=6)

    parser.add_argument(
        "--scenario",
        choices=[
            "feasible",
            "infeasible",
            "insufficient_data",
        ],
        default="insufficient_data",
    )

    args = parser.parse_args()

    resources = ResourceAdapter(
        MockResourceProvider()
    )

    forecasts = ForecastingAdapter(
        MockForecastProvider()
    )

    optimizer = OptimizationAdapter(
        MockOptimizationProvider(args.scenario)
    )

    simulator = SimulationAdapter(
        MockSimulationProvider()
    )

    try:
        snapshot = resources.get_bed_snapshot(
            args.department
        )

        assessment = forecasts.assess_bed_demand(
            snapshot,
            args.hours,
        )

        print("\nDemand assessment:")
        print(assessment.model_dump_json(indent=2))

        if not assessment.optimization_required:

            print("\nStatus: no_shortage")
            print("Optimization skipped.")
            print("Simulation skipped.")
            print("Execution performed: False")

            return

        optimization = optimizer.optimize(
            assessment
        )

        print("\nOptimization response:")
        print(optimization.model_dump_json(indent=2))

        if optimization.status != "feasible":

            print("\nStatus:", optimization.status)
            print("Simulation skipped.")
            print("Execution performed: False")

            return

        simulation = simulator.simulate(
            assessment,
            optimization,
        )

        print("\nHypothetical simulation:")
        print(simulation.model_dump_json(indent=2))

        print(
            "\nHypothetical shortage reduction:",
            simulation.shortage_reduction,
        )

        print("Status: synthetic_scenario_completed")
        print("Executable recommendation: False")
        print("Execution performed: False")

    except (
        AgentError,
        InvalidOptimizationResponse,
        InvalidSimulationResponse,
    ) as exc:

        print("Planning pipeline failed:", str(exc))

        raise SystemExit(1)


if __name__ == "__main__":
    main()
