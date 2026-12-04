"""Demonstrate resource and forecasting adapter integration."""

import argparse

from agents.core.exceptions import AgentError

from agents.tools.mock_provider import (
    MockResourceProvider,
)

from agents.tools.mock_forecast_provider import (
    MockForecastProvider,
)

from agents.tools.resource_adapter import (
    ResourceAdapter,
)

from agents.tools.forecasting_adapter import (
    ForecastingAdapter,
)


def main():

    parser = argparse.ArgumentParser(
        description="HospitalAgent forecast adapter"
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

    args = parser.parse_args()

    resource_adapter = ResourceAdapter(
        MockResourceProvider()
    )

    forecast_adapter = ForecastingAdapter(
        MockForecastProvider()
    )

    try:
        snapshot = (
            resource_adapter.get_bed_snapshot(
                args.department
            )
        )

        assessment = (
            forecast_adapter.assess_bed_demand(
                snapshot,
                args.hours,
            )
        )

    except AgentError as exc:

        print("Forecast assessment failed.")
        print("Error code:", exc.error_code)
        print("Message:", str(exc))

        raise SystemExit(1)

    print("=" * 50)
    print("HospitalAgent - Forecast Adapter")
    print("=" * 50)

    print("\nResource snapshot:")
    print(snapshot.model_dump_json(indent=2))

    print("\nValidated demand assessment:")
    print(assessment.model_dump_json(indent=2))

    print(
        "\nOptimization required:",
        assessment.optimization_required,
    )

    print("Resource changes performed: False")


if __name__ == "__main__":
    main()
