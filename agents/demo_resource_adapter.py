"""Demonstrate the validated synthetic resource adapter."""

import argparse

from agents.core.exceptions import AgentError

from agents.tools.mock_provider import (
    MockResourceProvider,
)

from agents.tools.resource_adapter import (
    ResourceAdapter,
)


def main():

    parser = argparse.ArgumentParser(
        description="HospitalAgent resource adapter demo"
    )

    parser.add_argument(
        "--department",
        default="ICU",
    )

    args = parser.parse_args()

    provider = MockResourceProvider()
    adapter = ResourceAdapter(provider)

    try:
        snapshot = adapter.get_bed_snapshot(
            args.department
        )

    except AgentError as exc:
        print("Resource adapter failed.")
        print("Error code:", exc.error_code)
        print("Message:", str(exc))

        raise SystemExit(1)

    print("=" * 50)
    print("HospitalAgent - Resource Adapter")
    print("=" * 50)

    print("\nValidated capacity snapshot:")

    print(
        snapshot.model_dump_json(indent=2)
    )

    print(
        "\nOccupancy rate:",
        snapshot.occupancy_rate,
        "%",
    )

    print(
        "Data source:",
        snapshot.data_source.value,
    )

    print(
        "Resource changes performed: False"
    )


if __name__ == "__main__":
    main()
