"""Demonstrate synthetic staffing demand assessment."""

import argparse

from agents.core.exceptions import AgentError

from agents.tools.mock_staff_provider import (
    MockStaffProvider,
)

from agents.tools.staff_resource_adapter import (
    StaffResourceAdapter,
)

from agents.tools.mock_staff_forecast_provider import (
    MockStaffForecastProvider,
)

from agents.tools.staff_forecasting_adapter import (
    StaffForecastingAdapter,
)


def main():

    parser = argparse.ArgumentParser(
        description="HospitalAgent staffing forecast demo."
    )

    parser.add_argument(
        "--department",
        default="ICU",
    )

    parser.add_argument(
        "--shift",
        default="day",
    )

    parser.add_argument(
        "--hours",
        type=int,
        default=6,
    )

    parser.add_argument(
        "--full",
        action="store_true",
    )

    args = parser.parse_args()

    resources = StaffResourceAdapter(
        MockStaffProvider()
    )

    forecasts = StaffForecastingAdapter(
        MockStaffForecastProvider()
    )

    try:

        snapshot = resources.get_staff_snapshot(
            args.department,
            args.shift,
        )

        assessment = forecasts.assess_staff_demand(
            snapshot,
            args.hours,
        )

    except AgentError as exc:

        print("STAFF FORECAST ERROR")
        print("Error code:", exc.error_code)
        print("Message:", str(exc))

        return 1

    print("=" * 60)
    print("HOSPITALAGENT - STAFF DEMAND ASSESSMENT")
    print("=" * 60)

    print("Assessment ID:", assessment.assessment_id)
    print("Snapshot ID:", assessment.snapshot_id)
    print("Forecast ID:", assessment.forecast_id)

    print("Department:", assessment.department_code)
    print("Shift:", assessment.shift)
    print("Forecast hours:", assessment.forecast_hours)

    print("\nRESOURCE SUMMARY")

    print("Assigned staff:", snapshot.total_staff)
    print("Available staff:", snapshot.available_staff)

    print("\nROLE-SPECIFIC ASSESSMENT")

    for role in assessment.role_assessments:

        print("\nRole:", role.role)

        print("  Required:", role.required_staff)

        print("  Assigned:", role.total_staff)

        print("  Available:", role.available_staff)

        print("  On duty:", role.on_duty_staff)

        print("  Busy:", role.busy_staff)

        print("  Off duty:", role.off_duty_staff)

        print("  On leave:", role.on_leave_staff)

        print("  Assumed coverage:", role.assumed_coverage)

        print("  Projected shortage:", role.projected_shortage)

        workload = role.average_workload_score

        print(
            "  Average workload:",
            workload if workload is not None else "N/A",
        )

    print("\nASSESSMENT SUMMARY")

    print(
        "Total required:",
        assessment.total_required_staff,
    )

    print(
        "Total assumed coverage:",
        assessment.total_assumed_coverage,
    )

    print(
        "Total projected shortage:",
        assessment.total_projected_shortage,
    )

    print(
        "Optimization required:",
        assessment.optimization_required,
    )

    print(
        "Resource source:",
        assessment.resource_data_source,
    )

    print(
        "Forecast source:",
        assessment.forecast_data_source,
    )

    print(
        "Coverage policy:",
        assessment.coverage_policy,
    )

    print("\nASSUMPTIONS")

    for assumption in assessment.assumptions:

        print("-", assumption)

    if args.full:

        print("\nFULL ASSESSMENT JSON")

        print(
            assessment.model_dump_json(indent=2)
        )

    return 0


if __name__ == "__main__":

    raise SystemExit(main())
