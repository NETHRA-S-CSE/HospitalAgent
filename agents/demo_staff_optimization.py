"""End-to-end synthetic staffing optimization demo."""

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

from agents.tools.mock_staff_optimization_provider import (
    MockStaffOptimizationProvider,
)

from agents.tools.staff_optimization_adapter import (
    StaffOptimizationAdapter,
)


class NoShortageDemoProvider(
    MockStaffForecastProvider
):
    """Controlled no-shortage demonstration fixture."""

    def predict_staff_demand(
        self,
        request,
    ):

        result = super().predict_staff_demand(
            request
        )

        for item in result["role_requirements"]:

            item["required_staff"] = 0

        result["assumptions"].append(
            "Controlled zero-requirement test scenario."
        )

        return result


def main():

    parser = argparse.ArgumentParser(
        description="HospitalAgent staff optimization demo."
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
        "--scenario",
        choices=[
            "feasible",
            "infeasible",
            "insufficient_data",
        ],
        default="insufficient_data",
    )

    parser.add_argument(
        "--no-shortage",
        action="store_true",
    )

    parser.add_argument(
        "--full",
        action="store_true",
    )

    args = parser.parse_args()

    resources = StaffResourceAdapter(
        MockStaffProvider()
    )

    forecast_provider = (
        NoShortageDemoProvider()
        if args.no_shortage
        else MockStaffForecastProvider()
    )

    forecasts = StaffForecastingAdapter(
        forecast_provider
    )

    optimizer = StaffOptimizationAdapter(
        MockStaffOptimizationProvider(
            status=args.scenario
        )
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

        print("=" * 60)
        print("HOSPITALAGENT - STAFF OPTIMIZATION")
        print("=" * 60)

        print("Department:", assessment.department_code)
        print("Shift:", assessment.shift)
        print("Forecast hours:", assessment.forecast_hours)

        print("\nSTAFF DEMAND ASSESSMENT")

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

        for role in assessment.role_assessments:

            print(
                f"  {role.role}: "
                f"required={role.required_staff}, "
                f"coverage={role.assumed_coverage}, "
                f"shortage={role.projected_shortage}"
            )

        if not assessment.optimization_required:

            print("\nOPTIMIZATION SKIPPED")
            print("Reason: No projected staffing shortage.")
            print("Recommendation: Continue monitoring.")
            print("Execution performed: False")

            if args.full:

                print(assessment.model_dump_json(indent=2))

            return 0

        result = optimizer.optimize(
            assessment
        )

    except AgentError as exc:

        print("\nSTAFF OPTIMIZATION ERROR")
        print("Error code:", exc.error_code)
        print("Message:", str(exc))

        return 1

    print("\nOPTIMIZATION RESULT")

    print("Optimization ID:", result.optimization_id)
    print("Assessment ID:", result.assessment_id)
    print("Status:", result.status)

    print(
        "Requested shortage:",
        result.total_requested_shortage,
    )

    print(
        "Hypothetical coverage:",
        result.total_covered_shortage,
    )

    print(
        "Remaining shortage:",
        result.total_remaining_shortage,
    )

    print(
        "Coverage rate (%):",
        result.coverage_rate_pct,
    )

    print("\nROLE-SPECIFIC OPTIMIZATION")

    for role in result.role_coverage:

        print(
            f"  {role.role}: "
            f"requested={role.requested_shortage}, "
            f"covered={role.covered_shortage}, "
            f"remaining={role.remaining_shortage}"
        )

    print("\nEXPLANATION")
    print(result.explanation)

    print("\nCONSTRAINTS")

    for constraint in result.constraints:

        print("-", constraint)

    print("\nSAFETY AND PROVENANCE")

    print("Data source:", result.data_source)
    print("Synthetic only:", result.synthetic_only)
    print("Hypothetical:", result.hypothetical)
    print("Executable:", result.executable)
    print("Execution performed:", result.execution_performed)

    print(
        "Resource change requires approval:",
        result.resource_change_requires_approval,
    )

    print(
        "Backend revalidation required:",
        result.backend_revalidation_required,
    )

    if args.full:

        print("\nFULL OPTIMIZATION JSON")

        print(
            result.model_dump_json(indent=2)
        )

    return 0


if __name__ == "__main__":

    raise SystemExit(main())
