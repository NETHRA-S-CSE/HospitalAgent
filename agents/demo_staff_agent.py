"""Command-line demonstration of the Staff Agent."""

import argparse

from pydantic import ValidationError

from agents.core.exceptions import AgentError

from agents.core.models import HospitalEvent

from agents.core.staff_agent_models import (
    StaffAgentInput,
)

from agents.staff_agent import StaffAgent

from agents.tools.staff_reasoning_provider import (
    GroqStaffReasoningProvider,
)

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


class ZeroRequirementProvider(
    MockStaffForecastProvider
):
    """Controlled synthetic no-shortage scenario."""

    def predict_staff_demand(
        self,
        request,
    ):

        result = super().predict_staff_demand(
            request
        )

        for role in result["role_requirements"]:

            role["required_staff"] = 0

        result["assumptions"].append(
            "Controlled zero-requirement demonstration only."
        )

        return result


class FailingOptimizationProvider(
    MockStaffOptimizationProvider
):
    """Controlled provider failure for demonstration."""

    def optimize_staff(
        self,
        request,
    ):

        raise RuntimeError(
            "Controlled optimization provider failure."
        )


class FailingResourceProvider(
    MockStaffProvider
):
    """Controlled resource provider failure."""

    def list_staff(
        self,
        department_code,
        shift,
    ):

        raise RuntimeError(
            "Controlled resource provider failure."
        )


class FailingForecastProvider(
    MockStaffForecastProvider
):
    """Controlled forecasting provider failure."""

    def predict_staff_demand(
        self,
        request,
    ):

        raise RuntimeError(
            "Controlled forecasting provider failure."
        )


def print_result(result):

    print("\n" + "=" * 65)

    print("HOSPITALAGENT - STAFF MANAGEMENT AGENT")

    print("=" * 65)

    print(f"Run ID: {result.run_id}")

    print(f"Department: {result.event.department_code}")

    print(f"Shift: {result.shift.value}")

    print(
        f"Forecast horizon: "
        f"{result.event.forecast_hours} hours"
    )

    print(f"Outcome: {result.outcome}")

    if result.snapshot is not None:

        snapshot = result.snapshot

        print("\nSTAFF RESOURCE SNAPSHOT")

        print(f"Total staff: {snapshot.total_staff}")

        print(f"Available staff: {snapshot.available_staff}")

        print(f"On duty: {snapshot.on_duty_staff}")

        print(f"Busy: {snapshot.busy_staff}")

        print(f"Off duty: {snapshot.off_duty_staff}")

        print(f"On leave: {snapshot.on_leave_staff}")

        print(f"Data source: {snapshot.data_source.value}")

    if result.assessment is not None:

        assessment = result.assessment

        print("\nSTAFF DEMAND ASSESSMENT")

        print(
            f"Required staff: "
            f"{assessment.total_required_staff}"
        )

        print(
            f"Assumed coverage: "
            f"{assessment.total_assumed_coverage}"
        )

        print(
            f"Projected shortage: "
            f"{assessment.total_projected_shortage}"
        )

        print("\nROLE-SPECIFIC ASSESSMENT")

        for role in assessment.role_assessments:

            print(
                f"  {role.role}: "
                f"required={role.required_staff}, "
                f"coverage={role.assumed_coverage}, "
                f"shortage={role.projected_shortage}, "
                f"average workload={role.average_workload_score}"
            )

    if result.optimization is not None:

        optimization = result.optimization

        print("\nOPTIMIZATION RESULT")

        print(f"Status: {optimization.status}")

        print(
            f"Requested shortage: "
            f"{optimization.total_requested_shortage}"
        )

        print(
            f"Hypothetical coverage: "
            f"{optimization.total_covered_shortage}"
        )

        print(
            f"Hypothetical remaining shortage: "
            f"{optimization.total_remaining_shortage}"
        )

        print("\nROLE-SPECIFIC COVERAGE")

        for role in optimization.role_coverage:

            print(
                f"  {role.role}: "
                f"requested={role.requested_shortage}, "
                f"covered={role.covered_shortage}"
            )

    print("\nSTRUCTURED REASONING")

    print(
        f"Projected shortage: "
        f"{result.reasoning.projected_shortage}"
    )

    print(
        f"Recommendation: "
        f"{result.reasoning.recommendation}"
    )

    print(
        f"Reasoning source: "
        f"{result.reasoning_source}"
    )

    print("\nFINDING")

    print(f"Status: {result.finding.status.value}")

    print(f"Severity: {result.finding.severity.value}")

    print(result.finding.summary)

    print("\nEVIDENCE REFERENCES")

    for reference in result.reasoning.evidence_refs:

        print(f"  - {reference}")

    print("\nERRORS")

    if not result.errors:

        print("  None")

    for error in result.errors:

        print(
            f"  {error.error_code}: "
            f"{error.message}"
        )

    print("\nAGENT TRACE")

    for index, trace in enumerate(
        result.traces,
        start=1,
    ):

        print(
            f"  {index}. {trace.activity}: "
            f"{trace.message}"
        )

    print("\nSAFETY FLAGS")

    print(f"Synthetic only: {result.synthetic_only}")

    print(f"Executable: {result.executable}")

    print(
        f"Execution performed: "
        f"{result.execution_performed}"
    )

    print(
        f"Resource change requires approval: "
        f"{result.resource_change_requires_approval}"
    )

    print(
        f"Backend revalidation required: "
        f"{result.backend_revalidation_required}"
    )

    print("=" * 65)


def main():

    parser = argparse.ArgumentParser(
        description="HospitalAgent Staff Agent demonstration."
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
        "--event",
        default="staff_shortage",
    )

    parser.add_argument(
        "--no-optimization",
        action="store_true",
    )

    parser.add_argument(
        "--no-shortage",
        action="store_true",
    )

    parser.add_argument(
        "--fail-optimization",
        action="store_true",
    )

    parser.add_argument(
        "--fail-resource",
        action="store_true",
    )

    parser.add_argument(
        "--fail-forecast",
        action="store_true",
    )

    parser.add_argument(
        "--full",
        action="store_true",
    )

    parser.add_argument(
        "--groq",
        action="store_true",
        help="Enable optional Groq structured reasoning.",
    )

    args = parser.parse_args()

    if args.no_optimization and args.fail_optimization:

        parser.error(
            "--no-optimization and --fail-optimization "
            "cannot be combined."
        )

    if args.no_shortage and args.fail_forecast:

        parser.error(
            "--no-shortage and --fail-forecast "
            "cannot be combined."
        )

    resource_provider = (
        FailingResourceProvider()
        if args.fail_resource
        else MockStaffProvider()
    )

    if args.fail_forecast:

        forecast_provider = FailingForecastProvider()

    elif args.no_shortage:

        forecast_provider = ZeroRequirementProvider()

    else:

        forecast_provider = MockStaffForecastProvider()

    if args.no_optimization:

        optimizer = None

    else:

        optimization_provider = (
            FailingOptimizationProvider()
            if args.fail_optimization
            else MockStaffOptimizationProvider(
                status=args.scenario
            )
        )

        optimizer = StaffOptimizationAdapter(
            optimization_provider
        )

    agent = StaffAgent(
        resources=StaffResourceAdapter(
            resource_provider
        ),
        forecasts=StaffForecastingAdapter(
            forecast_provider
        ),
        optimizer=optimizer,
        reasoning_provider=(
            GroqStaffReasoningProvider()
            if args.groq
            else None
        ),
    )

    try:

        event = HospitalEvent(
            event_type=args.event,
            department_code=args.department,
            description="Synthetic Staff Agent demonstration.",
            forecast_hours=args.hours,
        )

        agent_input = StaffAgentInput(
            event=event,
            shift=args.shift.strip().lower(),
        )

        result = agent.run(agent_input)

    except (ValidationError, AgentError) as error:

        print(f"Invalid Staff Agent input: {error}")

        return 1

    if args.full:

        print(
            result.model_dump_json(indent=2)
        )

    else:

        print_result(result)

    return 0


if __name__ == "__main__":

    raise SystemExit(main())
