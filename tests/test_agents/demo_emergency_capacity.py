'''Reusable synthetic emergency capacity integration demonstration.

Member 1 integration verification.
No external API calls, database writes, or resource execution.
'''

import argparse
import json
import runpy

from datetime import timedelta
from pathlib import Path
from time import perf_counter

from agents.core.models import utc_now

from agents.core.exceptions import InvalidResourceDataError

from agents.core.emergency_capacity_models import (
    EmergencyCapacityAssessment,
)

from agents.tools.emergency_capacity_assessor import (
    EmergencyCapacityAssessor,
)

from agents.tools.emergency_evidence_gate import (
    EmergencyEvidenceNotReadyError,
)


make_evidence = runpy.run_path(
    str(
        Path(__file__).with_name(
            "test_emergency_demand_validator.py"
        )
    )
)["make_evidence"]


SCENARIOS = (
    "included",
    "additional",
    "large-surge",
    "no-equipment-demand",
    "empty-equipment",
    "missing-equipment",
    "stale-equipment",
    "unknown-scope",
    "contradictory-demand",
)


def build_scenario(name):

    if name == "included":

        return (
            make_evidence(
                scope="included_in_forecast",
            ),
            (2, 3, 2),
            None,
        )

    if name == "additional":

        return (
            make_evidence(
                scope="additional_to_forecast",
            ),
            (5, 6, 2),
            None,
        )

    if name == "large-surge":

        return (
            make_evidence(
                scope="additional_to_forecast",
                beds=10,
            ),
            (12, 6, 2),
            None,
        )

    if name == "no-equipment-demand":

        evidence = make_evidence(
            scope="included_in_forecast",
        )

        requirements = (
            evidence.agent_input.context.resource_requirements
        )

        requirements.equipment_requirements = []

        return evidence, (2, 3, 0), None

    if name == "empty-equipment":

        evidence = make_evidence(
            scope="included_in_forecast",
        )

        snapshot = evidence.equipment_snapshot

        payload = snapshot.model_dump(mode="python")

        payload["total_equipment"] = 0

        payload["category_summaries"] = []

        evidence.equipment_snapshot = (
            type(snapshot).model_validate(payload)
        )

        return evidence, (2, 3, 3), None

    if name == "missing-equipment":

        evidence = make_evidence()

        evidence.equipment_snapshot = None

        return (
            evidence,
            None,
            EmergencyEvidenceNotReadyError,
        )

    if name == "stale-equipment":

        evidence = make_evidence()

        evidence.equipment_snapshot.captured_at = (
            utc_now() - timedelta(seconds=1000)
        )

        return (
            evidence,
            None,
            EmergencyEvidenceNotReadyError,
        )

    if name == "unknown-scope":

        return (
            make_evidence(scope="unknown"),
            None,
            EmergencyEvidenceNotReadyError,
        )

    if name == "contradictory-demand":

        return (
            make_evidence(
                scope="included_in_forecast",
                beds=100,
            ),
            None,
            InvalidResourceDataError,
        )

    raise ValueError(
        f"Unknown demonstration scenario: {name}"
    )


def print_assessment(result):

    print("Department:", result.department_code)

    print("Shift:", result.shift.value)

    print("Forecast hours:", result.forecast_hours)

    print("Demand scope:", result.demand_scope)

    bed = result.bed_assessment

    print()
    print("BED CAPACITY")

    print("Baseline demand:", bed.baseline_demand)

    print("Incremental demand:", bed.incremental_demand)

    print("Adjusted demand:", bed.adjusted_demand)

    print("Available beds:", bed.available_beds)

    print("Baseline shortage:", bed.baseline_shortage)

    print("Adjusted shortage:", bed.adjusted_shortage)

    print()
    print("STAFF CAPACITY")

    for item in result.staff_assessments:

        print(
            f"{item.role}: "
            f"baseline={item.baseline_required_staff}, "
            f"incremental={item.incremental_required_staff}, "
            f"coverage={item.assumed_coverage}, "
            f"shortage={item.adjusted_shortage}"
        )

    print(
        "Total staff shortage:",
        result.total_adjusted_staff_shortage,
    )

    print()
    print("EQUIPMENT CAPACITY")

    if not result.equipment_assessments:

        print("No explicit equipment demand.")

    for item in result.equipment_assessments:

        print(
            f"{item.category}: "
            f"observed={item.observed_total_equipment}, "
            f"available={item.available_equipment}, "
            f"required={item.required_equipment}, "
            f"shortage={item.projected_shortage}"
        )

    print(
        "Total equipment shortage:",
        result.total_equipment_shortage,
    )

    print()
    print("ASSESSMENT SUMMARY")

    print(
        "Shortage dimensions:",
        result.shortage_dimensions,
    )

    print(
        "Optimization required:",
        result.optimization_required,
    )

    print("Assessment ID:", result.assessment_id)

    print("Evidence ID:", result.evidence_id)

    print("Readiness ID:", result.readiness_id)

    print("Resolution ID:", result.resolution_id)

    print("Evidence references:", len(result.evidence_refs))

    print()
    print("SAFETY RESTRICTIONS")

    print("Synthetic only:", result.synthetic_only)

    print("Executable:", result.executable)

    print("Execution performed:", result.execution_performed)

    print(
        "Human approval required:",
        result.resource_change_requires_approval,
    )

    print(
        "Backend revalidation required:",
        result.backend_revalidation_required,
    )


def run_scenario(assessor, name, full=False):

    print()
    print("=" * 75)
    print("SCENARIO:", name.upper())
    print("=" * 75)

    evidence, expected, expected_error = (
        build_scenario(name)
    )

    original = evidence.model_dump(mode="json")

    started = perf_counter()

    try:

        result = assessor.assess(evidence)

    except (
        EmergencyEvidenceNotReadyError,
        InvalidResourceDataError,
    ) as error:

        elapsed_ms = (
            perf_counter() - started
        ) * 1000

        if (
            expected_error is None
            or not isinstance(error, expected_error)
        ):

            raise

        assert (
            evidence.model_dump(mode="json")
            == original
        )

        print("Assessment blocked as expected.")

        print("Error type:", type(error).__name__)

        print("Reason:", str(error))

        print(
            f"Assessment latency: {elapsed_ms:.2f} ms"
        )

        print("Scenario verification: PASSED")

        return {
            "scenario": name,
            "status": "blocked_as_expected",
            "error_type": type(error).__name__,
            "latency_ms": round(elapsed_ms, 3),
        }

    elapsed_ms = (
        perf_counter() - started
    ) * 1000

    if expected_error is not None:

        raise AssertionError(
            f"{name}: expected evidence rejection."
        )

    actual = (
        result.adjusted_bed_shortage,
        result.total_adjusted_staff_shortage,
        result.total_equipment_shortage,
    )

    assert actual == expected, (
        f"{name}: expected {expected}, got {actual}"
    )

    assert result.evidence_id == evidence.evidence_id

    assert result.evidence_refs == (
        evidence.collect_evidence_refs()
    )

    assert result.synthetic_only is True

    assert result.executable is False

    assert result.execution_performed is False

    assert result.resource_change_requires_approval is True

    assert result.backend_revalidation_required is True

    assert (
        evidence.model_dump(mode="json")
        == original
    )

    restored = (
        EmergencyCapacityAssessment.model_validate_json(
            result.model_dump_json()
        )
    )

    assert restored == result

    print_assessment(result)

    print()
    print("Expected shortages:", expected)

    print("Actual shortages:", actual)

    print("Provenance verification: PASSED")

    print("Input immutability: PASSED")

    print("JSON roundtrip: PASSED")

    print("Safety verification: PASSED")

    print(
        f"Assessment latency: {elapsed_ms:.2f} ms"
    )

    print("Scenario verification: PASSED")

    if full:

        print()
        print("COMPLETE ASSESSMENT JSON")

        print(
            result.model_dump_json(indent=2)
        )

    return {
        "scenario": name,
        "status": "assessment_passed",
        "bed_shortage": actual[0],
        "staff_shortage": actual[1],
        "equipment_shortage": actual[2],
        "latency_ms": round(elapsed_ms, 3),
    }


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Synthetic emergency capacity "
            "integration demonstration."
        ),
    )

    parser.add_argument(
        "--scenario",
        choices=(*SCENARIOS, "all"),
        default="all",
    )

    parser.add_argument(
        "--full",
        action="store_true",
        help="Print complete assessment JSON.",
    )

    args = parser.parse_args()

    assessor = EmergencyCapacityAssessor()

    selected = (
        SCENARIOS
        if args.scenario == "all"
        else (args.scenario,)
    )

    results = []

    for name in selected:

        results.append(
            run_scenario(
                assessor,
                name,
                full=args.full,
            )
        )

    successful = sum(
        item["status"] == "assessment_passed"
        for item in results
    )

    blocked = sum(
        item["status"] == "blocked_as_expected"
        for item in results
    )

    print()
    print("=" * 75)
    print("INTEGRATION DEMONSTRATION SUMMARY")
    print("=" * 75)

    print("Scenarios executed:", len(results))

    print("Successful assessments:", successful)

    print("Correctly blocked scenarios:", blocked)

    print("Failed verifications: 0")

    print("Resource execution performed: False")

    print("Joint optimization performed: False")

    print()
    print(json.dumps(results, indent=2))

    print()
    print("ALL SELECTED SCENARIOS PASSED.")

    return 0


if __name__ == "__main__":

    raise SystemExit(main())
