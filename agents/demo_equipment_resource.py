"""Demonstrate validated synthetic equipment resource evidence."""

import argparse
import sys

from agents.core.enums import DataSource

from agents.core.exceptions import AgentError

from agents.core.equipment_models import (
    EquipmentCapacitySnapshot,
)

from agents.tools.mock_equipment_provider import (
    DEPARTMENT_CODES,
    MockEquipmentProvider,
)

from agents.tools.equipment_resource_adapter import (
    EquipmentResourceAdapter,
)


class EmptyEquipmentProvider:
    """Simulate a confirmed empty equipment result."""

    data_source = DataSource.SYNTHETIC_MOCK

    def list_equipment(self, department_code: str) -> list[dict]:

        if department_code not in DEPARTMENT_CODES:

            from agents.core.exceptions import (
                InvalidResourceDataError,
            )

            raise InvalidResourceDataError(
                "Unknown equipment department."
            )

        return []


class FailingEquipmentProvider:
    """Simulate a resource provider failure."""

    data_source = DataSource.SYNTHETIC_MOCK

    def list_equipment(self, department_code: str) -> list[dict]:

        raise RuntimeError(
            "Synthetic equipment provider unavailable."
        )


def build_adapter(
    scenario: str = "normal",
) -> EquipmentResourceAdapter:

    if scenario == "normal":

        provider = MockEquipmentProvider()

    elif scenario == "empty":

        provider = EmptyEquipmentProvider()

    elif scenario == "failure":

        provider = FailingEquipmentProvider()

    else:

        raise ValueError(
            "Unsupported equipment demonstration scenario."
        )

    return EquipmentResourceAdapter(provider)


def format_percentage(value):

    if value is None:

        return "N/A"

    return f"{value:.2f}%"


def print_snapshot(
    snapshot: EquipmentCapacitySnapshot,
    full: bool = False,
):

    print()
    print("=" * 65)
    print("HOSPITALAGENT - EQUIPMENT RESOURCE SNAPSHOT")
    print("=" * 65)

    print("Snapshot ID:", snapshot.snapshot_id)

    print("Department:", snapshot.department_code)

    print("Data source:", snapshot.data_source.value)

    print("Captured at:", snapshot.captured_at.isoformat())

    print()
    print("EQUIPMENT CAPACITY")
    print("-" * 65)

    print("Total equipment:", snapshot.total_equipment)

    print("Available:", snapshot.available_equipment)

    print("In use:", snapshot.in_use_equipment)

    print("Maintenance:", snapshot.maintenance_equipment)

    print("Reserved:", snapshot.reserved_equipment)

    print(
        "Availability rate:",
        format_percentage(snapshot.availability_rate),
    )

    print(
        "Average utilization:",
        format_percentage(snapshot.average_utilization_pct),
    )

    print()
    print("CATEGORY BREAKDOWN")
    print("-" * 65)

    if not snapshot.category_summaries:

        print("Confirmed empty equipment result.")

    for summary in snapshot.category_summaries:

        print()
        print("Category:", summary.category)

        print("  Total:", summary.total_equipment)

        print("  Available:", summary.available_equipment)

        print("  In use:", summary.in_use_equipment)

        print("  Maintenance:", summary.maintenance_equipment)

        print("  Reserved:", summary.reserved_equipment)

        print(
            "  Average utilization:",
            format_percentage(summary.average_utilization_pct),
        )

    print()
    print("SAFETY AND EXECUTION CONTROLS")
    print("-" * 65)

    print("Synthetic only:", snapshot.synthetic_only)

    print("Executable:", snapshot.executable)

    print("Execution performed:", snapshot.execution_performed)

    print(
        "Resource change requires approval:",
        snapshot.resource_change_requires_approval,
    )

    print(
        "Backend revalidation required:",
        snapshot.backend_revalidation_required,
    )

    print()
    print("No equipment modifications were performed.")

    if full:

        print()
        print("FULL STRUCTURED SNAPSHOT")
        print("-" * 65)

        print(snapshot.model_dump_json(indent=2))


def print_hospital_summary(
    snapshots: list[EquipmentCapacitySnapshot],
):

    print()
    print("=" * 65)
    print("SYNTHETIC HOSPITAL EQUIPMENT SUMMARY")
    print("=" * 65)

    print("Departments:", len(snapshots))

    fields = (

        "total_equipment",

        "available_equipment",

        "in_use_equipment",

        "maintenance_equipment",

        "reserved_equipment",

    )

    for field in fields:

        total = sum(

            getattr(snapshot, field)

            for snapshot in snapshots

        )

        print(
            field.replace("_", " ").capitalize() + ":",
            total,
        )

    print()
    print("Department snapshots are separate observations.")
    print("Availability does not establish clinical suitability.")
    print("No resource allocation was performed.")


def main() -> int:

    parser = argparse.ArgumentParser(

        description=(
            "Demonstrate HospitalAgent synthetic "
            "equipment resource evidence."
        )

    )

    group = parser.add_mutually_exclusive_group()

    group.add_argument(

        "--department",

        default=None,

        help="Department code, such as ICU or ER.",

    )

    group.add_argument(

        "--all",

        action="store_true",

        help="Display all synthetic departments.",

    )

    parser.add_argument(

        "--scenario",

        choices=["normal", "empty", "failure"],

        default="normal",

    )

    parser.add_argument(

        "--full",

        action="store_true",

        help="Include complete structured JSON output.",

    )

    args = parser.parse_args()

    adapter = build_adapter(args.scenario)

    departments = (

        sorted(DEPARTMENT_CODES)

        if args.all

        else [args.department or "ICU"]

    )

    snapshots = []

    try:

        for department in departments:

            snapshot = adapter.get_equipment_snapshot(
                department
            )

            snapshots.append(snapshot)

            print_snapshot(
                snapshot,
                full=args.full,
            )

    except AgentError as exc:

        print()
        print("EQUIPMENT ANALYSIS FAILED", file=sys.stderr)

        print(
            "Error code:",
            exc.error_code,
            file=sys.stderr,
        )

        print(
            "Message:",
            str(exc),
            file=sys.stderr,
        )

        print(
            "No resource changes were performed.",
            file=sys.stderr,
        )

        return 1

    if args.all:

        print_hospital_summary(snapshots)

    return 0


if __name__ == "__main__":

    raise SystemExit(main())
