"""Demonstrate validated synthetic staff resource retrieval."""

import argparse

from agents.core.exceptions import AgentError

from agents.tools.mock_staff_provider import MockStaffProvider

from agents.tools.staff_resource_adapter import (
    StaffResourceAdapter,
)


def main():

    parser = argparse.ArgumentParser(
        description="HospitalAgent staff resource demonstration."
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
        "--full",
        action="store_true",
    )

    args = parser.parse_args()

    adapter = StaffResourceAdapter(
        MockStaffProvider()
    )

    try:

        snapshot = adapter.get_staff_snapshot(
            args.department,
            args.shift,
        )

    except AgentError as exc:

        print("STAFF RESOURCE ERROR")
        print("Error code:", exc.error_code)
        print("Message:", str(exc))

        return 1

    print("\nHOSPITALAGENT - STAFF RESOURCE DEMO")
    print("-" * 45)

    print("Snapshot ID:", snapshot.snapshot_id)
    print("Department:", snapshot.department_code)
    print("Shift:", snapshot.shift)
    print("Total staff:", snapshot.total_staff)
    print("Available:", snapshot.available_staff)
    print("On duty:", snapshot.on_duty_staff)
    print("Busy:", snapshot.busy_staff)
    print("Off duty:", snapshot.off_duty_staff)
    print("On leave:", snapshot.on_leave_staff)
    print("Availability rate:", snapshot.availability_rate)
    print("Data source:", snapshot.data_source)

    print("\nROLE SUMMARIES")

    if not snapshot.role_summaries:

        print("No staff records assigned to this shift.")

    for summary in snapshot.role_summaries:

        print("\nRole:", summary.role)
        print("Total:", summary.total_staff)
        print("Available:", summary.available_staff)
        print("On duty:", summary.on_duty_staff)
        print("Busy:", summary.busy_staff)
        print("Off duty:", summary.off_duty_staff)
        print("On leave:", summary.on_leave_staff)
        print("Average workload:", summary.average_workload_score)

    if args.full:

        print("\nCOMPLETE SNAPSHOT")

        print(
            snapshot.model_dump_json(indent=2)
        )

    return 0


if __name__ == "__main__":

    raise SystemExit(main())
