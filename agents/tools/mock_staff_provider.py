"""Synthetic staff provider for independent agent development.

Fixtures match Member 3's provisional staff seed dataset.
No real hospital records are accessed.
"""

from agents.core.enums import DataSource, StaffShift

from agents.core.exceptions import InvalidResourceDataError

from agents.core.models import utc_now

from agents.tools.mock_provider import DEPARTMENT_CODES


STAFF_FIXTURES = (
    ("DOC-101", "ER", "doctor", "day", "on_duty", 78.0),
    ("DOC-102", "ICU", "doctor", "day", "available", 52.0),
    ("DOC-103", "SURG", "doctor", "evening", "on_duty", 68.5),
    ("DOC-104", "MED", "doctor", "day", "available", 45.0),
    ("DOC-105", "PED", "doctor", "night", "available", 35.0),

    ("NRS-201", "ER", "nurse", "day", "busy", 84.0),
    ("NRS-202", "ICU", "nurse", "day", "on_duty", 74.0),
    ("NRS-203", "MED", "nurse", "evening", "available", 40.0),
    ("NRS-204", "SURG", "nurse", "day", "available", 50.0),
    ("NRS-205", "PED", "nurse", "day", "on_leave", 0.0),

    ("SUP-301", "ER", "support", "day", "available", 30.0),
    ("SUP-302", "MED", "support", "night", "available", 25.0),
)


class MockStaffProvider:
    """Read-only synthetic staff resource provider."""

    @property
    def data_source(self) -> DataSource:

        return DataSource.SYNTHETIC_MOCK

    def list_staff(
        self,
        department_code: str,
        shift: str,
    ) -> list[dict]:

        if department_code not in DEPARTMENT_CODES:

            raise InvalidResourceDataError(
                "Unknown synthetic department code."
            )

        try:
            requested_shift = StaffShift(shift)

        except (ValueError, TypeError) as exc:

            raise InvalidResourceDataError(
                "Invalid staff shift."
            ) from exc

        timestamp = utc_now()

        records = []

        for (
            employee_code,
            department,
            role,
            assigned_shift,
            availability_status,
            workload_score,
        ) in STAFF_FIXTURES:

            if department != department_code:
                continue

            if assigned_shift != requested_shift:
                continue

            records.append({
                "employee_code": employee_code,
                "department_code": department,
                "role": role,
                "shift": assigned_shift,
                "availability_status": availability_status,
                "workload_score": workload_score,
                "updated_at": timestamp,
            })

        return sorted(
            records,
            key=lambda record: record["employee_code"],
        )
