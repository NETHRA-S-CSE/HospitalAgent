"""Synthetic resource provider for independent agent development.

Bed fixtures are based on Member 3's provisional seed data.
No real hospital records are accessed.
"""

from agents.core.enums import DataSource
from agents.core.exceptions import InvalidResourceDataError
from agents.core.models import utc_now


DEPARTMENT_CODES = frozenset({
    "ER",
    "MED",
    "ICU",
    "SURG",
    "PED",
})


BED_FIXTURES = (
    ("ER-101", "ER", "emergency", "occupied", True),
    ("ER-102", "ER", "emergency", "available", False),
    ("ER-103", "ER", "emergency", "reserved", False),

    ("MED-201", "MED", "general", "occupied", False),
    ("MED-202", "MED", "general", "available", False),
    ("MED-203", "MED", "general", "available", False),
    ("MED-204", "MED", "general", "maintenance", False),

    ("ICU-301", "ICU", "icu", "occupied", True),
    ("ICU-302", "ICU", "icu", "occupied", True),
    ("ICU-303", "ICU", "icu", "available", True),

    ("SURG-401", "SURG", "surgical", "occupied", True),
    ("SURG-402", "SURG", "surgical", "reserved", False),
    ("SURG-403", "SURG", "surgical", "available", False),

    ("PED-211", "PED", "pediatric", "available", False),
    ("PED-212", "PED", "pediatric", "occupied", False),
)


class MockResourceProvider:
    """Read-only synthetic resource provider."""

    @property
    def data_source(self) -> DataSource:
        return DataSource.SYNTHETIC_MOCK

    def list_beds(
        self,
        department_code: str,
    ) -> list[dict]:

        if department_code not in DEPARTMENT_CODES:
            raise InvalidResourceDataError(
                "Unknown synthetic department code."
            )

        timestamp = utc_now()

        records = []

        for (
            bed_number,
            department,
            ward_type,
            status,
            is_critical,
        ) in BED_FIXTURES:

            if department != department_code:
                continue

            records.append({
                "bed_number": bed_number,
                "department_code": department,
                "ward_type": ward_type,
                "status": status,
                "is_critical": is_critical,
                "updated_at": timestamp,
            })

        return records
