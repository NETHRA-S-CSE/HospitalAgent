"""Synthetic equipment resource provider.

Asset identifiers, department assignments, statuses and
utilization values follow the existing backend seed data.

Equipment categories are provisional
internal synthetic labels.

No real hospital data or resource modifications are used.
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


# Explicit synthetic equipment fixtures.
#
# Tuple fields:
# asset_tag, name, department_code, category,
# status, utilization_pct

EQUIPMENT_FIXTURES = (

    (
        "EQ-VENT-001",
        "ICU Mechanical Ventilator A1",
        "ICU",
        "ventilator",
        "in_use",
        88.0,
    ),

    (
        "EQ-VENT-002",
        "ICU Mechanical Ventilator A2",
        "ICU",
        "ventilator",
        "available",
        22.0,
    ),

    (
        "EQ-VENT-003",
        "Emergency Transport Ventilator E1",
        "ER",
        "ventilator",
        "available",
        35.0,
    ),

    (
        "EQ-WCH-001",
        "Standard Patient Wheelchair W1",
        "ER",
        "wheelchair",
        "available",
        40.0,
    ),

    (
        "EQ-WCH-002",
        "Standard Patient Wheelchair W2",
        "MED",
        "wheelchair",
        "in_use",
        65.0,
    ),

    (
        "EQ-MON-001",
        "Multi-Parameter Patient Monitor M1",
        "ICU",
        "patient_monitor",
        "in_use",
        92.0,
    ),

    (
        "EQ-MON-002",
        "Multi-Parameter Patient Monitor M2",
        "SURG",
        "patient_monitor",
        "available",
        18.0,
    ),

    (
        "EQ-MON-003",
        "Pediatric Patient Monitor M3",
        "PED",
        "patient_monitor",
        "maintenance",
        0.0,
    ),

    (
        "EQ-INF-001",
        "Smart Infusion Pump P1",
        "MED",
        "infusion_pump",
        "available",
        30.0,
    ),

    (
        "EQ-INF-002",
        "Smart Infusion Pump P2",
        "SURG",
        "infusion_pump",
        "in_use",
        75.0,
    ),

)


class MockEquipmentProvider:
    """Read-only provider for synthetic equipment records."""

    @property
    def data_source(self) -> DataSource:

        return DataSource.SYNTHETIC_MOCK

    def list_equipment(
        self,
        department_code: str,
    ) -> list[dict]:

        if (
            not isinstance(department_code, str)
            or department_code not in DEPARTMENT_CODES
        ):

            raise InvalidResourceDataError(
                "Unknown equipment department."
            )

        captured_at = utc_now()

        resources = []

        for fixture in EQUIPMENT_FIXTURES:

            (
                asset_tag,
                name,
                department,
                category,
                status,
                utilization_pct,
            ) = fixture

            if department != department_code:

                continue

            resources.append({

                "asset_tag": asset_tag,

                "name": name,

                "department_code": department,

                "category": category,

                "status": status,

                "utilization_pct": utilization_pct,

                "updated_at": captured_at,

            })

        return sorted(
            resources,
            key=lambda resource: resource["asset_tag"],
        )
