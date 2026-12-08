"""Regression tests for equipment fixture consistency and precision."""

import pytest

from agents.core.models import utc_now

from agents.core.enums import DataSource

from agents.tools.mock_equipment_provider import (
    MockEquipmentProvider,
    DEPARTMENT_CODES,
)

from agents.tools.equipment_resource_adapter import (
    EquipmentResourceAdapter,
)


EXPECTED_NAMES = {
    "EQ-VENT-001": "ICU Mechanical Ventilator A1",
    "EQ-VENT-002": "ICU Mechanical Ventilator A2",
    "EQ-VENT-003": "Emergency Transport Ventilator E1",
    "EQ-WCH-001": "Standard Patient Wheelchair W1",
    "EQ-WCH-002": "Standard Patient Wheelchair W2",
    "EQ-MON-001": "Multi-Parameter Patient Monitor M1",
    "EQ-MON-002": "Multi-Parameter Patient Monitor M2",
    "EQ-MON-003": "Pediatric Patient Monitor M3",
    "EQ-INF-001": "Smart Infusion Pump P1",
    "EQ-INF-002": "Smart Infusion Pump P2",
}


@pytest.fixture
def equipment_records():

    provider = MockEquipmentProvider()

    return {
        record["asset_tag"]: record
        for department in DEPARTMENT_CODES
        for record in provider.list_equipment(department)
    }


@pytest.mark.parametrize(
    "asset_tag,expected_name",
    list(EXPECTED_NAMES.items()),
)
def test_equipment_fixture_display_names(
    equipment_records,
    asset_tag,
    expected_name,
):

    assert equipment_records[asset_tag]["name"] == expected_name


def test_equipment_fixture_identifiers(equipment_records):

    assert set(equipment_records) == set(EXPECTED_NAMES)


class PrecisionEquipmentProvider:

    data_source = DataSource.SYNTHETIC_MOCK

    def list_equipment(self, department_code):

        captured_at = utc_now()

        fixtures = [
            ("TEST-001", "ventilator", 10.123),
            ("TEST-002", "ventilator", 20.123),
            ("TEST-003", "ventilator", 30.124),
            ("TEST-004", "patient_monitor", 40.133),
        ]

        return [
            {
                "asset_tag": asset_tag,
                "name": asset_tag,
                "department_code": department_code,
                "category": category,
                "status": "available",
                "utilization_pct": utilization,
                "updated_at": captured_at,
            }
            for asset_tag, category, utilization in fixtures
        ]


@pytest.fixture
def precision_snapshot():

    adapter = EquipmentResourceAdapter(
        PrecisionEquipmentProvider()
    )

    return adapter.get_equipment_snapshot("ICU")


def test_category_average_preserves_precision(
    precision_snapshot,
):

    summary = precision_snapshot.get_category_summary(
        "ventilator"
    )

    expected = (
        10.123 + 20.123 + 30.124
    ) / 3

    assert summary.average_utilization_pct == pytest.approx(
        expected,
        abs=1e-10,
    )


def test_single_equipment_category_preserves_precision(
    precision_snapshot,
):

    summary = precision_snapshot.get_category_summary(
        "patient_monitor"
    )

    assert summary.average_utilization_pct == pytest.approx(
        40.133,
        abs=1e-10,
    )


def test_department_average_uses_full_precision(
    precision_snapshot,
):

    expected = round(
        (10.123 + 20.123 + 30.124 + 40.133) / 4,
        2,
    )

    assert expected == 25.13

    assert precision_snapshot.average_utilization_pct == expected


def test_precision_does_not_change_capacity(
    precision_snapshot,
):

    assert precision_snapshot.total_equipment == 4

    assert precision_snapshot.available_equipment == 4

    assert precision_snapshot.in_use_equipment == 0

    assert precision_snapshot.maintenance_equipment == 0

    assert precision_snapshot.reserved_equipment == 0

    assert precision_snapshot.availability_rate == 100.0


def test_precision_does_not_change_safety_flags(
    precision_snapshot,
):

    assert precision_snapshot.synthetic_only is True

    assert precision_snapshot.executable is False

    assert precision_snapshot.execution_performed is False

    assert precision_snapshot.resource_change_requires_approval is True

    assert precision_snapshot.backend_revalidation_required is True
