"""Tests for reusable equipment resource models."""

import pytest

from datetime import datetime

from pydantic import ValidationError

from agents.core.models import utc_now

from agents.core.equipment_models import (
    EquipmentResource,
    EquipmentCategorySummary,
    EquipmentCapacitySnapshot,
)


def make_resource(**overrides):

    data = {
        "asset_tag": "EQ-VENT-002",
        "name": "ICU Mechanical Ventilator A2",
        "department_code": "ICU",
        "category": "ventilator",
        "status": "available",
        "utilization_pct": 22.0,
        "updated_at": utc_now(),
    }

    data.update(overrides)

    return EquipmentResource(**data)


def make_summary(**overrides):

    data = {
        "category": "ventilator",
        "total_equipment": 2,
        "available_equipment": 1,
        "in_use_equipment": 1,
        "maintenance_equipment": 0,
        "reserved_equipment": 0,
        "average_utilization_pct": 55.0,
    }

    data.update(overrides)

    return EquipmentCategorySummary(**data)


def make_empty_summary(**overrides):

    data = {
        "total_equipment": 0,
        "available_equipment": 0,
        "in_use_equipment": 0,
        "maintenance_equipment": 0,
        "reserved_equipment": 0,
        "average_utilization_pct": None,
    }

    data.update(overrides)

    return make_summary(**data)


def make_snapshot(**overrides):

    data = {
        "department_code": "ICU",
        "total_equipment": 3,
        "category_summaries": [
            make_summary(),
            make_summary(
                category="patient_monitor",
                total_equipment=1,
                available_equipment=0,
                in_use_equipment=1,
                average_utilization_pct=92.0,
            ),
        ],
        "data_source": "synthetic_mock",
    }

    data.update(overrides)

    return EquipmentCapacitySnapshot(**data)


def test_valid_resource():

    resource = make_resource()

    assert resource.asset_tag == "EQ-VENT-002"

    assert resource.department_code == "ICU"

    assert resource.category == "ventilator"

    assert resource.utilization_pct == 22.0

    assert resource.is_available


@pytest.mark.parametrize(
    "category",
    [
        "ventilator",
        "wheelchair",
        "patient_monitor",
        "infusion_pump",
        "unknown",
    ],
)
def test_valid_categories(category):

    assert make_resource(
        category=category
    ).category == category


@pytest.mark.parametrize(
    "category",
    ["unknown_device", "", None],
)
def test_invalid_categories(category):

    with pytest.raises(ValidationError):

        make_resource(category=category)


@pytest.mark.parametrize(
    "status,expected",
    [
        ("available", True),
        ("in_use", False),
        ("maintenance", False),
        ("reserved", False),
    ],
)
def test_availability_status(status, expected):

    resource = make_resource(status=status)

    assert resource.is_available is expected


@pytest.mark.parametrize(
    "status",
    ["busy", "occupied", "AVAILABLE", "", None],
)
def test_invalid_status(status):

    with pytest.raises(ValidationError):

        make_resource(status=status)


@pytest.mark.parametrize(
    "utilization",
    [0.0, 22.0, 50.5, 100.0],
)
def test_valid_utilization(utilization):

    assert make_resource(
        utilization_pct=utilization
    ).utilization_pct == utilization


@pytest.mark.parametrize(
    "utilization",
    [
        -1.0,
        101.0,
        float("nan"),
        float("inf"),
        float("-inf"),
        "22",
        True,
        None,
    ],
)
def test_invalid_utilization(utilization):

    with pytest.raises(ValidationError):

        make_resource(utilization_pct=utilization)


@pytest.mark.parametrize(
    "field,value",
    [
        ("asset_tag", ""),
        ("asset_tag", "   "),
        ("asset_tag", "X" * 65),
        ("name", ""),
        ("name", "X" * 161),
        ("department_code", ""),
        ("department_code", "X" * 33),
    ],
)
def test_invalid_resource_fields(field, value):

    with pytest.raises(ValidationError):

        make_resource(**{field: value})


def test_unassigned_equipment():

    resource = make_resource(
        department_code=None
    )

    assert resource.department_code is None


def test_naive_resource_timestamp():

    with pytest.raises(ValidationError):

        make_resource(
            updated_at=datetime(2026, 1, 1)
        )


def test_extra_resource_field():

    with pytest.raises(ValidationError):

        make_resource(
            clinical_suitability=True
        )


def test_resource_json_roundtrip():

    resource = make_resource()

    restored = EquipmentResource.model_validate_json(
        resource.model_dump_json()
    )

    assert restored == resource


def test_valid_category_summary():

    summary = make_summary()

    assert summary.total_equipment == 2

    assert summary.available_equipment == 1

    assert summary.in_use_equipment == 1

    assert summary.availability_rate == 50.0


@pytest.mark.parametrize(
    "field",
    [
        "total_equipment",
        "available_equipment",
        "in_use_equipment",
        "maintenance_equipment",
        "reserved_equipment",
    ],
)
@pytest.mark.parametrize(
    "value",
    [-1, 1.5, "1", True],
)
def test_invalid_summary_counts(field, value):

    with pytest.raises(ValidationError):

        make_summary(**{field: value})


def test_inconsistent_status_counts():

    with pytest.raises(ValidationError):

        make_summary(
            total_equipment=3
        )


def test_empty_category_summary():

    summary = make_empty_summary()

    assert summary.total_equipment == 0

    assert summary.average_utilization_pct is None

    assert summary.availability_rate is None


def test_empty_category_with_utilization():

    with pytest.raises(ValidationError):

        make_empty_summary(
            average_utilization_pct=0.0
        )


def test_nonempty_category_without_utilization():

    with pytest.raises(ValidationError):

        make_summary(
            average_utilization_pct=None
        )


@pytest.mark.parametrize(
    "utilization",
    [
        -1.0,
        101.0,
        float("nan"),
        float("inf"),
        "55",
        True,
    ],
)
def test_invalid_summary_utilization(utilization):

    with pytest.raises(ValidationError):

        make_summary(
            average_utilization_pct=utilization
        )


def test_all_equipment_available():

    summary = make_summary(
        available_equipment=2,
        in_use_equipment=0,
    )

    assert summary.availability_rate == 100.0


def test_no_equipment_available():

    summary = make_summary(
        available_equipment=0,
        in_use_equipment=2,
    )

    assert summary.availability_rate == 0.0


def test_valid_snapshot():

    snapshot = make_snapshot()

    assert snapshot.department_code == "ICU"

    assert snapshot.total_equipment == 3

    assert snapshot.available_equipment == 1

    assert snapshot.in_use_equipment == 2

    assert snapshot.maintenance_equipment == 0

    assert snapshot.reserved_equipment == 0


def test_snapshot_availability_rate():

    assert make_snapshot().availability_rate == 33.33


def test_snapshot_weighted_utilization():

    assert (
        make_snapshot().average_utilization_pct
        == 67.33
    )


def test_snapshot_category_lookup():

    snapshot = make_snapshot()

    ventilators = snapshot.get_category_summary(
        "ventilator"
    )

    assert ventilators is not None

    assert ventilators.total_equipment == 2

    assert ventilators.available_equipment == 1


def test_missing_category_lookup():

    snapshot = make_snapshot()

    assert snapshot.get_category_summary(
        "wheelchair"
    ) is None


def test_duplicate_categories():

    with pytest.raises(ValidationError):

        make_snapshot(
            total_equipment=4,
            category_summaries=[
                make_summary(),
                make_summary(),
            ],
        )


def test_snapshot_total_mismatch():

    with pytest.raises(ValidationError):

        make_snapshot(
            total_equipment=4
        )


def test_empty_snapshot():

    snapshot = make_snapshot(
        total_equipment=0,
        category_summaries=[],
    )

    assert snapshot.available_equipment == 0

    assert snapshot.in_use_equipment == 0

    assert snapshot.maintenance_equipment == 0

    assert snapshot.reserved_equipment == 0

    assert snapshot.availability_rate is None

    assert snapshot.average_utilization_pct is None


def test_snapshot_with_empty_category():

    snapshot = make_snapshot(
        total_equipment=0,
        category_summaries=[
            make_empty_summary()
        ],
    )

    assert snapshot.average_utilization_pct is None


def test_snapshot_maintenance_and_reserved():

    snapshot = make_snapshot(
        total_equipment=2,
        category_summaries=[
            make_summary(
                available_equipment=0,
                in_use_equipment=0,
                maintenance_equipment=1,
                reserved_equipment=1,
            )
        ],
    )

    assert snapshot.maintenance_equipment == 1

    assert snapshot.reserved_equipment == 1

    assert snapshot.available_equipment == 0


@pytest.mark.parametrize(
    "source",
    ["synthetic_mock", "backend"],
)
def test_valid_resource_sources(source):

    assert make_snapshot(
        data_source=source
    ).data_source.value == source


@pytest.mark.parametrize(
    "source",
    ["intelligence", "unknown", None],
)
def test_invalid_resource_sources(source):

    with pytest.raises(ValidationError):

        make_snapshot(data_source=source)


@pytest.mark.parametrize(
    "value",
    [-1, 1.5, "3", True],
)
def test_invalid_snapshot_total(value):

    with pytest.raises(ValidationError):

        make_snapshot(total_equipment=value)


@pytest.mark.parametrize(
    "department",
    ["", "   ", "X" * 33, None],
)
def test_invalid_snapshot_department(department):

    with pytest.raises(ValidationError):

        make_snapshot(
            department_code=department
        )


def test_naive_snapshot_timestamp():

    with pytest.raises(ValidationError):

        make_snapshot(
            captured_at=datetime(2026, 1, 1)
        )


def test_snapshot_unique_ids():

    assert (
        make_snapshot().snapshot_id
        != make_snapshot().snapshot_id
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("synthetic_only", False),
        ("executable", True),
        ("execution_performed", True),
        ("resource_change_requires_approval", False),
        ("backend_revalidation_required", False),
    ],
)
def test_snapshot_safety_flags(field, value):

    with pytest.raises(ValidationError):

        make_snapshot(**{field: value})


def test_default_snapshot_safety_flags():

    snapshot = make_snapshot()

    assert snapshot.synthetic_only is True

    assert snapshot.executable is False

    assert snapshot.execution_performed is False

    assert snapshot.resource_change_requires_approval is True

    assert snapshot.backend_revalidation_required is True


def test_snapshot_json_roundtrip():

    snapshot = make_snapshot()

    restored = (
        EquipmentCapacitySnapshot.model_validate_json(
            snapshot.model_dump_json()
        )
    )

    assert restored == snapshot


def test_snapshot_extra_fields():

    with pytest.raises(ValidationError):

        make_snapshot(
            approved_for_transfer=True
        )
