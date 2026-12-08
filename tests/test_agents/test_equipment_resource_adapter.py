"""Tests for the validated equipment resource adapter."""

from datetime import datetime, timedelta

import pytest

from agents.core.enums import DataSource

from agents.core.exceptions import (
    InvalidResourceDataError,
    ProviderUnavailableError,
)

from agents.core.models import utc_now

from agents.core.equipment_models import (
    EquipmentResource,
    EquipmentCapacitySnapshot,
)

from agents.tools.mock_equipment_provider import (
    MockEquipmentProvider,
)

from agents.tools.equipment_resource_adapter import (
    EquipmentResourceAdapter,
)


class StaticProvider:

    def __init__(
        self,
        records,
        source=DataSource.SYNTHETIC_MOCK,
    ):

        self.records = records

        self.data_source = source

        self.calls = []

    def list_equipment(self, department_code):

        self.calls.append(department_code)

        return self.records


class FailingProvider:

    data_source = DataSource.SYNTHETIC_MOCK

    def list_equipment(self, department_code):

        raise RuntimeError("Synthetic provider failure")


class InvalidDataProvider:

    data_source = DataSource.SYNTHETIC_MOCK

    def list_equipment(self, department_code):

        raise InvalidResourceDataError(
            "Synthetic invalid data"
        )


class FailingSourceProvider:

    @property
    def data_source(self):

        raise RuntimeError("Source unavailable")

    def list_equipment(self, department_code):

        return []


def make_record(**overrides):

    record = {

        "asset_tag": "EQ-TEST-001",

        "name": "Synthetic Test Ventilator",

        "department_code": "ICU",

        "category": "ventilator",

        "status": "available",

        "utilization_pct": 25.0,

        "updated_at": utc_now(),

    }

    record.update(overrides)

    return record


@pytest.fixture
def adapter():

    return EquipmentResourceAdapter(
        MockEquipmentProvider()
    )


@pytest.mark.parametrize(
    "value,expected",
    [
        ("ICU", "ICU"),
        ("icu", "ICU"),
        (" ICU ", "ICU"),
        ("er", "ER"),
        (" med ", "MED"),
        ("surg", "SURG"),
        ("ped", "PED"),
    ],
)
def test_department_normalization(
    adapter,
    value,
    expected,
):

    assert adapter.normalize_department(
        value
    ) == expected


@pytest.mark.parametrize(
    "department",
    [
        "",
        " ",
        None,
        1,
        True,
        [],
        {},
        "X" * 33,
    ],
)
def test_invalid_department(
    adapter,
    department,
):

    with pytest.raises(
        InvalidResourceDataError
    ):

        adapter.get_equipment_resources(
            department
        )


def test_unknown_department(adapter):

    with pytest.raises(
        InvalidResourceDataError
    ):

        adapter.get_equipment_snapshot(
            "UNKNOWN"
        )


def test_normalized_provider_argument():

    provider = StaticProvider(
        [make_record()]
    )

    adapter = EquipmentResourceAdapter(
        provider
    )

    adapter.get_equipment_resources(
        " icu "
    )

    assert provider.calls == ["ICU"]


def test_validated_resource_types(adapter):

    resources = adapter.get_equipment_resources(
        "ICU"
    )

    assert len(resources) == 3

    assert all(

        isinstance(resource, EquipmentResource)

        for resource in resources

    )


def test_resource_ordering():

    provider = StaticProvider([

        make_record(asset_tag="EQ-Z"),

        make_record(asset_tag="EQ-A"),

    ])

    adapter = EquipmentResourceAdapter(
        provider
    )

    resources = adapter.get_equipment_resources(
        "ICU"
    )

    assert [

        resource.asset_tag

        for resource in resources

    ] == ["EQ-A", "EQ-Z"]


@pytest.mark.parametrize(
    "department,total,available,in_use,maintenance",
    [
        ("ER", 2, 2, 0, 0),
        ("MED", 2, 1, 1, 0),
        ("ICU", 3, 1, 2, 0),
        ("SURG", 2, 1, 1, 0),
        ("PED", 1, 0, 0, 1),
    ],
)
def test_department_snapshots(
    adapter,
    department,
    total,
    available,
    in_use,
    maintenance,
):

    snapshot = adapter.get_equipment_snapshot(
        department
    )

    assert isinstance(
        snapshot,
        EquipmentCapacitySnapshot,
    )

    assert snapshot.department_code == department

    assert snapshot.total_equipment == total

    assert snapshot.available_equipment == available

    assert snapshot.in_use_equipment == in_use

    assert snapshot.maintenance_equipment == maintenance

    assert snapshot.reserved_equipment == 0


@pytest.mark.parametrize(
    "department,expected",
    [
        ("ER", 100.0),
        ("MED", 50.0),
        ("ICU", 33.33),
        ("SURG", 50.0),
        ("PED", 0.0),
    ],
)
def test_availability_rates(
    adapter,
    department,
    expected,
):

    snapshot = adapter.get_equipment_snapshot(
        department
    )

    assert snapshot.availability_rate == expected


@pytest.mark.parametrize(
    "department,expected",
    [
        ("ER", 37.5),
        ("MED", 47.5),
        ("ICU", 67.33),
        ("SURG", 46.5),
        ("PED", 0.0),
    ],
)
def test_average_utilization(
    adapter,
    department,
    expected,
):

    snapshot = adapter.get_equipment_snapshot(
        department
    )

    assert snapshot.average_utilization_pct == expected


def test_icu_ventilator_summary(adapter):

    snapshot = adapter.get_equipment_snapshot(
        "ICU"
    )

    summary = snapshot.get_category_summary(
        "ventilator"
    )

    assert summary.total_equipment == 2

    assert summary.available_equipment == 1

    assert summary.in_use_equipment == 1

    assert summary.average_utilization_pct == 55.0


def test_icu_monitor_summary(adapter):

    snapshot = adapter.get_equipment_snapshot(
        "ICU"
    )

    summary = snapshot.get_category_summary(
        "patient_monitor"
    )

    assert summary.total_equipment == 1

    assert summary.available_equipment == 0

    assert summary.in_use_equipment == 1

    assert summary.average_utilization_pct == 92.0


def test_category_ordering(adapter):

    snapshot = adapter.get_equipment_snapshot(
        "ICU"
    )

    assert [

        summary.category

        for summary in snapshot.category_summaries

    ] == ["patient_monitor", "ventilator"]


def test_missing_category(adapter):

    snapshot = adapter.get_equipment_snapshot(
        "ICU"
    )

    assert snapshot.get_category_summary(
        "wheelchair"
    ) is None


def test_confirmed_empty_resources():

    adapter = EquipmentResourceAdapter(
        StaticProvider([])
    )

    assert adapter.get_equipment_resources(
        "ICU"
    ) == []


def test_confirmed_empty_snapshot():

    adapter = EquipmentResourceAdapter(
        StaticProvider([])
    )

    snapshot = adapter.get_equipment_snapshot(
        "ICU"
    )

    assert snapshot.total_equipment == 0

    assert snapshot.category_summaries == []

    assert snapshot.available_equipment == 0

    assert snapshot.availability_rate is None

    assert snapshot.average_utilization_pct is None


@pytest.mark.parametrize(
    "records",
    [
        None,
        {},
        "invalid",
        1,
        True,
        (),
    ],
)
def test_invalid_provider_response(records):

    adapter = EquipmentResourceAdapter(
        StaticProvider(records)
    )

    with pytest.raises(
        InvalidResourceDataError
    ):

        adapter.get_equipment_snapshot(
            "ICU"
        )


@pytest.mark.parametrize(
    "record",
    [
        None,
        1,
        True,
        [],
        "invalid",
        {},
    ],
)
def test_invalid_resource_record(record):

    adapter = EquipmentResourceAdapter(
        StaticProvider([record])
    )

    with pytest.raises(
        InvalidResourceDataError
    ):

        adapter.get_equipment_resources(
            "ICU"
        )


@pytest.mark.parametrize(
    "field",
    [
        "asset_tag",
        "name",
        "category",
        "status",
        "utilization_pct",
        "updated_at",
    ],
)
def test_missing_required_fields(field):

    record = make_record()

    del record[field]

    adapter = EquipmentResourceAdapter(
        StaticProvider([record])
    )

    with pytest.raises(
        InvalidResourceDataError
    ):

        adapter.get_equipment_resources(
            "ICU"
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("asset_tag", ""),
        ("name", ""),
        ("status", "occupied"),
        ("category", "invented_category"),
        ("utilization_pct", -1.0),
        ("utilization_pct", 101.0),
        ("utilization_pct", float("nan")),
        ("utilization_pct", float("inf")),
        ("utilization_pct", "25"),
        ("utilization_pct", True),
        ("updated_at", datetime(2026, 1, 1)),
        ("clinical_suitability", True),
    ],
)
def test_invalid_resource_fields(
    field,
    value,
):

    record = make_record(
        **{field: value}
    )

    adapter = EquipmentResourceAdapter(
        StaticProvider([record])
    )

    with pytest.raises(
        InvalidResourceDataError
    ):

        adapter.get_equipment_snapshot(
            "ICU"
        )


@pytest.mark.parametrize(
    "department",
    [
        "ER",
        "MED",
        "icu",
        None,
    ],
)
def test_department_mismatch(department):

    adapter = EquipmentResourceAdapter(

        StaticProvider([

            make_record(
                department_code=department
            ),

        ])

    )

    with pytest.raises(
        InvalidResourceDataError
    ):

        adapter.get_equipment_snapshot(
            "ICU"
        )


def test_duplicate_asset_tags():

    adapter = EquipmentResourceAdapter(

        StaticProvider([

            make_record(),

            make_record(status="in_use"),

        ])

    )

    with pytest.raises(
        InvalidResourceDataError
    ):

        adapter.get_equipment_resources(
            "ICU"
        )


def test_duplicate_normalized_asset_tags():

    adapter = EquipmentResourceAdapter(

        StaticProvider([

            make_record(
                asset_tag="EQ-TEST-001"
            ),

            make_record(
                asset_tag=" EQ-TEST-001 "
            ),

        ])

    )

    with pytest.raises(
        InvalidResourceDataError
    ):

        adapter.get_equipment_snapshot(
            "ICU"
        )


def test_future_resource_timestamp():

    record = make_record(

        updated_at=(
            utc_now() + timedelta(hours=1)
        ),

    )

    adapter = EquipmentResourceAdapter(
        StaticProvider([record])
    )

    with pytest.raises(
        InvalidResourceDataError
    ):

        adapter.get_equipment_snapshot(
            "ICU"
        )


@pytest.mark.parametrize(
    "source",
    [
        DataSource.SYNTHETIC_MOCK,
        DataSource.BACKEND,
        "synthetic_mock",
        "backend",
    ],
)
def test_valid_provider_sources(source):

    adapter = EquipmentResourceAdapter(

        StaticProvider(
            [make_record()],
            source=source,
        )

    )

    snapshot = adapter.get_equipment_snapshot(
        "ICU"
    )

    assert snapshot.data_source == DataSource(
        source
    )


@pytest.mark.parametrize(
    "source",
    [
        DataSource.INTELLIGENCE,
        "unknown",
        "",
        None,
        1,
        [],
        {},
    ],
)
def test_invalid_provider_sources(source):

    adapter = EquipmentResourceAdapter(

        StaticProvider(
            [make_record()],
            source=source,
        )

    )

    with pytest.raises(
        InvalidResourceDataError
    ):

        adapter.get_equipment_snapshot(
            "ICU"
        )


def test_provider_failure():

    adapter = EquipmentResourceAdapter(
        FailingProvider()
    )

    with pytest.raises(
        ProviderUnavailableError
    ):

        adapter.get_equipment_snapshot(
            "ICU"
        )


def test_source_property_failure():

    adapter = EquipmentResourceAdapter(
        FailingSourceProvider()
    )

    with pytest.raises(
        ProviderUnavailableError
    ):

        adapter.get_equipment_resources(
            "ICU"
        )


def test_existing_agent_error_preserved():

    adapter = EquipmentResourceAdapter(
        InvalidDataProvider()
    )

    with pytest.raises(
        InvalidResourceDataError,
        match="Synthetic invalid data",
    ):

        adapter.get_equipment_snapshot(
            "ICU"
        )


def test_unknown_category_preserved():

    adapter = EquipmentResourceAdapter(

        StaticProvider([

            make_record(category="unknown"),

        ])

    )

    snapshot = adapter.get_equipment_snapshot(
        "ICU"
    )

    summary = snapshot.get_category_summary(
        "unknown"
    )

    assert summary.total_equipment == 1

    assert summary.available_equipment == 1

    assert snapshot.get_category_summary(
        "ventilator"
    ) is None


def test_reserved_equipment_not_available():

    adapter = EquipmentResourceAdapter(

        StaticProvider([

            make_record(status="reserved"),

        ])

    )

    snapshot = adapter.get_equipment_snapshot(
        "ICU"
    )

    assert snapshot.reserved_equipment == 1

    assert snapshot.available_equipment == 0


def test_all_statuses_aggregated():

    records = [

        make_record(
            asset_tag=f"EQ-{index}",
            status=status,
        )

        for index, status in enumerate([

            "available",

            "in_use",

            "maintenance",

            "reserved",

        ])

    ]

    adapter = EquipmentResourceAdapter(
        StaticProvider(records)
    )

    snapshot = adapter.get_equipment_snapshot(
        "ICU"
    )

    assert snapshot.total_equipment == 4

    assert snapshot.available_equipment == 1

    assert snapshot.in_use_equipment == 1

    assert snapshot.maintenance_equipment == 1

    assert snapshot.reserved_equipment == 1

    assert snapshot.availability_rate == 25.0


def test_utilization_does_not_override_status():

    adapter = EquipmentResourceAdapter(

        StaticProvider([

            make_record(
                status="in_use",
                utilization_pct=0.0,
            ),

        ])

    )

    snapshot = adapter.get_equipment_snapshot(
        "ICU"
    )

    assert snapshot.available_equipment == 0

    assert snapshot.in_use_equipment == 1


def test_snapshot_uses_single_provider_call():

    provider = StaticProvider(
        [make_record()]
    )

    adapter = EquipmentResourceAdapter(
        provider
    )

    adapter.get_equipment_snapshot(
        "ICU"
    )

    assert provider.calls == ["ICU"]


def test_snapshot_unique_ids(adapter):

    first = adapter.get_equipment_snapshot(
        "ICU"
    )

    second = adapter.get_equipment_snapshot(
        "ICU"
    )

    assert first.snapshot_id != second.snapshot_id


def test_snapshot_timestamp(adapter):

    before = utc_now()

    snapshot = adapter.get_equipment_snapshot(
        "ICU"
    )

    after = utc_now()

    assert before <= snapshot.captured_at <= after


def test_snapshot_safety_flags(adapter):

    snapshot = adapter.get_equipment_snapshot(
        "ICU"
    )

    assert snapshot.synthetic_only is True

    assert snapshot.executable is False

    assert snapshot.execution_performed is False

    assert snapshot.resource_change_requires_approval is True

    assert snapshot.backend_revalidation_required is True


def test_snapshot_json_roundtrip(adapter):

    snapshot = adapter.get_equipment_snapshot(
        "ICU"
    )

    restored = (
        EquipmentCapacitySnapshot.model_validate_json(
            snapshot.model_dump_json()
        )
    )

    assert restored == snapshot


def test_independent_resource_results(adapter):

    first = adapter.get_equipment_resources(
        "ICU"
    )

    first[0].status = "available"

    second = adapter.get_equipment_resources(
        "ICU"
    )

    assert second[0].status.value == "in_use"


def test_independent_snapshots(adapter):

    first = adapter.get_equipment_snapshot(
        "ICU"
    )

    first.category_summaries.clear()

    second = adapter.get_equipment_snapshot(
        "ICU"
    )

    assert len(second.category_summaries) == 2


def test_provider_records_not_modified():

    record = make_record()

    original = record.copy()

    adapter = EquipmentResourceAdapter(
        StaticProvider([record])
    )

    adapter.get_equipment_snapshot(
        "ICU"
    )

    assert record == original
