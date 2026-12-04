"""Tests for synthetic resource providers and adapters."""

import pytest

from agents.core.enums import (
    BedStatus,
    DataSource,
)

from agents.core.exceptions import (
    InvalidResourceDataError,
    ProviderUnavailableError,
)

from agents.core.models import utc_now

from agents.tools.mock_provider import (
    MockResourceProvider,
)

from agents.tools.resource_adapter import (
    ResourceAdapter,
)


@pytest.fixture
def adapter():

    return ResourceAdapter(
        MockResourceProvider()
    )


def make_bed(**changes):

    record = {
        "bed_number": "ICU-303",
        "department_code": "ICU",
        "ward_type": "icu",
        "status": "available",
        "is_critical": True,
        "updated_at": utc_now(),
    }

    record.update(changes)

    return record


class StubProvider:

    def __init__(
        self,
        records,
        source=DataSource.SYNTHETIC_MOCK,
    ):

        self.records = records
        self.data_source = source

    def list_beds(self, department_code):

        return self.records


class FailingProvider:

    data_source = DataSource.SYNTHETIC_MOCK

    def list_beds(self, department_code):

        raise TimeoutError(
            "Synthetic provider timeout"
        )


@pytest.mark.parametrize(
    "department,expected",
    [
        ("ICU", (3, 2, 1, 0, 0)),
        ("ER", (3, 1, 1, 1, 0)),
        ("MED", (4, 1, 2, 0, 1)),
        ("SURG", (3, 1, 1, 1, 0)),
        ("PED", (2, 1, 1, 0, 0)),
    ],
)
def test_department_snapshots(
    adapter,
    department,
    expected,
):

    snapshot = adapter.get_bed_snapshot(
        department
    )

    actual = (
        snapshot.total_beds,
        snapshot.occupied_beds,
        snapshot.available_beds,
        snapshot.reserved_beds,
        snapshot.maintenance_beds,
    )

    assert actual == expected


def test_department_normalization(adapter):

    snapshot = adapter.get_bed_snapshot(
        "  icu  "
    )

    assert snapshot.department_code == "ICU"


def test_unknown_department(adapter):

    with pytest.raises(InvalidResourceDataError):

        adapter.get_bed_snapshot("UNKNOWN")


@pytest.mark.parametrize(
    "department",
    ["", "   ", None, 123],
)
def test_invalid_department(adapter, department):

    with pytest.raises(InvalidResourceDataError):

        adapter.get_bed_snapshot(department)


def test_individual_bed_records(adapter):

    beds = adapter.get_bed_resources("ICU")

    assert len(beds) == 3

    assert all(
        bed.department_code == "ICU"
        for bed in beds
    )

    available = [
        bed.bed_number
        for bed in beds
        if bed.status == BedStatus.AVAILABLE
    ]

    assert available == ["ICU-303"]


def test_maintenance_not_available(adapter):

    snapshot = adapter.get_bed_snapshot("MED")

    assert snapshot.available_beds == 2
    assert snapshot.maintenance_beds == 1


def test_reserved_not_available(adapter):

    snapshot = adapter.get_bed_snapshot("ER")

    assert snapshot.available_beds == 1
    assert snapshot.reserved_beds == 1


def test_occupancy_rate(adapter):

    snapshot = adapter.get_bed_snapshot("ICU")

    assert snapshot.occupancy_rate == 66.67


def test_data_source_preserved(adapter):

    snapshot = adapter.get_bed_snapshot("ICU")

    assert snapshot.data_source == (
        DataSource.SYNTHETIC_MOCK
    )


def test_invalid_bed_status():

    provider = StubProvider([
        make_bed(status="invalid_status")
    ])

    adapter = ResourceAdapter(provider)

    with pytest.raises(InvalidResourceDataError):

        adapter.get_bed_snapshot("ICU")


def test_wrong_department_record():

    provider = StubProvider([
        make_bed(department_code="ER")
    ])

    adapter = ResourceAdapter(provider)

    with pytest.raises(InvalidResourceDataError):

        adapter.get_bed_snapshot("ICU")


def test_duplicate_bed_identifier():

    provider = StubProvider([
        make_bed(),
        make_bed(),
    ])

    adapter = ResourceAdapter(provider)

    with pytest.raises(InvalidResourceDataError):

        adapter.get_bed_snapshot("ICU")


def test_missing_required_field():

    record = make_bed()
    del record["status"]

    adapter = ResourceAdapter(
        StubProvider([record])
    )

    with pytest.raises(InvalidResourceDataError):

        adapter.get_bed_snapshot("ICU")


def test_invalid_timestamp():

    adapter = ResourceAdapter(
        StubProvider([
            make_bed(
                updated_at="2026-01-01T10:00:00"
            )
        ])
    )

    with pytest.raises(InvalidResourceDataError):

        adapter.get_bed_snapshot("ICU")


def test_empty_provider_response():

    adapter = ResourceAdapter(
        StubProvider([])
    )

    with pytest.raises(InvalidResourceDataError):

        adapter.get_bed_snapshot("ICU")


def test_invalid_provider_response_type():

    adapter = ResourceAdapter(
        StubProvider({"beds": []})
    )

    with pytest.raises(InvalidResourceDataError):

        adapter.get_bed_snapshot("ICU")


def test_provider_timeout():

    adapter = ResourceAdapter(
        FailingProvider()
    )

    with pytest.raises(ProviderUnavailableError):

        adapter.get_bed_snapshot("ICU")


def test_invalid_data_source():

    adapter = ResourceAdapter(
        StubProvider(
            [make_bed()],
            source="unknown_source",
        )
    )

    with pytest.raises(InvalidResourceDataError):

        adapter.get_bed_snapshot("ICU")


def test_unsupported_data_source():

    adapter = ResourceAdapter(
        StubProvider(
            [make_bed()],
            source=DataSource.INTELLIGENCE,
        )
    )

    with pytest.raises(InvalidResourceDataError):

        adapter.get_bed_snapshot("ICU")


def test_mock_records_are_independent():

    provider = MockResourceProvider()

    first = provider.list_beds("ICU")

    first[0]["status"] = "maintenance"

    second = provider.list_beds("ICU")

    assert second[0]["status"] == "occupied"


def test_snapshot_ids_unique(adapter):

    first = adapter.get_bed_snapshot("ICU")
    second = adapter.get_bed_snapshot("ICU")

    assert first.snapshot_id != second.snapshot_id


def test_total_hospital_seed_capacity(adapter):

    snapshots = [
        adapter.get_bed_snapshot(code)
        for code in (
            "ER", "MED", "ICU", "SURG", "PED"
        )
    ]

    assert sum(
        s.total_beds for s in snapshots
    ) == 15

    assert sum(
        s.occupied_beds for s in snapshots
    ) == 6

    assert sum(
        s.available_beds for s in snapshots
    ) == 6

    assert sum(
        s.reserved_beds for s in snapshots
    ) == 2

    assert sum(
        s.maintenance_beds for s in snapshots
    ) == 1
