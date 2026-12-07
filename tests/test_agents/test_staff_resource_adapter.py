"""Tests for staff resource retrieval and aggregation."""

from collections import Counter

import pytest

from agents.core.enums import (
    DataSource,
    StaffShift,
)

from agents.core.exceptions import (
    InvalidResourceDataError,
    ProviderUnavailableError,
)

from agents.core.models import utc_now

from agents.core.staff_models import (
    StaffResource,
    StaffCapacitySnapshot,
)

from agents.tools.mock_provider import DEPARTMENT_CODES

from agents.tools.mock_staff_provider import (
    MockStaffProvider,
    STAFF_FIXTURES,
)

from agents.tools.staff_resource_adapter import (
    StaffResourceAdapter,
)


def make_adapter():

    return StaffResourceAdapter(
        MockStaffProvider()
    )


def make_record(**overrides):

    record = {
        "employee_code": "DOC-001",
        "department_code": "ICU",
        "role": "doctor",
        "shift": "day",
        "availability_status": "available",
        "workload_score": 52.0,
        "updated_at": utc_now(),
    }

    record.update(overrides)

    return record


class StaticProvider:

    def __init__(
        self,
        records,
        source=DataSource.SYNTHETIC_MOCK,
    ):

        self.records = records
        self.data_source = source

    def list_staff(
        self,
        department_code,
        shift,
    ):

        return self.records


class FailingProvider:

    data_source = DataSource.SYNTHETIC_MOCK

    def list_staff(
        self,
        department_code,
        shift,
    ):

        raise RuntimeError("Synthetic provider failure")


def test_fixture_count():

    assert len(STAFF_FIXTURES) == 12


def test_fixture_employee_codes_unique():

    codes = [
        record[0]
        for record in STAFF_FIXTURES
    ]

    assert len(codes) == len(set(codes))


def test_fixture_role_distribution():

    roles = Counter(
        record[2]
        for record in STAFF_FIXTURES
    )

    assert roles == {
        "doctor": 5,
        "nurse": 5,
        "support": 2,
    }


def test_mock_provider_source():

    assert (
        MockStaffProvider().data_source
        == DataSource.SYNTHETIC_MOCK
    )


def test_mock_provider_filters_department_and_shift():

    records = MockStaffProvider().list_staff(
        "ICU",
        "day",
    )

    assert len(records) == 2

    assert all(
        record["department_code"] == "ICU"
        and record["shift"] == "day"
        for record in records
    )


def test_mock_provider_returns_independent_records():

    provider = MockStaffProvider()

    first = provider.list_staff("ICU", "day")

    first[0]["workload_score"] = 0

    second = provider.list_staff("ICU", "day")

    assert second[0]["workload_score"] == 52.0


def test_get_validated_staff_resources():

    staff = make_adapter().get_staff_resources(
        "ICU",
        "day",
    )

    assert len(staff) == 2

    assert all(
        isinstance(member, StaffResource)
        for member in staff
    )


def test_icu_snapshot():

    snapshot = make_adapter().get_staff_snapshot(
        "ICU",
        "day",
    )

    assert snapshot.total_staff == 2

    assert snapshot.available_staff == 1

    assert snapshot.on_duty_staff == 1

    assert snapshot.availability_rate == 50.0

    assert len(snapshot.role_summaries) == 2


def test_er_snapshot():

    snapshot = make_adapter().get_staff_snapshot(
        "ER",
        "day",
    )

    assert snapshot.total_staff == 3

    assert snapshot.available_staff == 1

    assert snapshot.on_duty_staff == 1

    assert snapshot.busy_staff == 1

    assert snapshot.availability_rate == 33.33


def test_role_workload_values():

    snapshot = make_adapter().get_staff_snapshot(
        "ICU",
        "day",
    )

    roles = {
        summary.role: summary
        for summary in snapshot.role_summaries
    }

    assert roles["doctor"].average_workload_score == 52.0

    assert roles["nurse"].average_workload_score == 74.0


@pytest.mark.parametrize(
    "department,shift,total",
    [
        ("ER", "day", 3),
        ("ER", "evening", 0),
        ("ER", "night", 0),

        ("ICU", "day", 2),
        ("ICU", "evening", 0),
        ("ICU", "night", 0),

        ("MED", "day", 1),
        ("MED", "evening", 1),
        ("MED", "night", 1),

        ("SURG", "day", 1),
        ("SURG", "evening", 1),
        ("SURG", "night", 0),

        ("PED", "day", 1),
        ("PED", "evening", 0),
        ("PED", "night", 1),
    ],
)
def test_department_shift_counts(
    department,
    shift,
    total,
):

    snapshot = make_adapter().get_staff_snapshot(
        department,
        shift,
    )

    assert snapshot.total_staff == total


def test_all_snapshots_account_for_all_staff():

    adapter = make_adapter()

    total = sum(
        adapter.get_staff_snapshot(
            department,
            shift,
        ).total_staff

        for department in DEPARTMENT_CODES
        for shift in StaffShift
    )

    assert total == 12


def test_confirmed_empty_shift():

    snapshot = make_adapter().get_staff_snapshot(
        "ICU",
        "night",
    )

    assert snapshot.total_staff == 0

    assert snapshot.role_summaries == []

    assert snapshot.availability_rate is None


def test_on_leave_status_preserved():

    snapshot = make_adapter().get_staff_snapshot(
        "PED",
        "day",
    )

    assert snapshot.total_staff == 1

    assert snapshot.on_leave_staff == 1

    assert snapshot.available_staff == 0


def test_department_and_shift_normalization():

    snapshot = make_adapter().get_staff_snapshot(
        " icu ",
        " DAY ",
    )

    assert snapshot.department_code == "ICU"

    assert snapshot.shift == StaffShift.DAY


@pytest.mark.parametrize(
    "department",
    ["", "   ", None, 123, "A" * 33, "UNKNOWN"],
)
def test_invalid_department(department):

    with pytest.raises(InvalidResourceDataError):

        make_adapter().get_staff_snapshot(
            department,
            "day",
        )


@pytest.mark.parametrize(
    "shift",
    ["", "invalid", None, 123],
)
def test_invalid_shift(shift):

    with pytest.raises(InvalidResourceDataError):

        make_adapter().get_staff_snapshot(
            "ICU",
            shift,
        )


def test_mock_provider_rejects_invalid_shift():

    with pytest.raises(InvalidResourceDataError):

        MockStaffProvider().list_staff(
            "ICU",
            "invalid",
        )


def test_provider_failure_wrapped():

    adapter = StaffResourceAdapter(
        FailingProvider()
    )

    with pytest.raises(ProviderUnavailableError):

        adapter.get_staff_snapshot(
            "ICU",
            "day",
        )


@pytest.mark.parametrize(
    "records",
    [None, {}, "invalid", ()],
)
def test_invalid_provider_response_type(records):

    adapter = StaffResourceAdapter(
        StaticProvider(records)
    )

    with pytest.raises(InvalidResourceDataError):

        adapter.get_staff_snapshot(
            "ICU",
            "day",
        )


@pytest.mark.parametrize(
    "source",
    ["unknown", "intelligence", None],
)
def test_invalid_provider_source(source):

    adapter = StaffResourceAdapter(
        StaticProvider(
            [make_record()],
            source=source,
        )
    )

    with pytest.raises(InvalidResourceDataError):

        adapter.get_staff_snapshot(
            "ICU",
            "day",
        )


def test_backend_provenance_preserved():

    adapter = StaffResourceAdapter(
        StaticProvider(
            [make_record()],
            source=DataSource.BACKEND,
        )
    )

    snapshot = adapter.get_staff_snapshot(
        "ICU",
        "day",
    )

    assert snapshot.data_source == DataSource.BACKEND


def test_department_mismatch_rejected():

    adapter = StaffResourceAdapter(
        StaticProvider([
            make_record(department_code="ER")
        ])
    )

    with pytest.raises(
        InvalidResourceDataError,
        match="different department",
    ):

        adapter.get_staff_snapshot(
            "ICU",
            "day",
        )


def test_shift_mismatch_rejected():

    adapter = StaffResourceAdapter(
        StaticProvider([
            make_record(shift="night")
        ])
    )

    with pytest.raises(
        InvalidResourceDataError,
        match="different shift",
    ):

        adapter.get_staff_snapshot(
            "ICU",
            "day",
        )


def test_duplicate_employee_rejected():

    adapter = StaffResourceAdapter(
        StaticProvider([
            make_record(),
            make_record(),
        ])
    )

    with pytest.raises(
        InvalidResourceDataError,
        match="Duplicate employee",
    ):

        adapter.get_staff_snapshot(
            "ICU",
            "day",
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"workload_score": 101},
        {"availability_status": "unknown"},
        {"employee_code": ""},
        {"role": ""},
        {"full_name": "Synthetic Name"},
    ],
)
def test_invalid_staff_record(overrides):

    adapter = StaffResourceAdapter(
        StaticProvider([
            make_record(**overrides)
        ])
    )

    with pytest.raises(
        InvalidResourceDataError,
        match="schema validation",
    ):

        adapter.get_staff_snapshot(
            "ICU",
            "day",
        )


def test_role_grouping_and_average_workload():

    records = [
        make_record(
            employee_code="DOC-001",
            role="doctor",
            workload_score=40.0,
        ),

        make_record(
            employee_code="DOC-002",
            role="DOCTOR",
            availability_status="on_duty",
            workload_score=80.0,
        ),
    ]

    adapter = StaffResourceAdapter(
        StaticProvider(records)
    )

    snapshot = adapter.get_staff_snapshot(
        "ICU",
        "day",
    )

    assert len(snapshot.role_summaries) == 1

    summary = snapshot.role_summaries[0]

    assert summary.role == "doctor"

    assert summary.total_staff == 2

    assert summary.available_staff == 1

    assert summary.on_duty_staff == 1

    assert summary.average_workload_score == 60.0


def test_off_duty_status_preserved():

    adapter = StaffResourceAdapter(
        StaticProvider([
            make_record(
                availability_status="off_duty"
            )
        ])
    )

    snapshot = adapter.get_staff_snapshot(
        "ICU",
        "day",
    )

    assert snapshot.off_duty_staff == 1

    assert snapshot.available_staff == 0


def test_snapshot_ids_unique():

    adapter = make_adapter()

    first = adapter.get_staff_snapshot(
        "ICU",
        "day",
    )

    second = adapter.get_staff_snapshot(
        "ICU",
        "day",
    )

    assert first.snapshot_id != second.snapshot_id


def test_snapshot_json_roundtrip():

    snapshot = make_adapter().get_staff_snapshot(
        "ICU",
        "day",
    )

    restored = StaffCapacitySnapshot.model_validate_json(
        snapshot.model_dump_json()
    )

    assert restored == snapshot
