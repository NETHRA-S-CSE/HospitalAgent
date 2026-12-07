"""Validation tests for internal staff resource models."""

from datetime import datetime

import pytest

from pydantic import ValidationError

from agents.core.enums import (
    DataSource,
    StaffShift,
    StaffStatus,
)

from agents.core.models import utc_now

from agents.core.staff_models import (
    StaffResource,
    StaffRoleSummary,
    StaffCapacitySnapshot,
)


def make_resource(**overrides):

    data = {
        "employee_code": "DOC-001",
        "department_code": "ICU",
        "role": "doctor",
        "shift": "day",
        "availability_status": "available",
        "workload_score": 52.0,
        "updated_at": utc_now(),
    }

    data.update(overrides)

    return StaffResource.model_validate(data)


def make_role_summary(**overrides):

    data = {
        "role": "doctor",
        "total_staff": 2,
        "available_staff": 1,
        "on_duty_staff": 1,
        "busy_staff": 0,
        "off_duty_staff": 0,
        "on_leave_staff": 0,
        "average_workload_score": 65.0,
    }

    data.update(overrides)

    return StaffRoleSummary.model_validate(data)


def make_nurse_summary():

    return make_role_summary(
        role="nurse",
        total_staff=3,
        available_staff=1,
        on_duty_staff=0,
        busy_staff=1,
        off_duty_staff=0,
        on_leave_staff=1,
        average_workload_score=41.33,
    )


def make_snapshot(**overrides):

    data = {
        "department_code": "ICU",
        "shift": "day",
        "total_staff": 5,
        "role_summaries": [
            make_role_summary(),
            make_nurse_summary(),
        ],
        "data_source": "synthetic_mock",
        "captured_at": utc_now(),
    }

    data.update(overrides)

    return StaffCapacitySnapshot.model_validate(data)


def test_valid_staff_resource():

    resource = make_resource()

    assert resource.employee_code == "DOC-001"

    assert resource.department_code == "ICU"

    assert resource.role == "doctor"

    assert resource.shift == StaffShift.DAY

    assert (
        resource.availability_status
        == StaffStatus.AVAILABLE
    )

    assert resource.workload_score == 52.0


@pytest.mark.parametrize(
    "status",
    list(StaffStatus),
)
def test_all_staff_statuses(status):

    resource = make_resource(
        availability_status=status
    )

    assert resource.availability_status == status


@pytest.mark.parametrize(
    "shift",
    list(StaffShift),
)
def test_all_staff_shifts(shift):

    resource = make_resource(shift=shift)

    assert resource.shift == shift


@pytest.mark.parametrize(
    "score",
    [0.0, 50.0, 100.0],
)
def test_valid_workload_boundaries(score):

    resource = make_resource(
        workload_score=score
    )

    assert resource.workload_score == score


@pytest.mark.parametrize(
    "score",
    [
        -1,
        101,
        "52",
        True,
        float("nan"),
        float("inf"),
    ],
)
def test_invalid_workload_scores(score):

    with pytest.raises(ValidationError):

        make_resource(workload_score=score)


@pytest.mark.parametrize(
    "field",
    [
        "employee_code",
        "department_code",
        "role",
    ],
)
def test_blank_resource_fields(field):

    with pytest.raises(ValidationError):

        make_resource(**{field: "   "})


def test_invalid_staff_status():

    with pytest.raises(ValidationError):

        make_resource(
            availability_status="unknown"
        )


def test_invalid_staff_shift():

    with pytest.raises(ValidationError):

        make_resource(shift="invalid")


def test_resource_requires_timezone():

    with pytest.raises(ValidationError):

        make_resource(
            updated_at=datetime(2026, 1, 1)
        )


def test_resource_rejects_extra_fields():

    with pytest.raises(ValidationError):

        make_resource(
            full_name="Synthetic Name"
        )


def test_valid_role_summary():

    summary = make_role_summary()

    assert summary.total_staff == 2

    assert summary.available_staff == 1

    assert summary.on_duty_staff == 1

    assert summary.availability_rate == 50.0


def test_role_counts_must_match_total():

    with pytest.raises(
        ValidationError,
        match="Staff status counts",
    ):

        make_role_summary(total_staff=3)


@pytest.mark.parametrize(
    "count",
    [-1, 1.5, "1", True],
)
def test_invalid_staff_counts(count):

    with pytest.raises(ValidationError):

        make_role_summary(
            available_staff=count
        )


def test_nonempty_role_requires_workload():

    with pytest.raises(ValidationError):

        make_role_summary(
            average_workload_score=None
        )


def test_empty_role_summary():

    summary = make_role_summary(
        total_staff=0,
        available_staff=0,
        on_duty_staff=0,
        average_workload_score=None,
    )

    assert summary.total_staff == 0

    assert summary.availability_rate is None


def test_empty_role_cannot_have_workload():

    with pytest.raises(ValidationError):

        make_role_summary(
            total_staff=0,
            available_staff=0,
            on_duty_staff=0,
            average_workload_score=0.0,
        )


@pytest.mark.parametrize(
    "score",
    [-1.0, 101.0, float("nan")],
)
def test_invalid_average_workload(score):

    with pytest.raises(ValidationError):

        make_role_summary(
            average_workload_score=score
        )


def test_valid_staff_snapshot():

    snapshot = make_snapshot()

    assert snapshot.total_staff == 5

    assert snapshot.department_code == "ICU"

    assert snapshot.shift == StaffShift.DAY

    assert len(snapshot.role_summaries) == 2

    assert (
        snapshot.data_source
        == DataSource.SYNTHETIC_MOCK
    )


def test_snapshot_status_aggregation():

    snapshot = make_snapshot()

    assert snapshot.available_staff == 2

    assert snapshot.on_duty_staff == 1

    assert snapshot.busy_staff == 1

    assert snapshot.off_duty_staff == 0

    assert snapshot.on_leave_staff == 1


def test_snapshot_availability_rate():

    snapshot = make_snapshot()

    assert snapshot.availability_rate == 40.0


def test_snapshot_role_totals_must_match():

    with pytest.raises(
        ValidationError,
        match="Role totals",
    ):

        make_snapshot(total_staff=6)


def test_snapshot_rejects_duplicate_roles():

    with pytest.raises(
        ValidationError,
        match="Duplicate staff role",
    ):

        make_snapshot(
            total_staff=4,
            role_summaries=[
                make_role_summary(),
                make_role_summary(),
            ],
        )


def test_snapshot_rejects_case_variant_duplicates():

    with pytest.raises(ValidationError):

        make_snapshot(
            total_staff=4,
            role_summaries=[
                make_role_summary(role="doctor"),
                make_role_summary(role="DOCTOR"),
            ],
        )


def test_snapshot_rejects_intelligence_source():

    with pytest.raises(ValidationError):

        make_snapshot(
            data_source="intelligence"
        )


def test_snapshot_accepts_backend_source():

    snapshot = make_snapshot(
        data_source="backend"
    )

    assert snapshot.data_source == DataSource.BACKEND


def test_snapshot_requires_timezone():

    with pytest.raises(ValidationError):

        make_snapshot(
            captured_at=datetime(2026, 1, 1)
        )


def test_empty_snapshot():

    snapshot = make_snapshot(
        total_staff=0,
        role_summaries=[],
    )

    assert snapshot.available_staff == 0

    assert snapshot.availability_rate is None


def test_snapshot_unique_ids():

    first = make_snapshot()

    second = make_snapshot()

    assert first.snapshot_id != second.snapshot_id


def test_snapshot_json_roundtrip():

    original = make_snapshot()

    restored = StaffCapacitySnapshot.model_validate_json(
        original.model_dump_json()
    )

    assert restored == original


def test_snapshot_rejects_extra_fields():

    with pytest.raises(ValidationError):

        make_snapshot(
            unauthorized_reassignment=True
        )
