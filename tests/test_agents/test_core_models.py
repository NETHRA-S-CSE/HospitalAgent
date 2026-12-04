import pytest

from pydantic import ValidationError

from agents.core.enums import (
    AgentName,
    BedStatus,
    DataSource,
    EventType,
    FindingSeverity,
    FindingStatus,
)

from agents.core.models import (
    ActionProposal,
    AgentFinding,
    BedCapacitySnapshot,
    BedResource,
    HospitalEvent,
    utc_now,
)


def make_event(**changes):
    data = {
        "event_type": EventType.BED_SHORTAGE,
        "department_code": "ICU",
        "description": "Synthetic ICU capacity alert",
        "forecast_hours": 6,
    }

    data.update(changes)
    return HospitalEvent(**data)


def make_snapshot(**changes):
    data = {
        "department_code": "ICU",
        "total_beds": 20,
        "occupied_beds": 15,
        "available_beds": 2,
        "reserved_beds": 1,
        "maintenance_beds": 2,
        "data_source": DataSource.SYNTHETIC_MOCK,
        "captured_at": utc_now(),
    }

    data.update(changes)
    return BedCapacitySnapshot(**data)


def make_proposal(**changes):
    data = {
        "requested_by_agent": AgentName.BED,
        "department_code": "ICU",
        "action_type": "synthetic_review",
        "summary": "Review synthetic capacity proposal",
        "reasoning": "Additional capacity requires review.",
        "resource_references": ["SYNTH-BED-001"],
        "evidence_refs": ["synthetic-evidence-001"],
        "constraints": ["Verify current availability"],
    }

    data.update(changes)
    return ActionProposal(**data)


def test_valid_event():
    event = make_event()

    assert event.department_code == "ICU"
    assert event.forecast_hours == 6
    assert event.synthetic_only is True


def test_event_ids_are_unique():
    assert make_event().event_id != make_event().event_id


@pytest.mark.parametrize("hours", [0, -1, 25])
def test_invalid_forecast_hours(hours):
    with pytest.raises(ValidationError):
        make_event(forecast_hours=hours)


def test_invalid_event_type():
    with pytest.raises(ValidationError):
        make_event(event_type="unknown_event")


def test_empty_department():
    with pytest.raises(ValidationError):
        make_event(department_code="   ")


def test_non_synthetic_event_rejected():
    with pytest.raises(ValidationError):
        make_event(synthetic_only=False)


def test_naive_event_timestamp_rejected():
    with pytest.raises(ValidationError):
        make_event(created_at="2026-01-01T10:00:00")


def test_valid_bed_resource():
    bed = BedResource(
        bed_number="ICU-303",
        department_code="ICU",
        ward_type="icu",
        status=BedStatus.AVAILABLE,
        is_critical=True,
        updated_at=utc_now(),
    )

    assert bed.status == BedStatus.AVAILABLE


def test_invalid_bed_status():
    with pytest.raises(ValidationError):
        BedResource(
            bed_number="ICU-303",
            department_code="ICU",
            ward_type="icu",
            status="unknown",
            is_critical=True,
            updated_at=utc_now(),
        )


def test_valid_capacity_snapshot():
    snapshot = make_snapshot()

    assert snapshot.total_beds == 20
    assert snapshot.available_beds == 2
    assert snapshot.occupancy_rate == 75.0


def test_reserved_and_maintenance_are_not_available():
    snapshot = make_snapshot()

    assert snapshot.available_beds == 2
    assert snapshot.total_beds - snapshot.occupied_beds == 5


def test_inconsistent_capacity_rejected():
    with pytest.raises(ValidationError):
        make_snapshot(available_beds=5)


def test_negative_capacity_rejected():
    with pytest.raises(ValidationError):
        make_snapshot(available_beds=-1)


def test_zero_capacity_snapshot():
    snapshot = make_snapshot(
        total_beds=0,
        occupied_beds=0,
        available_beds=0,
        reserved_beds=0,
        maintenance_beds=0,
    )

    assert snapshot.occupancy_rate is None


def test_valid_agent_finding():
    finding = AgentFinding(
        agent_name=AgentName.BED,
        department_code="ICU",
        status=FindingStatus.SUCCESS,
        severity=FindingSeverity.WARNING,
        summary="Synthetic resource finding",
        evidence_refs=["snapshot-001"],
    )

    assert finding.agent_name == AgentName.BED
    assert finding.evidence_refs == ["snapshot-001"]


def test_valid_proposal_requires_approval():
    proposal = make_proposal()

    assert proposal.requires_approval is True
    assert proposal.backend_revalidation_required is True
    assert proposal.execution_performed is False


def test_cannot_disable_approval():
    with pytest.raises(ValidationError):
        make_proposal(requires_approval=False)


def test_cannot_disable_backend_validation():
    with pytest.raises(ValidationError):
        make_proposal(backend_revalidation_required=False)


def test_cannot_mark_proposal_executed():
    with pytest.raises(ValidationError):
        make_proposal(execution_performed=True)


def test_proposal_requires_resource_references():
    with pytest.raises(ValidationError):
        make_proposal(resource_references=[])


def test_proposal_requires_evidence():
    with pytest.raises(ValidationError):
        make_proposal(evidence_refs=[])


def test_duplicate_resource_references_rejected():
    with pytest.raises(ValidationError):
        make_proposal(
            resource_references=["BED-001", "BED-001"]
        )


def test_blank_constraints_rejected():
    with pytest.raises(ValidationError):
        make_proposal(constraints=["   "])


def test_unknown_proposal_field_rejected():
    with pytest.raises(ValidationError):
        make_proposal(execute_immediately=True)
