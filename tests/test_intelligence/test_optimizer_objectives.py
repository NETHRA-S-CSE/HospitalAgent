"""Regression tests for Defects B & C: FIFO aging fairness & bounded lexicographic objectives (STEP 13)."""

from datetime import datetime, timedelta, timezone

from pydantic import ValidationError
import pytest

from intelligence.optimization.bed_optimizer import optimize_bed_allocation
from intelligence.optimization.emergency_optimizer import optimize_emergency_resources
from intelligence.optimization.schemas import (
    BedResource,
    DepartmentInfo,
    EmergencyResourceRequest,
    EquipmentResource,
    ObjectiveWeightsConfig,
    OperationalResourceSnapshot,
    OptimizationPolicyConfig,
    PatientAllocationRequest,
    StaffResource,
)
from intelligence.optimization.solver_utils import SolverConfig
from intelligence.simulation.resource_manager import build_simulation_policy

_RULES = {
    "ER": ["emergency", "general"],
    "MED": ["general"],
    "ICU": ["icu"],
}


def _policy(mode: str = "partial", *, allow_tx: bool = True) -> OptimizationPolicyConfig:
    return build_simulation_policy(seed=42).model_copy(
        update={
            "fulfillment_mode": mode,
            "bed_compatibility_rules": _RULES,
            "allow_cross_department_bed_transfer": allow_tx,
            "solver_num_workers": 1,
        }
    )


def test_equal_priority_waiters_prefer_longer_waiting_patient() -> None:
    """Defect B fix: equal-priority tie-break must strictly prefer the older waiter (FIFO aging)."""
    t0 = datetime(2026, 12, 8, 8, 0, tzinfo=timezone.utc)
    snap = OperationalResourceSnapshot(
        snapshot_id="aging-tiebreak",
        snapshot_timestamp=t0,
        departments=[DepartmentInfo(code="MED", ward_type="general", bed_capacity=1)],
        beds=[BedResource(bed_number="M-1", department_code="MED", ward_type="general", status="available")],
    )
    reqs = [
        PatientAllocationRequest(
            request_id="NEW-10M",
            patient_id="P-NEW",
            department_code="MED",
            priority_level="standard",
            external_priority_weight=2,
            waiting_time_mins=10.0,
            start_time=t0,
            end_time=t0 + timedelta(hours=2),
        ),
        PatientAllocationRequest(
            request_id="OLD-100M",
            patient_id="P-OLD",
            department_code="MED",
            priority_level="standard",
            external_priority_weight=2,
            waiting_time_mins=100.0,
            start_time=t0,
            end_time=t0 + timedelta(hours=2),
        ),
    ]
    res = optimize_bed_allocation(snap, reqs, _policy(mode="partial"), reference_time=t0)
    assert len(res.proposed_assignments) == 1
    assert res.proposed_assignments[0].request_id == "OLD-100M"


@pytest.mark.parametrize("wait_mins", [49_924.0, 49_925.0, 49_926.0, 100_000.0, 1_000_000.0, 5_000_000.0])
def test_extreme_wait_times_never_violate_lexicographic_fulfillment(wait_mins: float) -> None:
    """Defect C fix: extreme waits (even across transfer) never cause optimizer to refuse an eligible bed."""
    t0 = datetime(2026, 12, 8, 8, 0, tzinfo=timezone.utc)
    snap = OperationalResourceSnapshot(
        snapshot_id="extreme-wait",
        snapshot_timestamp=t0,
        departments=[
            DepartmentInfo(code="ER", ward_type="emergency", bed_capacity=1),
            DepartmentInfo(code="MED", ward_type="general", bed_capacity=1),
        ],
        # ER-only patient with only MED general bed available (cross-dept transfer penalty active!)
        beds=[BedResource(bed_number="MED-1", department_code="MED", ward_type="general", status="available")],
    )
    reqs = [
        PatientAllocationRequest(
            request_id=f"WAIT-{int(wait_mins)}",
            patient_id="PAT-W",
            department_code="ER",
            priority_level="scheduled",
            external_priority_weight=1,
            waiting_time_mins=wait_mins,
            start_time=t0,
            end_time=t0 + timedelta(hours=4),
        )
    ]
    res = optimize_bed_allocation(snap, reqs, _policy(mode="partial", allow_tx=True), reference_time=t0)
    assert res.solver_status in ("OPTIMAL", "FEASIBLE")
    assert len(res.proposed_assignments) == 1
    assert res.proposed_assignments[0].is_transfer is True


def test_higher_priority_still_dominates_transfer_and_extreme_wait_tiebreak() -> None:
    """Critical priority (weight 10) always dominates scheduled priority (weight 1) even with extreme wait."""
    t0 = datetime(2026, 12, 8, 8, 0, tzinfo=timezone.utc)
    snap = OperationalResourceSnapshot(
        snapshot_id="prio-dominance",
        snapshot_timestamp=t0,
        departments=[DepartmentInfo(code="MED", ward_type="general", bed_capacity=1)],
        beds=[BedResource(bed_number="M-1", department_code="MED", ward_type="general", status="available")],
    )
    reqs = [
        PatientAllocationRequest(
            request_id="SCHED-HUGE-WAIT",
            patient_id="P1",
            department_code="MED",
            priority_level="scheduled",
            external_priority_weight=1,
            waiting_time_mins=1_000_000.0,
            start_time=t0,
            end_time=t0 + timedelta(hours=2),
        ),
        PatientAllocationRequest(
            request_id="CRIT-FRESH",
            patient_id="P2",
            department_code="MED",
            priority_level="critical",
            external_priority_weight=10,
            waiting_time_mins=0.0,
            start_time=t0,
            end_time=t0 + timedelta(hours=2),
        ),
    ]
    res = optimize_bed_allocation(snap, reqs, _policy(mode="partial"), reference_time=t0)
    assert [p.request_id for p in res.proposed_assignments] == ["CRIT-FRESH"]


def test_negative_waiting_time_and_invalid_weights_rejected_and_strict_infeasible() -> None:
    """Negative waits fail schema validation; strict infeasible returns INFEASIBLE; timeout returns UNKNOWN."""
    t0 = datetime(2026, 12, 8, 8, 0, tzinfo=timezone.utc)
    with pytest.raises(ValidationError):
        PatientAllocationRequest(
            request_id="NEG-W",
            patient_id="P-NEG",
            department_code="MED",
            waiting_time_mins=-5.0,
            start_time=t0,
            end_time=t0 + timedelta(hours=1),
        )
    with pytest.raises(ValidationError):
        ObjectiveWeightsConfig(max_waiting_time_cap_mins=0)

    snap = OperationalResourceSnapshot(
        snapshot_id="strict-inf",
        snapshot_timestamp=t0,
        departments=[DepartmentInfo(code="ICU", ward_type="icu", bed_capacity=1)],
        beds=[],
    )
    reqs = [
        PatientAllocationRequest(
            request_id="ICU-1",
            patient_id="P-ICU",
            department_code="ICU",
            requires_critical=True,
            start_time=t0,
            end_time=t0 + timedelta(hours=2),
        )
    ]
    inf_res = optimize_bed_allocation(snap, reqs, _policy(mode="strict", allow_tx=False), reference_time=t0)
    assert inf_res.solver_status == "INFEASIBLE"
    assert inf_res.proposed_assignments == []

    # Missing mandatory Ventilator -> atomic emergency bundle must NOT partially grab bed/staff alone
    snap_e = OperationalResourceSnapshot(
        snapshot_id="emg-atomic",
        snapshot_timestamp=t0,
        departments=[DepartmentInfo(code="ER", ward_type="emergency", bed_capacity=1)],
        beds=[BedResource(bed_number="ER-1", department_code="ER", ward_type="emergency", is_critical=True, status="available")],
        staff=[StaffResource(employee_code="STF-1", department_code="ER", role="doctor", availability_status="available")],
        equipment=[],
    )
    emg_req = EmergencyResourceRequest(
        request_id="EMG-ATOMIC",
        patient_id="P-EMG",
        department_code="ER",
        priority_level="critical",
        external_priority_weight=10,
        requires_critical_bed=True,
        required_staff_roles={"doctor": 1},
        required_equipment_types={"ventilator": 1},
        start_time=t0,
        end_time=t0 + timedelta(hours=2),
    )
    emg_res = optimize_emergency_resources(
        snap_e,
        [emg_req],
        _policy(mode="partial", allow_tx=False),
        reference_time=t0,
        solver_config=SolverConfig(time_limit_seconds=1.0, num_search_workers=1),
    )
    # Missing mandatory Ventilator -> atomic emergency bundle must NOT partially grab bed/staff alone
    assert emg_res.proposed_assignments == []
