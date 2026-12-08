"""Single authoritative resource state manager inside the SimPy digital twin."""

from __future__ import annotations

from collections import Counter
from datetime import datetime
from typing import Any

from intelligence.optimization.constraints import detect_existing_staff_violations
from intelligence.optimization.schemas import (
    AllocationProposal,
    ConstraintViolation,
    EmergencyResourceRequest,
    OperationalResourceSnapshot,
    OptimizationPolicyConfig,
    OptimizationResult,
    PatientAllocationRequest,
    TimeInterval,
)
from intelligence.optimization.validation import validate_optimization_result
from intelligence.simulation.hospital_environment import DEFAULT_INVENTORY_RULES, SimulationClock
from intelligence.simulation.schemas import (
    ExogenousEquipmentEvent,
    ExogenousInventoryEvent,
    ExogenousStaffEvent,
    HospitalState,
    InventoryConsumptionRule,
    PatientJourney,
    ResourceEvent,
)


DEFAULT_SIM_BED_RULES: dict[str, list[str]] = {
    "ER": ["emergency", "general"],
    "MED": ["general", "emergency"],
    "ICU": ["icu"],
    "SURG": ["surgical", "icu"],
    "PED": ["pediatric", "general"],
}


def build_simulation_policy(
    *,
    overrides: dict[str, Any] | None = None,
    seed: int = 42,
) -> OptimizationPolicyConfig:
    """Create explicit synthetic optimization policy config for simulation."""
    base: dict[str, Any] = {
        "policy_version": "synthetic_sim_policy_v0.1",
        "policy_source": "synthetic_test_policy",
        "fulfillment_mode": "partial",
        "bed_compatibility_rules": DEFAULT_SIM_BED_RULES,
        "critical_bed_policy_configured": True,
        "allow_cross_department_bed_transfer": True,
        "staffing_requirements_configured": True,
        "max_weekly_hours": 48.0,
        "min_rest_hours_between_shifts": 0.0,  # short-duration ED bundles handled cleanly; shift checks explicit
        "allow_staff_cross_dept_reassignment": True,
        "equipment_policy_configured": True,
        "allow_equipment_transfers": True,
        "max_transfer_time_mins": 45,
        "emergency_policy_configured": True,
        "solver_time_limit_seconds": 2.0,
        "solver_num_workers": 1,
        "random_seed": int(seed),
    }
    if overrides:
        base.update(overrides)
    return OptimizationPolicyConfig(**base)


class HospitalResourceManager:
    """Authoritative virtual hospital state shared between SimPy processes and allocation adapters."""

    def __init__(
        self,
        initial_state: HospitalState,
        clock: SimulationClock,
        policy: OptimizationPolicyConfig,
        *,
        allocation_strategy: str = "optimized",
        enable_event_logging: bool = True,
        max_logged_events: int = 25_000,
        equipment_contingency: str = "hold_until_repaired",
        inventory_rules: dict[str, InventoryConsumptionRule] | None = None,
        inventory_consumption_multiplier: float = 1.0,
    ) -> None:
        if initial_state.snapshot is None:
            raise ValueError("HospitalState must include OperationalResourceSnapshot.")
        self.clock = clock
        self.policy = policy
        self.allocation_strategy = allocation_strategy
        self.enable_event_logging = enable_event_logging
        self.max_logged_events = max_logged_events
        self.equipment_contingency = equipment_contingency
        self.inventory_rules = inventory_rules or DEFAULT_INVENTORY_RULES
        self.inventory_consumption_multiplier = float(inventory_consumption_multiplier)

        snap = initial_state.snapshot.model_copy(deep=True)
        self.departments = [d.model_copy(deep=True) for d in snap.departments]
        self.dept_map = {d.code: d for d in self.departments}

        self.beds_by_num = {b.bed_number: b.model_copy(deep=True) for b in snap.beds}
        self.staff_by_code = {s.employee_code: s.model_copy(deep=True) for s in snap.staff}
        self.equip_by_tag = {e.asset_tag: e.model_copy(deep=True) for e in snap.equipment}
        self.inventory_by_sku = {k: v.model_copy(deep=True) for k, v in initial_state.inventory_by_sku.items()}

        self.existing_bed_commitments = {k: list(v) for k, v in snap.existing_bed_commitments.items()}
        self.existing_staff_commitments = {k: list(v) for k, v in snap.existing_staff_commitments.items()}
        self.existing_equipment_commitments = {k: list(v) for k, v in snap.existing_equipment_commitments.items()}

        # Operational tracking
        self.active_bed_patient: dict[str, str] = {}
        self.active_equip_patient: dict[str, str] = {}
        self.waiting_queue: dict[str, PatientJourney] = {}
        self.all_journeys: dict[str, PatientJourney] = {}
        self.active_surges: set[str] = set()

        # Staff & equipment tracking
        self.staff_absent_reasons: dict[str, str] = {}
        self.equipment_failed_tags: set[str] = set()
        self.equipment_total_downtime_mins: float = 0.0
        self.equipment_failures_count: int = 0
        self._equip_down_since: dict[str, float] = {}
        self._pending_repair_on_release: dict[str, float] = {}
        self._current_week_idx: int = 0

        # Pre-existing historical staff violations
        self.historical_staff_violations = detect_existing_staff_violations(
            list(self.staff_by_code.values()), policy
        )
        self.proposed_constraint_violations: list[ConstraintViolation] = []
        self.validation_failures_count: int = 0

        # Event logs & summaries
        self._event_counter: int = 0
        self.event_summary: Counter[str] = Counter()
        self.event_log: list[ResourceEvent] = []

        # Continuous time-weighted area integrators
        self._last_area_minute: float = 0.0
        self._area_queue_len: float = 0.0
        self._area_dept_queue: Counter[str] = Counter()
        self._area_beds_occupied: float = 0.0
        self._area_dept_occupied: Counter[str] = Counter()
        self._area_equip_in_use: float = 0.0
        self._area_staff_busy: float = 0.0

        self.verify_bed_conservation()

    def advance_time_weighted_areas(self, now_minute: float) -> None:
        """Accumulate piece-wise constant state areas over [last_minute, now_minute)."""
        dt = float(now_minute) - self._last_area_minute
        if dt <= 0.0:
            self._last_area_minute = float(now_minute)
            return

        self._area_queue_len += len(self.waiting_queue) * dt
        for j in self.waiting_queue.values():
            self._area_dept_queue[j.department_code] += dt

        occ_total = 0
        for b in self.beds_by_num.values():
            if b.status in ("occupied", "reserved"):
                occ_total += 1
                self._area_dept_occupied[b.department_code] += dt
        self._area_beds_occupied += occ_total * dt

        in_use_eq = sum(1 for e in self.equip_by_tag.values() if e.status in ("in_use", "reserved"))
        self._area_equip_in_use += in_use_eq * dt

        busy_staff = sum(
            1 for s in self.staff_by_code.values() if s.availability_status in ("on_duty", "busy")
        )
        self._area_staff_busy += busy_staff * dt

        self._last_area_minute = float(now_minute)

    def handle_week_rollover_if_needed(self, now_minute: float) -> None:
        """Reset weekly rolling worked hours cleanly when simulation crosses a 7-day boundary."""
        week_idx = int(now_minute // (7 * 24 * 60))
        if week_idx > self._current_week_idx:
            for member in self.staff_by_code.values():
                member.hours_worked_week_to_date = 0.0
            self._current_week_idx = week_idx

    def verify_bed_conservation(self) -> None:
        """Verify occupied + available + reserved + maintenance == total_capacity per department."""
        for dept in self.departments:
            dept_beds = [b for b in self.beds_by_num.values() if b.department_code == dept.code]
            counts = Counter(b.status for b in dept_beds)
            total = counts["occupied"] + counts["available"] + counts["reserved"] + counts["maintenance"]
            if total != dept.bed_capacity or len(dept_beds) != dept.bed_capacity:
                raise AssertionError(
                    f"Bed capacity invariant violated in {dept.code}: sum={total}, len={len(dept_beds)}, cap={dept.bed_capacity}."
                )

    def log_event(
        self,
        event_type: str,
        *,
        department_code: str | None = None,
        request_id: str | None = None,
        patient_id: str | None = None,
        resource_id: str | None = None,
        previous_state: str = "",
        updated_state: str = "",
        solver_status: str | None = None,
        reason: str = "",
    ) -> None:
        self._event_counter += 1
        self.event_summary[event_type] += 1
        if not self.enable_event_logging or len(self.event_log) >= self.max_logged_events:
            return
        now_m = self.clock.now_minute
        self.event_log.append(
            ResourceEvent(
                event_id=f"EV-{self._event_counter:06d}",
                virtual_minute=round(now_m, 3),
                virtual_timestamp=self.clock.to_utc(now_m),
                event_type=event_type,  # type: ignore[arg-type]
                department_code=department_code,
                request_id=request_id,
                patient_id=patient_id,
                resource_id=resource_id,
                previous_state=previous_state,
                updated_state=updated_state,
                allocation_strategy=self.allocation_strategy,
                solver_status=solver_status,
                reason=reason,
            )
        )

    def build_current_snapshot(self, snapshot_id: str | None = None) -> OperationalResourceSnapshot:
        """Export current authoritative state cleanly without leaking future simulated events."""
        now_utc = self.clock.now_utc
        self.handle_week_rollover_if_needed(self.clock.now_minute)

        # Clean up expired booking intervals before exporting snapshot
        for intervals in (
            self.existing_bed_commitments,
            self.existing_staff_commitments,
            self.existing_equipment_commitments,
        ):
            for key in list(intervals.keys()):
                intervals[key] = [iv for iv in intervals[key] if iv.end_time > now_utc]

        beds_copy = []
        for b in self.beds_by_num.values():
            bc = b.model_copy(deep=True)
            bc.updated_at = now_utc
            beds_copy.append(bc)

        staff_copy = []
        for s in self.staff_by_code.values():
            sc = s.model_copy(deep=True)
            staff_copy.append(sc)

        eq_copy = []
        for e in self.equip_by_tag.values():
            ec = e.model_copy(deep=True)
            ec.updated_at = now_utc
            eq_copy.append(ec)

        return OperationalResourceSnapshot(
            snapshot_id=snapshot_id or f"snap-t{int(round(self.clock.now_minute))}",
            snapshot_timestamp=now_utc,
            snapshot_version="simpy_v1",
            max_snapshot_staleness_mins=100_000.0,
            departments=[d.model_copy(deep=True) for d in self.departments],
            beds=beds_copy,
            staff=staff_copy,
            equipment=eq_copy,
            existing_bed_commitments={k: list(v) for k, v in self.existing_bed_commitments.items() if v},
            existing_staff_commitments={k: list(v) for k, v in self.existing_staff_commitments.items() if v},
            existing_equipment_commitments={k: list(v) for k, v in self.existing_equipment_commitments.items() if v},
        )

    def validate_and_commit_proposals(
        self,
        result: OptimizationResult,
        snapshot: OperationalResourceSnapshot,
        *,
        bed_requests: list[PatientAllocationRequest] | None = None,
        emergency_requests: list[EmergencyResourceRequest] | None = None,
        patient_meta_by_req: dict[str, dict[str, Any]] | None = None,
    ) -> list[str]:
        """Independently verify proposals against live snapshot and atomically reserve bundles.

        Returns list of request_ids successfully admitted & committed. Any bundle that
        fails validation or misses mandatory resources is rolled back cleanly with zero
        orphan reservations.
        """
        if not result.proposed_assignments:
            return []

        violations = validate_optimization_result(
            result,
            snapshot,
            policy=self.policy,
            bed_requests=bed_requests,
            emergency_requests=emergency_requests,
            reference_time=self.clock.now_utc,
        )
        if violations:
            self.validation_failures_count += 1
            self.proposed_constraint_violations.extend(violations)
            return []

        self.advance_time_weighted_areas(self.clock.now_minute)

        by_req: dict[str, list[AllocationProposal]] = {}
        for p in result.proposed_assignments:
            by_req.setdefault(p.request_id, []).append(p)

        emg_map = {r.request_id: r for r in (emergency_requests or [])}
        admitted_req_ids: list[str] = []

        for req_id, props in by_req.items():
            # Verify atomic bundle completeness before acquiring any resource
            if req_id in emg_map and not emg_map[req_id].allow_partial_bundle:
                emg = emg_map[req_id]
                has_bed = any(p.resource_category == "bed" for p in props)
                if emg.requires_bed and not has_bed:
                    continue
                if any(
                    sum(1 for p in props if p.resource_category == "staff" and p.role == role) != need
                    for role, need in emg.required_staff_roles.items()
                ):
                    continue
                if any(
                    sum(1 for p in props if p.resource_category == "equipment" and p.equipment_type == eq_t) != need
                    for eq_t, need in emg.required_equipment_types.items()
                ):
                    continue

            # Double-check current in-memory exclusivity before atomic mutation
            conflict = False
            for p in props:
                if p.resource_category == "bed":
                    bed = self.beds_by_num.get(p.resource_id)
                    if bed is None or bed.status != "available":
                        conflict = True
                        break
                elif p.resource_category == "equipment":
                    eq = self.equip_by_tag.get(p.resource_id)
                    if eq is None or eq.status != "available" or eq.supporting_patient_id is not None:
                        conflict = True
                        break
                elif p.resource_category == "staff":
                    st = self.staff_by_code.get(p.resource_id)
                    if st is None or not st.confirmed_available or st.is_on_leave_or_absent:
                        conflict = True
                        break
            if conflict:
                self.validation_failures_count += 1
                continue

            # Atomic commit across bed, staff, equipment
            journey = self.waiting_queue.pop(req_id, None)
            if journey is None:
                continue

            now_m = float(self.clock.now_minute)
            journey.admitted_minute = now_m
            journey.waiting_time_mins = max(0.0, now_m - float(journey.arrival_minute))
            journey.status = "admitted"
            journey.censoring_status = "right_censored_admitted"

            for p in props:
                if p.resource_category == "bed":
                    bed = self.beds_by_num[p.resource_id]
                    prev_s = bed.status
                    bed.status = "occupied"
                    self.active_bed_patient[bed.bed_number] = journey.patient_id
                    journey.assigned_bed = bed.bed_number
                    if p.is_transfer:
                        journey.transfers_count += 1
                    self.log_event(
                        "resource_acquisition",
                        department_code=p.target_department_code,
                        request_id=req_id,
                        patient_id=journey.patient_id,
                        resource_id=bed.bed_number,
                        previous_state=prev_s,
                        updated_state="occupied",
                        solver_status=result.solver_status,
                        reason="bed_allocated",
                    )
                elif p.resource_category == "staff":
                    st = self.staff_by_code[p.resource_id]
                    prev_s = st.availability_status
                    dur_h = (p.end_time - p.start_time).total_seconds() / 3600.0
                    st.hours_worked_week_to_date += dur_h
                    st.availability_status = "busy"
                    st.last_shift_end_utc = p.end_time
                    iv = TimeInterval(start_time=p.start_time, end_time=p.end_time, reason=f"sim:{req_id}")
                    self.existing_staff_commitments.setdefault(st.employee_code, []).append(iv)
                    journey.assigned_staff.append(st.employee_code)
                    if p.is_transfer:
                        journey.transfers_count += 1
                    self.log_event(
                        "resource_acquisition",
                        department_code=p.target_department_code,
                        request_id=req_id,
                        patient_id=journey.patient_id,
                        resource_id=st.employee_code,
                        previous_state=prev_s,
                        updated_state="busy",
                        solver_status=result.solver_status,
                        reason=f"staff_bundle:{p.role}",
                    )
                elif p.resource_category == "equipment":
                    eq = self.equip_by_tag[p.resource_id]
                    prev_s = eq.status
                    eq.status = "in_use"
                    eq.supporting_patient_id = journey.patient_id
                    self.active_equip_patient[eq.asset_tag] = journey.patient_id
                    journey.assigned_equipment.append(eq.asset_tag)
                    if p.is_transfer:
                        journey.transfers_count += 1
                    self.log_event(
                        "resource_acquisition",
                        department_code=p.target_department_code,
                        request_id=req_id,
                        patient_id=journey.patient_id,
                        resource_id=eq.asset_tag,
                        previous_state=prev_s,
                        updated_state="in_use",
                        solver_status=result.solver_status,
                        reason=f"equipment_allocated:{eq.equipment_type}",
                    )

            self.log_event(
                "admission",
                department_code=journey.department_code,
                request_id=req_id,
                patient_id=journey.patient_id,
                resource_id=journey.assigned_bed,
                previous_state="waiting",
                updated_state="admitted",
                solver_status=result.solver_status,
                reason=f"wait={journey.waiting_time_mins:.2f}m",
            )
            admitted_req_ids.append(req_id)

        self.verify_bed_conservation()
        return admitted_req_ids

    def release_patient_resources(self, journey: PatientJourney) -> list[tuple[str, float]]:
        """Release bed, staff busy flags, and equipment held by a discharging patient.

        Returns list of ``(asset_tag, pending_repair_mins)`` for equipment that failed
        during active use and must enter maintenance immediately upon release.
        """
        self.advance_time_weighted_areas(self.clock.now_minute)
        now_m = self.clock.now_minute
        pending_repairs: list[tuple[str, float]] = []

        if journey.assigned_bed and journey.assigned_bed in self.beds_by_num:
            bed = self.beds_by_num[journey.assigned_bed]
            prev_s = bed.status
            bed.status = "available"
            self.active_bed_patient.pop(bed.bed_number, None)
            self.log_event(
                "resource_release",
                department_code=bed.department_code,
                request_id=journey.request_id,
                patient_id=journey.patient_id,
                resource_id=bed.bed_number,
                previous_state=prev_s,
                updated_state="available",
                reason="patient_discharge",
            )

        for emp_code in journey.assigned_staff:
            st = self.staff_by_code.get(emp_code)
            if st is not None and not st.is_on_leave_or_absent:
                prev_s = st.availability_status
                st.availability_status = "on_duty"
                self.log_event(
                    "resource_release",
                    department_code=st.department_code,
                    request_id=journey.request_id,
                    patient_id=journey.patient_id,
                    resource_id=emp_code,
                    previous_state=prev_s,
                    updated_state="on_duty",
                    reason="bundle_hold_completed",
                )

        for tag in journey.assigned_equipment:
            eq = self.equip_by_tag.get(tag)
            if eq is not None:
                prev_s = eq.status
                eq.supporting_patient_id = None
                self.active_equip_patient.pop(tag, None)
                if tag in self._pending_repair_on_release:
                    rep_mins = self._pending_repair_on_release.pop(tag)
                    eq.status = "maintenance"
                    self.equipment_failed_tags.add(tag)
                    self._equip_down_since[tag] = now_m
                    pending_repairs.append((tag, rep_mins))
                    self.log_event(
                        "resource_release",
                        department_code=eq.department_code,
                        request_id=journey.request_id,
                        patient_id=journey.patient_id,
                        resource_id=tag,
                        previous_state=prev_s,
                        updated_state="maintenance",
                        reason="deferred_maintenance_after_release",
                    )
                else:
                    eq.status = "available"
                    self.log_event(
                        "resource_release",
                        department_code=eq.department_code,
                        request_id=journey.request_id,
                        patient_id=journey.patient_id,
                        resource_id=tag,
                        previous_state=prev_s,
                        updated_state="available",
                        reason="patient_discharge",
                    )

        journey.status = "discharged"
        journey.censoring_status = "uncensored"
        journey.discharge_minute = round(now_m, 3)
        self.log_event(
            "discharge",
            department_code=journey.department_code,
            request_id=journey.request_id,
            patient_id=journey.patient_id,
            resource_id=journey.assigned_bed,
            previous_state="admitted",
            updated_state="discharged",
            reason="completed_los",
        )
        self.verify_bed_conservation()
        return pending_repairs

    def apply_staff_absence(self, ev: ExogenousStaffEvent) -> None:
        st = self.staff_by_code.get(ev.employee_code)
        if st is None:
            return
        self.advance_time_weighted_areas(self.clock.now_minute)
        prev_s = st.availability_status
        st.is_on_leave_or_absent = True
        st.confirmed_available = False
        st.availability_status = "on_leave"
        self.staff_absent_reasons[ev.employee_code] = ev.reason
        self.log_event(
            "staff_absence",
            department_code=st.department_code,
            resource_id=st.employee_code,
            previous_state=prev_s,
            updated_state="on_leave",
            reason=ev.reason,
        )

    def apply_staff_return(self, ev: ExogenousStaffEvent) -> None:
        st = self.staff_by_code.get(ev.employee_code)
        if st is None:
            return
        self.advance_time_weighted_areas(self.clock.now_minute)
        prev_s = st.availability_status
        st.is_on_leave_or_absent = False
        st.confirmed_available = True
        st.availability_status = "available"
        self.staff_absent_reasons.pop(ev.employee_code, None)
        self.log_event(
            "staff_return",
            department_code=st.department_code,
            resource_id=st.employee_code,
            previous_state=prev_s,
            updated_state="available",
            reason="absence_ended",
        )

    def apply_equipment_failure(self, ev: ExogenousEquipmentEvent) -> bool:
        """Apply exogenous equipment failure; never silently detach active patient support.

        Returns True when maintenance downtime timer starts immediately; False when
        deferred until patient release.
        """
        eq = self.equip_by_tag.get(ev.asset_tag)
        if eq is None:
            return False
        self.advance_time_weighted_areas(self.clock.now_minute)
        self.equipment_failures_count += 1
        prev_s = eq.status

        if eq.supporting_patient_id is not None:
            # Never strip active patient support silently; defer downtime or substitute if configured
            self._pending_repair_on_release[eq.asset_tag] = ev.repair_duration_mins
            self.log_event(
                "equipment_failure",
                department_code=eq.department_code,
                patient_id=eq.supporting_patient_id,
                resource_id=eq.asset_tag,
                previous_state=prev_s,
                updated_state=prev_s,
                reason=f"in_use_incident_{self.equipment_contingency}",
            )
            return False

        eq.status = "maintenance"
        self.equipment_failed_tags.add(eq.asset_tag)
        self._equip_down_since[eq.asset_tag] = self.clock.now_minute
        self.log_event(
            "equipment_failure",
            department_code=eq.department_code,
            resource_id=eq.asset_tag,
            previous_state=prev_s,
            updated_state="maintenance",
            reason=ev.reason,
        )
        return True

    def apply_equipment_repair(self, asset_tag: str, repair_duration_mins: float) -> None:
        eq = self.equip_by_tag.get(asset_tag)
        if eq is None:
            return
        self.advance_time_weighted_areas(self.clock.now_minute)
        prev_s = eq.status
        start_down = self._equip_down_since.pop(asset_tag, self.clock.now_minute)
        self.equipment_total_downtime_mins += max(0.0, self.clock.now_minute - start_down)
        self.equipment_failed_tags.discard(asset_tag)
        eq.status = "available"
        self.log_event(
            "equipment_repair",
            department_code=eq.department_code,
            resource_id=asset_tag,
            previous_state=prev_s,
            updated_state="available",
            reason=f"repaired_after_{repair_duration_mins:.1f}m",
        )

    def consume_inventory_hourly(self, admissions_last_hour: int) -> None:
        """Consume centralized SKUs preserving native units and stock conservation."""
        occupied_total = sum(1 for b in self.beds_by_num.values() if b.status in ("occupied", "reserved"))
        for sku, state in self.inventory_by_sku.items():
            rule = self.inventory_rules.get(sku)
            if rule is None:
                continue
            expected_need = (
                (rule.per_occupied_bed_per_day / 24.0) * occupied_total
                + rule.per_admission_rate * admissions_last_hour
            ) * self.inventory_consumption_multiplier
            demand_qty = int(round(expected_need))
            if demand_qty <= 0:
                continue

            prev_qty = state.current_stock
            fulfilled = min(prev_qty, demand_qty)
            uncovered = max(0, demand_qty - prev_qty)
            state.current_stock = prev_qty - fulfilled
            state.fulfilled_consumption += fulfilled
            state.uncovered_consumption += uncovered
            if uncovered > 0:
                state.stockout_events += 1
            if prev_qty > state.reorder_threshold >= state.current_stock or (
                state.current_stock <= state.reorder_threshold and state.reorder_alerts_triggered == 0
            ):
                state.reorder_alerts_triggered += 1

            self.log_event(
                "inventory_consumption",
                resource_id=sku,
                previous_state=f"{prev_qty} {state.unit}",
                updated_state=f"{state.current_stock} {state.unit}",
                reason=f"fulfilled={fulfilled},uncovered={uncovered}",
            )

    def apply_inventory_replenishment(self, ev: ExogenousInventoryEvent) -> None:
        state = self.inventory_by_sku.get(ev.sku)
        if state is None:
            return
        if ev.unit != state.unit:
            raise ValueError(f"Unit mismatch on replenishment for {ev.sku}: expected {state.unit}, got {ev.unit}.")
        prev_qty = state.current_stock
        state.current_stock += int(ev.quantity)
        state.replenished_quantity += int(ev.quantity)
        self.log_event(
            "inventory_replenishment",
            resource_id=ev.sku,
            previous_state=f"{prev_qty} {state.unit}",
            updated_state=f"{state.current_stock} {state.unit}",
            reason=ev.reason,
        )

    def export_hospital_state(self) -> HospitalState:
        """Return immutable final/current HospitalState summary."""
        beds = list(self.beds_by_num.values())
        staff = list(self.staff_by_code.values())
        eq = list(self.equip_by_tag.values())
        active_adm = sum(1 for j in self.all_journeys.values() if j.status == "admitted")
        return HospitalState(
            timestamp=self.clock.now_utc,
            departments=[d.model_copy(deep=True) for d in self.departments],
            total_beds=len(beds),
            available_beds=sum(1 for b in beds if b.status == "available"),
            occupied_beds=sum(1 for b in beds if b.status == "occupied"),
            reserved_beds=sum(1 for b in beds if b.status == "reserved"),
            maintenance_beds=sum(1 for b in beds if b.status == "maintenance"),
            total_staff=len(staff),
            confirmed_available_staff=sum(1 for s in staff if s.confirmed_available and not s.is_on_leave_or_absent),
            total_equipment=len(eq),
            available_equipment=sum(1 for e in eq if e.status == "available"),
            inventory_by_sku={k: v.model_copy(deep=True) for k, v in self.inventory_by_sku.items()},
            waiting_queue_count=len(self.waiting_queue),
            active_admitted_count=active_adm,
            snapshot=self.build_current_snapshot(),
        )
