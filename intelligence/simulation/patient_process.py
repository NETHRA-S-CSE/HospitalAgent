"""SimPy discrete-event patient journey processes & centralized release handlers."""

from __future__ import annotations

from typing import Callable

from intelligence.simulation.hospital_environment import SimulationClock
from intelligence.simulation.resource_manager import HospitalResourceManager
from intelligence.simulation.schemas import (
    ExogenousEquipmentEvent,
    ExogenousInventoryEvent,
    ExogenousPatientArrival,
    ExogenousStaffEvent,
    ExogenousSurgeWindow,
    PatientJourney,
)


def patient_hold_and_discharge_process(
    clock: SimulationClock,
    rm: HospitalResourceManager,
    journey: PatientJourney,
    on_resource_released: Callable[[], None],
):
    """Hold allocated bed/bundle for planned LoS, then release & reschedule waiting patients."""
    yield clock.env.timeout(float(journey.planned_los_mins))
    pending_repairs = rm.release_patient_resources(journey)
    for asset_tag, rep_mins in pending_repairs:
        clock.env.process(
            deferred_equipment_repair_process(clock, rm, asset_tag, rep_mins, on_resource_released)
        )
    on_resource_released()


def deferred_equipment_repair_process(
    clock: SimulationClock,
    rm: HospitalResourceManager,
    asset_tag: str,
    repair_mins: float,
    on_resource_released: Callable[[], None],
):
    yield clock.env.timeout(float(repair_mins))
    rm.apply_equipment_repair(asset_tag, repair_mins)
    on_resource_released()


def arrival_generator_process(
    clock: SimulationClock,
    rm: HospitalResourceManager,
    arrivals: list[ExogenousPatientArrival],
    on_arrival_entered: Callable[[], None],
):
    """Feed pre-sampled patient arrivals into waiting queues at exact virtual timestamps."""
    for arr in arrivals:
        if arr.arrival_minute > clock.now_minute:
            yield clock.env.timeout(float(arr.arrival_minute - clock.now_minute))
        rm.advance_time_weighted_areas(clock.now_minute)
        journey = PatientJourney(
            patient_id=arr.patient_id,
            request_id=arr.request_id,
            department_code=arr.department_code,
            priority_level=arr.priority_level,
            is_emergency=arr.is_emergency,
            is_emergency_bundle=arr.is_emergency_bundle,
            requires_bed=arr.requires_bed,
            requires_critical_bed=arr.requires_critical_bed,
            required_staff_slots=sum(arr.required_staff_roles.values()),
            arrival_minute=float(arr.arrival_minute),
            planned_los_mins=arr.planned_los_mins,
            waiting_time_mins=0.0,
            status="waiting",
            censoring_status="right_censored_waiting",
        )
        rm.waiting_queue[arr.request_id] = journey
        rm.all_journeys[arr.request_id] = journey
        rm.log_event(
            "patient_arrival",
            department_code=arr.department_code,
            request_id=arr.request_id,
            patient_id=arr.patient_id,
            previous_state="",
            updated_state="arrived",
            reason=f"priority={arr.priority_level},emg_bundle={arr.is_emergency_bundle}",
        )
        rm.log_event(
            "queue_entry",
            department_code=arr.department_code,
            request_id=arr.request_id,
            patient_id=arr.patient_id,
            previous_state="arrived",
            updated_state="waiting",
            reason=arr.source_tag,
        )
        on_arrival_entered()


def staff_event_process(
    clock: SimulationClock,
    rm: HospitalResourceManager,
    ev: ExogenousStaffEvent,
    on_state_changed: Callable[[], None],
):
    if ev.start_minute > clock.now_minute:
        yield clock.env.timeout(float(ev.start_minute - clock.now_minute))
    rm.apply_staff_absence(ev)
    dur = max(0.0, ev.end_minute - ev.start_minute)
    if dur > 0.0 and clock.now_minute + dur <= clock.duration_minutes + 1e-6:
        yield clock.env.timeout(float(dur))
        rm.apply_staff_return(ev)
        on_state_changed()


def equipment_event_process(
    clock: SimulationClock,
    rm: HospitalResourceManager,
    ev: ExogenousEquipmentEvent,
    on_state_changed: Callable[[], None],
):
    if ev.failure_minute > clock.now_minute:
        yield clock.env.timeout(float(ev.failure_minute - clock.now_minute))
    started_immediately = rm.apply_equipment_failure(ev)
    if started_immediately and ev.repair_duration_mins > 0.0:
        yield clock.env.timeout(float(ev.repair_duration_mins))
        rm.apply_equipment_repair(ev.asset_tag, ev.repair_duration_mins)
        on_state_changed()


def inventory_replenishment_process(
    clock: SimulationClock,
    rm: HospitalResourceManager,
    ev: ExogenousInventoryEvent,
):
    if ev.arrival_minute > clock.now_minute:
        yield clock.env.timeout(float(ev.arrival_minute - clock.now_minute))
    rm.apply_inventory_replenishment(ev)


def surge_window_process(
    clock: SimulationClock,
    rm: HospitalResourceManager,
    sw: ExogenousSurgeWindow,
):
    if sw.start_minute > clock.now_minute:
        yield clock.env.timeout(float(sw.start_minute - clock.now_minute))
    rm.active_surges.add(sw.window_id)
    rm.log_event(
        "emergency_surge_start",
        department_code=",".join(sw.departments),
        resource_id=sw.window_id,
        previous_state="normal",
        updated_state=sw.surge_level,
        reason=f"multiplier={sw.arrival_multiplier}",
    )
    dur = max(0.0, sw.end_minute - sw.start_minute)
    if dur > 0.0:
        yield clock.env.timeout(float(dur))
        rm.active_surges.discard(sw.window_id)
        rm.log_event(
            "emergency_surge_end",
            department_code=",".join(sw.departments),
            resource_id=sw.window_id,
            previous_state=sw.surge_level,
            updated_state="normal",
            reason="surge_window_completed",
        )


def hourly_monitoring_process(
    clock: SimulationClock,
    rm: HospitalResourceManager,
    sample_interval_mins: float = 60.0,
    on_hour_sample: Callable[[float], None] | None = None,
):
    """Consume hourly centralized inventory & record time-series telemetry points."""
    last_adm_count = 0
    while clock.now_minute + sample_interval_mins <= clock.duration_minutes + 1e-6:
        yield clock.env.timeout(float(sample_interval_mins))
        cur_adm = sum(1 for j in rm.all_journeys.values() if j.admitted_minute is not None)
        delta_adm = max(0, cur_adm - last_adm_count)
        last_adm_count = cur_adm
        rm.consume_inventory_hourly(delta_adm)
        if on_hour_sample is not None:
            on_hour_sample(clock.now_minute)
