"""Deterministic exogenous event generator & historical replay for STEP 11."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd

from datasets.generate_data import (
    DEPARTMENT_SPECS,
    HOURLY_DEMAND_CURVE,
    QUALIFICATIONS_BY_DEPT_ROLE,
)
from intelligence.optimization.schemas import OperationalResourceSnapshot
from intelligence.simulation.hospital_environment import compute_object_sha256
from intelligence.simulation.schemas import (
    ExogenousEquipmentEvent,
    ExogenousEventTrace,
    ExogenousPatientArrival,
    ExogenousStaffEvent,
    InventorySkuState,
    ScenarioConfig,
)


_PRIORITY_WEIGHTS: dict[str, int] = {
    "critical": 10,
    "urgent": 5,
    "standard": 2,
    "scheduled": 1,
}


def _sample_priority(dept: str, is_emergency: bool, surge_active: bool, rng: np.random.Generator) -> str:
    if is_emergency:
        if dept == "ICU" or surge_active:
            return str(rng.choice(["critical", "urgent"], p=[0.42, 0.58]))
        return str(rng.choice(["critical", "urgent", "standard"], p=[0.22, 0.56, 0.22]))
    return str(rng.choice(["urgent", "standard", "scheduled"], p=[0.18, 0.54, 0.28]))


def _sample_los_minutes(mean_los_hours: float, los_mult: float, rng: np.random.Generator) -> float:
    mean_h = max(1.0, float(mean_los_hours) * float(los_mult))
    shape = 2.2
    sampled_h = float(rng.gamma(shape=shape, scale=mean_h / shape))
    # Bound extreme tails cleanly while keeping positive hospital stays
    bounded_h = min(max(sampled_h, 1.0), mean_h * 4.0)
    return round(bounded_h * 60.0, 2)


def generate_exogenous_trace(
    scenario: ScenarioConfig,
    snapshot: OperationalResourceSnapshot,
    inventory_by_sku: dict[str, InventorySkuState],
    *,
    start_timestamp: datetime,
    random_seed: int = 42,
    admissions_df: pd.DataFrame | None = None,
    max_historical_patients: int | None = None,
) -> ExogenousEventTrace:
    """Pre-generate a seed-locked exogenous event trace shared across allocation strategies.

    Both ``rule_based`` and ``optimized`` runs consume the exact same ``ExogenousEventTrace``
    instance (deep-copied) so allocation behavior cannot perturb random arrival streams,
    lengths of stay, absences, equipment failures, or replenishment timings.
    """
    rng = np.random.default_rng(int(random_seed))
    sim_start = start_timestamp.astimezone(timezone.utc)
    duration_hours = float(scenario.duration_hours)
    duration_mins = duration_hours * 60.0
    total_hours = int(np.ceil(duration_hours))

    arrivals: list[ExogenousPatientArrival] = []
    req_counter = 1

    if scenario.use_historical_replay and admissions_df is not None and not admissions_df.empty:
        arrivals.extend(
            _build_historical_replay_arrivals(
                admissions_df=admissions_df,
                sim_start=sim_start,
                duration_mins=duration_mins,
                emergency_bundle_share=scenario.emergency_bundle_share,
                rng=rng,
                max_patients=max_historical_patients,
            )
        )
    else:
        dept_specs_by_code = {s["code"]: s for s in DEPARTMENT_SPECS}
        active_depts = [d.code for d in snapshot.departments] or list(dept_specs_by_code.keys())

        for hr in range(total_hours):
            hr_start_min = float(hr * 60)
            if hr_start_min >= duration_mins:
                break
            cur_utc = sim_start + timedelta(hours=hr)
            hour_mult = HOURLY_DEMAND_CURVE[cur_utc.hour]
            is_weekend = cur_utc.weekday() >= 5

            for dept_code in active_depts:
                spec = dept_specs_by_code.get(dept_code)
                if spec is None:
                    continue
                dept_mult = scenario.arrival_rate_multipliers.get(dept_code, 1.0)
                if dept_mult <= 0.0:
                    continue

                day_mult = 1.14 if (dept_code == "ER" and is_weekend) else (0.88 if is_weekend else 1.0)
                surge_mult = 1.0
                surge_active = False
                for sw in scenario.surge_windows:
                    if sw.start_minute <= hr_start_min < sw.end_minute:
                        surge_active = True
                        if dept_code in sw.departments:
                            surge_mult = max(surge_mult, sw.arrival_multiplier)
                        else:
                            surge_mult = max(surge_mult, 1.15)

                lam = float(spec["base_hourly_arrival_rate"]) * float(dept_mult) * hour_mult * day_mult * surge_mult
                n_arr = int(rng.poisson(max(0.0, lam)))
                if n_arr <= 0:
                    continue

                offsets = sorted(float(x) for x in rng.uniform(0.0, min(60.0, duration_mins - hr_start_min), size=n_arr))
                for off in offsets:
                    arr_min = round(hr_start_min + off, 2)
                    is_emg = bool(rng.random() < float(spec["emergency_share"]) or (surge_active and dept_code == "ER"))
                    prio = _sample_priority(dept_code, is_emg, surge_active, rng)
                    is_bundle = bool(is_emg and rng.random() < scenario.emergency_bundle_share)
                    requires_crit = bool(dept_code == "ICU" or (is_bundle and prio == "critical"))

                    staff_roles: dict[str, int] = {}
                    quals: list[str] = []
                    eq_types: dict[str, int] = {}
                    if is_bundle:
                        staff_roles = {"doctor": 1, "nurse": 1}
                        raw_q = QUALIFICATIONS_BY_DEPT_ROLE.get((dept_code, "doctor"), "")
                        first_q = raw_q.split("|")[0].strip().lower() if raw_q else ""
                        if first_q:
                            quals = [first_q]
                        if dept_code in ("ER", "ICU"):
                            eq_types = {"patient_monitor": 1}
                            if prio == "critical":
                                eq_types["ventilator"] = 1

                    los_mult = scenario.los_multipliers.get(dept_code, 1.0)
                    los_mins = _sample_los_minutes(float(spec["mean_los_hours"]), los_mult, rng)

                    arrivals.append(
                        ExogenousPatientArrival(
                            request_id=f"REQ-{scenario.scenario_id}-{req_counter:05d}",
                            patient_id=f"PAT-SIM-{req_counter:05d}",
                            department_code=dept_code,
                            arrival_minute=arr_min,
                            priority_level=prio,  # type: ignore[arg-type]
                            external_priority_weight=_PRIORITY_WEIGHTS[prio],
                            is_emergency=is_emg,
                            is_emergency_bundle=is_bundle,
                            requires_bed=True,
                            requires_critical_bed=requires_crit,
                            required_ward_types=[str(spec["ward_type"])],
                            required_staff_roles=staff_roles,  # type: ignore[arg-type]
                            required_qualifications=quals,
                            required_equipment_types=eq_types,
                            allow_partial_bundle=False,
                            allow_cross_dept_resources=(prio == "critical"),
                            planned_los_mins=los_mins,
                            source_tag="synthetic_poisson",
                        )
                    )
                    req_counter += 1

    # Inject explicit scenario arrivals (e.g., Scenario 10 strict infeasible probe)
    for inj in scenario.injected_arrivals:
        if 0.0 <= inj.arrival_minute < duration_mins:
            arrivals.append(inj.model_copy(deep=True))

    arrivals.sort(key=lambda a: (a.arrival_minute, a.request_id))

    # Exogenous staff absences
    staff_events: list[ExogenousStaffEvent] = [e.model_copy(deep=True) for e in scenario.explicit_staff_absences]
    if scenario.staff_absence_probability > 0.0:
        n_blocks = max(1, int(np.ceil(duration_hours / 8.0)))
        ev_idx = 1
        for block in range(n_blocks):
            b_start = float(block * 480)
            b_end = min(duration_mins, b_start + 480.0)
            for member in snapshot.staff:
                if not member.confirmed_available or member.is_on_leave_or_absent:
                    continue
                if rng.random() < scenario.staff_absence_probability:
                    staff_events.append(
                        ExogenousStaffEvent(
                            event_id=f"ABS-{scenario.scenario_id}-{ev_idx:04d}",
                            employee_code=member.employee_code,
                            department_code=member.department_code,
                            start_minute=b_start,
                            end_minute=b_end,
                            event_kind="absence",
                            reason="scenario_staff_absence",
                        )
                    )
                    ev_idx += 1

    # Exogenous equipment failures
    equipment_events: list[ExogenousEquipmentEvent] = [e.model_copy(deep=True) for e in scenario.explicit_equipment_failures]
    if scenario.equipment_failure_probability > 0.0:
        eq_idx = 1
        for eq in snapshot.equipment:
            if eq.status != "available":
                continue
            if eq.equipment_type in ("ventilator", "patient_monitor") and rng.random() < scenario.equipment_failure_probability:
                fail_min = round(float(rng.uniform(30.0, max(60.0, duration_mins * 0.65))), 2)
                rep_mins = round(float(rng.uniform(240.0, 480.0)), 2)
                equipment_events.append(
                    ExogenousEquipmentEvent(
                        event_id=f"EQFAIL-{scenario.scenario_id}-{eq_idx:04d}",
                        asset_tag=eq.asset_tag,
                        equipment_type=eq.equipment_type,
                        department_code=eq.department_code,
                        failure_minute=fail_min,
                        repair_duration_mins=rep_mins,
                        reason="scenario_equipment_failure",
                    )
                )
                eq_idx += 1

    equipment_events.sort(key=lambda e: (e.failure_minute, e.asset_tag))
    inventory_events = sorted(
        [e.model_copy(deep=True) for e in scenario.explicit_replenishments if e.sku in inventory_by_sku],
        key=lambda e: (e.arrival_minute, e.sku),
    )

    trace = ExogenousEventTrace(
        scenario_name=scenario.scenario_name,
        random_seed=int(random_seed),
        start_timestamp=sim_start,
        duration_hours=duration_hours,
        arrivals=arrivals,
        surge_windows=[sw.model_copy(deep=True) for sw in scenario.surge_windows],
        staff_events=staff_events,
        equipment_events=equipment_events,
        inventory_events=inventory_events,
    )
    trace.trace_fingerprint = compute_object_sha256(trace.model_dump(exclude={"trace_fingerprint"}))
    return trace


def _build_historical_replay_arrivals(
    *,
    admissions_df: pd.DataFrame,
    sim_start: datetime,
    duration_mins: float,
    emergency_bundle_share: float,
    rng: np.random.Generator,
    max_patients: int | None,
) -> list[ExogenousPatientArrival]:
    """Replay historical arrivals (including unmet_bed_demand=True) without emergency double-counting."""
    df = admissions_df.copy()
    df["adm_dt"] = pd.to_datetime(df["admission_timestamp"], utc=True)
    end_dt = sim_start + timedelta(minutes=duration_mins)
    window_df = df[(df["adm_dt"] >= pd.Timestamp(sim_start)) & (df["adm_dt"] < pd.Timestamp(end_dt))].sort_values(
        ["adm_dt", "admission_id"]
    )
    if max_patients is not None:
        window_df = window_df.head(int(max_patients))

    ward_by_dept = {s["code"]: s["ward_type"] for s in DEPARTMENT_SPECS}
    mean_los_by_dept = {s["code"]: s["mean_los_hours"] for s in DEPARTMENT_SPECS}

    replayed: list[ExogenousPatientArrival] = []
    for idx, row in enumerate(window_df.itertuples(index=False), start=1):
        arr_min = round((row.adm_dt.to_pydatetime().astimezone(timezone.utc) - sim_start).total_seconds() / 60.0, 2)
        dept = str(row.department_code).strip().upper()
        prio = str(row.priority_level).strip().lower()
        if prio not in _PRIORITY_WEIGHTS:
            prio = "standard"
        is_emg = bool(row.is_emergency)
        los_h = float(row.length_of_stay_hours) if pd.notna(row.length_of_stay_hours) else float(mean_los_by_dept.get(dept, 24.0))
        is_bundle = bool(is_emg and rng.random() < emergency_bundle_share)
        replayed.append(
            ExogenousPatientArrival(
                request_id=f"REP-{row.admission_id}",
                patient_id=str(row.patient_id),
                department_code=dept,
                arrival_minute=max(0.0, arr_min),
                priority_level=prio,  # type: ignore[arg-type]
                external_priority_weight=_PRIORITY_WEIGHTS[prio],
                is_emergency=is_emg,
                is_emergency_bundle=is_bundle,
                requires_bed=True,
                requires_critical_bed=(dept == "ICU" or (is_bundle and prio == "critical")),
                required_ward_types=[str(ward_by_dept.get(dept, "general"))],
                required_staff_roles={"doctor": 1, "nurse": 1} if is_bundle else {},  # type: ignore[arg-type]
                required_equipment_types={"ventilator": 1} if (is_bundle and prio == "critical") else {},
                planned_los_mins=max(60.0, round(los_h * 60.0, 2)),
                source_tag="historical_replay",
            )
        )
    return replayed
