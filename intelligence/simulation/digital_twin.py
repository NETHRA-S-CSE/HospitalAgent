"""SimPy Digital Twin execution engine and public what-if interfaces (STEP 11)."""

from __future__ import annotations

from collections import defaultdict, deque
import csv
from datetime import datetime
import json
from pathlib import Path
import time
from typing import Any

import pandas as pd

from intelligence.optimization.schemas import ForecastPlanningContext, OperationalResourceSnapshot, OptimizationPolicyConfig
from intelligence.optimization.solver_utils import SolverConfig, to_json_safe
from intelligence.simulation.allocation_policies import (
    build_pending_requests,
    run_allocation_strategy,
)
from intelligence.simulation.event_generator import generate_exogenous_trace
from intelligence.simulation.hospital_environment import (
    SimulationClock,
    build_initial_hospital_state,
    compute_object_sha256,
    load_raw_simulation_tables,
    state_from_caller_snapshot,
)
from intelligence.simulation.metrics_collector import SimulationMetricsCollector
from intelligence.simulation.patient_process import (
    arrival_generator_process,
    equipment_event_process,
    hourly_monitoring_process,
    inventory_replenishment_process,
    patient_hold_and_discharge_process,
    staff_event_process,
    surge_window_process,
)
from intelligence.simulation.resource_manager import (
    HospitalResourceManager,
    build_simulation_policy,
)
from intelligence.simulation.schemas import (
    ExogenousEventTrace,
    HospitalState,
    PatientJourney,
    ScenarioConfig,
    SimulationConfig,
    SimulationResult,
)

DEFAULT_MAX_ALLOCATION_BATCH = 25
_PRIORITY_RANK: dict[str, int] = {
    "critical": 0,
    "urgent": 1,
    "standard": 2,
    "scheduled": 3,
}


def _journey_priority_key(journey: PatientJourney) -> tuple[int, int, float, str]:
    emerg_rank = 0 if (journey.is_emergency or journey.is_emergency_bundle) else 1
    prio_rank = _PRIORITY_RANK.get(journey.priority_level, 2)
    return (emerg_rank, prio_rank, float(journey.arrival_minute), journey.request_id)


def select_department_fair_batch(
    waiting_journeys: list[PatientJourney] | Any,
    *,
    batch_limit: int = DEFAULT_MAX_ALLOCATION_BATCH,
) -> list[PatientJourney]:
    """Select an allocation batch fairly across departments without FIFO starvation.

    Within each department, waiting requests are ordered by emergency flag, clinical
    priority, earliest arrival minute, and deterministic request_id. Across departments,
    departments with pending requests rotate round-robin (starting with the highest
    priority / earliest-waiting department) so blocked queues in one department cannot
    starve available capacity in other departments. Zero requests are dropped or
    duplicated; unselected requests remain in the waiting queue for subsequent sweeps.
    """
    if batch_limit < 1:
        raise ValueError(f"batch_limit must be >= 1, got {batch_limit}")
    items = list(waiting_journeys)
    if not items:
        return []
    if len(items) <= batch_limit:
        return sorted(items, key=_journey_priority_key)

    by_dept: dict[str, deque[PatientJourney]] = defaultdict(deque)
    grouped: dict[str, list[PatientJourney]] = defaultdict(list)
    for j in items:
        grouped[j.department_code].append(j)
    for dept, dept_items in grouped.items():
        dept_items.sort(key=_journey_priority_key)
        by_dept[dept] = deque(dept_items)

    dept_order = sorted(
        by_dept.keys(),
        key=lambda d: (*_journey_priority_key(by_dept[d][0])[:3], d),
    )

    batch: list[PatientJourney] = []
    seen_ids: set[str] = set()
    active_depts = [d for d in dept_order if by_dept[d]]
    while len(batch) < batch_limit and active_depts:
        next_active: list[str] = []
        for dept in active_depts:
            if len(batch) >= batch_limit:
                break
            q = by_dept[dept]
            if q:
                candidate = q.popleft()
                if candidate.request_id not in seen_ids:
                    seen_ids.add(candidate.request_id)
                    batch.append(candidate)
            if q:
                next_active.append(dept)
        active_depts = next_active
    return batch


def _export_event_log(result: SimulationResult, csv_path: Path | None = None, json_path: Path | None = None) -> None:
    if csv_path is not None:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "event_id",
            "virtual_minute",
            "virtual_timestamp",
            "event_type",
            "department_code",
            "request_id",
            "patient_id",
            "resource_id",
            "previous_state",
            "updated_state",
            "allocation_strategy",
            "solver_status",
            "reason",
        ]
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for ev in result.event_log:
                row = to_json_safe(ev.model_dump())
                writer.writerow(row)
    if json_path is not None:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(
            json.dumps(to_json_safe(result.event_log), indent=2),
            encoding="utf-8",
        )


def _shift_window_scheduler(clock: SimulationClock, rm: HospitalResourceManager, on_state_changed):
    """Emit shift start/end discrete events every 8 hours (07:00, 15:00, 23:00 UTC)."""
    shift_by_hour = {7: "day", 15: "evening", 23: "night"}
    cur = 0.0
    while cur <= clock.duration_minutes:
        dt = clock.to_utc(cur)
        if dt.hour in shift_by_hour and dt.minute == 0:
            active_shift = shift_by_hour[dt.hour]
            for st in rm.staff_by_code.values():
                if st.is_on_leave_or_absent:
                    continue
                if st.home_shift == active_shift:
                    prev = st.availability_status
                    st.availability_status = "on_duty"
                    st.confirmed_available = True
                    rm.log_event(
                        "staff_shift_start",
                        department_code=st.department_code,
                        resource_id=st.employee_code,
                        previous_state=prev,
                        updated_state="on_duty",
                        reason=f"shift={active_shift}",
                    )
                else:
                    prev = st.availability_status
                    if prev == "on_duty":
                        st.availability_status = "available"
                        rm.log_event(
                            "staff_shift_end",
                            department_code=st.department_code,
                            resource_id=st.employee_code,
                            previous_state=prev,
                            updated_state="available",
                            reason=f"shift_handover_to={active_shift}",
                        )
            on_state_changed()
        # Step to next top-of-hour or shift transition (60 mins)
        next_step = 60.0 - dt.minute if dt.minute > 0 else 60.0
        if cur + next_step > clock.duration_minutes:
            break
        yield clock.env.timeout(next_step)
        cur = clock.now_minute


def run_hospital_simulation(
    sim_config: SimulationConfig,
    scenario: ScenarioConfig,
    *,
    initial_state: HospitalState | None = None,
    initial_snapshot: OperationalResourceSnapshot | None = None,
    exogenous_trace: ExogenousEventTrace | None = None,
    policy: OptimizationPolicyConfig | None = None,
    forecast_context: ForecastPlanningContext | None = None,
    raw_dir: Path | None = None,
    tables: dict[str, pd.DataFrame] | None = None,
    dataset_fingerprint: str | None = None,
    use_raw_prior_hours: bool = False,
    event_log_csv_path: Path | None = None,
    event_log_json_path: Path | None = None,
) -> SimulationResult:
    """Execute one complete SimPy hospital digital twin simulation and return structured results."""
    wall_t0 = time.perf_counter()

    # 1. Authoritative initial state (either caller-supplied or cleanly built from raw CSVs)
    if initial_state is not None:
        base_state = initial_state.model_copy(deep=True)
        init_meta = {
            "input_dataset_fingerprint": dataset_fingerprint or "caller_initial_state",
            "initial_snapshot_fingerprint": compute_object_sha256(base_state.snapshot),
            "raw_staff_historical_worked_weeks_gt_48h": 0,
        }
        adm_df = tables["patient_admissions"] if tables else None
    elif initial_snapshot is not None:
        base_state, init_meta = state_from_caller_snapshot(initial_snapshot)
        adm_df = tables["patient_admissions"] if tables else None
    else:
        if tables is None:
            tables, dataset_fingerprint = load_raw_simulation_tables(raw_dir)
        base_state, init_meta = build_initial_hospital_state(
            tables=tables,
            dataset_fingerprint=dataset_fingerprint,
            start_timestamp=sim_config.start_timestamp,
            use_raw_prior_hours=use_raw_prior_hours,
            target_bed_occupancy_pct=scenario.target_initial_bed_occupancy_pct or None,
            inventory_initial_ratio=scenario.inventory_initial_ratio,
            additional_beds=scenario.additional_synthetic_beds or None,
            additional_staff=scenario.additional_synthetic_staff or None,
            additional_equipment=scenario.additional_synthetic_equipment or None,
        )
        adm_df = tables["patient_admissions"]

    assert base_state.snapshot is not None
    sim_start = base_state.timestamp
    duration_hours = float(sim_config.duration_hours)
    scenario_effective = scenario.model_copy(update={"duration_hours": duration_hours})

    # 2. Seed-locked exogenous event trace (shared identically across strategies when supplied)
    if exogenous_trace is not None:
        trace = exogenous_trace.model_copy(deep=True)
    else:
        trace = generate_exogenous_trace(
            scenario_effective,
            base_state.snapshot,
            base_state.inventory_by_sku,
            start_timestamp=sim_start,
            random_seed=sim_config.random_seed,
            admissions_df=adm_df,
            max_historical_patients=sim_config.max_historical_replay_patients,
        )

    eff_policy = policy or build_simulation_policy(
        overrides=scenario_effective.policy_overrides,
        seed=sim_config.random_seed,
    )
    solver_cfg = SolverConfig(
        time_limit_seconds=eff_policy.solver_time_limit_seconds,
        num_search_workers=eff_policy.solver_num_workers,
        random_seed=sim_config.random_seed,
    )

    # 3. Construct isolated SimPy clock, resource manager, and telemetry collector
    clock = SimulationClock(start_timestamp=sim_start, duration_hours=duration_hours)
    rm = HospitalResourceManager(
        base_state,
        clock,
        eff_policy,
        allocation_strategy=sim_config.allocation_strategy,
        enable_event_logging=sim_config.enable_event_logging,
        max_logged_events=sim_config.max_logged_events,
        equipment_contingency=scenario_effective.equipment_failure_contingency,
        inventory_consumption_multiplier=scenario_effective.inventory_consumption_multiplier,
    )
    collector = SimulationMetricsCollector(rm)
    arrival_by_req = {a.request_id: a for a in trace.arrivals}

    # Causal forecast refresh state (only initialized when allocation_strategy == "forecast_assisted")
    last_forecast_refresh_min = -1e9
    cached_forecast_ctx = forecast_context

    # Debounced deterministic micro-step allocation sweep so simultaneous releases precede allocation
    sweep_pending = False
    need_sweep_after_change = False

    def _run_allocation_sweep() -> None:
        nonlocal last_forecast_refresh_min, cached_forecast_ctx
        collector.observe_queues()
        if not rm.waiting_queue:
            return

        now_m = clock.now_minute
        now_utc = clock.now_utc

        # Optional periodic forecast context (causal only; uses data <= now_utc, never future trace!)
        if (
            sim_config.allocation_strategy == "forecast_assisted"
            and forecast_context is None
            and (now_m - last_forecast_refresh_min) >= sim_config.forecast_refresh_interval_mins
        ):
            # Lightweight causal queue-pressure indicator based solely on current virtual occupancy
            reserve_map = {}
            for d in rm.departments:
                d_beds = [b for b in rm.beds_by_num.values() if b.department_code == d.code]
                avail_d = sum(1 for b in d_beds if b.status == "available")
                if d.code == "ICU" and avail_d >= 2:
                    reserve_map["ICU"] = 1
            cached_forecast_ctx = ForecastPlanningContext(
                additional_bed_reserve_by_dept=reserve_map,
                planning_notes=[f"Causal virtual occupancy planning snapshot at {now_utc.isoformat()}"],
            )
            last_forecast_refresh_min = now_m

        sweep_t0 = time.perf_counter_ns()
        waiting_list = list(rm.waiting_queue.values())
        batch = select_department_fair_batch(
            waiting_list,
            batch_limit=DEFAULT_MAX_ALLOCATION_BATCH,
        )
        bed_reqs, emg_reqs = build_pending_requests(
            batch, arrival_by_req, now_utc=now_utc, now_minute=now_m
        )
        sweep_t1 = time.perf_counter_ns()
        snap = rm.build_current_snapshot()
        sweep_t2 = time.perf_counter_ns()

        for j in batch:
            j.allocation_attempts += 1

        rm.log_event(
            "allocation_attempt",
            previous_state=f"queue={len(waiting_list)}",
            updated_state=f"batch={len(batch)}",
            reason=f"strategy={sim_config.allocation_strategy}",
        )

        res = run_allocation_strategy(
            sim_config.allocation_strategy,
            snap,
            policy=eff_policy,
            bed_requests=bed_reqs,
            emergency_requests=emg_reqs,
            now_utc=now_utc,
            forecast_context=cached_forecast_ctx,
            solver_config=solver_cfg,
        )
        sweep_t3 = time.perf_counter_ns()

        admitted_ids = rm.validate_and_commit_proposals(
            res,
            snap,
            bed_requests=bed_reqs,
            emergency_requests=emg_reqs,
        )
        sweep_t4 = time.perf_counter_ns()

        candidate_prep_ms = (sweep_t1 - sweep_t0) / 1_000_000.0
        snapshot_prep_ms = (sweep_t2 - sweep_t1) / 1_000_000.0
        decision_engine_ms = (sweep_t3 - sweep_t2) / 1_000_000.0
        commit_ms = (sweep_t4 - sweep_t3) / 1_000_000.0
        total_e2e_ms = (sweep_t4 - sweep_t0) / 1_000_000.0
        inner_breakdown = (res.domain_details or {}).get("latency_breakdown_ms", {})
        raw_solver_only = inner_breakdown.get("solver_only_ms", res.execution_time_ms)
        solver_only_ms = (
            float(raw_solver_only)
            if isinstance(raw_solver_only, (int, float)) and not isinstance(raw_solver_only, bool)
            else float(res.execution_time_ms)
        )
        sweep_breakdown = {
            "candidate_prep_ms": round(candidate_prep_ms, 3),
            "snapshot_prep_ms": round(snapshot_prep_ms, 3),
            "decision_engine_ms": round(decision_engine_ms, 3),
            "solver_only_ms": round(solver_only_ms, 3),
            "commit_ms": round(commit_ms, 3),
            "total_e2e_decision_ms": round(total_e2e_ms, 3),
        }
        for bk_k, bk_v in inner_breakdown.items():
            if isinstance(bk_v, (int, float)) and not isinstance(bk_v, bool):
                sweep_breakdown.setdefault(f"inner_{bk_k}", float(bk_v))

        collector.record_allocation_cycle(
            res.solver_status,
            res.fulfillment_status,
            total_e2e_ms,
            solver_only_ms=solver_only_ms,
            breakdown_ms=sweep_breakdown,
        )
        for req_id in admitted_ids:
            journey = rm.all_journeys[req_id]
            clock.env.process(
                patient_hold_and_discharge_process(clock, rm, journey, schedule_allocation_sweep)
            )
        collector.observe_queues()

    def _microstep_sweep():
        nonlocal sweep_pending
        yield clock.env.timeout(0.0)
        sweep_pending = False
        _run_allocation_sweep()

    def schedule_allocation_sweep() -> None:
        nonlocal sweep_pending, need_sweep_after_change
        if sim_config.allocation_batch_mins > 0.0:
            need_sweep_after_change = True
            return
        if not sweep_pending:
            sweep_pending = True
            clock.env.process(_microstep_sweep())

    def _periodic_batch_process():
        nonlocal need_sweep_after_change
        step = float(sim_config.allocation_batch_mins)
        while clock.now_minute <= clock.duration_minutes + 1e-6:
            if need_sweep_after_change and rm.waiting_queue:
                need_sweep_after_change = False
                _run_allocation_sweep()
            if clock.now_minute + step > clock.duration_minutes:
                break
            yield clock.env.timeout(step)

    # 4. Register discrete processes in deterministic priority order:
    #    (a) exogenous state updates (staff absences, equipment failures, replenishments, surges, shifts)
    for ev in trace.staff_events:
        clock.env.process(staff_event_process(clock, rm, ev, schedule_allocation_sweep))
    for ev in trace.equipment_events:
        clock.env.process(equipment_event_process(clock, rm, ev, schedule_allocation_sweep))
    for ev in trace.inventory_events:
        clock.env.process(inventory_replenishment_process(clock, rm, ev))
    for sw in trace.surge_windows:
        clock.env.process(surge_window_process(clock, rm, sw))
    clock.env.process(_shift_window_scheduler(clock, rm, schedule_allocation_sweep))

    #    (b) patient arrivals & periodic monitoring / optional batch allocator
    clock.env.process(arrival_generator_process(clock, rm, trace.arrivals, schedule_allocation_sweep))
    clock.env.process(hourly_monitoring_process(clock, rm, 60.0, collector.record_hourly_sample))
    if sim_config.allocation_batch_mins > 0.0:
        clock.env.process(_periodic_batch_process())

    # 5. Advance virtual clock until duration_minutes
    clock.env.run(until=clock.duration_minutes)

    metrics, dept_metrics, resource_metrics, unresolved = collector.finalize_metrics(clock.duration_minutes)
    final_state = rm.export_hospital_state()
    wall_ms = round((time.perf_counter() - wall_t0) * 1000.0, 3)

    assumptions = [
        "100% synthetic discrete-event SimPy hospital digital twin (virtual minute clock).",
        f"Exogenous trace seed={sim_config.random_seed}; initial snapshot anchored at {sim_start.isoformat()}.",
        f"Provisional policy '{eff_policy.policy_version}' ({eff_policy.policy_source}) enforces 48h synthetic weekly cap and physical capacities.",
        "Planned patient length-of-stay is never revealed to allocation strategies unless explicitly flagged.",
    ]
    limitations = [
        "Not clinically validated (is_clinically_validated=False); synthetic benchmark only.",
        "Trained forecasting models share historical synthetic generator period unless caller supplies unseen prospective window.",
        f"Raw staff_shift_history.csv contains {init_meta.get('raw_staff_historical_worked_weeks_gt_48h', 0)} staff-week records >48h; blocked from additional assignments under strict policy.",
        "Inventory dataset contains 0 observed stockouts; stockout scenarios represent synthetic stress tests only.",
    ]

    result = SimulationResult(
        scenario_name=scenario_effective.scenario_name,
        allocation_strategy=sim_config.allocation_strategy,
        simulation_duration_hours=duration_hours,
        random_seed=sim_config.random_seed,
        simulation_start_timestamp=sim_start,
        simulation_end_timestamp=clock.to_utc(clock.duration_minutes),
        input_dataset_fingerprint=init_meta["input_dataset_fingerprint"],
        initial_snapshot_fingerprint=init_meta["initial_snapshot_fingerprint"],
        exogenous_trace_fingerprint=trace.trace_fingerprint,
        policy_version=eff_policy.policy_version,
        policy_source=eff_policy.policy_source,
        metrics=metrics,
        department_metrics=dept_metrics,
        resource_metrics=resource_metrics,
        event_summary=dict(rm.event_summary),
        event_log=rm.event_log,
        unresolved_requests=unresolved,
        completed_and_active_journeys_count=len(rm.all_journeys) - len(unresolved),
        final_resource_state=final_state,
        constraint_violations=rm.proposed_constraint_violations,
        execution_time_ms=wall_ms,
        assumptions=assumptions,
        limitations=limitations,
    )

    if event_log_csv_path or event_log_json_path:
        _export_event_log(result, csv_path=event_log_csv_path, json_path=event_log_json_path)

    return result
