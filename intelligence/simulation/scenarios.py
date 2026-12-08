"""Reusable scenario execution, strategy comparison, and what-if analysis interfaces."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from intelligence.optimization.schemas import ForecastPlanningContext, OperationalResourceSnapshot, OptimizationPolicyConfig
from intelligence.simulation.digital_twin import run_hospital_simulation
from intelligence.simulation.event_generator import generate_exogenous_trace
from intelligence.simulation.hospital_environment import (
    build_initial_hospital_state,
    load_raw_simulation_tables,
    state_from_caller_snapshot,
)
from intelligence.simulation.scenario_config import get_scenario_config
from intelligence.simulation.schemas import (
    AllocationStrategyName,
    HospitalState,
    ScenarioComparisonResult,
    ScenarioConfig,
    SimulationConfig,
    SimulationResult,
)


def run_scenario(
    scenario_name: str | ScenarioConfig,
    *,
    duration_hours: float = 24.0,
    random_seed: int = 42,
    allocation_strategy: AllocationStrategyName = "optimized",
    start_timestamp: datetime | None = None,
    initial_state: HospitalState | None = None,
    initial_snapshot: OperationalResourceSnapshot | None = None,
    policy: OptimizationPolicyConfig | None = None,
    forecast_context: ForecastPlanningContext | None = None,
    raw_dir: Path | None = None,
    tables: dict[str, pd.DataFrame] | None = None,
    dataset_fingerprint: str | None = None,
    allocation_batch_mins: float = 0.0,
    enable_event_logging: bool = True,
) -> SimulationResult:
    """Run one named or custom scenario cleanly through the SimPy digital twin."""
    scen_cfg = (
        get_scenario_config(scenario_name, duration_hours=duration_hours)
        if isinstance(scenario_name, str)
        else scenario_name.model_copy(update={"duration_hours": float(duration_hours)})
    )
    sim_cfg = SimulationConfig(
        scenario_name=scen_cfg.scenario_name,
        duration_hours=duration_hours,
        random_seed=random_seed,
        start_timestamp=start_timestamp,
        allocation_strategy=allocation_strategy,
        allocation_batch_mins=allocation_batch_mins,
        enable_event_logging=enable_event_logging,
    )
    return run_hospital_simulation(
        sim_cfg,
        scen_cfg,
        initial_state=initial_state,
        initial_snapshot=initial_snapshot,
        policy=policy,
        forecast_context=forecast_context,
        raw_dir=raw_dir,
        tables=tables,
        dataset_fingerprint=dataset_fingerprint,
    )


def compare_allocation_strategies(
    scenario_name: str | ScenarioConfig,
    *,
    duration_hours: float = 24.0,
    random_seed: int = 42,
    start_timestamp: datetime | None = None,
    initial_snapshot: OperationalResourceSnapshot | None = None,
    policy: OptimizationPolicyConfig | None = None,
    raw_dir: Path | None = None,
    tables: dict[str, pd.DataFrame] | None = None,
    dataset_fingerprint: str | None = None,
    include_forecast_assisted: bool = False,
    verify_reproducibility: bool = False,
    allocation_batch_mins: float = 0.0,
) -> ScenarioComparisonResult:
    """Run Strategy A (rule_based) vs Strategy B (optimized) on identical snapshot & exogenous trace."""
    scen_cfg = (
        get_scenario_config(scenario_name, duration_hours=duration_hours)
        if isinstance(scenario_name, str)
        else scenario_name.model_copy(update={"duration_hours": float(duration_hours)})
    )

    if initial_snapshot is not None:
        base_state, init_meta = state_from_caller_snapshot(initial_snapshot)
        adm_df = tables["patient_admissions"] if tables else None
    else:
        if tables is None:
            tables, dataset_fingerprint = load_raw_simulation_tables(raw_dir)
        base_state, init_meta = build_initial_hospital_state(
            tables=tables,
            dataset_fingerprint=dataset_fingerprint,
            start_timestamp=start_timestamp,
            target_bed_occupancy_pct=scen_cfg.target_initial_bed_occupancy_pct or None,
            inventory_initial_ratio=scen_cfg.inventory_initial_ratio,
            additional_beds=scen_cfg.additional_synthetic_beds or None,
            additional_staff=scen_cfg.additional_synthetic_staff or None,
            additional_equipment=scen_cfg.additional_synthetic_equipment or None,
        )
        adm_df = tables["patient_admissions"]

    assert base_state.snapshot is not None
    shared_trace = generate_exogenous_trace(
        scen_cfg,
        base_state.snapshot,
        base_state.inventory_by_sku,
        start_timestamp=base_state.timestamp,
        random_seed=random_seed,
        admissions_df=adm_df,
    )

    cfg_rule = SimulationConfig(
        scenario_name=scen_cfg.scenario_name,
        duration_hours=duration_hours,
        random_seed=random_seed,
        start_timestamp=base_state.timestamp,
        allocation_strategy="rule_based",
        allocation_batch_mins=allocation_batch_mins,
    )
    cfg_opt = cfg_rule.model_copy(update={"allocation_strategy": "optimized"})

    res_rule = run_hospital_simulation(
        cfg_rule,
        scen_cfg,
        initial_state=base_state.model_copy(deep=True),
        exogenous_trace=shared_trace.model_copy(deep=True),
        policy=policy,
        dataset_fingerprint=init_meta["input_dataset_fingerprint"],
    )
    res_opt = run_hospital_simulation(
        cfg_opt,
        scen_cfg,
        initial_state=base_state.model_copy(deep=True),
        exogenous_trace=shared_trace.model_copy(deep=True),
        policy=policy,
        dataset_fingerprint=init_meta["input_dataset_fingerprint"],
    )

    res_fc: SimulationResult | None = None
    if include_forecast_assisted:
        cfg_fc = cfg_rule.model_copy(update={"allocation_strategy": "forecast_assisted"})
        res_fc = run_hospital_simulation(
            cfg_fc,
            scen_cfg,
            initial_state=base_state.model_copy(deep=True),
            exogenous_trace=shared_trace.model_copy(deep=True),
            policy=policy,
            dataset_fingerprint=init_meta["input_dataset_fingerprint"],
        )

    repro_ok = False
    if verify_reproducibility:
        res_opt_2 = run_hospital_simulation(
            cfg_opt,
            scen_cfg,
            initial_state=base_state.model_copy(deep=True),
            exogenous_trace=shared_trace.model_copy(deep=True),
            policy=policy,
            dataset_fingerprint=init_meta["input_dataset_fingerprint"],
        )
        m1 = res_opt.metrics.without_timing()
        m2 = res_opt_2.metrics.without_timing()
        repro_ok = (
            m1 == m2
            and res_opt.event_summary == res_opt_2.event_summary
            and res_opt.unresolved_requests == res_opt_2.unresolved_requests
            and res_opt.exogenous_trace_fingerprint == res_opt_2.exogenous_trace_fingerprint
        )

    m_r = res_rule.metrics
    m_o = res_opt.metrics
    comparison_summary = {
        "admitted_diff_opt_minus_rule": m_o.admitted_patients - m_r.admitted_patients,
        "fulfillment_rate_diff": round(m_o.admission_fulfillment_rate - m_r.admission_fulfillment_rate, 4),
        "mean_admitted_wait_diff_mins": (
            round(m_o.mean_admitted_waiting_time_mins - m_r.mean_admitted_waiting_time_mins, 3)
            if m_o.mean_admitted_waiting_time_mins is not None and m_r.mean_admitted_waiting_time_mins is not None
            else None
        ),
        "avg_queue_length_diff": round(m_o.time_weighted_avg_queue_length - m_r.time_weighted_avg_queue_length, 4),
        "bed_util_diff_pct": round(m_o.time_weighted_bed_utilization_pct - m_r.time_weighted_bed_utilization_pct, 2),
        "transfer_diff": m_o.resource_transfer_count - m_r.resource_transfer_count,
        "latency_diff_ms": round(m_o.mean_allocation_latency_ms - m_r.mean_allocation_latency_ms, 3),
        "constraint_violations_rule": m_r.hard_constraint_violations,
        "constraint_violations_opt": m_o.hard_constraint_violations,
    }

    return ScenarioComparisonResult(
        scenario_name=scen_cfg.scenario_name,
        simulation_duration_hours=duration_hours,
        random_seed=random_seed,
        input_dataset_fingerprint=init_meta["input_dataset_fingerprint"],
        initial_snapshot_fingerprint=init_meta["initial_snapshot_fingerprint"],
        exogenous_trace_fingerprint=shared_trace.trace_fingerprint,
        rule_based_result=res_rule,
        optimized_result=res_opt,
        forecast_assisted_result=res_fc,
        comparison_summary=comparison_summary,
        reproducibility_verified=repro_ok,
    )


def run_what_if_analysis(
    scenario_configs: list[str | ScenarioConfig],
    *,
    duration_hours: float = 24.0,
    random_seed: int = 42,
    raw_dir: Path | None = None,
    allocation_batch_mins: float = 0.0,
) -> dict[str, Any]:
    """Run paired what-if analyses across multiple configurations using one cached dataset load."""
    tables, fp = load_raw_simulation_tables(raw_dir)
    results: dict[str, Any] = {}
    for item in scenario_configs:
        comp = compare_allocation_strategies(
            item,
            duration_hours=duration_hours,
            random_seed=random_seed,
            tables=tables,
            dataset_fingerprint=fp,
            allocation_batch_mins=allocation_batch_mins,
        )
        results[comp.scenario_name] = comp
    return {
        "input_dataset_fingerprint": fp,
        "duration_hours": float(duration_hours),
        "random_seed": int(random_seed),
        "scenarios": results,
    }
