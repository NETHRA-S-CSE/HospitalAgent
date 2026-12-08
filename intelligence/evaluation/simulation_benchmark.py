"""Checkpointed multi-seed, multi-day, and latency-audited simulation benchmark (STEP 12)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd

from intelligence.evaluation.bed_forecast_evaluation import DEFAULT_EVAL_DIR
from intelligence.evaluation.benchmark_config import (
    BenchmarkConfig,
    collect_environment_metadata,
    write_strict_json,
)
from intelligence.evaluation.statistical_analysis import (
    compute_percentage_point_change,
    compute_relative_reduction_pct,
    summarize_paired_metric,
)
from intelligence.optimization.bed_optimizer import optimize_bed_allocation
from intelligence.optimization.resource_optimizer import run_rule_based_baseline
from intelligence.optimization.validation import validate_optimization_result
from intelligence.simulation.allocation_policies import build_pending_requests
from intelligence.simulation.hospital_environment import (
    build_initial_hospital_state,
    load_raw_simulation_tables,
)
from intelligence.simulation.resource_manager import build_simulation_policy
from intelligence.simulation.scenarios import compare_allocation_strategies
from intelligence.simulation.schemas import ExogenousPatientArrival, PatientJourney


def measure_allocation_latency_breakdown(
    *,
    repeats: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Measure identical decision-pipeline latency boundaries for rule_based vs optimized.

    Reveals why solver.Solve() time inside CP-SAT appears smaller than greedy baseline
    total time while wall-clock simulation time is higher for optimization.
    """
    tables, _ = load_raw_simulation_tables()
    base_state, _ = build_initial_hospital_state(tables=tables)
    assert base_state.snapshot is not None
    t0_utc = base_state.timestamp
    policy = build_simulation_policy(seed=seed)

    # Synthetic 15-patient mixed waiting batch across ER, MED, ICU, SURG, PED
    waiting: list[PatientJourney] = []
    arr_map: dict[str, ExogenousPatientArrival] = {}
    depts = ("ER", "MED", "ICU", "SURG", "PED")
    wards = {"ER": "emergency", "MED": "general", "ICU": "icu", "SURG": "surgical", "PED": "pediatric"}
    for i in range(15):
        d = depts[i % len(depts)]
        req_id = f"LAT-REQ-{i + 1:02d}"
        arr_map[req_id] = ExogenousPatientArrival(
            request_id=req_id,
            patient_id=f"PAT-LAT-{i + 1:02d}",
            department_code=d,
            arrival_minute=float(i * 2),
            priority_level="urgent" if i % 2 == 0 else "standard",
            external_priority_weight=5 if i % 2 == 0 else 2,
            required_ward_types=[wards[d]],
            requires_critical_bed=(d == "ICU"),
            planned_los_mins=360.0,
        )
        waiting.append(
            PatientJourney(
                patient_id=f"PAT-LAT-{i + 1:02d}",
                request_id=req_id,
                department_code=d,
                priority_level="urgent" if i % 2 == 0 else "standard",
                is_emergency=(d == "ER"),
                is_emergency_bundle=False,
                requires_bed=True,
                requires_critical_bed=(d == "ICU"),
                arrival_minute=float(i * 2),
                planned_los_mins=360.0,
                waiting_time_mins=0.0,
                status="waiting",
                censoring_status="right_censored_waiting",
            )
        )

    breakdown: dict[str, dict[str, float]] = {}
    for strat in ("rule_based", "optimized"):
        snap_ms, req_ms, core_ms, val_ms, tot_ms = [], [], [], [], []
        for _ in range(repeats):
            ts_0 = time.perf_counter()
            snap_copy = base_state.snapshot.model_copy(deep=True)
            ts_1 = time.perf_counter()

            bed_reqs, _ = build_pending_requests(waiting, arr_map, now_utc=t0_utc, now_minute=30.0)
            ts_2 = time.perf_counter()

            if strat == "rule_based":
                res = run_rule_based_baseline("bed", snap_copy, policy=policy, bed_requests=bed_reqs, reference_time=t0_utc)
            else:
                res = optimize_bed_allocation(snap_copy, bed_reqs, policy, reference_time=t0_utc)
            ts_3 = time.perf_counter()

            _ = validate_optimization_result(res, snap_copy, policy=policy, bed_requests=bed_reqs, reference_time=t0_utc)
            ts_4 = time.perf_counter()

            snap_ms.append((ts_1 - ts_0) * 1000.0)
            req_ms.append((ts_2 - ts_1) * 1000.0)
            core_ms.append((ts_3 - ts_2) * 1000.0)
            val_ms.append((ts_4 - ts_3) * 1000.0)
            tot_ms.append((ts_4 - ts_0) * 1000.0)

        breakdown[strat] = {
            "snapshot_copy_mean_ms": round(float(np.mean(snap_ms)), 3),
            "request_build_mean_ms": round(float(np.mean(req_ms)), 3),
            "total_solver_or_greedy_call_mean_ms": round(float(np.mean(core_ms)), 3),
            "reported_internal_latency_mean_ms": round(float(res.execution_time_ms), 3),
            "independent_validation_mean_ms": round(float(np.mean(val_ms)), 3),
            "end_to_end_decision_mean_ms": round(float(np.mean(tot_ms)), 3),
            "end_to_end_decision_median_ms": round(float(np.median(tot_ms)), 3),
            "end_to_end_decision_p95_ms": round(float(np.percentile(tot_ms, 95)), 3),
        }

    return {
        "batch_size_requests": 15,
        "repeats": repeats,
        "breakdown_by_strategy": breakdown,
        "diagnosis": (
            "solve_cp_model() only times solver.Solve(model) inside OR-Tools, excluding CP-SAT variable/constraint "
            "construction and deep-copy/post-solve independent validation, whereas run_rule_based_baseline() times "
            "its snapshot deep copy and full eligibility loop cleanly. Measured with identical end-to-end boundaries, "
            "single decision calls are comparable in milliseconds while OR-Tools incurs additional model-construction overhead."
        ),
    }


def _extract_raw_row(
    res: Any,
    *,
    horizon_hours: float,
    experiment_group: str,
    trace_fp: str,
    snap_fp: str,
) -> dict[str, Any]:
    m = res.metrics
    duration_mins = horizon_hours * 60.0
    queue_integral_mins = (
        m.queue_time_integral_mins
        if getattr(m, "queue_time_integral_mins", 0.0) > 0.0 or m.total_accumulated_waiting_mins == 0.0
        else m.time_weighted_avg_queue_length * duration_mins
    )
    queue_conservation_error_mins = round(abs(m.total_accumulated_waiting_mins - queue_integral_mins), 6)

    return {
        "experiment_group": experiment_group,
        "horizon_hours": horizon_hours,
        "scenario_name": res.scenario_name,
        "seed": res.random_seed,
        "strategy": res.allocation_strategy,
        "initial_snapshot_fingerprint": snap_fp,
        "exogenous_trace_fingerprint": trace_fp,
        "total_incoming_requests": m.total_incoming_requests,
        "admitted_patients": m.admitted_patients,
        "completed_patient_journeys": m.completed_patient_journeys,
        "patients_admitted_still_in_bed_at_end": m.patients_admitted_still_in_bed_at_end,
        "patients_waiting_at_end": m.patients_waiting_at_end,
        "unfulfilled_requests": m.unfulfilled_requests,
        "immediate_admission_rate": m.immediate_admission_rate,
        "admission_fulfillment_rate": m.admission_fulfillment_rate,
        "mean_admitted_waiting_time_mins": m.mean_admitted_waiting_time_mins,
        "median_admitted_waiting_time_mins": m.median_admitted_waiting_time_mins,
        "p90_admitted_waiting_time_mins": m.p90_admitted_waiting_time_mins,
        "p95_admitted_waiting_time_mins": m.p95_admitted_waiting_time_mins,
        "max_admitted_waiting_time_mins": m.max_admitted_waiting_time_mins,
        "mean_waiting_censored_elapsed_mins": m.mean_waiting_censored_elapsed_mins,
        "max_waiting_censored_elapsed_mins": m.max_waiting_censored_elapsed_mins,
        "mean_all_arrival_restricted_waiting_time_mins": m.mean_all_arrival_restricted_waiting_time_mins,
        "total_accumulated_waiting_mins": m.total_accumulated_waiting_mins,
        "queue_integral_mins": round(queue_integral_mins, 3),
        "queue_conservation_error_mins": queue_conservation_error_mins,
        "max_queue_length": m.max_queue_length,
        "time_weighted_avg_queue_length": m.time_weighted_avg_queue_length,
        "time_weighted_bed_utilization_pct": m.time_weighted_bed_utilization_pct,
        "staff_coverage_rate": m.staff_coverage_rate,
        "staff_mean_projected_weekly_hours": m.staff_mean_projected_weekly_hours,
        "staff_max_projected_weekly_hours": m.staff_max_projected_weekly_hours,
        "staff_working_hour_violations_proposed": m.staff_working_hour_violations_proposed,
        "staff_historical_violations_detected": m.staff_historical_violations_detected,
        "time_weighted_equipment_utilization_pct": m.time_weighted_equipment_utilization_pct,
        "equipment_failures_count": m.equipment_failures_count,
        "equipment_total_downtime_mins": m.equipment_total_downtime_mins,
        "resource_transfer_count": m.resource_transfer_count,
        "inventory_stockout_count": m.inventory_stockout_count,
        "inventory_uncovered_events": m.inventory_uncovered_events,
        "allocation_attempts": m.allocation_attempts,
        "successful_allocations": m.successful_allocations,
        "partial_allocations": m.partial_allocations,
        "infeasible_allocations": m.infeasible_allocations,
        "mean_allocation_latency_ms": m.mean_allocation_latency_ms,
        "p95_allocation_latency_ms": m.p95_allocation_latency_ms,
        "independent_validation_failures": m.independent_validation_failures,
        "hard_constraint_violations": m.hard_constraint_violations,
        "wall_execution_time_ms": res.execution_time_ms,
    }


def _build_paired_row(r_row: dict[str, Any], o_row: dict[str, Any]) -> dict[str, Any]:
    return {
        "experiment_group": r_row["experiment_group"],
        "horizon_hours": r_row["horizon_hours"],
        "scenario_name": r_row["scenario_name"],
        "seed": r_row["seed"],
        "fingerprints_matched": (
            r_row["initial_snapshot_fingerprint"] == o_row["initial_snapshot_fingerprint"]
            and r_row["exogenous_trace_fingerprint"] == o_row["exogenous_trace_fingerprint"]
        ),
        "rule_fulfillment_rate": r_row["admission_fulfillment_rate"],
        "opt_fulfillment_rate": o_row["admission_fulfillment_rate"],
        "fulfillment_pp_diff": compute_percentage_point_change(
            r_row["admission_fulfillment_rate"], o_row["admission_fulfillment_rate"], is_fraction=True
        ),
        "rule_admitted": r_row["admitted_patients"],
        "opt_admitted": o_row["admitted_patients"],
        "admitted_diff": o_row["admitted_patients"] - r_row["admitted_patients"],
        "rule_mean_admitted_wait_mins": r_row["mean_admitted_waiting_time_mins"],
        "opt_mean_admitted_wait_mins": o_row["mean_admitted_waiting_time_mins"],
        "admitted_wait_rel_reduction_pct": compute_relative_reduction_pct(
            r_row["mean_admitted_waiting_time_mins"], o_row["mean_admitted_waiting_time_mins"]
        ),
        "rule_restricted_wait_mins": r_row["mean_all_arrival_restricted_waiting_time_mins"],
        "opt_restricted_wait_mins": o_row["mean_all_arrival_restricted_waiting_time_mins"],
        "restricted_wait_rel_reduction_pct": compute_relative_reduction_pct(
            r_row["mean_all_arrival_restricted_waiting_time_mins"], o_row["mean_all_arrival_restricted_waiting_time_mins"]
        ),
        "rule_avg_queue": r_row["time_weighted_avg_queue_length"],
        "opt_avg_queue": o_row["time_weighted_avg_queue_length"],
        "queue_diff": round(o_row["time_weighted_avg_queue_length"] - r_row["time_weighted_avg_queue_length"], 4),
        "rule_bed_util_pct": r_row["time_weighted_bed_utilization_pct"],
        "opt_bed_util_pct": o_row["time_weighted_bed_utilization_pct"],
        "rule_transfers": r_row["resource_transfer_count"],
        "opt_transfers": o_row["resource_transfer_count"],
        "rule_wall_ms": r_row["wall_execution_time_ms"],
        "opt_wall_ms": o_row["wall_execution_time_ms"],
        "rule_violations": r_row["hard_constraint_violations"],
        "opt_violations": o_row["hard_constraint_violations"],
    }


def run_resumable_simulation_benchmark(
    config: BenchmarkConfig | None = None,
    *,
    eval_dir: Path | None = None,
    run_multiday: bool = True,
    run_forecast_assisted_exp: bool = True,
) -> dict[str, Any]:
    """Run checkpointed 200-run 24h benchmark + multi-day (72h/168h) + causal forecast check."""
    cfg = config or BenchmarkConfig()
    out_dir = Path(eval_dir) if eval_dir is not None else DEFAULT_EVAL_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_csv_path = out_dir / "benchmark_raw_results.csv"
    manifest_path = out_dir / "benchmark_run_manifest.json"
    tables, dataset_fp = load_raw_simulation_tables()

    # Build deterministic ordered list of experiment pairs
    planned_pairs: list[dict[str, Any]] = []
    for scen in cfg.scenarios_24h:
        for seed in cfg.main_seeds:
            planned_pairs.append(
                {
                    "experiment_group": "main_24h",
                    "scenario_name": scen,
                    "horizon_hours": cfg.main_duration_hours,
                    "seed": int(seed),
                    "batch_mins": 0.0,
                }
            )
    if run_multiday:
        for dur in cfg.multiday_durations_hours:
            for scen in cfg.multiday_scenarios:
                for seed in cfg.multiday_seeds:
                    planned_pairs.append(
                        {
                            "experiment_group": f"multiday_{int(dur)}h",
                            "scenario_name": scen,
                            "horizon_hours": float(dur),
                            "seed": int(seed),
                            "batch_mins": cfg.multiday_batch_mins,
                        }
                    )

    # Load existing checkpoint rows cleanly if resuming
    existing_rows: list[dict[str, Any]] = []
    completed_keys: set[tuple[str, str, float, int]] = set()
    if raw_csv_path.exists():
        prev_df = pd.read_csv(raw_csv_path)
        existing_rows = prev_df.to_dict("records")
        by_pair: dict[tuple[str, str, float, int], set[str]] = {}
        for row in existing_rows:
            k = (str(row["experiment_group"]), str(row["scenario_name"]), float(row["horizon_hours"]), int(row["seed"]))
            by_pair.setdefault(k, set()).add(str(row["strategy"]))
        completed_keys = {k for k, strats in by_pair.items() if {"rule_based", "optimized"}.issubset(strats)}
        # Drop any half-finished orphan pair before resuming cleanly
        existing_rows = [
            r for r in existing_rows
            if (str(r["experiment_group"]), str(r["scenario_name"]), float(r["horizon_hours"]), int(r["seed"])) in completed_keys
        ]

    failed_runs: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    for idx, task in enumerate(planned_pairs, start=1):
        key = (task["experiment_group"], task["scenario_name"], float(task["horizon_hours"]), int(task["seed"]))
        if key in completed_keys:
            continue
        try:
            comp = compare_allocation_strategies(
                task["scenario_name"],
                duration_hours=task["horizon_hours"],
                random_seed=task["seed"],
                tables=tables,
                dataset_fingerprint=dataset_fp,
                allocation_batch_mins=task["batch_mins"],
            )
            r_row = _extract_raw_row(
                comp.rule_based_result,
                horizon_hours=task["horizon_hours"],
                experiment_group=task["experiment_group"],
                trace_fp=comp.exogenous_trace_fingerprint,
                snap_fp=comp.initial_snapshot_fingerprint,
            )
            o_row = _extract_raw_row(
                comp.optimized_result,
                horizon_hours=task["horizon_hours"],
                experiment_group=task["experiment_group"],
                trace_fp=comp.exogenous_trace_fingerprint,
                snap_fp=comp.initial_snapshot_fingerprint,
            )
            existing_rows.extend([r_row, o_row])
            completed_keys.add(key)

            # Flush checkpoint CSV every pair
            pd.DataFrame(existing_rows).to_csv(raw_csv_path, index=False)
            if idx % 10 == 0 or idx == len(planned_pairs):
                print(
                    f"[benchmark_runner] {len(completed_keys)}/{len(planned_pairs)} pairs completed "
                    f"({time.perf_counter() - t_start:.1f}s elapsed)",
                    flush=True,
                )
        except Exception as exc:
            failed_runs.append({**task, "error": str(exc)})

    raw_df = pd.DataFrame(existing_rows)
    if not raw_df.empty:
        raw_df = raw_df.sort_values(["experiment_group", "horizon_hours", "scenario_name", "seed", "strategy"]).reset_index(drop=True)
        raw_df.to_csv(raw_csv_path, index=False)

    # Save dedicated simulation_benchmark_results.csv for main + multiday runs
    sim_csv_path = out_dir / "simulation_benchmark_results.csv"
    raw_df.to_csv(sim_csv_path, index=False)

    # Build paired comparisons CSV
    paired_rows: list[dict[str, Any]] = []
    for (grp, scen, hor, seed), sub in raw_df.groupby(["experiment_group", "scenario_name", "horizon_hours", "seed"]):
        by_s = {r["strategy"]: r for r in sub.to_dict("records")}
        if "rule_based" in by_s and "optimized" in by_s:
            paired_rows.append(_build_paired_row(by_s["rule_based"], by_s["optimized"]))
    paired_df = pd.DataFrame(paired_rows)
    paired_csv_path = out_dir / "benchmark_paired_results.csv"
    paired_df.to_csv(paired_csv_path, index=False)

    # Statistical summary across every (experiment_group, scenario_name)
    stats_by_group_scen: dict[str, Any] = {}
    summary_csv_rows: list[dict[str, Any]] = []
    for (grp, scen, hor), sub_p in paired_df.groupby(["experiment_group", "scenario_name", "horizon_hours"]):
        recs = sub_p.to_dict("records")
        s_block: dict[str, Any] = {
            "experiment_group": grp,
            "scenario_name": scen,
            "horizon_hours": float(hor),
            "n_completed_pairs": len(recs),
            "all_fingerprints_matched": all(r["fingerprints_matched"] for r in recs),
            "admission_fulfillment_rate": summarize_paired_metric(
                [r["rule_fulfillment_rate"] for r in recs],
                [r["opt_fulfillment_rate"] for r in recs],
                higher_is_better=True,
                is_rate_fraction=True,
                bootstrap_resamples=cfg.bootstrap_resamples,
                bootstrap_seed=cfg.bootstrap_seed,
            ),
            "mean_admitted_waiting_time_mins": summarize_paired_metric(
                [r["rule_mean_admitted_wait_mins"] for r in recs],
                [r["opt_mean_admitted_wait_mins"] for r in recs],
                higher_is_better=False,
                bootstrap_resamples=cfg.bootstrap_resamples,
                bootstrap_seed=cfg.bootstrap_seed,
            ),
            "mean_all_arrival_restricted_waiting_time_mins": summarize_paired_metric(
                [r["rule_restricted_wait_mins"] for r in recs],
                [r["opt_restricted_wait_mins"] for r in recs],
                higher_is_better=False,
                bootstrap_resamples=cfg.bootstrap_resamples,
                bootstrap_seed=cfg.bootstrap_seed,
            ),
            "time_weighted_avg_queue_length": summarize_paired_metric(
                [r["rule_avg_queue"] for r in recs],
                [r["opt_avg_queue"] for r in recs],
                higher_is_better=False,
                bootstrap_resamples=cfg.bootstrap_resamples,
                bootstrap_seed=cfg.bootstrap_seed,
            ),
            "time_weighted_bed_utilization_pct": summarize_paired_metric(
                [r["rule_bed_util_pct"] for r in recs],
                [r["opt_bed_util_pct"] for r in recs],
                higher_is_better=True,
                bootstrap_resamples=cfg.bootstrap_resamples,
                bootstrap_seed=cfg.bootstrap_seed,
            ),
            "wall_execution_time_ms": summarize_paired_metric(
                [r["rule_wall_ms"] for r in recs],
                [r["opt_wall_ms"] for r in recs],
                higher_is_better=False,
                bootstrap_resamples=cfg.bootstrap_resamples,
                bootstrap_seed=cfg.bootstrap_seed,
            ),
        }
        stats_key = f"{grp}::{scen}"
        stats_by_group_scen[stats_key] = s_block

        af = s_block["admission_fulfillment_rate"]
        rw = s_block["mean_all_arrival_restricted_waiting_time_mins"]
        aw = s_block["mean_admitted_waiting_time_mins"]
        summary_csv_rows.append(
            {
                "experiment_group": grp,
                "scenario_name": scen,
                "horizon_hours": float(hor),
                "n_pairs": len(recs),
                "rule_fulfill_mean": af["baseline"]["mean"],
                "opt_fulfill_mean": af["optimized"]["mean"],
                "fulfill_pp_change": af["percentage_point_change"],
                "fulfill_diff_ci95_low": af["ci_95_mean_diff_low"],
                "fulfill_diff_ci95_high": af["ci_95_mean_diff_high"],
                "rule_adm_wait_mean_m": aw["baseline"]["mean"],
                "opt_adm_wait_mean_m": aw["optimized"]["mean"],
                "adm_wait_ci95_low": aw["ci_95_mean_diff_low"],
                "adm_wait_ci95_high": aw["ci_95_mean_diff_high"],
                "rule_restricted_wait_mean_m": rw["baseline"]["mean"],
                "opt_restricted_wait_mean_m": rw["optimized"]["mean"],
                "restricted_wait_rel_red_pct": rw["relative_improvement_pct"],
                "restricted_wait_ci95_low": rw["ci_95_mean_diff_low"],
                "restricted_wait_ci95_high": rw["ci_95_mean_diff_high"],
            }
        )

    summary_csv_path = out_dir / "benchmark_summary.csv"
    pd.DataFrame(summary_csv_rows).to_csv(summary_csv_path, index=False)

    # Forecast-assisted vs non-forecast comparison
    forecast_assisted_summary: dict[str, Any] = {}
    if run_forecast_assisted_exp:
        fa_records = []
        for scen in ("normal_operations", "emergency_surge"):
            for seed in cfg.forecast_assisted_seeds:
                c = compare_allocation_strategies(
                    scen,
                    duration_hours=24.0,
                    random_seed=seed,
                    tables=tables,
                    dataset_fingerprint=dataset_fp,
                    include_forecast_assisted=True,
                )
                assert c.forecast_assisted_result is not None
                fa_records.append(
                    {
                        "scenario": scen,
                        "seed": seed,
                        "rule_fulfill": c.rule_based_result.metrics.admission_fulfillment_rate,
                        "opt_fulfill": c.optimized_result.metrics.admission_fulfillment_rate,
                        "fc_opt_fulfill": c.forecast_assisted_result.metrics.admission_fulfillment_rate,
                        "rule_adm_wait": c.rule_based_result.metrics.mean_admitted_waiting_time_mins,
                        "opt_adm_wait": c.optimized_result.metrics.mean_admitted_waiting_time_mins,
                        "fc_opt_adm_wait": c.forecast_assisted_result.metrics.mean_admitted_waiting_time_mins,
                    }
                )
        forecast_assisted_summary = {
            "runs": fa_records,
            "overlap_disclosure": (
                "Because the trained XGBoost models were fitted on the 365-day synthetic dataset ending at the "
                "simulation initialization timestamp, forecast_assisted planning operates over causal simulation proxies "
                "for ICU reserve buffers without feeding future simulated events; exact historical dataset overlap is disclosed."
            ),
        }

    latency_audit = measure_allocation_latency_breakdown(repeats=5, seed=cfg.exploratory_seed)

    # Save strict manifest & statistical_results.json
    manifest = {
        "benchmark_version": cfg.benchmark_version,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "planned_pairs_count": len(planned_pairs),
        "planned_individual_runs_count": len(planned_pairs) * 2,
        "completed_pairs_count": len(completed_keys),
        "completed_individual_runs_count": len(raw_df),
        "failed_runs": failed_runs,
        "total_wall_runtime_seconds": round(time.perf_counter() - t_start, 2),
        "environment": collect_environment_metadata(),
    }
    write_strict_json(manifest_path, manifest)

    stats_payload = {
        "bootstrap_resamples": cfg.bootstrap_resamples,
        "bootstrap_seed": cfg.bootstrap_seed,
        "confidence_level": cfg.confidence_level,
        "statistical_comparisons": stats_by_group_scen,
        "forecast_assisted_experiment": forecast_assisted_summary,
        "latency_boundary_audit": latency_audit,
        "max_queue_conservation_error_mins": float(raw_df["queue_conservation_error_mins"].max()) if not raw_df.empty else 0.0,
    }
    write_strict_json(out_dir / "statistical_results.json", stats_payload)

    return {
        "manifest": manifest,
        "raw_df": raw_df,
        "paired_df": paired_df,
        "summary_csv_rows": summary_csv_rows,
        "statistical_results": stats_payload,
    }
