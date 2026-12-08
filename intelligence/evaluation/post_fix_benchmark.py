"""Post-fix STEP 13 regression, optimization, and benchmark evaluation runner.

Preserves all pre-fix STEP 12 artifacts in ``intelligence/evaluation/`` untouched
and writes all post-fix deliverables strictly under ``intelligence/evaluation/post_fix/``.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from intelligence.evaluation.bed_forecast_evaluation import DEFAULT_EVAL_DIR
from intelligence.evaluation.benchmark_config import (
    BenchmarkConfig,
    collect_environment_metadata,
    write_strict_json,
)
from intelligence.evaluation.optimization_benchmark import (
    audit_lexicographic_objective_scaling,
    run_optimization_scalability_benchmark,
)
from intelligence.evaluation.simulation_benchmark import (
    measure_allocation_latency_breakdown,
    run_resumable_simulation_benchmark,
)
from intelligence.optimization.bed_optimizer import optimize_bed_allocation
from intelligence.optimization.resource_optimizer import run_rule_based_baseline
from intelligence.optimization.schemas import (
    BedResource,
    DepartmentInfo,
    OperationalResourceSnapshot,
    PatientAllocationRequest,
)
from intelligence.simulation.digital_twin import run_hospital_simulation
from intelligence.simulation.hospital_environment import build_initial_hospital_state, load_raw_simulation_tables
from intelligence.simulation.resource_manager import build_simulation_policy
from intelligence.simulation.scenarios import compare_allocation_strategies
from intelligence.simulation.schemas import (
    ExogenousEventTrace,
    ExogenousPatientArrival,
    ScenarioConfig,
    SimulationConfig,
)

POST_FIX_DIR = DEFAULT_EVAL_DIR / "post_fix"


def run_defect_regression_probes() -> dict[str, Any]:
    """Verify Defects A, B, C, D and queue conservation error after STEP 13 fixes."""
    t0 = datetime(2026, 12, 8, 8, 0, tzinfo=timezone.utc)
    pol_sim = build_simulation_policy(seed=42)
    pol_no_tx = pol_sim.model_copy(update={"allow_cross_department_bed_transfer": False, "fulfillment_mode": "partial"})
    pol_tx = pol_sim.model_copy(update={"allow_cross_department_bed_transfer": True, "fulfillment_mode": "partial"})

    # Defect A: 26 blocked MED waiters + eligible PED arrival on free PED-1 bed
    snap_a = OperationalResourceSnapshot(
        snapshot_id="reg-a",
        snapshot_timestamp=t0,
        departments=[
            DepartmentInfo(code="MED", ward_type="general", bed_capacity=1),
            DepartmentInfo(code="PED", ward_type="pediatric", bed_capacity=1),
        ],
        beds=[
            BedResource(bed_number="MED-1", department_code="MED", ward_type="general", status="occupied", confirmed_available_from=t0 + timedelta(hours=12)),
            BedResource(bed_number="PED-1", department_code="PED", ward_type="pediatric", status="available"),
        ],
    )
    arr_a = [
        ExogenousPatientArrival(
            request_id=f"MED-{i + 1:02d}",
            patient_id=f"PM-{i + 1:02d}",
            department_code="MED",
            arrival_minute=float(i),
            priority_level="standard",
            external_priority_weight=2,
            required_ward_types=["general"],
            planned_los_mins=300.0,
        )
        for i in range(26)
    ] + [
        ExogenousPatientArrival(
            request_id="PED-ELIG",
            patient_id="PP-ELIG",
            department_code="PED",
            arrival_minute=30.0,
            priority_level="standard",
            external_priority_weight=2,
            required_ward_types=["pediatric"],
            planned_los_mins=120.0,
        )
    ]
    trace_a = ExogenousEventTrace(scenario_name="reg_a", random_seed=42, start_timestamp=t0, duration_hours=2.0, arrivals=arr_a)
    scen_a = ScenarioConfig(scenario_id="REGA", scenario_name="reg_a", description="Defect A check", duration_hours=2.0)
    res_a_opt = run_hospital_simulation(
        SimulationConfig(scenario_name="reg_a", duration_hours=2.0, allocation_strategy="optimized", start_timestamp=t0),
        scen_a,
        initial_snapshot=snap_a.model_copy(deep=True),
        exogenous_trace=trace_a.model_copy(deep=True),
        policy=pol_no_tx,
    )
    res_a_rule = run_hospital_simulation(
        SimulationConfig(scenario_name="reg_a", duration_hours=2.0, allocation_strategy="rule_based", start_timestamp=t0),
        scen_a,
        initial_snapshot=snap_a.model_copy(deep=True),
        exogenous_trace=trace_a.model_copy(deep=True),
        policy=pol_no_tx,
    )

    # Defect B: aging fairness tie-break (OLD 100m vs NEW 10m)
    snap_b = OperationalResourceSnapshot(
        snapshot_id="reg-b",
        snapshot_timestamp=t0,
        departments=[DepartmentInfo(code="MED", ward_type="general", bed_capacity=1)],
        beds=[BedResource(bed_number="MED-1", department_code="MED", ward_type="general", status="available")],
    )
    reqs_b = [
        PatientAllocationRequest(request_id="NEW", patient_id="P1", department_code="MED", priority_level="standard", external_priority_weight=2, waiting_time_mins=10.0, start_time=t0, end_time=t0 + timedelta(hours=2)),
        PatientAllocationRequest(request_id="OLD", patient_id="P2", department_code="MED", priority_level="standard", external_priority_weight=2, waiting_time_mins=100.0, start_time=t0, end_time=t0 + timedelta(hours=2)),
    ]
    res_b = optimize_bed_allocation(snap_b, reqs_b, pol_no_tx, reference_time=t0)

    # Defect C: extreme waits [49924, 49925, 49926, 100000, 1000000] across transfer
    snap_c = OperationalResourceSnapshot(
        snapshot_id="reg-c",
        snapshot_timestamp=t0,
        departments=[DepartmentInfo(code="ER", ward_type="emergency", bed_capacity=1), DepartmentInfo(code="MED", ward_type="general", bed_capacity=1)],
        beds=[BedResource(bed_number="MED-1", department_code="MED", ward_type="general", status="available")],
    )
    c_results = {}
    for w in (49924, 49925, 49926, 100000, 1000000):
        r_c = optimize_bed_allocation(
            snap_c,
            [PatientAllocationRequest(request_id=f"WAIT-{w}", patient_id="PW", department_code="ER", priority_level="scheduled", external_priority_weight=1, waiting_time_mins=float(w), start_time=t0, end_time=t0 + timedelta(hours=4))],
            pol_tx,
            reference_time=t0,
        )
        c_results[str(w)] = {
            "assigned_count": len(r_c.proposed_assignments),
            "solver_status": r_c.solver_status,
        }

    # Defect D: symmetric E2E latency breakdown & snapshot immutability
    latency_audit = measure_allocation_latency_breakdown(repeats=5, seed=42)
    tables, _ = load_raw_simulation_tables()
    init_state, _ = build_initial_hospital_state(tables=tables)
    assert init_state.snapshot is not None
    snap_before = init_state.snapshot.model_dump()
    rule_call = run_rule_based_baseline(
        "bed",
        init_state.snapshot,
        policy=pol_sim,
        bed_requests=[
            PatientAllocationRequest(
                request_id="IMM-1",
                patient_id="P-IMM",
                department_code="MED",
                start_time=init_state.timestamp,
                end_time=init_state.timestamp + timedelta(hours=2),
            )
        ],
        reference_time=init_state.timestamp,
    )
    snapshot_immutable = init_state.snapshot.model_dump() == snap_before

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "defect_a_cross_dept_hol_fairness": {
            "pre_fix_ped_admitted": 0,
            "post_fix_ped_admitted_opt": res_a_opt.department_metrics["PED"].admitted_patients,
            "post_fix_ped_admitted_rule": res_a_rule.department_metrics["PED"].admitted_patients,
            "unresolved_med_count_opt": len(res_a_opt.unresolved_requests),
            "resolved": res_a_opt.department_metrics["PED"].admitted_patients == 1 and res_a_rule.department_metrics["PED"].admitted_patients == 1,
        },
        "defect_b_aging_fifo_tiebreak": {
            "pre_fix_selected": ["NEW"],
            "post_fix_selected": [p.request_id for p in res_b.proposed_assignments],
            "resolved": [p.request_id for p in res_b.proposed_assignments] == ["OLD"],
        },
        "defect_c_bounded_lexicographic_dominance": {
            "pre_fix_assigned_at_49924_49925_49926_100000": {"49924": 1, "49925": 0, "49926": 0, "100000": 0},
            "post_fix_results": c_results,
            "lexicographic_audit": audit_lexicographic_objective_scaling(),
            "resolved": all(v["assigned_count"] == 1 for v in c_results.values()),
        },
        "defect_d_latency_accounting_and_immutability": {
            "snapshot_immutable_under_greedy_baseline": snapshot_immutable,
            "rule_based_internal_breakdown_ms": rule_call.domain_details.get("latency_breakdown_ms", {}),
            "latency_boundary_audit": latency_audit,
            "resolved": snapshot_immutable and "greedy_only_ms" in rule_call.domain_details.get("latency_breakdown_ms", {}),
        },
    }


def run_targeted_scenario_checks() -> dict[str, Any]:
    """Run targeted regression checks on key saturated scenarios across 24h/72h/168h (seed 42)."""
    tables, fp = load_raw_simulation_tables()
    targets = [
        ("bed_shortage", 24.0, 0.0),
        ("emergency_surge", 24.0, 0.0),
        ("combined_crisis", 24.0, 0.0),
        ("prolonged_high_demand", 24.0, 0.0),
        ("prolonged_high_demand", 72.0, 15.0),
        ("prolonged_high_demand", 168.0, 15.0),
    ]
    rows: list[dict[str, Any]] = []
    for scen, hor, batch_m in targets:
        comp = compare_allocation_strategies(
            scen,
            duration_hours=hor,
            random_seed=42,
            tables=tables,
            dataset_fingerprint=fp,
            allocation_batch_mins=batch_m,
        )
        m_r = comp.rule_based_result.metrics
        m_o = comp.optimized_result.metrics
        rows.append(
            {
                "scenario_name": scen,
                "horizon_hours": hor,
                "seed": 42,
                "rule_fulfillment_rate": m_r.admission_fulfillment_rate,
                "opt_fulfillment_rate": m_o.admission_fulfillment_rate,
                "rule_admitted_patients": m_r.admitted_patients,
                "opt_admitted_patients": m_o.admitted_patients,
                "rule_adm_wait_m": m_r.mean_admitted_waiting_time_mins,
                "opt_adm_wait_m": m_o.mean_admitted_waiting_time_mins,
                "rule_restricted_wait_m": m_r.mean_all_arrival_restricted_waiting_time_mins,
                "opt_restricted_wait_m": m_o.mean_all_arrival_restricted_waiting_time_mins,
                "rule_bed_util_pct": m_r.time_weighted_bed_utilization_pct,
                "opt_bed_util_pct": m_o.time_weighted_bed_utilization_pct,
                "rule_queue_conservation_err_m": round(abs(m_r.total_accumulated_waiting_mins - m_r.queue_time_integral_mins), 6),
                "opt_queue_conservation_err_m": round(abs(m_o.total_accumulated_waiting_mins - m_o.queue_time_integral_mins), 6),
                "rule_mean_e2e_latency_ms": m_r.mean_allocation_latency_ms,
                "opt_mean_e2e_latency_ms": m_o.mean_allocation_latency_ms,
                "opt_mean_solver_only_ms": m_o.mean_solver_only_latency_ms,
            }
        )
    return {"targeted_checks": rows}


def _generate_before_after_table_and_plots(
    *,
    pre_summary_csv: Path,
    post_summary_csv: Path,
    post_raw_csv: Path,
    post_stats_json: Path,
    opt_scalability_rows: list[dict[str, Any]],
    out_dir: Path,
) -> pd.DataFrame:
    pre_df = pd.read_csv(pre_summary_csv)
    post_df = pd.read_csv(post_summary_csv)
    post_raw = pd.read_csv(post_raw_csv)
    post_stats = json.loads(post_stats_json.read_text(encoding="utf-8"))

    merged = pre_df.merge(
        post_df,
        on=["experiment_group", "scenario_name", "horizon_hours", "n_pairs"],
        suffixes=("_pre", "_post"),
    )
    comp_rows = []
    for _, r in merged.iterrows():
        comp_rows.append(
            {
                "experiment_group": r["experiment_group"],
                "scenario_name": r["scenario_name"],
                "horizon_hours": r["horizon_hours"],
                "n_pairs": int(r["n_pairs"]),
                "pre_rule_fulfill_mean": round(float(r["rule_fulfill_mean_pre"]), 4),
                "post_rule_fulfill_mean": round(float(r["rule_fulfill_mean_post"]), 4),
                "rule_fulfill_delta_pp": round((float(r["rule_fulfill_mean_post"]) - float(r["rule_fulfill_mean_pre"])) * 100.0, 3),
                "pre_opt_fulfill_mean": round(float(r["opt_fulfill_mean_pre"]), 4),
                "post_opt_fulfill_mean": round(float(r["opt_fulfill_mean_post"]), 4),
                "opt_fulfill_delta_pp": round((float(r["opt_fulfill_mean_post"]) - float(r["opt_fulfill_mean_pre"])) * 100.0, 3),
                "pre_opt_diff_pp": round(float(r["fulfill_pp_change_pre"]), 3),
                "post_opt_diff_pp": round(float(r["fulfill_pp_change_post"]), 3),
                "pre_rule_restricted_wait_m": round(float(r["rule_restricted_wait_mean_m_pre"]), 3),
                "post_rule_restricted_wait_m": round(float(r["rule_restricted_wait_mean_m_post"]), 3),
                "pre_opt_restricted_wait_m": round(float(r["opt_restricted_wait_mean_m_pre"]), 3),
                "post_opt_restricted_wait_m": round(float(r["opt_restricted_wait_mean_m_post"]), 3),
                "opt_restricted_wait_delta_m": round(float(r["opt_restricted_wait_mean_m_post"]) - float(r["opt_restricted_wait_mean_m_pre"]), 3),
                "pre_opt_adm_wait_m": round(float(r["opt_adm_wait_mean_m_pre"]), 3) if pd.notna(r["opt_adm_wait_mean_m_pre"]) else None,
                "post_opt_adm_wait_m": round(float(r["opt_adm_wait_mean_m_post"]), 3) if pd.notna(r["opt_adm_wait_mean_m_post"]) else None,
            }
        )
    ba_df = pd.DataFrame(comp_rows)
    ba_df.to_csv(out_dir / "before_after_comparison.csv", index=False)

    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    main_ba = ba_df[ba_df["experiment_group"] == "main_24h"].copy()
    scenarios = list(BenchmarkConfig().scenarios_24h)
    main_ba = main_ba.set_index("scenario_name").loc[scenarios].reset_index()
    short_s = ["Normal", "Emg Surge", "Bed Short", "Staff Abs", "Equip Fail", "Inv Short", "Crisis", "Cap Exp", "High Dem", "Infeasible"]
    sx = np.arange(len(scenarios))
    w = 0.20

    # 1. Before vs After Fulfillment Comparison (24h, 10 scenarios)
    fig, ax = plt.subplots(figsize=(12.0, 5.0))
    ax.bar(sx - 1.5 * w, main_ba["pre_rule_fulfill_mean"] * 100.0, w, label="Pre-Fix Rule", color="#94a3b8")
    ax.bar(sx - 0.5 * w, main_ba["post_rule_fulfill_mean"] * 100.0, w, label="Post-Fix Rule", color="#475569")
    ax.bar(sx + 0.5 * w, main_ba["pre_opt_fulfill_mean"] * 100.0, w, label="Pre-Fix Opt", color="#38bdf8")
    ax.bar(sx + 1.5 * w, main_ba["post_opt_fulfill_mean"] * 100.0, w, label="Post-Fix Opt", color="#0f766e")
    ax.set_xticks(sx); ax.set_xticklabels(short_s, rotation=20)
    ax.set_ylabel("Admission Fulfillment Rate (%)"); ax.set_ylim(0, 108)
    ax.set_title("Before vs After Defect Fixes: 24h Admission Fulfillment Across 10 Scenarios (n=10 Seeds)")
    ax.legend(ncol=4); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(plots_dir / "before_after_fulfillment_comparison.png", dpi=150); plt.close(fig)

    # 2. Before vs After Restricted Waiting Time Comparison (24h)
    fig, ax = plt.subplots(figsize=(12.0, 5.0))
    ax.bar(sx - 0.5 * w * 2, main_ba["pre_opt_restricted_wait_m"], w * 1.6, label="Pre-Fix Opt Restricted Wait", color="#f59e0b")
    ax.bar(sx + 0.5 * w * 2, main_ba["post_opt_restricted_wait_m"], w * 1.6, label="Post-Fix Opt Restricted Wait", color="#0f766e")
    ax.set_xticks(sx); ax.set_xticklabels(short_s, rotation=20)
    ax.set_ylabel("Mean Restricted Wait (mins across all arrivals)")
    ax.set_title("Before vs After Defect Fixes: All-Arrival Restricted Waiting Time (24h)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(plots_dir / "before_after_waiting_time_comparison.png", dpi=150); plt.close(fig)

    # 3. Before vs After Multi-Day Comparison (24h vs 72h vs 168h Opt Fulfillment)
    md_ba = ba_df[ba_df["scenario_name"].isin(BenchmarkConfig().multiday_scenarios)].copy()
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5), sharey=True)
    for ax, hor in zip(axes, (24.0, 72.0, 168.0)):
        sub = md_ba[md_ba["horizon_hours"] == hor].set_index("scenario_name").loc[list(BenchmarkConfig().multiday_scenarios)].reset_index()
        hx = np.arange(len(sub))
        ax.bar(hx - 0.18, sub["pre_opt_fulfill_mean"] * 100.0, 0.35, label="Pre-Fix Opt", color="#94a3b8")
        ax.bar(hx + 0.18, sub["post_opt_fulfill_mean"] * 100.0, 0.35, label="Post-Fix Opt", color="#0f766e")
        ax.set_xticks(hx); ax.set_xticklabels(["Bed\nShort", "Emg\nSurge", "Comb\nCrisis", "High\nDem"], fontsize=8.5)
        ax.set_title(f"{int(hor)}h Horizon")
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Admission Fulfillment (%)"); axes[0].set_ylim(0, 100)
    axes[0].legend()
    fig.suptitle("Before vs After: Eliminating Multi-Day Head-of-Line Starvation (24h, 72h, 168h)")
    fig.tight_layout(); fig.savefig(plots_dir / "before_after_multiday_comparison.png", dpi=150); plt.close(fig)

    # 4. Post-fix Queue Fairness Scenario Delta Bar Chart (Delta PP Opt Post - Opt Pre)
    fig, ax = plt.subplots(figsize=(11.0, 4.5))
    deltas = main_ba["opt_fulfill_delta_pp"].tolist()
    cols = ["#0f766e" if d >= 0 else "#dc2626" for d in deltas]
    ax.bar(sx, deltas, color=cols, width=0.52)
    ax.axhline(0.0, color="#1e293b", linewidth=1.0)
    ax.set_xticks(sx); ax.set_xticklabels(short_s, rotation=20)
    ax.set_ylabel("Fulfillment Gain (Percentage Points, Post - Pre)")
    ax.set_title("Post-Fix OR-Tools Fulfillment Change Relative to STEP 12 Pre-Fix Baseline")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(plots_dir / "post_fix_queue_fairness_department_breakdown.png", dpi=150); plt.close(fig)

    # 5. Post-fix Consistent Allocation Latency Breakdown
    lat = post_stats["latency_boundary_audit"]["breakdown_by_strategy"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6))
    main_raw = post_raw[post_raw["experiment_group"] == "main_24h"]
    ax1.boxplot(
        [
            main_raw[main_raw["strategy"] == "rule_based"]["mean_allocation_latency_ms"].dropna().tolist(),
            main_raw[main_raw["strategy"] == "optimized"]["mean_allocation_latency_ms"].dropna().tolist(),
        ],
        tick_labels=["Rule-Based (E2E Sweep)", "OR-Tools (E2E Sweep)"],
    )
    ax1.set_ylabel("Mean E2E Sweep Latency (ms)")
    ax1.set_title("Post-Fix Consistent E2E Decision Latency (200 Runs)")
    ax1.grid(axis="y", alpha=0.3)
    comps = ["snapshot_copy_mean_ms", "request_build_mean_ms", "total_solver_or_greedy_call_mean_ms", "independent_validation_mean_ms"]
    lbls = ["Snapshot Copy", "Req Build", "Core Engine (E2E)", "Validation"]
    clrs = ["#94a3b8", "#38bdf8", "#0f766e", "#f59e0b"]
    bottoms = np.zeros(2)
    for k, l, c in zip(comps, lbls, clrs):
        vals = np.array([lat["rule_based"][k], lat["optimized"][k]])
        ax2.bar([0, 1], vals, bottom=bottoms, width=0.45, label=l, color=c)
        bottoms += vals
    ax2.set_xticks([0, 1]); ax2.set_xticklabels(["Rule-Based E2E", "OR-Tools E2E"])
    ax2.set_ylabel("Mean Audited Latency (ms)")
    ax2.set_title("Symmetric Single-Call Latency Breakdown (Batch=15)")
    ax2.legend(); ax2.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(plots_dir / "post_fix_allocation_latency_breakdown.png", dpi=150); plt.close(fig)

    # 6. Optimization Scalability N=10..200
    sc_df = pd.DataFrame(opt_scalability_rows)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    for strat, col, mk in (("rule_based", "#64748b", "s"), ("optimized", "#0f766e", "o")):
        sub = sc_df[sc_df["strategy"] == strat]
        ax1.plot(sub["n_requests"], sub["mean_latency_ms"], marker=mk, linewidth=2.0, label=strat, color=col)
        ax2.plot(sub["n_requests"], sub["fulfillment_rate"] * 100.0, marker=mk, linewidth=2.0, label=strat, color=col)
    ax1.set_xlabel("Concurrent Bed Requests (N)"); ax1.set_ylabel("Mean E2E Latency (ms)")
    ax1.set_title("Post-Fix Optimization Scalability (Two-Stage CP-SAT)"); ax1.legend(); ax1.grid(alpha=0.3)
    ax2.set_xlabel("Concurrent Bed Requests (N)"); ax2.set_ylabel("Fulfillment Rate (%)"); ax2.set_ylim(0, 105)
    ax2.set_title("Fulfillment Rate Across N=10..200"); ax2.legend(); ax2.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(plots_dir / "post_fix_optimization_scalability.png", dpi=150); plt.close(fig)

    # 7. Combined Crisis per-seed Post-Fix Comparison
    cc = post_raw[(post_raw["experiment_group"] == "main_24h") & (post_raw["scenario_name"] == "combined_crisis")].sort_values("seed")
    cc_r = cc[cc["strategy"] == "rule_based"]
    cc_o = cc[cc["strategy"] == "optimized"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    ax1.plot(cc_r["seed"], cc_r["admission_fulfillment_rate"] * 100.0, marker="s", label="Post-Fix Rule", color="#64748b")
    ax1.plot(cc_o["seed"], cc_o["admission_fulfillment_rate"] * 100.0, marker="o", label="Post-Fix Opt", color="#0f766e")
    ax1.set_xlabel("Seed"); ax1.set_ylabel("Fulfillment Rate (%)"); ax1.set_ylim(0, 100)
    ax1.set_title("Post-Fix Combined Crisis Fulfillment (Seeds 101-110)"); ax1.legend(); ax1.grid(alpha=0.3)
    ax2.plot(cc_r["seed"], cc_r["mean_all_arrival_restricted_waiting_time_mins"], marker="s", label="Post-Fix Rule", color="#64748b")
    ax2.plot(cc_o["seed"], cc_o["mean_all_arrival_restricted_waiting_time_mins"], marker="o", label="Post-Fix Opt", color="#0284c7")
    ax2.set_xlabel("Seed"); ax2.set_ylabel("Restricted Wait (mins)")
    ax2.set_title("Post-Fix Combined Crisis Restricted Wait (Seeds 101-110)"); ax2.legend(); ax2.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(plots_dir / "post_fix_combined_crisis_comparison.png", dpi=150); plt.close(fig)

    # 8. Queue-Time Conservation Verification Across All 248 Runs
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    ax.hist(post_raw["queue_conservation_error_mins"], bins=20, color="#0f766e", edgecolor="white")
    ax.axvline(0.01, color="#dc2626", linestyle="--", label="0.01 min target threshold")
    ax.set_xlabel("|Total Accumulated Waiting - Queue Integral| (mins)")
    ax.set_ylabel("Simulation Runs Count")
    ax.set_title(f"Queue-Time Conservation Error Across All {len(post_raw)} Post-Fix Runs (Max = {post_raw['queue_conservation_error_mins'].max():.6f} min)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(plots_dir / "post_fix_queue_conservation_verification.png", dpi=150); plt.close(fig)

    # 9. Constraint Violations & Validation Failures Summary
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    cats = ["Proposed Hard\nViolations (Rule)", "Proposed Hard\nViolations (Opt)", "Independent Val\nFailures (All Runs)", "Historical >48h\nStaff Weeks (Raw CSV)"]
    vals = [
        int(post_raw[post_raw["strategy"] == "rule_based"]["hard_constraint_violations"].sum()),
        int(post_raw[post_raw["strategy"] == "optimized"]["hard_constraint_violations"].sum()),
        int(post_raw["independent_validation_failures"].sum()),
        2211,
    ]
    ax.bar(cats, vals, color=["#0f766e", "#0f766e", "#0f766e", "#dc2626"])
    for idx, v in enumerate(vals):
        ax.text(idx, v + 30, str(v), ha="center", fontsize=9.5)
    ax.set_ylabel("Count"); ax.set_ylim(0, max(vals) * 1.15)
    ax.set_title("Post-Fix Safety Audit: Zero Violations vs Raw Historical Dataset Excess")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(plots_dir / "post_fix_constraint_violations.png", dpi=150); plt.close(fig)

    return ba_df


def run_post_fix_pipeline(phase: str = "targeted") -> dict[str, Any]:
    POST_FIX_DIR.mkdir(parents=True, exist_ok=True)
    reg = run_defect_regression_probes()
    opt_bench = run_optimization_scalability_benchmark(eval_dir=POST_FIX_DIR)
    reg_payload = {
        **reg,
        "optimization_scenarios_a_j_count": opt_bench["scenarios_a_j_count"],
        "optimization_scalability_rows": opt_bench["scalability_rows"],
    }

    if phase == "targeted":
        targeted = run_targeted_scenario_checks()
        reg_payload["targeted_scenario_checks"] = targeted["targeted_checks"]
        write_strict_json(POST_FIX_DIR / "regression_results.json", reg_payload)
        return reg_payload

    # Full post-fix simulation benchmark (248 main + multiday runs + 6 forecast-assisted comparisons)
    sim_bench = run_resumable_simulation_benchmark(eval_dir=POST_FIX_DIR)
    raw_df: pd.DataFrame = sim_bench["raw_df"]
    raw_df.to_csv(POST_FIX_DIR / "corrected_benchmark_raw_results.csv", index=False)
    pd.DataFrame(sim_bench["summary_csv_rows"]).to_csv(POST_FIX_DIR / "corrected_benchmark_summary.csv", index=False)
    write_strict_json(POST_FIX_DIR / "corrected_statistical_results.json", sim_bench["statistical_results"])
    write_strict_json(POST_FIX_DIR / "regression_results.json", reg_payload)

    ba_df = _generate_before_after_table_and_plots(
        pre_summary_csv=DEFAULT_EVAL_DIR / "benchmark_summary.csv",
        post_summary_csv=POST_FIX_DIR / "corrected_benchmark_summary.csv",
        post_raw_csv=POST_FIX_DIR / "corrected_benchmark_raw_results.csv",
        post_stats_json=POST_FIX_DIR / "corrected_statistical_results.json",
        opt_scalability_rows=opt_bench["scalability_rows"],
        out_dir=POST_FIX_DIR,
    )
    return {
        "regression": reg_payload,
        "manifest": sim_bench["manifest"],
        "before_after_rows": len(ba_df),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run STEP 13 post-fix evaluation benchmarks.")
    parser.add_argument("--phase", choices=["targeted", "full"], default="targeted")
    args = parser.parse_args()
    out = run_post_fix_pipeline(phase=args.phase)
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
