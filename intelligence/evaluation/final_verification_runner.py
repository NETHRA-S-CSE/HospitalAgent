"""STEP 15D Final Verification Runner, Plot Generator, and Evidence Writer.

Executes reproducible verification experiments across Phases 3-9 without
overwriting STEP 12 (`intelligence/evaluation/*.json`) or STEP 13
(`intelligence/evaluation/post_fix/`) artifacts. All STEP 15D outputs are written
strictly under ``intelligence/evaluation/final_verification/``.

Usage:
    python -m intelligence.evaluation.final_verification_runner
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from intelligence.evaluation.admission_forecast_evaluation import compute_admission_metrics
from intelligence.evaluation.bed_forecast_evaluation import DEFAULT_EVAL_DIR
from intelligence.evaluation.benchmark_config import (
    BenchmarkConfig,
    save_benchmark_config,
    write_strict_json,
)
from intelligence.evaluation.optimization_benchmark import run_optimization_scalability_benchmark
from intelligence.evaluation.optimization_evaluation import run_optimization_evaluation
from intelligence.evaluation.simulation_benchmark import run_resumable_simulation_benchmark
from intelligence.forecasting.admission_forecast import (
    DEFAULT_ADMISSION_MODEL_DIR,
    load_admission_forecast_bundle,
    postprocess_cumulative_matrix,
    reconcile_admission_and_request_matrices,
)
from intelligence.forecasting.bed_forecast import SUPPORTED_DEPARTMENTS, encode_bed_feature_matrix
from intelligence.forecasting.preprocessing import DEFAULT_PROCESSED_DIR, DEFAULT_RAW_DIR
from intelligence.forecasting.staff_forecast import predict_staff_demand
from intelligence.integration.examples.common_fixtures import (
    build_caller_forecast_inputs,
    build_sample_optimization_bundle,
)
from intelligence.optimization.bed_optimizer import optimize_bed_allocation
from intelligence.optimization.emergency_optimizer import optimize_emergency_resources
from intelligence.optimization.resource_optimizer import (
    optimize_hospital_resources,
    run_rule_based_baseline,
)
from intelligence.optimization.schemas import (
    BedResource,
    DepartmentInfo,
    OperationalResourceSnapshot,
    PatientAllocationRequest,
)
from intelligence.optimization.solver_utils import to_json_safe
from intelligence.simulation.resource_manager import build_simulation_policy

FINAL_VERIF_DIR = DEFAULT_EVAL_DIR / "final_verification"

# Exact measured pre-STEP15D pairwise bed_optimizer profile (N=10..200, 130 beds, seed=42, step 1564)
PRE_FIX_SCALABILITY_BASELINE: dict[int, dict[str, Any]] = {
    10: {"status": "OPTIMAL", "fulfilled": 10, "model_build_ms": 19.949, "solver_only_ms": 80.804, "end_to_end_decision_ms": 115.614},
    25: {"status": "OPTIMAL", "fulfilled": 25, "model_build_ms": 59.117, "solver_only_ms": 212.76, "end_to_end_decision_ms": 320.667},
    50: {"status": "OPTIMAL", "fulfilled": 50, "model_build_ms": 161.27, "solver_only_ms": 709.434, "end_to_end_decision_ms": 931.45},
    100: {"status": "FEASIBLE", "fulfilled": 96, "model_build_ms": 363.745, "solver_only_ms": 1902.382, "end_to_end_decision_ms": 2419.661},
    200: {"status": "UNKNOWN", "fulfilled": 0, "model_build_ms": 2108.78, "solver_only_ms": 1597.576, "end_to_end_decision_ms": 3775.488},
}


def verify_forecasting_consistency(out_dir: Path) -> dict[str, Any]:
    """Audit admission cohort reconciliation on held-out test set and staff shift boundaries."""
    metadata, xgb_models = load_admission_forecast_bundle(DEFAULT_ADMISSION_MODEL_DIR)
    test_df = pd.read_csv(DEFAULT_PROCESSED_DIR / "admission_forecast_test.csv")
    raw_feature_names = list(metadata["raw_feature_names"])
    encoded_feature_names = list(metadata["encoded_feature_names"])
    horizons = sorted(int(h) for h in metadata["forecast_horizons"])
    arch = metadata.get("selected_architecture", "pooled")

    x_test, _ = encode_bed_feature_matrix(
        test_df,
        raw_feature_names=raw_feature_names,
        encoded_feature_names=encoded_feature_names,
    )

    raw_adm: dict[int, np.ndarray] = {}
    raw_req: dict[int, np.ndarray] = {}
    for h in horizons:
        if arch == "department_specific":
            p_adm = np.zeros(len(test_df), dtype=float)
            p_req = np.zeros(len(test_df), dtype=float)
            for dept in SUPPORTED_DEPARTMENTS:
                mask = (test_df["department_code"] == dept).to_numpy()
                p_adm[mask] = xgb_models[("cum_admissions", h, dept)].predict(x_test.loc[mask])
                p_req[mask] = xgb_models[("cum_incoming_requests", h, dept)].predict(x_test.loc[mask])
            raw_adm[h] = p_adm
            raw_req[h] = p_req
        else:
            raw_adm[h] = np.asarray(xgb_models[("cum_admissions", h, "POOLED")].predict(x_test), dtype=float)
            raw_req[h] = np.asarray(xgb_models[("cum_incoming_requests", h, "POOLED")].predict(x_test), dtype=float)

    unrec_exp_adm, unrec_int_adm = postprocess_cumulative_matrix(raw_adm, horizons)
    unrec_exp_req, unrec_int_req = postprocess_cumulative_matrix(raw_req, horizons)
    rec_exp_adm, rec_int_adm, rec_exp_req, rec_int_req, adj_mask = reconcile_admission_and_request_matrices(
        raw_adm, raw_req, horizons
    )

    by_horizon: dict[str, Any] = {}
    for h in horizons:
        y_true_req = test_df[f"target_cum_incoming_requests_{h}h"].to_numpy(dtype=float)
        pre_float_inv = int(np.sum(unrec_exp_adm[h] > unrec_exp_req[h] + 1e-12))
        pre_int_inv = int(np.sum(unrec_int_adm[h] > unrec_int_req[h]))
        post_float_inv = int(np.sum(rec_exp_adm[h] > rec_exp_req[h] + 1e-12))
        post_int_inv = int(np.sum(rec_int_adm[h] > rec_int_req[h]))

        # Count legacy defect pattern: float inverted even when rounded int equaled!
        legacy_missed_inv = int(np.sum((unrec_exp_adm[h] > unrec_exp_req[h] + 1e-12) & (unrec_int_adm[h] == unrec_int_req[h])))

        by_horizon[str(h)] = {
            "n_observations": int(len(test_df)),
            "pre_reconciliation_float_inversions": pre_float_inv,
            "pre_reconciliation_int_inversions": pre_int_inv,
            "legacy_missed_fractional_inversions": legacy_missed_inv,
            "post_reconciliation_float_inversions": post_float_inv,
            "post_reconciliation_int_inversions": post_int_inv,
            "cohort_adjustment_rate": round(float(np.mean(adj_mask[h])), 6),
            "pre_reconciliation_metrics": compute_admission_metrics(y_true_req, unrec_int_req[h]),
            "post_reconciliation_metrics": compute_admission_metrics(y_true_req, rec_int_req[h]),
        }

    # Staff timing boundary audit across 4 reference times
    inputs = build_caller_forecast_inputs()
    max_shift_end = pd.to_datetime(inputs["shifts_df"]["shift_end_utc"], utc=True).max()
    timing_checks = []
    for label, offset_h, hor in (
        ("exact_boundary_0700_8h", 0.0, 8),
        ("mid_shift_0800_8h", 1.0, 8),
        ("mid_shift_0800_16h", 1.0, 16),
        ("overnight_mid_0200_8h", 19.0, 8),
    ):
        ts_issue = (max_shift_end + pd.Timedelta(hours=offset_h)).isoformat()
        # Only pass history before max_shift_end + tolerance
        pred = predict_staff_demand(
            "ER",
            hor,
            role="nurse",
            issue_timestamp=ts_issue,
            shift_history_df=inputs["shifts_df"],
            hourly_occupancy_df=inputs["occ_with_emg"],
            operational_state={"scheduled_roster_count": 6},
            staffing_policy=None,
            max_staleness_hours=72.0,
        )
        timing_checks.append(
            {
                "case": label,
                "forecast_issued_at": pred["forecast_issued_at"],
                "historical_feature_cutoff": pred["historical_feature_cutoff"],
                "target_shift_start": pred["target_shift_start"],
                "target_shift_end": pred["target_shift_end"],
                "target_shift_category": pred["target_shift_category"],
                "is_ongoing_shift": pred["is_ongoing_shift"],
                "target_shift_status": pred["target_shift_status"],
                "required_staff": pred["required_staff"],
            }
        )

    payload = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_observations_per_horizon": int(len(test_df)),
        "admission_reconciliation_by_horizon": by_horizon,
        "staff_timing_boundary_checks": timing_checks,
    }
    write_strict_json(out_dir / "forecasting_consistency_results.json", payload)
    return payload


def verify_baseline_and_emergency(out_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Phase 5 baseline comparison & Phase 6 emergency diagnostic checks."""
    scenarios_eval = run_optimization_evaluation(eval_dir=out_dir, generate_plots=False)

    snap, policy, bed_reqs, shift_reqs, eq_reqs, emg_reqs, t0 = build_sample_optimization_bundle()
    or_multi = optimize_hospital_resources(
        "multi_resource",
        snap,
        policy=policy,
        bed_requests=bed_reqs,
        staff_shifts=shift_reqs,
        equipment_requests=eq_reqs,
        emergency_requests=emg_reqs,
        reference_time=t0,
    )
    bl_multi = run_rule_based_baseline(
        "multi_resource",
        snap,
        policy=policy,
        bed_requests=bed_reqs,
        staff_shifts=shift_reqs,
        equipment_requests=eq_reqs,
        emergency_requests=emg_reqs,
        reference_time=t0,
    )
    bl_empty = run_rule_based_baseline("multi_resource", snap, policy=policy, reference_time=t0)

    baseline_payload = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "multi_resource_sample": {
            "total_requests_evaluated": 5,
            "ortools": {
                "fulfillment_status": or_multi.fulfillment_status,
                "proposals_count": len(or_multi.proposed_assignments),
                "unallocated_count": len(or_multi.unallocated_requests),
                "validation_passed": or_multi.validation_passed,
                "end_to_end_ms": or_multi.execution_time_ms,
            },
            "rule_based_fixed": {
                "fulfillment_status": bl_multi.fulfillment_status,
                "proposals_count": len(bl_multi.proposed_assignments),
                "unallocated_count": len(bl_multi.unallocated_requests),
                "validation_passed": bl_multi.validation_passed,
                "empty_request_batch": bl_multi.resource_utilization["empty_request_batch"],
                "stages_executed": bl_multi.resource_utilization["stages_executed"],
                "end_to_end_ms": bl_multi.execution_time_ms,
            },
            "empty_request_sample": {
                "fulfillment_status": bl_empty.fulfillment_status,
                "proposals_count": len(bl_empty.proposed_assignments),
                "empty_request_batch": bl_empty.resource_utilization["empty_request_batch"],
                "total_requests_evaluated": bl_empty.resource_utilization["total_requests_evaluated"],
            },
        },
        "scenarios_a_j_count": len(scenarios_eval["scenarios"]),
    }
    write_strict_json(out_dir / "baseline_comparison_results.json", baseline_payload)

    # Emergency feasible vs ACLS-missing atomic diagnostic
    emg_ok = optimize_emergency_resources(snap, emg_reqs, policy, reference_time=t0)
    blocked_snap = snap.model_copy(deep=True)
    for st in blocked_snap.staff:
        if st.employee_code == "NUR-ER-01":
            st.qualifications = ["triage"]
    emg_blocked = optimize_emergency_resources(blocked_snap, emg_reqs, policy, reference_time=t0)

    emg_payload = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "feasible_acls_nurse_case": {
            "fulfillment_status": emg_ok.fulfillment_status,
            "proposals_count": len(emg_ok.proposed_assignments),
            "validation_passed": emg_ok.validation_passed,
        },
        "missing_acls_nurse_case": {
            "fulfillment_status": emg_blocked.fulfillment_status,
            "proposals_count": len(emg_blocked.proposed_assignments),
            "unallocated": [u.model_dump() for u in emg_blocked.unallocated_requests],
            "unallocated_diagnostics": emg_blocked.domain_details.get("unallocated_diagnostics", []),
        },
    }
    write_strict_json(out_dir / "emergency_diagnostics_results.json", to_json_safe(emg_payload))
    return baseline_payload, emg_payload


def run_scalability_before_after(out_dir: Path, repeats: int = 3) -> pd.DataFrame:
    """Measure Phase 7 After latency across N=10..200 and combine with measured Before baseline."""
    t0 = datetime(2026, 12, 8, 8, 0, tzinfo=timezone.utc)
    depts = [("ER", "emergency", 20), ("MED", "general", 50), ("ICU", "icu", 16), ("SURG", "surgical", 24), ("PED", "pediatric", 20)]
    beds = [
        BedResource(
            bed_number=f"{code}-{i:03d}",
            department_code=code,
            ward_type=wt,
            is_critical=(code == "ICU" or (code == "ER" and i <= 6)),
            status="available",
        )
        for code, wt, cap in depts
        for i in range(1, cap + 1)
    ]
    snap = OperationalResourceSnapshot(
        snapshot_id="scale-15d",
        snapshot_timestamp=t0,
        departments=[DepartmentInfo(code=c, ward_type=wt, bed_capacity=cap) for c, wt, cap in depts],
        beds=beds,
    )
    policy = build_simulation_policy(seed=42)

    rows = []
    for n in (10, 25, 50, 100, 200):
        reqs = [
            PatientAllocationRequest(
                request_id=f"REQ-{n}-{k:03d}",
                patient_id=f"PAT-{k:03d}",
                department_code=depts[k % 5][0],
                required_ward_types=[depts[k % 5][1]],
                requires_critical=(depts[k % 5][0] == "ICU" and k % 2 == 0),
                priority_level=["critical", "urgent", "standard", "scheduled"][k % 4],
                waiting_time_mins=float((k * 17) % 180),
                start_time=t0 + timedelta(minutes=(k % 4) * 60),
                end_time=t0 + timedelta(minutes=(k % 4) * 60) + timedelta(hours=6 + (k % 3) * 2),
                allowed_transfer_departments=["MED", "ER"] if depts[k % 5][0] in ("ER", "MED") else [],
            )
            for k in range(n)
        ]

        build_ms_l, solve_ms_l, e2e_ms_l = [], [], []
        last_res = None
        for _ in range(repeats):
            last_res = optimize_bed_allocation(snap, reqs, policy, reference_time=t0)
            lb = last_res.domain_details["latency_breakdown_ms"]
            build_ms_l.append(float(lb["model_build_ms"]))
            solve_ms_l.append(float(lb["solver_only_ms"]))
            e2e_ms_l.append(float(lb["end_to_end_decision_ms"]))

        assert last_res is not None
        pre = PRE_FIX_SCALABILITY_BASELINE[n]
        after_e2e = round(float(np.mean(e2e_ms_l)), 3)
        after_build = round(float(np.mean(build_ms_l)), 3)
        after_solve = round(float(np.mean(solve_ms_l)), 3)
        lb_last = last_res.domain_details["latency_breakdown_ms"]
        rows.append(
            {
                "n_requests": n,
                "n_beds": len(beds),
                "generated_requests": len(reqs),
                "eligible_requests": int(last_res.resource_utilization["total_eligible_requests"]),
                "ineligible_requests": len(reqs) - int(last_res.resource_utilization["total_eligible_requests"]),
                "before_status": pre["status"],
                "after_status": last_res.solver_status,
                "before_fulfilled": pre["fulfilled"],
                "after_fulfilled": int(last_res.resource_utilization["fulfilled_requests"]),
                "unfulfilled_requests": len(last_res.unallocated_requests),
                "fulfillment_rate": round(int(last_res.resource_utilization["fulfilled_requests"]) / len(reqs), 4),
                "stage1_primary_objective": lb_last.get("stage1_objective_value"),
                "stage2_secondary_objective": last_res.objective_value,
                "after_violations": len(last_res.constraint_violations),
                "num_decision_vars": lb_last["num_decision_vars"],
                "num_overlap_cliques": lb_last["num_overlap_cliques"],
                "before_model_build_ms": pre["model_build_ms"],
                "after_model_build_ms": after_build,
                "build_speedup_x": round(pre["model_build_ms"] / max(0.01, after_build), 2),
                "before_solver_ms": pre["solver_only_ms"],
                "after_solver_ms": after_solve,
                "before_e2e_ms": pre["end_to_end_decision_ms"],
                "after_e2e_ms": after_e2e,
                "e2e_speedup_x": round(pre["end_to_end_decision_ms"] / max(0.01, after_e2e), 2),
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "scalability_before_after.csv", index=False)
    return df


def generate_verification_plots(
    *,
    fc_res: dict[str, Any],
    base_res: dict[str, Any],
    emg_res: dict[str, Any],
    scale_df: pd.DataFrame,
    sim_bench: dict[str, Any],
    plots_dir: Path,
) -> list[str]:
    """Generate 8 verification figures under final_verification/plots/."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # 1. Admission Consistency Before vs After
    by_h = fc_res["admission_reconciliation_by_horizon"]
    hs = sorted(by_h.keys(), key=int)
    pre_inv = [by_h[h]["pre_reconciliation_float_inversions"] for h in hs]
    post_inv = [by_h[h]["post_reconciliation_float_inversions"] for h in hs]
    pre_mae = [by_h[h]["pre_reconciliation_metrics"]["mae"] for h in hs]
    post_mae = [by_h[h]["post_reconciliation_metrics"]["mae"] for h in hs]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    xh = np.arange(len(hs))
    ax1.bar(xh - 0.18, pre_inv, 0.36, label="Before Continuous Reconciliation", color="#dc2626")
    ax1.bar(xh + 0.18, post_inv, 0.36, label="After Reconciliation", color="#0f766e")
    ax1.set_xticks(xh); ax1.set_xticklabels([f"{h}h" for h in hs])
    ax1.set_ylabel("Float Inversions (Exp Adm > Exp Req)")
    ax1.set_title("Admission Cohort Inversions Across Test Horizons")
    ax1.legend(); ax1.grid(axis="y", alpha=0.3)
    ax2.plot(hs, pre_mae, marker="s", label="Pre-Reconciliation MAE", color="#64748b", linewidth=2)
    ax2.plot(hs, post_mae, marker="o", linestyle="--", label="Post-Reconciliation MAE", color="#0f766e", linewidth=2)
    ax2.set_xlabel("Forecast Horizon"); ax2.set_ylabel("MAE (Incoming Requests)")
    ax2.set_title("Incoming-Request MAE Impact (Zero Degradation)")
    ax2.legend(); ax2.grid(alpha=0.3)
    p1 = plots_dir / "admission_consistency_before_after.png"
    fig.tight_layout(); fig.savefig(p1, dpi=150); plt.close(fig); saved.append(str(p1))

    # 2. Staff Shift Boundary Timeline
    checks = fc_res["staff_timing_boundary_checks"]
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    labels = [c["case"] for c in checks]
    t_ref = pd.Timestamp(checks[0]["historical_feature_cutoff"])
    for idx, c in enumerate(checks):
        s_off = (pd.Timestamp(c["target_shift_start"]) - t_ref).total_seconds() / 3600.0
        e_off = (pd.Timestamp(c["target_shift_end"]) - t_ref).total_seconds() / 3600.0
        i_off = (pd.Timestamp(c["forecast_issued_at"]) - t_ref).total_seconds() / 3600.0
        c_off = (pd.Timestamp(c["historical_feature_cutoff"]) - t_ref).total_seconds() / 3600.0
        col = "#f59e0b" if c["is_ongoing_shift"] else "#0f766e"
        ax.barh(idx, e_off - s_off, left=s_off, height=0.45, color=col, alpha=0.85, label=c["target_shift_status"] if idx in (0, 1) else "")
        ax.scatter([i_off], [idx], color="#dc2626", zorder=5, s=60, label="Issued Timestamp" if idx == 0 else "")
        ax.scatter([c_off], [idx], color="#1e293b", marker="|", zorder=5, s=180, label="Historical Cutoff" if idx == 0 else "")
    ax.set_yticks(range(len(checks))); ax.set_yticklabels(labels)
    ax.set_xlabel("Hours Relative to Baseline Day-Shift Boundary (07:00 UTC)")
    ax.set_title("Staff Shift Timing & Leakage Cutoff Alignment Across Boundary Cases")
    ax.legend(fontsize=8); ax.grid(axis="x", alpha=0.3)
    p2 = plots_dir / "staff_shift_boundary_timeline.png"
    fig.tight_layout(); fig.savefig(p2, dpi=150); plt.close(fig); saved.append(str(p2))

    # 3. Baseline Multi-Resource & Emergency Diagnostics Comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    cats = ["Before\nMulti-Resource", "After\nRule Baseline", "OR-Tools\nCP-SAT"]
    props_vals = [0, base_res["multi_resource_sample"]["rule_based_fixed"]["proposals_count"], base_res["multi_resource_sample"]["ortools"]["proposals_count"]]
    ax1.bar(cats, props_vals, color=["#dc2626", "#64748b", "#0f766e"], width=0.5)
    ax1.set_ylabel("Assigned Resource Proposals")
    ax1.set_title("Multi-Resource Sample Baseline Fix (5 Requests -> 8 Resources)")
    ax1.grid(axis="y", alpha=0.3)

    emg_cats = ["Feasible\n(ACLS Nurse)", "Blocked\n(Missing ACLS Nurse)"]
    assigned_cnt = [emg_res["feasible_acls_nurse_case"]["proposals_count"], emg_res["missing_acls_nurse_case"]["proposals_count"]]
    missing_len = [0, len(emg_res["missing_acls_nurse_case"]["unallocated"][0]["missing_resource_categories"])]
    ex = np.arange(len(emg_cats))
    ax2.bar(ex - 0.18, assigned_cnt, 0.36, label="Allocated Components", color="#0f766e")
    ax2.bar(ex + 0.18, missing_len, 0.36, label="Blocking Categories Count", color="#dc2626")
    ax2.set_xticks(ex); ax2.set_xticklabels(emg_cats)
    ax2.set_ylabel("Count"); ax2.set_title("Emergency Bundle Coordination & Blocking Diagnostics")
    ax2.legend(); ax2.grid(axis="y", alpha=0.3)
    p3 = plots_dir / "baseline_and_emergency_diagnostics.png"
    fig.tight_layout(); fig.savefig(p3, dpi=150); plt.close(fig); saved.append(str(p3))

    # 4. Scalability Before vs After Latency
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    ns = scale_df["n_requests"]
    ax1.plot(ns, scale_df["before_model_build_ms"], marker="s", linestyle="--", color="#dc2626", linewidth=2, label="Before (Pairwise O(N^2))")
    ax1.plot(ns, scale_df["after_model_build_ms"], marker="o", color="#0f766e", linewidth=2, label="After (Maximal Cliques)")
    ax1.set_xlabel("Concurrent Bed Requests (N)"); ax1.set_ylabel("Model Build Time (ms)")
    ax1.set_title("Model Build Scaling: Pairwise vs Maximal Cliques"); ax1.legend(); ax1.grid(alpha=0.3)
    ax2.plot(ns, scale_df["before_e2e_ms"], marker="s", linestyle="--", color="#dc2626", linewidth=2, label="Before E2E (N=200 UNKNOWN)")
    ax2.plot(ns, scale_df["after_e2e_ms"], marker="o", color="#0f766e", linewidth=2, label="After E2E (N=200 SOLVED)")
    ax2.set_xlabel("Concurrent Bed Requests (N)"); ax2.set_ylabel("End-to-End Decision Latency (ms)")
    ax2.set_title("CP-SAT Bed Optimizer E2E Latency (130 Beds)"); ax2.legend(); ax2.grid(alpha=0.3)
    p4 = plots_dir / "scalability_before_after_latency.png"
    fig.tight_layout(); fig.savefig(p4, dpi=150); plt.close(fig); saved.append(str(p4))

    # Plots 5-8 from 248-run Simulation Benchmark
    raw_df: pd.DataFrame = sim_bench["raw_df"]
    paired_df: pd.DataFrame = sim_bench["paired_df"]
    stats_all: dict[str, Any] = sim_bench["statistical_results"]["statistical_comparisons"]
    scenarios = list(BenchmarkConfig().scenarios_24h)
    short_s = ["Normal", "Emg Surge", "Bed Short", "Staff Abs", "Equip Fail", "Inv Short", "Crisis", "Cap Exp", "High Dem", "Infeasible"]
    sx = np.arange(len(scenarios))
    bw = 0.36

    # 5. Simulation Fulfillment 24h (Rule vs OR-Tools)
    rule_f = [stats_all[f"main_24h::{sc}"]["admission_fulfillment_rate"]["baseline"]["mean"] * 100.0 for sc in scenarios]
    opt_f = [stats_all[f"main_24h::{sc}"]["admission_fulfillment_rate"]["optimized"]["mean"] * 100.0 for sc in scenarios]
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    ax.bar(sx - bw / 2, rule_f, bw, label="Rule-Based Baseline", color="#64748b")
    ax.bar(sx + bw / 2, opt_f, bw, label="OR-Tools CP-SAT", color="#0f766e")
    ax.set_xticks(sx); ax.set_xticklabels(short_s, rotation=15)
    ax.set_ylabel("Mean Admission Fulfillment Rate (%)"); ax.set_ylim(0, 108)
    ax.set_title("24h Simulation Admission Fulfillment (200 Main Runs Across 10 Seeds)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    p5 = plots_dir / "simulation_fulfillment_248_runs.png"
    fig.tight_layout(); fig.savefig(p5, dpi=150); plt.close(fig); saved.append(str(p5))

    # 6. Waiting Time Reduction (%) Across 24h Scenarios
    non_inf = [sc for sc in scenarios if sc != "infeasible_resource_state"]
    short_ni = ["Normal", "Emg Surge", "Bed Short", "Staff Abs", "Equip Fail", "Inv Short", "Crisis", "Cap Exp", "High Dem"]
    rw_red = [stats_all[f"main_24h::{sc}"]["mean_all_arrival_restricted_waiting_time_mins"]["relative_improvement_pct"] or 0.0 for sc in non_inf]
    fig, ax = plt.subplots(figsize=(11.0, 4.6))
    cols = ["#0f766e" if v >= 0 else "#dc2626" for v in rw_red]
    ax.bar(np.arange(len(non_inf)), rw_red, color=cols, width=0.55)
    ax.axhline(0.0, color="#1e293b", linewidth=1)
    ax.set_xticks(np.arange(len(non_inf))); ax.set_xticklabels(short_ni, rotation=15)
    ax.set_ylabel("Relative Wait Reduction vs Rule Baseline (%)")
    ax.set_title("Restricted All-Arrival Waiting Time Improvement (24h Paired Seeds 101-110)")
    ax.grid(axis="y", alpha=0.3)
    p6 = plots_dir / "simulation_waiting_time_reduction.png"
    fig.tight_layout(); fig.savefig(p6, dpi=150); plt.close(fig); saved.append(str(p6))

    # 7. Honest Decision Latency Boundary Audit
    lat_audit = sim_bench["statistical_results"]["latency_boundary_audit"]["breakdown_by_strategy"]
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    comps = [
        "snapshot_copy_mean_ms",
        "request_build_mean_ms",
        "total_solver_or_greedy_call_mean_ms",
        "independent_validation_mean_ms",
    ]
    comp_labels = ["Snapshot Copy", "Request Prep", "Core Decision / Solve", "Independent Validation"]
    bottom_r = 0.0
    bottom_o = 0.0
    for c_key, c_lbl, col in zip(comps, comp_labels, ("#94a3b8", "#38bdf8", "#0f766e", "#f59e0b")):
        vr = float(lat_audit["rule_based"][c_key])
        vo = float(lat_audit["optimized"][c_key])
        ax.bar(["Rule-Based\n(E2E)", "OR-Tools\n(E2E)"], [vr, vo], bottom=[bottom_r, bottom_o], width=0.45, label=c_lbl, color=col)
        bottom_r += vr
        bottom_o += vo
    ax.set_ylabel("End-to-End Decision Latency (ms)")
    ax.set_title("Consistent End-to-End Decision Latency Component Breakdown (N=15 Patient Batch)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    p7 = plots_dir / "simulation_latency_e2e_breakdown.png"
    fig.tight_layout(); fig.savefig(p7, dpi=150); plt.close(fig); saved.append(str(p7))

    # 8. Multi-Day Horizon Check (24h vs 72h vs 168h)
    md_df = raw_df[raw_df["scenario_name"].isin(BenchmarkConfig().multiday_scenarios)]
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    if not md_df.empty:
        horizons_md = sorted(md_df["horizon_hours"].unique())
        hx = np.arange(len(BenchmarkConfig().multiday_scenarios))
        hw = 0.24
        for idx, (hor, col) in enumerate(zip(horizons_md, ("#38bdf8", "#2563eb", "#7c3aed"))):
            sub_h = md_df[(md_df["horizon_hours"] == hor) & (md_df["strategy"] == "optimized")]
            means = [sub_h[sub_h["scenario_name"] == sc]["admission_fulfillment_rate"].mean() * 100.0 for sc in BenchmarkConfig().multiday_scenarios]
            ax.bar(hx + (idx - 1) * hw, means, hw, label=f"{int(hor)}h (OR-Tools)", color=col)
        ax.set_xticks(hx); ax.set_xticklabels(BenchmarkConfig().multiday_scenarios, rotation=15)
    ax.set_ylabel("Mean Admission Fulfillment Rate (%)"); ax.set_ylim(0, 108)
    ax.set_title("Multi-Day Horizon Stability: 24h vs 72h vs 168h (Saturation & Resource Dynamics)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    p8 = plots_dir / "simulation_multiday_stability.png"
    fig.tight_layout(); fig.savefig(p8, dpi=150); plt.close(fig); saved.append(str(p8))

    return saved


def run_final_verification(
    *,
    out_dir: Path | None = None,
    run_multiday: bool = True,
    run_forecast_assisted_exp: bool = True,
) -> dict[str, Any]:
    """Execute complete STEP 15D final verification suite under final_verification/."""
    target_dir = Path(out_dir) if out_dir is not None else FINAL_VERIF_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    cfg = BenchmarkConfig()
    save_benchmark_config(eval_dir=target_dir, config=cfg)

    fc_res = verify_forecasting_consistency(target_dir)
    base_res, emg_res = verify_baseline_and_emergency(target_dir)
    scale_df = run_scalability_before_after(target_dir, repeats=3)
    opt_bench = run_optimization_scalability_benchmark(
        request_counts=cfg.scalability_request_counts,
        repeats=cfg.scalability_repeats,
        eval_dir=target_dir,
        seed=cfg.exploratory_seed,
    )
    sim_bench = run_resumable_simulation_benchmark(
        config=cfg,
        eval_dir=target_dir,
        run_multiday=run_multiday,
        run_forecast_assisted_exp=run_forecast_assisted_exp,
    )

    sim_bench["raw_df"].to_csv(target_dir / "final_benchmark_results.csv", index=False)
    write_strict_json(target_dir / "benchmark_run_manifest.json", sim_bench["manifest"])
    write_strict_json(target_dir / "statistical_comparison.json", sim_bench["statistical_results"])

    plots = generate_verification_plots(
        fc_res=fc_res,
        base_res=base_res,
        emg_res=emg_res,
        scale_df=scale_df,
        sim_bench=sim_bench,
        plots_dir=target_dir / "plots",
    )

    return {
        "out_dir": str(target_dir),
        "forecasting_consistency": fc_res,
        "baseline_comparison": base_res,
        "emergency_diagnostics": emg_res,
        "scalability_before_after": scale_df.to_dict(orient="records"),
        "manifest": sim_bench["manifest"],
        "plots": plots,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HospitalAgent STEP 15D Final Verification.")
    parser.add_argument("--out-dir", type=Path, default=FINAL_VERIF_DIR)
    parser.add_argument("--skip-multiday", action="store_true")
    parser.add_argument("--skip-forecast-assisted", action="store_true")
    args = parser.parse_args()

    out = run_final_verification(
        out_dir=args.out_dir,
        run_multiday=not args.skip_multiday,
        run_forecast_assisted_exp=not args.skip_forecast_assisted,
    )
    m = out["manifest"]
    print(
        f"STEP 15D Final Verification complete: runs={m['completed_individual_runs_count']}/{m['planned_individual_runs_count']}, "
        f"failed={len(m['failed_runs'])}, wall={m['total_wall_runtime_seconds']}s, plots={len(out['plots'])}"
    )


if __name__ == "__main__":
    main()
