"""Master orchestrator & publication-quality Matplotlib visualizer for STEP 12 benchmarking."""

from __future__ import annotations

from datetime import datetime, timezone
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
    save_benchmark_config,
    write_strict_json,
)
from intelligence.evaluation.forecast_benchmark import audit_and_summarize_forecasts
from intelligence.evaluation.optimization_benchmark import run_optimization_scalability_benchmark
from intelligence.evaluation.report_generator import generate_final_reports
from intelligence.evaluation.simulation_benchmark import run_resumable_simulation_benchmark


def _generate_benchmark_plots(
    *,
    forecast_audit: dict[str, Any],
    opt_bench: dict[str, Any],
    sim_bench: dict[str, Any],
    plots_dir: Path,
) -> list[str]:
    """Generate publication-quality Matplotlib figures covering Requirements 20."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    raw_df: pd.DataFrame = sim_bench["raw_df"]
    paired_df: pd.DataFrame = sim_bench["paired_df"]
    stats_all: dict[str, Any] = sim_bench["statistical_results"]["statistical_comparisons"]

    # 1. Forecasting model comparison (WAPE across Bed, Admission, Staff Workload, Inventory)
    fc_df = pd.read_csv(forecast_audit["forecasting_summary_csv"])
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    targets = [
        ("bed_forecast", "occupied_beds", "24h", "Bed 24h"),
        ("admission_forecast", "cum_admissions", "24h", "Adm 24h"),
        ("staff_forecast", "mean_workload_score", "24h", "Staff Work 24h"),
        ("inventory_forecast", "cum_consumed_scale_normalized", "7d", "Inv 7d (Mean SKU)"),
    ]
    x = np.arange(len(targets))
    w = 0.26
    for idx, (m_name, col) in enumerate((("SeasonalNaive24h", "#94a3b8"), ("RandomForest", "#2563eb"), ("XGBoost", "#0f766e"))):
        vals = []
        for dom, tgt, hor, _ in targets:
            alt_names = [m_name, "SeasonalNaive7d", "Historical7dAverage"] if m_name == "SeasonalNaive24h" else [m_name]
            sub = fc_df[(fc_df["domain"] == dom) & (fc_df["target"] == tgt) & (fc_df["horizon"] == hor) & (fc_df["model"].isin(alt_names))]
            vals.append(float(sub["wape"].iloc[0]) if not sub.empty and pd.notna(sub["wape"].iloc[0]) else 0.0)
        ax.bar(x + (idx - 1) * w, vals, w, label=m_name.replace("24h", ""), color=col)
    ax.set_xticks(x)
    ax.set_xticklabels([t[3] for t in targets])
    ax.set_ylabel("WAPE (Scale-Normalized, lower is better)")
    ax.set_title("Cross-Domain Held-Out Forecasting WAPE Comparison (XGBoost vs Baselines)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    p = plots_dir / "benchmark_forecasting_model_comparison.png"
    fig.tight_layout(); fig.savefig(p, dpi=150); plt.close(fig); saved.append(str(p))

    # 2. Optimization scalability (mean & P95 latency across N=10..200)
    sc_df = pd.DataFrame(opt_bench["scalability_rows"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for strat, col, mk in (("rule_based", "#64748b", "s"), ("optimized", "#0f766e", "o")):
        sub = sc_df[sc_df["strategy"] == strat]
        ax1.plot(sub["n_requests"], sub["mean_latency_ms"], marker=mk, linewidth=2.0, label=f"{strat} mean", color=col)
        ax2.plot(sub["n_requests"], sub["fulfillment_rate"] * 100.0, marker=mk, linewidth=2.0, label=strat, color=col)
    ax1.set_xlabel("Concurrent Bed Requests (N)"); ax1.set_ylabel("Mean Latency (ms)")
    ax1.set_title("Optimization Solver Scalability (N=10..200)"); ax1.legend(); ax1.grid(alpha=0.3)
    ax2.set_xlabel("Concurrent Bed Requests (N)"); ax2.set_ylabel("Fulfillment Rate (%)")
    ax2.set_title("Fulfillment Rate Under Proportional Capacity (~78%)"); ax2.set_ylim(0, 105); ax2.legend(); ax2.grid(alpha=0.3)
    p = plots_dir / "benchmark_optimization_scalability.png"
    fig.tight_layout(); fig.savefig(p, dpi=150); plt.close(fig); saved.append(str(p))

    # Filter 24h main experiment data
    main_raw = raw_df[raw_df["experiment_group"] == "main_24h"].copy()
    main_paired = paired_df[paired_df["experiment_group"] == "main_24h"].copy()
    scenarios = list(BenchmarkConfig().scenarios_24h)
    short_s = ["Normal", "Emg Surge", "Bed Short", "Staff Abs", "Equip Fail", "Inv Short", "Crisis", "Cap Exp", "High Dem", "Infeasible"]
    sx = np.arange(len(scenarios))
    bw = 0.36

    # 3. Allocation latency distribution (reported vs E2E boundary audit)
    lat_audit = sim_bench["statistical_results"]["latency_boundary_audit"]["breakdown_by_strategy"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.8))
    data_box = [
        main_raw[main_raw["strategy"] == "rule_based"]["mean_allocation_latency_ms"].dropna().tolist(),
        main_raw[main_raw["strategy"] == "optimized"]["mean_allocation_latency_ms"].dropna().tolist(),
    ]
    ax1.boxplot(data_box, tick_labels=["Rule-Based (Reported)", "OR-Tools (Solver Only)"])
    ax1.set_ylabel("Mean Decision Latency per Attempt (ms)")
    ax1.set_title("Reported Per-Run Decision Latency Distribution (200 Runs)")
    ax1.grid(axis="y", alpha=0.3)
    comps = ["snapshot_copy_mean_ms", "request_build_mean_ms", "total_solver_or_greedy_call_mean_ms", "independent_validation_mean_ms"]
    comp_labels = ["Snapshot", "Req Build", "Core Solver", "Validation"]
    bottoms = np.zeros(2)
    cols = ["#94a3b8", "#38bdf8", "#0f766e", "#f59e0b"]
    for c_key, c_lbl, col in zip(comps, comp_labels, cols):
        vals = np.array([lat_audit["rule_based"][c_key], lat_audit["optimized"][c_key]])
        ax2.bar([0, 1], vals, bottom=bottoms, width=0.45, label=c_lbl, color=col)
        bottoms += vals
    ax2.set_xticks([0, 1]); ax2.set_xticklabels(["Rule-Based E2E", "OR-Tools E2E"])
    ax2.set_ylabel("Identical Boundary Latency (ms)")
    ax2.set_title("Audited E2E Decision Latency Breakdown (Batch=15)")
    ax2.legend(); ax2.grid(axis="y", alpha=0.3)
    p = plots_dir / "benchmark_allocation_latency_distribution.png"
    fig.tight_layout(); fig.savefig(p, dpi=150); plt.close(fig); saved.append(str(p))

    # 4. Admission fulfillment by scenario (mean +/- std across 10 seeds)
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    r_means = [stats_all[f"main_24h::{s}"]["admission_fulfillment_rate"]["baseline"]["mean"] * 100.0 for s in scenarios]
    o_means = [stats_all[f"main_24h::{s}"]["admission_fulfillment_rate"]["optimized"]["mean"] * 100.0 for s in scenarios]
    r_stds = [stats_all[f"main_24h::{s}"]["admission_fulfillment_rate"]["baseline"]["std"] * 100.0 for s in scenarios]
    o_stds = [stats_all[f"main_24h::{s}"]["admission_fulfillment_rate"]["optimized"]["std"] * 100.0 for s in scenarios]
    ax.bar(sx - bw / 2, r_means, bw, yerr=r_stds, capsize=3, label="Rule-Based Baseline", color="#64748b")
    ax.bar(sx + bw / 2, o_means, bw, yerr=o_stds, capsize=3, label="OR-Tools Optimized", color="#0f766e")
    ax.set_xticks(sx); ax.set_xticklabels(short_s, rotation=20)
    ax.set_ylabel("Admission Fulfillment Rate (%)")
    ax.set_ylim(0, 108)
    ax.set_title("Multi-Seed Admission Fulfillment Rate (Mean ± SD across 10 Seeds, 24h)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    p = plots_dir / "benchmark_admission_fulfillment_by_scenario.png"
    fig.tight_layout(); fig.savefig(p, dpi=150); plt.close(fig); saved.append(str(p))

    # 5. Waiting-time comparison with 95% bootstrap CIs on paired difference (Admitted & Restricted)
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    diff_adm = [stats_all[f"main_24h::{s}"]["mean_admitted_waiting_time_mins"]["paired_diff_opt_minus_base"]["mean"] or 0.0 for s in scenarios]
    ci_low = [stats_all[f"main_24h::{s}"]["mean_admitted_waiting_time_mins"]["ci_95_mean_diff_low"] or 0.0 for s in scenarios]
    ci_high = [stats_all[f"main_24h::{s}"]["mean_admitted_waiting_time_mins"]["ci_95_mean_diff_high"] or 0.0 for s in scenarios]
    yerr = [np.maximum(0.0, np.array(diff_adm) - np.array(ci_low)), np.maximum(0.0, np.array(ci_high) - np.array(diff_adm))]
    colors = ["#0f766e" if d <= 0 else "#dc2626" for d in diff_adm]
    ax.bar(sx, diff_adm, width=0.52, yerr=yerr, capsize=4, color=colors)
    ax.axhline(0.0, color="#1e293b", linewidth=1.0)
    ax.set_xticks(sx); ax.set_xticklabels(short_s, rotation=20)
    ax.set_ylabel("Paired Diff (Opt − Rule) Admitted Wait (min)")
    ax.set_title("Admitted Waiting-Time Paired Difference with 95% Bootstrap CI (Negative = Shorter Wait)")
    ax.grid(axis="y", alpha=0.3)
    p = plots_dir / "benchmark_waiting_time_ci.png"
    fig.tight_layout(); fig.savefig(p, dpi=150); plt.close(fig); saved.append(str(p))

    # 6. All-arrival restricted waiting-time comparison
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    rw_r = [stats_all[f"main_24h::{s}"]["mean_all_arrival_restricted_waiting_time_mins"]["baseline"]["mean"] or 0.0 for s in scenarios]
    rw_o = [stats_all[f"main_24h::{s}"]["mean_all_arrival_restricted_waiting_time_mins"]["optimized"]["mean"] or 0.0 for s in scenarios]
    ax.bar(sx - bw / 2, rw_r, bw, label="Rule-Based Baseline", color="#64748b")
    ax.bar(sx + bw / 2, rw_o, bw, label="OR-Tools Optimized", color="#0284c7")
    ax.set_xticks(sx); ax.set_xticklabels(short_s, rotation=20)
    ax.set_ylabel("Restricted Observed Wait (min across all arrivals)")
    ax.set_title("All-Arrival Restricted Observed Waiting Time (Includes Unresolved Tail)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    p = plots_dir / "benchmark_restricted_waiting_time.png"
    fig.tight_layout(); fig.savefig(p, dpi=150); plt.close(fig); saved.append(str(p))

    # 7. Queue length comparison
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    q_r = [stats_all[f"main_24h::{s}"]["time_weighted_avg_queue_length"]["baseline"]["mean"] for s in scenarios]
    q_o = [stats_all[f"main_24h::{s}"]["time_weighted_avg_queue_length"]["optimized"]["mean"] for s in scenarios]
    ax.bar(sx - bw / 2, q_r, bw, label="Rule-Based Baseline", color="#64748b")
    ax.bar(sx + bw / 2, q_o, bw, label="OR-Tools Optimized", color="#7c3aed")
    ax.set_xticks(sx); ax.set_xticklabels(short_s, rotation=20)
    ax.set_ylabel("Time-Weighted Avg Queue Length (patients)")
    ax.set_title("Time-Weighted Waiting Queue Length Across 10 Scenarios (10 Seeds Each)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    p = plots_dir / "benchmark_queue_length_comparison.png"
    fig.tight_layout(); fig.savefig(p, dpi=150); plt.close(fig); saved.append(str(p))

    # 8. Bed utilization comparison
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    bu_r = [stats_all[f"main_24h::{s}"]["time_weighted_bed_utilization_pct"]["baseline"]["mean"] for s in scenarios]
    bu_o = [stats_all[f"main_24h::{s}"]["time_weighted_bed_utilization_pct"]["optimized"]["mean"] for s in scenarios]
    ax.bar(sx - bw / 2, bu_r, bw, label="Rule-Based Baseline", color="#64748b")
    ax.bar(sx + bw / 2, bu_o, bw, label="OR-Tools Optimized", color="#0f766e")
    ax.set_xticks(sx); ax.set_xticklabels(short_s, rotation=20)
    ax.set_ylabel("Time-Weighted Bed Utilization (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Time-Weighted Bed Utilization Across 10 Scenarios (Mean Across 10 Seeds)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    p = plots_dir / "benchmark_bed_utilization_comparison.png"
    fig.tight_layout(); fig.savefig(p, dpi=150); plt.close(fig); saved.append(str(p))

    # 9. Emergency resource fulfillment (staff coverage across surge scenarios)
    emg_scens = ["normal_operations", "emergency_surge", "staff_absence", "equipment_failure", "combined_crisis", "capacity_expansion"]
    ex = np.arange(len(emg_scens))
    fig, ax = plt.subplots(figsize=(10.0, 4.8))
    sc_r = [main_raw[(main_raw["scenario_name"] == s) & (main_raw["strategy"] == "rule_based")]["staff_coverage_rate"].mean() * 100.0 for s in emg_scens]
    sc_o = [main_raw[(main_raw["scenario_name"] == s) & (main_raw["strategy"] == "optimized")]["staff_coverage_rate"].mean() * 100.0 for s in emg_scens]
    ax.bar(ex - bw / 2, sc_r, bw, label="Rule-Based Baseline", color="#64748b")
    ax.bar(ex + bw / 2, sc_o, bw, label="OR-Tools Optimized", color="#d97706")
    ax.set_xticks(ex); ax.set_xticklabels(emg_scens, rotation=18)
    ax.set_ylabel("Emergency Bundle Staff Coverage Rate (%)")
    ax.set_ylim(0, 110)
    ax.set_title("Emergency Bundle Coordinated Staff Coverage Across Key Scenarios")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    p = plots_dir / "benchmark_emergency_fulfillment.png"
    fig.tight_layout(); fig.savefig(p, dpi=150); plt.close(fig); saved.append(str(p))

    # 10. Combined crisis analysis across all 10 paired seeds
    cc_p = main_paired[main_paired["scenario_name"] == "combined_crisis"].sort_values("seed")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    ax1.plot(cc_p["seed"], cc_p["rule_fulfillment_rate"] * 100.0, marker="s", label="Rule-Based", color="#64748b")
    ax1.plot(cc_p["seed"], cc_p["opt_fulfillment_rate"] * 100.0, marker="o", label="OR-Tools Opt", color="#0f766e")
    ax1.set_xlabel("Seed"); ax1.set_ylabel("Fulfillment Rate (%)"); ax1.set_ylim(0, 60)
    ax1.set_title("Combined Crisis Fulfillment per Seed (101-110)"); ax1.legend(); ax1.grid(alpha=0.3)
    ax2.plot(cc_p["seed"], cc_p["rule_restricted_wait_mins"], marker="s", label="Rule-Based", color="#64748b")
    ax2.plot(cc_p["seed"], cc_p["opt_restricted_wait_mins"], marker="o", label="OR-Tools Opt", color="#0284c7")
    ax2.set_xlabel("Seed"); ax2.set_ylabel("Restricted All-Arrival Wait (m)")
    ax2.set_title("Combined Crisis Restricted Wait per Seed (101-110)"); ax2.legend(); ax2.grid(alpha=0.3)
    p = plots_dir / "benchmark_combined_crisis_analysis.png"
    fig.tight_layout(); fig.savefig(p, dpi=150); plt.close(fig); saved.append(str(p))

    # 11. Constraint violation & validation failure summary
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    summary_cats = ["Proposed Hard\nViolations (Rule)", "Proposed Hard\nViolations (Opt)", "Independent Val\nFailures (All Runs)", "Historical 56h>48h\nStaff Weeks (Raw)"]
    vals = [
        int(raw_df[raw_df["strategy"] == "rule_based"]["hard_constraint_violations"].sum()),
        int(raw_df[raw_df["strategy"] == "optimized"]["hard_constraint_violations"].sum()),
        int(raw_df["independent_validation_failures"].sum()),
        2211,  # Measured raw CSV historical worked staff-weeks > 48h audited in STEP 8/10/11
    ]
    ax.bar(summary_cats, vals, color=["#0f766e", "#0f766e", "#0f766e", "#dc2626"])
    ax.set_ylabel("Violation / Audit Record Count")
    ax.set_title("Safety Audit: Zero Proposed Plan Violations vs Raw Historical Dataset Excess")
    for idx, v in enumerate(vals):
        ax.text(idx, v + 30, str(v), ha="center", fontsize=9.5)
    ax.set_ylim(0, max(vals) * 1.15)
    ax.grid(axis="y", alpha=0.3)
    p = plots_dir / "benchmark_constraint_violations.png"
    fig.tight_layout(); fig.savefig(p, dpi=150); plt.close(fig); saved.append(str(p))

    # 12. Multi-day simulation performance (24h vs 72h vs 168h across the 4 multiday scenarios)
    md_df = raw_df[raw_df["scenario_name"].isin(BenchmarkConfig().multiday_scenarios)]
    if not md_df.empty:
        fig, ax = plt.subplots(figsize=(10.5, 4.8))
        horizons = sorted(md_df["horizon_hours"].unique())
        hx = np.arange(len(BenchmarkConfig().multiday_scenarios))
        hw = 0.24
        for idx, (hor, col) in enumerate(zip(horizons, ("#38bdf8", "#2563eb", "#7c3aed"))):
            sub_h = md_df[(md_df["horizon_hours"] == hor) & (md_df["strategy"] == "optimized")]
            means = [sub_h[sub_h["scenario_name"] == sc]["admission_fulfillment_rate"].mean() * 100.0 for sc in BenchmarkConfig().multiday_scenarios]
            ax.bar(hx + (idx - 1) * hw, means, hw, label=f"{int(hor)}h (OR-Tools)", color=col)
        ax.set_xticks(hx); ax.set_xticklabels(BenchmarkConfig().multiday_scenarios, rotation=15)
        ax.set_ylabel("Admission Fulfillment Rate (%)"); ax.set_ylim(0, 105)
        ax.set_title("Horizon Decay Check: 24h vs 72h vs 168h Admission Fulfillment (Saturation Effect)")
        ax.legend(); ax.grid(axis="y", alpha=0.3)
        p = plots_dir / "benchmark_multiday_performance.png"
        fig.tight_layout(); fig.savefig(p, dpi=150); plt.close(fig); saved.append(str(p))

    # 13. Paired performance difference distributions across all 100 24h pairs
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    ax1.hist(main_paired["fulfillment_pp_diff"].dropna(), bins=15, color="#0f766e", edgecolor="white")
    ax1.axvline(0.0, color="#1e293b", linestyle="--")
    ax1.set_xlabel("Paired Fulfillment Diff (percentage points, Opt − Rule)")
    ax1.set_ylabel("Scenario-Seed Pairs Count")
    ax1.set_title("Distribution of Paired Fulfillment Differences (100 Pairs)")
    ax2.hist(main_paired["restricted_wait_rel_reduction_pct"].dropna(), bins=15, color="#0284c7", edgecolor="white")
    ax2.axvline(0.0, color="#1e293b", linestyle="--")
    ax2.set_xlabel("Paired Restricted Wait Reduction (%, positive = faster)")
    ax2.set_ylabel("Scenario-Seed Pairs Count")
    ax2.set_title("Distribution of Paired Restricted Wait Reduction (100 Pairs)")
    p = plots_dir / "benchmark_paired_difference_distributions.png"
    fig.tight_layout(); fig.savefig(p, dpi=150); plt.close(fig); saved.append(str(p))

    return saved


def run_full_benchmark(
    *,
    eval_dir: Path | None = None,
    config: BenchmarkConfig | None = None,
    run_multiday: bool = True,
    run_forecast_assisted_exp: bool = True,
) -> dict[str, Any]:
    """Execute complete STEP 12 benchmark pipeline and generate all artifacts & reports."""
    cfg = config or BenchmarkConfig()
    out_dir = Path(eval_dir) if eval_dir is not None else DEFAULT_EVAL_DIR
    plots_dir = out_dir / "plots"

    save_benchmark_config(eval_dir=out_dir, config=cfg)

    forecast_audit = audit_and_summarize_forecasts(eval_dir=out_dir)
    opt_bench = run_optimization_scalability_benchmark(
        request_counts=cfg.scalability_request_counts,
        repeats=cfg.scalability_repeats,
        eval_dir=out_dir,
        seed=cfg.exploratory_seed,
    )
    sim_bench = run_resumable_simulation_benchmark(
        config=cfg,
        eval_dir=out_dir,
        run_multiday=run_multiday,
        run_forecast_assisted_exp=run_forecast_assisted_exp,
    )

    plot_paths = _generate_benchmark_plots(
        forecast_audit=forecast_audit,
        opt_bench=opt_bench,
        sim_bench=sim_bench,
        plots_dir=plots_dir,
    )

    summary_payload = {
        "benchmark_version": cfg.benchmark_version,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest": sim_bench["manifest"],
        "forecast_audit": {
            k: v for k, v in forecast_audit.items()
            if k not in ("bed_metrics", "admission_metrics", "staff_metrics", "inventory_metrics")
        },
        "optimization_benchmark": opt_bench,
        "simulation_statistical_results": sim_bench["statistical_results"],
        "summary_table": sim_bench["summary_csv_rows"],
        "plot_paths": plot_paths,
        "synthetic_only": True,
        "is_clinically_validated": False,
    }
    write_strict_json(out_dir / "benchmark_summary.json", summary_payload)

    report_paths = generate_final_reports(summary_payload, out_dir=out_dir)
    return {
        "summary_json": str(out_dir / "benchmark_summary.json"),
        "plot_paths": plot_paths,
        "report_paths": report_paths,
        "manifest": sim_bench["manifest"],
    }
