"""Simulation scenario evaluation, 7-day comparison, and Matplotlib plots (STEP 11).

Runs paired rule_based vs optimized strategies across all 10 deterministic scenarios
at 24h, plus 72h and 7-day (168h) multi-day benchmarks, verifying exact reproducibility
and generating:
- ``intelligence/evaluation/simulation_metrics.json``
- ``intelligence/evaluation/simulation_report.md``
- ``intelligence/evaluation/simulation_scenario_comparison.csv``
- 11 Matplotlib evaluation plots under ``intelligence/evaluation/plots/``

Usage:
    python -m intelligence.evaluation.simulation_evaluation
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from intelligence.evaluation.bed_forecast_evaluation import DEFAULT_EVAL_DIR
from intelligence.optimization.solver_utils import to_json_safe
from intelligence.simulation.hospital_environment import load_raw_simulation_tables
from intelligence.simulation.scenario_config import get_scenario_registry
from intelligence.simulation.scenarios import compare_allocation_strategies


def run_simulation_evaluation(
    eval_dir: Path | None = None,
    *,
    seed: int = 42,
    generate_plots: bool = True,
    include_7day: bool = True,
) -> dict[str, Any]:
    """Execute paired 24h (all 10 scenarios), 72h, and 7-day benchmarks and generate artifacts."""
    out_dir = Path(eval_dir) if eval_dir is not None else DEFAULT_EVAL_DIR
    plots_dir = out_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    if generate_plots:
        plots_dir.mkdir(parents=True, exist_ok=True)

    tables, dataset_fp = load_raw_simulation_tables()
    scenario_names = list(get_scenario_registry(duration_hours=24.0).keys())

    paired_24h: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []

    for idx, name in enumerate(scenario_names):
        comp = compare_allocation_strategies(
            name,
            duration_hours=24.0,
            random_seed=seed,
            tables=tables,
            dataset_fingerprint=dataset_fp,
            verify_reproducibility=(idx == 0),
        )
        paired_24h[name] = comp
        for strat_label, res in (("rule_based", comp.rule_based_result), ("optimized", comp.optimized_result)):
            m = res.metrics
            csv_rows.append(
                {
                    "horizon_hours": 24.0,
                    "scenario_name": name,
                    "allocation_strategy": strat_label,
                    "incoming_requests": m.total_incoming_requests,
                    "admitted_patients": m.admitted_patients,
                    "completed_journeys": m.completed_patient_journeys,
                    "waiting_at_end": m.patients_waiting_at_end,
                    "immediate_admission_rate": m.immediate_admission_rate,
                    "admission_fulfillment_rate": m.admission_fulfillment_rate,
                    "mean_admitted_wait_mins": m.mean_admitted_waiting_time_mins,
                    "p95_admitted_wait_mins": m.p95_admitted_waiting_time_mins,
                    "mean_censored_wait_mins": m.mean_waiting_censored_elapsed_mins,
                    "time_weighted_avg_queue": m.time_weighted_avg_queue_length,
                    "max_queue_length": m.max_queue_length,
                    "time_weighted_bed_util_pct": m.time_weighted_bed_utilization_pct,
                    "staff_coverage_rate": m.staff_coverage_rate,
                    "time_weighted_eq_util_pct": m.time_weighted_equipment_utilization_pct,
                    "equipment_failures": m.equipment_failures_count,
                    "equipment_downtime_mins": m.equipment_total_downtime_mins,
                    "transfers": m.resource_transfer_count,
                    "inventory_stockouts": m.inventory_stockout_count,
                    "mean_solver_latency_ms": m.mean_allocation_latency_ms,
                    "simulation_wall_ms": res.execution_time_ms,
                    "hard_constraint_violations": m.hard_constraint_violations,
                }
            )

    # Multi-day runs: 72h normal_operations + 7-day (168h) prolonged_high_demand
    multiday_results: dict[str, Any] = {}
    if include_7day:
        comp_72h = compare_allocation_strategies(
            "normal_operations",
            duration_hours=72.0,
            random_seed=seed,
            tables=tables,
            dataset_fingerprint=dataset_fp,
        )
        comp_7d = compare_allocation_strategies(
            "prolonged_high_demand",
            duration_hours=168.0,
            random_seed=seed,
            tables=tables,
            dataset_fingerprint=dataset_fp,
            allocation_batch_mins=15.0,
        )
        multiday_results = {
            "normal_operations_72h": comp_72h,
            "prolonged_high_demand_168h": comp_7d,
        }
        for tag, comp_m in (("normal_operations_72h", comp_72h), ("prolonged_high_demand_168h", comp_7d)):
            for strat_label, res in (("rule_based", comp_m.rule_based_result), ("optimized", comp_m.optimized_result)):
                m = res.metrics
                csv_rows.append(
                    {
                        "horizon_hours": res.simulation_duration_hours,
                        "scenario_name": tag,
                        "allocation_strategy": strat_label,
                        "incoming_requests": m.total_incoming_requests,
                        "admitted_patients": m.admitted_patients,
                        "completed_journeys": m.completed_patient_journeys,
                        "waiting_at_end": m.patients_waiting_at_end,
                        "immediate_admission_rate": m.immediate_admission_rate,
                        "admission_fulfillment_rate": m.admission_fulfillment_rate,
                        "mean_admitted_wait_mins": m.mean_admitted_waiting_time_mins,
                        "p95_admitted_wait_mins": m.p95_admitted_waiting_time_mins,
                        "mean_censored_wait_mins": m.mean_waiting_censored_elapsed_mins,
                        "time_weighted_avg_queue": m.time_weighted_avg_queue_length,
                        "max_queue_length": m.max_queue_length,
                        "time_weighted_bed_util_pct": m.time_weighted_bed_utilization_pct,
                        "staff_coverage_rate": m.staff_coverage_rate,
                        "time_weighted_eq_util_pct": m.time_weighted_equipment_utilization_pct,
                        "equipment_failures": m.equipment_failures_count,
                        "equipment_downtime_mins": m.equipment_total_downtime_mins,
                        "transfers": m.resource_transfer_count,
                        "inventory_stockouts": m.inventory_stockout_count,
                        "mean_solver_latency_ms": m.mean_allocation_latency_ms,
                        "simulation_wall_ms": res.execution_time_ms,
                        "hard_constraint_violations": m.hard_constraint_violations,
                    }
                )

    comp_df = pd.DataFrame(csv_rows)
    csv_path = out_dir / "simulation_scenario_comparison.csv"
    comp_df.to_csv(csv_path, index=False)

    plot_paths: list[str] = []
    if generate_plots:
        plot_paths = _generate_simulation_plots(paired_24h, multiday_results, plots_dir)

    summary = {
        "evaluation_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": seed,
        "input_dataset_fingerprint": dataset_fp,
        "synthetic_only": True,
        "is_clinically_validated": False,
        "reproducibility_verified_normal_24h": paired_24h["normal_operations"].reproducibility_verified,
        "scenarios_24h": {
            name: {
                "exogenous_trace_fingerprint": c.exogenous_trace_fingerprint,
                "comparison_summary": c.comparison_summary,
                "rule_based": c.rule_based_result.metrics.model_dump(),
                "optimized": c.optimized_result.metrics.model_dump(),
                "rule_wall_ms": c.rule_based_result.execution_time_ms,
                "opt_wall_ms": c.optimized_result.execution_time_ms,
                "inventory_by_sku_opt": c.optimized_result.resource_metrics["inventory_by_sku"],
            }
            for name, c in paired_24h.items()
        },
        "multiday_benchmarks": {
            tag: {
                "duration_hours": c.simulation_duration_hours,
                "exogenous_trace_fingerprint": c.exogenous_trace_fingerprint,
                "comparison_summary": c.comparison_summary,
                "rule_based": c.rule_based_result.metrics.model_dump(),
                "optimized": c.optimized_result.metrics.model_dump(),
                "rule_wall_ms": c.rule_based_result.execution_time_ms,
                "opt_wall_ms": c.optimized_result.execution_time_ms,
            }
            for tag, c in multiday_results.items()
        },
        "plot_paths": plot_paths,
        "csv_path": str(csv_path),
    }

    (out_dir / "simulation_metrics.json").write_text(
        json.dumps(to_json_safe(summary), indent=2),
        encoding="utf-8",
    )
    _write_markdown_report(summary, out_dir / "simulation_report.md")
    return summary


def _generate_simulation_plots(
    paired_24h: dict[str, Any],
    multiday: dict[str, Any],
    plots_dir: Path,
) -> list[str]:
    names = list(paired_24h.keys())
    short_labels = [
        "Normal", "Emg Surge", "Bed Short", "Staff Abs", "Equip Fail",
        "Inv Short", "Crisis", "Cap Exp", "High Dem", "Infeasible",
    ]
    x = np.arange(len(names))
    w = 0.36
    saved: list[str] = []

    def _bar_pair(metric_attr: str, title: str, ylabel: str, filename: str, scale: float = 1.0, ylim: tuple[float, float] | None = None) -> None:
        r_vals = [(getattr(paired_24h[n].rule_based_result.metrics, metric_attr) or 0.0) * scale for n in names]
        o_vals = [(getattr(paired_24h[n].optimized_result.metrics, metric_attr) or 0.0) * scale for n in names]
        fig, ax = plt.subplots(figsize=(11.5, 4.8))
        ax.bar(x - w / 2, r_vals, w, label="Rule-Based Baseline", color="#64748b")
        ax.bar(x + w / 2, o_vals, w, label="OR-Tools Optimized", color="#0f766e")
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, rotation=20)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if ylim:
            ax.set_ylim(*ylim)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        path = plots_dir / filename
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        saved.append(str(path))

    # 1. Patient waiting-time comparison
    _bar_pair("mean_admitted_waiting_time_mins", "Admitted Patient Mean Waiting Time Across Scenarios (24h)", "Mean Wait (minutes)", "simulation_waiting_time_comparison.png")
    # 4. Bed utilization comparison
    _bar_pair("time_weighted_bed_utilization_pct", "Time-Weighted Bed Utilization Across Scenarios (24h)", "Utilization (%)", "simulation_bed_utilization_comparison.png", ylim=(0, 108))
    # 5. Staff coverage comparison
    _bar_pair("staff_coverage_rate", "Emergency Staff Bundle Coverage Rate Across Scenarios (24h)", "Coverage (%)", "simulation_staff_coverage_comparison.png", scale=100.0, ylim=(0, 110))
    # 6. Equipment utilization comparison
    _bar_pair("time_weighted_equipment_utilization_pct", "Time-Weighted Equipment Utilization Across Scenarios (24h)", "Utilization (%)", "simulation_equipment_utilization_comparison.png", ylim=(0, 100))
    # 8. Admission fulfillment comparison
    _bar_pair("admission_fulfillment_rate", "Admission Fulfillment Rate Across Scenarios (24h)", "Fulfillment Rate (%)", "simulation_admission_fulfillment_comparison.png", scale=100.0, ylim=(0, 110))
    # 9. Resource transfer comparison
    _bar_pair("resource_transfer_count", "Cross-Department Resource Transfers Across Scenarios (24h)", "Transfers (count)", "simulation_resource_transfer_comparison.png")
    # 10. Allocation latency comparison
    _bar_pair("mean_allocation_latency_ms", "Mean Solver / Baseline Allocation Latency (24h)", "Latency (ms)", "simulation_allocation_latency_comparison.png")

    # 2. Queue length over simulated time (bed_shortage vs emergency_surge vs normal)
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    for key, label, col in (
        ("normal_operations", "Normal Operations (Opt)", "#0284c7"),
        ("emergency_surge", "Emergency Surge (Opt)", "#d97706"),
        ("bed_shortage", "Bed Shortage (Opt)", "#dc2626"),
        ("combined_crisis", "Combined Crisis (Opt)", "#7c3aed"),
    ):
        rm = paired_24h[key].optimized_result.resource_metrics
        hrs = [m / 60.0 for m in rm["timeline_minutes"]]
        ax.plot(hrs, rm["queue_length_series"], label=label, linewidth=2.0, color=col)
    ax.set_xlabel("Simulated Time (hours)")
    ax.set_ylabel("Waiting Patients (count)")
    ax.set_title("Waiting Queue Length Trajectory Over Simulated Time (24h)")
    ax.legend()
    ax.grid(alpha=0.3)
    p2 = plots_dir / "simulation_queue_length_over_time.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(str(p2))

    # 3. Department occupancy over time (use 7-day run if present else emergency_surge)
    ref_comp = multiday.get("prolonged_high_demand_168h") or paired_24h["emergency_surge"]
    ref_rm = ref_comp.optimized_result.resource_metrics
    hrs_ref = [m / 60.0 for m in ref_rm["timeline_minutes"]]
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    for dept, col in (("ER", "#dc2626"), ("MED", "#2563eb"), ("ICU", "#7c3aed"), ("SURG", "#0f766e"), ("PED", "#d97706")):
        ax.plot(hrs_ref, ref_rm["dept_occupancy_series"][dept], label=dept, linewidth=1.8, color=col)
    ax.set_xlabel("Simulated Time (hours)")
    ax.set_ylabel("Occupancy (%)")
    ax.set_title(f"Department Bed Occupancy Over Time ({ref_comp.optimized_result.simulation_duration_hours:.0f}h, OR-Tools)")
    ax.set_ylim(0, 108)
    ax.legend()
    ax.grid(alpha=0.3)
    p3 = plots_dir / "simulation_department_occupancy_over_time.png"
    fig.tight_layout()
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(str(p3))

    # 7. Inventory stock trajectories by SKU (inventory_shortage stress test - native units labeled separately)
    inv_rm = paired_24h["inventory_shortage"].optimized_result.resource_metrics
    inv_meta = inv_rm["inventory_by_sku"]
    inv_hrs = [m / 60.0 for m in inv_rm["timeline_minutes"]]
    fig, axes = plt.subplots(2, 4, figsize=(13.5, 6.5), sharex=True)
    for ax_i, (sku, series) in zip(axes.flat, sorted(inv_rm["inventory_series"].items())):
        unit = inv_meta[sku]["unit"]
        ax_i.plot(inv_hrs, series, color="#0f766e", linewidth=2.0)
        ax_i.axhline(inv_meta[sku].get("reorder_alerts_triggered", 0) and 0, alpha=0)
        ax_i.set_title(f"{sku} ({unit})", fontsize=9.5)
        ax_i.set_ylabel(unit, fontsize=8.5)
        ax_i.grid(alpha=0.3)
    fig.suptitle("Inventory Stock Trajectories in Scenario 6 (inventory_shortage, Native Units Preserved)")
    fig.tight_layout()
    p7 = plots_dir / "simulation_inventory_stock_trajectories.png"
    fig.savefig(p7, dpi=150)
    plt.close(fig)
    saved.append(str(p7))

    # 11. Combined crisis scenario timeline (Rule-Based vs Optimized queue + ER/ICU occupancy)
    c_rule = paired_24h["combined_crisis"].rule_based_result.resource_metrics
    c_opt = paired_24h["combined_crisis"].optimized_result.resource_metrics
    c_hrs = [m / 60.0 for m in c_opt["timeline_minutes"]]
    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(10.5, 6.8), sharex=True)
    ax_top.plot(c_hrs, c_rule["queue_length_series"], label="Queue (Rule-Based)", color="#64748b", linestyle="--", linewidth=2.0)
    ax_top.plot(c_hrs, c_opt["queue_length_series"], label="Queue (Optimized)", color="#0f766e", linewidth=2.0)
    ax_top.axvspan(6.0, 20.0, color="#fecaca", alpha=0.35, label="Crisis Surge Window")
    ax_top.set_ylabel("Waiting Queue (patients)")
    ax_top.set_title("Combined Crisis Timeline: Queue & Critical Ward Occupancy (24h)")
    ax_top.legend()
    ax_top.grid(alpha=0.3)
    ax_bot.plot(c_hrs, c_opt["dept_occupancy_series"]["ER"], label="ER Occupancy % (Opt)", color="#dc2626", linewidth=1.8)
    ax_bot.plot(c_hrs, c_opt["dept_occupancy_series"]["ICU"], label="ICU Occupancy % (Opt)", color="#7c3aed", linewidth=1.8)
    ax_bot.axvspan(6.0, 20.0, color="#fecaca", alpha=0.35)
    ax_bot.set_xlabel("Simulated Time (hours)")
    ax_bot.set_ylabel("Occupancy (%)")
    ax_bot.set_ylim(0, 108)
    ax_bot.legend()
    ax_bot.grid(alpha=0.3)
    p11 = plots_dir / "simulation_combined_crisis_timeline.png"
    fig.tight_layout()
    fig.savefig(p11, dpi=150)
    plt.close(fig)
    saved.append(str(p11))

    return saved


def _write_markdown_report(summary: dict[str, Any], path: Path) -> None:
    lines = [
        "# Hospital Digital Twin — SimPy Evaluation Report (STEP 11)",
        "",
        f"- **Random Seed:** `{summary['random_seed']}` | **Reproducibility Verified (24h Normal):** `{summary['reproducibility_verified_normal_24h']}`",
        f"- **Dataset Fingerprint:** `{summary['input_dataset_fingerprint']}`",
        "",
        "> **Synthetic Prototype Disclaimer:** All scenarios run against synthetic datasets and synthetic provisional policies (`is_clinically_validated=False`). Simulated outcomes are exploratory benchmarks and do not execute real hospital actions.",
        "",
        "## 1. 24-Hour Paired Strategy Comparison Across All 10 Scenarios",
        "",
        "| Scenario | Strategy | Admitted / Incoming | Fulfillment | Immediate Rate | Mean Adm Wait (m) | Censored Wait (m) | Avg Queue | Bed Util % | Transfers | Stockouts | Latency (ms) | Violations |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, block in summary["scenarios_24h"].items():
        for strat in ("rule_based", "optimized"):
            m = block[strat]
            adm_w = f"{m['mean_admitted_waiting_time_mins']:.2f}" if m["mean_admitted_waiting_time_mins"] is not None else "—"
            cen_w = f"{m['mean_waiting_censored_elapsed_mins']:.2f}" if m["mean_waiting_censored_elapsed_mins"] is not None else "—"
            lines.append(
                f"| `{name}` | `{strat}` | {m['admitted_patients']} / {m['total_incoming_requests']} | "
                f"{m['admission_fulfillment_rate']:.2%} | {m['immediate_admission_rate']:.2%} | "
                f"{adm_w} | {cen_w} | {m['time_weighted_avg_queue_length']:.2f} | "
                f"{m['time_weighted_bed_utilization_pct']:.2f}% | {m['resource_transfer_count']} | "
                f"{m['inventory_stockout_count']} | {m['mean_allocation_latency_ms']:.2f} | {m['hard_constraint_violations']} |"
            )

    if summary.get("multiday_benchmarks"):
        lines.extend(["", "## 2. Multi-Day (72h & 7-Day) Paired Benchmarks", ""])
        lines.append("| Benchmark | Strategy | Admitted / Incoming | Fulfillment | Mean Adm Wait (m) | Bed Util % | Transfers | Wall Time (ms) | Violations |")
        lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for tag, block in summary["multiday_benchmarks"].items():
            for strat, w_key in (("rule_based", "rule_wall_ms"), ("optimized", "opt_wall_ms")):
                m = block[strat]
                adm_w = f"{m['mean_admitted_waiting_time_mins']:.2f}" if m["mean_admitted_waiting_time_mins"] is not None else "—"
                lines.append(
                    f"| `{tag}` ({block['duration_hours']:.0f}h) | `{strat}` | {m['admitted_patients']} / {m['total_incoming_requests']} | "
                    f"{m['admission_fulfillment_rate']:.2%} | {adm_w} | {m['time_weighted_bed_utilization_pct']:.2f}% | "
                    f"{m['resource_transfer_count']} | {block[w_key]:.1f} | {m['hard_constraint_violations']} |"
                )

    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run STEP 11 simulation evaluation.")
    parser.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--skip-7day", action="store_true")
    args = parser.parse_args()
    summary = run_simulation_evaluation(
        eval_dir=args.eval_dir,
        seed=args.seed,
        generate_plots=not args.no_plots,
        include_7day=not args.skip_7day,
    )
    print(
        f"Simulation evaluation complete: scenarios_24h={len(summary['scenarios_24h'])}, "
        f"multiday={len(summary['multiday_benchmarks'])}, plots={len(summary['plot_paths'])}, "
        f"repro={summary['reproducibility_verified_normal_24h']}"
    )


if __name__ == "__main__":
    main()
