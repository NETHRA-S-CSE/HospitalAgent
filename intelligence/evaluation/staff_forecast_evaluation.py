"""Evaluation suite and Matplotlib plots for 8-hour shift staff forecasting.

Evaluates Previous-Shift Persistence, 24h Same-Shift Seasonal Naive,
Historical Shift Average, RandomForestRegressor, and XGBoost across departments,
roles, shift categories, forecast horizons, and normal vs synthetic surge periods.

Usage:
    python -m intelligence.evaluation.staff_forecast_evaluation
"""

from __future__ import annotations

import argparse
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
from intelligence.evaluation.bed_forecast_evaluation import (
    DEFAULT_EVAL_DIR,
    compute_overflow_event_metrics,
)
from intelligence.forecasting.bed_forecast import SUPPORTED_DEPARTMENTS
from intelligence.forecasting.preprocessing import DEFAULT_PROCESSED_DIR
from intelligence.forecasting.staff_forecast import (
    DEFAULT_STAFF_MODEL_DIR,
    SUPPORTED_ROLES,
    SUPPORTED_SHIFTS,
    encode_staff_feature_matrix,
    load_staff_forecast_bundle,
)
from intelligence.forecasting.train_staff_model import _postprocess_for_target


TARGET_TO_SOURCE_COL: dict[str, str] = {
    "available_staff": "active_staff_count",
    "absent_staff": "absent_staff_count",
    "mean_workload_score": "mean_workload_score",
    "assignment_slots": "assignment_slots",
}


def _resolve_shift_lag_col(columns: pd.Index, source_col: str, preferred_lag: int) -> str:
    preferred = f"{source_col}_lag_{preferred_lag}s"
    if preferred in columns:
        return preferred
    prefix = f"{source_col}_lag_"
    cands = [c for c in columns if c.startswith(prefix) and c.endswith("s")]
    if cands:
        return max(cands, key=lambda c: int(c[len(prefix) : -1]))
    return source_col


def _resolve_shift_roll_col(columns: pd.Index, source_col: str, preferred_w: int) -> str:
    preferred = f"{source_col}_roll_mean_{preferred_w}s"
    if preferred in columns:
        return preferred
    prefix = f"{source_col}_roll_mean_"
    cands = [c for c in columns if c.startswith(prefix) and c.endswith("s")]
    if cands:
        return max(cands, key=lambda c: int(c[len(prefix) : -1]))
    return source_col


def _group_metrics_breakdown(
    y_true: np.ndarray,
    preds_map: dict[str, np.ndarray],
    group_series: pd.Series,
    values: tuple[str, ...],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for val in values:
        mask = (group_series == val).to_numpy()
        if not mask.any():
            continue
        out[val] = {
            m_name: compute_admission_metrics(y_true[mask], y_pred[mask])
            for m_name, y_pred in preds_map.items()
        }
    return out


def _generate_plots(
    test_df: pd.DataFrame,
    preds_by_target: dict[str, dict[int, dict[str, np.ndarray]]],
    eval_results: dict[str, Any],
    xgb_models: dict[tuple[str, int, str], Any],
    selected_arch: str,
    encoded_feature_names: list[str],
    plots_dir: Path,
) -> list[str]:
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    horizons = sorted(int(h) for h in eval_results["mean_workload_score"].keys())
    h_ref = horizons[0]
    models_order = [
        "PrevShiftPersistence",
        "SeasonalNaive24h",
        "HistoricalShiftAverage",
        "RandomForest",
        "XGBoost",
    ]
    colors = ["#9aa0a6", "#fbbc04", "#ab47bc", "#4285f4", "#0f9d58"]

    # 1. Actual vs Predicted Workload (ER nurse, last 60 shifts of test)
    fig, axes = plt.subplots(3, 2, figsize=(13, 10))
    axes_flat = axes.flatten()
    y_true_w = test_df[f"target_mean_workload_score_{h_ref}h"].to_numpy(dtype=float)
    y_xgb_w = preds_by_target["mean_workload_score"][h_ref]["XGBoost"]
    y_base_w = preds_by_target["mean_workload_score"][h_ref]["SeasonalNaive24h"]
    ts_w = pd.to_datetime(test_df[f"target_shift_end_{h_ref}h"], utc=True)

    for idx, dept in enumerate(SUPPORTED_DEPARTMENTS):
        ax = axes_flat[idx]
        mask = ((test_df["department_code"] == dept) & (test_df["role"] == "nurse")).to_numpy()
        ax.plot(ts_w[mask].iloc[-60:], y_true_w[mask][-60:], label="Actual", color="#1b365d", linewidth=1.6)
        ax.plot(ts_w[mask].iloc[-60:], y_xgb_w[mask][-60:], label="XGBoost", color="#0f9d58", linewidth=1.4)
        ax.plot(ts_w[mask].iloc[-60:], y_base_w[mask][-60:], label="Seasonal24h", color="#9aa0a6", linestyle="--", linewidth=1.0)
        ax.set_title(f"{dept} Nurse Workload ({h_ref}h Horizon)")
        ax.set_ylabel("Workload Score (0-100)")
        ax.tick_params(axis="x", rotation=25, labelsize=8)
        if idx == 0:
            ax.legend(fontsize=8)
    axes_flat[-1].axis("off")
    fig.suptitle(f"Actual vs Predicted Nurse Workload Score ({h_ref}h Ahead, Test Set)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    p1 = plots_dir / "staff_actual_vs_predicted_workload.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(str(p1))

    # 2. Actual vs Predicted Staff Availability (nurse across departments, last 60 shifts)
    fig, axes = plt.subplots(3, 2, figsize=(13, 10))
    axes_flat = axes.flatten()
    y_true_a = test_df[f"target_available_staff_{h_ref}h"].to_numpy(dtype=float)
    y_xgb_a = preds_by_target["available_staff"][h_ref]["XGBoost"]
    y_base_a = preds_by_target["available_staff"][h_ref]["SeasonalNaive24h"]
    for idx, dept in enumerate(SUPPORTED_DEPARTMENTS):
        ax = axes_flat[idx]
        mask = ((test_df["department_code"] == dept) & (test_df["role"] == "nurse")).to_numpy()
        ax.plot(ts_w[mask].iloc[-60:], y_true_a[mask][-60:], label="Actual", color="#1b365d", linewidth=1.6)
        ax.plot(ts_w[mask].iloc[-60:], y_xgb_a[mask][-60:], label="XGBoost", color="#0f9d58", linewidth=1.4)
        ax.plot(ts_w[mask].iloc[-60:], y_base_a[mask][-60:], label="Seasonal24h", color="#9aa0a6", linestyle="--", linewidth=1.0)
        ax.set_title(f"{dept} Nurse Available Staff ({h_ref}h Horizon)")
        ax.set_ylabel("Staff Count")
        ax.tick_params(axis="x", rotation=25, labelsize=8)
        if idx == 0:
            ax.legend(fontsize=8)
    axes_flat[-1].axis("off")
    fig.suptitle(f"Actual vs Predicted Available Nurses ({h_ref}h Ahead, Test Set)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    p2 = plots_dir / "staff_actual_vs_predicted_availability.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(str(p2))

    # 3. Forecast Error by Department (Workload MAE)
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(SUPPORTED_DEPARTMENTS))
    width = 0.16
    for m_idx, m_name in enumerate(models_order):
        maes = [
            eval_results["mean_workload_score"][str(h_ref)]["by_department"][d][m_name]["mae"]
            for d in SUPPORTED_DEPARTMENTS
        ]
        ax.bar(x + (m_idx - 2.0) * width, maes, width=width, label=m_name, color=colors[m_idx])
    ax.set_xticks(x)
    ax.set_xticklabels(SUPPORTED_DEPARTMENTS)
    ax.set_ylabel("MAE (Workload Score)")
    ax.set_title(f"Staff Workload MAE by Department ({h_ref}h Horizon, Test Set)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    p3 = plots_dir / "staff_error_by_department.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(str(p3))

    # 4. Forecast Error by Shift Category
    fig, ax = plt.subplots(figsize=(9, 5))
    xs = np.arange(len(SUPPORTED_SHIFTS))
    for m_idx, m_name in enumerate(models_order):
        maes = [
            eval_results["mean_workload_score"][str(h_ref)]["by_shift"][sh][m_name]["mae"]
            for sh in SUPPORTED_SHIFTS
        ]
        ax.bar(xs + (m_idx - 2.0) * width, maes, width=width, label=m_name, color=colors[m_idx])
    ax.set_xticks(xs)
    ax.set_xticklabels(SUPPORTED_SHIFTS)
    ax.set_ylabel("MAE (Workload Score)")
    ax.set_title(f"Staff Workload MAE by Target Shift ({h_ref}h Horizon, Test Set)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    p4 = plots_dir / "staff_error_by_shift.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(str(p4))

    # 5. Forecast Error by Horizon (Workload RMSE)
    fig, ax = plt.subplots(figsize=(9, 5))
    for m_idx, m_name in enumerate(models_order):
        rmses = [eval_results["mean_workload_score"][str(h)]["overall"][m_name]["rmse"] for h in horizons]
        ax.plot(horizons, rmses, marker="o", label=m_name, color=colors[m_idx], linewidth=2)
    ax.set_xticks(horizons)
    ax.set_xlabel("Forecast Horizon (Hours)")
    ax.set_ylabel("RMSE (Workload Score)")
    ax.set_title("Staff Workload RMSE Across Shift Horizons (8h, 16h, 24h)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    p5 = plots_dir / "staff_error_by_horizon.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved.append(str(p5))

    # 6. Baseline vs XGBoost Available Staff MAE
    fig, ax = plt.subplots(figsize=(10, 5))
    xh = np.arange(len(horizons))
    for m_idx, m_name in enumerate(models_order):
        maes = [eval_results["available_staff"][str(h)]["overall"][m_name]["mae"] for h in horizons]
        ax.bar(xh + (m_idx - 2.0) * width, maes, width=width, label=m_name, color=colors[m_idx])
    ax.set_xticks(xh)
    ax.set_xticklabels([f"{h}h" for h in horizons])
    ax.set_ylabel("MAE (Available Staff Count)")
    ax.set_title("Baseline vs XGBoost Overall MAE (Available Staff)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    p6 = plots_dir / "staff_baseline_vs_xgboost.png"
    fig.savefig(p6, dpi=150)
    plt.close(fig)
    saved.append(str(p6))

    # 7. Feature Importance
    scope = "ER" if selected_arch == "department_specific" else "POOLED"
    imp_model = xgb_models[("mean_workload_score", h_ref, scope)]
    importances = np.asarray(imp_model.feature_importances_, dtype=float)
    top_idx = np.argsort(importances)[-15:]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh([encoded_feature_names[i] for i in top_idx], importances[top_idx], color="#1b365d")
    ax.set_xlabel("XGBoost Feature Importance (Gain Share)")
    ax.set_title(f"Top 15 Features — XGBoost Staff Workload ({h_ref}h, {scope})")
    fig.tight_layout()
    p7 = plots_dir / "staff_feature_importance.png"
    fig.savefig(p7, dpi=150)
    plt.close(fig)
    saved.append(str(p7))

    return saved


def evaluate_staff_models(
    processed_dir: Path | None = None,
    model_dir: Path | None = None,
    eval_dir: Path | None = None,
    *,
    generate_plots: bool = True,
) -> dict[str, Any]:
    """Evaluate all staff forecasting models on identical chronological test data."""
    proc_dir = Path(processed_dir) if processed_dir is not None else DEFAULT_PROCESSED_DIR
    art_dir = Path(model_dir) if model_dir is not None else DEFAULT_STAFF_MODEL_DIR
    out_dir = Path(eval_dir) if eval_dir is not None else DEFAULT_EVAL_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    metadata, xgb_models = load_staff_forecast_bundle(model_dir=art_dir)
    test_df = pd.read_csv(proc_dir / "staff_shift_forecast_test.csv")

    raw_feature_names = list(metadata["raw_feature_names"])
    encoded_feature_names = list(metadata["encoded_feature_names"])
    horizons = sorted(int(h) for h in metadata["forecast_horizons"])
    arch = metadata.get("selected_architecture", "pooled")

    x_test, _ = encode_staff_feature_matrix(
        test_df,
        raw_feature_names=raw_feature_names,
        encoded_feature_names=encoded_feature_names,
    )

    results: dict[str, Any] = {
        "available_staff": {},
        "absent_staff": {},
        "mean_workload_score": {},
        "assignment_slots": {},
    }
    preds_by_target: dict[str, dict[int, dict[str, np.ndarray]]] = {
        k: {} for k in results
    }
    best_by_target_horizon: dict[str, str] = {}

    for target_kind in ("available_staff", "absent_staff", "mean_workload_score", "assignment_slots"):
        src_col = TARGET_TO_SOURCE_COL[target_kind]
        seas_col = _resolve_shift_lag_col(test_df.columns, src_col, preferred_lag=3)
        hist_avg_col = _resolve_shift_roll_col(test_df.columns, src_col, preferred_w=21)

        for h in horizons:
            y_true = test_df[f"target_{target_kind}_{h}h"].to_numpy(dtype=float)
            roster = test_df[f"target_scheduled_staff_{h}h"].to_numpy(dtype=float)

            raw_pers = test_df[src_col].to_numpy(dtype=float)
            raw_seas = test_df[seas_col].to_numpy(dtype=float)
            raw_hist = test_df[hist_avg_col].to_numpy(dtype=float)

            rf_path = art_dir / metadata["artifacts"][f"{target_kind}_{h}h"]["rf_baseline_filename"]
            rf_model = joblib.load(rf_path)
            raw_rf = np.asarray(rf_model.predict(x_test), dtype=float)

            if arch == "department_specific":
                raw_xgb = np.zeros(len(test_df), dtype=float)
                for dept in SUPPORTED_DEPARTMENTS:
                    mask = (test_df["department_code"] == dept).to_numpy()
                    raw_xgb[mask] = xgb_models[(target_kind, h, dept)].predict(x_test.loc[mask])
            else:
                raw_xgb = np.asarray(xgb_models[(target_kind, h, "POOLED")].predict(x_test), dtype=float)

            raw_map = {
                "PrevShiftPersistence": raw_pers,
                "SeasonalNaive24h": raw_seas,
                "HistoricalShiftAverage": raw_hist,
                "RandomForest": raw_rf,
                "XGBoost": raw_xgb,
            }
            post_map = {
                m_name: _postprocess_for_target(target_kind, raw_arr, roster)
                for m_name, raw_arr in raw_map.items()
            }
            preds_by_target[target_kind][h] = post_map

            overall = {
                m_name: compute_admission_metrics(y_true, y_pred)
                for m_name, y_pred in post_map.items()
            }
            best_name = min(overall.keys(), key=lambda k: (overall[k]["rmse"], overall[k]["mae"]))
            best_by_target_horizon[f"{target_kind}_{h}h"] = best_name

            by_dept = _group_metrics_breakdown(y_true, post_map, test_df["department_code"], SUPPORTED_DEPARTMENTS)
            by_role = _group_metrics_breakdown(y_true, post_map, test_df["role"], SUPPORTED_ROLES)
            by_shift = _group_metrics_breakdown(
                y_true, post_map, test_df[f"target_shift_category_{h}h"], SUPPORTED_SHIFTS
            )

            surge_col = f"target_surge_during_{h}h"
            normal_vs_surge: dict[str, Any] = {"normal": None, "surge": None}
            if surge_col in test_df.columns:
                surge_mask = (test_df[surge_col] == 1).to_numpy()
                normal_mask = ~surge_mask
                if normal_mask.any():
                    normal_vs_surge["normal"] = {
                        m_name: compute_admission_metrics(y_true[normal_mask], y_pred[normal_mask])
                        for m_name, y_pred in post_map.items()
                    }
                if surge_mask.any():
                    normal_vs_surge["surge"] = {
                        m_name: compute_admission_metrics(y_true[surge_mask], y_pred[surge_mask])
                        for m_name, y_pred in post_map.items()
                    }

            entry: dict[str, Any] = {
                "best_model_by_rmse": best_name,
                "overall": overall,
                "by_department": by_dept,
                "by_role": by_role,
                "by_shift": by_shift,
                "normal_vs_surge": normal_vs_surge,
            }
            if target_kind == "absent_staff":
                entry["absence_event_detection"] = {
                    m_name: compute_overflow_event_metrics(y_true, raw_map[m_name], threshold=0.35 if m_name in ("RandomForest", "XGBoost", "HistoricalShiftAverage") else 1.0)
                    for m_name in raw_map
                }
            results[target_kind][str(h)] = entry

    plot_paths: list[str] = []
    if generate_plots:
        plot_paths = _generate_plots(
            test_df=test_df,
            preds_by_target=preds_by_target,
            eval_results=results,
            xgb_models=xgb_models,
            selected_arch=arch,
            encoded_feature_names=encoded_feature_names,
            plots_dir=out_dir / "plots",
        )

    summary = {
        "model_version": metadata["model_version"],
        "selected_architecture": arch,
        "test_observations": int(len(test_df)),
        "test_date_range": metadata["date_ranges"]["test"],
        "best_model_by_target_horizon": best_by_target_horizon,
        "results": results,
        "plot_paths": plot_paths,
    }

    (out_dir / "staff_forecast_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_markdown_report(summary, out_dir / "staff_forecast_report.md")

    metadata["test_evaluation_summary"] = {
        "test_observations": int(len(test_df)),
        "best_model_by_target_horizon": best_by_target_horizon,
        "overall_by_target": {
            t_kind: {str(h): results[t_kind][str(h)]["overall"] for h in horizons}
            for t_kind in results
        },
    }
    (art_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return summary


def _write_markdown_report(summary: dict[str, Any], path: Path) -> None:
    lines = [
        "# Staff Workload & Availability Forecasting — Test Set Evaluation Report",
        "",
        f"- **Model Version:** `{summary['model_version']}` (`{summary['selected_architecture']}`)",
        f"- **Test Observations:** `{summary['test_observations']}` (8-hour shifts across 5 departments x 3 roles)",
        f"- **Test Date Range (UTC):** `{summary['test_date_range'][0]}` to `{summary['test_date_range'][1]}`",
        "",
        "> **Synthetic Evaluation Notice:** All metrics are measured strictly on held-out synthetic test observations (`seed=42`). Forecasts estimate observed staffing/workload rather than clinical staffing ratios.",
        "",
    ]
    titles = (
        ("mean_workload_score", "1. Mean Staff Workload Score (`0-100`)"),
        ("available_staff", "2. Available Staff Count (`staff_count`)"),
        ("absent_staff", "3. Absent Staff Count (`staff_count`)"),
        ("assignment_slots", "4. Staff-Patient Assignment Slots (`staff_patient_assignment_slots`)"),
    )
    for t_kind, title in titles:
        lines.extend([
            f"## {title}",
            "",
            "| Horizon | Model | MAE | RMSE | WAPE | R² | Mean Signed Error |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for h_str, entry in summary["results"][t_kind].items():
            for m_name, m in entry["overall"].items():
                lines.append(
                    f"| {h_str}h | {m_name} | {m['mae']:.4f} | {m['rmse']:.4f} | "
                    f"{m['wape'] if m['wape'] is not None else 'N/A'} | "
                    f"{m['r2'] if m['r2'] is not None else 'N/A'} | "
                    f"{m['mean_signed_error']:+.4f} |"
                )
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate 8h shift staff forecasting models.")
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_STAFF_MODEL_DIR)
    parser.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = evaluate_staff_models(
        processed_dir=args.processed_dir,
        model_dir=args.model_dir,
        eval_dir=args.eval_dir,
        generate_plots=True,
    )
    print(f"Staff evaluation complete on {summary['test_observations']} test rows:")
    for k, best in summary["best_model_by_target_horizon"].items():
        print(f"  - {k}: best_by_rmse={best}")


if __name__ == "__main__":
    main()
