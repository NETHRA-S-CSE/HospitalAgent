"""Evaluation suite and Matplotlib plots for cumulative admission forecasting.

Evaluates 24h Rate Persistence, 24h Cumulative Seasonal Naive, Scikit-learn
RandomForestRegressor, and XGBoost on identical held-out test partitions across
departments, horizons, and normal vs synthetic surge periods.

Usage:
    python -m intelligence.evaluation.admission_forecast_evaluation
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

from intelligence.evaluation.bed_forecast_evaluation import (
    DEFAULT_EVAL_DIR,
    compute_regression_metrics,
)
from intelligence.forecasting.admission_forecast import (
    DEFAULT_ADMISSION_MODEL_DIR,
    load_admission_forecast_bundle,
    postprocess_cumulative_matrix,
    reconcile_admission_and_request_matrices,
)
from intelligence.forecasting.bed_forecast import (
    SUPPORTED_DEPARTMENTS,
    encode_bed_feature_matrix,
)
from intelligence.forecasting.preprocessing import DEFAULT_PROCESSED_DIR, DEFAULT_RAW_DIR


def compute_admission_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Extend regression metrics with mean signed error (pred - true)."""
    base = compute_regression_metrics(y_true, y_pred)
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    mse_signed = float(np.mean(y_p - y_t))
    base["mean_signed_error"] = round(mse_signed, 4)
    return base


def _resolve_rate_column(columns: pd.Index, target_kind: str) -> str:
    prefix = (
        "admissions_count_roll_mean_"
        if target_kind == "cum_admissions"
        else "incoming_requests_count_roll_mean_"
    )
    preferred = f"{prefix}24h"
    if preferred in columns:
        return preferred
    candidates = [col for col in columns if col.startswith(prefix) and col.endswith("h")]
    if candidates:
        return max(candidates, key=lambda c: int(c[len(prefix) : -1]))
    return "admissions_count" if target_kind == "cum_admissions" else "incoming_requests_count"


def _lookup_cumulative_seasonal_naive(
    test_df: pd.DataFrame,
    target_kind: str,
    horizon: int,
    raw_occ_df: pd.DataFrame | None,
) -> np.ndarray:
    """Cumulative sum over yesterday's matching window (t - 24h, t + h - 24h]."""
    rate_col = _resolve_rate_column(test_df.columns, target_kind)
    if raw_occ_df is None:
        return test_df[rate_col].to_numpy(dtype=float) * float(horizon)

    raw = raw_occ_df.copy()
    raw["ts"] = pd.to_datetime(raw["timestamp"], utc=True)
    if target_kind == "cum_admissions":
        raw["metric_val"] = raw["admissions_count"].astype(float)
    else:
        raw["metric_val"] = (raw["admissions_count"] + raw["unmet_bed_demand"]).astype(float)
    lookup = raw.set_index(["department_code", "ts"])["metric_val"]

    issue_ts = pd.to_datetime(test_df["issue_timestamp"], utc=True)
    total = np.zeros(len(test_df), dtype=float)
    for step in range(1, horizon + 1):
        ref_ts = issue_ts + pd.Timedelta(hours=step - 24)
        assert (ref_ts <= issue_ts).all(), "Seasonal naive reference crossed issue_timestamp!"
        idx = pd.MultiIndex.from_arrays([test_df["department_code"], ref_ts])
        vals = lookup.reindex(idx).to_numpy(dtype=float)
        if np.isnan(vals).any():
            return test_df[rate_col].to_numpy(dtype=float) * float(horizon)
        total += vals
    return total


def _generate_plots(
    test_df: pd.DataFrame,
    preds_by_target: dict[str, dict[str, dict[int, np.ndarray]]],
    eval_results: dict[str, Any],
    xgb_models: dict[tuple[str, int, str], Any],
    selected_arch: str,
    encoded_feature_names: list[str],
    plots_dir: Path,
) -> list[str]:
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    horizons = sorted(int(h) for h in eval_results["cum_admissions"].keys())
    h_plot = 24 if 24 in horizons else horizons[-1]
    h_ref = 6 if 6 in horizons else horizons[0]
    models_order = ["RatePersistence24h", "SeasonalNaive24h", "RandomForest", "XGBoost"]
    colors = ["#9aa0a6", "#fbbc04", "#4285f4", "#0f9d58"]

    # 1. Actual vs Predicted Cumulative Admissions (24h window, last 7 days per dept)
    fig, axes = plt.subplots(3, 2, figsize=(13, 10))
    axes_flat = axes.flatten()
    y_true_all = test_df[f"target_cum_admissions_{h_plot}h"].to_numpy(dtype=float)
    y_xgb_all = preds_by_target["cum_admissions"]["XGBoost"][h_plot]
    y_rate_all = preds_by_target["cum_admissions"]["RatePersistence24h"][h_plot]
    target_ts_all = pd.to_datetime(test_df[f"target_timestamp_{h_plot}h"], utc=True)

    for idx, dept in enumerate(SUPPORTED_DEPARTMENTS):
        ax = axes_flat[idx]
        mask = (test_df["department_code"] == dept).to_numpy()
        ax.plot(target_ts_all[mask].iloc[-168:], y_true_all[mask][-168:], label="Actual", color="#1b365d", linewidth=1.6)
        ax.plot(target_ts_all[mask].iloc[-168:], y_xgb_all[mask][-168:], label="XGBoost", color="#0f9d58", linewidth=1.4)
        ax.plot(target_ts_all[mask].iloc[-168:], y_rate_all[mask][-168:], label="Rate24h", color="#9aa0a6", linestyle="--", linewidth=1.0)
        ax.set_title(f"{dept} (Cumulative {h_plot}h Admissions)")
        ax.set_ylabel("Admissions")
        ax.tick_params(axis="x", rotation=25, labelsize=8)
        if idx == 0:
            ax.legend(fontsize=8)
    axes_flat[-1].axis("off")
    fig.suptitle(f"Actual vs Predicted Cumulative {h_plot}h Admissions (Test Set)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    p1 = plots_dir / "admission_actual_vs_predicted.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(str(p1))

    # 2. Forecast Errors by Department
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(SUPPORTED_DEPARTMENTS))
    width = 0.2
    for m_idx, m_name in enumerate(models_order):
        maes = [
            eval_results["cum_admissions"][str(h_ref)]["by_department"][d][m_name]["mae"]
            for d in SUPPORTED_DEPARTMENTS
        ]
        ax.bar(x + (m_idx - 1.5) * width, maes, width=width, label=m_name, color=colors[m_idx])
    ax.set_xticks(x)
    ax.set_xticklabels(SUPPORTED_DEPARTMENTS)
    ax.set_ylabel("MAE (Admissions)")
    ax.set_title(f"Cumulative {h_ref}h Admission MAE by Department (Test Set)")
    ax.legend()
    fig.tight_layout()
    p2 = plots_dir / "admission_error_by_department.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(str(p2))

    # 3. Forecast Errors by Horizon (RMSE)
    fig, ax = plt.subplots(figsize=(9, 5))
    for m_idx, m_name in enumerate(models_order):
        rmses = [eval_results["cum_admissions"][str(h)]["overall"][m_name]["rmse"] for h in horizons]
        ax.plot(horizons, rmses, marker="o", label=m_name, color=colors[m_idx], linewidth=2)
    ax.set_xticks(horizons)
    ax.set_xlabel("Forecast Horizon (Hours)")
    ax.set_ylabel("RMSE (Cumulative Admissions)")
    ax.set_title("Cumulative Admission RMSE Across Horizons (Test Set)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    p3 = plots_dir / "admission_error_by_horizon.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(str(p3))

    # 4. Baseline vs XGBoost Overall MAE
    fig, ax = plt.subplots(figsize=(10, 5))
    xh = np.arange(len(horizons))
    for m_idx, m_name in enumerate(models_order):
        maes = [eval_results["cum_admissions"][str(h)]["overall"][m_name]["mae"] for h in horizons]
        ax.bar(xh + (m_idx - 1.5) * width, maes, width=width, label=m_name, color=colors[m_idx])
    ax.set_xticks(xh)
    ax.set_xticklabels([f"{h}h" for h in horizons])
    ax.set_ylabel("MAE (Cumulative Admissions)")
    ax.set_title("Baseline vs XGBoost MAE Comparison (Cumulative Admissions)")
    ax.legend()
    fig.tight_layout()
    p4 = plots_dir / "admission_baseline_vs_xgboost.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(str(p4))

    # 5. Normal vs Synthetic Surge Period MAE
    fig, ax = plt.subplots(figsize=(9, 5))
    normal_maes = [eval_results["cum_admissions"][str(h)]["normal_vs_surge"]["normal"]["XGBoost"]["mae"] for h in horizons]
    surge_maes = [
        (eval_results["cum_admissions"][str(h)]["normal_vs_surge"]["surge"]["XGBoost"]["mae"]
         if eval_results["cum_admissions"][str(h)]["normal_vs_surge"]["surge"] is not None else 0.0)
        for h in horizons
    ]
    rate_surge_maes = [
        (eval_results["cum_admissions"][str(h)]["normal_vs_surge"]["surge"]["RatePersistence24h"]["mae"]
         if eval_results["cum_admissions"][str(h)]["normal_vs_surge"]["surge"] is not None else 0.0)
        for h in horizons
    ]
    w2 = 0.25
    ax.bar(xh - w2, normal_maes, width=w2, label="XGBoost (Normal)", color="#0f9d58")
    ax.bar(xh, surge_maes, width=w2, label="XGBoost (Surge)", color="#ea4335")
    ax.bar(xh + w2, rate_surge_maes, width=w2, label="Rate24h (Surge)", color="#9aa0a6")
    ax.set_xticks(xh)
    ax.set_xticklabels([f"{h}h" for h in horizons])
    ax.set_ylabel("MAE (Cumulative Admissions)")
    ax.set_title("Normal vs Synthetic Surge Period Admission Forecast MAE (Test Set)")
    ax.legend()
    fig.tight_layout()
    p5 = plots_dir / "admission_normal_vs_surge.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved.append(str(p5))

    # 6. Feature Importance
    scope = "ER" if selected_arch == "department_specific" else "POOLED"
    imp_model = xgb_models[("cum_admissions", h_ref, scope)]
    importances = np.asarray(imp_model.feature_importances_, dtype=float)
    top_idx = np.argsort(importances)[-15:]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh([encoded_feature_names[i] for i in top_idx], importances[top_idx], color="#1b365d")
    ax.set_xlabel("XGBoost Feature Importance (Gain Share)")
    ax.set_title(f"Top 15 Features — XGBoost Cumulative {h_ref}h Admissions ({scope})")
    fig.tight_layout()
    p6 = plots_dir / "admission_feature_importance.png"
    fig.savefig(p6, dpi=150)
    plt.close(fig)
    saved.append(str(p6))

    return saved


def evaluate_admission_models(
    processed_dir: Path | None = None,
    model_dir: Path | None = None,
    raw_dir: Path | None = None,
    eval_dir: Path | None = None,
    *,
    generate_plots: bool = True,
) -> dict[str, Any]:
    """Evaluate all admission models on identical test splits with monotonic post-processing."""
    proc_dir = Path(processed_dir) if processed_dir is not None else DEFAULT_PROCESSED_DIR
    art_dir = Path(model_dir) if model_dir is not None else DEFAULT_ADMISSION_MODEL_DIR
    out_dir = Path(eval_dir) if eval_dir is not None else DEFAULT_EVAL_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    metadata, xgb_models = load_admission_forecast_bundle(model_dir=art_dir)
    test_df = pd.read_csv(proc_dir / "admission_forecast_test.csv")

    raw_occ_df: pd.DataFrame | None = None
    raw_occ_path = (Path(raw_dir) if raw_dir is not None else DEFAULT_RAW_DIR) / "bed_occupancy_history.csv"
    if raw_occ_path.exists():
        raw_occ_df = pd.read_csv(raw_occ_path)

    raw_feature_names = list(metadata["raw_feature_names"])
    encoded_feature_names = list(metadata["encoded_feature_names"])
    horizons = sorted(int(h) for h in metadata["forecast_horizons"])
    arch = metadata.get("selected_architecture", "pooled")

    x_test, _ = encode_bed_feature_matrix(
        test_df,
        raw_feature_names=raw_feature_names,
        encoded_feature_names=encoded_feature_names,
    )

    eval_results: dict[str, Any] = {"cum_admissions": {}, "cum_incoming_requests": {}}
    preds_by_target: dict[str, dict[str, dict[int, np.ndarray]]] = {}
    best_by_target_horizon: dict[str, str] = {}
    raw_by_target_model: dict[str, dict[str, dict[int, np.ndarray]]] = {}

    for target_kind in ("cum_admissions", "cum_incoming_requests"):
        rate_col = _resolve_rate_column(test_df.columns, target_kind)
        raw_by_model: dict[str, dict[int, np.ndarray]] = {
            "RatePersistence24h": {},
            "SeasonalNaive24h": {},
            "RandomForest": {},
            "XGBoost": {},
        }

        for h in horizons:
            raw_by_model["RatePersistence24h"][h] = test_df[rate_col].to_numpy(dtype=float) * float(h)
            raw_by_model["SeasonalNaive24h"][h] = _lookup_cumulative_seasonal_naive(
                test_df, target_kind, h, raw_occ_df
            )
            rf_path = art_dir / metadata["artifacts"][f"{target_kind}_{h}h"]["rf_baseline_filename"]
            rf_model = joblib.load(rf_path)
            raw_by_model["RandomForest"][h] = np.asarray(rf_model.predict(x_test), dtype=float)

            if arch == "department_specific":
                xgb_pred = np.zeros(len(test_df), dtype=float)
                for dept in SUPPORTED_DEPARTMENTS:
                    mask = (test_df["department_code"] == dept).to_numpy()
                    xgb_pred[mask] = xgb_models[(target_kind, h, dept)].predict(x_test.loc[mask])
                raw_by_model["XGBoost"][h] = xgb_pred
            else:
                raw_by_model["XGBoost"][h] = np.asarray(
                    xgb_models[(target_kind, h, "POOLED")].predict(x_test), dtype=float
                )

        raw_by_target_model[target_kind] = raw_by_model

    # Compute independent post-processing AND reconciled post-processing so pre/post reconciliation
    # impact is measured without hiding raw model predictions.
    unreconciled_by_target: dict[str, dict[str, dict[int, np.ndarray]]] = {}
    unreconciled_exp_by_target: dict[str, dict[str, dict[int, np.ndarray]]] = {}
    reconciled_exp_req_by_model: dict[str, dict[int, np.ndarray]] = {}
    reconciled_int_req_by_model: dict[str, dict[int, np.ndarray]] = {}
    cohort_adj_rate_by_model: dict[str, dict[int, float]] = {m: {} for m in raw_by_target_model["cum_admissions"]}

    for target_kind in ("cum_admissions", "cum_incoming_requests"):
        unreconciled_exp_by_target[target_kind] = {}
        unreconciled_by_target[target_kind] = {}
        for m_name, raw_map in raw_by_target_model[target_kind].items():
            exp_m, int_m = postprocess_cumulative_matrix(raw_map, horizons)
            unreconciled_exp_by_target[target_kind][m_name] = exp_m
            unreconciled_by_target[target_kind][m_name] = int_m

    for m_name in raw_by_target_model["cum_admissions"]:
        _, _, rec_exp_req, rec_int_req, adj_mask = reconcile_admission_and_request_matrices(
            raw_by_target_model["cum_admissions"][m_name],
            raw_by_target_model["cum_incoming_requests"][m_name],
            horizons,
        )
        reconciled_exp_req_by_model[m_name] = rec_exp_req
        reconciled_int_req_by_model[m_name] = rec_int_req
        for h in horizons:
            cohort_adj_rate_by_model[m_name][h] = round(float(np.mean(adj_mask[h])), 6)

    preds_by_target["cum_admissions"] = unreconciled_by_target["cum_admissions"]
    preds_by_target["cum_incoming_requests"] = reconciled_int_req_by_model

    for target_kind in ("cum_admissions", "cum_incoming_requests"):
        post_by_model = preds_by_target[target_kind]
        for h in horizons:
            y_true = test_df[f"target_{target_kind}_{h}h"].to_numpy(dtype=float)
            overall = {
                m_name: compute_admission_metrics(y_true, post_by_model[m_name][h])
                for m_name in post_by_model
            }
            best_name = min(overall.keys(), key=lambda k: (overall[k]["rmse"], overall[k]["mae"]))
            best_by_target_horizon[f"{target_kind}_{h}h"] = best_name

            by_dept = {
                dept: {
                    m_name: compute_admission_metrics(
                        y_true[(test_df["department_code"] == dept).to_numpy()],
                        post_by_model[m_name][h][(test_df["department_code"] == dept).to_numpy()],
                    )
                    for m_name in post_by_model
                }
                for dept in SUPPORTED_DEPARTMENTS
            }

            surge_col = f"target_surge_during_{h}h"
            normal_vs_surge: dict[str, Any] = {"normal": None, "surge": None}
            if surge_col in test_df.columns:
                surge_mask = (test_df[surge_col] == 1).to_numpy()
                normal_mask = ~surge_mask
                if normal_mask.any():
                    normal_vs_surge["normal"] = {
                        m_name: compute_admission_metrics(
                            y_true[normal_mask], post_by_model[m_name][h][normal_mask]
                        )
                        for m_name in post_by_model
                    }
                if surge_mask.any():
                    normal_vs_surge["surge"] = {
                        m_name: compute_admission_metrics(
                            y_true[surge_mask], post_by_model[m_name][h][surge_mask]
                        )
                        for m_name in post_by_model
                    }

            entry: dict[str, Any] = {
                "best_model_by_rmse": best_name,
                "overall": overall,
                "by_department": by_dept,
                "normal_vs_surge": normal_vs_surge,
            }
            if target_kind == "cum_incoming_requests":
                entry["unreconciled_overall"] = {
                    m_name: compute_admission_metrics(y_true, unreconciled_by_target[target_kind][m_name][h])
                    for m_name in post_by_model
                }
                entry["cohort_reconciliation_rate"] = {
                    m_name: cohort_adj_rate_by_model[m_name][h] for m_name in post_by_model
                }
            eval_results[target_kind][str(h)] = entry

    plot_paths: list[str] = []
    if generate_plots:
        plot_paths = _generate_plots(
            test_df=test_df,
            preds_by_target=preds_by_target,
            eval_results=eval_results,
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
        "results": eval_results,
        "plot_paths": plot_paths,
    }

    (out_dir / "admission_forecast_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_markdown_report(summary, out_dir / "admission_forecast_report.md")

    metadata["test_evaluation_summary"] = {
        "test_observations": int(len(test_df)),
        "best_model_by_target_horizon": best_by_target_horizon,
        "cum_admissions_overall": {
            str(h): eval_results["cum_admissions"][str(h)]["overall"] for h in horizons
        },
        "cum_incoming_requests_overall": {
            str(h): eval_results["cum_incoming_requests"][str(h)]["overall"] for h in horizons
        },
    }
    (art_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return summary


def _write_markdown_report(summary: dict[str, Any], path: Path) -> None:
    lines = [
        "# Patient Admission Forecasting — Test Set Evaluation Report",
        "",
        f"- **Model Version:** `{summary['model_version']}` (`{summary['selected_architecture']}`)",
        f"- **Test Observations:** `{summary['test_observations']}`",
        f"- **Test Date Range (UTC):** `{summary['test_date_range'][0]}` to `{summary['test_date_range'][1]}`",
        "",
        "> **Synthetic Evaluation Notice:** All metrics are measured strictly on held-out synthetic test observations (`seed=42`). Models are not clinically validated.",
        "",
    ]
    for target_kind, title in (
        ("cum_admissions", "1. Cumulative Admitted Patients (`target_cum_admissions_{h}h`)"),
        ("cum_incoming_requests", "2. Cumulative Incoming Requests (`target_cum_incoming_requests_{h}h`)"),
    ):
        lines.extend([
            f"## {title}",
            "",
            "| Horizon | Model | MAE | RMSE | WAPE | R² | Mean Signed Error |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for h_str, entry in summary["results"][target_kind].items():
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
    parser = argparse.ArgumentParser(description="Evaluate admission forecast models on held-out test set.")
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_ADMISSION_MODEL_DIR)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = evaluate_admission_models(
        processed_dir=args.processed_dir,
        model_dir=args.model_dir,
        raw_dir=args.raw_dir,
        eval_dir=args.eval_dir,
        generate_plots=True,
    )
    print(f"Admission evaluation complete on {summary['test_observations']} test rows:")
    for k, best in summary["best_model_by_target_horizon"].items():
        print(f"  - {k}: best_by_rmse={best}")


if __name__ == "__main__":
    main()
