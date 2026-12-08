"""Evaluation suite and Matplotlib visualizations for bed demand forecasting.

Evaluates Persistence, 24-hour Seasonal Naive (strictly available at issuance),
Scikit-learn RandomForestRegressor, and trained XGBoost models on identical
held-out test partitions across all departments and horizons.

Usage:
    python -m intelligence.evaluation.bed_forecast_evaluation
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
from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)

from intelligence.forecasting.bed_forecast import (
    DEFAULT_MODEL_DIR,
    SUPPORTED_DEPARTMENTS,
    encode_bed_feature_matrix,
    load_bed_forecast_bundle,
    postprocess_occupancy_predictions,
    postprocess_unmet_predictions,
)
from intelligence.forecasting.preprocessing import DEFAULT_PROCESSED_DIR, DEFAULT_RAW_DIR


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EVAL_DIR = REPO_ROOT / "intelligence" / "evaluation"


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Compute MAE, RMSE, WAPE, R2, and nonzero-only MAPE with full disclosure."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    n = int(len(y_t))
    mae = float(mean_absolute_error(y_t, y_p))
    rmse = float(root_mean_squared_error(y_t, y_p))
    denom = float(np.abs(y_t).sum())
    wape = round(float(np.abs(y_t - y_p).sum() / denom), 4) if denom > 0.0 else None
    r2 = round(float(r2_score(y_t, y_p)), 4) if float(np.var(y_t)) > 0.0 else None

    nonzero_mask = y_t > 0.0
    nonzero_count = int(nonzero_mask.sum())
    excluded_zeros = int(n - nonzero_count)
    if nonzero_count > 0:
        mape_pct = round(
            float(np.mean(np.abs(y_t[nonzero_mask] - y_p[nonzero_mask]) / y_t[nonzero_mask]) * 100.0),
            2,
        )
    else:
        mape_pct = None

    return {
        "n_observations": n,
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "wape": wape,
        "r2": r2,
        "mape_nonzero_pct": mape_pct,
        "mape_excluded_zero_targets": excluded_zeros,
    }


def compute_overflow_event_metrics(
    y_true: np.ndarray,
    raw_score: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute sparse overflow event detection metrics (undefined when zero positives)."""
    y_bin = (np.asarray(y_true, dtype=float) > 0.0).astype(int)
    pred_bin = (np.asarray(raw_score, dtype=float) >= threshold).astype(int)
    pos_events = int(y_bin.sum())
    n_obs = int(len(y_bin))
    pred_events = int(pred_bin.sum())
    fn = int(((y_bin == 1) & (pred_bin == 0)).sum())
    fp = int(((y_bin == 0) & (pred_bin == 1)).sum())
    tp = int(((y_bin == 1) & (pred_bin == 1)).sum())

    if pos_events == 0:
        return {
            "evaluated_observations": n_obs,
            "positive_events": 0,
            "predicted_events": pred_events,
            "threshold": threshold,
            "precision": None,
            "recall": None,
            "f1": None,
            "false_negatives": 0,
            "false_positives": fp,
            "note": "undefined (0 positive overflow events in slice)",
        }

    prec = float(precision_score(y_bin, pred_bin, zero_division=0))
    rec = float(recall_score(y_bin, pred_bin, zero_division=0))
    f1 = float(f1_score(y_bin, pred_bin, zero_division=0))
    return {
        "evaluated_observations": n_obs,
        "positive_events": pos_events,
        "predicted_events": pred_events,
        "true_positives": tp,
        "threshold": threshold,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "false_negatives": fn,
        "false_positives": fp,
    }


def _lookup_seasonal_naive_24h(
    test_df: pd.DataFrame,
    target_kind: str,
    horizon: int,
    raw_occ_df: pd.DataFrame | None,
) -> np.ndarray:
    """Return same-hour-yesterday reference (target_ts - 24h <= issue_timestamp)."""
    source_col = "occupied_beds" if target_kind == "occupied_beds" else "unmet_bed_demand"
    if horizon == 24:
        return test_df[source_col].to_numpy(dtype=float)
    if raw_occ_df is not None:
        raw = raw_occ_df.copy()
        raw["ts"] = pd.to_datetime(raw["timestamp"], utc=True)
        lookup = raw.set_index(["department_code", "ts"])[source_col]
        issue_ts = pd.to_datetime(test_df["issue_timestamp"], utc=True)
        target_ts = pd.to_datetime(test_df[f"target_timestamp_{horizon}h"], utc=True)
        ref_ts = target_ts - pd.Timedelta(hours=24)
        # Guarantee causal constraint: reference timestamp is never after issuance
        assert (ref_ts <= issue_ts).all(), "Seasonal naive reference crossed issue_timestamp!"
        idx = pd.MultiIndex.from_arrays([test_df["department_code"], ref_ts])
        vals = lookup.reindex(idx).to_numpy(dtype=float)
        if not np.isnan(vals).any():
            return vals
    return test_df[f"{source_col}_lag_24h"].to_numpy(dtype=float)


def _generate_plots(
    test_df: pd.DataFrame,
    predictions: dict[str, dict[int, dict[str, np.ndarray]]],
    raw_unmet_preds: dict[int, dict[str, np.ndarray]],
    eval_results: dict[str, Any],
    xgb_models: dict[tuple[str, int], Any],
    encoded_feature_names: list[str],
    plots_dir: Path,
) -> list[str]:
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[str] = []

    # 1. Actual vs Predicted Occupancy (24h horizon, last 7 days per department)
    fig, axes = plt.subplots(3, 2, figsize=(13, 10), sharex=False)
    axes_flat = axes.flatten()
    h_plot = 24 if 24 in predictions["occupied_beds"] else sorted(predictions["occupied_beds"].keys())[-1]
    y_true_all = test_df[f"target_occupied_beds_{h_plot}h"].to_numpy(dtype=float)
    y_xgb_all = predictions["occupied_beds"][h_plot]["XGBoost"]
    y_pers_all = predictions["occupied_beds"][h_plot]["Persistence"]
    target_ts_all = pd.to_datetime(test_df[f"target_timestamp_{h_plot}h"], utc=True)

    for idx, dept in enumerate(SUPPORTED_DEPARTMENTS):
        ax = axes_flat[idx]
        mask = (test_df["department_code"] == dept).to_numpy()
        ts_dept = target_ts_all[mask].iloc[-168:]
        yt = y_true_all[mask][-168:]
        yp = y_xgb_all[mask][-168:]
        yb = y_pers_all[mask][-168:]
        ax.plot(ts_dept, yt, label="Actual", color="#1b365d", linewidth=1.6)
        ax.plot(ts_dept, yp, label="XGBoost", color="#0f9d58", linewidth=1.4)
        ax.plot(ts_dept, yb, label="Persistence", color="#9aa0a6", linestyle="--", linewidth=1.0)
        ax.set_title(f"{dept} ({h_plot}h Horizon - Last 7 Days of Test)")
        ax.set_ylabel("Occupied Beds")
        ax.tick_params(axis="x", rotation=25, labelsize=8)
        if idx == 0:
            ax.legend(fontsize=8)
    axes_flat[-1].axis("off")
    fig.suptitle("Actual vs Predicted Bed Occupancy (Test Partition)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    p1 = plots_dir / "actual_vs_predicted_occupancy.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved_paths.append(str(p1))

    # 2. Forecast Error Comparison by Department (Occupied Beds, RMSE & MAE across models)
    horizons = sorted(predictions["occupied_beds"].keys())
    h_ref = 6 if 6 in horizons else horizons[0]
    fig, ax = plt.subplots(figsize=(10, 5))
    models_order = ["Persistence", "SeasonalNaive24h", "RandomForest", "XGBoost"]
    x = np.arange(len(SUPPORTED_DEPARTMENTS))
    width = 0.2
    colors = ["#9aa0a6", "#fbbc04", "#4285f4", "#0f9d58"]
    for m_idx, m_name in enumerate(models_order):
        maes = [
            eval_results["occupied_beds"][str(h_ref)]["by_department"][d][m_name]["mae"]
            for d in SUPPORTED_DEPARTMENTS
        ]
        ax.bar(x + (m_idx - 1.5) * width, maes, width=width, label=m_name, color=colors[m_idx])
    ax.set_xticks(x)
    ax.set_xticklabels(SUPPORTED_DEPARTMENTS)
    ax.set_ylabel("MAE (Beds)")
    ax.set_title(f"Occupied Bed MAE by Department ({h_ref}h Horizon, Test Set)")
    ax.legend()
    fig.tight_layout()
    p2 = plots_dir / "error_by_department.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved_paths.append(str(p2))

    # 3. Forecast Error by Horizon (XGBoost vs Baselines for Occupied Beds)
    fig, ax = plt.subplots(figsize=(9, 5))
    for m_idx, m_name in enumerate(models_order):
        rmses = [eval_results["occupied_beds"][str(h)]["overall"][m_name]["rmse"] for h in horizons]
        ax.plot(horizons, rmses, marker="o", label=m_name, color=colors[m_idx], linewidth=2)
    ax.set_xticks(horizons)
    ax.set_xlabel("Forecast Horizon (Hours)")
    ax.set_ylabel("RMSE (Beds)")
    ax.set_title("Occupied Bed Forecast RMSE Across Horizons (Test Set)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    p3 = plots_dir / "error_by_horizon.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved_paths.append(str(p3))

    # 4. Baseline vs XGBoost Side-by-Side (MAE on Occupied Beds across all horizons)
    fig, ax = plt.subplots(figsize=(10, 5))
    xh = np.arange(len(horizons))
    for m_idx, m_name in enumerate(models_order):
        maes = [eval_results["occupied_beds"][str(h)]["overall"][m_name]["mae"] for h in horizons]
        ax.bar(xh + (m_idx - 1.5) * width, maes, width=width, label=m_name, color=colors[m_idx])
    ax.set_xticks(xh)
    ax.set_xticklabels([f"{h}h" for h in horizons])
    ax.set_ylabel("MAE (Beds)")
    ax.set_title("Baseline vs XGBoost Overall MAE Comparison (Occupied Beds)")
    ax.legend()
    fig.tight_layout()
    p4 = plots_dir / "baseline_vs_xgboost.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved_paths.append(str(p4))

    # 5. Feature Importance (Top 15 Gain/Importance for 6h Occupied Beds XGBoost)
    imp_model = xgb_models[("occupied_beds", h_ref)]
    importances = np.asarray(imp_model.feature_importances_, dtype=float)
    top_idx = np.argsort(importances)[-15:]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(
        [encoded_feature_names[i] for i in top_idx],
        importances[top_idx],
        color="#1b365d",
    )
    ax.set_xlabel("XGBoost Feature Importance (Gain Share)")
    ax.set_title(f"Top 15 Features — XGBoost Occupied Beds ({h_ref}h Horizon)")
    fig.tight_layout()
    p5 = plots_dir / "feature_importance.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved_paths.append(str(p5))

    # 6. Overflow Event Detection Evaluation (Unmet Bed Demand F1 & Recall across horizons)
    fig, ax = plt.subplots(figsize=(9, 5))
    xgb_prec = [
        eval_results["unmet_bed_demand"][str(h)]["event_detection"]["XGBoost"]["precision"] or 0.0
        for h in horizons
    ]
    xgb_rec = [
        eval_results["unmet_bed_demand"][str(h)]["event_detection"]["XGBoost"]["recall"] or 0.0
        for h in horizons
    ]
    xgb_f1 = [
        eval_results["unmet_bed_demand"][str(h)]["event_detection"]["XGBoost"]["f1"] or 0.0
        for h in horizons
    ]
    rf_f1 = [
        eval_results["unmet_bed_demand"][str(h)]["event_detection"]["RandomForest"]["f1"] or 0.0
        for h in horizons
    ]
    ax.plot(horizons, xgb_prec, marker="o", label="XGBoost Precision", color="#4285f4")
    ax.plot(horizons, xgb_rec, marker="s", label="XGBoost Recall", color="#0f9d58")
    ax.plot(horizons, xgb_f1, marker="^", label="XGBoost F1", color="#1b365d", linewidth=2)
    ax.plot(horizons, rf_f1, marker="x", linestyle="--", label="RandomForest F1", color="#ea4335")
    ax.set_xticks(horizons)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Forecast Horizon (Hours)")
    ax.set_ylabel("Score")
    ax.set_title("Sparse Overflow Event Detection (unmet_bed_demand > 0, Test Set)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    p6 = plots_dir / "overflow_event_detection.png"
    fig.savefig(p6, dpi=150)
    plt.close(fig)
    saved_paths.append(str(p6))

    return saved_paths


def evaluate_bed_models(
    processed_dir: Path | None = None,
    model_dir: Path | None = None,
    raw_dir: Path | None = None,
    eval_dir: Path | None = None,
    *,
    generate_plots: bool = True,
) -> dict[str, Any]:
    """Run full held-out test evaluation across all models, departments, and horizons."""
    proc_dir = Path(processed_dir) if processed_dir is not None else DEFAULT_PROCESSED_DIR
    art_dir = Path(model_dir) if model_dir is not None else DEFAULT_MODEL_DIR
    out_dir = Path(eval_dir) if eval_dir is not None else DEFAULT_EVAL_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    metadata, xgb_models = load_bed_forecast_bundle(model_dir=art_dir)
    test_path = proc_dir / "bed_forecast_test.csv"
    test_df = pd.read_csv(test_path)

    raw_occ_df: pd.DataFrame | None = None
    raw_occ_path = (Path(raw_dir) if raw_dir is not None else DEFAULT_RAW_DIR) / "bed_occupancy_history.csv"
    if raw_occ_path.exists():
        raw_occ_df = pd.read_csv(raw_occ_path)

    raw_feature_names = list(metadata["raw_feature_names"])
    encoded_feature_names = list(metadata["encoded_feature_names"])
    horizons = [int(h) for h in metadata["forecast_horizons"]]

    x_test, _ = encode_bed_feature_matrix(
        test_df,
        raw_feature_names=raw_feature_names,
        encoded_feature_names=encoded_feature_names,
    )
    test_capacity = test_df["total_capacity"].to_numpy(dtype=float)

    results: dict[str, Any] = {"occupied_beds": {}, "unmet_bed_demand": {}}
    predictions: dict[str, dict[int, dict[str, np.ndarray]]] = {"occupied_beds": {}, "unmet_bed_demand": {}}
    raw_unmet_preds: dict[int, dict[str, np.ndarray]] = {}
    best_by_target_horizon: dict[str, str] = {}

    for target_kind in ("occupied_beds", "unmet_bed_demand"):
        for h in horizons:
            target_col = f"target_{target_kind}_{h}h"
            y_true = test_df[target_col].to_numpy(dtype=float)

            # 1. Persistence
            pers_col = "occupied_beds" if target_kind == "occupied_beds" else "unmet_bed_demand"
            raw_pers = test_df[pers_col].to_numpy(dtype=float)

            # 2. Seasonal Naive 24h
            raw_seas = _lookup_seasonal_naive_24h(test_df, target_kind, h, raw_occ_df)

            # 3. RandomForest baseline
            rf_path = art_dir / metadata["artifacts"][f"{target_kind}_{h}h"]["rf_baseline_filename"]
            rf_model = joblib.load(rf_path)
            raw_rf = np.asarray(rf_model.predict(x_test), dtype=float)

            # 4. XGBoost
            xgb_model = xgb_models[(target_kind, h)]
            raw_xgb = np.asarray(xgb_model.predict(x_test), dtype=float)

            raw_map = {
                "Persistence": raw_pers,
                "SeasonalNaive24h": raw_seas,
                "RandomForest": raw_rf,
                "XGBoost": raw_xgb,
            }
            if target_kind == "occupied_beds":
                post_map = {
                    k: postprocess_occupancy_predictions(v, test_capacity) for k, v in raw_map.items()
                }
            else:
                post_map = {k: postprocess_unmet_predictions(v) for k, v in raw_map.items()}
                raw_unmet_preds[h] = raw_map

            predictions[target_kind][h] = post_map

            overall_metrics = {
                m_name: compute_regression_metrics(y_true, y_pred)
                for m_name, y_pred in post_map.items()
            }
            best_model_name = min(
                overall_metrics.keys(),
                key=lambda k: (overall_metrics[k]["rmse"], overall_metrics[k]["mae"]),
            )
            best_by_target_horizon[f"{target_kind}_{h}h"] = best_model_name

            by_dept: dict[str, Any] = {}
            for dept in SUPPORTED_DEPARTMENTS:
                mask = (test_df["department_code"] == dept).to_numpy()
                by_dept[dept] = {
                    m_name: compute_regression_metrics(y_true[mask], y_pred[mask])
                    for m_name, y_pred in post_map.items()
                }

            horizon_entry: dict[str, Any] = {
                "best_model_by_rmse": best_model_name,
                "overall": overall_metrics,
                "by_department": by_dept,
            }

            if target_kind == "unmet_bed_demand":
                xgb_thr = float(metadata["event_thresholds"][str(h)])
                thr_by_model = {
                    "Persistence": 1.0,
                    "SeasonalNaive24h": 1.0,
                    "RandomForest": 0.25,
                    "XGBoost": xgb_thr,
                }
                horizon_entry["event_detection"] = {
                    m_name: compute_overflow_event_metrics(y_true, raw_map[m_name], thr_by_model[m_name])
                    for m_name in raw_map
                }
                horizon_entry["event_detection_by_department"] = {
                    dept: {
                        m_name: compute_overflow_event_metrics(
                            y_true[(test_df["department_code"] == dept).to_numpy()],
                            raw_map[m_name][(test_df["department_code"] == dept).to_numpy()],
                            thr_by_model[m_name],
                        )
                        for m_name in raw_map
                    }
                    for dept in SUPPORTED_DEPARTMENTS
                }

            results[target_kind][str(h)] = horizon_entry

    plot_paths: list[str] = []
    if generate_plots:
        plot_paths = _generate_plots(
            test_df=test_df,
            predictions=predictions,
            raw_unmet_preds=raw_unmet_preds,
            eval_results=results,
            xgb_models=xgb_models,
            encoded_feature_names=encoded_feature_names,
            plots_dir=out_dir / "plots",
        )

    summary = {
        "model_version": metadata["model_version"],
        "test_observations": int(len(test_df)),
        "test_date_range": metadata["date_ranges"]["test"],
        "best_model_by_target_horizon": best_by_target_horizon,
        "results": results,
        "plot_paths": plot_paths,
    }

    (out_dir / "bed_forecast_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_markdown_report(summary, out_dir / "bed_forecast_report.md")

    # Sync test evaluation summary into model_metadata.json
    metadata["test_evaluation_summary"] = {
        "test_observations": int(len(test_df)),
        "best_model_by_target_horizon": best_by_target_horizon,
        "occupied_beds_overall": {
            str(h): results["occupied_beds"][str(h)]["overall"] for h in horizons
        },
        "unmet_bed_demand_overall": {
            str(h): results["unmet_bed_demand"][str(h)]["overall"] for h in horizons
        },
    }
    (art_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return summary


def _write_markdown_report(summary: dict[str, Any], path: Path) -> None:
    lines = [
        "# Bed Demand Forecasting — Test Set Evaluation Report",
        "",
        f"- **Model Version:** `{summary['model_version']}`",
        f"- **Test Observations:** `{summary['test_observations']}`",
        f"- **Test Date Range (UTC):** `{summary['test_date_range'][0]}` to `{summary['test_date_range'][1]}`",
        "",
        "> **Synthetic Evaluation Notice:** All metrics are measured strictly on held-out synthetic test observations (`seed=42`). Models are not clinically validated.",
        "",
        "## 1. Occupied Beds (`target_occupied_beds_{h}h`)",
        "",
        "| Horizon | Model | MAE | RMSE | WAPE | R² |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for h_str, entry in summary["results"]["occupied_beds"].items():
        for m_name, m in entry["overall"].items():
            lines.append(
                f"| {h_str}h | {m_name} | {m['mae']:.4f} | {m['rmse']:.4f} | "
                f"{m['wape'] if m['wape'] is not None else 'N/A'} | "
                f"{m['r2'] if m['r2'] is not None else 'N/A'} |"
            )

    lines.extend([
        "",
        "## 2. Unmet Bed Demand (`target_unmet_bed_demand_{h}h`)",
        "",
        "| Horizon | Model | MAE | RMSE | WAPE | Pos Events | Precision | Recall | F1 | False Negatives |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for h_str, entry in summary["results"]["unmet_bed_demand"].items():
        for m_name, m in entry["overall"].items():
            ev = entry["event_detection"][m_name]
            lines.append(
                f"| {h_str}h | {m_name} | {m['mae']:.4f} | {m['rmse']:.4f} | "
                f"{m['wape'] if m['wape'] is not None else 'N/A'} | {ev['positive_events']} | "
                f"{ev['precision'] if ev['precision'] is not None else 'undefined'} | "
                f"{ev['recall'] if ev['recall'] is not None else 'undefined'} | "
                f"{ev['f1'] if ev['f1'] is not None else 'undefined'} | {ev['false_negatives']} |"
            )

    lines.extend(["", "## 3. Limitations", "- `MED` contains `0` positive overflow events in both validation and test partitions; per-department precision/recall/F1 for `MED` are reported as `undefined`.", "- Sparse hourly overflow events (~1% positive rate) limit regression R² on `unmet_bed_demand`."])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained bed demand models on held-out test set.")
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = evaluate_bed_models(
        processed_dir=args.processed_dir,
        model_dir=args.model_dir,
        raw_dir=args.raw_dir,
        eval_dir=args.eval_dir,
        generate_plots=True,
    )
    print(f"Evaluation complete on {summary['test_observations']} test rows:")
    for k, best in summary["best_model_by_target_horizon"].items():
        print(f"  - {k}: best_by_rmse={best}")


if __name__ == "__main__":
    main()
