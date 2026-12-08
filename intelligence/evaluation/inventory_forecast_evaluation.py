"""Evaluation suite and Matplotlib plots for cumulative inventory consumption forecasting.

Evaluates Previous-Day Persistence, Historical 7-Day Average, 7-Day Seasonal Naive,
RandomForestRegressor, and XGBoost across all 8 SKUs, 5 departments, 7 categories,
normal vs synthetic surge periods, and projected depletion scenarios.

Scale-normalized WAPE and R2 are used for cross-SKU summaries; raw MAE/RMSE are
always reported per SKU alongside native measurement units.

Usage:
    python -m intelligence.evaluation.inventory_forecast_evaluation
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
from intelligence.evaluation.bed_forecast_evaluation import DEFAULT_EVAL_DIR
from intelligence.forecasting.admission_forecast import postprocess_cumulative_matrix
from intelligence.forecasting.bed_forecast import SUPPORTED_DEPARTMENTS
from intelligence.forecasting.inventory_forecast import (
    DEFAULT_INVENTORY_MODEL_DIR,
    SKU_CATALOG,
    SUPPORTED_CATEGORIES,
    SUPPORTED_SKUS,
    assess_inventory_stock,
    encode_inventory_feature_matrix,
    load_inventory_forecast_bundle,
)
from intelligence.forecasting.preprocessing import DEFAULT_PROCESSED_DIR, DEFAULT_RAW_DIR


def compute_inventory_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Extend regression metrics with underprediction frequency."""
    base = compute_admission_metrics(y_true, y_pred)
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    under_freq = float(np.mean(y_p < y_t)) if len(y_t) > 0 else 0.0
    base["underprediction_rate"] = round(under_freq, 4)
    return base


def _resolve_roll_mean_col(columns: pd.Index) -> str:
    preferred = "quantity_consumed_roll_mean_7d"
    if preferred in columns:
        return preferred
    prefix = "quantity_consumed_roll_mean_"
    cands = [c for c in columns if c.startswith(prefix) and c.endswith("d")]
    if cands:
        return max(cands, key=lambda c: int(c[len(prefix) : -1]))
    return "quantity_consumed"


def _lookup_seasonal_naive_7d(
    test_df: pd.DataFrame,
    horizon: int,
    raw_inv_df: pd.DataFrame | None,
) -> np.ndarray:
    """Cumulative consumption over last week's matching window (D - 7d, D + h - 7d]."""
    roll_col = _resolve_roll_mean_col(test_df.columns)
    if raw_inv_df is None:
        return test_df[roll_col].to_numpy(dtype=float) * float(horizon)

    raw = raw_inv_df.copy()
    raw["dt"] = pd.to_datetime(raw["date"], utc=True).dt.floor("D")
    lookup = raw.set_index(["sku", "department_code", "dt"])["quantity_consumed"]

    issue_dt = pd.to_datetime(test_df["issue_date"], utc=True).dt.floor("D")
    total = np.zeros(len(test_df), dtype=float)
    for step in range(1, horizon + 1):
        ref_dt = issue_dt + pd.Timedelta(days=step - 7)
        assert (ref_dt <= issue_dt).all(), "Seasonal naive 7d reference crossed issue_date!"
        idx = pd.MultiIndex.from_arrays([test_df["sku"], test_df["department_code"], ref_dt])
        vals = lookup.reindex(idx).to_numpy(dtype=float)
        if np.isnan(vals).any():
            return test_df[roll_col].to_numpy(dtype=float) * float(horizon)
        total += vals
    return total


def _scale_normalized_group_summary(
    y_true: np.ndarray,
    preds_map: dict[str, np.ndarray],
    group_series: pd.Series,
    sku_series: pd.Series,
    group_values: tuple[str, ...],
) -> dict[str, Any]:
    """Compute scale-normalized mean per-SKU WAPE & underprediction rate for each group."""
    out: dict[str, Any] = {}
    for g_val in group_values:
        g_mask = (group_series == g_val).to_numpy()
        if not g_mask.any():
            continue
        out[g_val] = {"n_observations": int(g_mask.sum()), "models": {}}
        for m_name, y_pred in preds_map.items():
            sku_wapes: list[float] = []
            for sku in SUPPORTED_SKUS:
                sm = g_mask & (sku_series == sku).to_numpy()
                if not sm.any():
                    continue
                denom = float(np.abs(y_true[sm]).sum())
                if denom > 0.0:
                    sku_wapes.append(float(np.abs(y_true[sm] - y_pred[sm]).sum() / denom))
            out[g_val]["models"][m_name] = {
                "mean_per_sku_wape": round(float(np.mean(sku_wapes)), 4) if sku_wapes else None,
                "underprediction_rate": round(float(np.mean(y_pred[g_mask] < y_true[g_mask])), 4),
            }
    return out


def _generate_plots(
    test_df: pd.DataFrame,
    preds_by_model: dict[str, dict[int, np.ndarray]],
    eval_results: dict[str, Any],
    xgb_models: dict[tuple[int, str], Any],
    selected_arch: str,
    encoded_feature_names: list[str],
    plots_dir: Path,
) -> list[str]:
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    horizons = sorted(int(h) for h in eval_results["by_horizon"].keys())
    h_ref = 7 if 7 in horizons else horizons[-1]
    models_order = [
        "PrevDayPersistence",
        "Historical7dAverage",
        "SeasonalNaive7d",
        "RandomForest",
        "XGBoost",
    ]
    colors = ["#9aa0a6", "#ab47bc", "#fbbc04", "#4285f4", "#0f9d58"]

    # 1. Actual vs Predicted Cumulative 7d Consumption (ER across 4 representative SKUs)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    axes_flat = axes.flatten()
    rep_skus = ("SUP-GLV-001", "SUP-SYR-003", "SUP-IVF-004", "SUP-SUT-005")
    y_true_ref = test_df[f"target_cum_consumed_{h_ref}d"].to_numpy(dtype=float)
    y_xgb_ref = preds_by_model["XGBoost"][h_ref]
    y_avg_ref = preds_by_model["Historical7dAverage"][h_ref]
    ts_ref = pd.to_datetime(test_df[f"target_date_{h_ref}d"], utc=True)

    for idx, sku in enumerate(rep_skus):
        ax = axes_flat[idx]
        mask = ((test_df["sku"] == sku) & (test_df["department_code"] == "ER")).to_numpy()
        ax.plot(ts_ref[mask], y_true_ref[mask], label="Actual", color="#1b365d", linewidth=1.6)
        ax.plot(ts_ref[mask], y_xgb_ref[mask], label="XGBoost", color="#0f9d58", linewidth=1.4)
        ax.plot(ts_ref[mask], y_avg_ref[mask], label="Hist7dAvg", color="#9aa0a6", linestyle="--", linewidth=1.0)
        unit = SKU_CATALOG[sku]["unit"]
        ax.set_title(f"{sku} — ER ({h_ref}d Cumulative, {unit})")
        ax.set_ylabel(f"Consumed ({unit})")
        ax.tick_params(axis="x", rotation=25, labelsize=8)
        if idx == 0:
            ax.legend(fontsize=8)
    fig.suptitle(f"Actual vs Predicted {h_ref}-Day Inventory Consumption (Test Set)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    p1 = plots_dir / "inventory_actual_vs_predicted.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(str(p1))

    # 2. Scale-Normalized WAPE by SKU
    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(SUPPORTED_SKUS))
    width = 0.16
    for m_idx, m_name in enumerate(models_order):
        wapes = [
            eval_results["by_horizon"][str(h_ref)]["by_sku"][sku]["models"][m_name]["wape"] or 0.0
            for sku in SUPPORTED_SKUS
        ]
        ax.bar(x + (m_idx - 2.0) * width, wapes, width=width, label=m_name, color=colors[m_idx])
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s}\n({SKU_CATALOG[s]['unit']})" for s in SUPPORTED_SKUS], fontsize=8)
    ax.set_ylabel("WAPE (Scale-Normalized)")
    ax.set_title(f"Scale-Normalized Forecast WAPE by SKU ({h_ref}d Horizon, Test Set)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    p2 = plots_dir / "inventory_error_by_sku.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(str(p2))

    # 3. Scale-Normalized WAPE by Department
    fig, ax = plt.subplots(figsize=(10, 5))
    xd = np.arange(len(SUPPORTED_DEPARTMENTS))
    for m_idx, m_name in enumerate(models_order):
        wapes = [
            eval_results["by_horizon"][str(h_ref)]["by_department"][d]["models"][m_name]["mean_per_sku_wape"] or 0.0
            for d in SUPPORTED_DEPARTMENTS
        ]
        ax.bar(xd + (m_idx - 2.0) * width, wapes, width=width, label=m_name, color=colors[m_idx])
    ax.set_xticks(xd)
    ax.set_xticklabels(SUPPORTED_DEPARTMENTS)
    ax.set_ylabel("Mean Per-SKU WAPE")
    ax.set_title(f"Mean Per-SKU WAPE by Department ({h_ref}d Horizon, Test Set)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    p3 = plots_dir / "inventory_error_by_department.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(str(p3))

    # 4. Mean Per-SKU WAPE by Horizon
    fig, ax = plt.subplots(figsize=(9, 5))
    for m_idx, m_name in enumerate(models_order):
        wapes = [eval_results["by_horizon"][str(h)]["scale_normalized_overall"][m_name]["mean_per_sku_wape"] for h in horizons]
        ax.plot(horizons, wapes, marker="o", label=m_name, color=colors[m_idx], linewidth=2)
    ax.set_xticks(horizons)
    ax.set_xlabel("Forecast Horizon (Days)")
    ax.set_ylabel("Mean Per-SKU WAPE")
    ax.set_title("Scale-Normalized Inventory WAPE Across Horizons (1d, 3d, 7d)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    p4 = plots_dir / "inventory_error_by_horizon.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(str(p4))

    # 5. Baseline vs XGBoost Bar Comparison
    fig, ax = plt.subplots(figsize=(10, 5))
    xh = np.arange(len(horizons))
    for m_idx, m_name in enumerate(models_order):
        wapes = [eval_results["by_horizon"][str(h)]["scale_normalized_overall"][m_name]["mean_per_sku_wape"] for h in horizons]
        ax.bar(xh + (m_idx - 2.0) * width, wapes, width=width, label=m_name, color=colors[m_idx])
    ax.set_xticks(xh)
    ax.set_xticklabels([f"{h}d" for h in horizons])
    ax.set_ylabel("Mean Per-SKU WAPE")
    ax.set_title("Baseline vs XGBoost Mean Per-SKU WAPE (1d, 3d, 7d)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    p5 = plots_dir / "inventory_baseline_vs_xgboost.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved.append(str(p5))

    # 6. Normal vs Synthetic Surge WAPE
    fig, ax = plt.subplots(figsize=(9, 5))
    norm_w = [
        eval_results["by_horizon"][str(h)]["normal_vs_surge"]["normal"]["XGBoost"]["mean_per_sku_wape"]
        for h in horizons
    ]
    surge_w = [
        (eval_results["by_horizon"][str(h)]["normal_vs_surge"]["surge"]["XGBoost"]["mean_per_sku_wape"]
         if eval_results["by_horizon"][str(h)]["normal_vs_surge"]["surge"] is not None else 0.0)
        for h in horizons
    ]
    hist_surge_w = [
        (eval_results["by_horizon"][str(h)]["normal_vs_surge"]["surge"]["Historical7dAverage"]["mean_per_sku_wape"]
         if eval_results["by_horizon"][str(h)]["normal_vs_surge"]["surge"] is not None else 0.0)
        for h in horizons
    ]
    w2 = 0.25
    ax.bar(xh - w2, norm_w, width=w2, label="XGBoost (Normal)", color="#0f9d58")
    ax.bar(xh, surge_w, width=w2, label="XGBoost (Surge)", color="#ea4335")
    ax.bar(xh + w2, hist_surge_w, width=w2, label="Hist7dAvg (Surge)", color="#9aa0a6")
    ax.set_xticks(xh)
    ax.set_xticklabels([f"{h}d" for h in horizons])
    ax.set_ylabel("Mean Per-SKU WAPE")
    ax.set_title("Normal vs Synthetic Surge Inventory Consumption WAPE (Test Set)")
    ax.legend()
    fig.tight_layout()
    p6 = plots_dir / "inventory_normal_vs_surge.png"
    fig.savefig(p6, dpi=150)
    plt.close(fig)
    saved.append(str(p6))

    # 7. Feature Importance
    if selected_arch == "sku_specific":
        scope = "SUP-GLV-001"
    elif selected_arch == "department_specific":
        scope = "ER"
    else:
        scope = "POOLED"
    imp_model = xgb_models[(h_ref, scope)]
    importances = np.asarray(imp_model.feature_importances_, dtype=float)
    top_idx = np.argsort(importances)[-15:]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh([encoded_feature_names[i] for i in top_idx], importances[top_idx], color="#1b365d")
    ax.set_xlabel("XGBoost Feature Importance (Gain Share)")
    ax.set_title(f"Top 15 Features — XGBoost Inventory Consumption ({h_ref}d, {scope})")
    fig.tight_layout()
    p7 = plots_dir / "inventory_feature_importance.png"
    fig.savefig(p7, dpi=150)
    plt.close(fig)
    saved.append(str(p7))

    # 8. Example Projected Stock Depletion Scenarios (SUP-IVF-004, bags)
    fig, ax = plt.subplots(figsize=(9, 5))
    sample_preds = {1: 18, 3: 54, 7: 126}
    scenarios = [
        ("Sufficient Stock (220)", 220, None, "#0f9d58"),
        ("Reorder Triggered (140)", 140, None, "#fbbc04"),
        ("Depletion Risk (80)", 80, None, "#ea4335"),
        ("Late Delivery d5 +100 (80)", 80, [{"arrival_day": 5, "quantity": 100}], "#4285f4"),
    ]
    days_axis = [0, 1, 3, 7]
    for label, start_stk, repl, color in scenarios:
        balances = [start_stk]
        for h in (1, 3, 7):
            ass = assess_inventory_stock(
                current_stock=start_stk,
                predicted_consumption=sample_preds[h],
                forecast_days=h,
                reorder_threshold=120,
                issue_timestamp="2026-12-07T00:00:00+00:00",
                predictions_by_horizon=sample_preds,
                confirmed_replenishments=repl,
            )
            balances.append(ass["projected_stock_balance"])
        ax.plot(days_axis, balances, marker="o", label=label, color=color, linewidth=2)
    ax.axhline(120, color="#5f6368", linestyle="--", linewidth=1, label="Reorder Threshold (120)")
    ax.axhline(0, color="#000000", linestyle=":", linewidth=1, label="Zero Stock Line")
    ax.set_xticks(days_axis)
    ax.set_xlabel("Days Ahead")
    ax.set_ylabel("Projected Net Stock Balance (bags)")
    ax.set_title("Illustrative Inventory Depletion & Replenishment Scenarios (SUP-IVF-004)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    p8 = plots_dir / "inventory_depletion_scenarios.png"
    fig.savefig(p8, dpi=150)
    plt.close(fig)
    saved.append(str(p8))

    return saved


def evaluate_inventory_models(
    processed_dir: Path | None = None,
    model_dir: Path | None = None,
    raw_dir: Path | None = None,
    eval_dir: Path | None = None,
    *,
    generate_plots: bool = True,
) -> dict[str, Any]:
    """Evaluate all inventory consumption models on identical held-out test data."""
    proc_dir = Path(processed_dir) if processed_dir is not None else DEFAULT_PROCESSED_DIR
    art_dir = Path(model_dir) if model_dir is not None else DEFAULT_INVENTORY_MODEL_DIR
    out_dir = Path(eval_dir) if eval_dir is not None else DEFAULT_EVAL_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    metadata, xgb_models = load_inventory_forecast_bundle(model_dir=art_dir)
    test_df = pd.read_csv(proc_dir / "inventory_cum_forecast_test.csv")

    raw_inv_df: pd.DataFrame | None = None
    raw_inv_path = (Path(raw_dir) if raw_dir is not None else DEFAULT_RAW_DIR) / "inventory_consumption_history.csv"
    if raw_inv_path.exists():
        raw_inv_df = pd.read_csv(raw_inv_path)

    raw_feature_names = list(metadata["raw_feature_names"])
    encoded_feature_names = list(metadata["encoded_feature_names"])
    horizons = sorted(int(h) for h in metadata["forecast_horizons"])
    arch = metadata.get("selected_architecture", "pooled")

    x_test, _ = encode_inventory_feature_matrix(
        test_df,
        raw_feature_names=raw_feature_names,
        encoded_feature_names=encoded_feature_names,
    )

    roll_col = _resolve_roll_mean_col(test_df.columns)
    raw_by_model: dict[str, dict[int, np.ndarray]] = {
        "PrevDayPersistence": {},
        "Historical7dAverage": {},
        "SeasonalNaive7d": {},
        "RandomForest": {},
        "XGBoost": {},
    }

    for h in horizons:
        raw_by_model["PrevDayPersistence"][h] = test_df["quantity_consumed"].to_numpy(dtype=float) * float(h)
        raw_by_model["Historical7dAverage"][h] = test_df[roll_col].to_numpy(dtype=float) * float(h)
        raw_by_model["SeasonalNaive7d"][h] = _lookup_seasonal_naive_7d(test_df, h, raw_inv_df)

        rf_path = art_dir / metadata["artifacts"][f"cum_consumed_{h}d"]["rf_baseline_filename"]
        rf_model = joblib.load(rf_path)
        raw_by_model["RandomForest"][h] = np.asarray(rf_model.predict(x_test), dtype=float)

        if arch == "sku_specific":
            pred = np.zeros(len(test_df), dtype=float)
            for sku in SUPPORTED_SKUS:
                mask = (test_df["sku"] == sku).to_numpy()
                pred[mask] = xgb_models[(h, sku)].predict(x_test.loc[mask])
            raw_by_model["XGBoost"][h] = pred
        elif arch == "department_specific":
            pred = np.zeros(len(test_df), dtype=float)
            for dept in SUPPORTED_DEPARTMENTS:
                mask = (test_df["department_code"] == dept).to_numpy()
                pred[mask] = xgb_models[(h, dept)].predict(x_test.loc[mask])
            raw_by_model["XGBoost"][h] = pred
        else:
            raw_by_model["XGBoost"][h] = np.asarray(xgb_models[(h, "POOLED")].predict(x_test), dtype=float)

    post_by_model = {
        m_name: postprocess_cumulative_matrix(raw_map, horizons)[1]
        for m_name, raw_map in raw_by_model.items()
    }

    by_horizon: dict[str, Any] = {}
    best_by_horizon: dict[str, str] = {}

    for h in horizons:
        y_true = test_df[f"target_cum_consumed_{h}d"].to_numpy(dtype=float)
        preds_h = {m_name: post_by_model[m_name][h] for m_name in post_by_model}

        # Per-SKU metrics (native physical units preserved!)
        by_sku: dict[str, Any] = {}
        for sku in SUPPORTED_SKUS:
            mask = (test_df["sku"] == sku).to_numpy()
            by_sku[sku] = {
                "unit": SKU_CATALOG[sku]["unit"],
                "category": SKU_CATALOG[sku]["category"],
                "models": {
                    m_name: compute_inventory_metrics(y_true[mask], y_pred[mask])
                    for m_name, y_pred in preds_h.items()
                },
            }

        # Scale-normalized cross-SKU overall summary (mean per-SKU WAPE & underprediction rate)
        scale_overall: dict[str, Any] = {}
        for m_name, y_pred in preds_h.items():
            sku_wapes = [
                by_sku[sku]["models"][m_name]["wape"]
                for sku in SUPPORTED_SKUS
                if by_sku[sku]["models"][m_name]["wape"] is not None
            ]
            sku_r2s = [
                by_sku[sku]["models"][m_name]["r2"]
                for sku in SUPPORTED_SKUS
                if by_sku[sku]["models"][m_name]["r2"] is not None
            ]
            scale_overall[m_name] = {
                "mean_per_sku_wape": round(float(np.mean(sku_wapes)), 4) if sku_wapes else None,
                "mean_per_sku_r2": round(float(np.mean(sku_r2s)), 4) if sku_r2s else None,
                "underprediction_rate": round(float(np.mean(y_pred < y_true)), 4),
            }

        best_model = min(
            scale_overall.keys(),
            key=lambda m: scale_overall[m]["mean_per_sku_wape"] if scale_overall[m]["mean_per_sku_wape"] is not None else float("inf"),
        )
        best_by_horizon[f"{h}d"] = best_model

        by_dept = _scale_normalized_group_summary(
            y_true, preds_h, test_df["department_code"], test_df["sku"], SUPPORTED_DEPARTMENTS
        )
        by_category = _scale_normalized_group_summary(
            y_true, preds_h, test_df["category"], test_df["sku"], SUPPORTED_CATEGORIES
        )

        surge_col = f"target_surge_during_{h}d"
        normal_vs_surge: dict[str, Any] = {"normal": None, "surge": None}
        if surge_col in test_df.columns:
            surge_mask = (test_df[surge_col] == 1).to_numpy()
            normal_mask = ~surge_mask
            for label, sm in (("normal", normal_mask), ("surge", surge_mask)):
                if sm.any():
                    normal_vs_surge[label] = {}
                    for m_name, y_pred in preds_h.items():
                        sw = []
                        for sku in SUPPORTED_SKUS:
                            skm = sm & (test_df["sku"] == sku).to_numpy()
                            if skm.any() and np.abs(y_true[skm]).sum() > 0:
                                sw.append(float(np.abs(y_true[skm] - y_pred[skm]).sum() / np.abs(y_true[skm]).sum()))
                        normal_vs_surge[label][m_name] = {
                            "n_observations": int(sm.sum()),
                            "mean_per_sku_wape": round(float(np.mean(sw)), 4) if sw else None,
                            "underprediction_rate": round(float(np.mean(y_pred[sm] < y_true[sm])), 4),
                        }

        by_horizon[str(h)] = {
            "best_model_by_mean_wape": best_model,
            "scale_normalized_overall": scale_overall,
            "by_sku": by_sku,
            "by_department": by_dept,
            "by_category": by_category,
            "normal_vs_surge": normal_vs_surge,
        }

    eval_results = {"by_horizon": by_horizon}
    plot_paths: list[str] = []
    if generate_plots:
        plot_paths = _generate_plots(
            test_df=test_df,
            preds_by_model=post_by_model,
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
        "best_model_by_horizon": best_by_horizon,
        "results": eval_results,
        "plot_paths": plot_paths,
    }

    (out_dir / "inventory_forecast_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_markdown_report(summary, out_dir / "inventory_forecast_report.md")

    metadata["test_evaluation_summary"] = {
        "test_observations": int(len(test_df)),
        "best_model_by_horizon": best_by_horizon,
        "scale_normalized_overall": {
            str(h): by_horizon[str(h)]["scale_normalized_overall"] for h in horizons
        },
    }
    (art_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return summary


def _write_markdown_report(summary: dict[str, Any], path: Path) -> None:
    lines = [
        "# Inventory Consumption Forecasting — Test Set Evaluation Report",
        "",
        f"- **Model Version:** `{summary['model_version']}` (`{summary['selected_architecture']}`)",
        f"- **Test Observations:** `{summary['test_observations']}` (8 SKUs x 5 departments)",
        f"- **Test Date Range (UTC):** `{summary['test_date_range'][0]}` to `{summary['test_date_range'][1]}`",
        "",
        "> **Unit Preservation Notice:** Because the 8 SKUs use distinct incompatible units (`boxes`, `units`, `bags`, `packs`, `bottles`, `tubes`), cross-SKU summaries report scale-normalized WAPE and R², while raw MAE/RMSE are reported per SKU in native units.",
        "",
        "## 1. Scale-Normalized Cross-SKU Summary",
        "",
        "| Horizon | Model | Mean Per-SKU WAPE | Mean Per-SKU R² | Underprediction Rate |",
        "| :--- | :--- | ---: | ---: | ---: |",
    ]
    for h_str, entry in summary["results"]["by_horizon"].items():
        for m_name, m in entry["scale_normalized_overall"].items():
            lines.append(
                f"| {h_str}d | {m_name} | {m['mean_per_sku_wape']:.4f} | "
                f"{m['mean_per_sku_r2'] if m['mean_per_sku_r2'] is not None else 'N/A'} | "
                f"{m['underprediction_rate']:.4f} |"
            )

    lines.extend([
        "",
        "## 2. Per-SKU Performance (7-Day Horizon, Native Units)",
        "",
        "| SKU | Unit | XGBoost MAE | XGBoost RMSE | XGBoost WAPE | Hist7dAvg WAPE | Mean Signed Error |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    h_last = sorted(int(k) for k in summary["results"]["by_horizon"].keys())[-1]
    sku_map = summary["results"]["by_horizon"][str(h_last)]["by_sku"]
    for sku, info in sku_map.items():
        xm = info["models"]["XGBoost"]
        hm = info["models"]["Historical7dAverage"]
        lines.append(
            f"| {sku} | {info['unit']} | {xm['mae']:.4f} | {xm['rmse']:.4f} | "
            f"{xm['wape']:.4f} | {hm['wape']:.4f} | {xm['mean_signed_error']:+.4f} |"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate cumulative inventory consumption models.")
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_INVENTORY_MODEL_DIR)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = evaluate_inventory_models(
        processed_dir=args.processed_dir,
        model_dir=args.model_dir,
        raw_dir=args.raw_dir,
        eval_dir=args.eval_dir,
        generate_plots=True,
    )
    print(f"Inventory evaluation complete on {summary['test_observations']} test rows:")
    for h_str, best in summary["best_model_by_horizon"].items():
        print(f"  - {h_str}: best_by_mean_wape={best}")


if __name__ == "__main__":
    main()
