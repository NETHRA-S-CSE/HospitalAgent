"""Train, tune (validation-only), and save cumulative inventory consumption models.

Compares pooled, SKU-specific, and department-specific XGBRegressor models using
scale-normalized validation WAPE across incompatible SKU measurement units, trains
RandomForestRegressor baselines, and saves artifacts under
``intelligence/trained_models/inventory_forecast/``.

Usage:
    python -m intelligence.forecasting.train_inventory_model
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from intelligence.forecasting.admission_forecast import postprocess_cumulative_matrix
from intelligence.forecasting.bed_forecast import SUPPORTED_DEPARTMENTS
from intelligence.forecasting.inventory_forecast import (
    DEFAULT_INVENTORY_MODEL_DIR,
    SKU_CATALOG,
    SUPPORTED_SKUS,
    encode_inventory_feature_matrix,
)
from intelligence.forecasting.preprocessing import DEFAULT_PROCESSED_DIR


MODEL_VERSION = "inventory_xgb_v1.0.0"
RANDOM_SEED = 42

XGB_CANDIDATES: tuple[dict[str, Any], ...] = (
    {
        "n_estimators": 400,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "min_child_weight": 3,
        "reg_alpha": 0.1,
        "reg_lambda": 1.5,
    },
    {
        "n_estimators": 450,
        "max_depth": 5,
        "learning_rate": 0.04,
        "subsample": 0.85,
        "colsample_bytree": 0.80,
        "min_child_weight": 5,
        "reg_alpha": 0.5,
        "reg_lambda": 2.0,
    },
    {
        "n_estimators": 350,
        "max_depth": 6,
        "learning_rate": 0.06,
        "subsample": 0.90,
        "colsample_bytree": 0.90,
        "min_child_weight": 2,
        "reg_alpha": 0.0,
        "reg_lambda": 1.0,
    },
)


def _compute_fingerprint(paths: list[Path]) -> str:
    hasher = hashlib.sha256()
    for p in sorted(paths):
        hasher.update(p.name.encode("utf-8"))
        hasher.update(p.read_bytes())
    return hasher.hexdigest()


def _dependency_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for pkg in ("pandas", "numpy", "scikit-learn", "xgboost", "joblib"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def _mean_per_sku_wape(y_true: np.ndarray, y_pred: np.ndarray, skus: pd.Series) -> float:
    wapes: list[float] = []
    for sku in SUPPORTED_SKUS:
        mask = (skus == sku).to_numpy()
        if not mask.any():
            continue
        denom = float(np.abs(y_true[mask]).sum())
        if denom > 0.0:
            wapes.append(float(np.abs(y_true[mask] - y_pred[mask]).sum() / denom))
    return float(np.mean(wapes)) if wapes else 0.0


def _fit_pooled_inventory(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_val: pd.DataFrame,
    y_val: np.ndarray,
    val_skus: pd.Series,
    candidates: tuple[dict[str, Any], ...],
    seed: int,
) -> tuple[XGBRegressor, dict[str, Any], np.ndarray, float]:
    best_model: XGBRegressor | None = None
    best_params: dict[str, Any] = {}
    best_raw = np.zeros_like(y_val, dtype=float)
    best_wape = float("inf")

    for obj in ("count:poisson", "reg:squarederror"):
        eval_metric = "poisson-nloglik" if obj == "count:poisson" else "rmse"
        for cand in candidates:
            model = XGBRegressor(
                **cand,
                objective=obj,
                eval_metric=eval_metric,
                early_stopping_rounds=25,
                random_state=seed,
                n_jobs=-1,
                tree_method="hist",
                device="cpu",
            )
            model.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=False)
            raw_val = np.clip(np.asarray(model.predict(x_val), dtype=float), 0.0, None)
            wape = _mean_per_sku_wape(y_val, np.rint(raw_val), val_skus)

            if wape < best_wape:
                best_wape = wape
                best_model = model
                best_params = {
                    **cand,
                    "objective": obj,
                    "eval_metric": eval_metric,
                    "best_iteration": int(getattr(model, "best_iteration", cand["n_estimators"])),
                }
                best_raw = raw_val

    assert best_model is not None
    return best_model, best_params, best_raw, best_wape


def _fit_grouped_inventory(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    train_groups: pd.Series,
    x_val: pd.DataFrame,
    y_val: np.ndarray,
    val_groups: pd.Series,
    group_values: tuple[str, ...],
    base_params: dict[str, Any],
    seed: int,
) -> tuple[dict[str, XGBRegressor], np.ndarray]:
    fit_params = {k: v for k, v in base_params.items() if k != "best_iteration"}
    models: dict[str, XGBRegressor] = {}
    raw_val = np.zeros_like(y_val, dtype=float)

    for g_val in group_values:
        tr_m = (train_groups == g_val).to_numpy()
        va_m = (val_groups == g_val).to_numpy()
        model = XGBRegressor(
            **fit_params,
            early_stopping_rounds=25,
            random_state=seed,
            n_jobs=-1,
            tree_method="hist",
            device="cpu",
        )
        model.fit(
            x_train.loc[tr_m],
            y_train[tr_m],
            eval_set=[(x_val.loc[va_m], y_val[va_m])],
            verbose=False,
        )
        models[g_val] = model
        raw_val[va_m] = np.clip(np.asarray(model.predict(x_val.loc[va_m]), dtype=float), 0.0, None)

    return models, raw_val


def train_inventory_forecasting_models(
    processed_dir: Path | None = None,
    model_dir: Path | None = None,
    *,
    candidates: tuple[dict[str, Any], ...] = XGB_CANDIDATES,
    rf_n_estimators: int = 60,
    rf_max_depth: int = 12,
    seed: int = RANDOM_SEED,
    compare_grouped_archs: bool = True,
) -> dict[str, Any]:
    """Train cumulative inventory consumption models and save winning artifacts."""
    t0 = time.perf_counter()
    proc_dir = Path(processed_dir) if processed_dir is not None else DEFAULT_PROCESSED_DIR
    out_dir = Path(model_dir) if model_dir is not None else DEFAULT_INVENTORY_MODEL_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_path = proc_dir / "inventory_cum_preprocessing_metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Inventory cumulative preprocessing metadata missing at {meta_path}")
    prep_meta = json.loads(meta_path.read_text(encoding="utf-8"))

    train_path = proc_dir / prep_meta["splits"]["train"]["filename"]
    val_path = proc_dir / prep_meta["splits"]["validation"]["filename"]
    test_path = proc_dir / prep_meta["splits"]["test"]["filename"]

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    raw_feature_names = list(prep_meta["feature_names"])
    horizons = sorted(int(h) for h in prep_meta["horizons_days"])

    x_train, encoded_feature_names = encode_inventory_feature_matrix(train_df, raw_feature_names)
    x_val, _ = encode_inventory_feature_matrix(val_df, raw_feature_names, encoded_feature_names)

    pooled_models: dict[int, XGBRegressor] = {}
    sku_models: dict[int, dict[str, XGBRegressor]] = {}
    dept_models: dict[int, dict[str, XGBRegressor]] = {}
    selected_hyperparams: dict[str, Any] = {}

    raw_val_by_arch: dict[str, dict[int, np.ndarray]] = {
        "pooled": {},
        "sku_specific": {},
        "department_specific": {},
    }

    for h in horizons:
        target_col = f"target_cum_consumed_{h}d"
        y_train = train_df[target_col].to_numpy(dtype=float)
        y_val = val_df[target_col].to_numpy(dtype=float)

        p_model, p_params, p_raw, _ = _fit_pooled_inventory(
            x_train=x_train,
            y_train=y_train,
            x_val=x_val,
            y_val=y_val,
            val_skus=val_df["sku"],
            candidates=candidates,
            seed=seed,
        )
        pooled_models[h] = p_model
        raw_val_by_arch["pooled"][h] = p_raw
        selected_hyperparams[f"cum_consumed_{h}d"] = p_params

        if compare_grouped_archs:
            s_models, s_raw = _fit_grouped_inventory(
                x_train=x_train,
                y_train=y_train,
                train_groups=train_df["sku"],
                x_val=x_val,
                y_val=y_val,
                val_groups=val_df["sku"],
                group_values=SUPPORTED_SKUS,
                base_params=p_params,
                seed=seed,
            )
            sku_models[h] = s_models
            raw_val_by_arch["sku_specific"][h] = s_raw

            d_models, d_raw = _fit_grouped_inventory(
                x_train=x_train,
                y_train=y_train,
                train_groups=train_df["department_code"],
                x_val=x_val,
                y_val=y_val,
                val_groups=val_df["department_code"],
                group_values=SUPPORTED_DEPARTMENTS,
                base_params=p_params,
                seed=seed,
            )
            dept_models[h] = d_models
            raw_val_by_arch["department_specific"][h] = d_raw

        rf_model = RandomForestRegressor(
            n_estimators=rf_n_estimators,
            max_depth=rf_max_depth,
            min_samples_leaf=5,
            random_state=seed,
            n_jobs=-1,
        )
        rf_model.fit(x_train, y_train)
        joblib.dump(rf_model, out_dir / f"rf_baseline_cum_consumed_{h}d.joblib")

    # Apply identical monotonic post-processing on validation to compare scale-normalized WAPE
    arch_scores: dict[str, float] = {}
    val_wape_by_horizon: dict[str, Any] = {}
    active_archs = ("pooled", "sku_specific", "department_specific") if compare_grouped_archs else ("pooled",)
    post_val = {
        arch: postprocess_cumulative_matrix(raw_val_by_arch[arch], horizons)[1]
        for arch in active_archs
    }

    for h in horizons:
        y_val = val_df[f"target_cum_consumed_{h}d"].to_numpy(dtype=float)
        val_wape_by_horizon[f"{h}d"] = {
            arch: round(_mean_per_sku_wape(y_val, post_val[arch][h], val_df["sku"]), 4)
            for arch in active_archs
        }

    for arch in active_archs:
        arch_scores[arch] = round(
            float(np.mean([val_wape_by_horizon[f"{h}d"][arch] for h in horizons])), 4
        )

    selected_architecture = min(arch_scores.keys(), key=lambda a: arch_scores[a])

    artifacts_info: dict[str, Any] = {}
    for h in horizons:
        key = f"cum_consumed_{h}d"
        rf_filename = f"rf_baseline_{key}.joblib"
        if selected_architecture == "sku_specific":
            by_sku: dict[str, str] = {}
            for sku, s_model in sku_models[h].items():
                fname = f"xgb_{key}_{sku}.ubj"
                s_model.save_model(out_dir / fname)
                by_sku[sku] = fname
            artifacts_info[key] = {
                "format": "xgboost_ubj",
                "by_sku": by_sku,
                "rf_baseline_filename": rf_filename,
                "target_column": f"target_{key}",
                "horizon_days": h,
            }
        elif selected_architecture == "department_specific":
            by_dept: dict[str, str] = {}
            for dept, d_model in dept_models[h].items():
                fname = f"xgb_{key}_{dept}.ubj"
                d_model.save_model(out_dir / fname)
                by_dept[dept] = fname
            artifacts_info[key] = {
                "format": "xgboost_ubj",
                "by_department": by_dept,
                "rf_baseline_filename": rf_filename,
                "target_column": f"target_{key}",
                "horizon_days": h,
            }
        else:
            fname = f"xgb_{key}.ubj"
            pooled_models[h].save_model(out_dir / fname)
            artifacts_info[key] = {
                "filename": fname,
                "format": "xgboost_ubj",
                "rf_baseline_filename": rf_filename,
                "target_column": f"target_{key}",
                "horizon_days": h,
            }

    duration_secs = round(time.perf_counter() - t0, 2)
    fingerprint = _compute_fingerprint([train_path, val_path, test_path, meta_path])

    metadata = {
        "model_version": MODEL_VERSION,
        "selected_architecture": selected_architecture,
        "architecture_validation_comparison": {
            "metric": "mean_per_sku_wape_across_horizons",
            "mean_wape_by_architecture": arch_scores,
            "by_horizon": val_wape_by_horizon,
        },
        "target_definitions": {
            "cum_consumed": "Cumulative quantity_consumed during (issue_date, issue_date + h days] per SKU and department, preserving original measurement unit."
        },
        "raw_feature_names": raw_feature_names,
        "encoded_feature_names": encoded_feature_names,
        "forecast_horizons": horizons,
        "daily_lags": list(prep_meta["daily_lags"]),
        "daily_rolling_windows": list(prep_meta["daily_rolling_windows"]),
        "supported_skus": list(SUPPORTED_SKUS),
        "sku_catalog": SKU_CATALOG,
        "supported_departments": list(SUPPORTED_DEPARTMENTS),
        "measurement_units": {sku: info["unit"] for sku, info in SKU_CATALOG.items()},
        "sample_counts": {
            "train": int(len(train_df)),
            "validation": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "date_ranges": {
            "train": [str(train_df["issue_date"].min()), str(train_df["issue_date"].max())],
            "validation": [str(val_df["issue_date"].min()), str(val_df["issue_date"].max())],
            "test": [str(test_df["issue_date"].min()), str(test_df["issue_date"].max())],
        },
        "random_seed": seed,
        "training_duration_seconds": duration_secs,
        "selected_hyperparameters": selected_hyperparams,
        "dependency_versions": _dependency_versions(),
        "dataset_fingerprint_sha256": fingerprint,
        "artifacts": artifacts_info,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "known_limitations": [
            "Trained on 365-day synthetic consumption data (seed=42); not clinically validated.",
            "Centralized inventory pool in inventory_items.csv had 0 stockouts in the 365-day simulation.",
            "If caller history includes stockouts, recorded consumption underestimates unconstrained demand.",
        ],
    }

    (out_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train cumulative inventory consumption models.")
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_INVENTORY_MODEL_DIR)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    meta = train_inventory_forecasting_models(
        processed_dir=args.processed_dir,
        model_dir=args.model_dir,
        seed=args.seed,
    )
    print(
        f"Inventory training completed in {meta['training_duration_seconds']}s "
        f"(arch={meta['selected_architecture']}, wape={meta['architecture_validation_comparison']['mean_wape_by_architecture']})"
    )


if __name__ == "__main__":
    main()
