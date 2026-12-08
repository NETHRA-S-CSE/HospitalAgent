"""Train, tune (validation-only), and save cumulative admission forecasting models.

Compares pooled cross-department XGBoost models against department-specific
XGBoost models and ``count:poisson`` vs ``reg:squarederror`` objectives strictly
on the chronological validation partition, selects the winning configuration,
trains RandomForestRegressor baselines, and saves artifacts under
``intelligence/trained_models/admission_forecast/``.

Usage:
    python -m intelligence.forecasting.train_admission_model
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
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from xgboost import XGBRegressor

from intelligence.forecasting.admission_forecast import (
    DEFAULT_ADMISSION_MODEL_DIR,
    postprocess_cumulative_matrix,
)
from intelligence.forecasting.bed_forecast import (
    SUPPORTED_DEPARTMENTS,
    encode_bed_feature_matrix,
)
from intelligence.forecasting.preprocessing import DEFAULT_PROCESSED_DIR


MODEL_VERSION = "admission_xgb_v1.0.0"
RANDOM_SEED = 42

XGB_CANDIDATES: tuple[dict[str, Any], ...] = (
    {
        "n_estimators": 450,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "min_child_weight": 3,
        "reg_alpha": 0.1,
        "reg_lambda": 1.5,
    },
    {
        "n_estimators": 500,
        "max_depth": 6,
        "learning_rate": 0.04,
        "subsample": 0.85,
        "colsample_bytree": 0.80,
        "min_child_weight": 5,
        "reg_alpha": 0.5,
        "reg_lambda": 2.0,
    },
    {
        "n_estimators": 400,
        "max_depth": 5,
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


def _fit_pooled_candidates(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_val: pd.DataFrame,
    y_val: np.ndarray,
    candidates: tuple[dict[str, Any], ...],
    seed: int,
) -> tuple[XGBRegressor, dict[str, Any], np.ndarray, float, float]:
    best_model: XGBRegressor | None = None
    best_params: dict[str, Any] = {}
    best_val_raw = np.zeros_like(y_val, dtype=float)
    best_rmse = float("inf")
    best_mae = float("inf")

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
            rounded_val = np.rint(raw_val)
            rmse = float(root_mean_squared_error(y_val, rounded_val))
            mae = float(mean_absolute_error(y_val, rounded_val))

            if (rmse, mae) < (best_rmse, best_mae):
                best_rmse = rmse
                best_mae = mae
                best_model = model
                best_params = {
                    **cand,
                    "objective": obj,
                    "eval_metric": eval_metric,
                    "best_iteration": int(getattr(model, "best_iteration", cand["n_estimators"])),
                }
                best_val_raw = raw_val

    assert best_model is not None
    return best_model, best_params, best_val_raw, best_mae, best_rmse


def _fit_department_specific(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    train_depts: pd.Series,
    x_val: pd.DataFrame,
    y_val: np.ndarray,
    val_depts: pd.Series,
    base_params: dict[str, Any],
    seed: int,
) -> tuple[dict[str, XGBRegressor], np.ndarray, float, float]:
    fit_params = {
        k: v
        for k, v in base_params.items()
        if k not in ("best_iteration",)
    }
    models_by_dept: dict[str, XGBRegressor] = {}
    val_raw_preds = np.zeros_like(y_val, dtype=float)

    for dept in SUPPORTED_DEPARTMENTS:
        tr_mask = (train_depts == dept).to_numpy()
        va_mask = (val_depts == dept).to_numpy()
        model = XGBRegressor(
            **fit_params,
            early_stopping_rounds=25,
            random_state=seed,
            n_jobs=-1,
            tree_method="hist",
            device="cpu",
        )
        model.fit(
            x_train.loc[tr_mask],
            y_train[tr_mask],
            eval_set=[(x_val.loc[va_mask], y_val[va_mask])],
            verbose=False,
        )
        models_by_dept[dept] = model
        val_raw_preds[va_mask] = np.clip(np.asarray(model.predict(x_val.loc[va_mask]), dtype=float), 0.0, None)

    rounded_val = np.rint(val_raw_preds)
    return (
        models_by_dept,
        val_raw_preds,
        float(mean_absolute_error(y_val, rounded_val)),
        float(root_mean_squared_error(y_val, rounded_val)),
    )


def train_admission_forecasting_models(
    processed_dir: Path | None = None,
    model_dir: Path | None = None,
    *,
    candidates: tuple[dict[str, Any], ...] = XGB_CANDIDATES,
    rf_n_estimators: int = 60,
    rf_max_depth: int = 12,
    seed: int = RANDOM_SEED,
    compare_dept_specific: bool = True,
) -> dict[str, Any]:
    """Train cumulative admission & incoming-request XGBoost models and baselines."""
    t0 = time.perf_counter()
    proc_dir = Path(processed_dir) if processed_dir is not None else DEFAULT_PROCESSED_DIR
    out_dir = Path(model_dir) if model_dir is not None else DEFAULT_ADMISSION_MODEL_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    prep_meta_path = proc_dir / "preprocessing_metadata.json"
    if not prep_meta_path.exists():
        raise FileNotFoundError(f"Preprocessing metadata missing at {prep_meta_path}")
    prep_meta = json.loads(prep_meta_path.read_text(encoding="utf-8"))
    adm_meta = prep_meta["datasets"]["admission_forecast"]

    train_path = proc_dir / adm_meta["splits"]["train"]["filename"]
    val_path = proc_dir / adm_meta["splits"]["validation"]["filename"]
    test_path = proc_dir / adm_meta["splits"]["test"]["filename"]

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    raw_feature_names = list(adm_meta["feature_names"])
    horizons = sorted(int(h) for h in adm_meta["horizons_hours"])

    x_train, encoded_feature_names = encode_bed_feature_matrix(train_df, raw_feature_names)
    x_val, _ = encode_bed_feature_matrix(val_df, raw_feature_names, encoded_feature_names)

    pooled_models: dict[tuple[str, int], XGBRegressor] = {}
    dept_models: dict[tuple[str, int], dict[str, XGBRegressor]] = {}
    best_params_map: dict[str, Any] = {}
    pooled_raw_val: dict[str, dict[int, np.ndarray]] = {"cum_admissions": {}, "cum_incoming_requests": {}}
    dept_raw_val: dict[str, dict[int, np.ndarray]] = {"cum_admissions": {}, "cum_incoming_requests": {}}
    arch_comparison: dict[str, Any] = {}

    for target_kind in ("cum_admissions", "cum_incoming_requests"):
        for h in horizons:
            target_col = f"target_{target_kind}_{h}h"
            y_train = train_df[target_col].to_numpy(dtype=float)
            y_val = val_df[target_col].to_numpy(dtype=float)

            p_model, p_params, p_val_raw, p_mae, p_rmse = _fit_pooled_candidates(
                x_train=x_train,
                y_train=y_train,
                x_val=x_val,
                y_val=y_val,
                candidates=candidates,
                seed=seed,
            )
            pooled_models[(target_kind, h)] = p_model
            pooled_raw_val[target_kind][h] = p_val_raw
            key = f"{target_kind}_{h}h"
            best_params_map[key] = p_params

            comp_entry: dict[str, Any] = {
                "pooled_val_mae": round(p_mae, 4),
                "pooled_val_rmse": round(p_rmse, 4),
            }
            if compare_dept_specific:
                d_models, d_val_raw, d_mae, d_rmse = _fit_department_specific(
                    x_train=x_train,
                    y_train=y_train,
                    train_depts=train_df["department_code"],
                    x_val=x_val,
                    y_val=y_val,
                    val_depts=val_df["department_code"],
                    base_params=p_params,
                    seed=seed,
                )
                dept_models[(target_kind, h)] = d_models
                dept_raw_val[target_kind][h] = d_val_raw
                comp_entry["dept_specific_val_mae"] = round(d_mae, 4)
                comp_entry["dept_specific_val_rmse"] = round(d_rmse, 4)
            arch_comparison[key] = comp_entry

            # RandomForest baseline on training split
            rf_model = RandomForestRegressor(
                n_estimators=rf_n_estimators,
                max_depth=rf_max_depth,
                min_samples_leaf=5,
                random_state=seed,
                n_jobs=-1,
            )
            rf_model.fit(x_train, y_train)
            joblib.dump(rf_model, out_dir / f"rf_baseline_{target_kind}_{h}h.joblib")

    # Apply monotonic cumulative post-processing on validation to compare total RMSE fairly
    pooled_total_rmse = 0.0
    dept_total_rmse = 0.0
    val_metrics_summary: dict[str, Any] = {}

    for target_kind in ("cum_admissions", "cum_incoming_requests"):
        _, pooled_post = postprocess_cumulative_matrix(pooled_raw_val[target_kind], horizons)
        if compare_dept_specific:
            _, dept_post = postprocess_cumulative_matrix(dept_raw_val[target_kind], horizons)
        else:
            dept_post = {}

        for h in horizons:
            y_val = val_df[f"target_{target_kind}_{h}h"].to_numpy(dtype=float)
            p_rmse = float(root_mean_squared_error(y_val, pooled_post[h]))
            p_mae = float(mean_absolute_error(y_val, pooled_post[h]))
            pooled_total_rmse += p_rmse

            entry: dict[str, Any] = {
                "pooled_val_mae": round(p_mae, 4),
                "pooled_val_rmse": round(p_rmse, 4),
            }
            if compare_dept_specific:
                d_rmse = float(root_mean_squared_error(y_val, dept_post[h]))
                d_mae = float(mean_absolute_error(y_val, dept_post[h]))
                dept_total_rmse += d_rmse
                entry["dept_specific_val_mae"] = round(d_mae, 4)
                entry["dept_specific_val_rmse"] = round(d_rmse, 4)
            val_metrics_summary[f"{target_kind}_{h}h"] = entry

    selected_architecture = (
        "department_specific"
        if (compare_dept_specific and dept_total_rmse < pooled_total_rmse)
        else "pooled"
    )

    artifacts_info: dict[str, Any] = {}
    for target_kind in ("cum_admissions", "cum_incoming_requests"):
        for h in horizons:
            key = f"{target_kind}_{h}h"
            rf_filename = f"rf_baseline_{target_kind}_{h}h.joblib"
            if selected_architecture == "department_specific":
                by_dept_files: dict[str, str] = {}
                for dept, d_model in dept_models[(target_kind, h)].items():
                    fname = f"xgb_{target_kind}_{h}h_{dept}.ubj"
                    d_model.save_model(out_dir / fname)
                    by_dept_files[dept] = fname
                artifacts_info[key] = {
                    "format": "xgboost_ubj",
                    "by_department": by_dept_files,
                    "rf_baseline_filename": rf_filename,
                    "target_column": f"target_{target_kind}_{h}h",
                    "horizon_hours": h,
                }
            else:
                fname = f"xgb_{target_kind}_{h}h.ubj"
                pooled_models[(target_kind, h)].save_model(out_dir / fname)
                artifacts_info[key] = {
                    "filename": fname,
                    "format": "xgboost_ubj",
                    "rf_baseline_filename": rf_filename,
                    "target_column": f"target_{target_kind}_{h}h",
                    "horizon_hours": h,
                }

    duration_secs = round(time.perf_counter() - t0, 2)
    fingerprint = _compute_fingerprint([train_path, val_path, test_path, prep_meta_path])

    preprocessing_cfg = {
        "hourly_horizons": horizons,
        "hourly_lags": [1, 3, 6, 12, 24, 48, 168],
        "hourly_rolling_windows": [3, 6, 12, 24, 168],
    }

    metadata = {
        "model_version": MODEL_VERSION,
        "selected_architecture": selected_architecture,
        "architecture_validation_comparison": {
            "pooled_sum_val_rmse": round(pooled_total_rmse, 4),
            "dept_specific_sum_val_rmse": round(dept_total_rmse, 4) if compare_dept_specific else None,
            "per_target_horizon": val_metrics_summary,
        },
        "target_definitions": {
            "cum_admissions": "Cumulative successfully admitted patients during (issue_timestamp, issue_timestamp + h hours].",
            "cum_incoming_requests": "Cumulative total incoming patient requests (admitted + unmet overflow) during (issue_timestamp, issue_timestamp + h hours].",
        },
        "raw_feature_names": raw_feature_names,
        "encoded_feature_names": encoded_feature_names,
        "forecast_horizons": horizons,
        "supported_departments": list(SUPPORTED_DEPARTMENTS),
        "sample_counts": {
            "train": int(len(train_df)),
            "validation": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "date_ranges": {
            "train": [str(train_df["issue_timestamp"].min()), str(train_df["issue_timestamp"].max())],
            "validation": [str(val_df["issue_timestamp"].min()), str(val_df["issue_timestamp"].max())],
            "test": [str(test_df["issue_timestamp"].min()), str(test_df["issue_timestamp"].max())],
        },
        "random_seed": seed,
        "training_duration_seconds": duration_secs,
        "selected_hyperparameters": best_params_map,
        "dependency_versions": _dependency_versions(),
        "preprocessing_config": preprocessing_cfg,
        "dataset_fingerprint_sha256": fingerprint,
        "artifacts": artifacts_info,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "known_limitations": [
            "Trained on 365-day synthetic operational data (seed=42); not clinically validated.",
            "Sudden unannounced emergency surges cannot be anticipated beyond observed pre-issuance features.",
            "Cumulative admission forecasts intentionally exceed physical bed capacity across multi-hour turnover windows.",
        ],
    }

    (out_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train cumulative admission demand models.")
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_ADMISSION_MODEL_DIR)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    meta = train_admission_forecasting_models(
        processed_dir=args.processed_dir,
        model_dir=args.model_dir,
        seed=args.seed,
    )
    print(
        f"Admission training completed in {meta['training_duration_seconds']}s "
        f"(arch={meta['selected_architecture']}, pooled_sum_rmse={meta['architecture_validation_comparison']['pooled_sum_val_rmse']}, "
        f"dept_sum_rmse={meta['architecture_validation_comparison']['dept_specific_sum_val_rmse']})"
    )


if __name__ == "__main__":
    main()
