"""Train, tune (validation-only), and save 8-hour shift staff forecasting models.

Compares pooled vs department-specific XGBRegressor models and ``count:poisson``
vs ``reg:squarederror`` objectives strictly on the chronological validation split,
trains RandomForestRegressor baselines, and saves artifacts inside
``intelligence/trained_models/staff_forecast/``.

Usage:
    python -m intelligence.forecasting.train_staff_model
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

from intelligence.forecasting.bed_forecast import SUPPORTED_DEPARTMENTS
from intelligence.forecasting.preprocessing import DEFAULT_PROCESSED_DIR
from intelligence.forecasting.staff_forecast import (
    DEFAULT_STAFF_MODEL_DIR,
    encode_staff_feature_matrix,
    postprocess_assignment_slots,
    postprocess_staff_counts,
    postprocess_workload_score,
)


MODEL_VERSION = "staff_xgb_v1.0.0"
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


def _postprocess_for_target(
    target_kind: str,
    raw_preds: np.ndarray,
    roster: np.ndarray | None,
) -> np.ndarray:
    if target_kind in ("available_staff", "absent_staff"):
        return np.asarray(postprocess_staff_counts(raw_preds, roster), dtype=float)
    if target_kind == "mean_workload_score":
        return np.asarray(postprocess_workload_score(raw_preds), dtype=float)
    return np.asarray(postprocess_assignment_slots(raw_preds), dtype=float)


def _fit_pooled_staff(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_val: pd.DataFrame,
    y_val: np.ndarray,
    val_roster: np.ndarray,
    target_kind: str,
    candidates: tuple[dict[str, Any], ...],
    seed: int,
) -> tuple[XGBRegressor, dict[str, Any], float, float]:
    objectives = (
        ("reg:squarederror",)
        if target_kind == "mean_workload_score"
        else ("count:poisson", "reg:squarederror")
    )
    best_model: XGBRegressor | None = None
    best_params: dict[str, Any] = {}
    best_rmse = float("inf")
    best_mae = float("inf")

    for obj in objectives:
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
            raw_val = np.asarray(model.predict(x_val), dtype=float)
            post_val = _postprocess_for_target(target_kind, raw_val, val_roster)
            rmse = float(root_mean_squared_error(y_val, post_val))
            mae = float(mean_absolute_error(y_val, post_val))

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

    assert best_model is not None
    return best_model, best_params, best_mae, best_rmse


def _fit_dept_staff(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    train_depts: pd.Series,
    x_val: pd.DataFrame,
    y_val: np.ndarray,
    val_depts: pd.Series,
    val_roster: np.ndarray,
    target_kind: str,
    base_params: dict[str, Any],
    seed: int,
) -> tuple[dict[str, XGBRegressor], float, float]:
    fit_params = {k: v for k, v in base_params.items() if k != "best_iteration"}
    models_by_dept: dict[str, XGBRegressor] = {}
    raw_val = np.zeros_like(y_val, dtype=float)

    for dept in SUPPORTED_DEPARTMENTS:
        tr_m = (train_depts == dept).to_numpy()
        va_m = (val_depts == dept).to_numpy()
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
        models_by_dept[dept] = model
        raw_val[va_m] = np.asarray(model.predict(x_val.loc[va_m]), dtype=float)

    post_val = _postprocess_for_target(target_kind, raw_val, val_roster)
    return (
        models_by_dept,
        float(mean_absolute_error(y_val, post_val)),
        float(root_mean_squared_error(y_val, post_val)),
    )


def train_staff_forecasting_models(
    processed_dir: Path | None = None,
    model_dir: Path | None = None,
    *,
    candidates: tuple[dict[str, Any], ...] = XGB_CANDIDATES,
    rf_n_estimators: int = 60,
    rf_max_depth: int = 12,
    seed: int = RANDOM_SEED,
    compare_dept_specific: bool = True,
) -> dict[str, Any]:
    """Train 8-hour shift staff workload and availability models and save artifacts."""
    t0 = time.perf_counter()
    proc_dir = Path(processed_dir) if processed_dir is not None else DEFAULT_PROCESSED_DIR
    out_dir = Path(model_dir) if model_dir is not None else DEFAULT_STAFF_MODEL_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_path = proc_dir / "staff_shift_preprocessing_metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Staff shift preprocessing metadata missing at {meta_path}")
    prep_meta = json.loads(meta_path.read_text(encoding="utf-8"))

    train_path = proc_dir / prep_meta["splits"]["train"]["filename"]
    val_path = proc_dir / prep_meta["splits"]["validation"]["filename"]
    test_path = proc_dir / prep_meta["splits"]["test"]["filename"]

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    raw_feature_names = list(prep_meta["feature_names"])
    horizons = sorted(int(h) for h in prep_meta["horizons_hours"])

    x_train, encoded_feature_names = encode_staff_feature_matrix(train_df, raw_feature_names)
    x_val, _ = encode_staff_feature_matrix(val_df, raw_feature_names, encoded_feature_names)

    pooled_models: dict[tuple[str, int], XGBRegressor] = {}
    dept_models: dict[tuple[str, int], dict[str, XGBRegressor]] = {}
    selected_hyperparams: dict[str, Any] = {}
    val_comparison: dict[str, Any] = {}
    pooled_sum_rmse = 0.0
    dept_sum_rmse = 0.0

    for target_kind in ("available_staff", "absent_staff", "mean_workload_score", "assignment_slots"):
        for h in horizons:
            target_col = f"target_{target_kind}_{h}h"
            y_train = train_df[target_col].to_numpy(dtype=float)
            y_val = val_df[target_col].to_numpy(dtype=float)
            val_roster = val_df[f"target_scheduled_staff_{h}h"].to_numpy(dtype=float)

            p_model, p_params, p_mae, p_rmse = _fit_pooled_staff(
                x_train=x_train,
                y_train=y_train,
                x_val=x_val,
                y_val=y_val,
                val_roster=val_roster,
                target_kind=target_kind,
                candidates=candidates,
                seed=seed,
            )
            pooled_models[(target_kind, h)] = p_model
            pooled_sum_rmse += p_rmse

            key = f"{target_kind}_{h}h"
            selected_hyperparams[key] = p_params
            entry: dict[str, Any] = {
                "pooled_val_mae": round(p_mae, 4),
                "pooled_val_rmse": round(p_rmse, 4),
            }

            if compare_dept_specific:
                d_models, d_mae, d_rmse = _fit_dept_staff(
                    x_train=x_train,
                    y_train=y_train,
                    train_depts=train_df["department_code"],
                    x_val=x_val,
                    y_val=y_val,
                    val_depts=val_df["department_code"],
                    val_roster=val_roster,
                    target_kind=target_kind,
                    base_params=p_params,
                    seed=seed,
                )
                dept_models[(target_kind, h)] = d_models
                dept_sum_rmse += d_rmse
                entry["dept_specific_val_mae"] = round(d_mae, 4)
                entry["dept_specific_val_rmse"] = round(d_rmse, 4)
            val_comparison[key] = entry

            rf_model = RandomForestRegressor(
                n_estimators=rf_n_estimators,
                max_depth=rf_max_depth,
                min_samples_leaf=5,
                random_state=seed,
                n_jobs=-1,
            )
            rf_model.fit(x_train, y_train)
            joblib.dump(rf_model, out_dir / f"rf_baseline_{target_kind}_{h}h.joblib")

    selected_architecture = (
        "department_specific"
        if (compare_dept_specific and dept_sum_rmse < pooled_sum_rmse)
        else "pooled"
    )

    artifacts_info: dict[str, Any] = {}
    for target_kind in ("available_staff", "absent_staff", "mean_workload_score", "assignment_slots"):
        for h in horizons:
            key = f"{target_kind}_{h}h"
            rf_filename = f"rf_baseline_{target_kind}_{h}h.joblib"
            if selected_architecture == "department_specific":
                by_dept: dict[str, str] = {}
                for dept, d_model in dept_models[(target_kind, h)].items():
                    fname = f"xgb_{target_kind}_{h}h_{dept}.ubj"
                    d_model.save_model(out_dir / fname)
                    by_dept[dept] = fname
                artifacts_info[key] = {
                    "format": "xgboost_ubj",
                    "by_department": by_dept,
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
    fingerprint = _compute_fingerprint([train_path, val_path, test_path, meta_path])

    metadata = {
        "model_version": MODEL_VERSION,
        "selected_architecture": selected_architecture,
        "architecture_validation_comparison": {
            "pooled_sum_val_rmse": round(pooled_sum_rmse, 4),
            "dept_specific_sum_val_rmse": round(dept_sum_rmse, 4) if compare_dept_specific else None,
            "per_target_horizon": val_comparison,
        },
        "target_definitions": {
            "available_staff": "Observed non-absent staff count during target 8h shift (unit: staff_count), capped by roster when known.",
            "absent_staff": "Observed absent staff count during target 8h shift (unit: staff_count), capped by roster when known.",
            "mean_workload_score": "Mean active staff workload index during target 8h shift (unit: workload_score_0_100).",
            "assignment_slots": "Sum of patients_assigned across active staff during target 8h shift (unit: staff_patient_assignment_slots, not unique patients).",
        },
        "raw_feature_names": raw_feature_names,
        "encoded_feature_names": encoded_feature_names,
        "forecast_horizons": horizons,
        "shift_horizons": list(prep_meta["shift_horizons"]),
        "shift_lags": list(prep_meta["shift_lags"]),
        "shift_rolling_windows": list(prep_meta["shift_rolling_windows"]),
        "supported_departments": list(SUPPORTED_DEPARTMENTS),
        "supported_roles": ["doctor", "nurse", "support"],
        "shift_boundaries_utc": {"day": "07:00-15:00", "evening": "15:00-23:00", "night": "23:00-07:00"},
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
        "selected_hyperparameters": selected_hyperparams,
        "dependency_versions": _dependency_versions(),
        "dataset_fingerprint_sha256": fingerprint,
        "artifacts": artifacts_info,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "known_limitations": [
            "Trained on 365-day synthetic shift history (seed=42); not clinically validated.",
            "Historical synthetic shifts scheduled 7 days/week (56h/week), exceeding max_weekly_hours=48.",
            "Observed staffing is not ground-truth clinical staffing requirements.",
            "ICU/SURG/PED support roles have 0 scheduled night staff in the synthetic baseline.",
        ],
    }

    (out_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train 8h shift staff workload and availability models.")
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_STAFF_MODEL_DIR)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    meta = train_staff_forecasting_models(
        processed_dir=args.processed_dir,
        model_dir=args.model_dir,
        seed=args.seed,
    )
    print(
        f"Staff training completed in {meta['training_duration_seconds']}s "
        f"(arch={meta['selected_architecture']}, pooled_sum_rmse={meta['architecture_validation_comparison']['pooled_sum_val_rmse']}, "
        f"dept_sum_rmse={meta['architecture_validation_comparison']['dept_specific_sum_val_rmse']})"
    )


if __name__ == "__main__":
    main()
