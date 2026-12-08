"""Train, tune (validation-only), and save XGBoost and baseline bed demand models.

Loads STEP 5 processed datasets from ``datasets/processed/``, trains horizon-specific
pooled XGBRegressor models for both ``occupied_beds`` and ``unmet_bed_demand`` on CPU,
selects hyperparameters and overflow event thresholds strictly on the validation split,
and writes native ``.ubj`` model artifacts plus ``model_metadata.json`` under
``intelligence/trained_models/bed_forecast/``.

Usage:
    python -m intelligence.forecasting.train_bed_model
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
from sklearn.metrics import f1_score, mean_absolute_error, precision_score, recall_score, root_mean_squared_error
from xgboost import XGBRegressor

from intelligence.forecasting.bed_forecast import (
    DEFAULT_MODEL_DIR,
    SUPPORTED_DEPARTMENTS,
    encode_bed_feature_matrix,
    postprocess_occupancy_predictions,
    postprocess_unmet_predictions,
)
from intelligence.forecasting.preprocessing import DEFAULT_PROCESSED_DIR


MODEL_VERSION = "bed_xgb_v1.0.0"
RANDOM_SEED = 42

XGB_CANDIDATE_GRID: tuple[dict[str, Any], ...] = (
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
        "min_child_weight": 1,
        "reg_alpha": 0.0,
        "reg_lambda": 1.0,
    },
    {
        "n_estimators": 550,
        "max_depth": 7,
        "learning_rate": 0.03,
        "subsample": 0.80,
        "colsample_bytree": 0.75,
        "min_child_weight": 5,
        "reg_alpha": 0.5,
        "reg_lambda": 3.0,
    },
)

THRESHOLD_CANDIDATES: tuple[float, ...] = (0.08, 0.12, 0.18, 0.25, 0.35, 0.45, 0.50)


def _compute_dataset_fingerprint(paths: list[Path]) -> str:
    hasher = hashlib.sha256()
    for path in sorted(paths):
        hasher.update(path.name.encode("utf-8"))
        hasher.update(path.read_bytes())
    return hasher.hexdigest()


def _select_validation_event_threshold(
    y_val_true: np.ndarray,
    y_val_raw_pred: np.ndarray,
) -> tuple[float, dict[str, float | int | None]]:
    """Select overflow detection threshold on validation split only."""
    y_bin = (y_val_true > 0).astype(int)
    pos_count = int(y_bin.sum())
    if pos_count == 0:
        return 0.50, {"positive_events": 0, "precision": None, "recall": None, "f1": None, "false_negatives": 0}

    best_thr = 0.50
    best_score = (-1.0, -1.0)
    best_stats: dict[str, float | int | None] = {}

    for thr in THRESHOLD_CANDIDATES:
        pred_bin = (y_val_raw_pred >= thr).astype(int)
        prec = float(precision_score(y_bin, pred_bin, zero_division=0))
        rec = float(recall_score(y_bin, pred_bin, zero_division=0))
        f1 = float(f1_score(y_bin, pred_bin, zero_division=0))
        fn = int(((y_bin == 1) & (pred_bin == 0)).sum())
        score_key = (round(f1, 6), round(rec, 6))
        if score_key > best_score:
            best_score = score_key
            best_thr = float(thr)
            best_stats = {
                "positive_events": pos_count,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "false_negatives": fn,
            }

    return best_thr, best_stats


def _fit_best_xgb_for_target(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_val: pd.DataFrame,
    y_val: np.ndarray,
    val_capacity: np.ndarray,
    target_kind: str,
    candidates: tuple[dict[str, Any], ...],
    seed: int,
) -> tuple[XGBRegressor, dict[str, Any], dict[str, Any]]:
    """Select best XGBRegressor hyperparameters strictly on validation set."""
    objectives = ("count:poisson", "reg:squarederror") if target_kind == "unmet_bed_demand" else ("reg:squarederror",)
    best_model: XGBRegressor | None = None
    best_params: dict[str, Any] = {}
    best_val_rmse = float("inf")
    best_val_mae = float("inf")
    best_val_raw_preds = np.zeros_like(y_val, dtype=float)

    for obj in objectives:
        eval_metric = "poisson-nloglik" if obj == "count:poisson" else "rmse"
        for cand in candidates:
            params = {
                **cand,
                "objective": obj,
                "eval_metric": eval_metric,
                "early_stopping_rounds": 25,
                "random_state": seed,
                "n_jobs": -1,
                "tree_method": "hist",
                "device": "cpu",
            }
            model = XGBRegressor(**params)
            model.fit(
                x_train,
                y_train,
                eval_set=[(x_val, y_val)],
                verbose=False,
            )
            raw_val = np.asarray(model.predict(x_val), dtype=float)
            if target_kind == "occupied_beds":
                post_val = postprocess_occupancy_predictions(raw_val, val_capacity)
            else:
                post_val = postprocess_unmet_predictions(raw_val)

            val_rmse = float(root_mean_squared_error(y_val, post_val))
            val_mae = float(mean_absolute_error(y_val, post_val))

            if (val_rmse, val_mae) < (best_val_rmse, best_val_mae):
                best_val_rmse = val_rmse
                best_val_mae = val_mae
                best_model = model
                best_params = {
                    **cand,
                    "objective": obj,
                    "eval_metric": eval_metric,
                    "best_iteration": int(getattr(model, "best_iteration", cand["n_estimators"])),
                }
                best_val_raw_preds = raw_val

    assert best_model is not None
    val_summary: dict[str, Any] = {
        "val_mae": round(best_val_mae, 4),
        "val_rmse": round(best_val_rmse, 4),
    }
    if target_kind == "unmet_bed_demand":
        thr, event_stats = _select_validation_event_threshold(y_val, best_val_raw_preds)
        val_summary["selected_event_threshold"] = thr
        val_summary["val_event_detection"] = event_stats

    return best_model, best_params, val_summary


def _dependency_versions() -> dict[str, str]:
    pkgs = ("python-dateutil", "pandas", "numpy", "scikit-learn", "xgboost", "joblib")
    versions: dict[str, str] = {}
    for pkg in pkgs:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def train_bed_forecasting_models(
    processed_dir: Path | None = None,
    model_dir: Path | None = None,
    *,
    candidates: tuple[dict[str, Any], ...] = XGB_CANDIDATE_GRID,
    rf_n_estimators: int = 80,
    rf_max_depth: int = 12,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Train pooled horizon-specific XGBoost models and RandomForest baselines."""
    t0 = time.perf_counter()
    proc_dir = Path(processed_dir) if processed_dir is not None else DEFAULT_PROCESSED_DIR
    out_dir = Path(model_dir) if model_dir is not None else DEFAULT_MODEL_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    prep_meta_path = proc_dir / "preprocessing_metadata.json"
    if not prep_meta_path.exists():
        raise FileNotFoundError(
            f"Preprocessing metadata not found at {prep_meta_path}. Run STEP 5 first."
        )
    prep_meta = json.loads(prep_meta_path.read_text(encoding="utf-8"))
    bed_meta = prep_meta["datasets"]["bed_forecast"]

    train_path = proc_dir / bed_meta["splits"]["train"]["filename"]
    val_path = proc_dir / bed_meta["splits"]["validation"]["filename"]
    test_path = proc_dir / bed_meta["splits"]["test"]["filename"]

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    raw_feature_names: list[str] = list(bed_meta["feature_names"])
    horizons: list[int] = [int(h) for h in bed_meta["horizons_hours"]]

    x_train, encoded_feature_names = encode_bed_feature_matrix(train_df, raw_feature_names)
    x_val, _ = encode_bed_feature_matrix(val_df, raw_feature_names, encoded_feature_names)
    val_capacity = val_df["total_capacity"].to_numpy(dtype=float)

    artifacts_info: dict[str, Any] = {}
    selected_hyperparams: dict[str, Any] = {}
    validation_metrics: dict[str, Any] = {}
    event_thresholds: dict[str, float] = {}

    for target_kind in ("occupied_beds", "unmet_bed_demand"):
        for h in horizons:
            target_col = f"target_{target_kind}_{h}h"
            y_train = train_df[target_col].to_numpy(dtype=float)
            y_val = val_df[target_col].to_numpy(dtype=float)

            xgb_model, best_params, val_summary = _fit_best_xgb_for_target(
                x_train=x_train,
                y_train=y_train,
                x_val=x_val,
                y_val=y_val,
                val_capacity=val_capacity,
                target_kind=target_kind,
                candidates=candidates,
                seed=seed,
            )
            xgb_filename = f"xgb_{target_kind}_{h}h.ubj"
            xgb_model.save_model(out_dir / xgb_filename)

            # Train Scikit-learn RandomForestRegressor baseline on training partition only
            rf_model = RandomForestRegressor(
                n_estimators=rf_n_estimators,
                max_depth=rf_max_depth,
                min_samples_leaf=5,
                random_state=seed,
                n_jobs=-1,
            )
            rf_model.fit(x_train, y_train)
            rf_filename = f"rf_baseline_{target_kind}_{h}h.joblib"
            joblib.dump(rf_model, out_dir / rf_filename)

            key = f"{target_kind}_{h}h"
            artifacts_info[key] = {
                "filename": xgb_filename,
                "format": "xgboost_ubj",
                "rf_baseline_filename": rf_filename,
                "target_column": target_col,
                "horizon_hours": h,
            }
            selected_hyperparams[key] = best_params
            validation_metrics[key] = val_summary
            if target_kind == "unmet_bed_demand":
                event_thresholds[str(h)] = float(val_summary["selected_event_threshold"])

    duration_secs = round(time.perf_counter() - t0, 2)
    fingerprint = _compute_dataset_fingerprint([train_path, val_path, test_path, prep_meta_path])

    preprocessing_cfg = {
        "hourly_horizons": horizons,
        "hourly_lags": [1, 3, 6, 12, 24, 48, 168],
        "hourly_rolling_windows": [3, 6, 12, 24, 168],
    }

    metadata = {
        "model_version": MODEL_VERSION,
        "architecture": (
            "Pooled cross-department direct multi-horizon XGBRegressor models "
            "(separate model per target and horizon; one-hot department indicators + capacity features)."
        ),
        "target_definitions": {
            "occupied_beds": "Instantaneous occupied bed count at issue_timestamp + horizon hours, clipped to [0, total_capacity].",
            "unmet_bed_demand": "Hourly rejected/overflow arrival requests during [target_ts, target_ts + 1h), rounded >= 0.",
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
        "selected_hyperparameters": selected_hyperparams,
        "event_thresholds": event_thresholds,
        "validation_metrics": validation_metrics,
        "dependency_versions": _dependency_versions(),
        "preprocessing_config": preprocessing_cfg,
        "dataset_fingerprint_sha256": fingerprint,
        "artifacts": artifacts_info,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "known_limitations": [
            "Trained on 365-day synthetic operational data (seed=42); not clinically validated.",
            "unmet_bed_demand overflow rate is sparse (~1% overall, 0 test positives in MED).",
            "Assumes caller-supplied physical total_capacity unless explicit schedule changes are provided.",
        ],
    }

    meta_out = out_dir / "model_metadata.json"
    meta_out.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train XGBoost and baseline bed demand models.")
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    meta = train_bed_forecasting_models(
        processed_dir=args.processed_dir,
        model_dir=args.model_dir,
        seed=args.seed,
    )
    print(f"Training completed in {meta['training_duration_seconds']}s (version={meta['model_version']}):")
    for key, val_m in meta["validation_metrics"].items():
        print(f"  - {key}: {val_m}")


if __name__ == "__main__":
    main()
