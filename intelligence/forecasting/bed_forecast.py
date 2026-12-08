"""Inference interface, feature matrix encoding, and constraint validation for bed forecasting.

Loads trusted locally trained XGBoost models from
``intelligence/trained_models/bed_forecast/`` and computes short-horizon bed
occupancy and overflow demand forecasts strictly from caller-supplied live
operational state and recent historical observations.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from intelligence.forecasting.feature_engineering import (
    FeatureEngineeringConfig,
    InsufficientHistoryError as FeatureInsufficientHistoryError,
    build_bed_forecast_features,
)
from intelligence.forecasting.preprocessing import (
    ALLOWED_DEPARTMENT_CODES,
    REPO_ROOT,
    parse_utc_timestamps,
)


DEFAULT_MODEL_DIR = REPO_ROOT / "intelligence" / "trained_models" / "bed_forecast"
SUPPORTED_DEPARTMENTS: tuple[str, ...] = ("ER", "ICU", "MED", "PED", "SURG")
DEPARTMENT_ID_BY_CODE: dict[str, int] = {
    "ER": 1,
    "MED": 2,
    "ICU": 3,
    "SURG": 4,
    "PED": 5,
}
SUPPORTED_HORIZONS: tuple[int, ...] = (1, 6, 12, 24)
MAX_STALENESS_HOURS = 2.0


class BedForecastError(ValueError):
    """Base error for bed demand forecasting."""


class InvalidDepartmentError(BedForecastError):
    """Raised when department_code is unknown or unsupported."""


class UnsupportedHorizonError(BedForecastError):
    """Raised when forecast_hours is not among supported horizons."""


class InvalidOperationalInputError(BedForecastError):
    """Raised when caller-supplied live operational inputs are missing or malformed."""


class InvalidCapacityError(BedForecastError):
    """Raised when bed capacity counts are negative or inconsistent."""


class StaleOperationalInputError(BedForecastError):
    """Raised when operational snapshot or history is stale or future-dated."""


class InsufficientHistoryError(BedForecastError):
    """Raised when caller history is shorter than required lag windows."""


class MissingModelArtifactError(FileNotFoundError):
    """Raised when trained XGBoost artifacts or metadata are missing."""


def encode_bed_feature_matrix(
    df: pd.DataFrame,
    raw_feature_names: list[str],
    encoded_feature_names: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Convert raw STEP 5 bed feature columns into a numeric model matrix.

    Replaces categorical ``department_code`` with deterministic binary indicators
    for canonical departments (``dept_ER``, ``dept_ICU``, ``dept_MED``, ``dept_PED``,
    ``dept_SURG``) so no validation or test statistics are ever fit.
    """
    missing = [col for col in raw_feature_names if col not in df.columns]
    if missing:
        raise InvalidOperationalInputError(
            f"Input feature dataframe is missing required columns: {missing}"
        )

    matrix = df[[col for col in raw_feature_names if col != "department_code"]].copy()
    dept_series = df["department_code"].astype(str).str.strip().str.upper()
    for code in SUPPORTED_DEPARTMENTS:
        matrix[f"dept_{code}"] = (dept_series == code).astype(int)

    if encoded_feature_names is not None:
        missing_enc = [col for col in encoded_feature_names if col not in matrix.columns]
        if missing_enc:
            raise InvalidOperationalInputError(
                f"Encoded feature matrix missing expected model columns: {missing_enc}"
            )
        matrix = matrix[encoded_feature_names]

    return matrix.astype(float), list(matrix.columns)


def postprocess_occupancy_predictions(
    raw_preds: np.ndarray | float,
    total_capacity: np.ndarray | int,
) -> np.ndarray | int:
    """Round predicted occupied beds to non-negative integers capped at physical capacity."""
    arr = np.asarray(raw_preds, dtype=float)
    cap = np.asarray(total_capacity, dtype=float)
    if np.any(cap < 0):
        raise InvalidCapacityError("total_capacity cannot be negative.")
    rounded = np.rint(arr)
    clipped = np.clip(rounded, 0.0, cap).astype(int)
    if np.ndim(raw_preds) == 0 and np.ndim(total_capacity) == 0:
        return int(clipped.item())
    return clipped


def postprocess_unmet_predictions(raw_preds: np.ndarray | float) -> np.ndarray | int:
    """Round predicted hourly unmet demand requests to non-negative integers."""
    arr = np.asarray(raw_preds, dtype=float)
    clipped = np.clip(np.rint(arr), 0.0, None).astype(int)
    if np.ndim(raw_preds) == 0:
        return int(clipped.item())
    return clipped


def load_bed_forecast_bundle(
    model_dir: Path | None = None,
    horizons: tuple[int, ...] | None = None,
) -> tuple[dict[str, Any], dict[tuple[str, int], XGBRegressor]]:
    """Load trusted local XGBoost models and metadata without retraining."""
    artifact_dir = Path(model_dir) if model_dir is not None else DEFAULT_MODEL_DIR
    meta_path = artifact_dir / "model_metadata.json"
    if not meta_path.exists():
        raise MissingModelArtifactError(
            f"Trained bed forecast metadata not found at {meta_path}. Run train_bed_model.py first."
        )

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    target_horizons = horizons if horizons is not None else tuple(metadata["forecast_horizons"])
    models: dict[tuple[str, int], XGBRegressor] = {}

    for target_kind in ("occupied_beds", "unmet_bed_demand"):
        for h in target_horizons:
            artifact_info = metadata["artifacts"][f"{target_kind}_{h}h"]
            model_path = artifact_dir / artifact_info["filename"]
            if not model_path.exists():
                raise MissingModelArtifactError(
                    f"Required XGBoost model artifact missing: {model_path}"
                )
            model = XGBRegressor()
            model.load_model(model_path)
            models[(target_kind, int(h))] = model

    return metadata, models


def _validate_operational_state(
    department_code: str,
    operational_state: dict[str, Any],
    issue_ts: pd.Timestamp,
    max_staleness_hours: float,
) -> dict[str, Any]:
    if not isinstance(operational_state, dict):
        raise InvalidOperationalInputError("operational_state must be a dictionary.")

    required_keys = (
        "total_capacity",
        "occupied_beds",
        "available_beds",
        "reserved_beds",
        "maintenance_beds",
        "captured_at",
    )
    missing = [k for k in required_keys if k not in operational_state]
    if missing:
        raise InvalidOperationalInputError(
            f"operational_state missing required fields: {missing}"
        )

    if "department_code" in operational_state:
        snap_dept = str(operational_state["department_code"]).strip().upper()
        if snap_dept != department_code:
            raise InvalidOperationalInputError(
                f"operational_state department '{snap_dept}' != requested '{department_code}'."
            )

    counts: dict[str, int] = {}
    for key in ("total_capacity", "occupied_beds", "available_beds", "reserved_beds", "maintenance_beds"):
        val = operational_state[key]
        if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
            raise InvalidCapacityError(f"'{key}' must be an integer, got {type(val).__name__}.")
        if int(val) < 0:
            raise InvalidCapacityError(f"'{key}' cannot be negative (got {val}).")
        counts[key] = int(val)

    if counts["total_capacity"] <= 0:
        raise InvalidCapacityError("total_capacity must be > 0 for bed forecasting.")

    accounted = (
        counts["occupied_beds"]
        + counts["available_beds"]
        + counts["reserved_beds"]
        + counts["maintenance_beds"]
    )
    if accounted != counts["total_capacity"]:
        raise InvalidCapacityError(
            "Bed counts must satisfy occupied + available + reserved + maintenance == total_capacity "
            f"({accounted} != {counts['total_capacity']})."
        )

    captured_ts = pd.to_datetime(operational_state["captured_at"], utc=True, errors="coerce")
    if pd.isna(captured_ts):
        raise InvalidOperationalInputError("operational_state['captured_at'] must be a valid UTC timestamp.")
    if captured_ts > issue_ts + pd.Timedelta(seconds=5):
        raise StaleOperationalInputError("operational_state['captured_at'] is in the future relative to issue_timestamp.")
    age_hours = (issue_ts - captured_ts).total_seconds() / 3600.0
    if age_hours > max_staleness_hours:
        raise StaleOperationalInputError(
            f"operational_state is stale ({age_hours:.2f}h old > {max_staleness_hours:.2f}h max)."
        )

    return {
        **counts,
        "captured_at": captured_ts,
        "admissions_count": int(operational_state.get("admissions_count", 0)),
        "discharges_count": int(operational_state.get("discharges_count", 0)),
        "unmet_bed_demand": int(operational_state.get("unmet_bed_demand", 0)),
        "surge_active": int(bool(operational_state.get("surge_active", False))),
    }


def _prepare_inference_history(
    department_code: str,
    history_df: pd.DataFrame,
    validated_state: dict[str, Any],
    issue_ts: pd.Timestamp,
    required_lags: tuple[int, ...],
    required_windows: tuple[int, ...],
) -> pd.DataFrame:
    if not isinstance(history_df, pd.DataFrame) or history_df.empty:
        raise InsufficientHistoryError("history_df must be a non-empty DataFrame.")

    required_hist_cols = {
        "timestamp",
        "department_code",
        "total_capacity",
        "occupied_beds",
        "available_beds",
        "reserved_beds",
        "maintenance_beds",
        "admissions_count",
        "discharges_count",
        "unmet_bed_demand",
    }
    missing = sorted(required_hist_cols - set(history_df.columns))
    if missing:
        raise InvalidOperationalInputError(f"history_df missing required columns: {missing}")

    dept_hist = history_df.copy()
    dept_hist["department_code"] = dept_hist["department_code"].astype(str).str.strip().str.upper()
    dept_hist = dept_hist[dept_hist["department_code"] == department_code].copy()
    if dept_hist.empty:
        raise InsufficientHistoryError(
            f"No historical rows provided in history_df for department '{department_code}'."
        )

    dept_hist["ts_parsed"] = parse_utc_timestamps(dept_hist["timestamp"], "history_df.timestamp")
    # Restrict strictly to <= issue_timestamp so future rows passed inadvertently cannot leak
    dept_hist = dept_hist[dept_hist["ts_parsed"] <= issue_ts].sort_values("ts_parsed").reset_index(drop=True)

    min_steps = max(max(required_lags) + 1, max(required_windows))
    if len(dept_hist) < min_steps:
        raise InsufficientHistoryError(
            f"Department '{department_code}' requires at least {min_steps} hourly observations "
            f"at or before {issue_ts.isoformat()}, got {len(dept_hist)}."
        )

    latest_hist_ts = dept_hist["ts_parsed"].iloc[-1]
    if latest_hist_ts != issue_ts.floor("h"):
        gap_hours = (issue_ts.floor("h") - latest_hist_ts).total_seconds() / 3600.0
        if abs(gap_hours) > 1.0:
            raise StaleOperationalInputError(
                f"Latest history timestamp ({latest_hist_ts.isoformat()}) does not reach "
                f"issue_timestamp ({issue_ts.isoformat()})."
            )

    if "department_id" not in dept_hist.columns:
        dept_hist["department_id"] = DEPARTMENT_ID_BY_CODE[department_code]
    if "occupancy_rate_pct" not in dept_hist.columns:
        dept_hist["occupancy_rate_pct"] = np.round(
            (dept_hist["occupied_beds"] / dept_hist["total_capacity"]) * 100.0, 2
        )
    if "surge_active" not in dept_hist.columns:
        dept_hist["surge_active"] = 0

    # Sync the issuance row (latest timestamp) with validated live operational capacity & state
    last_idx = dept_hist.index[-1]
    for field in ("total_capacity", "occupied_beds", "available_beds", "reserved_beds", "maintenance_beds"):
        dept_hist.loc[last_idx, field] = validated_state[field]
    dept_hist.loc[last_idx, "occupancy_rate_pct"] = round(
        (validated_state["occupied_beds"] / validated_state["total_capacity"]) * 100.0, 2
    )
    if "admissions_count" in dept_hist.columns and validated_state["admissions_count"] > 0:
        dept_hist.loc[last_idx, "admissions_count"] = validated_state["admissions_count"]
    if "discharges_count" in dept_hist.columns and validated_state["discharges_count"] > 0:
        dept_hist.loc[last_idx, "discharges_count"] = validated_state["discharges_count"]
    if "unmet_bed_demand" in dept_hist.columns and validated_state["unmet_bed_demand"] > 0:
        dept_hist.loc[last_idx, "unmet_bed_demand"] = validated_state["unmet_bed_demand"]

    return dept_hist.drop(columns=["ts_parsed"])


def forecast_bed_demand(
    department_code: str,
    forecast_hours: int,
    operational_state: dict[str, Any],
    history_df: pd.DataFrame,
    issue_timestamp: datetime | str,
    *,
    model_dir: Path | None = None,
    max_staleness_hours: float = MAX_STALENESS_HOURS,
) -> dict[str, Any]:
    """Compute a constrained bed occupancy and overflow forecast from live state + history."""
    if not isinstance(department_code, str) or not department_code.strip():
        raise InvalidDepartmentError("department_code must be a non-empty string.")
    dept = department_code.strip().upper()
    if dept not in ALLOWED_DEPARTMENT_CODES:
        raise InvalidDepartmentError(
            f"Unknown department_code '{department_code}'. Supported: {sorted(ALLOWED_DEPARTMENT_CODES)}."
        )

    if isinstance(forecast_hours, bool) or not isinstance(forecast_hours, (int, np.integer)):
        raise UnsupportedHorizonError("forecast_hours must be an integer.")
    horizon = int(forecast_hours)

    metadata, models = load_bed_forecast_bundle(model_dir=model_dir)
    supported_horizons = tuple(int(h) for h in metadata["forecast_horizons"])
    if horizon not in supported_horizons:
        raise UnsupportedHorizonError(
            f"Unsupported forecast horizon {horizon}h. Supported: {supported_horizons}."
        )

    issue_ts = pd.to_datetime(issue_timestamp, utc=True, errors="coerce")
    if pd.isna(issue_ts):
        raise InvalidOperationalInputError("issue_timestamp must be a valid UTC timestamp.")

    state = _validate_operational_state(dept, operational_state, issue_ts, max_staleness_hours)

    prep_cfg_dict = metadata["preprocessing_config"]
    feat_cfg = FeatureEngineeringConfig(
        hourly_horizons=tuple(int(h) for h in prep_cfg_dict["hourly_horizons"]),
        hourly_lags=tuple(int(lag) for lag in prep_cfg_dict["hourly_lags"]),
        hourly_rolling_windows=tuple(int(w) for w in prep_cfg_dict["hourly_rolling_windows"]),
    )

    prepared_hist = _prepare_inference_history(
        department_code=dept,
        history_df=history_df,
        validated_state=state,
        issue_ts=issue_ts,
        required_lags=feat_cfg.hourly_lags,
        required_windows=feat_cfg.hourly_rolling_windows,
    )

    try:
        features_df, _ = build_bed_forecast_features(prepared_hist, config=feat_cfg)
    except FeatureInsufficientHistoryError as exc:
        raise InsufficientHistoryError(str(exc)) from exc
    except ValueError as exc:
        raise InvalidOperationalInputError(str(exc)) from exc

    latest_row = features_df.iloc[[-1]].copy()
    raw_feature_names = metadata["raw_feature_names"]
    encoded_feature_names = metadata["encoded_feature_names"]
    if latest_row[raw_feature_names].isna().any().any():
        raise InsufficientHistoryError(
            f"Computed feature vector for '{dept}' contains missing lag/rolling values."
        )

    x_infer, _ = encode_bed_feature_matrix(
        latest_row,
        raw_feature_names=raw_feature_names,
        encoded_feature_names=encoded_feature_names,
    )

    occ_model = models[("occupied_beds", horizon)]
    unmet_model = models[("unmet_bed_demand", horizon)]

    raw_occ_pred = float(occ_model.predict(x_infer)[0])
    raw_unmet_pred = float(max(0.0, unmet_model.predict(x_infer)[0]))

    predicted_occupied = int(
        postprocess_occupancy_predictions(raw_occ_pred, state["total_capacity"])
    )
    predicted_unmet = int(postprocess_unmet_predictions(raw_unmet_pred))

    event_threshold = float(metadata["event_thresholds"][str(horizon)])
    overflow_event_predicted = bool(raw_unmet_pred >= event_threshold)

    # Operational ceiling at issuance time accounting for currently reserved/maintenance beds
    operational_ceiling_at_issue = max(
        0,
        state["total_capacity"] - state["reserved_beds"] - state["maintenance_beds"],
    )
    projected_occupancy_shortage = max(
        predicted_unmet,
        max(0, predicted_occupied - operational_ceiling_at_issue),
    )

    predicted_additional_demand_net = max(0, predicted_occupied - state["occupied_beds"]) + predicted_unmet
    target_ts = issue_ts + pd.Timedelta(hours=horizon)

    return {
        "department": dept,
        "department_code": dept,
        "forecast_hours": horizon,
        "issue_timestamp": issue_ts.isoformat(),
        "target_timestamp": target_ts.isoformat(),
        "current_occupancy": state["occupied_beds"],
        "total_capacity": state["total_capacity"],
        "available_beds": state["available_beds"],
        "reserved_beds": state["reserved_beds"],
        "maintenance_beds": state["maintenance_beds"],
        "predicted_occupied_beds": predicted_occupied,
        "raw_predicted_occupied_beds": round(raw_occ_pred, 4),
        "predicted_unmet_bed_demand": predicted_unmet,
        "raw_predicted_unmet_bed_demand": round(raw_unmet_pred, 4),
        "overflow_event_threshold": event_threshold,
        "overflow_event_predicted": overflow_event_predicted,
        # Provisional external mapping pending contracts/api_contracts.json sign-off
        "predicted_demand": predicted_occupied + predicted_unmet,
        "predicted_shortage": projected_occupancy_shortage,
        "predicted_additional_demand_proxy": predicted_additional_demand_net,
        "data_source": "intelligence",
        "model_version": metadata["model_version"],
        "synthetic_only": True,
        "is_clinically_validated": False,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "assumptions": [
            "Model trained exclusively on 365-day synthetic hospital operational data (seed=42).",
            "Not clinically validated; requires authorized human approval before execution.",
            "occupied_beds forecast is rounded and clipped to [0, caller total_capacity].",
            "unmet_bed_demand represents predicted hourly overflow requests, not a persistent waiting queue.",
            "Assumes caller-supplied total_capacity remains fixed unless explicit changes are supplied.",
        ],
    }


def predict_bed_demand(
    department: str,
    hours: int,
    *,
    operational_state: dict[str, Any] | None = None,
    history_df: pd.DataFrame | None = None,
    issue_timestamp: datetime | str | None = None,
    model_dir: Path | None = None,
) -> dict[str, Any]:
    """Master-Plan illustrative signature wrapper requiring caller-supplied live inputs.

    Never falls back to synthetic training CSVs when live operational inputs are omitted.
    """
    if operational_state is None or history_df is None or issue_timestamp is None:
        raise InvalidOperationalInputError(
            "predict_bed_demand requires caller-supplied 'operational_state', 'history_df', and "
            "'issue_timestamp'. Training datasets are never substituted as live hospital state."
        )
    return forecast_bed_demand(
        department_code=department,
        forecast_hours=hours,
        operational_state=operational_state,
        history_df=history_df,
        issue_timestamp=issue_timestamp,
        model_dir=model_dir,
    )
