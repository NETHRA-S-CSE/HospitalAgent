"""Inference interface and cumulative post-processing for patient admission forecasting.

Loads locally trained XGBoost models from
``intelligence/trained_models/admission_forecast/`` and predicts cumulative
successfully admitted patients and incoming admission requests over
``(issue_timestamp, issue_timestamp + forecast_hours]`` strictly from
caller-supplied historical observations and live operational state.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from intelligence.forecasting.bed_forecast import (
    DEPARTMENT_ID_BY_CODE,
    MAX_STALENESS_HOURS,
    SUPPORTED_DEPARTMENTS,
    InsufficientHistoryError,
    InvalidDepartmentError,
    InvalidOperationalInputError,
    MissingModelArtifactError,
    StaleOperationalInputError,
    UnsupportedHorizonError,
    _validate_operational_state,
    encode_bed_feature_matrix,
)
from intelligence.forecasting.feature_engineering import (
    FeatureEngineeringConfig,
    InsufficientHistoryError as FeatureInsufficientHistoryError,
    build_admission_forecast_features,
)
from intelligence.forecasting.preprocessing import (
    ALLOWED_DEPARTMENT_CODES,
    REPO_ROOT,
    parse_utc_timestamps,
)


DEFAULT_ADMISSION_MODEL_DIR = REPO_ROOT / "intelligence" / "trained_models" / "admission_forecast"


def postprocess_cumulative_matrix(
    raw_by_horizon: dict[int, np.ndarray],
    horizons: tuple[int, ...] | list[int],
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Enforce non-negativity and non-decreasing cumulative counts across horizons.

    Returns ``(expected_float_by_horizon, rounded_int_by_horizon)`` without capping
    cumulative admissions at physical bed capacity (patient turnover allows > capacity
    cumulative admissions over 6-24h intervals).
    """
    sorted_h = sorted(int(h) for h in horizons)
    stacked = np.vstack([np.clip(np.asarray(raw_by_horizon[h], dtype=float), 0.0, None) for h in sorted_h])
    monotonic_float = np.maximum.accumulate(stacked, axis=0)
    monotonic_int = np.rint(monotonic_float).astype(int)

    expected_out = {h: monotonic_float[idx] for idx, h in enumerate(sorted_h)}
    rounded_out = {h: monotonic_int[idx] for idx, h in enumerate(sorted_h)}
    return expected_out, rounded_out


def reconcile_admission_and_request_matrices(
    raw_admissions_by_horizon: dict[int, np.ndarray],
    raw_requests_by_horizon: dict[int, np.ndarray],
    horizons: tuple[int, ...] | list[int],
) -> tuple[
    dict[int, np.ndarray],
    dict[int, np.ndarray],
    dict[int, np.ndarray],
    dict[int, np.ndarray],
    dict[int, np.ndarray],
]:
    """Reconcile cumulative admissions and incoming-request forecasts on the same cohort.

    In the synthetic hospital generator, ``incoming_requests_count == admissions_count +
    unmet_bed_demand`` at every hour (admissions never drain an external queue), so
    ``expected_admissions <= expected_incoming_requests`` must hold continuously BEFORE
    rounding across all horizons. Because ``max(f(h), g(h))`` of two non-decreasing
    curves is also non-decreasing, both horizon monotonicity and cohort consistency hold
    jointly.

    Returns ``(exp_adm, int_adm, exp_req, int_req, cohort_adjusted_mask)``.
    """
    sorted_h = sorted(int(h) for h in horizons)
    exp_adm_map, int_adm_map = postprocess_cumulative_matrix(raw_admissions_by_horizon, sorted_h)
    exp_req_map, _ = postprocess_cumulative_matrix(raw_requests_by_horizon, sorted_h)

    rec_exp_req_map: dict[int, np.ndarray] = {}
    rec_int_req_map: dict[int, np.ndarray] = {}
    adjusted_map: dict[int, np.ndarray] = {}
    for h in sorted_h:
        adj_mask = exp_req_map[h] < exp_adm_map[h] - 1e-12
        rec_exp = np.maximum(exp_req_map[h], exp_adm_map[h])
        rec_int = np.maximum(int_adm_map[h], np.rint(rec_exp).astype(int))
        rec_exp_req_map[h] = rec_exp
        rec_int_req_map[h] = rec_int
        adjusted_map[h] = adj_mask

    return exp_adm_map, int_adm_map, rec_exp_req_map, rec_int_req_map, adjusted_map


def load_admission_forecast_bundle(
    model_dir: Path | None = None,
    horizons: tuple[int, ...] | None = None,
) -> tuple[dict[str, Any], dict[tuple[str, int, str], XGBRegressor]]:
    """Load trusted local XGBoost admission models and metadata without retraining."""
    artifact_dir = Path(model_dir) if model_dir is not None else DEFAULT_ADMISSION_MODEL_DIR
    meta_path = artifact_dir / "model_metadata.json"
    if not meta_path.exists():
        raise MissingModelArtifactError(
            f"Admission forecast metadata not found at {meta_path}. Run train_admission_model.py first."
        )

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    target_horizons = horizons if horizons is not None else tuple(int(h) for h in metadata["forecast_horizons"])
    arch = metadata.get("selected_architecture", "pooled")
    models: dict[tuple[str, int, str], XGBRegressor] = {}

    for target_kind in ("cum_admissions", "cum_incoming_requests"):
        for h in target_horizons:
            entry = metadata["artifacts"][f"{target_kind}_{h}h"]
            if arch == "department_specific" and "by_department" in entry:
                for dept, fname in entry["by_department"].items():
                    m_path = artifact_dir / fname
                    if not m_path.exists():
                        raise MissingModelArtifactError(f"Missing model artifact: {m_path}")
                    model = XGBRegressor()
                    model.load_model(m_path)
                    models[(target_kind, int(h), dept)] = model
            else:
                m_path = artifact_dir / entry["filename"]
                if not m_path.exists():
                    raise MissingModelArtifactError(f"Missing model artifact: {m_path}")
                model = XGBRegressor()
                model.load_model(m_path)
                models[(target_kind, int(h), "POOLED")] = model

    return metadata, models


def _prepare_admission_inference_history(
    department_code: str,
    history_df: pd.DataFrame,
    issue_ts: pd.Timestamp,
    required_lags: tuple[int, ...],
    required_windows: tuple[int, ...],
    operational_state: dict[str, Any] | None = None,
    max_staleness_hours: float = MAX_STALENESS_HOURS,
) -> pd.DataFrame:
    if not isinstance(history_df, pd.DataFrame) or history_df.empty:
        raise InsufficientHistoryError("history_df must be a non-empty DataFrame.")

    required_cols = {
        "timestamp",
        "department_code",
        "total_capacity",
        "occupied_beds",
        "available_beds",
        "admissions_count",
        "discharges_count",
        "unmet_bed_demand",
        "emergency_arrivals_count",
    }
    missing = sorted(required_cols - set(history_df.columns))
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
    dept_hist = dept_hist[dept_hist["ts_parsed"] <= issue_ts].sort_values("ts_parsed").reset_index(drop=True)

    min_steps = max(max(required_lags) + 1, max(required_windows))
    if len(dept_hist) < min_steps:
        raise InsufficientHistoryError(
            f"Department '{department_code}' requires at least {min_steps} hourly observations "
            f"at or before {issue_ts.isoformat()}, got {len(dept_hist)}."
        )

    latest_hist_ts = dept_hist["ts_parsed"].iloc[-1]
    if abs((issue_ts.floor("h") - latest_hist_ts).total_seconds() / 3600.0) > max_staleness_hours:
        raise StaleOperationalInputError(
            f"Latest history timestamp ({latest_hist_ts.isoformat()}) is stale relative to "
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

    if operational_state is not None:
        validated = _validate_operational_state(
            department_code, operational_state, issue_ts, max_staleness_hours
        )
        last_idx = dept_hist.index[-1]
        dept_hist.loc[last_idx, "total_capacity"] = validated["total_capacity"]
        dept_hist.loc[last_idx, "occupied_beds"] = validated["occupied_beds"]
        dept_hist.loc[last_idx, "available_beds"] = validated["available_beds"]
        dept_hist.loc[last_idx, "occupancy_rate_pct"] = round(
            (validated["occupied_beds"] / validated["total_capacity"]) * 100.0, 2
        )

    return dept_hist.drop(columns=["ts_parsed"])


def predict_admission_demand(
    department: str,
    hours: int,
    *,
    issue_timestamp: datetime | str | None = None,
    history_df: pd.DataFrame | None = None,
    operational_state: dict[str, Any] | None = None,
    model_dir: Path | None = None,
    max_staleness_hours: float = MAX_STALENESS_HOURS,
) -> dict[str, Any]:
    """Predict cumulative admissions and incoming requests for ``(issue_ts, issue_ts + hours]``.

    Never accesses PostgreSQL or reads training CSVs as live operational state.
    """
    if not isinstance(department, str) or not department.strip():
        raise InvalidDepartmentError("department must be a non-empty string.")
    dept = department.strip().upper()
    if dept not in ALLOWED_DEPARTMENT_CODES:
        raise InvalidDepartmentError(
            f"Unknown department '{department}'. Supported: {sorted(ALLOWED_DEPARTMENT_CODES)}."
        )

    if isinstance(hours, bool) or not isinstance(hours, (int, np.integer)):
        raise UnsupportedHorizonError("hours must be an integer.")
    horizon = int(hours)

    if issue_timestamp is None or history_df is None:
        raise InvalidOperationalInputError(
            "predict_admission_demand requires caller-supplied 'issue_timestamp' and 'history_df'."
        )

    issue_ts = pd.to_datetime(issue_timestamp, utc=True, errors="coerce")
    if pd.isna(issue_ts):
        raise InvalidOperationalInputError("issue_timestamp must be a valid UTC timestamp.")

    metadata, models = load_admission_forecast_bundle(model_dir=model_dir)
    supported_horizons = sorted(int(h) for h in metadata["forecast_horizons"])
    if horizon not in supported_horizons:
        raise UnsupportedHorizonError(
            f"Unsupported forecast horizon {horizon}h. Supported: {supported_horizons}."
        )

    prep_cfg = metadata["preprocessing_config"]
    feat_cfg = FeatureEngineeringConfig(
        hourly_horizons=tuple(int(h) for h in prep_cfg["hourly_horizons"]),
        hourly_lags=tuple(int(lag) for lag in prep_cfg["hourly_lags"]),
        hourly_rolling_windows=tuple(int(w) for w in prep_cfg["hourly_rolling_windows"]),
    )

    prepared_hist = _prepare_admission_inference_history(
        department_code=dept,
        history_df=history_df,
        issue_ts=issue_ts,
        required_lags=feat_cfg.hourly_lags,
        required_windows=feat_cfg.hourly_rolling_windows,
        operational_state=operational_state,
        max_staleness_hours=max_staleness_hours,
    )

    try:
        features_df, _ = build_admission_forecast_features(
            bed_occupancy_df=prepared_hist,
            patient_admissions_df=None,
            config=feat_cfg,
        )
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

    arch = metadata.get("selected_architecture", "pooled")
    model_key_scope = dept if arch == "department_specific" else "POOLED"

    # Predict all supported horizons so monotonic cumulative post-processing matches evaluation
    raw_adm = {
        h: np.array([float(models[("cum_admissions", h, model_key_scope)].predict(x_infer)[0])])
        for h in supported_horizons
    }
    raw_req = {
        h: np.array([float(models[("cum_incoming_requests", h, model_key_scope)].predict(x_infer)[0])])
        for h in supported_horizons
    }

    exp_adm_map, int_adm_map, exp_req_map, int_req_map, cohort_adj_map = (
        reconcile_admission_and_request_matrices(raw_adm, raw_req, supported_horizons)
    )

    raw_adm_h = float(max(0.0, raw_adm[horizon][0]))
    exp_adm_h = round(float(exp_adm_map[horizon][0]), 4)
    pred_adm_h = int(int_adm_map[horizon][0])

    raw_req_h = float(max(0.0, raw_req[horizon][0]))
    exp_req_h = round(float(exp_req_map[horizon][0]), 4)
    if exp_req_h < exp_adm_h:
        exp_req_h = exp_adm_h
    pred_req_h = max(pred_adm_h, int(int_req_map[horizon][0]))

    expected_overflow = round(max(0.0, exp_req_h - exp_adm_h), 4)
    cohort_reconciled = bool(cohort_adj_map[horizon][0]) or (round(raw_req_h, 4) < round(raw_adm_h, 4))

    monotonicity_adjusted = bool(
        (exp_adm_h > round(raw_adm_h, 4) + 1e-6) or (exp_req_h > round(raw_req_h, 4) + 1e-6)
    )
    interval_end = issue_ts + pd.Timedelta(hours=horizon)

    return {
        "department": dept,
        "department_code": dept,
        "forecast_hours": horizon,
        "forecast_issued_at": issue_ts.isoformat(),
        "forecast_interval_start": issue_ts.isoformat(),
        "forecast_interval_end": interval_end.isoformat(),
        "raw_expected_admissions": round(raw_adm_h, 4),
        "raw_expected_incoming_requests": round(raw_req_h, 4),
        "expected_admissions": exp_adm_h,
        "predicted_admissions": pred_adm_h,
        "expected_incoming_requests": exp_req_h,
        "predicted_incoming_requests": pred_req_h,
        "expected_overflow": expected_overflow,
        "predicted_expected_overflow": max(0, pred_req_h - pred_adm_h),
        "cohort_reconciled": cohort_reconciled,
        "monotonicity_adjusted": monotonicity_adjusted,
        "model_version": metadata["model_version"],
        "selected_architecture": arch,
        "data_source": "intelligence",
        "synthetic_only": True,
        "is_clinically_validated": False,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "assumptions": [
            "Model trained exclusively on 365-day synthetic hospital operational data (seed=42).",
            "Cumulative forecast spans (forecast_interval_start, forecast_interval_end].",
            "Not capped at physical bed capacity because patient turnover enables > capacity admissions.",
            "Monotonic cumulative post-processing and continuous cohort reconciliation (admissions <= incoming_requests) applied identically across evaluation and inference.",
            "Not clinically validated admission guidance; requires authorized human review.",
        ],
    }


def predict_hospital_admission_demand(
    hours: int,
    *,
    issue_timestamp: datetime | str,
    history_df: pd.DataFrame,
    operational_states: dict[str, dict[str, Any]] | None = None,
    model_dir: Path | None = None,
) -> dict[str, Any]:
    """Reconcile department-level and hospital-wide cumulative admission forecasts."""
    by_department: dict[str, dict[str, Any]] = {}
    for dept in SUPPORTED_DEPARTMENTS:
        op_state = operational_states.get(dept) if operational_states else None
        by_department[dept] = predict_admission_demand(
            department=dept,
            hours=hours,
            issue_timestamp=issue_timestamp,
            history_df=history_df,
            operational_state=op_state,
            model_dir=model_dir,
        )

    total_adm = sum(item["predicted_admissions"] for item in by_department.values())
    total_exp_adm = round(sum(item["expected_admissions"] for item in by_department.values()), 4)
    total_req = sum(item["predicted_incoming_requests"] for item in by_department.values())
    total_exp_req = round(sum(item["expected_incoming_requests"] for item in by_department.values()), 4)
    total_raw_adm = round(sum(item["raw_expected_admissions"] for item in by_department.values()), 4)
    total_raw_req = round(sum(item["raw_expected_incoming_requests"] for item in by_department.values()), 4)
    total_exp_overflow = round(max(0.0, total_exp_req - total_exp_adm), 4)
    sample = next(iter(by_department.values()))

    return {
        "scope": "hospital_wide",
        "forecast_hours": int(hours),
        "forecast_issued_at": sample["forecast_issued_at"],
        "forecast_interval_start": sample["forecast_interval_start"],
        "forecast_interval_end": sample["forecast_interval_end"],
        "total_raw_expected_admissions": total_raw_adm,
        "total_raw_expected_incoming_requests": total_raw_req,
        "total_predicted_admissions": total_adm,
        "total_expected_admissions": total_exp_adm,
        "total_predicted_incoming_requests": total_req,
        "total_expected_incoming_requests": total_exp_req,
        "total_expected_overflow": total_exp_overflow,
        "total_predicted_expected_overflow": max(0, total_req - total_adm),
        "by_department": by_department,
        "model_version": sample["model_version"],
        "data_source": "intelligence",
        "synthetic_only": True,
        "is_clinically_validated": False,
    }
