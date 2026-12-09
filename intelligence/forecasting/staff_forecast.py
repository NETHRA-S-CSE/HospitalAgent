"""Inference interface and constraint validation for 8-hour shift staff forecasting.

Loads locally trained XGBoost models from
``intelligence/trained_models/staff_forecast/`` and predicts upcoming 8-hour shift
workload, available staff, absent staff, and staff-patient assignment slots strictly
from caller-supplied completed shift history and live operational state.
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
    SUPPORTED_DEPARTMENTS,
    InsufficientHistoryError,
    InvalidCapacityError,
    InvalidDepartmentError,
    InvalidOperationalInputError,
    MissingModelArtifactError,
    StaleOperationalInputError,
    UnsupportedHorizonError,
)
from intelligence.forecasting.feature_engineering import (
    InsufficientHistoryError as FeatureInsufficientHistoryError,
    build_staff_shift_forecast_features,
)
from intelligence.forecasting.preprocessing import (
    ALLOWED_DEPARTMENT_CODES,
    ALLOWED_STAFF_ROLES,
    ALLOWED_STAFF_SHIFTS,
    REPO_ROOT,
    parse_utc_timestamps,
)


DEFAULT_STAFF_MODEL_DIR = REPO_ROOT / "intelligence" / "trained_models" / "staff_forecast"
SUPPORTED_ROLES: tuple[str, ...] = ("doctor", "nurse", "support")
SUPPORTED_SHIFTS: tuple[str, ...] = ("day", "evening", "night")
SUPPORTED_SHIFT_HORIZONS: tuple[int, ...] = (8, 16, 24)
MAX_SHIFT_STALENESS_HOURS = 8.0


class UnsupportedRoleError(ValueError):
    """Raised when staff role is unknown or unsupported."""


class InvalidStaffingPolicyError(ValueError):
    """Raised when caller-supplied staffing policy configuration is invalid."""


def encode_staff_feature_matrix(
    df: pd.DataFrame,
    raw_feature_names: list[str],
    encoded_feature_names: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Convert raw staff shift features into a deterministic numeric model matrix."""
    missing = [col for col in raw_feature_names if col not in df.columns]
    if missing:
        raise InvalidOperationalInputError(
            f"Staff feature dataframe missing required columns: {missing}"
        )

    skip_cats = {"department_code", "role", "shift"}
    matrix = df[[col for col in raw_feature_names if col not in skip_cats]].copy()

    dept_s = df["department_code"].astype(str).str.strip().str.upper()
    for code in SUPPORTED_DEPARTMENTS:
        matrix[f"dept_{code}"] = (dept_s == code).astype(int)

    role_s = df["role"].astype(str).str.strip().str.lower()
    for r in SUPPORTED_ROLES:
        matrix[f"role_{r}"] = (role_s == r).astype(int)

    shift_s = df["shift"].astype(str).str.strip().str.lower()
    for sh in SUPPORTED_SHIFTS:
        matrix[f"shift_{sh}"] = (shift_s == sh).astype(int)

    if encoded_feature_names is not None:
        missing_enc = [col for col in encoded_feature_names if col not in matrix.columns]
        if missing_enc:
            raise InvalidOperationalInputError(
                f"Encoded staff feature matrix missing columns: {missing_enc}"
            )
        matrix = matrix[encoded_feature_names]

    return matrix.astype(float), list(matrix.columns)


def postprocess_staff_counts(
    raw_preds: np.ndarray | float,
    max_roster: np.ndarray | int | None = None,
) -> np.ndarray | int:
    """Round predicted staff counts to non-negative integers capped at applicable roster."""
    arr = np.asarray(raw_preds, dtype=float)
    rounded = np.clip(np.rint(arr), 0.0, None)
    if max_roster is not None:
        cap = np.asarray(max_roster, dtype=float)
        if np.any(cap < 0):
            raise InvalidCapacityError("Roster size cannot be negative.")
        rounded = np.minimum(rounded, cap)
    res = rounded.astype(int)
    if np.ndim(raw_preds) == 0 and (max_roster is None or np.ndim(max_roster) == 0):
        return int(res.item())
    return res


def postprocess_workload_score(raw_preds: np.ndarray | float) -> np.ndarray | float:
    """Clip predicted workload index to [0.0, 100.0]."""
    arr = np.asarray(raw_preds, dtype=float)
    clipped = np.round(np.clip(arr, 0.0, 100.0), 2)
    if np.ndim(raw_preds) == 0:
        return float(clipped.item())
    return clipped


def postprocess_assignment_slots(raw_preds: np.ndarray | float) -> np.ndarray | int:
    """Round predicted assignment slots to non-negative integers."""
    arr = np.asarray(raw_preds, dtype=float)
    clipped = np.clip(np.rint(arr), 0.0, None).astype(int)
    if np.ndim(raw_preds) == 0:
        return int(clipped.item())
    return clipped


def load_staff_forecast_bundle(
    model_dir: Path | None = None,
    horizons: tuple[int, ...] | None = None,
) -> tuple[dict[str, Any], dict[tuple[str, int, str], XGBRegressor]]:
    """Load trusted local XGBoost staff models and metadata without retraining."""
    artifact_dir = Path(model_dir) if model_dir is not None else DEFAULT_STAFF_MODEL_DIR
    meta_path = artifact_dir / "model_metadata.json"
    if not meta_path.exists():
        raise MissingModelArtifactError(
            f"Staff forecast metadata not found at {meta_path}. Run train_staff_model.py first."
        )

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    target_horizons = horizons if horizons is not None else tuple(int(h) for h in metadata["forecast_horizons"])
    arch = metadata.get("selected_architecture", "pooled")
    models: dict[tuple[str, int, str], XGBRegressor] = {}

    for target_kind in ("available_staff", "absent_staff", "mean_workload_score", "assignment_slots"):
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


def _shift_category_for_start_hour(hour: int) -> str:
    if hour == 7:
        return "day"
    if hour == 15:
        return "evening"
    if hour == 23:
        return "night"
    raise InvalidOperationalInputError(f"Shift start hour must be 7, 15, or 23 UTC; got {hour}.")


def _latest_completed_shift_end(issue_ts: pd.Timestamp) -> pd.Timestamp:
    """Return the latest 8h UTC shift boundary (07:00, 15:00, or 23:00) <= issue_ts."""
    shifted_hour = (int(issue_ts.hour) - 7) % 24
    current_shift_start = issue_ts.floor("D") + pd.Timedelta(hours=int(issue_ts.hour) - (shifted_hour % 8))
    return current_shift_start


def _resolve_target_shift(
    issue_ts: pd.Timestamp,
    horizon_hours: int | None,
    target_shift: str | None,
) -> tuple[int, pd.Timestamp, pd.Timestamp, str]:
    """Align horizon_hours (8/16/24) or target_shift to exact upcoming 8h shift boundaries."""
    base_end = _latest_completed_shift_end(issue_ts)
    if horizon_hours is not None:
        h = int(horizon_hours)
        if h not in SUPPORTED_SHIFT_HORIZONS:
            raise UnsupportedHorizonError(
                f"Unsupported staff forecast horizon {h}h. Supported: {SUPPORTED_SHIFT_HORIZONS}."
            )
        step = h // 8
    elif target_shift is not None:
        sh = target_shift.strip().lower()
        if sh not in ALLOWED_STAFF_SHIFTS:
            raise InvalidOperationalInputError(f"Invalid target_shift '{target_shift}'.")
        step = None
        for cand_step in (1, 2, 3):
            cand_start = base_end + pd.Timedelta(hours=(cand_step - 1) * 8)
            if _shift_category_for_start_hour(int(cand_start.hour)) == sh:
                step = cand_step
                break
        assert step is not None
        h = step * 8
    else:
        raise UnsupportedHorizonError("Either forecast hours (8, 16, 24) or target_shift must be provided.")

    target_start = base_end + pd.Timedelta(hours=(step - 1) * 8)
    target_end = base_end + pd.Timedelta(hours=step * 8)
    target_cat = _shift_category_for_start_hour(int(target_start.hour))
    return h, target_start, target_end, target_cat


def _resolve_staffing_policy(
    staffing_policy: dict[str, Any] | None,
    department_code: str,
    role: str,
    target_shift_category: str,
) -> tuple[int | None, str]:
    if staffing_policy is None:
        return None, "policy_not_configured"
    if not isinstance(staffing_policy, dict):
        raise InvalidStaffingPolicyError("staffing_policy must be a dictionary when provided.")

    if "min_required_staff" in staffing_policy:
        val = staffing_policy["min_required_staff"]
    elif "by_role_shift" in staffing_policy:
        mapping = staffing_policy["by_role_shift"]
        key_tuple = (department_code, role, target_shift_category)
        key_str = f"{department_code}:{role}:{target_shift_category}"
        val = mapping.get(key_tuple, mapping.get(key_str))
        if val is None:
            raise InvalidStaffingPolicyError(
                f"Provided staffing_policy has no rule for {key_str}."
            )
    else:
        raise InvalidStaffingPolicyError(
            "staffing_policy must include 'min_required_staff' or 'by_role_shift'."
        )

    if isinstance(val, bool) or not isinstance(val, (int, np.integer)) or int(val) < 0:
        raise InvalidStaffingPolicyError("Policy required staff must be a non-negative integer.")
    return int(val), "configured_by_caller"


def predict_staff_demand(
    department: str,
    hours: int | None = 8,
    *,
    role: str = "nurse",
    target_shift: str | None = None,
    issue_timestamp: datetime | str | None = None,
    shift_history_df: pd.DataFrame | None = None,
    hourly_occupancy_df: pd.DataFrame | None = None,
    operational_state: dict[str, Any] | None = None,
    staffing_policy: dict[str, Any] | None = None,
    model_dir: Path | None = None,
    max_staleness_hours: float = MAX_SHIFT_STALENESS_HOURS,
) -> dict[str, Any]:
    """Predict next-shift workload, availability, absence, and assignment slots.

    When ``staffing_policy`` is ``None``, ``required_staff`` and
    ``predicted_staff_shortage`` are returned as ``None`` alongside
    ``staffing_policy_status='policy_not_configured'``.
    """
    if not isinstance(department, str) or not department.strip():
        raise InvalidDepartmentError("department must be a non-empty string.")
    dept = department.strip().upper()
    if dept not in ALLOWED_DEPARTMENT_CODES:
        raise InvalidDepartmentError(
            f"Unknown department '{department}'. Supported: {sorted(ALLOWED_DEPARTMENT_CODES)}."
        )

    if not isinstance(role, str) or not role.strip():
        raise UnsupportedRoleError("role must be a non-empty string.")
    role_norm = role.strip().lower()
    if role_norm not in ALLOWED_STAFF_ROLES:
        raise UnsupportedRoleError(
            f"Unknown role '{role}'. Supported: {sorted(ALLOWED_STAFF_ROLES)}."
        )

    if issue_timestamp is None or shift_history_df is None or hourly_occupancy_df is None:
        raise InvalidOperationalInputError(
            "predict_staff_demand requires caller-supplied 'issue_timestamp', "
            "'shift_history_df', and 'hourly_occupancy_df'."
        )

    issue_ts = pd.to_datetime(issue_timestamp, utc=True, errors="coerce")
    if pd.isna(issue_ts):
        raise InvalidOperationalInputError("issue_timestamp must be a valid UTC timestamp.")

    horizon_h, target_start, target_end, target_cat = _resolve_target_shift(
        issue_ts, hours, target_shift
    )

    metadata, models = load_staff_forecast_bundle(model_dir=model_dir)
    supported_horizons = tuple(int(h) for h in metadata["forecast_horizons"])
    if horizon_h not in supported_horizons:
        raise UnsupportedHorizonError(
            f"Unsupported horizon {horizon_h}h for loaded model bundle ({supported_horizons})."
        )

    # Filter caller data strictly <= latest completed shift end so future rows cannot leak
    completed_end = _latest_completed_shift_end(issue_ts)
    sh = shift_history_df.copy()
    if sh.empty or "department_code" not in sh.columns or "role" not in sh.columns:
        raise InsufficientHistoryError("shift_history_df is empty or missing department/role columns.")
    sh["department_code"] = sh["department_code"].astype(str).str.strip().str.upper()
    sh["role"] = sh["role"].astype(str).str.strip().str.lower()
    sh = sh[(sh["department_code"] == dept) & (sh["role"] == role_norm)].copy()
    if sh.empty:
        raise InsufficientHistoryError(
            f"No historical shift records provided for ({dept}, {role_norm})."
        )

    sh["end_ts_parsed"] = parse_utc_timestamps(sh["shift_end_utc"], "shift_history_df.shift_end_utc")
    sh = sh[sh["end_ts_parsed"] <= completed_end].drop(columns=["end_ts_parsed"])
    if sh.empty:
        raise InsufficientHistoryError(
            f"No completed shift records at or before {completed_end.isoformat()} for ({dept}, {role_norm})."
        )

    occ = hourly_occupancy_df.copy()
    occ["department_code"] = occ["department_code"].astype(str).str.strip().str.upper()
    occ = occ[occ["department_code"] == dept].copy()
    occ["ts_parsed"] = parse_utc_timestamps(occ["timestamp"], "hourly_occupancy_df.timestamp")
    occ = occ[occ["ts_parsed"] < completed_end].drop(columns=["ts_parsed"])

    shift_lags = tuple(int(x) for x in metadata["shift_lags"])
    shift_windows = tuple(int(x) for x in metadata["shift_rolling_windows"])
    try:
        features_df, _ = build_staff_shift_forecast_features(
            staff_shifts_df=sh,
            bed_occupancy_df=occ,
            patient_admissions_df=None,
            shift_lags=shift_lags,
            shift_rolling_windows=shift_windows,
        )
    except FeatureInsufficientHistoryError as exc:
        raise InsufficientHistoryError(str(exc)) from exc
    except ValueError as exc:
        raise InvalidOperationalInputError(str(exc)) from exc

    min_shifts = max(max(shift_lags) + 1, max(shift_windows))
    if len(features_df) < min_shifts:
        raise InsufficientHistoryError(
            f"({dept}, {role_norm}) requires at least {min_shifts} completed 8h shifts, got {len(features_df)}."
        )

    latest_row = features_df.iloc[[-1]].copy()
    latest_completed_end = pd.Timestamp(latest_row["issue_timestamp"].iloc[0])
    staleness_h = (completed_end - latest_completed_end).total_seconds() / 3600.0
    if staleness_h > max_staleness_hours:
        raise StaleOperationalInputError(
            f"Latest completed shift ({latest_completed_end.isoformat()}) is stale "
            f"({staleness_h:.1f}h before {completed_end.isoformat()})."
        )

    raw_feature_names = list(metadata["raw_feature_names"])
    encoded_feature_names = list(metadata["encoded_feature_names"])
    if latest_row[raw_feature_names].isna().any().any():
        raise InsufficientHistoryError("Computed staff feature vector contains missing lag values.")

    # Resolve target roster size if caller supplied operational_state
    roster_col = f"roster_{target_cat}_count"
    inferred_roster = int(latest_row[roster_col].iloc[0]) if roster_col in latest_row.columns else None
    caller_roster = None
    if operational_state is not None:
        if not isinstance(operational_state, dict):
            raise InvalidOperationalInputError("operational_state must be a dictionary.")
        if "scheduled_roster_count" in operational_state:
            val = operational_state["scheduled_roster_count"]
            if isinstance(val, bool) or not isinstance(val, (int, np.integer)) or int(val) < 0:
                raise InvalidCapacityError("scheduled_roster_count must be a non-negative integer.")
            caller_roster = int(val)
        elif "roster_by_shift" in operational_state:
            r_map = operational_state["roster_by_shift"]
            val = r_map.get(target_cat)
            if val is not None:
                if isinstance(val, bool) or not isinstance(val, (int, np.integer)) or int(val) < 0:
                    raise InvalidCapacityError("roster_by_shift values must be non-negative integers.")
                caller_roster = int(val)

    effective_roster = caller_roster if caller_roster is not None else inferred_roster

    x_infer, _ = encode_staff_feature_matrix(
        latest_row,
        raw_feature_names=raw_feature_names,
        encoded_feature_names=encoded_feature_names,
    )
    arch = metadata.get("selected_architecture", "pooled")
    scope = dept if arch == "department_specific" else "POOLED"

    raw_avail = float(models[("available_staff", horizon_h, scope)].predict(x_infer)[0])
    raw_absent = float(models[("absent_staff", horizon_h, scope)].predict(x_infer)[0])
    raw_workload = float(models[("mean_workload_score", horizon_h, scope)].predict(x_infer)[0])
    raw_slots = float(models[("assignment_slots", horizon_h, scope)].predict(x_infer)[0])

    pred_avail = int(postprocess_staff_counts(raw_avail, effective_roster))
    pred_absent = int(postprocess_staff_counts(raw_absent, effective_roster))
    pred_workload = float(postprocess_workload_score(raw_workload))
    pred_slots = int(postprocess_assignment_slots(raw_slots))

    required_staff, policy_status = _resolve_staffing_policy(
        staffing_policy, dept, role_norm, target_cat
    )
    shortage = (
        max(0, required_staff - pred_avail)
        if required_staff is not None
        else None
    )

    is_ongoing_shift = bool(target_start < issue_ts < target_end)
    target_shift_status = "ongoing_shift_estimate" if is_ongoing_shift else "future_shift_forecast"

    return {
        "department": dept,
        "department_code": dept,
        "role": role_norm,
        "forecast_hours": horizon_h,
        "forecast_issued_at": issue_ts.isoformat(),
        "historical_feature_cutoff": completed_end.isoformat(),
        "target_shift_start": target_start.isoformat(),
        "target_shift_end": target_end.isoformat(),
        "target_shift_category": target_cat,
        "is_ongoing_shift": is_ongoing_shift,
        "target_shift_status": target_shift_status,
        "scheduled_roster_count": effective_roster,
        "expected_available_staff": round(max(0.0, raw_avail), 4),
        "predicted_available_staff": pred_avail,
        "expected_absent_staff": round(max(0.0, raw_absent), 4),
        "predicted_absent_staff": pred_absent,
        "predicted_workload": pred_workload,
        "workload_unit": "workload_score_0_100",
        "predicted_assignment_slots": pred_slots,
        "assignment_slots_unit": "staff_patient_assignment_slots",
        "required_staff": required_staff,
        "predicted_staff_shortage": shortage,
        "staffing_policy_status": policy_status,
        "model_version": metadata["model_version"],
        "selected_architecture": arch,
        "data_source": "intelligence",
        "synthetic_only": True,
        "is_clinically_validated": False,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "assumptions": [
            "Model trained exclusively on 365-day synthetic hospital shift history (seed=42).",
            "Features use strictly prior completed shifts (shift_end_utc <= historical_feature_cutoff) and prior completed hours (< historical_feature_cutoff).",
            "When issued mid-shift, hours=8 estimates the ongoing 8h shift from pre-shift history (target_shift_status='ongoing_shift_estimate'); hours=16/24 forecast strictly future shifts.",
            "Forecasts observed staff attendance and workload; not clinical staffing standards.",
            "predicted_assignment_slots counts staff-patient assignment slots, not unique patients.",
            "Historical synthetic shifts exceeded max_weekly_hours=48; feasibility belongs to OR-Tools (STEP 10).",
        ],
    }
