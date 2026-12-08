"""Inference interface, stock depletion assessment, and replenishment logic for Member 2.

Loads locally trained XGBoost inventory consumption models from
``intelligence/trained_models/inventory_forecast/`` and computes cumulative
1, 3, and 7-day SKU consumption, deterministic stock projections, and
policy-driven replenishment estimates from caller-supplied operational inputs.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from intelligence.forecasting.admission_forecast import postprocess_cumulative_matrix
from intelligence.forecasting.bed_forecast import (
    DEPARTMENT_ID_BY_CODE,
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
    build_inventory_cumulative_features,
)
from intelligence.forecasting.preprocessing import (
    ALLOWED_DEPARTMENT_CODES,
    REPO_ROOT,
    parse_utc_timestamps,
)


DEFAULT_INVENTORY_MODEL_DIR = REPO_ROOT / "intelligence" / "trained_models" / "inventory_forecast"
SUPPORTED_INVENTORY_HORIZONS: tuple[int, ...] = (1, 3, 7)
MAX_INVENTORY_STALENESS_DAYS = 1.0

SKU_CATALOG: dict[str, dict[str, Any]] = {
    "SUP-GLV-001": {"id": 1, "name": "Nitrile Examination Gloves", "category": "ppe", "unit": "boxes"},
    "SUP-MSK-002": {"id": 2, "name": "N95 Respirator Masks", "category": "ppe", "unit": "boxes"},
    "SUP-SYR-003": {"id": 3, "name": "Sterile Syringes 10ml", "category": "consumables", "unit": "units"},
    "SUP-IVF-004": {"id": 4, "name": "IV Normal Saline 0.9% (500ml)", "category": "iv_fluids", "unit": "bags"},
    "SUP-SUT-005": {"id": 5, "name": "Absorbable Surgical Sutures", "category": "surgical", "unit": "packs"},
    "SUP-OXY-006": {"id": 6, "name": "Adult Oxygen Face Masks", "category": "respiratory", "unit": "units"},
    "SUP-SAN-007": {"id": 7, "name": "Alcohol Hand Sanitizer (500ml)", "category": "hygiene", "unit": "bottles"},
    "SUP-BCT-008": {"id": 8, "name": "Vacuum Blood Collection Tubes", "category": "diagnostics", "unit": "tubes"},
}
SUPPORTED_SKUS: tuple[str, ...] = tuple(sorted(SKU_CATALOG.keys()))
SUPPORTED_CATEGORIES: tuple[str, ...] = tuple(sorted({v["category"] for v in SKU_CATALOG.values()}))
SUPPORTED_UNITS: tuple[str, ...] = tuple(sorted({v["unit"] for v in SKU_CATALOG.values()}))


class InvalidSKUError(ValueError):
    """Raised when an unknown or invalid inventory SKU is provided."""


class InvalidInventoryUnitError(ValueError):
    """Raised when unit mismatches the SKU's canonical measurement unit."""


class InvalidInventoryPolicyError(ValueError):
    """Raised when caller-supplied replenishment policy configuration is invalid."""


def encode_inventory_feature_matrix(
    df: pd.DataFrame,
    raw_feature_names: list[str],
    encoded_feature_names: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Convert raw inventory features into a deterministic numeric matrix."""
    missing = [col for col in raw_feature_names if col not in df.columns]
    if missing:
        raise InvalidOperationalInputError(
            f"Inventory feature dataframe missing required columns: {missing}"
        )

    skip_cats = {"sku", "category", "unit", "department_code"}
    matrix = df[[col for col in raw_feature_names if col not in skip_cats]].copy()

    sku_s = df["sku"].astype(str).str.strip().str.upper()
    for sku in SUPPORTED_SKUS:
        matrix[f"sku_{sku}"] = (sku_s == sku).astype(int)

    cat_s = df["category"].astype(str).str.strip().str.lower()
    for cat in SUPPORTED_CATEGORIES:
        matrix[f"cat_{cat}"] = (cat_s == cat).astype(int)

    unit_s = df["unit"].astype(str).str.strip().str.lower()
    for unit in SUPPORTED_UNITS:
        matrix[f"unit_{unit}"] = (unit_s == unit).astype(int)

    dept_s = df["department_code"].astype(str).str.strip().str.upper()
    for code in SUPPORTED_DEPARTMENTS:
        matrix[f"dept_{code}"] = (dept_s == code).astype(int)

    if encoded_feature_names is not None:
        missing_enc = [col for col in encoded_feature_names if col not in matrix.columns]
        if missing_enc:
            raise InvalidOperationalInputError(
                f"Encoded inventory feature matrix missing columns: {missing_enc}"
            )
        matrix = matrix[encoded_feature_names]

    return matrix.astype(float), list(matrix.columns)


def load_inventory_forecast_bundle(
    model_dir: Path | None = None,
    horizons: tuple[int, ...] | None = None,
) -> tuple[dict[str, Any], dict[tuple[int, str], XGBRegressor]]:
    """Load locally trained XGBoost inventory consumption models without retraining."""
    artifact_dir = Path(model_dir) if model_dir is not None else DEFAULT_INVENTORY_MODEL_DIR
    meta_path = artifact_dir / "model_metadata.json"
    if not meta_path.exists():
        raise MissingModelArtifactError(
            f"Inventory forecast metadata not found at {meta_path}. Run train_inventory_model.py first."
        )

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    target_horizons = horizons if horizons is not None else tuple(int(h) for h in metadata["forecast_horizons"])
    arch = metadata.get("selected_architecture", "pooled")
    models: dict[tuple[int, str], XGBRegressor] = {}

    for h in target_horizons:
        entry = metadata["artifacts"][f"cum_consumed_{h}d"]
        if arch == "sku_specific" and "by_sku" in entry:
            for sku, fname in entry["by_sku"].items():
                m_path = artifact_dir / fname
                if not m_path.exists():
                    raise MissingModelArtifactError(f"Missing model artifact: {m_path}")
                model = XGBRegressor()
                model.load_model(m_path)
                models[(int(h), sku)] = model
        elif arch == "department_specific" and "by_department" in entry:
            for dept, fname in entry["by_department"].items():
                m_path = artifact_dir / fname
                if not m_path.exists():
                    raise MissingModelArtifactError(f"Missing model artifact: {m_path}")
                model = XGBRegressor()
                model.load_model(m_path)
                models[(int(h), dept)] = model
        else:
            m_path = artifact_dir / entry["filename"]
            if not m_path.exists():
                raise MissingModelArtifactError(f"Missing model artifact: {m_path}")
            model = XGBRegressor()
            model.load_model(m_path)
            models[(int(h), "POOLED")] = model

    return metadata, models


def _normalize_replenishments(
    confirmed_replenishments: list[dict[str, Any]] | None,
    issue_ts: pd.Timestamp,
    forecast_days: int,
) -> list[tuple[int, int]]:
    """Parse caller-confirmed future replenishments as (arrival_day_offset, quantity)."""
    if not confirmed_replenishments:
        return []
    if not isinstance(confirmed_replenishments, list):
        raise InvalidOperationalInputError("confirmed_replenishments must be a list of dicts.")

    parsed: list[tuple[int, int]] = []
    for item in confirmed_replenishments:
        if not isinstance(item, dict) or "quantity" not in item:
            raise InvalidOperationalInputError("Each replenishment entry must include 'quantity'.")
        qty = item["quantity"]
        if isinstance(qty, bool) or not isinstance(qty, (int, np.integer)) or int(qty) < 0:
            raise InvalidCapacityError("Replenishment quantity must be a non-negative integer.")

        if "arrival_day" in item:
            day_offset = int(item["arrival_day"])
        elif "arrival_date" in item:
            arr_ts = pd.to_datetime(item["arrival_date"], utc=True, errors="coerce")
            if pd.isna(arr_ts):
                raise InvalidOperationalInputError("Invalid replenishment arrival_date.")
            day_offset = int((arr_ts.floor("D") - issue_ts.floor("D")).days)
        else:
            raise InvalidOperationalInputError(
                "Replenishment entry must specify 'arrival_day' or 'arrival_date'."
            )

        if 1 <= day_offset <= forecast_days:
            parsed.append((day_offset, int(qty)))
    return sorted(parsed, key=lambda pair: pair[0])


def assess_inventory_stock(
    *,
    current_stock: int,
    predicted_consumption: int,
    forecast_days: int,
    reorder_threshold: int,
    issue_timestamp: datetime | str,
    predictions_by_horizon: dict[int, int] | None = None,
    confirmed_replenishments: list[dict[str, Any]] | None = None,
    inventory_policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministically assess stock depletion, reorder alerts, and replenishment quantity.

    Checks earlier intermediate horizons when ``predictions_by_horizon`` is supplied so
    future confirmed deliveries never conceal an earlier projected stockout.
    """
    if isinstance(current_stock, bool) or not isinstance(current_stock, (int, np.integer)) or int(current_stock) < 0:
        raise InvalidCapacityError("current_stock must be a non-negative integer.")
    if isinstance(reorder_threshold, bool) or not isinstance(reorder_threshold, (int, np.integer)) or int(reorder_threshold) < 0:
        raise InvalidCapacityError("reorder_threshold must be a non-negative integer.")
    if isinstance(predicted_consumption, bool) or not isinstance(predicted_consumption, (int, np.integer)) or int(predicted_consumption) < 0:
        raise InvalidOperationalInputError("predicted_consumption must be a non-negative integer.")

    curr = int(current_stock)
    cons = int(predicted_consumption)
    thresh = int(reorder_threshold)
    issue_ts = pd.to_datetime(issue_timestamp, utc=True)

    repl_events = _normalize_replenishments(confirmed_replenishments, issue_ts, forecast_days)

    # Check every checkpoint horizon <= forecast_days BEFORE endpoint so late deliveries don't mask early stockouts
    checkpoints = (
        sorted(h for h in predictions_by_horizon if h <= forecast_days)
        if predictions_by_horizon
        else [forecast_days]
    )
    if forecast_days not in checkpoints:
        checkpoints.append(forecast_days)

    earlier_stockout = False
    earliest_stockout_day: int | None = None
    max_uncovered_earlier = 0

    for cp_day in checkpoints:
        cp_cons = int(predictions_by_horizon[cp_day]) if predictions_by_horizon and cp_day in predictions_by_horizon else cons
        arrivals_by_cp = sum(qty for day_off, qty in repl_events if day_off <= cp_day)
        cp_balance = curr + arrivals_by_cp - cp_cons
        if cp_balance <= 0:
            if cp_day < forecast_days:
                earlier_stockout = True
            if earliest_stockout_day is None:
                earliest_stockout_day = cp_day
            max_uncovered_earlier = max(max_uncovered_earlier, max(0, -cp_balance))

    # No-replenishment baseline at endpoint
    no_repl_balance = curr - cons
    no_repl_available = max(0, no_repl_balance)
    no_repl_uncovered = max(0, -no_repl_balance)

    # Endpoint after confirmed replenishments inside window
    confirmed_in_window = sum(qty for _, qty in repl_events)
    projected_balance = curr + confirmed_in_window - cons
    projected_available = max(0, projected_balance)
    uncovered = max(0, -projected_balance)

    reorder_required = bool(curr <= thresh or projected_available <= thresh or earlier_stockout)
    projected_depletion = bool(projected_balance <= 0 or earlier_stockout)

    # Provisional replenishment calculation using explicit caller policy only
    recommended_qty: int | None = None
    policy_status = "policy_not_configured"
    if inventory_policy is not None:
        if not isinstance(inventory_policy, dict):
            raise InvalidInventoryPolicyError("inventory_policy must be a dictionary.")
        if "target_stock_level" not in inventory_policy:
            raise InvalidInventoryPolicyError(
                "inventory_policy must define 'target_stock_level' when provided."
            )
        target_level = inventory_policy["target_stock_level"]
        safety_stock = inventory_policy.get("safety_stock", 0)
        if isinstance(target_level, bool) or not isinstance(target_level, (int, np.integer)) or int(target_level) < 0:
            raise InvalidInventoryPolicyError("target_stock_level must be a non-negative integer.")
        if isinstance(safety_stock, bool) or not isinstance(safety_stock, (int, np.integer)) or int(safety_stock) < 0:
            raise InvalidInventoryPolicyError("safety_stock must be a non-negative integer.")

        desired_position = int(target_level) + int(safety_stock)
        raw_order = max(0, desired_position - projected_balance) if reorder_required else 0

        min_order = int(inventory_policy.get("min_order_qty", 0))
        order_mult = int(inventory_policy.get("order_multiple", 1))
        if raw_order > 0:
            raw_order = max(raw_order, min_order)
            if order_mult > 1:
                raw_order = int(np.ceil(raw_order / order_mult) * order_mult)
        recommended_qty = int(raw_order)
        policy_status = "configured_by_caller"

    return {
        "current_stock": curr,
        "confirmed_replenishments_in_window": int(confirmed_in_window),
        "no_replenishment_projected_balance": int(no_repl_balance),
        "no_replenishment_projected_available": int(no_repl_available),
        "no_replenishment_uncovered_consumption": int(no_repl_uncovered),
        "projected_stock_balance": int(projected_balance),
        "projected_available_stock": int(projected_available),
        "expected_uncovered_consumption": int(uncovered),
        "reorder_threshold": thresh,
        "reorder_required": reorder_required,
        "projected_stock_depletion": projected_depletion,
        "earlier_stockout_before_replenishment": earlier_stockout,
        "earliest_stockout_horizon_days": earliest_stockout_day,
        "pre_replenishment_max_uncovered": int(max_uncovered_earlier),
        "stockout_projection_type": "deterministic_endpoint_projection",
        "recommended_replenishment_quantity": recommended_qty,
        "inventory_policy_status": policy_status,
    }


def _prepare_inventory_inference_history(
    sku: str,
    department_code: str,
    consumption_history_df: pd.DataFrame,
    occupancy_history_df: pd.DataFrame,
    issue_date: pd.Timestamp,
    unit: str | None,
    reorder_threshold: int,
    required_lags: tuple[int, ...],
    required_windows: tuple[int, ...],
    max_staleness_days: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not isinstance(consumption_history_df, pd.DataFrame) or consumption_history_df.empty:
        raise InsufficientHistoryError("consumption_history_df must be a non-empty DataFrame.")
    if not isinstance(occupancy_history_df, pd.DataFrame) or occupancy_history_df.empty:
        raise InsufficientHistoryError("occupancy_history_df must be a non-empty DataFrame.")

    required_cons_cols = {
        "date",
        "sku",
        "department_code",
        "opening_stock",
        "quantity_consumed",
        "restocked_quantity",
        "closing_stock",
        "unit",
    }
    missing = sorted(required_cons_cols - set(consumption_history_df.columns))
    if missing:
        raise InvalidOperationalInputError(f"consumption_history_df missing columns: {missing}")

    cons = consumption_history_df.copy()
    cons["sku"] = cons["sku"].astype(str).str.strip().str.upper()
    cons["department_code"] = cons["department_code"].astype(str).str.strip().str.upper()
    cons = cons[(cons["sku"] == sku) & (cons["department_code"] == department_code)].copy()
    if cons.empty:
        raise InsufficientHistoryError(
            f"No consumption history provided for ({sku}, {department_code})."
        )

    expected_unit = SKU_CATALOG[sku]["unit"]
    hist_units = set(cons["unit"].astype(str).str.strip().str.lower())
    if hist_units != {expected_unit}:
        raise InvalidInventoryUnitError(
            f"Inconsistent units in history for {sku}: expected '{expected_unit}', found {sorted(hist_units)}."
        )
    if unit is not None and unit.strip().lower() != expected_unit:
        raise InvalidInventoryUnitError(
            f"Caller unit '{unit}' does not match canonical unit '{expected_unit}' for {sku}."
        )

    cons["date_parsed"] = parse_utc_timestamps(cons["date"], "consumption_history_df.date").dt.floor("D")
    cons = cons[cons["date_parsed"] <= issue_date].sort_values("date_parsed").reset_index(drop=True)

    min_days = max(max(required_lags) + 1, max(required_windows))
    if len(cons) < min_days:
        raise InsufficientHistoryError(
            f"({sku}, {department_code}) requires at least {min_days} consecutive days, got {len(cons)}."
        )

    latest_date = cons["date_parsed"].iloc[-1]
    if (issue_date - latest_date).total_seconds() / 86400.0 > max_staleness_days:
        raise StaleOperationalInputError(
            f"Latest consumption date ({latest_date.date()}) is stale relative to {issue_date.date()}."
        )

    if "inventory_item_id" not in cons.columns:
        cons["inventory_item_id"] = SKU_CATALOG[sku]["id"]
    if "department_id" not in cons.columns:
        cons["department_id"] = DEPARTMENT_ID_BY_CODE[department_code]
    if "reorder_triggered" not in cons.columns:
        cons["reorder_triggered"] = (cons["closing_stock"] <= reorder_threshold).astype(int)

    items_df = pd.DataFrame(
        [
            {
                "sku": sku,
                "category": SKU_CATALOG[sku]["category"],
                "reorder_threshold": int(reorder_threshold),
                "unit": expected_unit,
            }
        ]
    )

    occ = occupancy_history_df.copy()
    occ["department_code"] = occ["department_code"].astype(str).str.strip().str.upper()
    occ = occ[occ["department_code"] == department_code].copy()
    occ["ts_parsed"] = parse_utc_timestamps(occ["timestamp"], "occupancy_history_df.timestamp")
    occ = occ[occ["ts_parsed"] < (issue_date + pd.Timedelta(days=1))].drop(columns=["ts_parsed"])
    if occ.empty:
        raise InsufficientHistoryError(
            f"No occupancy history provided for department '{department_code}'."
        )

    return cons.drop(columns=["date_parsed"]), items_df, occ


def predict_inventory_demand(
    sku: str,
    department: str,
    days: int = 7,
    *,
    issue_timestamp: datetime | str | None = None,
    consumption_history_df: pd.DataFrame | None = None,
    occupancy_history_df: pd.DataFrame | None = None,
    current_stock: int | None = None,
    reorder_threshold: int | None = None,
    unit: str | None = None,
    confirmed_replenishments: list[dict[str, Any]] | None = None,
    inventory_policy: dict[str, Any] | None = None,
    model_dir: Path | None = None,
    max_staleness_days: float = MAX_INVENTORY_STALENESS_DAYS,
) -> dict[str, Any]:
    """Predict cumulative SKU consumption for a department and assess stock depletion."""
    if not isinstance(sku, str) or not sku.strip():
        raise InvalidSKUError("sku must be a non-empty string.")
    sku_norm = sku.strip().upper()
    if sku_norm not in SKU_CATALOG:
        raise InvalidSKUError(f"Unknown SKU '{sku}'. Supported: {list(SUPPORTED_SKUS)}.")

    if not isinstance(department, str) or not department.strip():
        raise InvalidDepartmentError("department must be a non-empty string.")
    dept = department.strip().upper()
    if dept not in ALLOWED_DEPARTMENT_CODES:
        raise InvalidDepartmentError(f"Unknown department '{department}'.")

    if isinstance(days, bool) or not isinstance(days, (int, np.integer)):
        raise UnsupportedHorizonError("days must be an integer.")
    horizon_d = int(days)

    if (
        issue_timestamp is None
        or consumption_history_df is None
        or occupancy_history_df is None
        or current_stock is None
        or reorder_threshold is None
    ):
        raise InvalidOperationalInputError(
            "predict_inventory_demand requires caller-supplied 'issue_timestamp', "
            "'consumption_history_df', 'occupancy_history_df', 'current_stock', and 'reorder_threshold'."
        )

    issue_ts = pd.to_datetime(issue_timestamp, utc=True, errors="coerce")
    if pd.isna(issue_ts):
        raise InvalidOperationalInputError("issue_timestamp must be a valid UTC timestamp.")
    issue_date = issue_ts.floor("D")

    metadata, models = load_inventory_forecast_bundle(model_dir=model_dir)
    supported_horizons = sorted(int(h) for h in metadata["forecast_horizons"])
    if horizon_d not in supported_horizons:
        raise UnsupportedHorizonError(
            f"Unsupported forecast horizon {horizon_d}d. Supported: {supported_horizons}."
        )

    daily_lags = tuple(int(x) for x in metadata["daily_lags"])
    daily_windows = tuple(int(x) for x in metadata["daily_rolling_windows"])
    cons_df, items_df, occ_df = _prepare_inventory_inference_history(
        sku=sku_norm,
        department_code=dept,
        consumption_history_df=consumption_history_df,
        occupancy_history_df=occupancy_history_df,
        issue_date=issue_date,
        unit=unit,
        reorder_threshold=int(reorder_threshold),
        required_lags=daily_lags,
        required_windows=daily_windows,
        max_staleness_days=max_staleness_days,
    )

    try:
        features_df, _ = build_inventory_cumulative_features(
            inv_consumption_df=cons_df,
            inv_items_df=items_df,
            bed_occupancy_df=occ_df,
            patient_admissions_df=None,
            daily_lags=daily_lags,
            daily_rolling_windows=daily_windows,
        )
    except FeatureInsufficientHistoryError as exc:
        raise InsufficientHistoryError(str(exc)) from exc
    except ValueError as exc:
        raise InvalidOperationalInputError(str(exc)) from exc

    latest_row = features_df.iloc[[-1]].copy()
    raw_feature_names = list(metadata["raw_feature_names"])
    encoded_feature_names = list(metadata["encoded_feature_names"])
    if latest_row[raw_feature_names].isna().any().any():
        raise InsufficientHistoryError("Computed inventory feature vector contains missing lag values.")

    x_infer, _ = encode_inventory_feature_matrix(
        latest_row,
        raw_feature_names=raw_feature_names,
        encoded_feature_names=encoded_feature_names,
    )

    arch = metadata.get("selected_architecture", "pooled")
    if arch == "sku_specific":
        scope = sku_norm
    elif arch == "department_specific":
        scope = dept
    else:
        scope = "POOLED"

    raw_by_h = {
        h: np.array([float(models[(h, scope)].predict(x_infer)[0])])
        for h in supported_horizons
    }
    exp_map, int_map = postprocess_cumulative_matrix(raw_by_h, supported_horizons)
    preds_by_horizon = {h: int(int_map[h][0]) for h in supported_horizons}
    exp_pred = float(exp_map[horizon_d][0])
    pred_cons = preds_by_horizon[horizon_d]

    assessment = assess_inventory_stock(
        current_stock=int(current_stock),
        predicted_consumption=pred_cons,
        forecast_days=horizon_d,
        reorder_threshold=int(reorder_threshold),
        issue_timestamp=issue_date,
        predictions_by_horizon=preds_by_horizon,
        confirmed_replenishments=confirmed_replenishments,
        inventory_policy=inventory_policy,
    )

    interval_end = issue_date + pd.Timedelta(days=horizon_d)
    canonical_unit = SKU_CATALOG[sku_norm]["unit"]

    return {
        "sku": sku_norm,
        "item_name": SKU_CATALOG[sku_norm]["name"],
        "category": SKU_CATALOG[sku_norm]["category"],
        "department": dept,
        "department_code": dept,
        "unit": canonical_unit,
        "forecast_days": horizon_d,
        "forecast_issued_at": issue_date.isoformat(),
        "forecast_interval_start": issue_date.isoformat(),
        "forecast_interval_end": interval_end.isoformat(),
        "expected_consumption": round(exp_pred, 4),
        "predicted_consumption": pred_cons,
        "predicted_consumption_by_horizon": preds_by_horizon,
        **assessment,
        "model_version": metadata["model_version"],
        "selected_architecture": arch,
        "data_source": "intelligence",
        "synthetic_only": True,
        "is_clinically_validated": False,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "assumptions": [
            "Model trained exclusively on 365-day synthetic consumption history (seed=42).",
            "Cumulative forecast spans (forecast_interval_start, forecast_interval_end] without capping at current_stock.",
            "Original SKU unit preserved; cross-unit aggregation is prohibited.",
            "Deterministic endpoint projection only; not a calibrated stockout probability.",
        ],
    }


def predict_hospital_inventory_demand(
    sku: str,
    days: int = 7,
    *,
    issue_timestamp: datetime | str,
    consumption_history_df: pd.DataFrame,
    occupancy_history_df: pd.DataFrame,
    current_hospital_stock: int,
    reorder_threshold: int,
    unit: str | None = None,
    confirmed_replenishments: list[dict[str, Any]] | None = None,
    inventory_policy: dict[str, Any] | None = None,
    model_dir: Path | None = None,
) -> dict[str, Any]:
    """Reconcile department consumption forecasts for one SKU against centralized hospital stock."""
    if not isinstance(sku, str) or sku.strip().upper() not in SKU_CATALOG:
        raise InvalidSKUError(f"Unknown SKU '{sku}'.")
    sku_norm = sku.strip().upper()

    by_dept: dict[str, dict[str, Any]] = {}
    for dept in SUPPORTED_DEPARTMENTS:
        by_dept[dept] = predict_inventory_demand(
            sku=sku_norm,
            department=dept,
            days=days,
            issue_timestamp=issue_timestamp,
            consumption_history_df=consumption_history_df,
            occupancy_history_df=occupancy_history_df,
            current_stock=current_hospital_stock,
            reorder_threshold=reorder_threshold,
            unit=unit,
            confirmed_replenishments=confirmed_replenishments,
            inventory_policy=inventory_policy,
            model_dir=model_dir,
        )

    total_cons = sum(item["predicted_consumption"] for item in by_dept.values())
    total_exp = round(sum(item["expected_consumption"] for item in by_dept.values()), 4)
    horizons = sorted(next(iter(by_dept.values()))["predicted_consumption_by_horizon"].keys())
    total_by_h = {
        h: sum(item["predicted_consumption_by_horizon"][h] for item in by_dept.values())
        for h in horizons
    }

    sample = next(iter(by_dept.values()))
    central_assessment = assess_inventory_stock(
        current_stock=current_hospital_stock,
        predicted_consumption=total_cons,
        forecast_days=int(days),
        reorder_threshold=reorder_threshold,
        issue_timestamp=sample["forecast_issued_at"],
        predictions_by_horizon=total_by_h,
        confirmed_replenishments=confirmed_replenishments,
        inventory_policy=inventory_policy,
    )

    return {
        "scope": "hospital_centralized_pool",
        "sku": sku_norm,
        "item_name": sample["item_name"],
        "category": sample["category"],
        "unit": sample["unit"],
        "forecast_days": int(days),
        "forecast_issued_at": sample["forecast_issued_at"],
        "forecast_interval_start": sample["forecast_interval_start"],
        "forecast_interval_end": sample["forecast_interval_end"],
        "total_expected_consumption": total_exp,
        "total_predicted_consumption": total_cons,
        "total_predicted_consumption_by_horizon": total_by_h,
        **central_assessment,
        "by_department": {
            dept: {
                "predicted_consumption": val["predicted_consumption"],
                "expected_consumption": val["expected_consumption"],
                "predicted_consumption_by_horizon": val["predicted_consumption_by_horizon"],
            }
            for dept, val in by_dept.items()
        },
        "model_version": sample["model_version"],
        "selected_architecture": sample["selected_architecture"],
        "data_source": "intelligence",
        "synthetic_only": True,
        "is_clinically_validated": False,
    }
