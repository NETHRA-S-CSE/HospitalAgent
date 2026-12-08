"""Leakage-free feature engineering and chronological pipeline for Member 2.

Builds time-aware training, validation, and test datasets for:
1. Bed occupancy and unmet-demand overflow forecasting (hourly)
2. Department admission and incoming-request forecasting (hourly)
3. Staff shift workload and provisional staffing-demand proxy forecasting (daily)
4. Inventory SKU consumption forecasting per department (daily)
5. Patient waiting-time estimation at arrival (observation-level)

All lag and rolling features are strictly causal (right-aligned up to
``issue_timestamp``) and computed independently per resource group.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from intelligence.forecasting.preprocessing import (
    DEFAULT_PROCESSED_DIR,
    DEFAULT_RAW_DIR,
    ChronologicalBoundaries,
    SplitConfig,
    compute_chronological_boundaries,
    load_raw_datasets,
    parse_utc_timestamps,
    split_by_leakage_safe_boundaries,
    validate_raw_datasets,
    verify_daily_time_grid,
    verify_hourly_time_grid,
)


PROVISIONAL_STAFF_TARGET_WORKLOAD = 75.0


class InsufficientHistoryError(ValueError):
    """Raised when historical observations are too short for requested lags/horizons."""


@dataclass(frozen=True)
class FeatureEngineeringConfig:
    """Configurable horizons, causal lags, rolling windows, and split ratios."""

    hourly_horizons: tuple[int, ...] = (1, 6, 12, 24)
    hourly_lags: tuple[int, ...] = (1, 3, 6, 12, 24, 48, 168)
    hourly_rolling_windows: tuple[int, ...] = (3, 6, 12, 24, 168)
    daily_lags: tuple[int, ...] = (1, 3, 7, 14)
    daily_rolling_windows: tuple[int, ...] = (3, 7, 14)
    split_config: SplitConfig = SplitConfig()

    def __post_init__(self) -> None:
        if any(h < 1 for h in self.hourly_horizons):
            raise ValueError("All forecast horizons must be >= 1 hour.")
        if any(lag < 1 for lag in self.hourly_lags + self.daily_lags):
            raise ValueError("All lag steps must be >= 1.")
        if any(w < 2 for w in self.hourly_rolling_windows + self.daily_rolling_windows):
            raise ValueError("All rolling window sizes must be >= 2.")


def _add_calendar_features(df: pd.DataFrame, ts_col: str, include_hour: bool) -> pd.DataFrame:
    out = df.copy()
    ts = pd.to_datetime(out[ts_col], utc=True)
    day_of_week = ts.dt.day_of_week
    out["day_of_week"] = day_of_week.astype(int)
    out["day_of_month"] = ts.dt.day.astype(int)
    out["month"] = ts.dt.month.astype(int)
    out["is_weekend"] = (day_of_week >= 5).astype(int)
    out["weekday_sin"] = np.round(np.sin(2.0 * np.pi * day_of_week / 7.0), 6)
    out["weekday_cos"] = np.round(np.cos(2.0 * np.pi * day_of_week / 7.0), 6)

    if include_hour:
        hour = ts.dt.hour
        out["hour_of_day"] = hour.astype(int)
        out["hour_sin"] = np.round(np.sin(2.0 * np.pi * hour / 24.0), 6)
        out["hour_cos"] = np.round(np.cos(2.0 * np.pi * hour / 24.0), 6)
    return out


def _add_grouped_lags_and_rolling(
    df: pd.DataFrame,
    group_cols: list[str],
    order_col: str,
    target_cols: tuple[str, ...],
    lags: tuple[int, ...],
    rolling_windows: tuple[int, ...],
    unit_suffix: str,
) -> tuple[pd.DataFrame, list[str]]:
    """Compute strictly causal per-group lags and right-aligned rolling statistics."""
    ordered = df.sort_values([*group_cols, order_col]).reset_index(drop=True)
    added_cols: list[str] = []
    grouped = ordered.groupby(group_cols, sort=False)

    for col in target_cols:
        for lag in lags:
            lag_col = f"{col}_lag_{lag}{unit_suffix}"
            ordered[lag_col] = grouped[col].shift(lag)
            added_cols.append(lag_col)

        for window in rolling_windows:
            mean_col = f"{col}_roll_mean_{window}{unit_suffix}"
            std_col = f"{col}_roll_std_{window}{unit_suffix}"
            ordered[mean_col] = grouped[col].transform(
                lambda s, w=window: s.rolling(window=w, min_periods=w).mean()
            )
            ordered[std_col] = grouped[col].transform(
                lambda s, w=window: s.rolling(window=w, min_periods=w).std(ddof=0)
            )
            added_cols.extend([mean_col, std_col])

    return ordered, added_cols


def _drop_incomplete_history_and_targets(
    df: pd.DataFrame,
    required_cols: list[str],
    dataset_name: str,
) -> tuple[pd.DataFrame, int]:
    before = len(df)
    cleaned = df.dropna(subset=required_cols).reset_index(drop=True)
    dropped = before - len(cleaned)
    if cleaned.empty:
        raise InsufficientHistoryError(
            f"Insufficient historical data for '{dataset_name}': all {before} rows lacked "
            "complete lag history or future target horizons."
        )
    return cleaned, int(dropped)


def build_bed_forecast_features(
    bed_occupancy_df: pd.DataFrame,
    config: FeatureEngineeringConfig | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Build causal hourly bed forecasting input features without requiring future targets.

    Shared by both offline dataset preparation and online inference in ``bed_forecast.py``.
    """
    cfg = config or FeatureEngineeringConfig()
    df = bed_occupancy_df.copy()
    df["issue_timestamp"] = parse_utc_timestamps(df["timestamp"], "bed_occupancy_history.timestamp")
    verify_hourly_time_grid(df, group_col="department_code", ts_col="issue_timestamp")

    df = df.sort_values(["department_code", "issue_timestamp"]).reset_index(drop=True)
    df["surge_active"] = df["surge_active"].astype(int)
    df = _add_calendar_features(df, "issue_timestamp", include_hour=True)

    lag_source_cols = ("occupied_beds", "admissions_count", "discharges_count", "unmet_bed_demand")
    df, lag_cols = _add_grouped_lags_and_rolling(
        df=df,
        group_cols=["department_code"],
        order_col="issue_timestamp",
        target_cols=lag_source_cols,
        lags=cfg.hourly_lags,
        rolling_windows=cfg.hourly_rolling_windows,
        unit_suffix="h",
    )

    base_features = [
        "department_id",
        "department_code",
        "hour_of_day",
        "day_of_week",
        "day_of_month",
        "month",
        "is_weekend",
        "hour_sin",
        "hour_cos",
        "weekday_sin",
        "weekday_cos",
        "total_capacity",
        "occupied_beds",
        "available_beds",
        "reserved_beds",
        "maintenance_beds",
        "occupancy_rate_pct",
        "admissions_count",
        "discharges_count",
        "unmet_bed_demand",
        "surge_active",
    ]
    feature_cols = base_features + lag_cols
    return df, feature_cols


def build_bed_forecast_dataset(
    bed_occupancy_df: pd.DataFrame,
    config: FeatureEngineeringConfig | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build hourly bed occupancy and unmet-demand forecasting features and targets.

    Targets ``target_occupied_beds_{h}h`` (stock) and ``target_unmet_bed_demand_{h}h``
    (hourly overflow arrival flow) are kept separate because ``unmet_bed_demand`` in
    the generator represents hourly rejected arrivals rather than a persistent queue.
    """
    cfg = config or FeatureEngineeringConfig()
    df, feature_cols = build_bed_forecast_features(bed_occupancy_df, config=cfg)
    lag_cols = [c for c in feature_cols if "_lag_" in c or "_roll_" in c]

    target_cols: list[str] = []
    target_ts_cols: list[str] = []
    grouped = df.groupby("department_code", sort=False)
    for horizon in cfg.hourly_horizons:
        ts_col = f"target_timestamp_{horizon}h"
        occ_target_col = f"target_occupied_beds_{horizon}h"
        unmet_target_col = f"target_unmet_bed_demand_{horizon}h"
        df[ts_col] = grouped["issue_timestamp"].shift(-horizon)
        df[occ_target_col] = grouped["occupied_beds"].shift(-horizon)
        df[unmet_target_col] = grouped["unmet_bed_demand"].shift(-horizon)
        target_ts_cols.append(ts_col)
        target_cols.extend([occ_target_col, unmet_target_col])

    ordered_cols = ["issue_timestamp", *target_ts_cols, *feature_cols, *target_cols]
    df = df[ordered_cols]

    cleaned, dropped_history = _drop_incomplete_history_and_targets(
        df, required_cols=[*lag_cols, *target_ts_cols, *target_cols], dataset_name="bed_forecast"
    )
    for col in target_cols:
        cleaned[col] = cleaned[col].astype(int)

    meta = {
        "feature_names": feature_cols,
        "target_names": target_cols,
        "target_timestamp_columns": target_ts_cols,
        "issue_timestamp_column": "issue_timestamp",
        "horizons_hours": list(cfg.hourly_horizons),
        "dropped_incomplete_history_or_tail": dropped_history,
        "target_semantics_note": (
            "occupied_beds is an instantaneous bed stock while unmet_bed_demand is hourly "
            "rejected arrival flow (not a persistent queue); separate targets are retained "
            "pending approved total_bed_demand definition in contracts/."
        ),
    }
    return cleaned, meta


def build_admission_forecast_features(
    bed_occupancy_df: pd.DataFrame,
    patient_admissions_df: pd.DataFrame | None = None,
    config: FeatureEngineeringConfig | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Build causal hourly admission and incoming-request input features.

    Accepts either raw ``patient_admissions_df`` (for offline training/validation) or a
    pre-aggregated hourly ``bed_occupancy_df`` containing ``emergency_arrivals_count``
    (for live caller-supplied inference). Never uses discharge timestamps or LoS.
    """
    cfg = config or FeatureEngineeringConfig()
    occ = bed_occupancy_df.copy()
    occ["issue_timestamp"] = parse_utc_timestamps(occ["timestamp"], "bed_occupancy_history.timestamp")
    verify_hourly_time_grid(occ, group_col="department_code", ts_col="issue_timestamp")

    if patient_admissions_df is not None:
        adm = patient_admissions_df.copy()
        adm["issue_timestamp"] = parse_utc_timestamps(
            adm["admission_timestamp"], "patient_admissions.admission_timestamp"
        )
        adm["is_emergency_int"] = adm["is_emergency"].astype(int)

        # Aggregate arrival-time indicators only (never discharge_timestamp or length_of_stay)
        hourly_arrivals = (
            adm.groupby(["department_code", "issue_timestamp"], as_index=False)
            .agg(
                incoming_requests_from_adm=("admission_id", "count"),
                emergency_arrivals_count=("is_emergency_int", "sum"),
            )
        )
        df = occ.merge(hourly_arrivals, on=["department_code", "issue_timestamp"], how="left")
        df["incoming_requests_from_adm"] = df["incoming_requests_from_adm"].fillna(0).astype(int)
        df["emergency_arrivals_count"] = df["emergency_arrivals_count"].fillna(0).astype(int)
        df["incoming_requests_count"] = df["admissions_count"] + df["unmet_bed_demand"]

        if not (df["incoming_requests_count"] == df["incoming_requests_from_adm"]).all():
            raise ValueError(
                "Inconsistency detected between patient_admissions counts and "
                "admissions_count + unmet_bed_demand in bed_occupancy_history."
            )
    else:
        if "emergency_arrivals_count" not in occ.columns:
            raise ValueError(
                "Either patient_admissions_df or 'emergency_arrivals_count' column must be provided."
            )
        df = occ
        df["emergency_arrivals_count"] = df["emergency_arrivals_count"].astype(int)
        df["incoming_requests_count"] = df["admissions_count"] + df["unmet_bed_demand"]

    df = df.sort_values(["department_code", "issue_timestamp"]).reset_index(drop=True)
    df["surge_active"] = df["surge_active"].astype(int)
    df = _add_calendar_features(df, "issue_timestamp", include_hour=True)

    lag_source_cols = (
        "admissions_count",
        "discharges_count",
        "incoming_requests_count",
        "emergency_arrivals_count",
        "unmet_bed_demand",
    )
    df, lag_cols = _add_grouped_lags_and_rolling(
        df=df,
        group_cols=["department_code"],
        order_col="issue_timestamp",
        target_cols=lag_source_cols,
        lags=cfg.hourly_lags,
        rolling_windows=cfg.hourly_rolling_windows,
        unit_suffix="h",
    )

    base_features = [
        "department_id",
        "department_code",
        "hour_of_day",
        "day_of_week",
        "day_of_month",
        "month",
        "is_weekend",
        "hour_sin",
        "hour_cos",
        "weekday_sin",
        "weekday_cos",
        "total_capacity",
        "occupied_beds",
        "available_beds",
        "occupancy_rate_pct",
        "admissions_count",
        "discharges_count",
        "unmet_bed_demand",
        "incoming_requests_count",
        "emergency_arrivals_count",
        "surge_active",
    ]
    feature_cols = base_features + lag_cols
    return df, feature_cols


def build_admission_forecast_dataset(
    bed_occupancy_df: pd.DataFrame,
    patient_admissions_df: pd.DataFrame,
    config: FeatureEngineeringConfig | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build hourly department admission and incoming-request forecasting dataset.

    Retains point-in-time targets ``target_admissions_count_{h}h`` and
    ``target_incoming_requests_{h}h`` alongside cumulative interval targets
    ``target_cum_admissions_{h}h`` and ``target_cum_incoming_requests_{h}h`` over
    ``(issue_timestamp, issue_timestamp + h hours]``, plus retrospective surge labels
    ``target_surge_during_{h}h`` (evaluation-only, excluded from ``feature_names``).
    """
    cfg = config or FeatureEngineeringConfig()
    df, feature_cols = build_admission_forecast_features(
        bed_occupancy_df=bed_occupancy_df,
        patient_admissions_df=patient_admissions_df,
        config=cfg,
    )
    lag_cols = [c for c in feature_cols if "_lag_" in c or "_roll_" in c]

    target_cols: list[str] = []
    eval_label_cols: list[str] = []
    target_ts_cols: list[str] = []
    grouped = df.groupby("department_code", sort=False)
    extra_cols: dict[str, Any] = {}

    for horizon in cfg.hourly_horizons:
        ts_col = f"target_timestamp_{horizon}h"
        adm_target = f"target_admissions_count_{horizon}h"
        req_target = f"target_incoming_requests_{horizon}h"
        cum_adm_target = f"target_cum_admissions_{horizon}h"
        cum_req_target = f"target_cum_incoming_requests_{horizon}h"
        surge_eval_col = f"target_surge_during_{horizon}h"

        extra_cols[ts_col] = grouped["issue_timestamp"].shift(-horizon)
        extra_cols[adm_target] = grouped["admissions_count"].shift(-horizon)
        extra_cols[req_target] = grouped["incoming_requests_count"].shift(-horizon)

        # Cumulative sum over (issue_timestamp, issue_timestamp + horizon hours]
        cum_adm = grouped["admissions_count"].shift(-1)
        cum_req = grouped["incoming_requests_count"].shift(-1)
        cum_surge = grouped["surge_active"].shift(-1)
        for step in range(2, horizon + 1):
            cum_adm = cum_adm + grouped["admissions_count"].shift(-step)
            cum_req = cum_req + grouped["incoming_requests_count"].shift(-step)
            cum_surge = np.maximum(cum_surge, grouped["surge_active"].shift(-step))

        extra_cols[cum_adm_target] = cum_adm
        extra_cols[cum_req_target] = cum_req
        extra_cols[surge_eval_col] = cum_surge

        target_ts_cols.append(ts_col)
        target_cols.extend([adm_target, req_target, cum_adm_target, cum_req_target])
        eval_label_cols.append(surge_eval_col)

    df = pd.concat([df, pd.DataFrame(extra_cols, index=df.index)], axis=1)
    df = df[["issue_timestamp", *target_ts_cols, *feature_cols, *target_cols, *eval_label_cols]]

    cleaned, dropped_history = _drop_incomplete_history_and_targets(
        df,
        required_cols=[*lag_cols, *target_ts_cols, *target_cols, *eval_label_cols],
        dataset_name="admission_forecast",
    )
    for col in (*target_cols, *eval_label_cols):
        cleaned[col] = cleaned[col].astype(int)

    meta = {
        "feature_names": feature_cols,
        "target_names": target_cols,
        "retrospective_eval_labels": eval_label_cols,
        "target_timestamp_columns": target_ts_cols,
        "issue_timestamp_column": "issue_timestamp",
        "horizons_hours": list(cfg.hourly_horizons),
        "dropped_incomplete_history_or_tail": dropped_history,
        "admission_semantics_note": (
            "admissions_count measures admitted patients only; unmet_bed_demand measures overflow; "
            "incoming_requests_count = admissions_count + unmet_bed_demand without double counting. "
            "Cumulative targets sum hours (issue_timestamp, issue_timestamp + h hours]; "
            "target_surge_during_{h}h is for retrospective evaluation only and is excluded from features."
        ),
    }
    return cleaned, meta


def build_staff_forecast_dataset(
    staff_shifts_df: pd.DataFrame,
    bed_occupancy_df: pd.DataFrame,
    config: FeatureEngineeringConfig | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build daily department-shift-role staffing demand forecasting dataset.

    Distinguishes observed active staff from a provisional workload-adjusted demand proxy
    (``ceil(active_staff_count * (mean_workload_score / 75.0))``) pending clinical standards.
    """
    cfg = config or FeatureEngineeringConfig()
    shifts = staff_shifts_df.copy()
    shifts["issue_date"] = parse_utc_timestamps(shifts["shift_date"], "staff_shift_history.shift_date")
    shifts["is_active"] = (~shifts["is_absent"].astype(bool)).astype(int)
    shifts["is_absent_int"] = shifts["is_absent"].astype(bool).astype(int)
    shifts["is_busy_int"] = (shifts["availability_status"] == "busy").astype(int)
    shifts["active_workload"] = np.where(shifts["is_active"] == 1, shifts["workload_score"], np.nan)

    daily_staff = (
        shifts.groupby(["department_id", "department_code", "shift", "role", "issue_date"], as_index=False)
        .agg(
            scheduled_staff_count=("staff_id", "count"),
            active_staff_count=("is_active", "sum"),
            absent_staff_count=("is_absent_int", "sum"),
            busy_staff_count=("is_busy_int", "sum"),
            mean_workload_score=("active_workload", "mean"),
            total_patients_assigned=("patients_assigned", "sum"),
        )
    )
    # If all scheduled staff in a tiny group were absent, active workload is legitimately 0.0
    daily_staff["mean_workload_score"] = daily_staff["mean_workload_score"].fillna(0.0).round(2)

    occ = bed_occupancy_df.copy()
    occ["issue_date"] = parse_utc_timestamps(occ["timestamp"], "bed_occupancy_history.timestamp").dt.floor("D")
    daily_occ = (
        occ.groupby(["department_code", "issue_date"], as_index=False)
        .agg(
            dept_mean_occupied_beds=("occupied_beds", "mean"),
            dept_mean_occupancy_pct=("occupancy_rate_pct", "mean"),
            dept_daily_admissions=("admissions_count", "sum"),
            dept_daily_unmet_demand=("unmet_bed_demand", "sum"),
        )
    )

    df = daily_staff.merge(daily_occ, on=["department_code", "issue_date"], how="left")
    verify_daily_time_grid(df, group_cols=("department_code", "shift", "role"), date_col="issue_date")

    df = df.sort_values(["department_code", "shift", "role", "issue_date"]).reset_index(drop=True)
    df = _add_calendar_features(df, "issue_date", include_hour=False)

    lag_source_cols = (
        "active_staff_count",
        "absent_staff_count",
        "mean_workload_score",
        "dept_daily_admissions",
    )
    df, lag_cols = _add_grouped_lags_and_rolling(
        df=df,
        group_cols=["department_code", "shift", "role"],
        order_col="issue_date",
        target_cols=lag_source_cols,
        lags=cfg.daily_lags,
        rolling_windows=cfg.daily_rolling_windows,
        unit_suffix="d",
    )

    grouped = df.groupby(["department_code", "shift", "role"], sort=False)
    df["target_date_1d"] = grouped["issue_date"].shift(-1)
    df["target_active_staff_count_1d"] = grouped["active_staff_count"].shift(-1)
    df["target_mean_workload_score_1d"] = grouped["mean_workload_score"].shift(-1)
    df["target_staff_demand_proxy_1d"] = np.ceil(
        df["target_active_staff_count_1d"]
        * (df["target_mean_workload_score_1d"] / PROVISIONAL_STAFF_TARGET_WORKLOAD)
    )

    base_features = [
        "department_id",
        "department_code",
        "shift",
        "role",
        "day_of_week",
        "day_of_month",
        "month",
        "is_weekend",
        "weekday_sin",
        "weekday_cos",
        "scheduled_staff_count",
        "active_staff_count",
        "absent_staff_count",
        "busy_staff_count",
        "mean_workload_score",
        "total_patients_assigned",
        "dept_mean_occupied_beds",
        "dept_mean_occupancy_pct",
        "dept_daily_admissions",
        "dept_daily_unmet_demand",
    ]
    target_cols = [
        "target_active_staff_count_1d",
        "target_mean_workload_score_1d",
        "target_staff_demand_proxy_1d",
    ]
    feature_cols = base_features + lag_cols
    df = df[["issue_date", "target_date_1d", *feature_cols, *target_cols]]

    cleaned, dropped_history = _drop_incomplete_history_and_targets(
        df, required_cols=[*lag_cols, "target_date_1d", *target_cols], dataset_name="staff_forecast"
    )
    cleaned["target_active_staff_count_1d"] = cleaned["target_active_staff_count_1d"].astype(int)
    cleaned["target_staff_demand_proxy_1d"] = cleaned["target_staff_demand_proxy_1d"].astype(int)

    meta = {
        "feature_names": feature_cols,
        "target_names": target_cols,
        "target_timestamp_columns": ["target_date_1d"],
        "issue_timestamp_column": "issue_date",
        "horizon_days": 1,
        "dropped_incomplete_history_or_tail": dropped_history,
        "staff_proxy_note": (
            "Dataset records observed staffing and workload rather than clinical ground-truth "
            "requirements. target_staff_demand_proxy_1d = ceil(active_staff_count * "
            f"(mean_workload_score / {PROVISIONAL_STAFF_TARGET_WORKLOAD})) is a provisional proxy."
        ),
    }
    return cleaned, meta


def build_inventory_forecast_dataset(
    inv_consumption_df: pd.DataFrame,
    inv_items_df: pd.DataFrame,
    bed_occupancy_df: pd.DataFrame,
    config: FeatureEngineeringConfig | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build daily SKU-by-department consumption forecasting dataset (units preserved).

    Excludes future ``restocked_quantity`` and future ``closing_stock`` from predictors.
    """
    cfg = config or FeatureEngineeringConfig()
    inv_hist = inv_consumption_df.copy()
    inv_hist["issue_date"] = parse_utc_timestamps(inv_hist["date"], "inventory_consumption_history.date")
    verify_daily_time_grid(inv_hist, group_cols=("sku", "department_code"), date_col="issue_date")

    items_meta = inv_items_df[["sku", "category", "reorder_threshold"]].drop_duplicates("sku")
    df = inv_hist.merge(items_meta, on="sku", how="left")

    occ = bed_occupancy_df.copy()
    occ["issue_date"] = parse_utc_timestamps(occ["timestamp"], "bed_occupancy_history.timestamp").dt.floor("D")
    daily_occ = (
        occ.groupby(["department_code", "issue_date"], as_index=False)
        .agg(
            dept_mean_occupied_beds=("occupied_beds", "mean"),
            dept_daily_admissions=("admissions_count", "sum"),
        )
    )
    df = df.merge(daily_occ, on=["department_code", "issue_date"], how="left")

    df = df.sort_values(["sku", "department_code", "issue_date"]).reset_index(drop=True)
    df["reorder_triggered"] = df["reorder_triggered"].astype(int)
    df = _add_calendar_features(df, "issue_date", include_hour=False)

    df, lag_cols = _add_grouped_lags_and_rolling(
        df=df,
        group_cols=["sku", "department_code"],
        order_col="issue_date",
        target_cols=("quantity_consumed",),
        lags=cfg.daily_lags,
        rolling_windows=cfg.daily_rolling_windows,
        unit_suffix="d",
    )

    grouped = df.groupby(["sku", "department_code"], sort=False)
    df["target_date_1d"] = grouped["issue_date"].shift(-1)
    df["target_quantity_consumed_1d"] = grouped["quantity_consumed"].shift(-1)

    base_features = [
        "inventory_item_id",
        "sku",
        "category",
        "unit",
        "department_id",
        "department_code",
        "day_of_week",
        "day_of_month",
        "month",
        "is_weekend",
        "weekday_sin",
        "weekday_cos",
        "opening_stock",
        "quantity_consumed",
        "restocked_quantity",
        "closing_stock",
        "reorder_threshold",
        "reorder_triggered",
        "dept_mean_occupied_beds",
        "dept_daily_admissions",
    ]
    target_cols = ["target_quantity_consumed_1d"]
    feature_cols = base_features + lag_cols
    df = df[["issue_date", "target_date_1d", *feature_cols, *target_cols]]

    cleaned, dropped_history = _drop_incomplete_history_and_targets(
        df,
        required_cols=[*lag_cols, "target_date_1d", "target_quantity_consumed_1d"],
        dataset_name="inventory_forecast",
    )
    cleaned["target_quantity_consumed_1d"] = cleaned["target_quantity_consumed_1d"].astype(int)

    meta = {
        "feature_names": feature_cols,
        "target_names": target_cols,
        "target_timestamp_columns": ["target_date_1d"],
        "issue_timestamp_column": "issue_date",
        "horizon_days": 1,
        "dropped_incomplete_history_or_tail": dropped_history,
        "inventory_units_note": "Original SKU unit column preserved; no cross-unit aggregation applied.",
    }
    return cleaned, meta


def build_waiting_time_dataset(
    waiting_df: pd.DataFrame,
    bed_occupancy_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build arrival-time waiting-time estimation dataset without post-intake leakage.

    Excludes IDs (``observation_id``, ``admission_id``, ``patient_id``), discharge timestamps,
    and length of stay. Uses strictly prior-hour (``t - 1h``) occupancy flow context.
    """
    wait = waiting_df.copy()
    wait["issue_timestamp"] = parse_utc_timestamps(wait["timestamp"], "waiting_time_observations.timestamp")
    wait = wait.sort_values(["issue_timestamp", "department_code", "observation_id"]).reset_index(drop=True)

    occ = bed_occupancy_df.copy()
    occ["issue_timestamp"] = parse_utc_timestamps(occ["timestamp"], "bed_occupancy_history.timestamp")
    occ = occ.sort_values(["department_code", "issue_timestamp"]).reset_index(drop=True)
    grouped_occ = occ.groupby("department_code", sort=False)
    occ["admissions_count_prev_1h"] = grouped_occ["admissions_count"].shift(1)
    occ["unmet_bed_demand_prev_1h"] = grouped_occ["unmet_bed_demand"].shift(1)

    context_df = occ[
        ["department_code", "issue_timestamp", "admissions_count_prev_1h", "unmet_bed_demand_prev_1h"]
    ]
    df = wait.merge(context_df, on=["department_code", "issue_timestamp"], how="left")
    df["surge_active"] = df["surge_active"].astype(int)
    df = _add_calendar_features(df, "issue_timestamp", include_hour=True)

    feature_cols = [
        "department_id",
        "department_code",
        "priority_level",
        "hour_of_day",
        "day_of_week",
        "day_of_month",
        "month",
        "is_weekend",
        "hour_sin",
        "hour_cos",
        "weekday_sin",
        "weekday_cos",
        "occupancy_rate_pct_at_arrival",
        "surge_active",
        "admissions_count_prev_1h",
        "unmet_bed_demand_prev_1h",
    ]
    target_cols = ["waiting_time_mins"]
    df = df[["issue_timestamp", *feature_cols, *target_cols]]

    cleaned, dropped_history = _drop_incomplete_history_and_targets(
        df,
        required_cols=["admissions_count_prev_1h", "unmet_bed_demand_prev_1h", "waiting_time_mins"],
        dataset_name="waiting_time",
    )

    meta = {
        "feature_names": feature_cols,
        "target_names": target_cols,
        "target_timestamp_columns": [],
        "issue_timestamp_column": "issue_timestamp",
        "dropped_first_hour_without_prev_context": dropped_history,
        "selection_bias_note": (
            "waiting_time_observations.csv excludes 'scheduled' admissions and includes unmet_bed_demand "
            "arrivals with a synthetic +45 min penalty; secondary to P0 bed forecasting."
        ),
    }
    return cleaned, meta


def verify_shift_time_grid(
    df: pd.DataFrame,
    group_cols: tuple[str, ...] = ("department_code", "role"),
    ts_col: str = "shift_start_utc",
) -> None:
    """Ensure every group shares a continuous, duplicate-free 8-hour UTC shift grid."""
    for key, grp in df.groupby(list(group_cols), sort=False):
        starts = grp[ts_col].sort_values()
        if starts.duplicated().any():
            raise ValueError(f"Duplicate shift timestamps detected for group={key}.")
        diffs = starts.diff().dropna()
        if not diffs.empty and not (diffs == pd.Timedelta(hours=8)).all():
            raise ValueError(
                f"Non-8-hour shift gap detected in '{ts_col}' for group={key}; "
                "row shifts would misalign lags."
            )


def aggregate_hourly_to_shift_context(
    bed_occupancy_df: pd.DataFrame,
    patient_admissions_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Aggregate hourly occupancy, admissions, discharges, and emergency arrivals into 8h shifts."""
    occ = bed_occupancy_df.copy()
    occ["ts"] = parse_utc_timestamps(occ["timestamp"], "bed_occupancy_history.timestamp")

    if patient_admissions_df is not None:
        adm = patient_admissions_df.copy()
        adm["ts"] = parse_utc_timestamps(
            adm["admission_timestamp"], "patient_admissions.admission_timestamp"
        )
        adm["emg_int"] = adm["is_emergency"].astype(int)
        hourly_emg = (
            adm.groupby(["department_code", "ts"], as_index=False)["emg_int"]
            .sum()
            .rename(columns={"emg_int": "emergency_arrivals_count"})
        )
        occ = occ.drop(columns=["emergency_arrivals_count"], errors="ignore")
        occ = occ.merge(hourly_emg, on=["department_code", "ts"], how="left")
        occ["emergency_arrivals_count"] = occ["emergency_arrivals_count"].fillna(0).astype(int)
    elif "emergency_arrivals_count" not in occ.columns:
        raise ValueError(
            "Either patient_admissions_df or 'emergency_arrivals_count' column must be provided."
        )

    # Map each UTC hour to its 8h shift start: day=07:00, evening=15:00, night=23:00
    shifted_hour = (occ["ts"].dt.hour - 7) % 24
    bucket_offset_hours = (shifted_hour // 8) * 8
    occ["shift_start_utc"] = (
        occ["ts"].dt.floor("D")
        + pd.to_timedelta(occ["ts"].dt.hour - (shifted_hour % 8), unit="h")
    )
    occ["shift_end_utc"] = occ["shift_start_utc"] + pd.Timedelta(hours=8)

    agg_df = (
        occ.groupby(["department_code", "shift_start_utc", "shift_end_utc"], as_index=False)
        .agg(
            hours_in_bucket=("ts", "count"),
            dept_mean_occupied_beds=("occupied_beds", "mean"),
            dept_mean_occupancy_pct=("occupancy_rate_pct", "mean"),
            dept_admissions_count=("admissions_count", "sum"),
            dept_discharges_count=("discharges_count", "sum"),
            dept_unmet_demand=("unmet_bed_demand", "sum"),
            dept_emergency_arrivals=("emergency_arrivals_count", "sum"),
            dept_surge_active=("surge_active", "max"),
        )
    )
    # Keep only complete 8-hour buckets so partial boundary shifts never distort sums
    agg_df = agg_df[agg_df["hours_in_bucket"] == 8].drop(columns=["hours_in_bucket"]).reset_index(drop=True)
    agg_df["dept_surge_active"] = agg_df["dept_surge_active"].astype(int)
    return agg_df


def build_staff_shift_forecast_features(
    staff_shifts_df: pd.DataFrame,
    bed_occupancy_df: pd.DataFrame,
    patient_admissions_df: pd.DataFrame | None = None,
    *,
    shift_lags: tuple[int, ...] = (1, 3, 6, 21),
    shift_rolling_windows: tuple[int, ...] = (3, 6, 21),
) -> tuple[pd.DataFrame, list[str]]:
    """Build causal 8-hour shift-level staff workload and availability features.

    Aggregates observed attendance, workload_score, and assignment slots per
    ``(department_code, role, shift_start_utc)`` onto a continuous 8-hour grid.
    ``issue_timestamp`` equals ``shift_end_utc`` of the completed shift.
    """
    shifts = staff_shifts_df.copy()
    shifts["shift_start_utc"] = parse_utc_timestamps(
        shifts["shift_start_utc"], "staff_shift_history.shift_start_utc"
    )
    shifts["shift_end_utc"] = parse_utc_timestamps(
        shifts["shift_end_utc"], "staff_shift_history.shift_end_utc"
    )
    shifts["is_active"] = (~shifts["is_absent"].astype(bool)).astype(int)
    shifts["is_absent_int"] = shifts["is_absent"].astype(bool).astype(int)
    shifts["is_busy_int"] = (shifts["availability_status"] == "busy").astype(int)
    shifts["active_workload"] = np.where(shifts["is_active"] == 1, shifts["workload_score"], np.nan)

    grouped_shifts = (
        shifts.groupby(
            ["department_id", "department_code", "role", "shift", "shift_start_utc", "shift_end_utc"],
            as_index=False,
        )
        .agg(
            scheduled_staff_count=("staff_id", "count"),
            active_staff_count=("is_active", "sum"),
            absent_staff_count=("is_absent_int", "sum"),
            busy_staff_count=("is_busy_int", "sum"),
            mean_workload_score=("active_workload", "mean"),
            assignment_slots=("patients_assigned", "sum"),
        )
    )
    grouped_shifts["mean_workload_score"] = grouped_shifts["mean_workload_score"].fillna(0.0).round(2)

    occ_shift = aggregate_hourly_to_shift_context(bed_occupancy_df, patient_admissions_df)
    valid_starts = sorted(occ_shift["shift_start_utc"].unique())
    if not valid_starts:
        raise InsufficientHistoryError("No complete 8-hour occupancy shift buckets found.")

    # Complete continuous 8-hour shift grid across all (department_code, role) pairs
    dept_role_df = (
        grouped_shifts[["department_id", "department_code", "role"]]
        .drop_duplicates()
        .sort_values(["department_code", "role"])
        .reset_index(drop=True)
    )
    grid_starts = pd.date_range(
        start=min(valid_starts),
        end=max(valid_starts),
        freq="8h",
        tz="UTC",
    )
    hour_to_shift = {7: "day", 15: "evening", 23: "night"}
    grid_rows = []
    for dr in dept_role_df.itertuples(index=False):
        for s_start in grid_starts:
            grid_rows.append(
                {
                    "department_id": int(dr.department_id),
                    "department_code": dr.department_code,
                    "role": dr.role,
                    "shift_start_utc": s_start,
                    "shift_end_utc": s_start + pd.Timedelta(hours=8),
                    "shift": hour_to_shift[int(s_start.hour)],
                }
            )
    grid_df = pd.DataFrame(grid_rows)

    merged = grid_df.merge(
        grouped_shifts[
            [
                "department_code",
                "role",
                "shift_start_utc",
                "scheduled_staff_count",
                "active_staff_count",
                "absent_staff_count",
                "busy_staff_count",
                "mean_workload_score",
                "assignment_slots",
            ]
        ],
        on=["department_code", "role", "shift_start_utc"],
        how="left",
    )
    for col in (
        "scheduled_staff_count",
        "active_staff_count",
        "absent_staff_count",
        "busy_staff_count",
        "assignment_slots",
    ):
        merged[col] = merged[col].fillna(0).astype(int)
    merged["mean_workload_score"] = merged["mean_workload_score"].fillna(0.0)

    df = merged.merge(occ_shift, on=["department_code", "shift_start_utc", "shift_end_utc"], how="inner")
    verify_shift_time_grid(df, group_cols=("department_code", "role"), ts_col="shift_start_utc")

    # Static roster size per (department_code, role, shift) known at issuance
    roster_pivot = (
        df.groupby(["department_code", "role", "shift"], as_index=False)["scheduled_staff_count"]
        .max()
        .pivot(index=["department_code", "role"], columns="shift", values="scheduled_staff_count")
        .fillna(0)
        .astype(int)
        .reset_index()
        .rename(
            columns={
                "day": "roster_day_count",
                "evening": "roster_evening_count",
                "night": "roster_night_count",
            }
        )
    )
    for col in ("roster_day_count", "roster_evening_count", "roster_night_count"):
        if col not in roster_pivot.columns:
            roster_pivot[col] = 0
    df = df.merge(roster_pivot, on=["department_code", "role"], how="left")

    df["issue_timestamp"] = df["shift_end_utc"]
    df = df.sort_values(["department_code", "role", "issue_timestamp"]).reset_index(drop=True)
    df = _add_calendar_features(df, "issue_timestamp", include_hour=True)

    lag_source_cols = (
        "active_staff_count",
        "absent_staff_count",
        "mean_workload_score",
        "assignment_slots",
        "dept_mean_occupied_beds",
        "dept_admissions_count",
    )
    df, lag_cols = _add_grouped_lags_and_rolling(
        df=df,
        group_cols=["department_code", "role"],
        order_col="issue_timestamp",
        target_cols=lag_source_cols,
        lags=shift_lags,
        rolling_windows=shift_rolling_windows,
        unit_suffix="s",
    )

    base_features = [
        "department_id",
        "department_code",
        "role",
        "shift",
        "hour_of_day",
        "day_of_week",
        "day_of_month",
        "month",
        "is_weekend",
        "hour_sin",
        "hour_cos",
        "weekday_sin",
        "weekday_cos",
        "roster_day_count",
        "roster_evening_count",
        "roster_night_count",
        "scheduled_staff_count",
        "active_staff_count",
        "absent_staff_count",
        "busy_staff_count",
        "mean_workload_score",
        "assignment_slots",
        "dept_mean_occupied_beds",
        "dept_mean_occupancy_pct",
        "dept_admissions_count",
        "dept_discharges_count",
        "dept_unmet_demand",
        "dept_emergency_arrivals",
        "dept_surge_active",
    ]
    feature_cols = base_features + lag_cols
    return df, feature_cols


def build_staff_shift_forecast_dataset(
    staff_shifts_df: pd.DataFrame,
    bed_occupancy_df: pd.DataFrame,
    patient_admissions_df: pd.DataFrame,
    *,
    shift_horizons: tuple[int, ...] = (1, 2, 3),
    shift_lags: tuple[int, ...] = (1, 3, 6, 21),
    shift_rolling_windows: tuple[int, ...] = (3, 6, 21),
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build 8-hour shift-level staff workload and availability forecasting dataset."""
    df, feature_cols = build_staff_shift_forecast_features(
        staff_shifts_df=staff_shifts_df,
        bed_occupancy_df=bed_occupancy_df,
        patient_admissions_df=patient_admissions_df,
        shift_lags=shift_lags,
        shift_rolling_windows=shift_rolling_windows,
    )
    lag_cols = [c for c in feature_cols if "_lag_" in c or "_roll_" in c]

    grouped = df.groupby(["department_code", "role"], sort=False)
    extra_cols: dict[str, Any] = {}
    target_cols: list[str] = []
    target_ts_cols: list[str] = []
    eval_label_cols: list[str] = []

    for step in shift_horizons:
        h_hours = step * 8
        ts_start_col = f"target_shift_start_{h_hours}h"
        ts_end_col = f"target_shift_end_{h_hours}h"
        shift_cat_col = f"target_shift_category_{h_hours}h"
        sched_col = f"target_scheduled_staff_{h_hours}h"
        avail_col = f"target_available_staff_{h_hours}h"
        abs_col = f"target_absent_staff_{h_hours}h"
        work_col = f"target_mean_workload_score_{h_hours}h"
        slots_col = f"target_assignment_slots_{h_hours}h"
        surge_col = f"target_surge_during_{h_hours}h"

        extra_cols[ts_start_col] = grouped["shift_start_utc"].shift(-step)
        extra_cols[ts_end_col] = grouped["shift_end_utc"].shift(-step)
        extra_cols[shift_cat_col] = grouped["shift"].shift(-step)
        extra_cols[sched_col] = grouped["scheduled_staff_count"].shift(-step)
        extra_cols[avail_col] = grouped["active_staff_count"].shift(-step)
        extra_cols[abs_col] = grouped["absent_staff_count"].shift(-step)
        extra_cols[work_col] = grouped["mean_workload_score"].shift(-step)
        extra_cols[slots_col] = grouped["assignment_slots"].shift(-step)
        extra_cols[surge_col] = grouped["dept_surge_active"].shift(-step)

        target_ts_cols.append(ts_end_col)
        target_cols.extend([avail_col, abs_col, work_col, slots_col])
        eval_label_cols.extend([ts_start_col, shift_cat_col, sched_col, surge_col])

    df = pd.concat([df, pd.DataFrame(extra_cols, index=df.index)], axis=1)
    ordered_cols = ["issue_timestamp", *target_ts_cols, *eval_label_cols, *feature_cols, *target_cols]
    df = df[ordered_cols]

    cleaned, dropped_history = _drop_incomplete_history_and_targets(
        df,
        required_cols=[*lag_cols, *target_ts_cols, *target_cols],
        dataset_name="staff_shift_forecast",
    )
    for col in target_cols:
        if "workload_score" not in col:
            cleaned[col] = cleaned[col].astype(int)
    for col in eval_label_cols:
        if "scheduled_staff" in col or "surge_during" in col:
            cleaned[col] = cleaned[col].astype(int)

    meta = {
        "feature_names": feature_cols,
        "target_names": target_cols,
        "target_timestamp_columns": target_ts_cols,
        "retrospective_eval_and_roster_columns": eval_label_cols,
        "issue_timestamp_column": "issue_timestamp",
        "shift_horizons": list(shift_horizons),
        "horizons_hours": [s * 8 for s in shift_horizons],
        "shift_lags": list(shift_lags),
        "shift_rolling_windows": list(shift_rolling_windows),
        "dropped_incomplete_history_or_tail": dropped_history,
        "staff_semantics_note": (
            "Forecasts observed active_staff_count, absent_staff_count, mean_workload_score (0-100), "
            "and assignment_slots (sum of patients_assigned, not unique patients). Does not invent "
            "clinical staffing ratios or required staff counts."
        ),
    }
    return cleaned, meta


def prepare_staff_shift_datasets(
    raw_dir: Path | None = None,
    processed_dir: Path | None = None,
    split_config: SplitConfig | None = None,
    *,
    shift_horizons: tuple[int, ...] = (1, 2, 3),
    shift_lags: tuple[int, ...] = (1, 3, 6, 21),
    shift_rolling_windows: tuple[int, ...] = (3, 6, 21),
) -> dict[str, Any]:
    """Generate and save leakage-safe 8-hour shift splits under datasets/processed/."""
    out_dir = Path(processed_dir) if processed_dir is not None else DEFAULT_PROCESSED_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = load_raw_datasets(raw_dir=raw_dir)
    validate_raw_datasets(raw)

    hourly_bounds = compute_chronological_boundaries(
        raw["bed_occupancy_history"]["timestamp"],
        split_config=split_config or SplitConfig(),
    )
    full_df, meta = build_staff_shift_forecast_dataset(
        staff_shifts_df=raw["staff_shift_history"],
        bed_occupancy_df=raw["bed_occupancy_history"],
        patient_admissions_df=raw["patient_admissions"],
        shift_horizons=shift_horizons,
        shift_lags=shift_lags,
        shift_rolling_windows=shift_rolling_windows,
    )
    train_df, val_df, test_df, split_stats = split_by_leakage_safe_boundaries(
        full_df,
        issue_col="issue_timestamp",
        target_ts_cols=tuple(meta["target_timestamp_columns"]),
        boundaries=hourly_bounds,
    )
    saved = _save_splits("staff_shift_forecast", train_df, val_df, test_df, out_dir)
    result_meta = {
        **meta,
        "schema_status": "provisional_internal_ml_schema",
        "split_boundaries": hourly_bounds.to_dict(),
        "split_stats": split_stats,
        "splits": saved,
        "dtypes": {col: str(dtype) for col, dtype in full_df.dtypes.items()},
    }
    (out_dir / "staff_shift_preprocessing_metadata.json").write_text(
        json.dumps(result_meta, indent=2), encoding="utf-8"
    )
    return result_meta


def build_inventory_cumulative_features(
    inv_consumption_df: pd.DataFrame,
    inv_items_df: pd.DataFrame,
    bed_occupancy_df: pd.DataFrame,
    patient_admissions_df: pd.DataFrame | None = None,
    *,
    daily_lags: tuple[int, ...] = (1, 2, 3, 7, 14, 28),
    daily_rolling_windows: tuple[int, ...] = (3, 7, 14, 28),
) -> tuple[pd.DataFrame, list[str]]:
    """Build causal daily SKU-by-department inventory consumption features.

    Shared by offline training/evaluation and online inference. Excludes future
    restocks, future closing stock, and future surge labels from features.
    """
    inv_hist = inv_consumption_df.copy()
    inv_hist["issue_date"] = parse_utc_timestamps(inv_hist["date"], "inventory_consumption_history.date").dt.floor("D")
    verify_daily_time_grid(inv_hist, group_cols=("sku", "department_code"), date_col="issue_date")

    items_meta = inv_items_df[["sku", "category", "reorder_threshold"]].drop_duplicates("sku")
    inv_hist = inv_hist.drop(columns=["category", "reorder_threshold"], errors="ignore")
    df = inv_hist.merge(items_meta, on="sku", how="left")
    if df["category"].isna().any() or df["reorder_threshold"].isna().any():
        raise ValueError("Missing inventory_items metadata for one or more SKUs in consumption history.")

    occ = bed_occupancy_df.copy()
    occ["issue_date"] = parse_utc_timestamps(occ["timestamp"], "bed_occupancy_history.timestamp").dt.floor("D")

    if patient_admissions_df is not None:
        adm = patient_admissions_df.copy()
        adm["ts"] = parse_utc_timestamps(
            adm["admission_timestamp"], "patient_admissions.admission_timestamp"
        )
        adm["emg_int"] = adm["is_emergency"].astype(int)
        hourly_emg = (
            adm.groupby(["department_code", "ts"], as_index=False)["emg_int"]
            .sum()
            .rename(columns={"emg_int": "emergency_arrivals_count"})
        )
        occ["ts"] = parse_utc_timestamps(occ["timestamp"], "bed_occupancy_history.timestamp")
        occ = occ.drop(columns=["emergency_arrivals_count"], errors="ignore")
        occ = occ.merge(hourly_emg, on=["department_code", "ts"], how="left")
        occ["emergency_arrivals_count"] = occ["emergency_arrivals_count"].fillna(0).astype(int)
    elif "emergency_arrivals_count" not in occ.columns:
        raise ValueError(
            "Either patient_admissions_df or 'emergency_arrivals_count' column must be provided."
        )

    daily_occ = (
        occ.groupby(["department_code", "issue_date"], as_index=False)
        .agg(
            dept_mean_occupied_beds=("occupied_beds", "mean"),
            dept_daily_admissions=("admissions_count", "sum"),
            dept_daily_emergency_arrivals=("emergency_arrivals_count", "sum"),
            dept_daily_surge_active=("surge_active", "max"),
        )
    )
    daily_occ["dept_daily_surge_active"] = daily_occ["dept_daily_surge_active"].astype(int)
    df = df.merge(daily_occ, on=["department_code", "issue_date"], how="left")
    if df["dept_mean_occupied_beds"].isna().any():
        raise ValueError("Missing daily bed occupancy context for one or more inventory dates.")

    df = df.sort_values(["sku", "department_code", "issue_date"]).reset_index(drop=True)
    df["reorder_triggered"] = df["reorder_triggered"].astype(int)
    df = _add_calendar_features(df, "issue_date", include_hour=False)

    df, lag_cols = _add_grouped_lags_and_rolling(
        df=df,
        group_cols=["sku", "department_code"],
        order_col="issue_date",
        target_cols=("quantity_consumed",),
        lags=daily_lags,
        rolling_windows=daily_rolling_windows,
        unit_suffix="d",
    )

    base_features = [
        "inventory_item_id",
        "sku",
        "category",
        "unit",
        "department_id",
        "department_code",
        "day_of_week",
        "day_of_month",
        "month",
        "is_weekend",
        "weekday_sin",
        "weekday_cos",
        "opening_stock",
        "quantity_consumed",
        "restocked_quantity",
        "closing_stock",
        "reorder_threshold",
        "reorder_triggered",
        "dept_mean_occupied_beds",
        "dept_daily_admissions",
        "dept_daily_emergency_arrivals",
        "dept_daily_surge_active",
    ]
    feature_cols = base_features + lag_cols
    return df, feature_cols


def build_inventory_cumulative_dataset(
    inv_consumption_df: pd.DataFrame,
    inv_items_df: pd.DataFrame,
    bed_occupancy_df: pd.DataFrame,
    patient_admissions_df: pd.DataFrame,
    *,
    horizons_days: tuple[int, ...] = (1, 3, 7),
    daily_lags: tuple[int, ...] = (1, 2, 3, 7, 14, 28),
    daily_rolling_windows: tuple[int, ...] = (3, 7, 14, 28),
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build daily SKU-by-department cumulative consumption dataset over (D, D + h days]."""
    df, feature_cols = build_inventory_cumulative_features(
        inv_consumption_df=inv_consumption_df,
        inv_items_df=inv_items_df,
        bed_occupancy_df=bed_occupancy_df,
        patient_admissions_df=patient_admissions_df,
        daily_lags=daily_lags,
        daily_rolling_windows=daily_rolling_windows,
    )
    lag_cols = [c for c in feature_cols if "_lag_" in c or "_roll_" in c]

    grouped = df.groupby(["sku", "department_code"], sort=False)
    extra_cols: dict[str, Any] = {}
    target_cols: list[str] = []
    target_ts_cols: list[str] = []
    eval_label_cols: list[str] = []

    for h in horizons_days:
        ts_col = f"target_date_{h}d"
        cum_col = f"target_cum_consumed_{h}d"
        surge_col = f"target_surge_during_{h}d"
        extra_cols[ts_col] = grouped["issue_date"].shift(-h)

        cum_cons = grouped["quantity_consumed"].shift(-1)
        cum_surge = grouped["dept_daily_surge_active"].shift(-1)
        for step in range(2, h + 1):
            cum_cons = cum_cons + grouped["quantity_consumed"].shift(-step)
            cum_surge = np.maximum(cum_surge, grouped["dept_daily_surge_active"].shift(-step))

        extra_cols[cum_col] = cum_cons
        extra_cols[surge_col] = cum_surge
        target_ts_cols.append(ts_col)
        target_cols.append(cum_col)
        eval_label_cols.append(surge_col)

    df = pd.concat([df, pd.DataFrame(extra_cols, index=df.index)], axis=1)
    df = df[["issue_date", *target_ts_cols, *feature_cols, *target_cols, *eval_label_cols]]

    cleaned, dropped_history = _drop_incomplete_history_and_targets(
        df,
        required_cols=[*lag_cols, *target_ts_cols, *target_cols, *eval_label_cols],
        dataset_name="inventory_cum_forecast",
    )
    for col in (*target_cols, *eval_label_cols):
        cleaned[col] = cleaned[col].astype(int)

    meta = {
        "feature_names": feature_cols,
        "target_names": target_cols,
        "target_timestamp_columns": target_ts_cols,
        "retrospective_eval_labels": eval_label_cols,
        "issue_timestamp_column": "issue_date",
        "horizons_days": list(horizons_days),
        "daily_lags": list(daily_lags),
        "daily_rolling_windows": list(daily_rolling_windows),
        "dropped_incomplete_history_or_tail": dropped_history,
        "inventory_semantics_note": (
            "Forecasts cumulative quantity_consumed over (issue_date, issue_date + h days] per SKU "
            "and department, preserving original SKU measurement units without cross-unit aggregation."
        ),
    }
    return cleaned, meta


def prepare_inventory_cumulative_datasets(
    raw_dir: Path | None = None,
    processed_dir: Path | None = None,
    split_config: SplitConfig | None = None,
    *,
    horizons_days: tuple[int, ...] = (1, 3, 7),
    daily_lags: tuple[int, ...] = (1, 2, 3, 7, 14, 28),
    daily_rolling_windows: tuple[int, ...] = (3, 7, 14, 28),
) -> dict[str, Any]:
    """Generate and save leakage-safe 1/3/7-day cumulative inventory splits."""
    out_dir = Path(processed_dir) if processed_dir is not None else DEFAULT_PROCESSED_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = load_raw_datasets(raw_dir=raw_dir)
    validate_raw_datasets(raw)

    daily_bounds = compute_chronological_boundaries(
        raw["inventory_consumption_history"]["date"],
        split_config=split_config or SplitConfig(),
    )
    full_df, meta = build_inventory_cumulative_dataset(
        inv_consumption_df=raw["inventory_consumption_history"],
        inv_items_df=raw["inventory_items"],
        bed_occupancy_df=raw["bed_occupancy_history"],
        patient_admissions_df=raw["patient_admissions"],
        horizons_days=horizons_days,
        daily_lags=daily_lags,
        daily_rolling_windows=daily_rolling_windows,
    )
    train_df, val_df, test_df, split_stats = split_by_leakage_safe_boundaries(
        full_df,
        issue_col="issue_date",
        target_ts_cols=tuple(meta["target_timestamp_columns"]),
        boundaries=daily_bounds,
    )
    saved = _save_splits("inventory_cum_forecast", train_df, val_df, test_df, out_dir)
    result_meta = {
        **meta,
        "schema_status": "provisional_internal_ml_schema",
        "split_boundaries": daily_bounds.to_dict(),
        "split_stats": split_stats,
        "splits": saved,
        "dtypes": {col: str(dtype) for col, dtype in full_df.dtypes.items()},
    }
    (out_dir / "inventory_cum_preprocessing_metadata.json").write_text(
        json.dumps(result_meta, indent=2), encoding="utf-8"
    )
    return result_meta


def _save_splits(
    prefix: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: Path,
) -> dict[str, dict[str, Any]]:
    split_frames = {
        "train": train_df,
        "validation": val_df,
        "test": test_df,
    }
    saved_info: dict[str, dict[str, Any]] = {}
    for split_name, frame in split_frames.items():
        if frame.empty:
            raise InsufficientHistoryError(
                f"Split '{split_name}' for '{prefix}' is empty after boundary filtering."
            )
        filename = f"{prefix}_{split_name}.csv"
        frame.to_csv(output_dir / filename, index=False)
        saved_info[split_name] = {
            "filename": filename,
            "rows": int(len(frame)),
            "columns": int(len(frame.columns)),
        }
    return saved_info


def run_preprocessing_pipeline(
    raw_dir: Path | None = None,
    processed_dir: Path | None = None,
    config: FeatureEngineeringConfig | None = None,
) -> dict[str, Any]:
    """Execute validation, feature engineering, chronological splitting, and CSV export."""
    cfg = config or FeatureEngineeringConfig()
    out_dir = Path(processed_dir) if processed_dir is not None else DEFAULT_PROCESSED_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = load_raw_datasets(raw_dir=raw_dir)
    validation_report = validate_raw_datasets(raw)

    hourly_boundaries: ChronologicalBoundaries = compute_chronological_boundaries(
        raw["bed_occupancy_history"]["timestamp"],
        split_config=cfg.split_config,
    )
    daily_boundaries: ChronologicalBoundaries = compute_chronological_boundaries(
        raw["inventory_consumption_history"]["date"],
        split_config=cfg.split_config,
    )

    builders = (
        ("bed_forecast", *build_bed_forecast_dataset(raw["bed_occupancy_history"], cfg), hourly_boundaries),
        ("admission_forecast", *build_admission_forecast_dataset(raw["bed_occupancy_history"], raw["patient_admissions"], cfg), hourly_boundaries),
        ("staff_forecast", *build_staff_forecast_dataset(raw["staff_shift_history"], raw["bed_occupancy_history"], cfg), daily_boundaries),
        ("inventory_forecast", *build_inventory_forecast_dataset(raw["inventory_consumption_history"], raw["inventory_items"], raw["bed_occupancy_history"], cfg), daily_boundaries),
        ("waiting_time", *build_waiting_time_dataset(raw["waiting_time_observations"], raw["bed_occupancy_history"]), hourly_boundaries),
    )

    datasets_metadata: dict[str, Any] = {}
    for prefix, full_df, meta, bounds in builders:
        issue_col = meta["issue_timestamp_column"]
        target_ts_cols = tuple(meta["target_timestamp_columns"])
        train_df, val_df, test_df, split_stats = split_by_leakage_safe_boundaries(
            full_df, issue_col=issue_col, target_ts_cols=target_ts_cols, boundaries=bounds
        )
        saved = _save_splits(prefix, train_df, val_df, test_df, out_dir)
        datasets_metadata[prefix] = {
            **meta,
            "dtypes": {col: str(dtype) for col, dtype in full_df.dtypes.items()},
            "split_boundaries": bounds.to_dict(),
            "split_stats": split_stats,
            "splits": saved,
        }

    metadata = {
        "schema_status": "provisional_internal_ml_schema",
        "split_ratios": asdict(cfg.split_config),
        "hourly_boundaries": hourly_boundaries.to_dict(),
        "daily_boundaries": daily_boundaries.to_dict(),
        "validation_report": validation_report.to_dict(),
        "datasets": datasets_metadata,
        "leakage_prevention_rules": [
            "Per-group sorting and grouped shifting prevent cross-department/cross-SKU contamination.",
            "Rolling windows are strictly right-aligned (center=False); no backward filling used.",
            "Training rows whose target timestamps cross train_end_ts are excluded.",
            "Validation rows whose target timestamps cross val_end_ts are excluded.",
            "No scalers or encoders are fit on validation or test partitions.",
            "Future discharge timestamps, LoS, future restocks, and future surges are excluded.",
        ],
    }

    meta_path = out_dir / "preprocessing_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Member 2 preprocessing and feature engineering pipeline.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata = run_preprocessing_pipeline(raw_dir=args.raw_dir, processed_dir=args.processed_dir)
    print("Preprocessing completed successfully:")
    for name, info in metadata["datasets"].items():
        splits = info["splits"]
        print(
            f"  - {name}: train={splits['train']['rows']}, "
            f"val={splits['validation']['rows']}, test={splits['test']['rows']}, "
            f"cols={splits['train']['columns']}, boundary_dropped={info['split_stats']['boundary_crossing_dropped']}"
        )


if __name__ == "__main__":
    main()
