"""Raw dataset loading, schema validation, and leakage-safe splitting for Member 2.

All timestamps are standardized to timezone-aware UTC. Legitimate nullable
columns (for example, ``discharge_timestamp`` and ``bed_id`` on unmet demand or
active admissions) are distinguished from corrupted missing values.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_DIR = REPO_ROOT / "datasets" / "raw"
DEFAULT_PROCESSED_DIR = REPO_ROOT / "datasets" / "processed"

ALLOWED_DEPARTMENT_CODES: frozenset[str] = frozenset({"ER", "MED", "ICU", "SURG", "PED"})
ALLOWED_BED_STATUSES: frozenset[str] = frozenset(
    {"available", "occupied", "reserved", "maintenance"}
)
ALLOWED_STAFF_SHIFTS: frozenset[str] = frozenset({"day", "evening", "night"})
ALLOWED_STAFF_ROLES: frozenset[str] = frozenset({"doctor", "nurse", "support"})

REQUIRED_COLUMNS: dict[str, tuple[str, ...]] = {
    "departments": (
        "id",
        "code",
        "name",
        "floor",
        "ward_type",
        "bed_capacity",
        "created_at",
    ),
    "beds": (
        "id",
        "bed_number",
        "department_id",
        "department_code",
        "ward_type",
        "status",
        "is_critical",
        "updated_at",
    ),
    "patients": (
        "patient_id",
        "synthetic_name",
        "age_group",
        "sex",
        "primary_department_code",
        "is_synthetic",
        "created_at",
    ),
    "patient_admissions": (
        "admission_id",
        "patient_id",
        "department_id",
        "department_code",
        "bed_id",
        "bed_number",
        "priority_level",
        "is_emergency",
        "admission_timestamp",
        "discharge_timestamp",
        "length_of_stay_hours",
        "waiting_time_mins",
        "status",
        "unmet_bed_demand",
    ),
    "bed_occupancy_history": (
        "record_id",
        "timestamp",
        "department_id",
        "department_code",
        "total_capacity",
        "occupied_beds",
        "available_beds",
        "reserved_beds",
        "maintenance_beds",
        "admissions_count",
        "discharges_count",
        "unmet_bed_demand",
        "occupancy_rate_pct",
        "is_weekend",
        "surge_active",
    ),
    "staff_members": (
        "id",
        "employee_code",
        "full_name",
        "role",
        "department_id",
        "department_code",
        "shift",
        "shift_duration_hours",
        "availability_status",
        "workload_score",
        "qualifications",
        "max_weekly_hours",
        "updated_at",
    ),
    "staff_shift_history": (
        "shift_record_id",
        "shift_date",
        "department_id",
        "department_code",
        "staff_id",
        "employee_code",
        "role",
        "shift",
        "shift_start_utc",
        "shift_end_utc",
        "shift_duration_hours",
        "availability_status",
        "is_absent",
        "workload_score",
        "patients_assigned",
    ),
    "inventory_items": (
        "id",
        "sku",
        "name",
        "category",
        "quantity",
        "reorder_threshold",
        "unit",
        "updated_at",
    ),
    "inventory_consumption_history": (
        "consumption_id",
        "date",
        "inventory_item_id",
        "sku",
        "department_id",
        "department_code",
        "opening_stock",
        "quantity_consumed",
        "restocked_quantity",
        "closing_stock",
        "unit",
        "reorder_triggered",
    ),
    "emergency_demand_history": (
        "record_id",
        "timestamp",
        "department_code",
        "emergency_arrivals",
        "critical_arrivals",
        "urgent_arrivals",
        "surge_active",
        "surge_level",
        "er_beds_occupied",
        "er_beds_total",
        "unmet_emergency_demand",
    ),
    "waiting_time_observations": (
        "observation_id",
        "admission_id",
        "patient_id",
        "timestamp",
        "department_id",
        "department_code",
        "priority_level",
        "occupancy_rate_pct_at_arrival",
        "waiting_time_mins",
        "surge_active",
    ),
}

# Columns where nulls are expected for unresolved/unmet records rather than data corruption
LEGITIMATE_NULLABLE_COLUMNS: dict[str, frozenset[str]] = {
    "patient_admissions": frozenset(
        {"bed_id", "bed_number", "discharge_timestamp", "length_of_stay_hours"}
    ),
}


@dataclass(frozen=True)
class SplitConfig:
    """Chronological split ratios applied consistently across departments."""

    train_ratio: float = 0.70
    validation_ratio: float = 0.15
    test_ratio: float = 0.15

    def __post_init__(self) -> None:
        total = self.train_ratio + self.validation_ratio + self.test_ratio
        if not np.isclose(total, 1.0, atol=1e-6):
            raise ValueError("Split ratios must sum to 1.0.")
        if min(self.train_ratio, self.validation_ratio, self.test_ratio) <= 0.0:
            raise ValueError("All split ratios must be strictly positive.")


@dataclass(frozen=True)
class ChronologicalBoundaries:
    """Exact UTC split boundary timestamps shared across departments."""

    start_ts: pd.Timestamp
    train_end_ts: pd.Timestamp
    val_end_ts: pd.Timestamp
    end_ts: pd.Timestamp

    def to_dict(self) -> dict[str, str]:
        return {
            "start_ts": self.start_ts.isoformat(),
            "train_end_ts": self.train_end_ts.isoformat(),
            "val_end_ts": self.val_end_ts.isoformat(),
            "end_ts": self.end_ts.isoformat(),
        }


@dataclass(frozen=True)
class ValidationReport:
    """Summary of raw dataset integrity checks and missing-value diagnostics."""

    table_row_counts: dict[str, int]
    missing_value_counts: dict[str, dict[str, int]]
    legitimate_null_notes: dict[str, str]
    hourly_grid_verified: bool
    daily_grid_verified: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_utc_timestamps(series: pd.Series, column_name: str, allow_na: bool = False) -> pd.Series:
    """Parse timestamps strictly as timezone-aware UTC."""
    parsed = pd.to_datetime(series, utc=True, errors="coerce")
    if not allow_na and parsed.isna().any():
        bad_count = int(parsed.isna().sum())
        raise ValueError(f"Column '{column_name}' contains {bad_count} invalid or missing timestamps.")
    if allow_na:
        orig_non_null = series.notna()
        if (orig_non_null & parsed.isna()).any():
            raise ValueError(f"Column '{column_name}' contains unparseable non-null timestamps.")
    return parsed


def load_raw_datasets(
    raw_dir: Path | None = None,
    tables: Iterable[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Read required raw CSV datasets without modifying source files."""
    source_dir = Path(raw_dir) if raw_dir is not None else DEFAULT_RAW_DIR
    if not source_dir.exists():
        raise FileNotFoundError(f"Raw datasets directory not found: {source_dir}")

    target_tables = tuple(tables) if tables is not None else tuple(REQUIRED_COLUMNS.keys())
    loaded: dict[str, pd.DataFrame] = {}

    for name in target_tables:
        csv_path = source_dir / f"{name}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Required raw dataset missing: {csv_path}")
        df = pd.read_csv(csv_path)
        if name == "patient_admissions":
            if "bed_id" in df.columns:
                df["bed_id"] = df["bed_id"].astype("Int64")
            if "length_of_stay_hours" in df.columns:
                df["length_of_stay_hours"] = df["length_of_stay_hours"].astype("Int64")
        loaded[name] = df

    return loaded


def summarize_missing_values(datasets: dict[str, pd.DataFrame]) -> dict[str, dict[str, int]]:
    """Return per-table missing value counts for non-zero columns."""
    summary: dict[str, dict[str, int]] = {}
    for name, df in datasets.items():
        null_counts = {
            col: int(cnt) for col, cnt in df.isna().sum().items() if int(cnt) > 0
        }
        summary[name] = null_counts
    return summary


def _assert_required_columns(name: str, df: pd.DataFrame) -> None:
    required = REQUIRED_COLUMNS[name]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset '{name}' is missing required columns: {missing}")
    if df.empty:
        raise ValueError(f"Dataset '{name}' cannot be empty.")


def _assert_no_corrupted_nulls(name: str, df: pd.DataFrame) -> None:
    legit_cols = LEGITIMATE_NULLABLE_COLUMNS.get(name, frozenset())
    for col in df.columns:
        na_count = int(df[col].isna().sum())
        if na_count > 0 and col not in legit_cols:
            raise ValueError(
                f"Dataset '{name}' contains {na_count} unexpected missing values in '{col}'."
            )

    if name == "patient_admissions":
        unmet = df["unmet_bed_demand"].astype(bool)
        # Unmet demand must have null bed_id, discharge_timestamp, and length_of_stay_hours
        if not df.loc[unmet, "bed_id"].isna().all():
            raise ValueError("patient_admissions has non-null bed_id on unmet_bed_demand rows.")
        # Admitted/discharged rows must always have bed_id, discharge_timestamp, and LoS
        admitted = ~unmet
        if df.loc[admitted, "bed_id"].isna().any():
            raise ValueError("patient_admissions has missing bed_id on admitted rows.")
        if df.loc[admitted, "discharge_timestamp"].isna().any():
            raise ValueError("patient_admissions has missing discharge_timestamp on admitted rows.")
        if df.loc[admitted, "length_of_stay_hours"].isna().any():
            raise ValueError("patient_admissions has missing length_of_stay_hours on admitted rows.")


def _assert_pk_fk_and_values(datasets: dict[str, pd.DataFrame]) -> None:
    depts = datasets["departments"]
    beds = datasets["beds"]
    patients = datasets["patients"]
    admissions = datasets["patient_admissions"]
    occ = datasets["bed_occupancy_history"]
    staff = datasets["staff_members"]
    shifts = datasets["staff_shift_history"]
    inventory = datasets["inventory_items"]
    inv_hist = datasets["inventory_consumption_history"]
    emg = datasets["emergency_demand_history"]
    waiting = datasets["waiting_time_observations"]

    # Department and PK uniqueness
    if not depts["id"].is_unique or not depts["code"].is_unique:
        raise ValueError("Duplicate department identifiers detected.")
    if not set(depts["code"]).issubset(ALLOWED_DEPARTMENT_CODES):
        raise ValueError(f"Unexpected department codes: {set(depts['code'])}")

    pk_checks = (
        ("beds", beds, "id"),
        ("beds", beds, "bed_number"),
        ("patients", patients, "patient_id"),
        ("patient_admissions", admissions, "admission_id"),
        ("bed_occupancy_history", occ, "record_id"),
        ("staff_members", staff, "id"),
        ("staff_members", staff, "employee_code"),
        ("staff_shift_history", shifts, "shift_record_id"),
        ("inventory_items", inventory, "id"),
        ("inventory_items", inventory, "sku"),
        ("inventory_consumption_history", inv_hist, "consumption_id"),
        ("emergency_demand_history", emg, "record_id"),
        ("waiting_time_observations", waiting, "observation_id"),
    )
    for table_name, df, col in pk_checks:
        if not df[col].is_unique:
            raise ValueError(f"Duplicate primary/unique key in '{table_name}.{col}'.")

    # Foreign keys
    dept_ids = set(depts["id"])
    dept_codes = set(depts["code"])
    if not set(beds["department_id"]).issubset(dept_ids):
        raise ValueError("Invalid department_id FK in beds.")
    if not set(occ["department_code"]).issubset(dept_codes):
        raise ValueError("Invalid department_code in bed_occupancy_history.")
    if not set(admissions["patient_id"]).issubset(set(patients["patient_id"])):
        raise ValueError("Invalid patient_id FK in patient_admissions.")
    admitted_beds = set(admissions.loc[admissions["bed_id"].notna(), "bed_id"].astype(int))
    if not admitted_beds.issubset(set(beds["id"])):
        raise ValueError("Invalid bed_id FK in patient_admissions.")
    if not set(shifts["staff_id"]).issubset(set(staff["id"])):
        raise ValueError("Invalid staff_id FK in staff_shift_history.")
    if not set(inv_hist["sku"]).issubset(set(inventory["sku"])):
        raise ValueError("Invalid sku FK in inventory_consumption_history.")
    if not set(waiting["admission_id"]).issubset(set(admissions["admission_id"])):
        raise ValueError("Invalid admission_id FK in waiting_time_observations.")

    # Vocabularies and non-negative invariants
    if not set(beds["status"]).issubset(ALLOWED_BED_STATUSES):
        raise ValueError("Invalid bed status value detected.")
    if not set(staff["role"]).issubset(ALLOWED_STAFF_ROLES):
        raise ValueError("Invalid staff role value detected.")
    if not set(shifts["shift"]).issubset(ALLOWED_STAFF_SHIFTS):
        raise ValueError("Invalid shift value detected.")

    non_neg_checks = (
        ("bed_occupancy_history", occ, ("total_capacity", "occupied_beds", "available_beds", "reserved_beds", "maintenance_beds", "admissions_count", "discharges_count", "unmet_bed_demand")),
        ("patient_admissions", admissions, ("waiting_time_mins",)),
        ("inventory_items", inventory, ("quantity", "reorder_threshold")),
        ("inventory_consumption_history", inv_hist, ("opening_stock", "quantity_consumed", "restocked_quantity", "closing_stock")),
        ("waiting_time_observations", waiting, ("waiting_time_mins", "occupancy_rate_pct_at_arrival")),
    )
    for tname, df, cols in non_neg_checks:
        for col in cols:
            if (df[col] < 0).any():
                raise ValueError(f"Negative values detected in '{tname}.{col}'.")

    # Bed capacity invariant
    accounted = occ["occupied_beds"] + occ["available_beds"] + occ["reserved_beds"] + occ["maintenance_beds"]
    if not (accounted == occ["total_capacity"]).all():
        raise ValueError("bed_occupancy_history violates bed status count sum == total_capacity.")
    if (occ["occupied_beds"] > occ["total_capacity"]).any():
        raise ValueError("bed_occupancy_history has occupied_beds > total_capacity.")

    # Inventory conservation invariant
    expected_close = inv_hist["opening_stock"] + inv_hist["restocked_quantity"] - inv_hist["quantity_consumed"]
    if not (inv_hist["closing_stock"] == expected_close).all():
        raise ValueError("inventory_consumption_history violates opening + restock - consumed == closing.")


def verify_hourly_time_grid(
    df: pd.DataFrame,
    group_col: str = "department_code",
    ts_col: str = "timestamp",
) -> None:
    """Ensure every group shares a continuous, duplicate-free hourly UTC time grid."""
    for group_val, grp in df.groupby(group_col, sort=False):
        ts = grp[ts_col].sort_values()
        if ts.duplicated().any():
            raise ValueError(f"Duplicate timestamps detected for {group_col}={group_val}.")
        diffs = ts.diff().dropna()
        if not diffs.empty and not (diffs == pd.Timedelta(hours=1)).all():
            raise ValueError(
                f"Non-hourly gap detected in '{ts_col}' for {group_col}={group_val}; "
                "row shifts would misalign lags."
            )


def verify_daily_time_grid(
    df: pd.DataFrame,
    group_cols: tuple[str, ...],
    date_col: str,
) -> None:
    """Ensure every group has duplicate-free consecutive daily observations."""
    for key, grp in df.groupby(list(group_cols), sort=False):
        dates = grp[date_col].sort_values()
        if dates.duplicated().any():
            raise ValueError(f"Duplicate dates detected for group={key}.")
        diffs = dates.diff().dropna()
        if not diffs.empty and not (diffs == pd.Timedelta(days=1)).all():
            raise ValueError(
                f"Non-daily gap detected in '{date_col}' for group={key}; "
                "row shifts would misalign lags."
            )


def validate_raw_datasets(datasets: dict[str, pd.DataFrame]) -> ValidationReport:
    """Validate schemas, nulls, keys, timestamps, grids, and resource invariants."""
    for name in REQUIRED_COLUMNS:
        if name not in datasets:
            raise ValueError(f"Missing required dataset '{name}' for validation.")
        _assert_required_columns(name, datasets[name])
        _assert_no_corrupted_nulls(name, datasets[name])

    # Parse and verify UTC timestamps on copies so original dataframes remain clean or standardized
    occ = datasets["bed_occupancy_history"].copy()
    occ["timestamp"] = parse_utc_timestamps(occ["timestamp"], "bed_occupancy_history.timestamp")
    verify_hourly_time_grid(occ, group_col="department_code", ts_col="timestamp")

    emg = datasets["emergency_demand_history"].copy()
    emg["timestamp"] = parse_utc_timestamps(emg["timestamp"], "emergency_demand_history.timestamp")
    verify_hourly_time_grid(emg, group_col="department_code", ts_col="timestamp")

    adm = datasets["patient_admissions"].copy()
    adm["admission_timestamp"] = parse_utc_timestamps(
        adm["admission_timestamp"], "patient_admissions.admission_timestamp"
    )
    adm["discharge_timestamp"] = parse_utc_timestamps(
        adm["discharge_timestamp"], "patient_admissions.discharge_timestamp", allow_na=True
    )
    admitted_mask = ~adm["unmet_bed_demand"].astype(bool)
    if not (
        adm.loc[admitted_mask, "discharge_timestamp"]
        > adm.loc[admitted_mask, "admission_timestamp"]
    ).all():
        raise ValueError("patient_admissions has discharge_timestamp <= admission_timestamp.")

    shifts = datasets["staff_shift_history"].copy()
    shifts["shift_date_dt"] = parse_utc_timestamps(shifts["shift_date"], "staff_shift_history.shift_date")
    shifts["shift_start_utc"] = parse_utc_timestamps(
        shifts["shift_start_utc"], "staff_shift_history.shift_start_utc"
    )
    shifts["shift_end_utc"] = parse_utc_timestamps(
        shifts["shift_end_utc"], "staff_shift_history.shift_end_utc"
    )
    if not ((shifts["shift_end_utc"] - shifts["shift_start_utc"]) == pd.Timedelta(hours=8)).all():
        raise ValueError("staff_shift_history contains shift duration != 8 hours.")
    verify_daily_time_grid(shifts, group_cols=("department_code", "staff_id"), date_col="shift_date_dt")

    inv_hist = datasets["inventory_consumption_history"].copy()
    inv_hist["date_dt"] = parse_utc_timestamps(
        inv_hist["date"], "inventory_consumption_history.date"
    )
    verify_daily_time_grid(inv_hist, group_cols=("sku", "department_code"), date_col="date_dt")

    waiting = datasets["waiting_time_observations"].copy()
    waiting["timestamp"] = parse_utc_timestamps(
        waiting["timestamp"], "waiting_time_observations.timestamp"
    )

    _assert_pk_fk_and_values(datasets)

    missing_summary = summarize_missing_values(datasets)
    legit_notes = {
        "patient_admissions": (
            "Missing bed_id, bed_number, discharge_timestamp, and length_of_stay_hours "
            "occur exclusively on unmet_bed_demand=True records that were not assigned a bed."
        )
    }

    return ValidationReport(
        table_row_counts={name: int(len(df)) for name, df in datasets.items()},
        missing_value_counts=missing_summary,
        legitimate_null_notes=legit_notes,
        hourly_grid_verified=True,
        daily_grid_verified=True,
    )


def compute_chronological_boundaries(
    timestamps: pd.Series,
    split_config: SplitConfig | None = None,
) -> ChronologicalBoundaries:
    """Compute consistent UTC split boundaries from sorted unique timestamps."""
    cfg = split_config or SplitConfig()
    unique_ts = pd.Series(pd.to_datetime(timestamps, utc=True).unique()).sort_values().reset_index(drop=True)
    n_steps = len(unique_ts)
    if n_steps < 3:
        raise ValueError("At least 3 unique timestamps are required for train/validation/test splitting.")

    train_idx = max(1, int(np.floor(n_steps * cfg.train_ratio)))
    val_idx = max(train_idx + 1, int(np.floor(n_steps * (cfg.train_ratio + cfg.validation_ratio))))
    if val_idx >= n_steps:
        val_idx = n_steps - 1

    return ChronologicalBoundaries(
        start_ts=pd.Timestamp(unique_ts.iloc[0]),
        train_end_ts=pd.Timestamp(unique_ts.iloc[train_idx]),
        val_end_ts=pd.Timestamp(unique_ts.iloc[val_idx]),
        end_ts=pd.Timestamp(unique_ts.iloc[-1]),
    )


def split_by_leakage_safe_boundaries(
    df: pd.DataFrame,
    issue_col: str,
    target_ts_cols: tuple[str, ...],
    boundaries: ChronologicalBoundaries,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Slice a chronologically ordered DataFrame without crossing split boundaries.

    Training rows must have both ``issue_col`` and all ``target_ts_cols`` strictly
    before ``boundaries.train_end_ts``. Validation rows must fall strictly inside
    ``[train_end_ts, val_end_ts)`` for both issue and target timestamps. Test rows
    must start at or after ``val_end_ts``.
    """
    issue_ts = pd.to_datetime(df[issue_col], utc=True)
    if target_ts_cols:
        target_ts_frame = pd.concat(
            [pd.to_datetime(df[col], utc=True) for col in target_ts_cols],
            axis=1,
        )
        max_target_ts = target_ts_frame.max(axis=1)
        min_target_ts = target_ts_frame.min(axis=1)
    else:
        max_target_ts = issue_ts
        min_target_ts = issue_ts

    train_mask = (issue_ts < boundaries.train_end_ts) & (max_target_ts < boundaries.train_end_ts)
    val_mask = (
        (issue_ts >= boundaries.train_end_ts)
        & (issue_ts < boundaries.val_end_ts)
        & (min_target_ts >= boundaries.train_end_ts)
        & (max_target_ts < boundaries.val_end_ts)
    )
    test_mask = (issue_ts >= boundaries.val_end_ts) & (min_target_ts >= boundaries.val_end_ts)

    train_df = df.loc[train_mask].reset_index(drop=True)
    val_df = df.loc[val_mask].reset_index(drop=True)
    test_df = df.loc[test_mask].reset_index(drop=True)

    boundary_dropped = int(len(df) - (len(train_df) + len(val_df) + len(test_df)))
    stats = {
        "input_rows": int(len(df)),
        "train_rows": int(len(train_df)),
        "validation_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "boundary_crossing_dropped": boundary_dropped,
    }
    return train_df, val_df, test_df, stats
