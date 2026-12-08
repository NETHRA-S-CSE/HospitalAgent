"""Automated Pytest suite for Member 2 preprocessing and feature engineering (STEP 5)."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from datasets.generate_data import HospitalGenerationConfig, generate_all_datasets
from intelligence.forecasting.feature_engineering import (
    FeatureEngineeringConfig,
    InsufficientHistoryError,
    build_bed_forecast_dataset,
    run_preprocessing_pipeline,
)
from intelligence.forecasting.preprocessing import (
    SplitConfig,
    compute_chronological_boundaries,
    load_raw_datasets,
    parse_utc_timestamps,
    split_by_leakage_safe_boundaries,
    validate_raw_datasets,
)


def _make_manual_bed_occupancy(hours: int = 12) -> pd.DataFrame:
    """Create a minimal deterministic two-department hourly fixture with known values."""
    start = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    rows = []
    rec_id = 1
    for dept_id, dept_code, cap, base in ((1, "ER", 20, 10), (3, "ICU", 16, 1)):
        for h in range(hours):
            ts = (start + timedelta(hours=h)).isoformat()
            occ = base + h
            rows.append(
                {
                    "record_id": rec_id,
                    "timestamp": ts,
                    "department_id": dept_id,
                    "department_code": dept_code,
                    "total_capacity": cap,
                    "occupied_beds": occ,
                    "available_beds": cap - occ,
                    "reserved_beds": 0,
                    "maintenance_beds": 0,
                    "admissions_count": 1,
                    "discharges_count": 0,
                    "unmet_bed_demand": 0,
                    "occupancy_rate_pct": round(occ / cap * 100.0, 2),
                    "is_weekend": False,
                    "surge_active": False,
                }
            )
            rec_id += 1
    return pd.DataFrame(rows)


def test_manual_fixture_lags_rolling_targets_and_cross_dept_isolation() -> None:
    """Verify exact lag, rolling stats, future targets, and zero cross-department leakage."""
    raw_occ = _make_manual_bed_occupancy(hours=10)
    cfg = FeatureEngineeringConfig(
        hourly_horizons=(1, 2),
        hourly_lags=(1, 2),
        hourly_rolling_windows=(3,),
    )
    ds, meta = build_bed_forecast_dataset(raw_occ, config=cfg)

    # First 2 rows (lags=2) and last 2 rows (horizon=2) per dept are dropped -> 6 rows per dept
    assert len(ds) == 12
    er = ds[ds["department_code"] == "ER"].reset_index(drop=True)
    icu = ds[ds["department_code"] == "ICU"].reset_index(drop=True)

    # At hour index 2 (first valid ER row): occupied=12, lag1=11, lag2=10, roll_mean_3=(10+11+12)/3=11.0
    first_er = er.iloc[0]
    assert first_er["occupied_beds"] == 12
    assert first_er["occupied_beds_lag_1h"] == 11
    assert first_er["occupied_beds_lag_2h"] == 10
    assert pytest.approx(first_er["occupied_beds_roll_mean_3h"], rel=1e-6) == 11.0
    expected_std = float(np.std([10.0, 11.0, 12.0], ddof=0))
    assert pytest.approx(first_er["occupied_beds_roll_std_3h"], rel=1e-6) == expected_std

    # Future targets at +1h and +2h
    assert first_er["target_occupied_beds_1h"] == 13
    assert first_er["target_occupied_beds_2h"] == 14
    assert first_er["target_timestamp_1h"] == first_er["issue_timestamp"] + pd.Timedelta(hours=1)
    assert first_er["target_timestamp_2h"] == first_er["issue_timestamp"] + pd.Timedelta(hours=2)

    # ICU lags must never absorb ER's larger occupancy values
    assert icu.iloc[0]["occupied_beds"] == 3
    assert icu.iloc[0]["occupied_beds_lag_1h"] == 2
    assert icu.iloc[0]["occupied_beds_lag_2h"] == 1
    assert "occupied_beds_lag_1h" in meta["feature_names"]


def test_future_perturbation_causes_zero_input_feature_leakage() -> None:
    """Changing future observations after t0 must leave all features at <= t0 identical."""
    raw_occ = _make_manual_bed_occupancy(hours=12)
    cfg = FeatureEngineeringConfig(
        hourly_horizons=(1, 2),
        hourly_lags=(1, 2, 3),
        hourly_rolling_windows=(3,),
    )
    baseline, meta = build_bed_forecast_dataset(raw_occ, config=cfg)

    perturbed = raw_occ.copy()
    cutoff_ts = pd.Timestamp("2026-01-01T06:00:00+00:00")
    ts_series = pd.to_datetime(perturbed["timestamp"], utc=True)
    future_mask = ts_series > cutoff_ts
    perturbed.loc[future_mask, "occupied_beds"] = 15
    perturbed.loc[future_mask, "unmet_bed_demand"] = 9
    perturbed.loc[future_mask, "admissions_count"] = 7

    after_edit, _ = build_bed_forecast_dataset(perturbed, config=cfg)

    feature_cols = meta["feature_names"]
    base_pre = baseline[baseline["issue_timestamp"] <= cutoff_ts].reset_index(drop=True)
    edit_pre = after_edit[after_edit["issue_timestamp"] <= cutoff_ts].reset_index(drop=True)
    pd.testing.assert_frame_equal(base_pre[feature_cols], edit_pre[feature_cols])


def test_chronological_split_has_no_target_boundary_overlap() -> None:
    """Train targets must not cross into validation, and validation must not cross into test."""
    raw_occ = _make_manual_bed_occupancy(hours=24)
    cfg = FeatureEngineeringConfig(
        hourly_horizons=(1, 2),
        hourly_lags=(1, 2),
        hourly_rolling_windows=(3,),
    )
    ds, meta = build_bed_forecast_dataset(raw_occ, config=cfg)
    bounds = compute_chronological_boundaries(
        raw_occ["timestamp"], SplitConfig(train_ratio=0.70, validation_ratio=0.15, test_ratio=0.15)
    )

    train_df, val_df, test_df, stats = split_by_leakage_safe_boundaries(
        ds,
        issue_col="issue_timestamp",
        target_ts_cols=tuple(meta["target_timestamp_columns"]),
        boundaries=bounds,
    )

    assert not train_df.empty and not val_df.empty and not test_df.empty
    assert stats["boundary_crossing_dropped"] > 0

    for col in meta["target_timestamp_columns"]:
        assert (pd.to_datetime(train_df[col], utc=True) < bounds.train_end_ts).all()
        assert (pd.to_datetime(val_df[col], utc=True) >= bounds.train_end_ts).all()
        assert (pd.to_datetime(val_df[col], utc=True) < bounds.val_end_ts).all()
        assert (pd.to_datetime(test_df[col], utc=True) >= bounds.val_end_ts).all()


def test_insufficient_history_and_invalid_inputs(tmp_path: Path) -> None:
    """Short timelines, gaps, duplicates, missing columns, and corrupted nulls must fail loudly."""
    short_occ = _make_manual_bed_occupancy(hours=5)
    with pytest.raises(InsufficientHistoryError):
        build_bed_forecast_dataset(
            short_occ,
            config=FeatureEngineeringConfig(
                hourly_horizons=(1, 2),
                hourly_lags=(1, 4),
                hourly_rolling_windows=(3,),
            ),
        )

    with pytest.raises(ValueError):
        parse_utc_timestamps(pd.Series(["not-a-timestamp"]), "bad_ts")

    # Generate small valid dataset and test corruption checks
    raw_dir = tmp_path / "raw"
    gen_cfg = HospitalGenerationConfig(
        seed=7,
        days=20,
        start_date="2026-01-01",
        department_capacities={"ER": 4, "MED": 8, "ICU": 3, "SURG": 5, "PED": 4},
    )
    generate_all_datasets(config=gen_cfg, output_dir=raw_dir)
    ds = load_raw_datasets(raw_dir)
    report = validate_raw_datasets(ds)
    assert report.hourly_grid_verified is True

    # Missing required column
    bad_cols = {k: v.copy() for k, v in ds.items()}
    bad_cols["beds"] = bad_cols["beds"].drop(columns=["status"])
    with pytest.raises(ValueError, match="missing required columns"):
        validate_raw_datasets(bad_cols)

    # Corrupted null in non-nullable column
    bad_null = {k: v.copy() for k, v in ds.items()}
    bad_null["bed_occupancy_history"].loc[0, "occupied_beds"] = np.nan
    with pytest.raises(ValueError, match="unexpected missing values"):
        validate_raw_datasets(bad_null)

    # Duplicate timestamp / gap rejection within the same department
    bad_dup = {k: v.copy() for k, v in ds.items()}
    er_indices = bad_dup["bed_occupancy_history"].index[
        bad_dup["bed_occupancy_history"]["department_code"] == "ER"
    ]
    bad_dup["bed_occupancy_history"].loc[er_indices[1], "timestamp"] = (
        bad_dup["bed_occupancy_history"].loc[er_indices[0], "timestamp"]
    )
    with pytest.raises(ValueError, match="Duplicate timestamps"):
        validate_raw_datasets(bad_dup)


def test_end_to_end_pipeline_is_deterministic(tmp_path: Path) -> None:
    """Running the full preprocessing pipeline twice on identical raw inputs matches byte-for-byte."""
    raw_dir = tmp_path / "raw"
    gen_cfg = HospitalGenerationConfig(
        seed=11,
        days=35,
        start_date="2026-01-01",
        department_capacities={"ER": 6, "MED": 10, "ICU": 4, "SURG": 6, "PED": 6},
    )
    generate_all_datasets(config=gen_cfg, output_dir=raw_dir)

    feat_cfg = FeatureEngineeringConfig(
        hourly_horizons=(1, 6),
        hourly_lags=(1, 3, 6, 24),
        hourly_rolling_windows=(3, 6, 24),
        daily_lags=(1, 3, 7),
        daily_rolling_windows=(3, 7),
    )

    out_1 = tmp_path / "proc_1"
    out_2 = tmp_path / "proc_2"
    meta_1 = run_preprocessing_pipeline(raw_dir=raw_dir, processed_dir=out_1, config=feat_cfg)
    meta_2 = run_preprocessing_pipeline(raw_dir=raw_dir, processed_dir=out_2, config=feat_cfg)

    assert set(meta_1["datasets"].keys()) == {
        "bed_forecast",
        "admission_forecast",
        "staff_forecast",
        "inventory_forecast",
        "waiting_time",
    }
    assert meta_1["hourly_boundaries"] == meta_2["hourly_boundaries"]

    for prefix, info in meta_1["datasets"].items():
        for split_info in info["splits"].values():
            fname = split_info["filename"]
            df_1 = pd.read_csv(out_1 / fname)
            df_2 = pd.read_csv(out_2 / fname)
            pd.testing.assert_frame_equal(df_1, df_2)
