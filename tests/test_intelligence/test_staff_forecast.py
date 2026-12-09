"""Automated Pytest suite for 8-hour shift staff forecasting (STEP 8)."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import pandas as pd
import pytest

from datasets.generate_data import HospitalGenerationConfig, generate_all_datasets
from intelligence.evaluation.staff_forecast_evaluation import evaluate_staff_models
from intelligence.forecasting.bed_forecast import (
    InsufficientHistoryError,
    InvalidCapacityError,
    InvalidDepartmentError,
    InvalidOperationalInputError,
    MissingModelArtifactError,
    StaleOperationalInputError,
    UnsupportedHorizonError,
)
from intelligence.forecasting.feature_engineering import (
    build_staff_shift_forecast_dataset,
    prepare_staff_shift_datasets,
)
from intelligence.forecasting.preprocessing import SplitConfig
from intelligence.forecasting.staff_forecast import (
    InvalidStaffingPolicyError,
    UnsupportedRoleError,
    load_staff_forecast_bundle,
    predict_staff_demand,
)
from intelligence.forecasting.train_staff_model import train_staff_forecasting_models


@pytest.fixture(scope="module")
def trained_staff_fixture(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Train lightweight 8h shift XGBoost & RF staff models once per test module."""
    base = tmp_path_factory.mktemp("staff_forecast_suite")
    raw_dir = base / "raw"
    proc_dir = base / "processed"
    model_dir = base / "models"
    eval_dir = base / "eval"

    gen_cfg = HospitalGenerationConfig(
        seed=42,
        days=25,
        start_date="2026-01-01",
        department_capacities={"ER": 6, "MED": 10, "ICU": 4, "SURG": 6, "PED": 6},
    )
    raw_ds = generate_all_datasets(config=gen_cfg, output_dir=raw_dir)
    prepare_staff_shift_datasets(
        raw_dir=raw_dir,
        processed_dir=proc_dir,
        split_config=SplitConfig(),
        shift_horizons=(1, 2),
        shift_lags=(1, 3),
        shift_rolling_windows=(3,),
    )

    fast_candidates = (
        {
            "n_estimators": 20,
            "max_depth": 3,
            "learning_rate": 0.1,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "min_child_weight": 1,
            "reg_alpha": 0.0,
            "reg_lambda": 1.0,
        },
    )
    train_staff_forecasting_models(
        processed_dir=proc_dir,
        model_dir=model_dir,
        candidates=fast_candidates,
        rf_n_estimators=10,
        rf_max_depth=5,
        seed=42,
        compare_dept_specific=False,
    )

    # Prepare hourly occupancy with emergency_arrivals_count for inference calls
    occ = raw_ds["bed_occupancy_history"].copy()
    adm = raw_ds["patient_admissions"].copy()
    adm["timestamp"] = adm["admission_timestamp"]
    adm["emg_int"] = adm["is_emergency"].astype(int)
    emg_agg = adm.groupby(["department_code", "timestamp"], as_index=False)["emg_int"].sum().rename(
        columns={"emg_int": "emergency_arrivals_count"}
    )
    occ = occ.merge(emg_agg, on=["department_code", "timestamp"], how="left")
    occ["emergency_arrivals_count"] = occ["emergency_arrivals_count"].fillna(0).astype(int)

    return {
        "raw_dir": raw_dir,
        "proc_dir": proc_dir,
        "model_dir": model_dir,
        "eval_dir": eval_dir,
        "shifts": raw_ds["staff_shift_history"],
        "occ": occ,
        "adm": raw_ds["patient_admissions"],
    }


def test_shift_aggregation_alignment_and_isolation(trained_staff_fixture: dict) -> None:
    """Verify exact 8h shift alignment, role/dept isolation, and no future target leakage."""
    ds, meta = build_staff_shift_forecast_dataset(
        staff_shifts_df=trained_staff_fixture["shifts"],
        bed_occupancy_df=trained_staff_fixture["occ"],
        patient_admissions_df=trained_staff_fixture["adm"],
        shift_horizons=(1, 2),
        shift_lags=(1, 3),
        shift_rolling_windows=(3,),
    )
    assert not ds.empty
    assert "target_available_staff_8h" in meta["target_names"]
    assert "target_mean_workload_score_16h" in meta["target_names"]

    er_nurse = ds[(ds["department_code"] == "ER") & (ds["role"] == "nurse")].reset_index(drop=True)
    row0 = er_nurse.iloc[0]
    assert pd.Timestamp(row0["target_shift_start_8h"]) == pd.Timestamp(row0["issue_timestamp"])
    assert pd.Timestamp(row0["target_shift_end_8h"]) == pd.Timestamp(row0["issue_timestamp"]) + pd.Timedelta(hours=8)
    assert pd.Timestamp(row0["target_shift_start_16h"]) == pd.Timestamp(row0["issue_timestamp"]) + pd.Timedelta(hours=8)
    assert pd.Timestamp(row0["target_shift_end_16h"]) == pd.Timestamp(row0["issue_timestamp"]) + pd.Timedelta(hours=16)


def test_staff_serialization_evaluation_and_policy_distinction(trained_staff_fixture: dict) -> None:
    """Verify model loading, evaluation, roster caps, policy distinction, and JSON serialization."""
    model_dir = trained_staff_fixture["model_dir"]
    meta, models = load_staff_forecast_bundle(model_dir=model_dir)
    assert ("mean_workload_score", 8, "POOLED") in models
    assert meta["forecast_horizons"] == [8, 16]

    summary = evaluate_staff_models(
        processed_dir=trained_staff_fixture["proc_dir"],
        model_dir=model_dir,
        eval_dir=trained_staff_fixture["eval_dir"],
        generate_plots=False,
    )
    assert summary["test_observations"] > 0
    assert "XGBoost" in summary["results"]["mean_workload_score"]["8"]["overall"]

    # Choose issuance timestamp mid-shift (18:00 UTC) so latest completed shift ended at 15:00 UTC
    shifts_df = trained_staff_fixture["shifts"]
    occ_df = trained_staff_fixture["occ"]
    issue_ts = "2026-01-20T18:00:00+00:00"

    # Without approved staffing policy -> must NOT fabricate 0 shortage
    no_policy = predict_staff_demand(
        department="ER",
        hours=8,
        role="nurse",
        issue_timestamp=issue_ts,
        shift_history_df=shifts_df,
        hourly_occupancy_df=occ_df,
        operational_state={"scheduled_roster_count": 2},
        staffing_policy=None,
        model_dir=model_dir,
    )
    assert no_policy["required_staff"] is None
    assert no_policy["predicted_staff_shortage"] is None
    assert no_policy["staffing_policy_status"] == "policy_not_configured"
    assert no_policy["target_shift_start"] == "2026-01-20T15:00:00+00:00"
    assert no_policy["target_shift_end"] == "2026-01-20T23:00:00+00:00"
    assert no_policy["target_shift_category"] == "evening"
    assert 0 <= no_policy["predicted_available_staff"] <= 2
    assert 0 <= no_policy["predicted_absent_staff"] <= 2
    assert 0.0 <= no_policy["predicted_workload"] <= 100.0
    assert no_policy["predicted_assignment_slots"] >= 0
    assert isinstance(json.dumps(no_policy), str)

    # With explicit caller policy -> computes shortage cleanly & deterministically
    with_policy = predict_staff_demand(
        department="ER",
        hours=8,
        role="nurse",
        issue_timestamp=issue_ts,
        shift_history_df=shifts_df,
        hourly_occupancy_df=occ_df,
        operational_state={"scheduled_roster_count": 2},
        staffing_policy={"min_required_staff": 5},
        model_dir=model_dir,
    )
    assert with_policy["staffing_policy_status"] == "configured_by_caller"
    assert with_policy["required_staff"] == 5
    assert with_policy["predicted_staff_shortage"] == max(0, 5 - with_policy["predicted_available_staff"])
    assert with_policy["predicted_available_staff"] == no_policy["predicted_available_staff"]


def test_staff_future_leakage_and_error_handling(
    trained_staff_fixture: dict, tmp_path: Path
) -> None:
    """Verify future shift data cannot leak and invalid inputs raise explicit typed errors."""
    shifts_df = trained_staff_fixture["shifts"]
    occ_df = trained_staff_fixture["occ"]
    model_dir = trained_staff_fixture["model_dir"]
    issue_ts = "2026-01-20T15:00:00+00:00"

    base = predict_staff_demand(
        department="ICU",
        hours=8,
        role="doctor",
        issue_timestamp=issue_ts,
        shift_history_df=shifts_df,
        hourly_occupancy_df=occ_df,
        model_dir=model_dir,
    )

    # Mutate all shifts AFTER issue_timestamp -> prediction must stay identical
    mutated_shifts = shifts_df.copy()
    future_mask = pd.to_datetime(mutated_shifts["shift_end_utc"], utc=True) > pd.Timestamp(issue_ts)
    mutated_shifts.loc[future_mask, "is_absent"] = True
    mutated_shifts.loc[future_mask, "workload_score"] = 99.0
    after_mut = predict_staff_demand(
        department="ICU",
        hours=8,
        role="doctor",
        issue_timestamp=issue_ts,
        shift_history_df=mutated_shifts,
        hourly_occupancy_df=occ_df,
        model_dir=model_dir,
    )
    assert base["predicted_workload"] == after_mut["predicted_workload"]
    assert base["predicted_available_staff"] == after_mut["predicted_available_staff"]

    with pytest.raises(InvalidDepartmentError):
        predict_staff_demand("NEURO", 8, role="nurse", issue_timestamp=issue_ts, shift_history_df=shifts_df, hourly_occupancy_df=occ_df, model_dir=model_dir)

    with pytest.raises(UnsupportedRoleError):
        predict_staff_demand("ER", 8, role="pharmacist", issue_timestamp=issue_ts, shift_history_df=shifts_df, hourly_occupancy_df=occ_df, model_dir=model_dir)

    with pytest.raises(UnsupportedHorizonError):
        predict_staff_demand("ER", 48, role="nurse", issue_timestamp=issue_ts, shift_history_df=shifts_df, hourly_occupancy_df=occ_df, model_dir=model_dir)

    with pytest.raises(InsufficientHistoryError):
        predict_staff_demand("ER", 8, role="nurse", issue_timestamp=issue_ts, shift_history_df=shifts_df.head(3), hourly_occupancy_df=occ_df, model_dir=model_dir)

    with pytest.raises(MissingModelArtifactError):
        predict_staff_demand("ER", 8, role="nurse", issue_timestamp=issue_ts, shift_history_df=shifts_df, hourly_occupancy_df=occ_df, model_dir=tmp_path / "missing")

    with pytest.raises(InvalidOperationalInputError):
        predict_staff_demand("ER", 8)

    with pytest.raises(InvalidCapacityError):
        predict_staff_demand("ER", 8, role="nurse", issue_timestamp=issue_ts, shift_history_df=shifts_df, hourly_occupancy_df=occ_df, operational_state={"scheduled_roster_count": -1}, model_dir=model_dir)

    with pytest.raises(InvalidStaffingPolicyError):
        predict_staff_demand("ER", 8, role="nurse", issue_timestamp=issue_ts, shift_history_df=shifts_df, hourly_occupancy_df=occ_df, staffing_policy={"min_required_staff": -2}, model_dir=model_dir)

    with pytest.raises(StaleOperationalInputError):
        predict_staff_demand("ER", 8, role="nurse", issue_timestamp="2026-03-01T15:00:00+00:00", shift_history_df=shifts_df, hourly_occupancy_df=occ_df, model_dir=model_dir)


def test_staff_timing_boundaries_overnight_midnight_and_occupancy_cutoff(
    trained_staff_fixture: dict,
) -> None:
    """Verify exact shift boundary alignment across pre-shift, mid-shift, overnight, midnight, and occupancy leakage cutoffs."""
    shifts_df = trained_staff_fixture["shifts"]
    occ_df = trained_staff_fixture["occ"]
    model_dir = trained_staff_fixture["model_dir"]

    # 1. Exact pre-shift / shift boundary at 07:00 UTC -> future shift 07:00-15:00
    at_boundary = predict_staff_demand(
        "ER", 8, role="nurse",
        issue_timestamp="2026-01-20T07:00:00+00:00",
        shift_history_df=shifts_df,
        hourly_occupancy_df=occ_df,
        staffing_policy=None,
        model_dir=model_dir,
    )
    assert at_boundary["historical_feature_cutoff"] == "2026-01-20T07:00:00+00:00"
    assert at_boundary["target_shift_start"] == "2026-01-20T07:00:00+00:00"
    assert at_boundary["target_shift_end"] == "2026-01-20T15:00:00+00:00"
    assert at_boundary["is_ongoing_shift"] is False
    assert at_boundary["target_shift_status"] == "future_shift_forecast"
    assert at_boundary["required_staff"] is None
    assert at_boundary["predicted_staff_shortage"] is None

    # 2. Mid-shift at 08:00 UTC -> hours=8 distinguishes ongoing shift estimate (07:00-15:00) vs hours=16 future (15:00-23:00)
    mid_8h = predict_staff_demand(
        "ER", 8, role="nurse",
        issue_timestamp="2026-01-20T08:00:00+00:00",
        shift_history_df=shifts_df,
        hourly_occupancy_df=occ_df,
        model_dir=model_dir,
    )
    mid_16h = predict_staff_demand(
        "ER", 16, role="nurse",
        issue_timestamp="2026-01-20T08:00:00+00:00",
        shift_history_df=shifts_df,
        hourly_occupancy_df=occ_df,
        model_dir=model_dir,
    )
    assert mid_8h["historical_feature_cutoff"] == "2026-01-20T07:00:00+00:00"
    assert mid_8h["target_shift_start"] == "2026-01-20T07:00:00+00:00"
    assert mid_8h["is_ongoing_shift"] is True
    assert mid_8h["target_shift_status"] == "ongoing_shift_estimate"
    assert mid_16h["target_shift_start"] == "2026-01-20T15:00:00+00:00"
    assert mid_16h["target_shift_end"] == "2026-01-20T23:00:00+00:00"
    assert mid_16h["is_ongoing_shift"] is False
    assert mid_16h["target_shift_status"] == "future_shift_forecast"

    # 3. Overnight shift spanning midnight (23:30 UTC and 02:00 UTC next day map to identical 23:00->07:00 night shift)
    pre_midnight = predict_staff_demand(
        "ER", 8, role="nurse",
        issue_timestamp="2026-01-20T23:30:00+00:00",
        shift_history_df=shifts_df,
        hourly_occupancy_df=occ_df,
        model_dir=model_dir,
    )
    post_midnight = predict_staff_demand(
        "ER", 8, role="nurse",
        issue_timestamp="2026-01-21T02:00:00+00:00",
        shift_history_df=shifts_df,
        hourly_occupancy_df=occ_df,
        model_dir=model_dir,
    )
    for res in (pre_midnight, post_midnight):
        assert res["historical_feature_cutoff"] == "2026-01-20T23:00:00+00:00"
        assert res["target_shift_start"] == "2026-01-20T23:00:00+00:00"
        assert res["target_shift_end"] == "2026-01-21T07:00:00+00:00"
        assert res["target_shift_category"] == "night"
        assert res["is_ongoing_shift"] is True

    # 4. Perturbing BOTH shift_history AND hourly_occupancy at/after completed_end must NOT leak into features
    mutated_occ = occ_df.copy()
    occ_ts = pd.to_datetime(mutated_occ["timestamp"], utc=True)
    future_occ_mask = occ_ts >= pd.Timestamp("2026-01-20T07:00:00+00:00")
    mutated_occ.loc[future_occ_mask, "occupied_beds"] = 99
    mutated_occ.loc[future_occ_mask, "admissions_count"] = 50
    mutated_occ.loc[future_occ_mask, "surge_active"] = True
    mutated_shifts = shifts_df.copy()
    sh_end = pd.to_datetime(mutated_shifts["shift_end_utc"], utc=True)
    mutated_shifts.loc[sh_end > pd.Timestamp("2026-01-20T07:00:00+00:00"), "workload_score"] = 99.0

    mid_after_mut = predict_staff_demand(
        "ER", 8, role="nurse",
        issue_timestamp="2026-01-20T08:00:00+00:00",
        shift_history_df=mutated_shifts,
        hourly_occupancy_df=mutated_occ,
        model_dir=model_dir,
    )
    assert mid_after_mut["predicted_workload"] == mid_8h["predicted_workload"]
    assert mid_after_mut["predicted_available_staff"] == mid_8h["predicted_available_staff"]
    assert mid_after_mut["predicted_assignment_slots"] == mid_8h["predicted_assignment_slots"]
