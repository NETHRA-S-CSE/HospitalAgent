"""Automated tests for bed demand model training, serialization, and inference (STEP 6)."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import pandas as pd
import pytest

from datasets.generate_data import HospitalGenerationConfig, generate_all_datasets
from intelligence.evaluation.bed_forecast_evaluation import evaluate_bed_models
from intelligence.forecasting.bed_forecast import (
    InvalidCapacityError,
    InvalidDepartmentError,
    InvalidOperationalInputError,
    InsufficientHistoryError,
    MissingModelArtifactError,
    StaleOperationalInputError,
    UnsupportedHorizonError,
    forecast_bed_demand,
    load_bed_forecast_bundle,
    predict_bed_demand,
)
from intelligence.forecasting.feature_engineering import (
    FeatureEngineeringConfig,
    run_preprocessing_pipeline,
)
from intelligence.forecasting.train_bed_model import train_bed_forecasting_models


@pytest.fixture(scope="module")
def trained_fixture(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path | pd.DataFrame]:
    """Train lightweight XGBoost & RF bed models once per test module."""
    base = tmp_path_factory.mktemp("bed_forecast_suite")
    raw_dir = base / "raw"
    proc_dir = base / "processed"
    model_dir = base / "models"
    eval_dir = base / "eval"

    gen_cfg = HospitalGenerationConfig(
        seed=42,
        days=25,
        start_date="2026-01-01",
        department_capacities={"ER": 8, "MED": 12, "ICU": 5, "SURG": 6, "PED": 6},
    )
    raw_ds = generate_all_datasets(config=gen_cfg, output_dir=raw_dir)

    feat_cfg = FeatureEngineeringConfig(
        hourly_horizons=(1, 6),
        hourly_lags=(1, 3, 6),
        hourly_rolling_windows=(3, 6),
        daily_lags=(1, 3),
        daily_rolling_windows=(3,),
    )
    run_preprocessing_pipeline(raw_dir=raw_dir, processed_dir=proc_dir, config=feat_cfg)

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
    meta = train_bed_forecasting_models(
        processed_dir=proc_dir,
        model_dir=model_dir,
        candidates=fast_candidates,
        rf_n_estimators=10,
        rf_max_depth=5,
        seed=42,
    )
    # Sync preprocessing_config in model metadata to match fast fixture lags/windows
    meta["preprocessing_config"] = {
        "hourly_horizons": [1, 6],
        "hourly_lags": [1, 3, 6],
        "hourly_rolling_windows": [3, 6],
    }
    (model_dir / "model_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "raw_dir": raw_dir,
        "proc_dir": proc_dir,
        "model_dir": model_dir,
        "eval_dir": eval_dir,
        "occ_history": raw_ds["bed_occupancy_history"],
    }


def _caller_history_and_state(
    occ_df: pd.DataFrame,
    dept_code: str,
    steps: int = 10,
    custom_capacity: int | None = None,
) -> tuple[pd.DataFrame, dict, str]:
    dept_hist = occ_df[occ_df["department_code"] == dept_code].tail(steps).copy()
    last = dept_hist.iloc[-1]
    issue_ts = str(last["timestamp"])
    cap = custom_capacity if custom_capacity is not None else int(last["total_capacity"])
    occ = min(int(last["occupied_beds"]), cap)
    res = min(int(last["reserved_beds"]), max(0, cap - occ))
    maint = min(int(last["maintenance_beds"]), max(0, cap - occ - res))
    avail = cap - occ - res - maint
    state = {
        "department_code": dept_code,
        "total_capacity": cap,
        "occupied_beds": occ,
        "available_beds": avail,
        "reserved_beds": res,
        "maintenance_beds": maint,
        "captured_at": issue_ts,
        "admissions_count": int(last["admissions_count"]),
        "discharges_count": int(last["discharges_count"]),
        "unmet_bed_demand": int(last["unmet_bed_demand"]),
        "surge_active": bool(last["surge_active"]),
    }
    return dept_hist, state, issue_ts


def test_model_serialization_and_evaluation_outputs(trained_fixture: dict) -> None:
    """Saved models load without retraining and evaluate cleanly on held-out test split."""
    model_dir = trained_fixture["model_dir"]
    meta, models = load_bed_forecast_bundle(model_dir=model_dir)
    assert ("occupied_beds", 1) in models
    assert ("unmet_bed_demand", 6) in models
    assert meta["forecast_horizons"] == [1, 6]

    summary = evaluate_bed_models(
        processed_dir=trained_fixture["proc_dir"],
        model_dir=model_dir,
        raw_dir=trained_fixture["raw_dir"],
        eval_dir=trained_fixture["eval_dir"],
        generate_plots=False,
    )
    assert summary["test_observations"] > 0
    assert "Persistence" in summary["results"]["occupied_beds"]["1"]["overall"]
    assert "XGBoost" in summary["results"]["occupied_beds"]["1"]["overall"]


def test_valid_inference_all_departments_horizons_and_json_serializable(trained_fixture: dict) -> None:
    """Inference produces valid, bounded, deterministic, JSON-serializable predictions."""
    occ_df = trained_fixture["occ_history"]
    model_dir = trained_fixture["model_dir"]

    for dept in ("ER", "MED", "ICU", "SURG", "PED"):
        hist, state, issue_ts = _caller_history_and_state(occ_df, dept)
        for h in (1, 6):
            res_1 = forecast_bed_demand(dept, h, state, hist, issue_ts, model_dir=model_dir)
            res_2 = predict_bed_demand(
                dept,
                h,
                operational_state=state,
                history_df=hist,
                issue_timestamp=issue_ts,
                model_dir=model_dir,
            )
            assert res_1["department_code"] == dept
            assert res_1["forecast_hours"] == h
            assert 0 <= res_1["predicted_occupied_beds"] <= state["total_capacity"]
            assert res_1["predicted_unmet_bed_demand"] >= 0
            assert res_1["data_source"] == "intelligence"
            assert res_1["synthetic_only"] is True
            assert res_1["is_clinically_validated"] is False

            # Determinism across repeated calls
            assert res_1["predicted_occupied_beds"] == res_2["predicted_occupied_beds"]
            assert res_1["predicted_unmet_bed_demand"] == res_2["predicted_unmet_bed_demand"]

            # JSON serializable
            encoded = json.dumps(res_1)
            assert isinstance(encoded, str)


def test_caller_supplied_capacity_overrides_synthetic_training_capacity(
    trained_fixture: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Inference must honor caller capacity and never read raw synthetic CSVs."""
    # Block any accidental raw CSV read during inference
    def _fail_read_csv(*args, **kwargs):  # pragma: no cover
        raise AssertionError("Inference must not read CSV files as live state.")

    monkeypatch.setattr(pd, "read_csv", _fail_read_csv)

    occ_df = trained_fixture["occ_history"]
    hist, state, issue_ts = _caller_history_and_state(occ_df, "ICU", custom_capacity=3)
    res = forecast_bed_demand(
        "ICU", 6, state, hist, issue_ts, model_dir=trained_fixture["model_dir"]
    )
    assert res["total_capacity"] == 3
    assert 0 <= res["predicted_occupied_beds"] <= 3


def test_future_rows_in_history_do_not_leak_into_inference(trained_fixture: dict) -> None:
    """Appending future timestamps after issue_timestamp must leave forecasts identical."""
    occ_df = trained_fixture["occ_history"]
    hist, state, issue_ts = _caller_history_and_state(occ_df, "ER", steps=10)

    baseline = forecast_bed_demand(
        "ER", 1, state, hist, issue_ts, model_dir=trained_fixture["model_dir"]
    )

    future_ts = (pd.Timestamp(issue_ts) + pd.Timedelta(hours=1)).isoformat()
    future_row = hist.iloc[[-1]].copy()
    future_row["timestamp"] = future_ts
    future_row["occupied_beds"] = 0
    future_row["unmet_bed_demand"] = 99
    hist_with_future = pd.concat([hist, future_row], ignore_index=True)

    with_future = forecast_bed_demand(
        "ER", 1, state, hist_with_future, issue_ts, model_dir=trained_fixture["model_dir"]
    )
    assert baseline["raw_predicted_occupied_beds"] == with_future["raw_predicted_occupied_beds"]
    assert baseline["raw_predicted_unmet_bed_demand"] == with_future["raw_predicted_unmet_bed_demand"]


def test_error_handling_for_invalid_inputs_and_missing_models(
    trained_fixture: dict, tmp_path: Path
) -> None:
    """Verify explicit exceptions for bad departments, horizons, capacities, stale data, and missing models."""
    occ_df = trained_fixture["occ_history"]
    hist, state, issue_ts = _caller_history_and_state(occ_df, "ER")
    model_dir = trained_fixture["model_dir"]

    with pytest.raises(InvalidDepartmentError):
        forecast_bed_demand("CARDIOLOGY", 1, state, hist, issue_ts, model_dir=model_dir)

    with pytest.raises(UnsupportedHorizonError):
        forecast_bed_demand("ER", 48, state, hist, issue_ts, model_dir=model_dir)

    with pytest.raises(MissingModelArtifactError):
        forecast_bed_demand("ER", 1, state, hist, issue_ts, model_dir=tmp_path / "missing_models")

    with pytest.raises(InsufficientHistoryError):
        forecast_bed_demand("ER", 1, state, hist.tail(2), issue_ts, model_dir=model_dir)

    with pytest.raises(InvalidOperationalInputError):
        predict_bed_demand("ER", 1)

    bad_cap_state = {**state, "available_beds": state["available_beds"] + 5}
    with pytest.raises(InvalidCapacityError):
        forecast_bed_demand("ER", 1, bad_cap_state, hist, issue_ts, model_dir=model_dir)

    stale_ts = (pd.Timestamp(issue_ts) - timedelta(hours=5)).isoformat()
    stale_state = {**state, "captured_at": stale_ts}
    with pytest.raises(StaleOperationalInputError):
        forecast_bed_demand("ER", 1, stale_state, hist, issue_ts, model_dir=model_dir)
