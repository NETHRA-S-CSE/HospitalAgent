"""Automated Pytest suite for cumulative admission forecasting (STEP 7)."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from datasets.generate_data import HospitalGenerationConfig, generate_all_datasets
from intelligence.evaluation.admission_forecast_evaluation import evaluate_admission_models
from intelligence.forecasting.admission_forecast import (
    load_admission_forecast_bundle,
    postprocess_cumulative_matrix,
    predict_admission_demand,
    predict_hospital_admission_demand,
    reconcile_admission_and_request_matrices,
)
from intelligence.forecasting.bed_forecast import (
    InsufficientHistoryError,
    InvalidDepartmentError,
    InvalidOperationalInputError,
    MissingModelArtifactError,
    StaleOperationalInputError,
    UnsupportedHorizonError,
)
from intelligence.forecasting.feature_engineering import (
    FeatureEngineeringConfig,
    build_admission_forecast_dataset,
    run_preprocessing_pipeline,
)
from intelligence.forecasting.preprocessing import (
    SplitConfig,
    compute_chronological_boundaries,
    split_by_leakage_safe_boundaries,
)
from intelligence.forecasting.train_admission_model import train_admission_forecasting_models


def _make_manual_admission_fixture(hours: int = 12) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build a minimal deterministic two-department fixture with known cumulative sums."""
    start = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    occ_rows = []
    adm_rows = []
    rec_id = 1
    adm_seq = 1
    for dept_id, dept_code, cap in ((1, "ER", 4), (3, "ICU", 4)):
        for h in range(hours):
            ts = (start + timedelta(hours=h)).isoformat()
            admitted_cnt = 1 if dept_code == "ICU" else (1 + (h % 3))
            unmet_cnt = 1 if (dept_code == "ER" and h % 4 == 3) else 0
            occ_rows.append(
                {
                    "record_id": rec_id,
                    "timestamp": ts,
                    "department_id": dept_id,
                    "department_code": dept_code,
                    "total_capacity": cap,
                    "occupied_beds": 2,
                    "available_beds": 2,
                    "reserved_beds": 0,
                    "maintenance_beds": 0,
                    "admissions_count": admitted_cnt,
                    "discharges_count": 1,
                    "unmet_bed_demand": unmet_cnt,
                    "occupancy_rate_pct": 50.0,
                    "is_weekend": False,
                    "surge_active": bool(dept_code == "ER" and h == 5),
                }
            )
            rec_id += 1
            for k in range(admitted_cnt + unmet_cnt):
                is_unmet = k >= admitted_cnt
                adm_rows.append(
                    {
                        "admission_id": f"ADM-{adm_seq:05d}",
                        "patient_id": f"PAT-{adm_seq:05d}",
                        "department_id": dept_id,
                        "department_code": dept_code,
                        "bed_id": None if is_unmet else 1,
                        "bed_number": None if is_unmet else f"{dept_code}-101",
                        "priority_level": "urgent",
                        "is_emergency": bool(k == 0),
                        "admission_timestamp": ts,
                        "discharge_timestamp": None if is_unmet else (start + timedelta(hours=h + 2)).isoformat(),
                        "length_of_stay_hours": None if is_unmet else 2,
                        "waiting_time_mins": 10.0,
                        "status": "unmet_demand" if is_unmet else "discharged",
                        "unmet_bed_demand": is_unmet,
                    }
                )
                adm_seq += 1
    return pd.DataFrame(occ_rows), pd.DataFrame(adm_rows)


def test_manual_cumulative_targets_and_no_double_counting() -> None:
    """Verify cumulative interval targets (t, t+h], zero double-counting, and no leakage."""
    occ_df, adm_df = _make_manual_admission_fixture(hours=12)
    cfg = FeatureEngineeringConfig(
        hourly_horizons=(1, 3),
        hourly_lags=(1, 2),
        hourly_rolling_windows=(3,),
    )
    ds, meta = build_admission_forecast_dataset(occ_df, adm_df, config=cfg)

    er = ds[ds["department_code"] == "ER"].reset_index(drop=True)
    icu = ds[ds["department_code"] == "ICU"].reset_index(drop=True)

    # First valid row after lag=2 is h=2: ER admissions at h=3,4,5 are (1+(3%3)=1), (1+(4%3)=2), (1+(5%3)=3)
    row_h2 = er.iloc[0]
    assert row_h2["issue_timestamp"] == pd.Timestamp("2026-01-01T02:00:00+00:00")
    assert row_h2["target_cum_admissions_1h"] == 1
    assert row_h2["target_cum_admissions_3h"] == 1 + 2 + 3
    # At h=3 unmet=1, h=4 unmet=0, h=5 unmet=0 -> cumulative incoming requests = 6 + 1 = 7
    assert row_h2["target_cum_incoming_requests_3h"] == 7
    # Retrospective surge flag captures h=5 surge inside (2, 5], excluded from feature_names
    assert row_h2["target_surge_during_3h"] == 1
    assert "target_surge_during_3h" not in meta["feature_names"]
    assert row_h2["incoming_requests_count"] == row_h2["admissions_count"] + row_h2["unmet_bed_demand"]

    # ICU has constant 1 admission/hour regardless of ER surges
    assert icu.iloc[0]["target_cum_admissions_1h"] == 1
    assert icu.iloc[0]["target_cum_admissions_3h"] == 3


def test_monotonic_postprocessing_and_boundary_splits() -> None:
    """Cumulative predictions must be monotonic non-decreasing and respect split boundaries."""
    raw = {
        1: np.array([3.2, -0.4]),
        6: np.array([2.8, 4.1]),
        12: np.array([5.9, 3.7]),
        24: np.array([10.4, 8.2]),
    }
    exp_map, int_map = postprocess_cumulative_matrix(raw, [1, 6, 12, 24])
    assert (int_map[1] >= 0).all()
    assert (int_map[1] <= int_map[6]).all()
    assert (int_map[6] <= int_map[12]).all()
    assert (int_map[12] <= int_map[24]).all()
    assert pytest.approx(exp_map[6][0]) == 3.2
    assert pytest.approx(exp_map[12][1]) == 4.1

    occ_df, adm_df = _make_manual_admission_fixture(hours=24)
    cfg = FeatureEngineeringConfig(hourly_horizons=(1, 3), hourly_lags=(1, 2), hourly_rolling_windows=(3,))
    ds, meta = build_admission_forecast_dataset(occ_df, adm_df, config=cfg)
    bounds = compute_chronological_boundaries(occ_df["timestamp"], SplitConfig())
    tr, va, te, _ = split_by_leakage_safe_boundaries(
        ds, "issue_timestamp", tuple(meta["target_timestamp_columns"]), bounds
    )
    assert (pd.to_datetime(tr["target_timestamp_3h"], utc=True) < bounds.train_end_ts).all()
    assert (pd.to_datetime(va["target_timestamp_3h"], utc=True) < bounds.val_end_ts).all()
    assert (pd.to_datetime(te["issue_timestamp"], utc=True) >= bounds.val_end_ts).all()


@pytest.fixture(scope="module")
def trained_admission_fixture(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Train lightweight admission XGBoost & RF models once for module tests."""
    base = tmp_path_factory.mktemp("admission_forecast_suite")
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
    meta = train_admission_forecasting_models(
        processed_dir=proc_dir,
        model_dir=model_dir,
        candidates=fast_candidates,
        rf_n_estimators=10,
        rf_max_depth=5,
        seed=42,
        compare_dept_specific=True,
    )
    meta["preprocessing_config"] = {
        "hourly_horizons": [1, 6],
        "hourly_lags": [1, 3, 6],
        "hourly_rolling_windows": [3, 6],
    }
    (model_dir / "model_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Build hourly caller history including emergency_arrivals_count
    occ = raw_ds["bed_occupancy_history"].copy()
    adm = raw_ds["patient_admissions"].copy()
    adm["timestamp"] = adm["admission_timestamp"]
    adm["emg_int"] = adm["is_emergency"].astype(int)
    emg_agg = adm.groupby(["department_code", "timestamp"], as_index=False)["emg_int"].sum().rename(
        columns={"emg_int": "emergency_arrivals_count"}
    )
    caller_hist = occ.merge(emg_agg, on=["department_code", "timestamp"], how="left")
    caller_hist["emergency_arrivals_count"] = caller_hist["emergency_arrivals_count"].fillna(0).astype(int)

    return {
        "raw_dir": raw_dir,
        "proc_dir": proc_dir,
        "model_dir": model_dir,
        "eval_dir": eval_dir,
        "caller_hist": caller_hist,
    }


def test_admission_serialization_evaluation_and_reconciliation(trained_admission_fixture: dict) -> None:
    """Verify loading, evaluation, monotonic inference, JSON serialization, and hospital totals."""
    model_dir = trained_admission_fixture["model_dir"]
    meta, models = load_admission_forecast_bundle(model_dir=model_dir)
    assert len(models) > 0
    assert meta["forecast_horizons"] == [1, 6]

    summary = evaluate_admission_models(
        processed_dir=trained_admission_fixture["proc_dir"],
        model_dir=model_dir,
        raw_dir=trained_admission_fixture["raw_dir"],
        eval_dir=trained_admission_fixture["eval_dir"],
        generate_plots=False,
    )
    assert summary["test_observations"] > 0
    assert "mean_signed_error" in summary["results"]["cum_admissions"]["1"]["overall"]["XGBoost"]

    hist = trained_admission_fixture["caller_hist"]
    issue_ts = str(hist["timestamp"].max())
    tail_hist = hist.groupby("department_code", group_keys=False).tail(10).copy()

    # Check every department + cumulative monotonicity + capacity non-capping
    er_1h = predict_admission_demand("ER", 1, issue_timestamp=issue_ts, history_df=tail_hist, model_dir=model_dir)
    er_6h = predict_admission_demand("ER", 6, issue_timestamp=issue_ts, history_df=tail_hist, model_dir=model_dir)
    er_6h_repeat = predict_admission_demand("ER", 6, issue_timestamp=issue_ts, history_df=tail_hist, model_dir=model_dir)

    assert er_1h["predicted_admissions"] >= 0
    assert er_6h["predicted_admissions"] >= er_1h["predicted_admissions"]
    assert er_6h["predicted_incoming_requests"] >= er_6h["predicted_admissions"]
    assert er_6h["predicted_admissions"] == er_6h_repeat["predicted_admissions"]
    assert isinstance(json.dumps(er_6h), str)

    # Confirm cumulative forecast is NOT artificially capped at tiny caller bed capacity=2
    tiny_state = {
        "department_code": "ER",
        "total_capacity": 2,
        "occupied_beds": 1,
        "available_beds": 1,
        "reserved_beds": 0,
        "maintenance_beds": 0,
        "captured_at": issue_ts,
    }
    er_6h_tiny = predict_admission_demand(
        "ER", 6, issue_timestamp=issue_ts, history_df=tail_hist, operational_state=tiny_state, model_dir=model_dir
    )
    assert er_6h_tiny["predicted_admissions"] >= 2

    # Hospital-wide total equals sum of department totals
    hosp = predict_hospital_admission_demand(6, issue_timestamp=issue_ts, history_df=tail_hist, model_dir=model_dir)
    assert hosp["total_predicted_admissions"] == sum(
        v["predicted_admissions"] for v in hosp["by_department"].values()
    )
    assert hosp["total_predicted_incoming_requests"] == sum(
        v["predicted_incoming_requests"] for v in hosp["by_department"].values()
    )


def test_admission_error_handling(trained_admission_fixture: dict, tmp_path: Path) -> None:
    """Verify explicit exceptions for bad inputs, stale timestamps, missing history, and missing models."""
    hist = trained_admission_fixture["caller_hist"]
    issue_ts = str(hist["timestamp"].max())
    tail_hist = hist.groupby("department_code", group_keys=False).tail(10).copy()
    model_dir = trained_admission_fixture["model_dir"]

    with pytest.raises(InvalidDepartmentError):
        predict_admission_demand("ONCOLOGY", 1, issue_timestamp=issue_ts, history_df=tail_hist, model_dir=model_dir)

    with pytest.raises(UnsupportedHorizonError):
        predict_admission_demand("ER", 48, issue_timestamp=issue_ts, history_df=tail_hist, model_dir=model_dir)

    with pytest.raises(InvalidOperationalInputError):
        predict_admission_demand("ER", 1)

    with pytest.raises(InsufficientHistoryError):
        predict_admission_demand(
            "ER", 1, issue_timestamp=issue_ts, history_df=tail_hist[tail_hist["department_code"] == "ER"].tail(2), model_dir=model_dir
        )

    with pytest.raises(MissingModelArtifactError):
        predict_admission_demand(
            "ER", 1, issue_timestamp=issue_ts, history_df=tail_hist, model_dir=tmp_path / "no_models"
        )

    future_ts = (pd.Timestamp(issue_ts) + timedelta(hours=10)).isoformat()
    with pytest.raises(StaleOperationalInputError):
        predict_admission_demand("ER", 1, issue_timestamp=future_ts, history_df=tail_hist, model_dir=model_dir)


def test_admission_cohort_reconciliation_edge_cases_and_aggregation(
    trained_admission_fixture: dict,
) -> None:
    """Verify admissions <= incoming_requests both continuously and rounded across edge cases."""
    horizons = [1, 6, 12, 24]
    # Covers: raw admissions > raw requests (like SURG 2.2018 vs 1.9956), negatives, zero demand, fractional, non-monotonic
    raw_adm = {
        1: np.array([-0.5, 0.0, 1.49]),
        6: np.array([2.2018, 0.0, 2.51]),
        12: np.array([2.1000, 0.0, 2.40]),
        24: np.array([5.4000, 0.0, 4.90]),
    }
    raw_req = {
        1: np.array([0.4, -0.2, 1.40]),
        6: np.array([1.9956, 0.0, 2.49]),
        12: np.array([2.0500, 0.0, 2.55]),
        24: np.array([5.1000, 0.0, 4.80]),
    }
    exp_adm, int_adm, exp_req, int_req, adj_mask = reconcile_admission_and_request_matrices(
        raw_adm, raw_req, horizons
    )

    for idx in range(3):
        for i, h in enumerate(horizons):
            assert exp_adm[h][idx] >= 0.0
            assert exp_req[h][idx] >= 0.0
            assert int_adm[h][idx] >= 0
            assert int_req[h][idx] >= 0
            assert exp_adm[h][idx] <= exp_req[h][idx] + 1e-12
            assert int_adm[h][idx] <= int_req[h][idx]
            if i > 0:
                prev_h = horizons[i - 1]
                assert exp_adm[h][idx] >= exp_adm[prev_h][idx] - 1e-12
                assert exp_req[h][idx] >= exp_req[prev_h][idx] - 1e-12
                assert int_adm[h][idx] >= int_adm[prev_h][idx]
                assert int_req[h][idx] >= int_req[prev_h][idx]

    # Exact SURG-style fractional inversion at 6h (2.2018 > 1.9956) must reconcile cleanly
    assert bool(adj_mask[6][0]) is True
    assert pytest.approx(exp_req[6][0]) == 2.2018
    # Zero demand remains zero
    assert pytest.approx(exp_adm[24][1]) == 0.0
    assert pytest.approx(exp_req[24][1]) == 0.0
    assert int_req[24][1] == 0

    # End-to-end hospital reconciliation across all 5 departments on trained models
    hist = trained_admission_fixture["caller_hist"]
    issue_ts = str(hist["timestamp"].max())
    tail_hist = hist.groupby("department_code", group_keys=False).tail(10).copy()
    hosp_6h = predict_hospital_admission_demand(
        6, issue_timestamp=issue_ts, history_df=tail_hist, model_dir=trained_admission_fixture["model_dir"]
    )
    assert hosp_6h["total_expected_admissions"] <= hosp_6h["total_expected_incoming_requests"] + 1e-9
    assert hosp_6h["total_predicted_admissions"] <= hosp_6h["total_predicted_incoming_requests"]
    assert pytest.approx(hosp_6h["total_expected_overflow"], abs=1e-4) == round(
        hosp_6h["total_expected_incoming_requests"] - hosp_6h["total_expected_admissions"], 4
    )
    for dept_out in hosp_6h["by_department"].values():
        assert dept_out["expected_admissions"] >= 0.0
        assert dept_out["expected_incoming_requests"] >= dept_out["expected_admissions"]
        assert dept_out["predicted_incoming_requests"] >= dept_out["predicted_admissions"]
        assert dept_out["expected_overflow"] >= 0.0
