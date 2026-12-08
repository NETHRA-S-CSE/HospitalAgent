"""Automated Pytest suite for cumulative inventory demand forecasting (STEP 9)."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import pandas as pd
import pytest

from datasets.generate_data import HospitalGenerationConfig, generate_all_datasets
from intelligence.evaluation.inventory_forecast_evaluation import evaluate_inventory_models
from intelligence.forecasting.bed_forecast import (
    InsufficientHistoryError,
    InvalidDepartmentError,
    InvalidOperationalInputError,
    MissingModelArtifactError,
    StaleOperationalInputError,
    UnsupportedHorizonError,
)
from intelligence.forecasting.feature_engineering import (
    build_inventory_cumulative_dataset,
    prepare_inventory_cumulative_datasets,
)
from intelligence.forecasting.inventory_forecast import (
    InvalidInventoryPolicyError,
    InvalidInventoryUnitError,
    InvalidSKUError,
    assess_inventory_stock,
    load_inventory_forecast_bundle,
    predict_hospital_inventory_demand,
    predict_inventory_demand,
)
from intelligence.forecasting.preprocessing import SplitConfig
from intelligence.forecasting.train_inventory_model import train_inventory_forecasting_models


def _make_manual_inventory_fixture(days: int = 10) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build a minimal deterministic inventory fixture with exact stock conservation."""
    start = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    items_df = pd.DataFrame(
        [
            {"id": 1, "sku": "SUP-GLV-001", "name": "Gloves", "category": "ppe", "quantity": 100, "reorder_threshold": 40, "unit": "boxes"},
            {"id": 4, "sku": "SUP-IVF-004", "name": "Saline", "category": "iv_fluids", "quantity": 80, "reorder_threshold": 30, "unit": "bags"},
        ]
    )
    cons_rows = []
    occ_rows = []
    adm_rows = []
    rec = 1
    occ_seq = 1
    adm_seq = 1

    for d_idx in range(days):
        day_dt = start + timedelta(days=d_idx)
        day_str = day_dt.strftime("%Y-%m-%d")
        for dept_id, dept_code in ((1, "ER"), (3, "ICU")):
            # One hourly bucket per day at 00:00Z + daily admission
            occ_rows.append(
                {
                    "record_id": occ_seq,
                    "timestamp": day_dt.isoformat(),
                    "department_id": dept_id,
                    "department_code": dept_code,
                    "total_capacity": 10,
                    "occupied_beds": 5,
                    "available_beds": 5,
                    "reserved_beds": 0,
                    "maintenance_beds": 0,
                    "admissions_count": 1,
                    "discharges_count": 1,
                    "unmet_bed_demand": 0,
                    "occupancy_rate_pct": 50.0,
                    "is_weekend": False,
                    "surge_active": bool(dept_code == "ER" and d_idx == 4),
                }
            )
            occ_seq += 1
            adm_rows.append(
                {
                    "admission_id": f"ADM-{adm_seq:04d}",
                    "patient_id": f"PAT-{adm_seq:04d}",
                    "department_id": dept_id,
                    "department_code": dept_code,
                    "bed_id": 1,
                    "bed_number": f"{dept_code}-101",
                    "priority_level": "urgent",
                    "is_emergency": True,
                    "admission_timestamp": day_dt.isoformat(),
                    "discharge_timestamp": (day_dt + timedelta(hours=2)).isoformat(),
                    "length_of_stay_hours": 2,
                    "waiting_time_mins": 5.0,
                    "status": "discharged",
                    "unmet_bed_demand": False,
                }
            )
            adm_seq += 1

        # Deterministic SKU consumption
        for sku, unit, item_id in (("SUP-GLV-001", "boxes", 1), ("SUP-IVF-004", "bags", 4)):
            for dept_id, dept_code in ((1, "ER"), (3, "ICU")):
                consumed = (d_idx + 1) if (sku == "SUP-GLV-001" and dept_code == "ER") else 2
                opening = 500
                closing = opening - consumed
                cons_rows.append(
                    {
                        "consumption_id": rec,
                        "date": day_str,
                        "inventory_item_id": item_id,
                        "sku": sku,
                        "department_id": dept_id,
                        "department_code": dept_code,
                        "opening_stock": opening,
                        "quantity_consumed": consumed,
                        "restocked_quantity": 0,
                        "closing_stock": closing,
                        "unit": unit,
                        "reorder_triggered": False,
                    }
                )
                rec += 1

    return pd.DataFrame(cons_rows), items_df, pd.DataFrame(occ_rows), pd.DataFrame(adm_rows)


def test_manual_cumulative_consumption_and_isolation() -> None:
    """Verify exact cumulative consumption sums, lags, unit preservation, and SKU/dept isolation."""
    cons_df, items_df, occ_df, adm_df = _make_manual_inventory_fixture(days=10)
    ds, meta = build_inventory_cumulative_dataset(
        inv_consumption_df=cons_df,
        inv_items_df=items_df,
        bed_occupancy_df=occ_df,
        patient_admissions_df=adm_df,
        horizons_days=(1, 3),
        daily_lags=(1, 2),
        daily_rolling_windows=(2,),
    )
    er_glv = ds[(ds["sku"] == "SUP-GLV-001") & (ds["department_code"] == "ER")].reset_index(drop=True)
    icu_glv = ds[(ds["sku"] == "SUP-GLV-001") & (ds["department_code"] == "ICU")].reset_index(drop=True)

    # First row after lag=2 is d_idx=2 (consumed=3, lag1=2, lag2=1); next 3 days = 4+5+6=15
    row0 = er_glv.iloc[0]
    assert row0["quantity_consumed"] == 3
    assert row0["quantity_consumed_lag_1d"] == 2
    assert row0["quantity_consumed_lag_2d"] == 1
    assert row0["target_cum_consumed_1d"] == 4
    assert row0["target_cum_consumed_3d"] == 4 + 5 + 6
    assert row0["target_surge_during_3d"] == 1
    assert "target_surge_during_3d" not in meta["feature_names"]
    assert row0["unit"] == "boxes"

    # ICU gloves stayed flat at 2/day -> 3d cumulative = 6
    assert icu_glv.iloc[0]["target_cum_consumed_3d"] == 6


def test_stock_assessment_replenishment_and_early_stockout() -> None:
    """Confirmed replenishment arriving on day 5 must never conceal an earlier day-1/3 stockout."""
    preds_by_h = {1: 12, 3: 32, 7: 70}

    # Case 1: Sufficient stock, no policy
    ok = assess_inventory_stock(
        current_stock=200,
        predicted_consumption=70,
        forecast_days=7,
        reorder_threshold=80,
        issue_timestamp="2026-01-10T00:00:00+00:00",
        predictions_by_horizon=preds_by_h,
        inventory_policy=None,
    )
    assert ok["projected_stock_balance"] == 130
    assert ok["projected_available_stock"] == 130
    assert ok["expected_uncovered_consumption"] == 0
    assert ok["reorder_required"] is False
    assert ok["projected_stock_depletion"] is False
    assert ok["recommended_replenishment_quantity"] is None
    assert ok["inventory_policy_status"] == "policy_not_configured"

    # Case 2: Early stockout on day 1 (10 < 12), late delivery +100 on day 5
    late_delivery = assess_inventory_stock(
        current_stock=10,
        predicted_consumption=70,
        forecast_days=7,
        reorder_threshold=30,
        issue_timestamp="2026-01-10T00:00:00+00:00",
        predictions_by_horizon=preds_by_h,
        confirmed_replenishments=[{"arrival_day": 5, "quantity": 100}],
        inventory_policy={"target_stock_level": 120, "safety_stock": 20},
    )
    assert late_delivery["no_replenishment_projected_balance"] == -60
    assert late_delivery["no_replenishment_projected_available"] == 0
    assert late_delivery["no_replenishment_uncovered_consumption"] == 60
    assert late_delivery["projected_stock_balance"] == 40
    assert late_delivery["earlier_stockout_before_replenishment"] is True
    assert late_delivery["earliest_stockout_horizon_days"] == 1
    assert late_delivery["projected_stock_depletion"] is True
    assert late_delivery["reorder_required"] is True
    assert late_delivery["inventory_policy_status"] == "configured_by_caller"
    assert late_delivery["recommended_replenishment_quantity"] == (120 + 20) - 40


@pytest.fixture(scope="module")
def trained_inventory_fixture(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Train lightweight inventory XGBoost & RF models once per test module."""
    base = tmp_path_factory.mktemp("inventory_forecast_suite")
    raw_dir = base / "raw"
    proc_dir = base / "processed"
    model_dir = base / "models"
    eval_dir = base / "eval"

    gen_cfg = HospitalGenerationConfig(
        seed=42,
        days=60,
        start_date="2026-01-01",
        department_capacities={"ER": 8, "MED": 12, "ICU": 5, "SURG": 6, "PED": 6},
    )
    raw_ds = generate_all_datasets(config=gen_cfg, output_dir=raw_dir)
    prepare_inventory_cumulative_datasets(
        raw_dir=raw_dir,
        processed_dir=proc_dir,
        split_config=SplitConfig(train_ratio=0.50, validation_ratio=0.25, test_ratio=0.25),
        horizons_days=(1, 3, 7),
        daily_lags=(1, 3, 7),
        daily_rolling_windows=(3, 7),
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
    train_inventory_forecasting_models(
        processed_dir=proc_dir,
        model_dir=model_dir,
        candidates=fast_candidates,
        rf_n_estimators=10,
        rf_max_depth=5,
        seed=42,
        compare_grouped_archs=False,
    )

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
        "cons_hist": raw_ds["inventory_consumption_history"],
        "occ_hist": occ,
    }


def test_inventory_inference_evaluation_and_reconciliation(trained_inventory_fixture: dict) -> None:
    """Verify loading, evaluation, monotonic predictions, non-capping, and hospital totals."""
    model_dir = trained_inventory_fixture["model_dir"]
    meta, models = load_inventory_forecast_bundle(model_dir=model_dir)
    assert (7, "POOLED") in models
    assert meta["forecast_horizons"] == [1, 3, 7]

    summary = evaluate_inventory_models(
        processed_dir=trained_inventory_fixture["proc_dir"],
        model_dir=model_dir,
        raw_dir=trained_inventory_fixture["raw_dir"],
        eval_dir=trained_inventory_fixture["eval_dir"],
        generate_plots=False,
    )
    assert summary["test_observations"] > 0
    assert "Historical7dAverage" in summary["results"]["by_horizon"]["7"]["scale_normalized_overall"]

    cons_df = trained_inventory_fixture["cons_hist"]
    occ_df = trained_inventory_fixture["occ_hist"]
    issue_ts = str(cons_df["date"].max())

    r1 = predict_inventory_demand(
        "SUP-GLV-001", "ER", 1,
        issue_timestamp=issue_ts,
        consumption_history_df=cons_df,
        occupancy_history_df=occ_df,
        current_stock=5,
        reorder_threshold=250,
        model_dir=model_dir,
    )
    r7 = predict_inventory_demand(
        "SUP-GLV-001", "ER", 7,
        issue_timestamp=issue_ts,
        consumption_history_df=cons_df,
        occupancy_history_df=occ_df,
        current_stock=5,
        reorder_threshold=250,
        model_dir=model_dir,
    )
    r7_repeat = predict_inventory_demand(
        "SUP-GLV-001", "ER", 7,
        issue_timestamp=issue_ts,
        consumption_history_df=cons_df,
        occupancy_history_df=occ_df,
        current_stock=5,
        reorder_threshold=250,
        model_dir=model_dir,
    )
    assert r1["predicted_consumption"] >= 0
    assert r7["predicted_consumption"] >= r1["predicted_consumption"]
    # Must NOT cap forecast consumption at current_stock=5
    assert r7["predicted_consumption"] > 5
    assert r7["projected_available_stock"] == 0
    assert r7["expected_uncovered_consumption"] == r7["predicted_consumption"] - 5
    assert r7["predicted_consumption"] == r7_repeat["predicted_consumption"]
    assert isinstance(json.dumps(r7), str)

    # Hospital-wide reconciliation for one SKU
    hosp = predict_hospital_inventory_demand(
        "SUP-GLV-001", 7,
        issue_timestamp=issue_ts,
        consumption_history_df=cons_df,
        occupancy_history_df=occ_df,
        current_hospital_stock=600,
        reorder_threshold=250,
        model_dir=model_dir,
    )
    assert hosp["total_predicted_consumption"] == sum(
        v["predicted_consumption"] for v in hosp["by_department"].values()
    )


def test_inventory_leakage_and_error_handling(trained_inventory_fixture: dict, tmp_path: Path) -> None:
    """Verify future rows cannot leak and invalid inputs raise explicit errors."""
    cons_df = trained_inventory_fixture["cons_hist"]
    occ_df = trained_inventory_fixture["occ_hist"]
    model_dir = trained_inventory_fixture["model_dir"]
    issue_ts = str(cons_df["date"].max())

    base = predict_inventory_demand(
        "SUP-SYR-003", "ICU", 3,
        issue_timestamp=issue_ts,
        consumption_history_df=cons_df,
        occupancy_history_df=occ_df,
        current_stock=300,
        reorder_threshold=100,
        model_dir=model_dir,
    )

    # Add corrupted future consumption after issue_date -> must be ignored
    future_date = (pd.Timestamp(issue_ts, tz="UTC") + timedelta(days=1)).strftime("%Y-%m-%d")
    fut_rows = cons_df[cons_df["date"] == issue_ts].copy()
    fut_rows["date"] = future_date
    fut_rows["quantity_consumed"] = 9999
    with_future = predict_inventory_demand(
        "SUP-SYR-003", "ICU", 3,
        issue_timestamp=issue_ts,
        consumption_history_df=pd.concat([cons_df, fut_rows], ignore_index=True),
        occupancy_history_df=occ_df,
        current_stock=300,
        reorder_threshold=100,
        model_dir=model_dir,
    )
    assert base["predicted_consumption"] == with_future["predicted_consumption"]

    with pytest.raises(InvalidSKUError):
        predict_inventory_demand("SUP-FAKE-999", "ER", 1, issue_timestamp=issue_ts, consumption_history_df=cons_df, occupancy_history_df=occ_df, current_stock=10, reorder_threshold=5, model_dir=model_dir)

    with pytest.raises(InvalidDepartmentError):
        predict_inventory_demand("SUP-GLV-001", "DENTAL", 1, issue_timestamp=issue_ts, consumption_history_df=cons_df, occupancy_history_df=occ_df, current_stock=10, reorder_threshold=5, model_dir=model_dir)

    with pytest.raises(UnsupportedHorizonError):
        predict_inventory_demand("SUP-GLV-001", "ER", 14, issue_timestamp=issue_ts, consumption_history_df=cons_df, occupancy_history_df=occ_df, current_stock=10, reorder_threshold=5, model_dir=model_dir)

    with pytest.raises(InvalidInventoryUnitError):
        predict_inventory_demand("SUP-GLV-001", "ER", 1, issue_timestamp=issue_ts, consumption_history_df=cons_df, occupancy_history_df=occ_df, current_stock=10, reorder_threshold=5, unit="liters", model_dir=model_dir)

    with pytest.raises(InsufficientHistoryError):
        predict_inventory_demand("SUP-GLV-001", "ER", 1, issue_timestamp=issue_ts, consumption_history_df=cons_df.head(4), occupancy_history_df=occ_df, current_stock=10, reorder_threshold=5, model_dir=model_dir)

    with pytest.raises(MissingModelArtifactError):
        predict_inventory_demand("SUP-GLV-001", "ER", 1, issue_timestamp=issue_ts, consumption_history_df=cons_df, occupancy_history_df=occ_df, current_stock=10, reorder_threshold=5, model_dir=tmp_path / "missing")

    with pytest.raises(InvalidOperationalInputError):
        predict_inventory_demand("SUP-GLV-001", "ER", 1)

    with pytest.raises(InvalidInventoryPolicyError):
        predict_inventory_demand("SUP-GLV-001", "ER", 1, issue_timestamp=issue_ts, consumption_history_df=cons_df, occupancy_history_df=occ_df, current_stock=10, reorder_threshold=5, inventory_policy={"safety_stock": 10}, model_dir=model_dir)

    with pytest.raises(StaleOperationalInputError):
        predict_inventory_demand("SUP-GLV-001", "ER", 1, issue_timestamp="2026-05-01", consumption_history_df=cons_df, occupancy_history_df=occ_df, current_stock=10, reorder_threshold=5, model_dir=model_dir)
