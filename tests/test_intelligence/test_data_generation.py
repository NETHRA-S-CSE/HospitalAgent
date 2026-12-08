"""Automated tests for synthetic hospital dataset generation (STEP 4)."""

from pathlib import Path

import pandas as pd
import pytest

from datasets.generate_data import (
    HospitalGenerationConfig,
    generate_all_datasets,
)


@pytest.fixture
def small_config() -> HospitalGenerationConfig:
    """Fast synthetic configuration for automated testing."""
    return HospitalGenerationConfig(
        seed=123,
        days=7,
        start_date="2026-01-01",
        department_capacities={"ER": 4, "MED": 8, "ICU": 3, "SURG": 5, "PED": 4},
        emergency_surge_prob_per_day=0.25,
    )


def test_reproducibility_identical_seed(
    tmp_path: Path, small_config: HospitalGenerationConfig
) -> None:
    """Identical seed and config must produce byte-identical DataFrames."""
    run_a = generate_all_datasets(config=small_config, output_dir=tmp_path / "run_a")
    run_b = generate_all_datasets(config=small_config, output_dir=tmp_path / "run_b")

    assert set(run_a.keys()) == set(run_b.keys())
    for name in run_a:
        pd.testing.assert_frame_equal(run_a[name], run_b[name])


def test_different_seed_changes_output(
    tmp_path: Path, small_config: HospitalGenerationConfig
) -> None:
    """Different seeds must generate distinct synthetic patient and demand data."""
    alt_config = HospitalGenerationConfig(
        seed=999,
        days=small_config.days,
        start_date=small_config.start_date,
        department_capacities=small_config.department_capacities,
    )
    run_a = generate_all_datasets(config=small_config, output_dir=tmp_path / "seed_123")
    run_b = generate_all_datasets(config=alt_config, output_dir=tmp_path / "seed_999")

    assert not run_a["patients"]["synthetic_name"].equals(
        run_b["patients"]["synthetic_name"]
    )


def test_required_columns_unique_ids_and_foreign_keys(
    tmp_path: Path, small_config: HospitalGenerationConfig
) -> None:
    """All datasets must contain required columns, unique PKs, and valid FKs."""
    ds = generate_all_datasets(config=small_config, output_dir=tmp_path)

    expected_tables = {
        "departments",
        "beds",
        "patients",
        "patient_admissions",
        "bed_occupancy_history",
        "staff_members",
        "staff_shift_history",
        "equipment_items",
        "equipment_availability_history",
        "inventory_items",
        "inventory_consumption_history",
        "emergency_demand_history",
        "waiting_time_observations",
    }
    assert expected_tables == set(ds.keys())
    for name in expected_tables:
        assert (tmp_path / f"{name}.csv").exists()

    depts = ds["departments"]
    beds = ds["beds"]
    patients = ds["patients"]
    admissions = ds["patient_admissions"]
    staff = ds["staff_members"]
    shifts = ds["staff_shift_history"]
    equipment = ds["equipment_items"]
    eq_hist = ds["equipment_availability_history"]
    inventory = ds["inventory_items"]
    inv_hist = ds["inventory_consumption_history"]
    waiting = ds["waiting_time_observations"]

    assert set(depts["code"]) == {"ER", "MED", "ICU", "SURG", "PED"}
    assert depts["id"].is_unique and depts["code"].is_unique
    assert beds["id"].is_unique and beds["bed_number"].is_unique
    assert patients["patient_id"].is_unique
    assert admissions["admission_id"].is_unique
    assert staff["id"].is_unique and staff["employee_code"].is_unique
    assert equipment["id"].is_unique and equipment["asset_tag"].is_unique
    assert inventory["id"].is_unique and inventory["sku"].is_unique

    dept_ids = set(depts["id"])
    assert set(beds["department_id"]).issubset(dept_ids)
    assert set(staff["department_id"]).issubset(dept_ids)
    assert set(equipment["department_id"]).issubset(dept_ids)
    assert set(admissions["patient_id"]).issubset(set(patients["patient_id"]))
    assert set(shifts["staff_id"]).issubset(set(staff["id"]))
    assert set(eq_hist["equipment_id"]).issubset(set(equipment["id"]))
    assert set(inv_hist["sku"]).issubset(set(inventory["sku"]))
    if not waiting.empty:
        assert set(waiting["admission_id"]).issubset(set(admissions["admission_id"]))


def test_bed_capacity_and_admission_occupancy_consistency(
    tmp_path: Path, small_config: HospitalGenerationConfig
) -> None:
    """Hourly occupied_beds must never exceed capacity and must match active admissions."""
    ds = generate_all_datasets(config=small_config, output_dir=tmp_path)
    occ = ds["bed_occupancy_history"]
    admissions = ds["patient_admissions"]

    # Non-negative counts and exact capacity sum
    for col in (
        "total_capacity",
        "occupied_beds",
        "available_beds",
        "reserved_beds",
        "maintenance_beds",
        "admissions_count",
        "discharges_count",
        "unmet_bed_demand",
    ):
        assert (occ[col] >= 0).all()

    accounted = (
        occ["occupied_beds"]
        + occ["available_beds"]
        + occ["reserved_beds"]
        + occ["maintenance_beds"]
    )
    assert (accounted == occ["total_capacity"]).all()
    assert (occ["occupied_beds"] <= occ["total_capacity"]).all()

    # Validate admission timestamps and exact match against occupancy history
    admitted = admissions[~admissions["unmet_bed_demand"]].copy()
    adm_ts = pd.to_datetime(admitted["admission_timestamp"], utc=True)
    dis_ts = pd.to_datetime(admitted["discharge_timestamp"], utc=True)
    assert (dis_ts > adm_ts).all()

    unmet = admissions[admissions["unmet_bed_demand"]]
    assert unmet["bed_id"].isna().all()
    assert (unmet["status"] == "unmet_demand").all()

    # Cross-check hourly occupancy count directly from admission intervals
    sample_occ = occ.iloc[::10]
    for row in sample_occ.itertuples(index=False):
        t = pd.Timestamp(row.timestamp)
        dept_mask = admitted["department_code"] == row.department_code
        active_cnt = int(((adm_ts <= t) & (t < dis_ts) & dept_mask).sum())
        assert active_cnt == row.occupied_beds


def test_staff_shifts_equipment_and_inventory_invariants(
    tmp_path: Path, small_config: HospitalGenerationConfig
) -> None:
    """Verify shift durations, equipment maintenance, inventory conservation, and vocabularies."""
    ds = generate_all_datasets(config=small_config, output_dir=tmp_path)
    beds = ds["beds"]
    staff = ds["staff_members"]
    shifts = ds["staff_shift_history"]
    equipment = ds["equipment_items"]
    eq_hist = ds["equipment_availability_history"]
    inventory = ds["inventory_items"]
    inv_hist = ds["inventory_consumption_history"]

    # Compatible with Member 3 status/shift vocabularies
    assert set(beds["status"]).issubset({"available", "occupied", "reserved", "maintenance"})
    assert set(staff["role"]).issubset({"doctor", "nurse", "support"})
    assert set(staff["shift"]).issubset({"day", "evening", "night"})
    assert set(staff["availability_status"]).issubset(
        {"available", "on_duty", "busy", "off_duty", "on_leave"}
    )
    assert set(equipment["status"]).issubset(
        {"available", "in_use", "maintenance", "reserved"}
    )

    # Shift duration and workload invariants
    assert (shifts["shift_duration_hours"] == 8).all()
    durations = pd.to_datetime(shifts["shift_end_utc"]) - pd.to_datetime(
        shifts["shift_start_utc"]
    )
    assert (durations == pd.Timedelta(hours=8)).all()
    assert ((shifts["workload_score"] >= 0.0) & (shifts["workload_score"] <= 100.0)).all()
    assert (shifts.loc[shifts["is_absent"], "workload_score"] == 0.0).all()

    # Equipment maintenance consistency
    maint = eq_hist[eq_hist["status"] == "maintenance"]
    assert (~maint["is_available_for_use"]).all()
    assert (maint["utilization_pct"] == 0.0).all()

    # Inventory conservation and final quantity match
    assert (inv_hist["quantity_consumed"] >= 0).all()
    assert (inv_hist["closing_stock"] >= 0).all()
    expected_close = (
        inv_hist["opening_stock"]
        + inv_hist["restocked_quantity"]
        - inv_hist["quantity_consumed"]
    )
    assert (inv_hist["closing_stock"] == expected_close).all()

    last_day = inv_hist["date"].max()
    final_close = (
        inv_hist[inv_hist["date"] == last_day]
        .groupby("sku", as_index=False)["closing_stock"]
        .last()
    )
    merged = inventory.merge(final_close, on="sku", how="inner")
    assert (merged["quantity"] == merged["closing_stock"]).all()
