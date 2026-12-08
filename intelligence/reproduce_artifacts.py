"""Idempotent Member 2 data, preprocessing, and model-artifact reproducibility CLI (STEP 14).

Verifies prerequisites and regenerates any missing synthetic datasets, processed
feature splits, and trained XGBoost/RandomForest artifacts in deterministic order
without retraining valid existing artifacts unless ``--force-retrain`` is set.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


EXPECTED_RAW_CSVS: tuple[str, ...] = (
    "departments.csv",
    "beds.csv",
    "patients.csv",
    "patient_admissions.csv",
    "bed_occupancy_history.csv",
    "staff_members.csv",
    "staff_shift_history.csv",
    "equipment_items.csv",
    "equipment_availability_history.csv",
    "inventory_items.csv",
    "inventory_consumption_history.csv",
    "emergency_demand_history.csv",
    "waiting_time_observations.csv",
)

EXPECTED_PROCESSED_FILES: tuple[str, ...] = (
    "preprocessing_metadata.json",
    "bed_forecast_train.csv",
    "bed_forecast_validation.csv",
    "bed_forecast_test.csv",
    "admission_forecast_train.csv",
    "admission_forecast_validation.csv",
    "admission_forecast_test.csv",
    "staff_shift_preprocessing_metadata.json",
    "staff_shift_forecast_train.csv",
    "staff_shift_forecast_validation.csv",
    "staff_shift_forecast_test.csv",
    "inventory_cum_preprocessing_metadata.json",
    "inventory_cum_forecast_train.csv",
    "inventory_cum_forecast_validation.csv",
    "inventory_cum_forecast_test.csv",
)

DOMAIN_ARTIFACTS: dict[str, tuple[str, ...]] = {
    "bed_forecast": (
        "model_metadata.json",
        "xgb_occupied_beds_1h.ubj",
        "xgb_unmet_bed_demand_24h.ubj",
        "rf_baseline_occupied_beds_1h.joblib",
    ),
    "admission_forecast": (
        "model_metadata.json",
        "xgb_cum_admissions_24h_ER.ubj",
        "xgb_cum_incoming_requests_24h_ER.ubj",
        "rf_baseline_cum_admissions_24h.joblib",
    ),
    "staff_forecast": (
        "model_metadata.json",
        "xgb_available_staff_8h.ubj",
        "xgb_mean_workload_score_24h.ubj",
        "rf_baseline_available_staff_8h.joblib",
    ),
    "inventory_forecast": (
        "model_metadata.json",
        "xgb_cum_consumed_7d.ubj",
        "rf_baseline_cum_consumed_7d.joblib",
    ),
}


def check_prerequisites() -> dict[str, Any]:
    """Confirm Python 3.12+ runtime and required approved Member 2 packages."""
    if sys.version_info < (3, 12):
        raise RuntimeError(f"Python >= 3.12 required, found {sys.version}")
    versions: dict[str, str] = {"python": sys.version.split()[0]}
    for pkg, mod_name in (
        ("pandas", "pandas"),
        ("numpy", "numpy"),
        ("faker", "faker"),
        ("scikit-learn", "sklearn"),
        ("xgboost", "xgboost"),
        ("ortools", "ortools"),
        ("simpy", "simpy"),
        ("joblib", "joblib"),
        ("matplotlib", "matplotlib"),
        ("pydantic", "pydantic"),
        ("pytest", "pytest"),
    ):
        mod = __import__(mod_name)
        versions[pkg] = getattr(mod, "__version__", "installed")
    return versions


def _missing_files(base_dir: Path, required_names: tuple[str, ...]) -> list[str]:
    return [name for name in required_names if not (base_dir / name).exists()]


def reproduce_member2_artifacts(
    *,
    raw_dir: Path | None = None,
    processed_dir: Path | None = None,
    model_root: Path | None = None,
    seed: int = 42,
    days: int = 365,
    start_date: str = "2025-12-08",
    force_retrain: bool = False,
    verify_only: bool = False,
) -> dict[str, Any]:
    """Verify or regenerate raw CSVs, processed splits, and all four trained model suites."""
    t0 = time.perf_counter()
    env_versions = check_prerequisites()

    r_dir = Path(raw_dir) if raw_dir is not None else REPO_ROOT / "datasets" / "raw"
    p_dir = Path(processed_dir) if processed_dir is not None else REPO_ROOT / "datasets" / "processed"
    m_root = Path(model_root) if model_root is not None else REPO_ROOT / "intelligence" / "trained_models"

    actions: list[str] = []

    # 1. Raw synthetic datasets (13 CSVs, seed=42, 365 days)
    missing_raw = _missing_files(r_dir, EXPECTED_RAW_CSVS)
    if missing_raw or force_retrain:
        if verify_only:
            raise FileNotFoundError(f"Missing raw datasets in {r_dir}: {missing_raw}")
        from datasets.generate_data import HospitalGenerationConfig, generate_all_datasets

        generate_all_datasets(
            config=HospitalGenerationConfig(seed=seed, days=days, start_date=start_date),
            output_dir=r_dir,
        )
        actions.append(f"generated_raw_datasets ({len(EXPECTED_RAW_CSVS)} CSVs)")
    else:
        actions.append("reused_raw_datasets (all 13 CSVs present)")

    # 2. Preprocessing & leakage-safe splits (bed/admission, staff shifts, inventory)
    missing_proc = _missing_files(p_dir, EXPECTED_PROCESSED_FILES)
    if missing_proc or force_retrain:
        if verify_only:
            raise FileNotFoundError(f"Missing processed splits in {p_dir}: {missing_proc}")
        from intelligence.forecasting.feature_engineering import (
            prepare_inventory_cumulative_datasets,
            prepare_staff_shift_datasets,
            run_preprocessing_pipeline,
        )

        run_preprocessing_pipeline(raw_dir=r_dir, processed_dir=p_dir)
        prepare_staff_shift_datasets(raw_dir=r_dir, processed_dir=p_dir)
        prepare_inventory_cumulative_datasets(raw_dir=r_dir, processed_dir=p_dir)
        actions.append("built_processed_splits (bed, admission, staff, inventory)")
    else:
        actions.append("reused_processed_splits (all CSV splits & metadata present)")

    # 3. Train missing model domains in strict dependency order
    for dom, req_files in DOMAIN_ARTIFACTS.items():
        dom_dir = m_root / dom
        missing_art = _missing_files(dom_dir, req_files)
        if not missing_art and not force_retrain:
            actions.append(f"reused_{dom}")
            continue
        if verify_only:
            raise FileNotFoundError(f"Missing {dom} artifacts in {dom_dir}: {missing_art}")

        if dom == "bed_forecast":
            from intelligence.forecasting.train_bed_model import train_bed_forecasting_models

            train_bed_forecasting_models(processed_dir=p_dir, model_dir=dom_dir, seed=seed)
        elif dom == "admission_forecast":
            from intelligence.forecasting.train_admission_model import train_admission_forecasting_models

            train_admission_forecasting_models(processed_dir=p_dir, model_dir=dom_dir, seed=seed)
        elif dom == "staff_forecast":
            from intelligence.forecasting.train_staff_model import train_staff_forecasting_models

            train_staff_forecasting_models(processed_dir=p_dir, model_dir=dom_dir, seed=seed)
        elif dom == "inventory_forecast":
            from intelligence.forecasting.train_inventory_model import train_inventory_forecasting_models

            train_inventory_forecasting_models(processed_dir=p_dir, model_dir=dom_dir, seed=seed)
        actions.append(f"trained_{dom}")

    # 4. Verify artifact integrity and loadability via production loaders
    from intelligence.forecasting.admission_forecast import load_admission_forecast_bundle
    from intelligence.forecasting.bed_forecast import load_bed_forecast_bundle
    from intelligence.forecasting.inventory_forecast import load_inventory_forecast_bundle
    from intelligence.forecasting.staff_forecast import load_staff_forecast_bundle

    bed_meta, bed_models = load_bed_forecast_bundle(m_root / "bed_forecast")
    adm_meta, adm_models = load_admission_forecast_bundle(m_root / "admission_forecast")
    stf_meta, stf_models = load_staff_forecast_bundle(m_root / "staff_forecast")
    inv_meta, inv_models = load_inventory_forecast_bundle(m_root / "inventory_forecast")

    verified = {
        "bed_forecast": {"version": bed_meta["model_version"], "models_loaded": len(bed_models)},
        "admission_forecast": {"version": adm_meta["model_version"], "models_loaded": len(adm_models)},
        "staff_forecast": {"version": stf_meta["model_version"], "models_loaded": len(stf_models)},
        "inventory_forecast": {"version": inv_meta["model_version"], "models_loaded": len(inv_models)},
    }

    return {
        "status": "verified",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "environment": env_versions,
        "actions": actions,
        "verified_bundles": verified,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify or reproduce Member 2 datasets and trained models.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--days", type=int, default=365)
    parser.add_argument("--start-date", type=str, default="2025-12-08")
    parser.add_argument("--force-retrain", action="store_true", help="Force regeneration even when artifacts exist.")
    parser.add_argument("--verify-only", action="store_true", help="Fail without regenerating if any artifact is missing.")
    args = parser.parse_args()

    res = reproduce_member2_artifacts(
        seed=args.seed,
        days=args.days,
        start_date=args.start_date,
        force_retrain=args.force_retrain,
        verify_only=args.verify_only,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
