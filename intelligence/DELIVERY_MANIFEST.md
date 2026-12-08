# HospitalAgent Member 2 — Contribution Delivery Manifest (`DELIVERY_MANIFEST.md`)

Complete file, artifact, exclusion, regeneration, and Git-hygiene inventory for branch **`feature/intelligence`**. **Nothing has been committed or pushed; teammates' files remain unmodified.**

---

## 1. Commit-Eligible Member 2 Source, Docs & Tests (Trackable)

| Category | Paths | Notes |
| :--- | :--- | :--- |
| **Data Generator** | `datasets/__init__.py`, `datasets/generate_data.py`, `datasets/README.md`, `datasets/.gitignore`, `datasets/raw/.gitkeep`, `datasets/raw/.gitignore`, `datasets/processed/.gitkeep`, `datasets/processed/.gitignore` | Seed-locked (`seed=42`) 13-CSV synthetic generator & README. |
| **Core Intelligence Config & Scripts** | `intelligence/__init__.py`, `intelligence/.gitignore`, `intelligence/requirements-intelligence.txt`, `intelligence/reproduce_artifacts.py`, `intelligence/README.md`, `intelligence/FINAL_MEMBER_2_REPORT.md`, `intelligence/DEMO_GUIDE.md`, `intelligence/DELIVERY_MANIFEST.md`, `intelligence/integration_contract_review.md` | Dependency spec, artifact reproducer, reports & manifests. |
| **Forecasting Modules** | `intelligence/forecasting/__init__.py`, `README.md`, `preprocessing.py`, `feature_engineering.py`, `bed_forecast.py`, `train_bed_model.py`, `admission_forecast.py`, `train_admission_model.py`, `staff_forecast.py`, `train_staff_model.py`, `inventory_forecast.py`, `train_inventory_model.py` | Leakage-safe feature pipelines, trainers & live-state inference modules. |
| **Optimization Modules** | `intelligence/optimization/__init__.py`, `README.md`, `schemas.py`, `constraints.py`, `solver_utils.py`, `bed_optimizer.py`, `staff_optimizer.py`, `equipment_optimizer.py`, `emergency_optimizer.py`, `resource_optimizer.py`, `validation.py` | Two-stage lexicographic OR-Tools CP-SAT models + greedy baseline + validator. |
| **Simulation Modules** | `intelligence/simulation/__init__.py`, `README.md`, `schemas.py`, `hospital_environment.py`, `event_generator.py`, `resource_manager.py`, `allocation_policies.py`, `patient_process.py`, `metrics_collector.py`, `scenario_config.py`, `scenarios.py`, `digital_twin.py`, `run_simulation.py` | SimPy 4.1.2 hospital digital twin & Scenarios 1–10. |
| **Evaluation Scripts & Evidence** | `intelligence/evaluation/` (`*.py`, `README.md`, `*.json`, `*.csv`, `*.md`, `plots/*.png`) + `intelligence/evaluation/post_fix/` (`bug_fix_report.md`, `corrected_evaluation_report.md`, `remaining_limitations.md`, `regression_results.json`, `before_after_comparison.csv`, `corrected_benchmark_*.csv/json`, `optimization_*`, `benchmark_*`, `plots/*.png`) | Preserves STEP 6–12 evidence alongside STEP 13 post-fix evaluation & plots. |
| **Model Metadata Only** | `intelligence/trained_models/.gitignore`, `intelligence/trained_models/.gitkeep`, `intelligence/trained_models/*/model_metadata.json` | JSON model provenance tracked; binary weights excluded. |
| **Integration Package & Examples** | `intelligence/integration/README.md`, `tool_reference.md`, `member_1_handover.md`, `member_3_handover.md`, `dataset_schema_reference.md`, `error_reference.md`, `proposed_api_contracts.json`, `proposed_data_schema.json`, `contract_approval_checklist.md`, `examples/*.py`, `examples/sample_outputs/*.json` | Handover guides, provisional contracts, runnable examples & sample JSONs. |
| **Automated Test Suite** | `tests/test_intelligence/` (19 test modules covering 80 automated Pytest checks) | Zero skipped tests; covers unit, contract, latency, fairness & edge cases. |

---

## 2. Files Excluded from Git (Must Never Be Committed)

- `.venv/`, `.pytest_cache/`, `__pycache__/`, `*.pyc`
- `datasets/raw/*.csv` (ignored via `datasets/raw/.gitignore`)
- `datasets/processed/*.csv`, `datasets/processed/*_metadata.json` (ignored via `datasets/processed/.gitignore`)
- `intelligence/trained_models/**/*.ubj`, `**/*.joblib`, `**/*.pkl` (ignored via `intelligence/trained_models/.gitignore`)
- Temporary simulation logs (`*_event_log*.csv`, `*_event_log*.json`, `intelligence/evaluation/tmp/`)
- Untracked workspace folders owned outside Member 2 scope: **`HospitalAgent/`** (nested M3 repo), **`Plans/`**, `agents/`, `backend/`, `frontend/`, root `requirements.txt`, shared `contracts/` (does not exist yet). **Never run `git add .` or `git add -A`.**

---

## 3. Clean-Environment Regeneration & Approval Gate

- **Artifact Regeneration Command:** `.venv\Scripts\python.exe -m intelligence.reproduce_artifacts`
- **Pending Shared Contracts:** Neither `contracts/api_contracts.json` nor `contracts/data_schema.json` has been created or altered; all 20 items in [`integration/contract_approval_checklist.md`](integration/contract_approval_checklist.md) await joint team review before finalizing shared contracts.
- **Known Limitations:** Refer to [`evaluation/post_fix/remaining_limitations.md`](evaluation/post_fix/remaining_limitations.md) (no standalone waiting-time regressor, weak stochastic staff-absence predictability, admission surge underprediction, historical `>48h` synthetic shifts, clinical validation pending).
