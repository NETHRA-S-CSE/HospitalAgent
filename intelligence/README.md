# HospitalAgent — Intelligence Layer (Member 2)

> **Synthetic Prototype Notice:** All forecasting models, mathematical optimization modules, and SimPy discrete-event simulations inside `intelligence/` and `datasets/` were developed and benchmarked strictly on **synthetic hospital data** (`seed=42` training / `101–110` simulation traces; `synthetic_only=True`, `is_clinically_validated=False`). Outputs are non-executable advisory proposals (`executable=False`, `requires_human_approval=True`) pending cross-team contract sign-off and authorized clinician/coordinator review.

---

## 1. Project Overview & Member 2 Responsibilities

Member 2 implements the complete **ML Forecasting, Mathematical Optimization, Hospital Digital Twin Simulation, and Reproducible Evaluation** stack for **HospitalAgent** on branch `feature/intelligence`:

1. **Synthetic Data Generation (`datasets/generate_data.py`):** Seed-locked (`seed=42`) 365-day operational dataset spanning 5 departments (`ER`, `MED`, `ICU`, `SURG`, `PED`; `130` beds; `78` staff; `68` equipment items; `8` inventory SKUs).
2. **Leakage-Safe Preprocessing & Feature Engineering (`intelligence/forecasting/preprocessing.py`, `feature_engineering.py`):** Strict chronological train/validation/test splits (`70% / 15% / 15%`) with zero future leakage.
3. **ML Demand Forecasting (`intelligence/forecasting/`):** Direct multi-horizon XGBoost (`XGBRegressor`) + Random Forest & heuristic baselines for:
   - Bed Occupancy & Unmet Bed Demand (`1h, 6h, 12h, 24h`)
   - Patient Admissions & Incoming Requests (`1h, 6h, 12h, 24h`)
   - 8h-Shift Staff Availability, Absence, Workload & Assignment Slots (`8h, 16h, 24h`)
   - Cumulative SKU Inventory Consumption & Stock Depletion Assessment (`1d, 3d, 7d`)
4. **Resource Allocation Optimization (`intelligence/optimization/`):** Deterministic two-stage lexicographic **Google OR-Tools CP-SAT** models for beds, staff shifts, portable/stationary equipment, coordinated atomic emergency bundles, multi-resource orchestration, rule-based greedy baseline, and independent post-solve constraint validation.
5. **Hospital Digital Twin & What-If Simulation (`intelligence/simulation/`):** Virtual-minute **SimPy 4.1.2** discrete-event hospital simulator supporting 10 clinical/operational stress scenarios (`24h`, `72h`, `168h`), department-fair candidate scheduling, exact queue-time conservation, and paired benchmarking.
6. **Integration Documentation & Reproducibility (`intelligence/integration/`, `intelligence/reproduce_artifacts.py`):** Provisional contract schemas, Member 1 & Member 3 handover guides, error reference, and runnable integration examples.

**Explicit Non-Ownership:** Member 2 never calls external LLMs/Groq (`agents/`), never exposes REST endpoints, and never writes to live PostgreSQL databases (`backend/`, `frontend/`).

---

## 2. Technology Stack

Pinned in [`requirements-intelligence.txt`](requirements-intelligence.txt) alongside [`requirements.txt`](../requirements.txt) on **Python `3.12.16`** (139 compatible packages verified via `uv pip check`):
- **Data & ML:** `pandas==3.1.2`, `numpy==2.5.5`, `faker==40.69.0`, `scikit-learn==1.9.1`, `xgboost==3.4.1`, `joblib==1.6.0`
- **Optimization & Simulation:** `ortools==9.15.6755` (CP-SAT), `simpy==4.1.2`
- **Validation, Visualization & Testing:** `pydantic==2.14.4`, `matplotlib==3.11.2`, `pytest==9.2.0`

---

## 3. Repository Structure (Member 2 Scope)

```text
datasets/
├── generate_data.py                  # Seed-locked 13-CSV synthetic hospital generator
├── raw/                              # 13 generated CSVs (Git-ignored; 365 days, seed=42)
└── processed/                        # Leakage-safe train/val/test CSVs + metadata (Git-ignored)

intelligence/
├── README.md                         # This master guide
├── FINAL_MEMBER_2_REPORT.md          # End-to-end technical evaluation report
├── DEMO_GUIDE.md                     # Step-by-step demonstration instructions
├── DELIVERY_MANIFEST.md              # Commit vs ignored inventory & blockers
├── integration_contract_review.md    # Read-only cross-branch contract gap review
├── requirements-intelligence.txt     # Member 2 direct pinned dependencies
├── reproduce_artifacts.py            # Idempotent dataset/preprocessing/training verifier
├── forecasting/                      # Preprocessing, feature engineering, trainers & predictors
├── optimization/                     # OR-Tools CP-SAT models, baseline & validator
├── simulation/                       # SimPy hospital digital twin & scenario configs
├── evaluation/                       # STEP 6–12 evaluation + post_fix/ STEP 13 benchmark suite
├── integration/                      # Handover guides, provisional JSON contracts & examples/
└── trained_models/                   # Local .ubj/.joblib binaries (Git-ignored) + model_metadata.json

tests/test_intelligence/              # 80 automated unit, contract, latency & regression tests
```

---

## 4. Environment Setup & Dependency Installation (Windows PowerShell)

```powershell
# 1. Create Python 3.12 virtual environment (if not present)
uv venv .venv --python 3.12

# 2. Install backend + Member 2 dependencies offline or online
uv pip install --python .venv\Scripts\python.exe -r requirements.txt -r intelligence\requirements-intelligence.txt

# 3. Verify package compatibility
uv pip check --python .venv\Scripts\python.exe
```

---

## 5. End-to-End Execution Commands

### 5.1 One-Command Artifact Reproduction (Recommended)
```powershell
# Generates missing raw CSVs, builds missing splits, trains missing models, verifies bundles
.venv\Scripts\python.exe -m intelligence.reproduce_artifacts

# Strict CI/deployment check (fails fast without retraining if any binary is missing)
.venv\Scripts\python.exe -m intelligence.reproduce_artifacts --verify-only
```

### 5.2 Manual Step-by-Step Pipeline
```powershell
# Generate 13 raw CSV datasets (365 days, seed=42)
.venv\Scripts\python.exe -m datasets.generate_data --days 365 --seed 42 --start-date 2025-12-08

# Build processed ML splits (bed/admission, staff shift, inventory cumulative)
.venv\Scripts\python.exe -m intelligence.forecasting.feature_engineering

# Train forecasting models (writes *.ubj, *.joblib, model_metadata.json)
.venv\Scripts\python.exe -m intelligence.forecasting.train_bed_model
.venv\Scripts\python.exe -m intelligence.forecasting.train_admission_model
.venv\Scripts\python.exe -m intelligence.forecasting.train_staff_model
.venv\Scripts\python.exe -m intelligence.forecasting.train_inventory_model

# Run optimization & simulation CLI evaluations
.venv\Scripts\python.exe -m intelligence.evaluation.optimization_evaluation
.venv\Scripts\python.exe -m intelligence.simulation.run_simulation --scenario emergency_surge --duration-hours 24 --seed 42 --compare

# Run STEP 13 post-fix targeted or full 248-run benchmark
.venv\Scripts\python.exe -m intelligence.evaluation.post_fix_benchmark --phase targeted
```

### 5.3 Inference, Integration Examples & Automated Tests
```powershell
# Run all 12 executable integration examples & refresh sample_outputs/*.json
.venv\Scripts\python.exe -m intelligence.integration.examples.run_all_examples

# Run full 80-test suite + compile check
.venv\Scripts\python.exe -m pytest tests/test_intelligence/ -v --durations=10
.venv\Scripts\python.exe -m compileall -q intelligence datasets tests/test_intelligence
```

---

## 6. Integration Instructions & Known Limitations

- **Member 1 (Agents):** Read [`integration/member_1_handover.md`](integration/member_1_handover.md), [`integration/tool_reference.md`](integration/tool_reference.md), and [`integration/contract_approval_checklist.md`](integration/contract_approval_checklist.md).
- **Member 3 (Backend/UI):** Read [`integration/member_3_handover.md`](integration/member_3_handover.md), [`integration/dataset_schema_reference.md`](integration/dataset_schema_reference.md), and [`integration/error_reference.md`](integration/error_reference.md).
- **Known Limitations ([`evaluation/post_fix/remaining_limitations.md`](evaluation/post_fix/remaining_limitations.md)):**
  - All data and outputs are synthetic (`is_clinically_validated=False`).
  - No standalone supervised waiting-time ML regressor exists; waiting times come from SimPy trajectories.
  - `staff_shift_history.csv` contains 2,211 synthetic staff-week rows exceeding `48h` (blocked during OR-Tools/SimPy allocation, never treated as a compliant schedule).
  - Causal `forecast_assisted` ICU reserve buffers showed `0.0 pp` difference vs `optimized` in the 6-pair comparison probe.
  - Event-driven arrival sweeps with fair department queuing yielded near-identical fulfillment between `rule_based` and `optimized` across `15/18` scenario-horizon groups, with OR-Tools excelling primarily on larger concurrent contention batches (`N=50, 200`).

---

## 7. Troubleshooting

| Symptom | Root Cause | Resolution |
| :--- | :--- | :--- |
| `MissingModelArtifactError` | Trained binaries (`.ubj`/`.joblib`) are Git-ignored on fresh clones. | Run `.venv\Scripts\python.exe -m intelligence.reproduce_artifacts`. |
| `InvalidOperationalInputError` when calling `predict_bed_demand` | Caller omitted live `operational_state`, `history_df`, or `issue_timestamp`. | Pass live state + >=169h hourly `history_df`; synthetic fallback is disabled intentionally. |
| `InsufficientHistoryError` / `StaleOperationalInputError` | History has hourly/daily gaps or `captured_at` exceeds freshness threshold (`2.0h`/`8.0h`/`1.0d`). | Query continuous UTC grid ending at `issue_timestamp`. |
| `MissingOptimizationPolicyError` | Policy flags (`bed_compatibility_rules`, `critical_bed_policy_configured`, `staff_policy_configured`, etc.) not configured. | Construct explicit `OptimizationPolicyConfig` (see `examples/common_fixtures.py`). |
| `StaleSnapshotError` | `OperationalResourceSnapshot` is older than `max_snapshot_staleness_mins` (`60.0` min default). | Refresh snapshot timestamp from live DB before calling `optimize_*`. |
