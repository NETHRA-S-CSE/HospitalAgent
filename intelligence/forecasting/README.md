# HospitalAgent — Bed Demand Forecasting Module (Member 2)

> **Synthetic & Non-Clinical Disclaimer:** These models were trained exclusively on **365-day synthetic hospital operational data** (`seed=42`) and are **not clinically validated**. Predictions must not be used for real patient care and require authorized human approval plus live operational constraint revalidation before execution.

---

## 1. Architecture & Model Summary

- **Model Version:** `bed_xgb_v1.0.0`
- **Architecture:** Pooled cross-department direct multi-horizon `XGBRegressor` models (8 separate models covering `occupied_beds` and `unmet_bed_demand` at `1h`, `6h`, `12h`, and `24h`), using deterministic department binary indicators (`dept_ER`, `dept_ICU`, `dept_MED`, `dept_PED`, `dept_SURG`) plus 88 causal operational, calendar, lag, and rolling features (`93` encoded features total).
- **Training / Validation / Test Splits (`70% / 15% / 15%` chronological):**
  - Train: `29,700` rows (`2025-12-15 00:00:00+00:00` to `2026-08-19 11:00:00+00:00`)
  - Validation: `6,450` rows (`2026-08-20 12:00:00+00:00` to `2026-10-13 05:00:00+00:00`)
  - Test: `6,450` rows (`2026-10-14 06:00:00+00:00` to `2026-12-06 23:00:00+00:00`)
- **Constraint Post-Processing:**
  - `predicted_occupied_beds`: rounded to nearest integer (`np.rint`) and clipped to `[0, caller_total_capacity]`.
  - `predicted_unmet_bed_demand`: rounded to nearest integer and clipped `>= 0`.
  - `overflow_event_predicted`: `raw_predicted_unmet_bed_demand >= event_threshold`, where thresholds (`0.18` for 1h, `0.08` for 6h/12h, `0.12` for 24h) were selected strictly on the validation set.

---

## 2. Training, Evaluation & Artifact Regeneration Commands

Run from the repository root using the Member 2 Python `3.12.16` virtual environment:

```powershell
# 1. Generate synthetic raw data (if regenerating from scratch)
.venv\Scripts\python.exe -m datasets.generate_data --days 365 --seed 42

# 2. Preprocess and build leakage-safe splits
.venv\Scripts\python.exe -m intelligence.forecasting.feature_engineering

# 3. Train pooled XGBoost models + RandomForest baselines (CPU only)
.venv\Scripts\python.exe -m intelligence.forecasting.train_bed_model

# 4. Evaluate on held-out test set and generate Matplotlib plots
.venv\Scripts\python.exe -m intelligence.evaluation.bed_forecast_evaluation

# 5. Run Member 2 automated tests
.venv\Scripts\python.exe -m pytest tests/test_intelligence/ -v
```

Generated binary models (`.ubj` and `.joblib`) inside `intelligence/trained_models/bed_forecast/` are excluded from Git by `intelligence/trained_models/.gitignore`, while `model_metadata.json` is preserved for reproducibility.

---

## 3. Inference Usage & Required Operational Inputs

Use `forecast_bed_demand(...)` or the Master-Plan illustrative signature wrapper `predict_bed_demand(...)` in `intelligence/forecasting/bed_forecast.py`:

```python
from intelligence.forecasting.bed_forecast import forecast_bed_demand

result = forecast_bed_demand(
    department_code="ER",
    forecast_hours=6,
    operational_state={
        "department_code": "ER",
        "total_capacity": 20,
        "occupied_beds": 15,
        "available_beds": 3,
        "reserved_beds": 1,
        "maintenance_beds": 1,
        "captured_at": "2026-12-07T23:00:00+00:00",
        "admissions_count": 2,
        "discharges_count": 1,
        "unmet_bed_demand": 0,
        "surge_active": False,
    },
    history_df=caller_hourly_history_df,  # >= 169 consecutive UTC hours ending at issue_timestamp
    issue_timestamp="2026-12-07T23:00:00+00:00",
)
```

### Input Requirements
- **Supported `department_code`:** `"ER"`, `"MED"`, `"ICU"`, `"SURG"`, `"PED"`.
- **Supported `forecast_hours`:** `1`, `6`, `12`, `24`.
- **`operational_state`:** Must supply non-negative integers where `occupied_beds + available_beds + reserved_beds + maintenance_beds == total_capacity > 0`, and `captured_at` within `2.0` hours of `issue_timestamp` (not future-dated).
- **`history_df`:** Caller-supplied hourly DataFrame covering at least **`169` consecutive hourly observations** (`t - 168h` through `t`) with columns `timestamp`, `department_code`, `total_capacity`, `occupied_beds`, `available_beds`, `reserved_beds`, `maintenance_beds`, `admissions_count`, `discharges_count`, `unmet_bed_demand`. Inference **never** reads `datasets/raw/*.csv` as live state and **never** retrains automatically.

### Output Structure & Horizon Semantics
- Returns a JSON-serializable `dict` containing:
  - Internal targets: `predicted_occupied_beds` (`int`, occupancy stock at `issue_timestamp + forecast_hours`), `predicted_unmet_bed_demand` (`int`, hourly overflow arrivals during `[target_timestamp, target_timestamp + 1h)`), `raw_predicted_unmet_bed_demand` (`float`), `overflow_event_threshold`, `overflow_event_predicted` (`bool`).
  - Provisional external mapping: `department`, `current_occupancy`, `total_capacity`, `predicted_demand`, `predicted_shortage`, `predicted_additional_demand_proxy`, `data_source="intelligence"`, `synthetic_only=True`, `is_clinically_validated=False`, `assumptions`, `generated_at`.

### Typed Error Handling
- `InvalidDepartmentError`: Unknown or empty department code.
- `UnsupportedHorizonError`: Horizon outside `{1, 6, 12, 24}`.
- `InvalidCapacityError`: Negative counts or bed sum mismatch (`!= total_capacity`).
- `StaleOperationalInputError`: `captured_at` older than `2.0h`, future-dated, or `history_df` fails to reach `issue_timestamp`.
- `InsufficientHistoryError`: Fewer than `169` continuous hourly rows or hourly gaps detected.
- `InvalidOperationalInputError`: Missing required operational fields or `predict_bed_demand` called without live inputs.
- `MissingModelArtifactError`: Saved `.ubj` or `model_metadata.json` missing in `model_dir`.

---

## 4. Measured Test Set Performance (`n = 6,450` observations)

### Occupied Beds (`target_occupied_beds_{h}h`)

| Horizon | Model | MAE | RMSE | WAPE | R² |
| :--- | :--- | ---: | ---: | ---: | ---: |
| 1h | Persistence | 0.6626 | 1.0697 | 0.0372 | 0.9869 |
| 1h | RandomForest | 0.6622 | 1.0575 | 0.0372 | 0.9872 |
| 1h | **XGBoost** | **0.6566** | **1.0450** | **0.0368** | **0.9875** |
| 6h | Persistence | 2.0617 | 2.8384 | 0.1157 | 0.9075 |
| 6h | RandomForest | 1.7715 | 2.3685 | 0.0994 | 0.9356 |
| 6h | **XGBoost** | **1.7118** | **2.2927** | **0.0961** | **0.9396** |
| 12h | Persistence | 2.7823 | 3.7471 | 0.1563 | 0.8384 |
| 12h | RandomForest | 2.2288 | 2.9003 | 0.1252 | 0.9032 |
| 12h | **XGBoost** | **2.1595** | **2.8145** | **0.1213** | **0.9088** |
| 24h | Persistence / SeasonalNaive24h | 3.1327 | 4.0865 | 0.1762 | 0.8065 |
| 24h | RandomForest | 2.6546 | 3.4462 | 0.1493 | 0.8624 |
| 24h | **XGBoost** | **2.6149** | **3.3513** | **0.1471** | **0.8699** |

### Sparse Unmet Bed Demand (`target_unmet_bed_demand_{h}h`)

| Horizon | Model | MAE | RMSE | Pos Events | Precision | Recall | F1 | False Negatives |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1h | Persistence | 0.0242 | 0.2120 | 68 | 0.2647 | 0.2647 | 0.2647 | 50 |
| 1h | **XGBoost** | **0.0166** | **0.1666** | 68 | 0.2043 | **0.5588** | **0.2992** | **30** |
| 6h | **XGBoost** | **0.0150** | **0.1675** | 68 | 0.0815 | **0.2794** | **0.1262** | **49** |
| 12h | **XGBoost** | **0.0143** | **0.1595** | 66 | 0.0826 | **0.1515** | **0.1070** | **56** |
| 24h | **XGBoost** | **0.0143** | **0.1595** | 66 | 0.0842 | **0.1212** | **0.0994** | **58** |

---

## 5. Known Limitations & Proposed Teammate Integration

- **Limitations:** Trained strictly on synthetic data; overflow events occur in only ~1% of hourly rows (`68` at 1h/6h, `66` at 12h/24h in test; `0` positive test events in `MED`), making multi-hour (`6–24h`) overflow event recall inherently challenging (`12%–28%`).
- **Member 3 (Backend):** Query PostgreSQL current bed state (`departments`, `beds`) plus recent `169`-hour operational history (once history logging or snapshot aggregation is added) and pass them into `forecast_bed_demand(...)` inside a FastAPI service wrapper.
- **Member 1 (Agents):** Implement a concrete `ForecastProvider` in `agents/tools/` wrapping `forecast_bed_demand(...)` and mapping `predicted_additional_demand_proxy` + `assumptions` + `data_source="intelligence"` into `BedForecastResult` once `contracts/api_contracts.json` locks `assumed_departures` vs net occupancy semantics.

---

## 6. Patient Admission Forecasting (`admission_forecast.py`)

> **Synthetic & Non-Clinical Disclaimer:** Admission forecasting models (`admission_xgb_v1.0.0`) were trained exclusively on 365-day synthetic hospital operational data (`seed=42`) and are **not clinically validated**.

### Architecture, Targets & Interval Semantics
- **Selected Architecture:** Department-specific direct multi-horizon `XGBRegressor` models (`40` models covering `2` targets x `4` horizons x `5` departments), selected on validation data (`dept_specific_sum_val_rmse=18.9108` vs `pooled_sum_val_rmse=19.0845`).
- **Cumulative Interval Semantics:** Predicts cumulative counts over `(forecast_interval_start, forecast_interval_end]` (`1h`, `6h`, `12h`, `24h`) for two distinct non-overlapping targets:
  1. `cum_admissions`: successfully admitted patients (`patient_admissions.status in {'admitted', 'discharged'}`).
  2. `cum_incoming_requests`: total incoming patient requests (`admissions_count + unmet_bed_demand`).
- **Monotonicity & Turnover:** Both evaluation and inference enforce `>= 0` and monotonic non-decreasing cumulative values across `1h <= 6h <= 12h <= 24h`, and intentionally do **not** cap cumulative admissions at physical bed capacity due to bed turnover.

### Training, Evaluation & Inference Commands

```powershell
# Train department-specific vs pooled XGBoost + RandomForest baselines
.venv\Scripts\python.exe -m intelligence.forecasting.train_admission_model

# Evaluate on held-out test split (normal vs surge) and generate Matplotlib plots
.venv\Scripts\python.exe -m intelligence.evaluation.admission_forecast_evaluation
```

```python
from intelligence.forecasting.admission_forecast import (
    predict_admission_demand,
    predict_hospital_admission_demand,
)

dept_forecast = predict_admission_demand(
    department="ER",
    hours=6,
    issue_timestamp="2026-12-07T23:00:00+00:00",
    history_df=caller_hourly_history_with_emergency_arrivals_df,  # >= 169 consecutive hours
)
```

### Required Inputs & Output Structure
- **`history_df`:** At least `169` consecutive UTC hourly rows per requested department containing `timestamp`, `department_code`, `total_capacity`, `occupied_beds`, `available_beds`, `admissions_count`, `discharges_count`, `unmet_bed_demand`, and `emergency_arrivals_count`.
- **Output (`dict`):** `department`, `department_code`, `forecast_hours`, `forecast_issued_at`, `forecast_interval_start`, `forecast_interval_end`, `expected_admissions`, `predicted_admissions`, `expected_incoming_requests`, `predicted_incoming_requests`, `predicted_expected_overflow`, `monotonicity_adjusted`, `model_version`, `selected_architecture`, `data_source="intelligence"`, `synthetic_only=True`, `is_clinically_validated=False`.

### Measured Test Set Performance (`n = 6,450` observations)

| Target & Horizon | RatePersistence24h (MAE / RMSE) | SeasonalNaive24h (MAE / RMSE) | RandomForest (MAE / RMSE) | XGBoost (MAE / RMSE / R² / Mean Signed Error) |
| :--- | :--- | :--- | :--- | :--- |
| `cum_admissions_1h` | `0.5279 / 0.8853` | `0.6611 / 1.0744` | `0.4915 / 0.8242` | **`0.4828 / 0.8136`** (`R²=0.1714`, `MeanSignedErr=-0.0865`) |
| `cum_admissions_6h` | `1.7226 / 2.3886` | `1.8330 / 2.5177` | `1.3533 / 1.8530` | **`1.3532 / 1.8430`** (`R²=0.6882`, `MeanSignedErr=+0.0143`) |
| `cum_admissions_12h` | `2.5450 / 3.4773` | `2.5465 / 3.4288` | `1.8650 / 2.5066` | **`1.8434 / 2.4760`** (`R²=0.8156`, `MeanSignedErr=+0.0710`) |
| `cum_admissions_24h` | `3.6764 / 4.8528` | `3.6764 / 4.8528` | `2.7318 / 3.6114` | **`2.5160 / 3.3216`** (`R²=0.8990`, `MeanSignedErr=+0.0425`) |
| `cum_incoming_requests_1h` | `0.5468 / 0.9025` | `0.6757 / 1.0967` | **`0.4998 / 0.8386`** | `0.5147 / 0.8487` (`R²=0.1425`, `MeanSignedErr=-0.0707`) |
| `cum_incoming_requests_6h` | `1.7847 / 2.4891` | `1.9102 / 2.6515` | `1.4047 / 1.9372` | **`1.4051 / 1.9349`** (`R²=0.6818`, `MeanSignedErr=+0.0510`) |
| `cum_incoming_requests_12h` | `2.6674 / 3.6661` | `2.6902 / 3.6466` | `1.9823 / 2.6844` | **`1.9414 / 2.6327`** (`R²=0.8074`, `MeanSignedErr=+0.0949`) |
| `cum_incoming_requests_24h` | `3.9222 / 5.2127` | `3.9222 / 5.2127` | `2.9777 / 3.8998` | **`2.7629 / 3.6842`** (`R²=0.8847`, `MeanSignedErr=+0.2129`) |

### Limitations & Proposed Teammate Integration
- **Surge Underprediction:** During unannounced synthetic surge windows (`330` test rows at `6h`), `XGBoost` MAE rises from `1.3289` (`normal`) to `1.8030` (`surge`, `MeanSignedErr=-0.7909`), slightly behind `RandomForest` (`1.7788`), because sudden random surges are unobservable prior to issuance.
- **Member 1 / Member 3 Integration:** Wrap `predict_admission_demand` / `predict_hospital_admission_demand` once `contracts/api_contracts.json` locks admission forecast response schemas and Member 3 persists hourly admission/emergency counts.

---

## 7. Staff Demand & Workload Forecasting (`staff_forecast.py`)

> **Synthetic & Non-Clinical Disclaimer:** Staff forecasting models (`staff_xgb_v1.0.0`) were trained exclusively on 365-day synthetic shift data (`seed=42`) and are **not clinically validated**. Forecasts estimate observed staff availability and workload index rather than approved clinical staffing ratios.

### Architecture, Shift Granularity & Targets
- **Selected Architecture:** Pooled cross-department/role `XGBRegressor` models (`12` models across `4` targets x `3` upcoming 8-hour shifts), selected over department-specific models on validation (`pooled_sum_val_rmse=56.329` vs `dept_specific_sum_val_rmse=57.094`).
- **8-Hour Shift Grid & Horizons:** Fixed UTC shift boundaries (`day` `07:00–15:00`, `evening` `15:00–23:00`, `night` `23:00–07:00`), predicting `1`, `2`, and `3` shifts ahead (`8h`, `16h`, `24h`) aligned relative to the latest completed shift at `issue_timestamp`.
- **Targets & Units:**
  - `available_staff` (`staff_count`): observed non-absent staff attending the target shift, capped by caller/inferred roster size.
  - `absent_staff` (`staff_count`): observed absent staff count, capped by roster size.
  - `mean_workload_score` (`workload_score_0_100`): average active staff workload score clipped to `[0.0, 100.0]`.
  - `assignment_slots` (`staff_patient_assignment_slots`): sum of `patients_assigned` across active staff (counts assignment slots, **not** unique patients).
- **Schedule Audit Note:** In `staff_shift_history.csv`, each of the `78` staff members was scheduled 7 days/week (`56h/week`), causing `4,056` scheduled and `2,211` worked staff-week records to exceed `max_weekly_hours=48`. Historical schedules are not treated as feasible OR-Tools rosters; scheduling feasibility belongs to STEP 10.
- **Forecast Stacking Note:** Initial staff models use historical 8h shift + occupancy/admission/emergency lag features (`1, 3, 6, 21` shifts); out-of-fold stacking from bed/admission forecasts is deferred as a future enhancement.

### Training, Evaluation & Inference Commands

```powershell
# Prepare 8-hour shift splits
.venv\Scripts\python.exe -c "from intelligence.forecasting.feature_engineering import prepare_staff_shift_datasets; prepare_staff_shift_datasets()"

# Train pooled vs department-specific XGBoost + RandomForest baselines
.venv\Scripts\python.exe -m intelligence.forecasting.train_staff_model

# Evaluate on held-out test split and generate Matplotlib plots
.venv\Scripts\python.exe -m intelligence.evaluation.staff_forecast_evaluation
```

```python
from intelligence.forecasting.staff_forecast import predict_staff_demand

result = predict_staff_demand(
    department="ER",
    hours=8,
    role="nurse",
    issue_timestamp="2026-12-07T15:00:00+00:00",
    shift_history_df=caller_completed_shifts_df,       # >= 22 completed 8h shifts
    hourly_occupancy_df=caller_hourly_occupancy_df,    # includes emergency_arrivals_count
    operational_state={"scheduled_roster_count": 4},
    staffing_policy=None,  # explicit policy required for required_staff / shortage
)
```

### Staffing Policy Behavior & Output Structure
- When `staffing_policy` is omitted (`None`), `required_staff` and `predicted_staff_shortage` return `None` with `staffing_policy_status="policy_not_configured"` (never substituting `0`).
- When an explicit caller policy is passed (`{"min_required_staff": N}` or `{"by_role_shift": {...}}`), `predicted_staff_shortage = max(0, required_staff - predicted_available_staff)` with `staffing_policy_status="configured_by_caller"`.

### Measured Test Set Performance (`n = 2,430` shift rows)

| Target & Horizon | PrevShiftPersist (MAE / RMSE) | SeasonalNaive24h (MAE / RMSE) | HistShiftAvg (MAE / RMSE) | RandomForest (MAE / RMSE) | XGBoost (MAE / RMSE / R² / MeanSignedErr) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `mean_workload_score_8h` | `17.8820 / 29.8319` | `20.3667 / 30.7085` | `15.6204 / 21.2917` | `7.9949 / 13.9972` | **`7.8348 / 13.8582`** (`R²=0.6443`, `-0.2095`) |
| `mean_workload_score_16h` | `19.2722 / 30.7254` | `21.4576 / 31.6699` | `15.8133 / 21.4285` | `8.7770 / 14.7669` | **`8.7248 / 14.6029`** (`R²=0.6039`, `-0.2316`) |
| `mean_workload_score_24h` | `13.3469 / 20.8960` | `15.1243 / 22.5090` | `15.9804 / 21.5494` | `9.6299 / 15.3286` | **`9.6362 / 15.3029`** (`R²=0.5650`, `-0.1119`) |
| `available_staff_8h` | `0.3642 / 0.6488` | `0.3646 / 0.6485` | `0.2469 / 0.5108` | `0.1432 / 0.4016` | **`0.1407 / 0.3986`** (`R²=0.8557`, `+0.1300`) |
| `available_staff_16h` | `0.3621 / 0.6363` | `0.3675 / 0.6501` | `0.2494 / 0.5132` | `0.1453 / 0.4022` | **`0.1407 / 0.3965`** (`R²=0.8573`, `+0.1243`) |
| `available_staff_24h` | `0.2313 / 0.5124` | `0.2300 / 0.5104` | `0.2490 / 0.5128` | `0.1387 / 0.3939` | **`0.1350 / 0.3892`** (`R²=0.8628`, `+0.1309`) |
| `absent_staff_8h` | `0.2276 / 0.5088` | `0.2226 / 0.5055` | `0.1366 / 0.3934` | `0.1399 / 0.3954` | **`0.1362 / 0.3928`** (`R²=-0.1367`, `-0.1362`) |
| `absent_staff_16h` | `0.2239 / 0.4944` | `0.2305 / 0.5092` | `0.1370 / 0.3939` | **`0.1370 / 0.3918`** | `0.1358 / 0.3923` (`R²=-0.1361`, `-0.1358`) |
| `absent_staff_24h` | `0.2313 / 0.5124` | `0.2300 / 0.5104` | `0.1358 / 0.3923` | `0.1366 / 0.3934` | **`0.1354 / 0.3918`** (`R²=-0.1356`, `-0.1354`) |
| `assignment_slots_8h` | `2.7070 / 4.4057` | `3.1111 / 4.6446` | `2.2794 / 3.3280` | **`1.1757 / 2.2162`** | `1.1872 / 2.2576` (`R²=0.9204`, `-0.0243`) |
| `assignment_slots_16h` | `2.9428 / 4.4244` | `3.2300 / 4.7520` | `2.3012 / 3.3608` | `1.2971 / 2.3268` | **`1.2819 / 2.3049`** (`R²=0.9166`, `-0.0317`) |
| `assignment_slots_24h` | `1.7955 / 3.2448` | `2.1066 / 3.6513` | `2.3284 / 3.3953` | **`1.3658 / 2.4407`** | `1.3914 / 2.4496` (`R²=0.9060`, `-0.0407`) |

### Known Limitations & Proposed Teammate Integration
- **Random Staff Absences:** Absences in the synthetic generator are independent stochastic Bernoulli events (~8–9%), so absence prediction yields low recall (`XGBoost` `8h` recall `0.0128`, F1 `0.0247` across `312` absence shifts; `SeasonalNaive24h` F1 `0.1757`).
- **Missing Night Support:** `ICU`, `SURG`, and `PED` `support` roles have `0` scheduled night staff in the synthetic baseline.
- **Member 1 / Member 3 Integration:** Map `StaffForecastProvider` (`agents/tools/interfaces.py`) to aggregate `predict_staff_demand` across `doctor`, `nurse`, and `support` for `(department_code, shift, forecast_hours)` once `contracts/api_contracts.json` locks staffing policy inputs.

---

## 8. Inventory Consumption Forecasting (`STEP 9`)

Daily cumulative SKU-department consumption forecasting (`1d`, `3d`, `7d` horizons) paired with deterministic stock depletion assessment, early-stockout checks before confirmed future replenishment arrivals, and centralized hospital stock reconciliation (`predict_hospital_inventory_demand`).

### Implemented Modules & Artifacts
- Feature Engineering: [`intelligence/forecasting/feature_engineering.py`](feature_engineering.py) (`build_inventory_cumulative_features`, `build_inventory_cumulative_dataset`, `prepare_inventory_cumulative_datasets`) -> produces `8,800` train / `1,920` validation / `1,920` test rows across `8` SKUs × `5` departments (`46` columns; `36` causal features; `560` split-boundary crossing rows dropped; processed CSVs excluded from Git).
- Training & Architecture Comparison: [`intelligence/forecasting/train_inventory_model.py`](train_inventory_model.py) -> evaluates `pooled` (`0.1463` mean val WAPE) vs `sku_specific` (`0.1500`) vs `department_specific` (`0.1525`) across `count:poisson` and `reg:squarederror`, plus `RandomForestRegressor` baselines; selects **`pooled` XGBoost** (`1d` Poisson, `3d` MSE, `7d` Poisson).
- Inference & Stock Assessment: [`intelligence/forecasting/inventory_forecast.py`](inventory_forecast.py) (`predict_inventory_demand`, `predict_hospital_inventory_demand`, `assess_inventory_stock`, `load_inventory_forecast_bundle`, `encode_inventory_feature_matrix`, plus `InvalidSKUError`, `InvalidInventoryUnitError`, `InvalidInventoryPolicyError`).
- Evaluation & Plots: [`intelligence/evaluation/inventory_forecast_evaluation.py`](../evaluation/inventory_forecast_evaluation.py) -> [`inventory_forecast_report.md`](../evaluation/inventory_forecast_report.md), `inventory_forecast_metrics.json`, and 8 plots in `intelligence/evaluation/plots/inventory_*.png`.
- Trained Artifacts (`intelligence/trained_models/inventory_forecast/`): `xgb_cum_consumed_{1,3,7}d.ubj`, `rf_baseline_cum_consumed_{1,3,7}d.joblib` (Git-ignored), and tracked `model_metadata.json`.

### Execution & Inference Usage
```powershell
# Prepare cumulative inventory features and chronological splits
.venv\Scripts\python.exe -c "from intelligence.forecasting.feature_engineering import prepare_inventory_cumulative_datasets; prepare_inventory_cumulative_datasets()"

# Train pooled vs SKU-specific vs department-specific XGBoost + RF baselines
.venv\Scripts\python.exe -m intelligence.forecasting.train_inventory_model

# Evaluate on held-out test split (1,920 rows) and generate 8 Matplotlib plots
.venv\Scripts\python.exe -m intelligence.evaluation.inventory_forecast_evaluation
```

```python
from intelligence.forecasting.inventory_forecast import (
    predict_inventory_demand,
    predict_hospital_inventory_demand,
)

dept_forecast = predict_inventory_demand(
    sku="SUP-GLV-001",
    department="ER",
    days=7,
    issue_timestamp="2026-12-31T00:00:00+00:00",
    consumption_history_df=caller_cons_df,   # >= 29 daily rows matching canonical unit
    occupancy_history_df=caller_occ_df,      # includes emergency_arrivals_count
    current_stock=120,
    reorder_threshold=50,
    confirmed_replenishments=[{"arrival_date": "2027-01-03T00:00:00+00:00", "quantity": 100}],
    inventory_policy={"target_stock_level": 150, "safety_stock": 20},
)

central_forecast = predict_hospital_inventory_demand(
    sku="SUP-IVF-004",
    days=7,
    issue_timestamp="2026-12-31T00:00:00+00:00",
    consumption_history_df=caller_cons_df,
    occupancy_history_df=caller_occ_df,
    current_hospital_stock=128,
    reorder_threshold=50,
)
```

### Unit Preservation & Stock Equations
- Native SKU units are strictly enforced (`SUP-GLV-001`/`SUP-MSK-002`: `boxes`, `SUP-SYR-003`/`SUP-OXY-006`: `units`, `SUP-IVF-004`: `bags`, `SUP-SUT-005`: `packs`, `SUP-SAN-007`: `bottles`, `SUP-BCT-008`: `tubes`). Cross-SKU evaluation averages scale-normalized **Mean Per-SKU WAPE** and **Mean Per-SKU R²** rather than summing incompatible raw units.
- Deterministic stock assessment:
  $$\text{projected\_stock\_balance} = \text{current\_stock} + \text{confirmed\_replenishments\_in\_window} - \text{predicted\_consumption}$$
  `earlier_stockout_before_replenishment` checks cumulative demand minus deliveries at `1d`, `3d`, `7d` checkpoints before endpoint arrival, and `recommended_replenishment_quantity` returns `None` with `inventory_policy_status="policy_not_configured"` unless explicit `inventory_policy={"target_stock_level": ...}` is provided.

### Measured Test Set Performance (`n = 1,920` rows, `2026-10-14` to `2026-11-30`)

| Horizon | PrevDayPersistence (WAPE / R²) | Historical7dAverage (WAPE / R²) | SeasonalNaive7d (WAPE / R²) | RandomForest (WAPE / R²) | XGBoost (WAPE / R² / Underpred) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `1d` | `0.2337 / 0.6220` | `0.1905 / 0.7395` | `0.2467 / 0.5873` | `0.1792 / 0.7631` | **`0.1786 / 0.7644`** (`0.2797`) |
| `3d` | `0.2190 / 0.6621` | `0.1310 / 0.8753` | `0.1552 / 0.8312` | `0.1191 / 0.8996` | **`0.1134 / 0.9075`** (`0.3698`) |
| `7d` | `0.2023 / 0.7068` | `0.1016 / 0.9267` | `0.1016 / 0.9267` | `0.0886 / 0.9444` | **`0.0799 / 0.9540`** (`0.4510`) |

- **7-Day Per-SKU XGBoost Results (Native Units):** `SUP-BCT-008` (`6.1875 tubes`, WAPE `0.0667`, R² `0.9730`), `SUP-GLV-001` (`4.3375 boxes`, WAPE `0.0771`, R² `0.9586`), `SUP-IVF-004` (`3.3083 bags`, WAPE `0.0794`, R² `0.9474`), `SUP-MSK-002` (`1.9042 boxes`, WAPE `0.0790`, R² `0.9552`), `SUP-OXY-006` (`1.7208 units`, WAPE `0.0769`, R² `0.9587`), `SUP-SAN-007` (`1.4750 bottles`, WAPE `0.0972`, R² `0.9193`), `SUP-SUT-005` (`1.3500 packs`, WAPE `0.0786`, R² `0.9700`), `SUP-SYR-003` (`11.1542 units`, WAPE `0.0839`, R² `0.9501`).
- **7-Day Surge vs Normal WAPE (XGBoost):** Normal (`n=680`): `0.0776` (underpred `0.4206`); Surge (`n=1,240`): `0.0810` (underpred `0.4677`).
- **7-Day Department WAPE (XGBoost):** `ER`: `0.0665`, `MED`: `0.0682`, `PED`: `0.0834`, `SURG`: `0.0990`, `ICU`: `0.1360`.

### Known Limitations & Integration Notes
- **Synthetic Data Only (`is_clinically_validated=False`):** Trained exclusively on 365-day synthetic data (`seed=42`, `ab5573ac...`).
- **Zero Historical Stockouts:** Because automated restocks prevented stockouts (`0` closing-stock zeros across `14,600` rows), historical consumption reflects unconstrained demand; real-world history containing stockouts would underestimate unconstrained demand.
- **Deterministic Endpoint Projection:** Stockout flags are deterministic arithmetic over predicted cumulative totals, not probabilistic service-level quantiles; downstream OR-Tools (`STEP 10`) can ingest `predicted_consumption_by_horizon` and explicit reorder policies (`lead_time`, `safety_stock`, `budget`).
- **Member 1 / Member 3 Integration:** `agents/tools/interfaces.py` and backend `inventory_items` currently track centralized hospital stock without `department_id`; use `predict_hospital_inventory_demand` for centralized SKU pools and `predict_inventory_demand` where departmental tracking is configured.



