# HospitalAgent — Final Member 2 Technical Report

> **Synthetic Prototype Boundary:** This technical report documents all Member 2 design, implementation, testing, bug-fixing, and benchmarking results on branch `feature/intelligence`. Every dataset, trained model, optimization run, and simulation trajectory is **100% synthetic** (`synthetic_only=True`, `is_clinically_validated=False`, `executable=False`). No real clinical outcomes or patient records were used.

---

## 1. Project Objective & Member 2 Contribution

HospitalAgent is a multi-member AI operations decision-support prototype for hospital resource forecasting, allocation optimization, and what-if simulation. Member 2 owns the computational **`intelligence/`** and **`datasets/`** layers:
- Deterministic synthetic hospital data generation (`13` linked CSV tables over `365` days).
- Leakage-safe time-series feature engineering & multi-horizon **XGBoost** demand forecasting (`bed`, `admission`, `staff`, `inventory`).
- Exact constrained **Google OR-Tools CP-SAT** optimization with independent post-solve constraint validation.
- Virtual-minute **SimPy** discrete-event hospital digital twin & paired multi-seed benchmarking.
- Provisional integration contracts, error guides, reproducibility tooling, and **80 automated tests**.

---

## 2. Architecture & Technology Stack

Three strictly decoupled sub-packages execute locally in **Python `3.12.16`** without touching PostgreSQL, FastAPI, or Groq LLMs:
- **Forecasting Stack:** `pandas 3.1.2`, `numpy 2.5.5`, `scikit-learn 1.9.1`, `xgboost 3.4.1`, `joblib 1.6.0`
- **Optimization Stack:** `ortools 9.15.6755` (`cp_model.CpModel` / `CpSolver`), `pydantic 2.14.4`
- **Simulation & Benchmarking Stack:** `simpy 4.1.2`, `matplotlib 3.11.2`, `pytest 9.2.0`

Every computational module enforces fail-closed guards: callers supply live operational snapshots/histories and explicit policy configurations; `validate_optimization_result` independently re-verifies every proposed assignment outside CP-SAT.

---

## 3. Synthetic Datasets & Data Preprocessing

- Generated via [`datasets/generate_data.py`](../datasets/generate_data.py) (`seed=42`, `2025-12-08T00:00:00Z` to `2026-12-07T23:00:00Z`, `SHA-256 = b088fc9cc274d83c0f8e353aa3268ca817319a31612eef08082d8fb6336f9274`).
- `5` departments (`ER=20, MED=50, ICU=16, SURG=24, PED=20`, total `130` beds), `78` staff, `68` equipment assets, `8` centralized inventory SKUs, `25,671` patient admissions (`704` unmet demand rows), `43,800` hourly bed occupancy rows, `28,470` staff shift rows, `14,600` daily inventory consumption rows, `24,820` equipment availability rows, `8,760` ER emergency rows, and `21,918` waiting observations.
- **Chronological Splitting (`preprocessing.py` & `feature_engineering.py`):** Strict `70% / 15% / 15%` chronological splits enforcing both `issue_timestamp` and maximum target horizon end-timestamp boundary separation (`target_timestamp <= boundary_end`) to eliminate target-window leakage.

---

## 4. Forecasting Methodology & Held-Out Performance (`forecasting_summary.csv`)

All models were trained strictly on train splits, tuned strictly on validation splits, and evaluated once on held-out test splits (`seed=42`, training durations on CPU: Bed `215.96s`, Admission `265.47s`, Staff `444.58s`, Inventory `143.10s`):

| Domain | Target & Horizon | Best Model | Held-Out `n` | MAE | RMSE | WAPE | R² | Key Strength / Honest Limitation |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Bed** (`bed_xgb_v1.0.0`) | `occupied_beds` (`1h`) | `XGBoost` | `6,450` | **`0.6566`** beds | `1.0450` | `3.68%` | **`0.9875`** | Strong short-horizon tracking across all 5 wards. |
| **Bed** (`bed_xgb_v1.0.0`) | `occupied_beds` (`6h` / `24h`) | `XGBoost` | `6,450` | `1.7118` / `2.6149` | `2.2927` / `3.3513` | `9.61%` / `14.71%` | `0.9396` / `0.8699` | Captures diurnal cycles cleanly; `unmet_bed_demand` sparse (`R² = 0.003` at `1h`). |
| **Admission** (`admission_xgb_v1.0.0`) | `cum_admissions` (`24h`) | `XGBoost` (dept-spec) | `6,450` | `2.5160` pts | `3.3216` | `18.43%` | `0.8990` | Monotonic cumulative curves; **underpredicts sudden emergency surges** (`cum_incoming_requests 1h XGB R² = 0.1425`, `MSE_mean < 0` on peak shifts). |
| **Staff** (`staff_xgb_v1.0.0`) | `available_staff` (`8h` / `24h`) | `XGBoost` | `2,430` | `0.1407` / `0.1350` | `0.3986` / `0.3892` | `8.81%` / `8.45%` | `0.8557` / `0.8628` | Strong roster-bounded attendance & `mean_workload_score` (`8h R² = 0.6443`, `assignment_slots RF 8h R² = 0.9233`). |
| **Staff** (`staff_xgb_v1.0.0`) | `absent_staff` (`8h` / `24h`) | `XGBoost` | `2,430` | `0.1362` / `0.1354` | `0.3928` / `0.3918` | `100.00%` | `-0.1367` / `-0.1356` | **Weak absence prediction:** random unscheduled stochastic absences lack strong deterministic predictors (`F1 = 0.0247..0.0520`). |
| **Inventory** (`inventory_xgb_v1.0.0`) | `cum_consumed` (`1d` / `3d` / `7d`) | `XGBoost` | `1,920` | — (`scale-norm`) | — | `17.86%` / `11.34%` / **`7.99%`** | `0.7644` / `0.9075` / **`0.9540`** | Preserves SKU-native units and checks intermediate checkpoints (`1d, 3d`) before replenishments arrive. |

---

## 5. Mathematical Optimization Formulation & Lexicographic Audit

Implemented across `bed_optimizer.py`, `staff_optimizer.py`, `equipment_optimizer.py`, `emergency_optimizer.py`, and `resource_optimizer.py` using **`solve_two_stage_lexicographic(...)`** (`solver_utils.py`):
- **Stage 1 (Primary Objective):** Strictly maximizes priority-weighted request fulfillment (`critical=10, urgent=5, standard=2, scheduled=1`, plus partial component credits only when explicitly permitted) subject to hard clinical/capacity/working-hour (`48h` weekly limit, `12h` rest gap)/maintenance/atomic emergency bundle constraints.
- **Stage 2 (Secondary Preferences):** Locks `primary_expr >= stage1_value` and shares remaining solver budget (`max(0.05s, budget - elapsed)`) to maximize bounded FIFO aging (`+ effective_wait_aging_weight * min(waiting_time_mins, max_waiting_time_cap_mins)` where default cap = `1_000_000` min) while minimizing transfers (`150`), reserve shortfalls (`120`), overtime (`80`), and workload imbalance (`25`).
- **Proven Guarantee Boundary:** `solver_status="OPTIMAL"` is returned *only* when both Stage 1 and Stage 2 finish `OPTIMAL`. If Stage 1 or Stage 2 hits time limit (`FEASIBLE`), global lexicographic optimality is **not claimed** (`solver_status="FEASIBLE"`). Independent validation (`validate_optimization_result`) still validates every plan independently of solver status.
- **Scenarios A–J & Scalability (`optimization_scalability.csv`):** `0` hard constraint violations across all Scenarios A–J; Scenario H strict shortage returns `INFEASIBLE` (`0` fabricated allocations); Scenario I missing policy raises `MissingOptimizationPolicyError`; Scenario J stale/occupied live change rejected cleanly (`bed_occupied`). At concurrent static batches `N = 50` (`39` beds) and `N = 200` (`156` beds), OR-Tools achieved **`80.0%` vs `78.0%`** (`153.10 ms` vs `2.11 ms`) and **`86.0%` vs `85.5%`** (`6108.35 ms` `FEASIBLE` vs `22.09 ms`).

---

## 6. Digital Twin Simulation, STEP 12 Findings, STEP 13 Fixes & Post-Fix Results

### 6.1 Experiment Accounting (Pre-Fix & Post-Fix Parity)
- **Main + Multi-Day Suite:** `124` paired runs (`248` individual simulations = `200` 24h runs across `10` scenarios × `10` seeds `101..110` + `24` `72h` runs + `24` `168h` runs across `4` scenarios × `3` seeds `101..103`), `0` failed runs.
- **Separate Causal Forecast-Assisted Probe:** `6` paired runs (`normal_operations`, `emergency_surge` × seeds `101..103`, executing `rule_based`, `optimized`, and `forecast_assisted` -> `6` unique `forecast_assisted` trajectories; kept strictly separate from the `248`-run count).

### 6.2 Four STEP 12 Defects Remediated in STEP 13 (`evaluation/post_fix/`)
1. **Defect A (Cross-Department Head-of-Line Starvation):** Global `waiting_list[:25]` replaced with `select_department_fair_batch(...)` round-robin department selection (`PED` admission restored `0/1 -> 1/1` despite `26` blocked `MED` waiters).
2. **Defect B (Reverse-Aging LIFO Inversion):** Wait term corrected to positive bounded aging reward (`+ effective_wait_aging_weight * capped_wait_mins`) so older equal-priority waiters (`100m`) strictly beat newer waiters (`10m`).
3. **Defect C (Unbounded Wait Break-Even Override):** Two-stage lexicographic solver guarantees waits `>= 49,925..1,000,000` mins never cancel valid primary fulfillment (`audit_lexicographic_objective_scaling()["guarantee_holds_unbounded_waits"] == True`).
4. **Defect D & Queue Conservation Drift:** Replaced `solver.Solve()`-only timing & repeated `snapshot.model_copy(deep=True)` loops with single-copy in-place baseline tracking and uniform `time.perf_counter_ns()` E2E vs solver-only metrics; stored unrounded float simulation timestamps (`max_queue_conservation_error_mins` reduced from `0.50` min to **`0.0` min** across all `248` runs).

### 6.3 Post-Fix Simulation Performance (`before_after_comparison.csv` & `corrected_benchmark_summary.csv`)

| Experiment (`n` pairs) | Pre-Fix Opt Fulfill | Post-Fix Opt Fulfill | Post - Pre Gain (pp) | Post-Fix Rule Fulfill | Opt - Rule Post-Fix Diff (95% CI) | Opt Restricted Wait Change |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `emergency_surge` (24h, `10`) | 35.97% | **45.04%** | **+9.07 pp** | 45.04% | `0.0 pp` `[0.0, 0.0]` | **-36.30 m** |
| `combined_crisis` (24h, `10`) | 28.07% | **37.08%** | **+9.01 pp** | 37.08% | `0.0 pp` `[0.0, 0.0]` | **-42.88 m** |
| `capacity_expansion` (24h, `10`) | 46.48% | **54.79%** | **+8.31 pp** | 54.79% | `0.0 pp` `[0.0, 0.0]` | **-25.86 m** |
| `prolonged_high_demand` (24h, `10`) | 47.21% | **51.89%** | **+4.68 pp** | 51.89% | `0.0 pp` `[0.0, 0.0]` | **-14.51 m** |
| `bed_shortage` (24h, `10`) | 27.13% | **28.17%** | **+1.04 pp** | 28.17% | `0.0 pp` `[0.0, 0.0]` | **-5.69 m** |
| `normal_operations` (24h, `10`) | 65.90% | **66.87%** | **+0.97 pp** | 67.12% | `-0.247 pp` `[-0.74, 0.0]` | **-5.22 m** |
| `emergency_surge` (`168h`, `3`) | 11.36% | **23.38%** | **+12.02 pp** | 23.38% | `0.0 pp` `[0.0, 0.0]` | **-612.15 m** |
| `combined_crisis` (`168h`, `3`) | 12.99% | **19.52%** | **+6.53 pp** | 19.52% | `0.0 pp` `[0.0, 0.0]` | **-331.12 m** |

- **Critical Scientific Insight:** Fixing shared queue starvation lifted both strategies by `+1` to `+12 pp`, after which **`15` of `18`** scenario-horizon groups show **`0.0 pp`** difference between greedy `rule_based` and OR-Tools `optimized`. OR-Tools does *not* universally outperform greedy rules in sequential arrival-driven sweeps, while imposing higher mean E2E latency (`42.539 ms` vs `22.511 ms` across 248 runs). Zero hard violations and zero validation failures occurred in all runs (`0 / 248`).

---

## 7. Automated Testing, Integration Interfaces & Conclusion

- **Automated Verification:** **`80` Pytest tests** (`tests/test_intelligence/`) cover forecasting leakage/inference/bounds, optimization constraints/lexicography/latency, queue fairness, simulation conservation, edge cases, and all 18 public interfaces. Zero skipped tests.
- **Integration Readiness:** Detailed Member 1 & Member 3 handover specs, schema mappings, error handling guides, runnable examples, and provisional contracts live under `intelligence/integration/` awaiting team sign-off into `contracts/api_contracts.json` and `contracts/data_schema.json`.
- **Conclusion:** Member 2 computational modules are verified, reproducible, bug-free across 80 automated checks and 248 post-fix simulation runs, and ready for Member 1/Member 3 integration and joint approval-workflow validation.
