# HospitalAgent Member 2 — Demonstration Guide (`DEMO_GUIDE.md`)

> **Selected Synthetic Demonstrations:** Commands below showcase representative capabilities across ML forecasting, OR-Tools optimization, SimPy digital twin what-if stress scenarios, and STEP 13 post-fix evaluation plots. All inputs and outputs are **100% synthetic** (`synthetic_only=True`, `is_clinically_validated=False`).

---

## 1. Environment Startup & Artifact Readiness

```powershell
# Activate / verify Python 3.12.16 virtual environment and confirm all trained models & CSVs
.\.venv\Scripts\python.exe -m intelligence.reproduce_artifacts --verify-only

# View 13 synthetic CSV summary counts & verify deterministic seed=42 data present
.\.venv\Scripts\python.exe -c "import pandas as pd, pathlib; [print(p.name, len(pd.read_csv(p))) for p in sorted(pathlib.Path('datasets/raw').glob('*.csv'))]"
```
Expected raw counts include `departments.csv (5)`, `beds.csv (130)`, `staff_members.csv (78)`, `staff_shift_history.csv (28,470)`, `patient_admissions.csv (25,671)`, `bed_occupancy_history.csv (43,800)`, `inventory_items.csv (8)`, and `inventory_consumption_history.csv (14,600)`.

---

## 2. Forecasting Demonstrations (All 4 Domains)

Run the standalone verified forecasting showcase (covers Bed `6h` ER, Admission `24h` ER & Hospital `6h`, Staff `8h` nurse with & without policy, Inventory `7d` gloves + standalone earlier-stockout check):

```powershell
.\.venv\Scripts\python.exe -m intelligence.integration.examples.forecasting_examples
```

**Expected Output Highlights ([`integration/examples/sample_outputs/forecasting_samples.json`](integration/examples/sample_outputs/forecasting_samples.json)):**
- **Bed Forecast (`ER`, `6h`):** `predicted_occupied_beds = 11` (clipped to `total_capacity = 20`), `predicted_unmet_bed_demand = 0`, `model_version = "bed_xgb_v1.0.0"`.
- **Admission Forecast (`ER`, `24h`):** `predicted_admissions = 31`, `predicted_incoming_requests = 32`, `predicted_expected_overflow = 1`.
- **Staff Forecast (`ER`, `nurse`, `8h`):** Without `staffing_policy`, returns `required_staff = null`, `predicted_staff_shortage = null`, `staffing_policy_status = "policy_not_configured"`; with `min_required_staff = 6`, computes `predicted_staff_shortage` honestly from `predicted_available_staff` while noting `staff_shift_history.csv` contains synthetic `>48h` weeks.
- **Inventory Shortage Demo (`standalone_stock_assessment`):** Demonstrates `current_stock = 120` with a confirmed day-5 replenishment (`arrival_day = 5, quantity = 100`) checking day-1/day-3 checkpoints cleanly so late restocks never hide early depletion (`earlier_stockout_before_horizon`, `earliest_stockout_day`).

Reference plots: `intelligence/evaluation/plots/bed_forecast_*.png`, `admission_forecast_*.png`, `staff_forecast_*.png`, `inventory_forecast_*.png`.

---

## 3. Optimization Demonstrations (Shortages, Working Hours, Failures, Bundles & Infeasible)

### 3.1 Coordinated Domain & Multi-Resource Showcase
```powershell
.\.venv\Scripts\python.exe -m intelligence.integration.examples.optimization_examples
```
Inspects `bed_optimization`, `staff_optimization`, `equipment_optimization`, atomic `emergency_optimization` (`ER-101` + `DOC-ER-01` + `NUR-ER-01` + `EQ-VENT-001`), `multi_resource_optimization`, `rule_based_baseline`, and `independent_revalidation_violations_count = 0` (`executable=False`, `requires_human_approval=True`).

### 3.2 Selected Constraint Demonstrations (Scenarios A–J)
```powershell
# Re-run deterministic Scenarios A-J verification suite (Bed Shortage B, Staff 48h Limit D, Equipment Failure E, Strict Infeasible H, Missing Policy I, Stale/Revalidation J)
.\.venv\Scripts\python.exe -m intelligence.evaluation.optimization_evaluation
```
Key scenarios demonstrated in [`evaluation/post_fix/optimization_metrics.json`](evaluation/post_fix/optimization_metrics.json):
- **Bed Shortage (`Scenario_B_Bed_Shortage`):** `3/5` beds allocated prioritizing critical/urgent requests with `0` transfers vs `1` greedy transfer; `OPTIMAL`, `PARTIAL`, `0` violations.
- **Staff Weekly-Hour Enforcement (`Scenario_D_Working_Hour_Constraints`):** Staff with prior + external hours violating `48h` (e.g., `56h` historical week) are excluded cleanly (`2/2` compliant slots filled, `0` proposed violations).
- **Equipment Failure Contingency (`Scenario_E_Equipment_Failure`):** Broken/maintenance items excluded (`is_available_for_use=False`); portable substitutes assigned (`2/2`, `0` violations).
- **Strict Infeasible State (`Scenario_H_Infeasible_Strict_State`):** `5` requests vs `3` beds under `fulfillment_mode="strict"` returns `solver_status="INFEASIBLE"`, `proposed_assignments=[]` (`0` fabricated beds).

---

## 4. Digital Twin & Pre-Fix vs Post-Fix Simulation Demonstrations

```powershell
# 1. Interactive CLI what-if comparison: Emergency Surge 24h (Rule-Based vs OR-Tools)
.\.venv\Scripts\python.exe -m intelligence.simulation.run_simulation --scenario emergency_surge --duration-hours 24 --seed 42 --compare

# 2. All 4 simulation example modes (4h paired comparison & what-if: emergency_surge vs capacity_expansion)
.\.venv\Scripts\python.exe -m intelligence.integration.examples.simulation_examples

# 3. Run STEP 13 Defect A/B/C/D regressions & targeted scenarios cleanly
.\.venv\Scripts\python.exe -m intelligence.evaluation.post_fix_benchmark --phase targeted
```

**Pre-Fix vs Post-Fix Visualization Plots (`intelligence/evaluation/post_fix/plots/`):**
- `before_after_fulfillment_comparison.png` — Shows `emergency_surge` rising from `35.97%` to `45.04%` and `combined_crisis` from `28.07%` to `37.08%`.
- `before_after_multiday_comparison.png` — Shows 168h `emergency_surge` doubling from `11.36%` to `23.38%`.
- `before_after_waiting_time_comparison.png` — Restricted all-arrival wait reduction across all 10 scenarios.
- `post_fix_allocation_latency_breakdown.png` — Consistent E2E latency (`22.51 ms` rule vs `42.54 ms` OR-Tools).
- `post_fix_queue_conservation_verification.png` — Zero queue-conservation error (`0.0` min max across 248 runs).
