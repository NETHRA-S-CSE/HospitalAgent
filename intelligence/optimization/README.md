# HospitalAgent — Resource Allocation Optimization (STEP 10)

> **Synthetic Prototype Notice:** All optimization modules, synthetic test policies (`policy_source="synthetic_test_policy"`), and benchmark results in `intelligence/optimization/` are part of a **synthetic hospital operations prototype** (`is_clinically_validated=False`, `synthetic_only=True`). Outputs are non-executable proposals (`executable=False`, `requires_human_approval=True`) and must undergo authorized human review and live PostgreSQL constraint revalidation (`backend/services/approval_service.py`) prior to execution.

---

## 1. Architecture & Responsibility Separation

Member 2 implements mathematical optimization locally using **Google OR-Tools CP-SAT** (`ortools 9.15.6755`):
- `intelligence/optimization/schemas.py` — Provisional internal Pydantic v2 contracts (distinct from pending shared `contracts/api_contracts.json` and `contracts/data_schema.json`).
- `intelligence/optimization/constraints.py` — Reusable hard eligibility, working-hour accounting, rest-gap, maintenance/booking overlap, and snapshot freshness validators.
- `intelligence/optimization/solver_utils.py` — Deterministic CP-SAT model construction, nearest-minute integer scaling (`scale_hours_to_minutes`), bounded CPU configuration, and native status mapping (`OPTIMAL`, `FEASIBLE`, `INFEASIBLE`, `MODEL_INVALID`, `UNKNOWN`).
- `intelligence/optimization/bed_optimizer.py` — `optimize_bed_allocation`
- `intelligence/optimization/staff_optimizer.py` — `optimize_staff_allocation`
- `intelligence/optimization/equipment_optimizer.py` — `optimize_equipment_allocation`
- `intelligence/optimization/emergency_optimizer.py` — `optimize_emergency_resources` (coordinated joint bed + staff + equipment CP-SAT model)
- `intelligence/optimization/resource_optimizer.py` — `optimize_hospital_resources` (computational dispatcher preventing cross-stage double-booking) and `run_rule_based_baseline` (fair first-compatible greedy baseline).
- `intelligence/optimization/validation.py` — `validate_optimization_result` (independent post-solve constraint & snapshot verification outside CP-SAT).
- `intelligence/evaluation/optimization_evaluation.py` — Deterministic Scenario A–J benchmark runner & Matplotlib plot generator.

**Explicit Non-Ownership:** This package never performs LLM calls, Groq integration, LangGraph agent negotiation, approval workflows, PostgreSQL writes, REST API routing, or UI rendering.

---

## 2. Mathematical Formulations & Solver Configuration

### Integer Decision Variables
- **Bed Allocation:** $x_{p,b} \in \{0,1\}$ (1 if patient request $p$ is assigned bed $b$).
- **Staff Scheduling:** $y_{s,j} \in \{0,1\}$ (1 if staff member $s$ is assigned shift requirement $j$).
- **Equipment Allocation:** $z_{r,e} \in \{0,1\}$ (1 if equipment unit $e$ is assigned request $r$).
- **Emergency Bundles (Joint Model):** $f_r \in \{0,1\}$ linked simultaneously to $x^{(b)}_{r,b}$, $x^{(s)}_{r,s,\text{role}}$, and $x^{(e)}_{r,e,\text{type}}$ across shared time intervals $[s_r, e_r)$.

### Hard Constraints
1. **Beds:** At most one bed per request (`== 1` in `strict` mode); no overlapping intervals on any bed; occupied, maintenance, and unauthorized reserved beds excluded; ward compatibility rules, critical-care flags, locked bed assignments, cross-department transfer permissions, and department bed capacities enforced; occupancy forecasts never trigger assumed discharges.
2. **Staff:** Staff must have `confirmed_available=True`, `is_on_leave_or_absent=False`, matching role and required qualifications, within `confirmed_available_intervals`; no overlapping shifts; minimum rest period (`min_rest_hours_between_shifts`, e.g., `12h`) enforced against existing and proposed shifts; weekly hours scaled to integer minutes obey:
   $$\text{prior\_worked\_mins}_s + \text{external\_committed\_mins}_s + \sum_j \text{dur\_mins}_j \cdot y_{s,j} \le \text{limit\_mins}_s$$
   Staff already exceeding the limit (e.g., historical `56h > 48h` synthetic limit) are excluded (`sum_j y_{s,j} = 0`) and logged separately in `existing_historical_violations`.
3. **Equipment:** Exact `equipment_type` match; `status == "available"` (or authorized `reserved` match); `maintenance`, `in_use`, and patient-supporting (`supporting_patient_id`) excluded regardless of `utilization_pct`; `is_portable=True` and transfer setup `<= max_transfer_time_mins` required for cross-department transfers; maintenance and booking intervals cannot overlap.
4. **Emergency Bundles:** Mandatory bed, staff roles/qualifications, and equipment types must all be allocated together ($= \text{need} \cdot f_r$) unless both `fulfillment_mode == "partial"` and `allow_partial_bundle=True`.

### Soft Objectives & Two-Stage Lexicographic Guarantees (`ObjectiveWeightsConfig`, Updated STEP 13)
Optimization uses `solve_two_stage_lexicographic` so primary clinical fulfillment **never** degrades due to extreme wait or transfer penalties:
1. **Stage 1 (Primary):** Maximizes priority-weighted fulfillment (and locked-assignment preservation where applicable), locking `primary_expr >= stage1_value` as a hard lower bound.
2. **Stage 2 (Secondary):** Shares the remaining time budget to optimize bounded aging queue fairness (`+ effective_wait_aging_weight * min(waiting_time_mins, max_waiting_time_cap_mins)` — default cap `1,000,000` mins so older equal-priority waiters are strictly preferred over newer waiters), transfer minimization (`transfer_penalty = 150`), reserve buffers (`120`), overtime (`80`), and workload balance (`25`).
3. **Symmetric E2E Timing & Immutability:** `optimize_*` and `run_rule_based_baseline` both report consistent `end_to_end_decision_ms` alongside internal breakdown fields in `domain_details["latency_breakdown_ms"]` without mutating caller snapshots (`working_snap = snapshot.model_copy(deep=True)`).

### Solver Settings (`SolverConfig`)
- Default time limit: `5.0s`, single worker (`num_search_workers = 1`) for deterministic tests, `random_seed = 42`.
- Status mapping preserves native semantics: `OPTIMAL`, `FEASIBLE`, `INFEASIBLE`, `MODEL_INVALID`, `UNKNOWN` (timeout without a solution sets `objective_value=None` and `best_objective_bound=None`, never misreported as `INFEASIBLE`).

---

## 3. Public Function Signatures & Safe Forecast Integration

```python
optimize_bed_allocation(snapshot, requests, policy, *, forecast_context=None, reference_time=None, solver_config=None) -> OptimizationResult
optimize_staff_allocation(snapshot, shift_requirements, policy, *, forecast_context=None, reference_time=None, solver_config=None) -> OptimizationResult
optimize_equipment_allocation(snapshot, requests, policy, *, forecast_context=None, reference_time=None, solver_config=None) -> OptimizationResult
optimize_emergency_resources(snapshot, requests, policy, *, forecast_context=None, reference_time=None, solver_config=None) -> OptimizationResult
optimize_hospital_resources(operation_type, snapshot, *, policy, bed_requests=None, staff_shifts=None, equipment_requests=None, emergency_requests=None, forecast_context=None, reference_time=None, solver_config=None) -> OptimizationResult
run_rule_based_baseline(operation_type, snapshot, *, policy, bed_requests=None, staff_shifts=None, equipment_requests=None, emergency_requests=None, reference_time=None) -> OptimizationResult
validate_optimization_result(result, snapshot, *, policy, bed_requests=None, staff_shifts=None, equipment_requests=None, emergency_requests=None, reference_time=None) -> list[ConstraintViolation]
```

**Forecast Integration Safety (`ForecastPlanningContext`):** Outputs from `predict_bed_demand`, `predict_admission_demand`, `predict_staff_demand`, and `predict_inventory_demand` may populate soft reserve buffers (`additional_bed_reserve_by_dept`) or planning context, but **never** override hard constraints, invent patient admissions/discharges, confirm staff attendance, prove equipment availability, or claim stockout validation.

---

## 4. Execution & Test Commands

```powershell
# Run deterministic evaluation across Scenarios A-J + generate Matplotlib plots
.venv\Scripts\python.exe -m intelligence.evaluation.optimization_evaluation

# Run full Member 2 regression suite
.venv\Scripts\python.exe -m pytest tests/test_intelligence/ -v --durations=10
```

---

## 5. Measured Evaluation Results (Scenarios A–J)

Evaluation report: [`optimization_report.md`](../evaluation/optimization_report.md) | Metrics JSON: [`optimization_metrics.json`](../evaluation/optimization_metrics.json)

| Scenario | OR-Tools Status / Fulfillment | Fulfilled / Eligible | Rate | Latency (ms) | Baseline Rate (Latency ms) | Transfers (OR / Base) | Hard Violations |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Scenario_A_Normal_Operations` | `OPTIMAL` / `COMPLETE` | `5 / 5` | `100.00%` | `145.261` | `100.00%` (`6.182`) | `0 / 0` | `0` |
| `Scenario_B_Bed_Shortage` | `OPTIMAL` / `PARTIAL` | `3 / 5` | `60.00%` | `35.381` | `60.00%` (`1.514`) | `0 / 1` | `0` |
| `Scenario_C_Staff_Shortage` | `OPTIMAL` / `PARTIAL` | `1 / 3` | `33.33%` | `2.333` | `33.33%` (`0.995`) | `0 / 0` | `0` |
| `Scenario_D_Working_Hour_Constraints` | `OPTIMAL` / `COMPLETE` | `2 / 2` | `100.00%` | `1.815` | `100.00%` (`2.359`) | `2 / 1` | `0` (`1` historical `56h>48h` protected) |
| `Scenario_E_Equipment_Failure` | `OPTIMAL` / `COMPLETE` | `2 / 2` | `100.00%` | `1.242` | `100.00%` (`4.229`) | `1 / 1` | `0` |
| `Scenario_F_Emergency_Surge` | `OPTIMAL` / `PARTIAL` | `2 / 3` | `66.67%` | `11.949` | `66.67%` (`2.852`) | `0 / 3` | `0` |
| `Scenario_G_Conflicting_Resource_Requests` | `OPTIMAL` / `PARTIAL` | `2 / 3` | `66.67%` | `3.233` | `66.67%` (`1.106`) | `2 / 2` | `0` |
| `Scenario_H_Infeasible_Strict_State` | `INFEASIBLE` / `INFEASIBLE` | `0 / 5` | `0.00%` | `3.822` | `0.00%` (`1.264`) | `0 / 0` | `0` |

- **Scenario I (Missing Policy):** Fails fast with `MissingOptimizationPolicyError` (`bed_compatibility_rules` / `critical_bed_policy_configured` missing).
- **Scenario J (Stale Snapshot & Live Revalidation):** Raises `StaleSnapshotError` after `180.0 mins > 60.0 mins`; post-mutation independent validation detects `bed_occupied` when live bed state changes.

---

## 6. Known Limitations & Teammate Integration Instructions

1. **Pending Cross-Team Policies:** `max_weekly_hours = 48.0`, `min_rest_hours_between_shifts = 12.0`, ward compatibility tables (`DEFAULT_BED_RULES`), and priority weights remain provisional `synthetic_test_policy` defaults until Member 1 & Member 3 finalize `contracts/api_contracts.json` and `contracts/data_schema.json`.
2. **Historical Dataset Violations:** The 365-day synthetic dataset contains `4,056` scheduled and `2,211` worked staff-week records above `48h` (plus `0` scheduled night `support` staff in `ICU`/`SURG`/`PED`). Staff exceeding `max_weekly_hours` cannot receive additional assignments under strict optimization.
3. **Weak Staff Absence Signal:** STEP 8 XGBoost 8h absence recall is `1.28%`; attendance confirmation must come from live Member 3 shift/attendance records (`confirmed_available`), not ML predictions.
4. **Member 1 Adapter Mapping:** Member 1 tool adapters (`OptimizationProvider`, `StaffOptimizationProvider`) should convert strict complete bed/staff requests (`fulfillment_mode="strict"`, mapping `INFEASIBLE` -> `status="infeasible"`, `COMPLETE` -> `status="feasible"`), keeping `executable=False`.
5. **Member 3 Approval & Revalidation:** Member 3 should persist `AllocationProposal` items inside `ApprovalAction.proposed_payload` and call `validate_optimization_result` (or live PostgreSQL equivalents in `approval_service.py`) against current DB rows before applying mutations.
