# Member 2 Error, Status & Backend Handling Reference (`error_reference.md`)

Clear separation between **invalid caller inputs**, **missing model/environment dependencies**, **missing operational policies**, **valid-but-infeasible physical capacity**, **partial/feasible solutions**, and **post-solve validation failures**.

---

## 1. Typed Python Exceptions Raised by Member 2 Modules

| Exception Class | Defined In | Trigger Condition | Category | Recommended Backend HTTP / Agent Mapping |
| :--- | :--- | :--- | :--- | :--- |
| `InvalidDepartmentError` | `intelligence.forecasting.bed_forecast` | Department code empty or not in `{ER, MED, ICU, SURG, PED}` | **Invalid Input** | `422 Unprocessable Entity` / `400 Bad Request` (`INVALID_INPUT`) |
| `InvalidSKUError` | `intelligence.forecasting.inventory_forecast` | Unknown SKU outside `SUP-GLV-001..SUP-BCT-008` | **Invalid Input** | `422 Unprocessable Entity` (`INVALID_INPUT`) |
| `InvalidInventoryUnitError` | `intelligence.forecasting.inventory_forecast` | Caller unit mismatches SKU's canonical unit (e.g., `boxes` vs `tubes`) | **Invalid Input** | `422 Unprocessable Entity` (`INVALID_INPUT`) |
| `UnsupportedHorizonError` | `intelligence.forecasting.bed_forecast` | Horizon outside supported bundle values (`{1,6,12,24}` bed/adm, `{8,16,24}` staff, `{1,3,7}` inv) or non-integer | **Invalid Input** | `422 Unprocessable Entity` (`INVALID_HORIZON`) |
| `UnsupportedRoleError` | `intelligence.forecasting.staff_forecast` | Role not in `{doctor, nurse, support}` or bad shift category | **Invalid Input** | `422 Unprocessable Entity` (`INVALID_ROLE`) |
| `InvalidCapacityError` | `intelligence.forecasting.bed_forecast` | Negative bed/stock count, zero capacity, or `occ+avail+res+maint != total_capacity` | **Invalid Input** | `422 Unprocessable Entity` (`INVALID_STATE_SUM`) |
| `InvalidOperationalInputError` | `intelligence.forecasting.bed_forecast` | Omitted required live state/history DataFrame, malformed columns, NaN/Inf, invalid UTC timestamp | **Invalid Input** | `422 Unprocessable Entity` (`MISSING_LIVE_STATE`) |
| `InsufficientHistoryError` | `intelligence.forecasting.bed_forecast` | Fewer than required consecutive historical intervals (`169h` hourly or `31d` daily) or timestamp gaps | **Invalid Input** | `422 Unprocessable Entity` or `409 Conflict` (`INSUFFICIENT_HISTORY`) |
| `StaleOperationalInputError` | `intelligence.forecasting.bed_forecast` | Forecast `captured_at` / history older than freshness limit (`2.0h` bed/adm, `8.0h` staff, `1.0d` inv) or future-dated | **Stale State** | `409 Conflict` (`STALE_OPERATIONAL_STATE` — refresh DB snapshot) |
| `InvalidStaffingPolicyError` | `intelligence.forecasting.staff_forecast` | Non-dict `staffing_policy` or missing `min_required_staff`/`by_role_shift` | **Invalid Input** | `422 Unprocessable Entity` (`INVALID_POLICY`) |
| `InvalidInventoryPolicyError` | `intelligence.forecasting.inventory_forecast` | Malformed `inventory_policy` safety stock / target days values | **Invalid Input** | `422 Unprocessable Entity` (`INVALID_POLICY`) |
| `MissingModelArtifactError` | `intelligence.forecasting.bed_forecast` | Missing `.ubj`/`.joblib` or `model_metadata.json` in `model_dir` | **Unavailable Dependency** | `503 Service Unavailable` (`MODEL_ARTIFACT_MISSING`) — run `reproduce_artifacts.py` |
| `MissingOptimizationPolicyError` | `intelligence.optimization.schemas` | Required policy missing (`bed_compatibility_rules`, `critical_bed_policy_configured`, etc.) | **Missing Policy** | `422 Unprocessable Entity` or `412 Precondition Failed` (`MISSING_POLICY`) |
| `StaleSnapshotError` | `intelligence.optimization.schemas` | `OperationalResourceSnapshot` age exceeds `max_snapshot_staleness_mins` (`60.0`) | **Stale State** | `409 Conflict` (`STALE_SNAPSHOT` — re-query DB) |
| `InvalidOptimizationInputError` / `ValueError` | `intelligence.optimization.schemas` / optimizers | Duplicate `request_id`/`shift_id`/`bed_number`, unknown operation type, Pydantic `ValidationError` (`NaN`/`Inf`/bad interval) | **Invalid Input** | `422 Unprocessable Entity` (`INVALID_INPUT`) |
| `UnknownScenarioError` | `intelligence.simulation.scenario_config` | Unknown named scenario outside Scenario 1–10 registry | **Invalid Input** | `404 Not Found` / `422` (`UNKNOWN_SCENARIO`) |

---

## 2. Distinction Between Optimization Outcomes & Solver Statuses

Members 1 and 3 must **never** collapse solver statuses or confuse feasibility with optimality:

| `solver_status` | `fulfillment_status` | Operational Meaning | Execution Guidance |
| :--- | :--- | :--- | :--- |
| `"OPTIMAL"` | `"COMPLETE"` | Both Stage 1 (primary fulfillment) and Stage 2 (secondary queue-aging / transfer preferences) proved optimal; 100% of requests satisfied with 0 violations. | Ready to stage in `approval_actions` (`executable=False`, `requires_human_approval=True`). |
| `"OPTIMAL"` | `"PARTIAL"` or `"NONE"` | Optimal fulfillment achieved under `fulfillment_mode="partial"`; exhausted all valid physical capacity without violating hard constraints. | Present covered + uncovered requests clearly (`unallocated_requests` populated). |
| `"FEASIBLE"` | `"COMPLETE"` or `"PARTIAL"` | Valid feasible zero-violation plan found, **but optimality not proven** (e.g., Stage 1 or Stage 2 hit time limit on large batch, or `run_rule_based_baseline`). | Safe only if `constraint_violations == []`; disclose non-proven optimality cleanly. |
| `"INFEASIBLE"` | `"INFEASIBLE"` | Mathematical proof that **zero** valid plans satisfy all hard constraints simultaneously (e.g., `fulfillment_mode="strict"` shortage or missing mandatory emergency equipment). | Do **not** fabricate partial assignments (`proposed_assignments == []`); return `200 OK` structured infeasible assessment or agent escalation. |
| `"UNKNOWN"` | `"SOLVER_TIMEOUT"` | Solver time limit expired **before finding any feasible integer solution** (`objective_value=None`, `best_objective_bound=None`). | Never label as `"INFEASIBLE"`; retry with larger budget/smaller batch or surface `504`/`503` retryable timeout. |
| `"MODEL_INVALID"` | `"MODEL_INVALID"` | CP-SAT structural invalidation detected (`solver.Solve` status `MODEL_INVALID`). | Treat as internal bug (`500 Internal Server Error`); never propose assignments. |
| *Any* | `"CONFLICT"` (with non-empty `constraint_violations`) | Independent post-solve check (`validate_optimization_result`) rejected a proposed assignment (or stale/changed DB state failed revalidation). | Reject commit; log `approval_revalidation_failed` in `audit_logs`; require fresh snapshot & re-solve. |
