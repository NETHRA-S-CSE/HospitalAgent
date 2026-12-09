# Member 2 Public Computational Interface Reference (`tool_reference.md`)

All computational modules are **pure local Python**: zero direct PostgreSQL connections, zero REST servers, zero LLM calls, and **zero automatic substitution of synthetic training CSVs** when live operational inputs are omitted.

All timestamps across forecasting, optimization, and simulation must be **timezone-aware UTC** (`ISO-8601` strings or `datetime(..., tzinfo=timezone.utc)`). Naive datetimes raise validation errors or are normalized consistently at schema validators where documented.

---

## 1. Forecasting Public Interfaces (`intelligence/forecasting/`)

### 1.1 Domain Contract Summary & Key Semantic Distinctions

| Domain | Function(s) | Supported Keys / Scope | Supported Horizons | Required History Depth | Freshness Guard | Model Version & Artifacts |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Bed** | `predict_bed_demand`, `forecast_bed_demand` | `ER, MED, ICU, SURG, PED` | `1, 6, 12, 24` hours | **>= `169` consecutive UTC hours** (`t-168h..t`) | `captured_at` within `2.0h` of `issue_timestamp` | `bed_xgb_v1.0.0` (`intelligence/trained_models/bed_forecast/`) |
| **Admissions** | `predict_admission_demand`, `predict_hospital_admission_demand` | `ER, MED, ICU, SURG, PED` | `1, 6, 12, 24` hours | **>= `169` consecutive UTC hours** (`t-168h..t`) | Latest history timestamp within `2.0h` of `issue_timestamp` | `admission_xgb_v1.0.0` (`intelligence/trained_models/admission_forecast/`) |
| **Staff** | `predict_staff_demand` | Depts `ER..PED`; roles `doctor, nurse, support`; shifts `day, evening, night` | `8, 16, 24` hours (next 1–3 8h shifts) | Completed shifts overlapping **>= 168h hourly context** ending `<= _latest_completed_shift_end(issue_ts)` | Latest completed shift within `8.0h` (`MAX_SHIFT_STALENESS_HOURS`) | `staff_xgb_v1.0.0` (`intelligence/trained_models/staff_forecast/`) |
| **Inventory** | `predict_inventory_demand`, `predict_hospital_inventory_demand`, `assess_inventory_stock` | 8 SKUs `SUP-GLV-001..SUP-BCT-008`; depts `ER..PED` | `1, 3, 7` days | **>= `31` consecutive UTC days** | Latest daily history within `1.0` day (`MAX_INVENTORY_STALENESS_DAYS`) | `inventory_xgb_v1.0.0` (`intelligence/trained_models/inventory_forecast/`) |

**Critical Domain Semantic Distinctions (Must Be Preserved by Callers & UI):**
1. **Bed occupancy vs incoming bed demand:** `predicted_occupied_beds` is point-in-time bed stock clipped to `[0, total_capacity]`, whereas `predicted_unmet_bed_demand` is predicted hourly overflow arrivals (not cumulative backlog). Both baselines and XGBoost use caller-provided `total_capacity` (`captured_at` validated).
2. **Accepted admissions vs incoming requests:** `predicted_admissions` forecasts successfully admitted patients over `(issue_ts, issue_ts + hours]`; `predicted_incoming_requests` forecasts total demand (`0 <= expected_admissions <= expected_incoming_requests` and `predicted_admissions <= predicted_incoming_requests` enforced continuously before rounding via `reconcile_admission_and_request_matrices`, while preserving `raw_expected_*`; NOT clipped at physical bed capacity because patient turnover allows cumulative admissions `> capacity`).
3. **Predicted staff availability vs confirmed attendance:** `predicted_available_staff` and `predicted_absent_staff` are statistical historical projections clipped to `[0, scheduled_roster_count]`. They **never** replace confirmed attendance (`confirmed_available=True`) in OR-Tools or live shift execution. Outputs explicitly expose `historical_feature_cutoff` (`shift_end_utc <= cutoff` and hourly occupancy `< cutoff`) plus `target_shift_status` (`ongoing_shift_estimate` when issued mid-shift for `8h`, vs `future_shift_forecast`).
4. **Staff assignment slots vs unique patient counts:** `predicted_assignment_slots` counts total staff-patient interaction slots during a shift, which exceeds unique department patient headcount.
5. **Unknown staffing policy behavior:** If `staffing_policy=None`, `predict_staff_demand` returns `required_staff=None`, `predicted_staff_shortage=None`, and `staffing_policy_status="policy_not_configured"` (never invents minimum safe ratios). When provided, `staffing_policy` must contain `{"min_required_staff": int}` or `{"by_role_shift": {"DEPT:role:shift": int}}`.
6. **Inventory consumption vs unconstrained demand & physical balance:** `predict_inventory_demand` predicts unconstrained cumulative SKU consumption (`>= 0`, preserving original SKU unit—cross-unit sums prohibited, monotonic across `1d <= 3d <= 7d`). `assess_inventory_stock` computes `projected_net_balance = current_stock + confirmed_in_window - predicted_consumption`, checking **every earlier checkpoint** (`1d, 3d`) so future deliveries never mask intermediate stockouts (`earlier_stockout_before_horizon=True`).

### 1.2 Actual Implemented Signatures & Master Plan Discrepancies

- `intelligence.forecasting.bed_forecast.predict_bed_demand(department: str, hours: int, *, operational_state: dict[str, Any] | None = None, history_df: pd.DataFrame | None = None, issue_timestamp: datetime | str | None = None, model_dir: Path | None = None) -> dict[str, Any]`
  - **Discrepancy Note:** *Master Plan* illustrated `predict_bed_demand(department, hours)` with 2 arguments; actual implementation requires keyword-only caller live state/history (`InvalidOperationalInputError` raised if omitted) so training CSVs are never impersonated as live hospital state. `forecast_bed_demand(department_code, forecast_hours, operational_state, history_df, issue_timestamp, model_dir=None)` provides positional live parameters.
  - **Required `operational_state` keys:** `department_code`, `total_capacity`, `occupied_beds`, `available_beds`, `reserved_beds`, `maintenance_beds`, `captured_at` (`occupied + available + reserved + maintenance == total_capacity > 0`).
  - **Required `history_df` columns:** `timestamp`, `department_code`, `total_capacity`, `occupied_beds`, `available_beds`, `reserved_beds`, `maintenance_beds`, `admissions_count`, `discharges_count`, `unmet_bed_demand` (+ optional `surge_active`).
- `intelligence.forecasting.admission_forecast.predict_admission_demand(department: str, hours: int, *, issue_timestamp: datetime | str | None = None, history_df: pd.DataFrame | None = None, operational_state: dict[str, Any] | None = None, model_dir: Path | None = None, max_staleness_hours: float = 2.0) -> dict[str, Any]`
- `intelligence.forecasting.admission_forecast.predict_hospital_admission_demand(hours: int, *, issue_timestamp: datetime | str, history_df: pd.DataFrame, operational_states: dict[str, dict[str, Any]] | None = None, model_dir: Path | None = None) -> dict[str, Any]`
  - **Discrepancy Note:** Added beyond the Master Plan's illustrative functions to forecast cumulative arrivals/admissions with optional `emergency_arrivals_count`.
- `intelligence.forecasting.staff_forecast.predict_staff_demand(department: str, hours: int | None = 8, *, role: str = "nurse", target_shift: str | None = None, issue_timestamp: datetime | str | None = None, shift_history_df: pd.DataFrame | None = None, hourly_occupancy_df: pd.DataFrame | None = None, operational_state: dict[str, Any] | None = None, staffing_policy: dict[str, Any] | None = None, model_dir: Path | None = None, max_staleness_hours: float = 8.0) -> dict[str, Any]`
  - **Discrepancy Note:** *Master Plan* had `(department, hours)`; implementation accepts shift length (`8/16/24`h) plus `role`, `target_shift`, `shift_history_df`, `hourly_occupancy_df`, and optional `staffing_policy`.
  - **Shift History Columns Required:** `shift_date`, `department_code`, `role`, `shift`, `shift_start_utc`, `shift_end_utc`, `availability_status`, `is_absent`, `workload_score`, `patients_assigned`.
- `intelligence.forecasting.inventory_forecast.predict_inventory_demand(sku: str, department: str, days: int = 7, *, issue_timestamp: datetime | str | None = None, consumption_history_df: pd.DataFrame | None = None, occupancy_history_df: pd.DataFrame | None = None, current_stock: int | None = None, reorder_threshold: int | None = None, unit: str | None = None, confirmed_replenishments: list[dict[str, Any]] | None = None, inventory_policy: dict[str, Any] | None = None, model_dir: Path | None = None, max_staleness_days: float = 1.0) -> dict[str, Any]`
- `intelligence.forecasting.inventory_forecast.predict_hospital_inventory_demand(sku: str, days: int = 7, *, issue_timestamp: datetime | str, consumption_history_df: pd.DataFrame, occupancy_history_df: pd.DataFrame, current_hospital_stock: int, reorder_threshold: int, unit: str | None = None, confirmed_replenishments: list[dict[str, Any]] | None = None, inventory_policy: dict[str, Any] | None = None, model_dir: Path | None = None) -> dict[str, Any]`
- `intelligence.forecasting.inventory_forecast.assess_inventory_stock(*, current_stock: int, predicted_consumption: int, forecast_days: int, reorder_threshold: int, issue_timestamp: datetime | str, predictions_by_horizon: dict[int, int] | None = None, confirmed_replenishments: list[dict[str, Any]] | None = None, inventory_policy: dict[str, Any] | None = None) -> dict[str, Any]`
  - **Note:** `confirmed_replenishments` entries require `quantity` plus either `arrival_day` (`int`, `0..forecast_days`) or `arrival_date` (`ISO UTC` / `YYYY-MM-DD`).

**Verified Sample Output (`predict_bed_demand("ER", 6, ...)` from [`examples/sample_outputs/forecasting_samples.json`](examples/sample_outputs/forecasting_samples.json)):**
```json
{
  "department": "ER",
  "forecast_hours": 6,
  "issue_timestamp": "2026-12-07T23:00:00+00:00",
  "target_timestamp": "2026-12-08T05:00:00+00:00",
  "current_occupancy": 15,
  "total_capacity": 20,
  "predicted_occupied_beds": 11,
  "predicted_unmet_bed_demand": 0,
  "predicted_shortage": 0,
  "data_source": "intelligence",
  "model_version": "bed_xgb_v1.0.0",
  "synthetic_only": true,
  "is_clinically_validated": false
}
```

---

## 2. Optimization Public Interfaces (`intelligence/optimization/`)

All optimizers validate `snapshot` staleness (`max_snapshot_staleness_mins = 60.0`), run two-stage lexicographic CP-SAT (`solve_two_stage_lexicographic` in `solver_utils.py`, using `add_interval_exclusivity_cliques` maximal overlap `AddAtMostOne` constraints, or deterministic single-copy greedy across all domains including `"multi_resource"` in `run_rule_based_baseline` with explicit `empty_request_batch` flagging), execute independent post-solve validation (`validate_optimization_result`), and return `OptimizationResult` (`executable=False`, `requires_human_approval=True`, `synthetic_only=True`, `is_clinically_validated=False`). Emergency failures separate blocking missing categories from atomic bundle rollbacks via `unallocated_requests` and `domain_details["unallocated_diagnostics"]`.

- `intelligence.optimization.bed_optimizer.optimize_bed_allocation(snapshot: OperationalResourceSnapshot, requests: list[PatientAllocationRequest], policy: OptimizationPolicyConfig, *, forecast_context: ForecastPlanningContext | None = None, reference_time: datetime | None = None, solver_config: SolverConfig | None = None) -> OptimizationResult`
- `intelligence.optimization.staff_optimizer.optimize_staff_allocation(snapshot: OperationalResourceSnapshot, shift_requirements: list[StaffShiftRequirement], policy: OptimizationPolicyConfig, *, forecast_context: ForecastPlanningContext | None = None, reference_time: datetime | None = None, solver_config: SolverConfig | None = None) -> OptimizationResult`
- `intelligence.optimization.equipment_optimizer.optimize_equipment_allocation(snapshot: OperationalResourceSnapshot, requests: list[EquipmentRequest], policy: OptimizationPolicyConfig, *, forecast_context: ForecastPlanningContext | None = None, reference_time: datetime | None = None, solver_config: SolverConfig | None = None) -> OptimizationResult`
- `intelligence.optimization.emergency_optimizer.optimize_emergency_resources(snapshot: OperationalResourceSnapshot, requests: list[EmergencyResourceRequest], policy: OptimizationPolicyConfig, *, forecast_context: ForecastPlanningContext | None = None, reference_time: datetime | None = None, solver_config: SolverConfig | None = None) -> OptimizationResult`
- `intelligence.optimization.resource_optimizer.optimize_hospital_resources(operation_type: OptimizationDomain, snapshot: OperationalResourceSnapshot, *, policy: OptimizationPolicyConfig, bed_requests: list[PatientAllocationRequest] | None = None, staff_shifts: list[StaffShiftRequirement] | None = None, equipment_requests: list[EquipmentRequest] | None = None, emergency_requests: list[EmergencyResourceRequest] | None = None, forecast_context: ForecastPlanningContext | None = None, reference_time: datetime | None = None, solver_config: SolverConfig | None = None) -> OptimizationResult`
- `intelligence.optimization.resource_optimizer.run_rule_based_baseline(operation_type: OptimizationDomain, snapshot: OperationalResourceSnapshot, *, policy: OptimizationPolicyConfig, bed_requests: list[PatientAllocationRequest] | None = None, staff_shifts: list[StaffShiftRequirement] | None = None, equipment_requests: list[EquipmentRequest] | None = None, emergency_requests: list[EmergencyResourceRequest] | None = None, reference_time: datetime | None = None) -> OptimizationResult`
- `intelligence.optimization.validation.validate_optimization_result(result: OptimizationResult, snapshot: OperationalResourceSnapshot, *, policy: OptimizationPolicyConfig, bed_requests: list[PatientAllocationRequest] | None = None, staff_shifts: list[StaffShiftRequirement] | None = None, equipment_requests: list[EquipmentRequest] | None = None, emergency_requests: list[EmergencyResourceRequest] | None = None, reference_time: datetime | None = None) -> list[ConstraintViolation]`

**Two-Stage Lexicographic Solver Guarantee Audit:**
- Stage 1 maximizes primary priority-weighted fulfillment within `solver_config.time_limit_seconds` (default `5.0s`), producing `OPTIMAL`, `FEASIBLE`, `INFEASIBLE`, `MODEL_INVALID`, or `UNKNOWN`.
- Only if Stage 1 succeeded (`OPTIMAL` or `FEASIBLE`) does Stage 2 optimize secondary objectives (`+ effective_wait_aging_weight * min(waiting_time_mins, max_waiting_time_cap_mins)` minus transfers/overtime/imbalance/shortfalls) subject to `primary_expr >= stage1_value`.
- **Honest Guarantee:** Global lexicographic optimality is reported (`solver_status="OPTIMAL"`) **only** when *both* Stage 1 and Stage 2 prove optimality; if Stage 1 was `FEASIBLE` (timeout before proof) or Stage 2 hits time limit, the returned `solver_status` is downgraded cleanly to `"FEASIBLE"`. Every accepted assignment still passes `validate_optimization_result(...)` independently of solver status.

---

## 3. Simulation Public Interfaces (`intelligence/simulation/`)

All simulation interfaces execute in virtual minutes via **SimPy 4.1.2**, enforcing atomic multi-resource commits and hiding planned length-of-stay from allocation policies.

- `intelligence.simulation.digital_twin.run_hospital_simulation(sim_config: SimulationConfig, scenario: ScenarioConfig, *, initial_state: HospitalState | None = None, initial_snapshot: OperationalResourceSnapshot | None = None, exogenous_trace: ExogenousEventTrace | None = None, policy: OptimizationPolicyConfig | None = None, forecast_context: ForecastPlanningContext | None = None, raw_dir: Path | None = None, tables: dict[str, pd.DataFrame] | None = None, dataset_fingerprint: str | None = None, use_raw_prior_hours: bool = False, event_log_csv_path: Path | None = None, event_log_json_path: Path | None = None) -> SimulationResult`
- `intelligence.simulation.scenarios.run_scenario(scenario_name: str | ScenarioConfig, *, duration_hours: float = 24.0, random_seed: int = 42, allocation_strategy: AllocationStrategyName = "optimized", start_timestamp: datetime | None = None, initial_state: HospitalState | None = None, initial_snapshot: OperationalResourceSnapshot | None = None, policy: OptimizationPolicyConfig | None = None, forecast_context: ForecastPlanningContext | None = None, raw_dir: Path | None = None, tables: dict[str, pd.DataFrame] | None = None, dataset_fingerprint: str | None = None, allocation_batch_mins: float = 0.0, enable_event_logging: bool = True) -> SimulationResult`
- `intelligence.simulation.scenarios.compare_allocation_strategies(scenario_name: str | ScenarioConfig, *, duration_hours: float = 24.0, random_seed: int = 42, start_timestamp: datetime | None = None, initial_snapshot: OperationalResourceSnapshot | None = None, policy: OptimizationPolicyConfig | None = None, raw_dir: Path | None = None, tables: dict[str, pd.DataFrame] | None = None, dataset_fingerprint: str | None = None, include_forecast_assisted: bool = False, verify_reproducibility: bool = False, allocation_batch_mins: float = 0.0) -> ScenarioComparisonResult`
- `intelligence.simulation.scenarios.run_what_if_analysis(scenario_configs: list[str | ScenarioConfig], *, duration_hours: float = 24.0, random_seed: int = 42, raw_dir: Path | None = None, allocation_batch_mins: float = 0.0) -> dict[str, Any]`

*Execution Note:* Full 24h–168h simulations can run `3–60s` per trajectory depending on scenario load; Member 3 should invoke simulations asynchronously/backgrounded outside synchronous REST latency paths. Run [`examples/run_all_examples.py`](examples/run_all_examples.py) to inspect live verified JSON samples in `examples/sample_outputs/`.
