# HospitalAgent — Integration Contract & Data Schema Review (Member 2)

> **Status:** Read-only cross-branch contract review executed on branch `feature/intelligence`.  
> **Official Plans:** `Plans/HospitalAgent_Master_Plan.md` (v1.0) and `Plans/Member_2_ML_Optimization_Plan.md`.  
> **Important Notice:** Neither `contracts/api_contracts.json` nor `contracts/data_schema.json` exists on any branch yet. Every database model, Pydantic schema, service, and agent protocol cited below is **provisional** and subject to cross-team sign-off before locking final shared contracts.

---

## 1. Inspected Sources and Git Commit Hashes

| Branch / Source | Commit Hash | Inspected Files | Classification |
| :--- | :--- | :--- | :--- |
| `feature/intelligence` (local HEAD) | `3f66da2f6471f9ae780d752eaa5a24a7f24d6e79` | `backend/database/models.py`, `requirements.txt`, `Plans/*.md` | Base Milestone 3 commit |
| `origin/feature/fullstack` (Member 3) | `a6e85f7a75f88aa5c0ed8a6f0c4b68e4b414d650` | `backend/database/models.py`, `backend/database/seed.py`, `backend/schemas/*.py`, `backend/services/*.py`, `frontend/src/types/operationsInsights.ts`, `frontend/src/services/mockOperationsInsights.ts` | Provisional Backend & Frontend |
| `origin/feature/agents` (Member 1) | `1a8b54162e0dc81dc5f47d4b9c5f71a17fce10b4` | `agents/core/enums.py`, `agents/core/models.py`, `agents/core/forecast_models.py`, `agents/core/planning_models.py`, `agents/core/staff_models.py`, `agents/core/staff_forecast_models.py`, `agents/core/staff_optimization_models.py`, `agents/tools/interfaces.py`, `agents/tools/*_adapter.py`, `agents/tools/mock_*.py`, `agents/emergency_agent.py`, `agents/inventory_agent.py`, `agents/equipment_agent.py`, `agents/patient_flow_agent.py` | Provisional Agent Protocols & Mocks |
| `contracts/api_contracts.json` | — | **Not present** on `feature/intelligence`, `origin/feature/fullstack`, or `origin/feature/agents` | Missing Shared Contract |
| `contracts/data_schema.json` | — | **Not present** on `feature/intelligence`, `origin/feature/fullstack`, or `origin/feature/agents` | Missing Shared Contract |

---

## 2. Existing Database Schema Mapping (Provisional Member 3 ORM)

All SQLAlchemy models in `backend/database/models.py` are identical across `3f66da2`, `origin/feature/fullstack` (`a6e85f7`), and `origin/feature/agents` (`1a8b541`). They represent **current-state operational tables** only (no historical time-series tables).

| Table | Columns, Types & Constraints | Relationships & Notes |
| :--- | :--- | :--- |
| `departments` | `id: int` (PK), `code: str(32)` (unique, not null, indexed), `name: str(120)` (not null), `floor: str(32) \| None`, `created_at: datetime(tz=True)` | Parent of `beds`, `staff_members`, `equipment_items`. No static `capacity` column; bed capacity is row count in `beds`. |
| `beds` | `id: int` (PK), `bed_number: str(32)` (unique, not null, indexed), `department_id: int` (FK `departments.id`, `RESTRICT`), `ward_type: str(64)` (default `"general"`), `status: str(32)` (default `"available"`, indexed), `is_critical: bool` (default `False`), `updated_at: datetime(tz=True)` | Seeded `ward_type` values: `"emergency"`, `"general"`, `"icu"`, `"surgical"`, `"pediatric"`. Provisional `BedStatus`: `"available"`, `"occupied"`, `"reserved"`, `"maintenance"`. |
| `staff_members` | `id: int` (PK), `employee_code: str(32)` (unique, not null, indexed), `full_name: str(120)`, `role: str(64)` (indexed), `department_id: int` (FK `departments.id`, `RESTRICT`), `shift: str(32)` (default `"day"`), `availability_status: str(32)` (default `"available"`, indexed), `workload_score: float` (default `0.0`), `updated_at: datetime(tz=True)` | Provisional `StaffShift`: `"day"`, `"evening"`, `"night"`. Provisional `StaffAvailabilityStatus`: `"available"`, `"on_duty"`, `"busy"`, `"off_duty"`, `"on_leave"`. Schema bounds `workload_score` to `0.0..100.0`. |
| `inventory_items` | `id: int` (PK), `sku: str(64)` (unique, not null, indexed), `name: str(160)`, `category: str(64)` (indexed), `quantity: int` (default `0`), `reorder_threshold: int` (default `10`), `unit: str(32)` (default `"units"`), `updated_at: datetime(tz=True)` | **No `department_id` foreign key** (hospital-wide pool). `InventoryRead` computes `is_low_stock = (quantity <= reorder_threshold)`. |
| `equipment_items` | `id: int` (PK), `asset_tag: str(64)` (unique, not null, indexed), `name: str(160)`, `department_id: int \| None` (FK `departments.id`, `SET NULL`), `status: str(32)` (default `"available"`, indexed), `utilization_pct: float` (default `0.0`), `updated_at: datetime(tz=True)` | Provisional `EquipmentStatus`: `"available"`, `"in_use"`, `"maintenance"`, `"reserved"`. No dedicated `equipment_type` column in DB (only `name` and `asset_tag` prefixes like `EQ-VENT-*`, `EQ-MON-*`). |
| `approval_actions` | `id: int` (PK), `plan_reference: str(64)` (unique, indexed), `requested_by_agent: str(64)`, `action_type: str(64)`, `summary: str(255)`, `reasoning: str \| None`, `proposed_payload: JSON`, `status: str(32)` (`"pending"`), `reviewed_by`, `review_note`, `created_at`, `reviewed_at` | Stores proposed resource changes. `backend/services/approval_service.py` currently supports live constraint revalidation only for `action_type == "bed_reallocation_proposal"` (`bed_number`, `target_status`). |
| `audit_logs` | `id: int` (PK), `actor: str(120)`, `action_type: str(64)`, `entity_type: str(64)`, `entity_id: str(64)`, `details: JSON`, `created_at: datetime(tz=True)` | Immutable record of approval decisions, failed revalidations, and executions. |

---

## 3. Confirmed vs. Missing Hospital Dataset Requirements

### Confirmed Seeded Values (`backend/database/seed.py`, commit `a6e85f7`)

- **Departments (`code` / `name` / `floor`)**:
  - `ER` / `"Emergency"` / `"Floor 1"`
  - `MED` / `"General Medicine"` / `"Floor 2"`
  - `ICU` / `"ICU"` / `"Floor 3"`
  - `SURG` / `"Surgery"` / `"Floor 4"`
  - `PED` / `"Pediatrics"` / `"Floor 2"`
- **Staff Roles**: `"doctor"`, `"nurse"`, `"support"`
- **Inventory Categories & Units**:
  - Categories: `"ppe"`, `"consumables"`, `"iv_fluids"`, `"surgical"`, `"respiratory"`, `"hygiene"`, `"diagnostics"`
  - Units: `"boxes"`, `"units"`, `"bags"`, `"packs"`, `"bottles"`, `"tubes"`
- **Equipment Examples**: Mechanical ventilators (`EQ-VENT-*`), wheelchairs (`EQ-WCH-*`), patient monitors (`EQ-MON-*`), smart infusion pumps (`EQ-INF-*`).

### Gap Analysis by Domain Entity

| Domain | Confirmed / Provisional Columns | Missing Columns Needed for Member 2 ML / Optimization / SimPy (Proposed) |
| :--- | :--- | :--- |
| **Departments** | `code`, `name`, `floor` | Explicit bed/staff target capacity baseline if scaling beyond 15-bed seed data (`total_capacity` vs live `beds` table count). |
| **Beds** | `bed_number`, `department_id`/`department_code`, `ward_type`, `status`, `is_critical`, `updated_at` | Historical hourly/daily bed occupancy snapshots (`occupied_beds`, `available_beds`, `reserved_beds`, `maintenance_beds`, `bed_turnaround_mins`). |
| **Patient Admissions** | **None in DB or schemas** | Synthetic patient ID (`patient_id`), `admission_timestamp`, `discharge_timestamp`, `department_code`, `priority_level` / acuity classification (e.g., triage levels), `waiting_time_mins`, `length_of_stay_hours`, `is_emergency`. |
| **Staff** | `employee_code`, `role`, `department_id`/`department_code`, `shift`, `availability_status`, `workload_score`, `updated_at` | Explicit `qualifications` / certifications list, shift start/end clock hours, `max_working_hours_per_shift` / weekly overtime limit, and historical shift demand logs. |
| **Equipment** | `asset_tag`, `name`, `department_id`/`department_code`, `status`, `utilization_pct`, `updated_at` | Explicit `equipment_type` (e.g., `ventilator`, `monitor`, `infusion_pump`, `wheelchair`), mobility/reassignment compatibility (`is_portable`, `compatible_departments`), and maintenance window timestamps. |
| **Inventory** | `sku`, `name`, `category`, `quantity`, `reorder_threshold`, `unit`, `updated_at` | Historical daily/hourly consumption records (`timestamp`, `sku`, `department_code`, `quantity_consumed`, `unit`, `restock_lead_time_hours`). |

---

## 4. Existing Agent Tool Interfaces vs. Mocks (`origin/feature/agents`, commit `1a8b541`)

### Provisional Protocol Interfaces (`agents/tools/interfaces.py`)

Member 1 enforces runtime validation wrappers around provider protocols that Member 2 is expected to satisfy when `data_source == DataSource.INTELLIGENCE` (`"intelligence"`):

1. **`ForecastProvider.predict_bed_demand(request: BedForecastRequest) -> dict`**
   - Input (`BedForecastRequest`): `snapshot_id: str`, `department_code: str`, `forecast_hours: int` (`1..24`, strict), `synthetic_only: Literal[True]`.
   - Expected validated output (`BedForecastResult`): `forecast_id`, `snapshot_id`, `department_code`, `forecast_hours` (`1..24`), `predicted_additional_demand: int >= 0`, `assumed_departures: Literal[0] = 0`, `data_source: DataSource.INTELLIGENCE`, `generated_at: AwareDatetime` (must be `>= snapshot.captured_at` and `<= now + 5s`), `assumptions: list[str]` (non-empty, non-blank).
2. **`OptimizationProvider.optimize_beds(request: OptimizationRequest) -> dict`**
   - Input (`OptimizationRequest`): `assessment_id`, `snapshot_id`, `department_code`, `forecast_hours` (`1..24`), `projected_shortage: int > 0`, `synthetic_only: Literal[True]`.
   - Expected validated output (`OptimizationResult`): `optimization_id`, `assessment_id`, `snapshot_id`, `department_code`, `status` (`"feasible" | "infeasible" | "insufficient_data"`), `requested_shortage: int > 0`, `covered_shortage: int >= 0`, `constraints: list[str]` (non-empty), `explanation: str`, `data_source`, `executable: Literal[False] = False`.
   - **Strict invariant enforced by `OptimizationResult`**: if `status == "feasible"`, `covered_shortage` **must equal** `requested_shortage`; otherwise `covered_shortage` **must equal `0`** (partial coverage is rejected by the provisional validator!).
3. **`SimulationProvider.simulate_bed_plan(request: SimulationRequest) -> dict`**
   - Input (`SimulationRequest`): `optimization_id`, `assessment_id`, `snapshot_id`, `department_code`, `forecast_hours` (`1..24`), `baseline_shortage: int > 0`, `synthetic_only: Literal[True]`.
   - Expected validated output (`SimulationResult`): `simulation_id`, `optimization_id`, `assessment_id`, `snapshot_id`, `department_code`, `forecast_hours`, `baseline_shortage`, `simulated_shortage: int >= 0`, `assumptions: list[str]` (non-empty), `data_source`, `hypothetical: Literal[True] = True`, `execution_performed: Literal[False] = False`.
4. **`StaffForecastProvider.predict_staff_demand(request: StaffForecastRequest) -> dict`**
   - Input (`StaffForecastRequest`): `snapshot_id`, `department_code`, `shift` (`"day" | "evening" | "night"`), `forecast_hours` (`1..24`), `synthetic_only: Literal[True]`.
   - Expected validated output (`StaffForecastResult`): `forecast_id`, `snapshot_id`, `department_code`, `shift`, `forecast_hours`, `role_requirements: list[StaffRoleRequirement]` (`role` normalized lowercase, `required_staff: int >= 0`; adapter verifies every role present in `StaffCapacitySnapshot.role_summaries` is covered), `data_source`, `generated_at`, `assumptions: list[str]`, `synthetic_only: Literal[True]`.
5. **`StaffOptimizationProvider.optimize_staff(request: StaffOptimizationRequest) -> dict`**
   - Input (`StaffOptimizationRequest`): `assessment_id`, `snapshot_id`, `forecast_id`, `department_code`, `shift`, `forecast_hours`, `role_shortages` (roles with `projected_shortage > 0`), `total_projected_shortage`.
   - Expected validated output (`StaffOptimizationResult`): `optimization_id`, `assessment_id`, `snapshot_id`, `forecast_id`, `department_code`, `shift`, `forecast_hours`, `status` (`"feasible" | "infeasible" | "insufficient_data"`), `role_coverage: list[StaffRoleCoverage]`, `total_requested_shortage`, `total_covered_shortage`, `total_remaining_shortage`, `constraints: list[str]`, `explanation`, `data_source`, `generated_at`, `synthetic_only: Literal[True]`, `hypothetical: Literal[True]`, `executable: Literal[False]`, `execution_performed: Literal[False]`, `resource_change_requires_approval: Literal[True]`, `backend_revalidation_required: Literal[True]`.
   - **Strict invariant enforced by `StaffOptimizationResult`**: if `status == "feasible"`, `remaining_shortage` must be `0` for every role; if unsuccessful, `covered_shortage` must be `0` for every role.

### Existing Mock Implementations (Non-ML Placeholders)

- `agents/tools/mock_tools.py`: LangChain `@tool` fixtures (`get_bed_availability`, `predict_bed_demand`, `get_staff_availability`, `get_equipment_availability`) hardcoded to `"ICU"`, `"Emergency"`, `"General Ward"`.
- `agents/tools/mock_forecast_provider.py`: Hardcoded `FORECAST_FIXTURES` for `ICU`, `ER`, `MED`, `SURG`, `PED` at `6`, `12`, `24` hours only.
- `agents/tools/mock_planning_provider.py`: `MockOptimizationProvider` and `MockSimulationProvider` returning controlled static outcomes without OR-Tools or SimPy.
- `agents/tools/mock_staff_forecast_provider.py` & `mock_staff_optimization_provider.py`: Fixed per-department role tuples `(doctor, nurse, support)` across `6/12/24` hours.
- `frontend/src/services/mockOperationsInsights.ts` (Member 3): Static demo fixtures for 7-day forecast series (`MockForecastPoint`: `day`, `syntheticActualBeds`, `mockForecastBeds`), optimization benchmarks (`MockOptimizationComparison`), and deterministic formula curve (`buildMockSimulationCurve` taking `arrivalSurgePct`, `dischargeDelayMins`, `reservedIcuBeds` -> `MockSimulationPoint`).
- Empty agent placeholders on `origin/feature/agents`: `emergency_agent.py`, `inventory_agent.py`, `equipment_agent.py`, and `patient_flow_agent.py` have **no tool adapters or providers yet**.

---

## 5. Required Computational Interfaces (Forecasting, Optimization, Simulation)

### Live State Injection Separation (Critical Architectural Rule)

- Trained ML artifacts (`intelligence/trained_models/`) and historical synthetic training datasets (`datasets/`) **must never** be treated as live hospital state.
- Every forecasting, optimization, and simulation function exposed by `intelligence/` must accept live operational inputs passed by Member 1 / Member 3 (e.g., current snapshot / occupancy / capacity / stock / staff counts queried from PostgreSQL by Member 3 or wrapped by Member 1 adapters) plus request parameters (`department_code`, `forecast_hours`, scenario parameters).

### Forecasting Interfaces Status

| Capability | Existing Provisional / Illustrative Interface | Missing / Unfinalized Elements |
| :--- | :--- | :--- |
| **Bed Demand Forecasting** | Master Plan illustrative: `predict_bed_demand(department, hours)` -> `{department, current_occupancy, total_capacity, predicted_demand, predicted_shortage, forecast_hours}`. Member 1 `ForecastProvider.predict_bed_demand(BedForecastRequest)`. Frontend `MockForecastPoint` (7-day series). | Reconcile `predicted_additional_demand` (Member 1) vs `predicted_demand` (Master Plan), `1..24h` horizon vs 7-day UI horizon, and `assumed_departures=0` vs expected discharge modeling. |
| **Admission Forecasting** | None in `agents/tools/interfaces.py` or `backend/schemas/`. | Signature, horizon (`hours` vs `days`), and granularity (total arrivals vs emergency vs scheduled). |
| **Staff Demand Forecasting** | Member 1 `StaffForecastProvider.predict_staff_demand(StaffForecastRequest)`. | Confirmation by Member 3 backend & `contracts/api_contracts.json`; alignment on `shift` timings. |
| **Inventory Demand Forecasting** | None in `agents/tools/interfaces.py` or `backend/schemas/`. | Signature taking live inventory stock + reorder threshold + predicted bed/patient volume to forecast consumption and time-to-stockout. |
| **Waiting-Time Estimation** | Frontend `MockOptimizationComparison` (`Avg ER Wait (min)`) and `MockSimulationPoint.estimatedWaitMins`. | No Python interface or agent/backend contract defined yet. |

### Optimization & Simulation Interfaces Status

| Capability | Existing Provisional Interface | Missing / Unfinalized Elements |
| :--- | :--- | :--- |
| **Bed Allocation (OR-Tools CP-SAT)** | Member 1 `OptimizationProvider.optimize_beds(OptimizationRequest)` -> aggregate `covered_shortage`, `status`, `constraints`, `explanation`. | Specific source/target bed or step-down transfer plan payload (`proposed_payload` compatible with `ApprovalAction` / `_revalidate_and_execute_bed_proposal`), plus whether partial coverage is permitted when full coverage is infeasible. |
| **Staff Allocation (OR-Tools CP-SAT)** | Member 1 `StaffOptimizationProvider.optimize_staff(StaffOptimizationRequest)` -> per-role `covered_shortage`. | Individual staff reassignment/on-call activation plan structure, qualification rules, and max working-hour limits. |
| **Equipment Allocation (OR-Tools CP-SAT)** | None in `agents/tools/interfaces.py`. | Protocol, request/response schemas, portability constraints, and `equipment_type` taxonomy. |
| **Emergency Resource Allocation** | Frontend `MockEmergencyScenario` / `MockEmergencyPlanItem` only (`emergency_agent.py` is empty). | Multi-resource emergency surge solver contract combining beds, staff, equipment, and trauma packs. |
| **Digital Twin Simulation (SimPy)** | Member 1 `SimulationProvider.simulate_bed_plan(SimulationRequest)` (`baseline_shortage`, `simulated_shortage`) and Frontend `buildMockSimulationCurve` (`arrivalSurgePct`, `dischargeDelayMins`, `reservedIcuBeds` -> hourly `baselineOccupancyPct`, `scenarioOccupancyPct`, `estimatedWaitMins`). | Unified Python `simulate_scenario(...)` contract covering both agent short-horizon verification and Member 3's Digital Twin UI interactive parameters (`staff_absence_pct`, `equipment_outage_count`, `arrival_surge_pct`, `discharge_delay_mins`, `reserved_icu_beds`). |

---

## 6. Data Types, Units, and Resource Constraints

- **Timestamps**: UTC timezone-aware ISO-8601 (`DateTime(timezone=True)` in PostgreSQL, `AwareDatetime` in Pydantic).
- **Horizons & Durations**: `forecast_hours` (`int`, `1..24` in Member 1 agent adapters); waiting time and bed turnaround in `minutes`; multi-day dashboard trends in `days`.
- **Quantities & Metrics**: Integer counts for beds, staff, and inventory items; percentages (`0.0..100.0` float) for `workload_score`, `utilization_pct`, and `bed_occupancy_rate_pct`.
- **Hard Operational & Safety Constraints Identified**:
  1. `total_beds == occupied_beds + available_beds + reserved_beds + maintenance_beds`.
  2. `total_staff == available + on_duty + busy + off_duty + on_leave`; only `available`, `on_duty`, and `busy` count toward active coverage.
  3. Critical/ICU ward compatibility and equipment-to-department requirements cannot be violated; infeasible cases must return `"infeasible"` (never invent beds/staff).
  4. All optimization outputs are **hypothetical proposals (`executable=False`)** requiring authorized human review (`ApprovalAction`) and live database constraint revalidation (`approval_service.py`) before execution.
  5. Synthetic data only; zero confidential patient PII.

---

## 7. Missing Contracts, Integration Conflicts & Proposed Solutions (Team Approval Needed)

| # | Conflict / Missing Contract | Impact on Member 2 | Proposed Solution Requiring Team Approval |
| :--- | :--- | :--- | :--- |
| 1 | **Missing `contracts/data_schema.json` & `contracts/api_contracts.json`** | No locked dataset columns or cross-layer JSON schemas exist yet. | Author initial shared contracts in `contracts/` jointly with Member 1 and Member 3 after reviewing this report. |
| 2 | **Department naming mismatch (`mock_tools.py` vs DB seed)** | `mock_tools.py` uses `"Emergency"` / `"General Ward"` while DB seed and `MockForecastProvider` use `ER`, `MED`, `ICU`, `SURG`, `PED`. | Standardize all Member 2 interfaces and datasets on canonical `department_code` (`ER`, `MED`, `ICU`, `SURG`, `PED`), matching PostgreSQL `departments.code`. |
| 3 | **Bed forecast metric & departure assumption mismatch** | Master Plan example uses `predicted_demand` (total), whereas Member 1's `BedForecastResult` enforces `predicted_additional_demand` and `assumed_departures: Literal[0] = 0`. | Return `predicted_additional_demand`, `predicted_total_occupancy` (or `predicted_demand`), `assumed_departures`, and `projected_shortage` in a superset dict, or have Member 1 adapter map the exact field. |
| 4 | **All-or-nothing optimization invariant (`OptimizationResult` / `StaffOptimizationResult`)** | Member 1's current validator rejects partial shortage coverage (`0 < covered_shortage < requested_shortage`) if `status == "feasible"`. | Clarify whether partial mitigation returns `"partial"` / `"infeasible"` or if CP-SAT should report `status="infeasible"` whenever full shortage cannot be eliminated alongside best-effort shortfall metadata. |
| 5 | **Missing Admission, Wait-Time, Consumption & Working-Hour Schemas** | Synthetic generator cannot lock column names for patient admissions, wait times, inventory consumption, staff qualifications/shift hours, or equipment types unilaterally. | Approve the proposed synthetic dataset schema (admissions, hourly occupancy/wait-time, shift staffing/constraints, inventory consumption, equipment logs) before generating `datasets/`. |
| 6 | **Missing Contracts for Inventory, Equipment, Emergency & Detailed Optimization Payloads** | `ApprovalAction` requires concrete `proposed_payload` (e.g., `bed_number`, `target_status`), which `OptimizationResult` currently omits. | Define concrete allocation line-item payloads (`allocations: list[...]`) in `contracts/api_contracts.json` and extend `agents/tools/interfaces.py` for inventory, equipment, emergency, and wait-time tools. |
| 7 | **Remote branch base mismatch (`origin/feature/intelligence` at `a6e85f7` vs local `3f66da2`)** | Pushing local `feature/intelligence` later will require aligning branch bases first. | Confirm team decision to align local `feature/intelligence` to `a6e85f7` or recreate remote from `3f66da2`. |
