# Member 3 Handover — Backend, PostgreSQL, APIs & UI Integration (`origin/feature/fullstack`)

This guide explains how **Member 3 (Fullstack: FastAPI / SQLAlchemy / PostgreSQL / React)** installs Member 2 dependencies, seeds data, builds live inputs from PostgreSQL, calls Member 2 computational functions safely, handles exceptions, avoids blocking REST threads with SimPy, and revalidates approved plans. Member 2 has left `backend/`, `frontend/`, `requirements.txt`, and `HospitalAgent/` untouched.

---

## 1. Environment & Dependency Setup (Python 3.12 Compatible)

Both [`requirements.txt`](../../requirements.txt) and [`intelligence/requirements-intelligence.txt`](../requirements-intelligence.txt) were verified co-installed on **Python `3.12.16`** (`139` packages checked, zero version conflicts; both pin `pydantic==2.14.4` and `pytest==9.2.0`):

```powershell
# Co-install Backend + Member 2 dependencies inside Python 3.12 venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt -r intelligence\requirements-intelligence.txt

# Generate 13 synthetic CSVs (seed=42, 365 days) and verify/train ignored local model artifacts
.venv\Scripts\python.exe -m intelligence.reproduce_artifacts
```

*Deployment Note:* Trained binaries (`*.ubj`, `*.joblib`) are Git-ignored by [`intelligence/trained_models/.gitignore`](../trained_models/.gitignore). Either run `python -m intelligence.reproduce_artifacts` during Docker/container build or mount pre-generated `intelligence/trained_models/` as a read-only runtime volume (checking availability at health-check via `--verify-only`).

---

## 2. Seeding PostgreSQL from Member 2 Synthetic Datasets

| PostgreSQL Table (`backend/database/models.py`) | Authoritative Member 2 CSV | Alignment & Schema Gaps (`origin/feature/fullstack` commit `a6e85f7`) |
| :--- | :--- | :--- |
| `departments` | `datasets/raw/departments.csv` (`5` rows) | Matches `code`, `name`, `floor`. DB lacks `ward_type` & `bed_capacity` (DB computes capacity as bed count per dept). |
| `beds` | `datasets/raw/beds.csv` (`130` rows) | Exact column match (`bed_number`, `department_id`, `ward_type`, `status`, `is_critical`, `updated_at`). |
| `staff_members` | `datasets/raw/staff_members.csv` (`78` rows) | Matches core columns (`employee_code`, `full_name`, `role`, `department_id`, `shift`, `availability_status`, `workload_score`). **DB lacks** `qualifications`, `shift_duration_hours`, `max_weekly_hours`, and `confirmed_available` flag (treat only explicit check-in as `confirmed_available=True` when scheduling!). |
| `equipment_items` | `datasets/raw/equipment_items.csv` (`68` rows) | Matches `asset_tag`, `name`, `department_id`, `status`, `utilization_pct`, `updated_at`. **DB lacks** `equipment_type` (parseable from `EQ-VENT-*`/`EQ-MON-*`/`EQ-INF-*`/`EQ-WCH-*`) and `is_portable`. |
| `inventory_items` | `datasets/raw/inventory_items.csv` (`8` rows) | Exact centralized hospital-pool match (`sku`, `name`, `category`, `quantity`, `reorder_threshold`, `unit`, `updated_at`). No `department_id` FK. |
| *Missing History Tables* | `bed_occupancy_history.csv`, `patient_admissions.csv`, `staff_shift_history.csv`, `inventory_consumption_history.csv`, `equipment_availability_history.csv` | **Not yet in PostgreSQL (`models.py`)**. To run live forecasting against DB history instead of CSV backfill, Member 3 must either add time-series snapshots tables (`bed_occupancy_history`, `staff_shift_history`, `inventory_consumption_history`) or ingest hourly/daily ETL tables cleanly. |

---

## 3. Constructing Live Inputs & Invoking Member 2 Safely

### 3.1 Forecasting Inputs (`operational_state` + Caller History DataFrame)
1. Query live bed counts per department (`SELECT status, COUNT(*) FROM beds WHERE department_id = ... GROUP BY status`) -> assemble `operational_state = {"department_code": dept, "total_capacity": ..., "occupied_beds": ..., "available_beds": ..., "reserved_beds": ..., "maintenance_beds": ..., "captured_at": utc_now_iso, ...}`.
2. Query chronological history from operational history store:
   - Bed & Admission: `>= 169` consecutive UTC hourly rows (`timestamp >= now - 170h`).
   - Staff: completed shifts overlapping `>= 168h` hourly occupancy ending `<= latest_completed_shift_end(now)`.
   - Inventory: `>= 31` consecutive UTC daily rows (`consumption_history_df`, `occupancy_history_df`) plus centralized `current_stock` & `reorder_threshold`.
3. Never read `datasets/raw/*.csv` inside production API handlers as fake live operational state.

### 3.2 Constructing `OperationalResourceSnapshot` & Running Optimization
1. Map live rows from `departments`, `beds`, `staff_members`, `equipment_items` into `intelligence.optimization.schemas.OperationalResourceSnapshot(snapshot_id=..., snapshot_timestamp=datetime.now(timezone.utc), ...)`.
2. Explicitly pass hospital policy (`OptimizationPolicyConfig`) loaded from backend config/DB (never omit policy settings).
3. Run `optimize_hospital_resources(...)` (or domain-specific `optimize_bed_allocation`, etc.) inside a request handler (`~6–45 ms` for typical batch sizes `<= 25`).
4. Call `.model_dump(mode="json")` (all optimization/simulation schemas forbid `NaN`/`Inf`) and persist staged proposal into `approval_actions` (`status="pending"`, `executable=False`, `requires_human_approval=True`).

### 3.3 Non-Blocking SimPy Execution (`run_hospital_simulation` / `run_what_if_analysis`)
- Full `24h–168h` SimPy trajectories take **`2s–60s` CPU time** (and concurrent what-if sweeps take proportional multiples).
- **Do NOT invoke `run_hospital_simulation`, `compare_allocation_strategies`, or `run_what_if_analysis` inside blocking synchronous FastAPI `def`/`async def` request handlers.** Run them in FastAPI `BackgroundTasks`, a dedicated worker queue (`ProcessPoolExecutor` / Celery / ARQ), or return a job ID (`202 Accepted`) polling completion state / WebSocket notification (`backend/routes/ws.py`).

### 3.4 Mandatory Pre-Execution Revalidation (`backend/services/approval_service.py`)
When a human clinician/coordinator submits `POST /api/v1/approvals/{id}/decision` (`decision="approve"`):
1. Acquire fresh live `OperationalResourceSnapshot` inside DB transaction (`with_for_update()` / serializable check).
2. Re-run `validate_optimization_result(prior_result, fresh_snapshot, policy=policy, ...)` **before committing** any DB mutations (`beds`, `staff_members`, `equipment_items`). Note: current `approval_service.py` only revalidates `"bed_reallocation_proposal"`; Member 3 must extend `_revalidate_and_execute_*` for multi-resource, staff, and equipment proposals cleanly!
3. If `violations != []`, abort DB updates cleanly, log `approval_revalidation_failed` in `audit_logs`, and return HTTP `409 Conflict`.
