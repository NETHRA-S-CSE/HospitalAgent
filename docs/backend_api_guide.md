# HospitalAgent — Backend Setup & Provisional Resource API Guide (Milestone 4)

> **Provisional Notice:** The `/api/v1/...` endpoints and response schemas documented here are provisional Milestone 4 interfaces pending final team contract sign-off (`contracts/api_contracts.json` and `contracts/data_schema.json`).

---

## 1. Activate the Python 3.12 Virtual Environment

From `/Users/rupeshmacbook/Desktop/HospitalAgent`:

```bash
source .venv/bin/activate
```

## 2. Configure Database Environment Variables

1. Copy `.env.example` to `.env` if you have not already done so:
   ```bash
   cp .env.example .env
   ```
2. Set `DATABASE_URL` inside `.env` for your local PostgreSQL database (never commit `.env` or share credentials).

## 3. Apply Database Migrations

```bash
alembic upgrade head
```

## 4. Run Synthetic Seed Data (Idempotent)

Populate non-confidential synthetic departments, beds, staff, medical inventory, equipment, and a sample pending approval:

```bash
python -m backend.database.seed
```

Running this command multiple times is safe — existing records are preserved and duplicates are skipped.

## 5. Start FastAPI & Open Swagger UI

```bash
uvicorn backend.main:app --reload
```

- Root endpoint: `http://127.0.0.1:8000/`
- Health check: `http://127.0.0.1:8000/health`
- Swagger UI: `http://127.0.0.1:8000/docs`

## 6. Provisional Resource API Endpoints

| Method | Path | Description | Query Filters |
| :--- | :--- | :--- | :--- |
| `GET` | `/api/v1/overview` | Live operational KPIs computed from DB | — |
| `GET` | `/api/v1/beds` | List beds | `department_code`, `status`, `ward_type`, `is_critical` |
| `GET` | `/api/v1/beds/{bed_id}` | Bed details by ID (`404` if missing) | — |
| `GET` | `/api/v1/staff` | List staff members | `department_code`, `role`, `availability_status`, `shift` |
| `GET` | `/api/v1/staff/{staff_id}` | Staff details by ID (`404` if missing) | — |
| `GET` | `/api/v1/inventory` | List medical inventory items | `category`, `low_stock_only` |
| `GET` | `/api/v1/inventory/{item_id}` | Inventory item details (`404` if missing) | — |
| `GET` | `/api/v1/equipment` | List hospital equipment | `department_code`, `status` |
| `GET` | `/api/v1/equipment/{equipment_id}` | Equipment details (`404` if missing) | — |
| `GET` | `/api/v1/approvals` | List approval actions | `status` (`pending`, `approved`, `rejected`) |
| `POST` | `/api/v1/approvals/{approval_id}/decision` | Approve/reject with live constraint revalidation & atomic execution | `operations_manager` \| `admin` |
| `GET` | `/api/v1/audit-logs` | List immutable audit log entries | `limit` |
| `GET` | `/api/v1/forecasts/beds` | Member 2 XGBoost hourly bed demand forecast (`1h`, `6h`, `12h`, `24h`) | `department_code`, `hours` |
| `GET` | `/api/v1/forecasts/admissions` | Member 2 cumulative admission forecast (`1h`, `6h`, `12h`, `24h`) | `department_code`, `hours` |
| `GET` | `/api/v1/forecasts/staff` | Member 2 8h-shift staff workload/demand forecast (`8h`, `16h`, `24h`) | `department_code`, `role`, `hours` |
| `GET` | `/api/v1/forecasts/inventory` | Member 2 hospital-pool SKU consumption forecast (`1d`, `3d`, `7d`) | `sku`, `days` |
| `POST` | `/api/v1/optimization/run` | Run Member 2 OR-Tools CP-SAT solver & stage non-executable proposal | `coordinator` \| `operations_manager` \| `admin` |
| `GET` | `/api/v1/agents/activity` | Member 1 module readiness registry + recent `agent_runs` | `limit` |
| `POST` | `/api/v1/agents/analyze` | Execute ready Member 1 LangGraph `BedAgent`/`StaffAgent` nodes | `coordinator` \| `operations_manager` \| `admin` |
| `GET` | `/api/v1/simulations` | List Member 2 SimPy scenarios & recent async jobs | `limit` |
| `POST` | `/api/v1/simulations/run` | Queue asynchronous SimPy simulation (`202 Accepted` + `job_id`) | `coordinator` \| `operations_manager` \| `admin` |
| `GET` | `/api/v1/simulations/{job_id}` | Retrieve SimPy job status and non-executable KPI results | — |
| `WS` | `/ws/operations` | Real-time operational snapshots & workflow/simulation event broadcasts | Bearer token query/header |

## 7. Run Backend Tests

```bash
.venv/bin/python -m pytest tests/test_backend -v
```
