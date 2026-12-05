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
| `POST` | `/api/v1/approvals/{approval_id}/decision` | Approve/reject with live constraint revalidation & audit log | — |
| `GET` | `/api/v1/audit-logs` | List immutable audit log entries | `limit` |
| `WS` | `/ws/operations` | Provisional real-time overview snapshots (`overview_snapshot`, `ping`/`pong`, `refresh`) | — |

## 7. Run Backend Tests

```bash
.venv/bin/python -m pytest tests/test_backend -v
```
