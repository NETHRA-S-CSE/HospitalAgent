# HospitalAgent

**Intelligent Hospital Resource Optimization Agent**

> **Disclaimer:** HospitalAgent is an academic/engineering prototype built using **synthetic hospital operational data**. It is **not clinically validated** and must not be used for real patient care without clinical validation and authorized human oversight.

---

## 1. Project Overview

HospitalAgent helps hospital administrators and resource managers monitor, forecast, simulate, and optimize critical hospital operations within a ₹0 software budget using free, open-source technologies and free-tier services.

---

## 2. Problem Statement

Hospitals frequently face simultaneous bottlenecks across bed capacity, staff workload, emergency surges, medical supply inventories, critical equipment, and patient wait times. Static spreadsheets and disconnected dashboards make it hard to anticipate demand spikes or coordinate cross-department resource reallocations safely and transparently.

---

## 3. Objectives

- Provide a unified operational command center for hospital resource monitoring.
- Forecast hospital resource demand (beds, admissions, staff, inventory, and wait times).
- Optimize constrained resource allocation and test "what-if" scenarios via simulation.
- Coordinate multi-agent reasoning with transparent explanations and policy grounding.
- Enforce **human-in-the-loop approval**, state revalidation, and audit logging before executing critical actions.

---

## 4. Features

### Currently Implemented (Milestones 1–4)
- FastAPI backend entry point (`backend/main.py`) with `GET /`, `GET /health`, and automatic Swagger UI (`/docs`).
- Centralized environment-based backend configuration (`backend/config.py` and `.env.example`).
- Provisional PostgreSQL SQLAlchemy models and Alembic migrations (`backend/database/`, `alembic.ini`).
- Idempotent synthetic operational seed data (`python -m backend.database.seed`).
- Provisional REST resource APIs (`/api/v1/overview`, `/api/v1/beds`, `/api/v1/staff`, `/api/v1/inventory`, `/api/v1/equipment`) backed by Pydantic v2 schemas (`backend/schemas/`) and service modules (`backend/services/`).
- Automated backend test suite (`tests/test_backend/`) using Pytest and FastAPI `TestClient` with isolated test DB fixtures.
- Detailed backend setup and API reference in `docs/backend_api_guide.md`.
- React + Vite + TypeScript + Tailwind CSS v4 frontend shell with collapsible sidebar, 10 application routes, Command Center KPIs, Recharts charts, static React Flow architecture prototype, Zustand UI state, React Hook Form + Sonner preview, and Vitest tests (`docs/frontend_guide.md`).

### Planned Features (Upcoming Milestones — Not Yet Implemented)
- **Command Center:** Hospital KPIs, alerts, and resource overview.
- **Bed & Staff Management:** Capacity, occupancy, workload, shifts, and demand forecasts.
- **Emergency Response Center:** Surge planning and emergency resource plans.
- **Inventory & Equipment:** Stock levels, shortage alerts, and equipment utilization.
- **Agent Activity Monitor:** Multi-agent execution traces and reasoning visibility.
- **Digital Twin:** Scenario inputs and SimPy simulation results.
- **Approval Center:** Role-protected review, rejection, approval, constraint revalidation, and audit logging.
- **Performance Analytics:** Forecasting, optimization, and baseline comparisons.

---

## 5. System Architecture

HospitalAgent follows this strict layered architecture:

```text
React frontend
    ↓
FastAPI backend (REST APIs, WebSockets, Auth, Approval, Execution, Audit)
    ↓
LangGraph central orchestrator
    ↓
Six specialized AI agents using Groq API
    ↓
Local Python forecasting, optimization and simulation tools
```

- **PostgreSQL** serves as the operational source of truth.
- **ChromaDB** stores policy embeddings for RAG.
- **OR-Tools** handles constrained resource allocation.
- **XGBoost** supports demand forecasting.
- **SimPy** supports discrete-event hospital simulation.

---

## 6. Approved Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend** | TypeScript, React, Vite, Tailwind CSS, shadcn/ui, Lucide React, Recharts, React Flow, Zustand, TanStack Query, React Router, React Hook Form, Sonner, Vitest |
| **Backend** | Python 3.12, FastAPI, Uvicorn, Pydantic, SQLAlchemy, Alembic, PostgreSQL, Supabase Auth, WebSockets, Pytest, Swagger UI, Bruno |
| **Agentic AI** | LangGraph, Groq API (never Gemini), ChromaDB |
| **ML & Optimization** | XGBoost, Google OR-Tools, SimPy |
| **Deployment** | Vercel, Render, Supabase, Docker Compose, GitHub Actions (free tiers only) |

---

## 7. Team Responsibilities

| Member | Focus Area | Owned Directories |
| :--- | :--- | :--- |
| **Member 1** | Agentic AI, LangGraph orchestrator, and six specialized agents (Bed, Staff, Emergency, Inventory, Equipment, Patient Flow), Policy RAG, explanations, approval gating, replanning | `agents/`, `tests/test_agents/` |
| **Member 2** | Synthetic datasets, preprocessing, forecasting (beds, admissions, staff, inventory, wait times), OR-Tools optimization, SimPy digital twin simulation, evaluation | `intelligence/`, `datasets/`, `tests/test_intelligence/` |
| **Member 3** | Frontend, backend, PostgreSQL schema & migrations, authentication & authorization, REST APIs, WebSockets, Approval UI/APIs, audit logging, integration, testing, deployment | `frontend/`, `backend/`, `tests/test_backend/` |

---

## 8. Repository Folder Structure

```text
HospitalAgent/
├── frontend/
│   └── src/
│       ├── pages/
│       ├── components/
│       ├── services/
│       └── dashboard/
├── backend/
│   ├── main.py
│   ├── config.py
│   ├── routes/
│   ├── database/
│   ├── schemas/
│   └── services/
├── agents/                 # Member 1 (planned)
├── intelligence/           # Member 2 (planned)
├── datasets/               # Member 2 (planned)
├── contracts/              # Shared API & schema contracts
├── tests/
│   ├── test_agents/        # Member 1
│   ├── test_intelligence/  # Member 2
│   └── test_backend/       # Member 3
├── docs/
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 9. GitHub Collaboration Workflow

### Agreed Branches
- `main` — stable integrated project
- `feature/agents` — Member 1
- `feature/intelligence` — Member 2
- `feature/fullstack` — Member 3

### Collaboration Rules
1. Never push directly to `main`.
2. Each member works exclusively on their own feature branch.
3. Never overwrite or modify another member's branch or owned code.
4. Never force-push (`git push --force`).
5. Integrate changes via Pull Requests with team review before merging.
6. Coordinate any changes to shared `contracts/` across all three members.

---

## 10. Local Setup Instructions

**Prerequisites:** Python 3.12+, Git (and Node.js for later frontend milestones).

```bash
# 1. Clone the repository
git clone https://github.com/NETHRA-S-CSE/HospitalAgent.git
cd HospitalAgent

# 2. Switch to your branch (example for Member 3)
git checkout feature/fullstack

# 3. Create and activate a Python 3.12 virtual environment
python3.12 -m venv .venv
source .venv/bin/activate

# 4. Install current backend dependencies
pip install -r requirements.txt

# 5. Install frontend dependencies
cd frontend
npm install
cd ..
```

---

## 11. Backend & Frontend Startup Instructions

Start the backend from the repository root (with `.venv` activated):

```bash
uvicorn backend.main:app --reload
```

Once running, verify:
- Root endpoint: `http://127.0.0.1:8000/`
- Health endpoint: `http://127.0.0.1:8000/health`
- Swagger UI docs: `http://127.0.0.1:8000/docs`

In a second terminal, start the React + Vite frontend:

```bash
cd frontend
npm run dev
```

Open `http://localhost:5173` (or `http://127.0.0.1:5173`) to view the initial HospitalAgent Operations Overview dashboard. Press `Ctrl + C` in each terminal to stop the servers.

---

## 12. Testing Instructions

Run the backend test suite using Pytest from the repository root:

```bash
source .venv/bin/activate
python -m pytest tests/test_backend -v
```

Run the frontend test suite and production build check from `frontend/`:

```bash
cd frontend
npm test
npm run build
```

---

## 13. Environment Configuration

1. Copy the template file to create your local `.env` file:
   ```bash
   cp .env.example .env
   ```
2. Update values in `.env` as future milestones are enabled (database, Supabase Auth, Groq API key).
3. `.env` and `.env.*` (except `.env.example`) are excluded in `.gitignore`. Never commit secrets or API keys.

---

## 14. Integration Rules

- Do not invent final integration contracts unilaterally; keep `contracts/api_contracts.json` and `contracts/data_schema.json` synchronized across the team.
- Use clearly labelled mock data/services until Member 1 and Member 2 modules are ready.
- Do not rewrite Member 1's agent internals or Member 2's ML/optimization internals.
- Revalidate resource availability and constraints against current operational state before executing any approved plan.

---

## 15. Development Roadmap (Member 3)

- [x] **Milestone 1:** Initial backend setup (`backend/main.py`) and health-check verification
- [x] **Milestone 2:** Backend configuration (`backend/config.py`), `.env.example`, `requirements.txt`, `.gitignore`, Pytest setup, `README.md`, and GitHub branch workflow
- [x] **Milestone 3:** Database setup (`backend/database/`), provisional SQLAlchemy models, and Alembic migrations (`alembic.ini`)
- [x] **Milestone 4:** Core backend resource APIs (`/api/v1/...`), Pydantic v2 schemas, service layer, and idempotent synthetic seed data
- [x] **Milestone 5:** React + Vite + TypeScript + Tailwind CSS frontend setup, 10-route layout shell, Command Center charts/flow prototype, and Vitest suite (`docs/frontend_guide.md`)
- [x] **Milestone 6:** Shared UI layout, navigation, and Command Center (completed alongside Milestone 5)
- [x] **Milestone 7:** Bed and Staff Management pages (read-only views connected to `/api/v1/beds` and `/api/v1/staff`)
- [x] **Milestone 8:** Inventory and Equipment pages (read-only views connected to `/api/v1/inventory` and `/api/v1/equipment`)
- [x] **Milestone 9:** Agent Activity Monitor using clearly labelled mock fixtures (`/agents`)
- [ ] **Milestone 10:** Integration with Member 1's agents and Member 2's ML tools
- [x] **Milestone 11:** WebSockets and real-time updates (`/ws/operations` provisional live overview snapshots)
- [x] **Milestone 12:** Provisional Approval Center UI/APIs (`/approvals`), current-state constraint revalidation, and immutable audit logging (pending final Supabase Auth role enforcement)
- [ ] **Milestone 13:** Integration, security, and end-to-end testing
- [ ] **Milestone 14:** Deployment using approved free-tier services

---

## 16. Deployment Plan

- **Frontend:** Vercel (free tier)
- **Backend:** Render (free tier)
- **Database & Auth:** Supabase PostgreSQL & Supabase Auth (free tier)
- **Local Orchestration & CI:** Docker Compose and GitHub Actions

---

## 17. Security and Privacy Considerations

- **Synthetic Data Only:** Uses synthetic operational datasets; confidential real patient data must never be used or sent to external LLMs.
- **Human-in-the-Loop:** Clinical triage, discharge, and critical resource reassignments require authorized human approval.
- **Secret Hygiene:** `.env` files, database credentials, and API keys must never be committed to Git.
- **Prototype Scope:** Not clinically validated; intended strictly for demonstration and research.

