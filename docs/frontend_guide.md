# HospitalAgent — Frontend Guide (Milestone 5)

> **Prototype Disclaimer:** The HospitalAgent frontend displays **synthetic operational data** and static workflow prototypes. It is **not clinically validated** and does not trigger autonomous clinical or hospital actions.

---

## 1. Frontend Technology Stack

- **Core:** React 19, TypeScript, Vite 6
- **Styling & Icons:** Tailwind CSS v4, shadcn/ui-style primitives (`class-variance-authority`, `clsx`, `tailwind-merge`), Lucide React
- **Routing:** React Router (`react-router-dom`)
- **State & Data Fetching:** TanStack Query (server telemetry) + Zustand (UI layout state only)
- **Visualizations:** Recharts (KPI distribution & availability charts), `@xyflow/react` (static architecture workflow prototype)
- **Forms & Notifications:** React Hook Form + Sonner
- **Testing:** Vitest + React Testing Library + `jsdom`

---

## 2. Folder Structure

```text
frontend/src/
├── assets/
├── components/
│   ├── ui/          # Reusable UI primitives (Button, Card, Badge)
│   ├── layout/      # AppSidebar, AppHeader, AppLayout, navigation config
│   ├── dashboard/   # OverviewDashboard, ResourceOverviewChart, ArchitectureFlowPrototype, DashboardFilterPreviewForm
│   └── common/      # KpiCard, PageHeader, LoadingState, ErrorState, EmptyState, StatusBadge
├── pages/           # CommandCenterPage, PlaceholderPage, NotFoundPage
├── services/        # Typed REST API client (`api.ts`)
├── hooks/           # TanStack Query hooks (`useHospitalOverview.ts`)
├── store/           # Zustand UI store (`uiStore.ts`)
├── types/           # TypeScript interfaces (`hospital.ts`)
├── lib/             # Shared helpers (`utils.ts`)
├── test/            # Vitest setup and integration/component tests
├── App.tsx
├── main.tsx
└── index.css
```

---

## 3. Application Routes

| Route | Page | Status |
| :--- | :--- | :--- |
| `/` | Command Center | Active (Live API telemetry, charts, static flow prototype) |
| `/beds` | Bed Management | Active — Read-Only (`GET /api/v1/beds`) |
| `/staff` | Staff Management | Active — Read-Only (`GET /api/v1/staff`) |
| `/emergency` | Emergency Response Center | Active — Mock Fixtures (Demo surge plans) |
| `/inventory` | Inventory | Active — Read-Only (`GET /api/v1/inventory`) |
| `/equipment` | Equipment | Active — Read-Only (`GET /api/v1/equipment`) |
| `/agents` | Agent Activity Monitor | Live Member 1 `BedAgent` & `StaffAgent` Integration + Conceptual Multi-Agent Flow |
| `/digital-twin` | Digital Twin | Async SimPy Simulation Engine (`202` jobs + strategy comparison) + Scenario Curve |
| `/approvals` | Approval Center | Role-Protected Single & Multi-Resource Review, Revalidation & Audit Trail |
| `/analytics` | Performance Analytics | Forecasting & Optimization Analysis Workbench (Live ML Panels + Benchmark Preview) |
| `*` | 404 Not Found | Active |

---

## 4. Read-Only Resource Pages & Schema Notes

1. **Bed Management (`/beds`) — `GET /api/v1/beds`:**
   - Displays total, available, occupied, reserved, and maintenance bed counts plus occupancy %.
   - Table columns: Bed ID (`bed_number`), Department, Ward Type (`ward_type`), Care Level (`is_critical`), and Status.
   - Filters: Search (bed ID or ward type), Department, Bed Status.
2. **Staff Management (`/staff`) — `GET /api/v1/staff`:**
   - Displays total, available, and unavailable/busy staff counts plus dynamic department-wise distribution.
   - Table columns: Staff ID (`employee_code`), Name, Role, Department, Shift, Workload %, and Availability Status.
   - Filters: Search (name, ID, or role), Department, Availability Status, Shift.
3. **Inventory (`/inventory`) — `GET /api/v1/inventory`:**
   - Displays total SKUs, low-stock alerts, healthy stock count, and total tracked units.
   - Table columns: SKU, Item Name, Category, Available Stock, Reorder Threshold, and Stock Status (`Low Stock` vs `In Stock`).
   - Filters: Search (name or SKU), Category, Stock Status (`Low Stock` / `In Stock`).
4. **Equipment (`/equipment`) — `GET /api/v1/equipment`:**
   - Displays total, available, in-use, and maintenance equipment counts.
   - Table columns: Asset Tag (`asset_tag`), Equipment Name, Department / Location, Utilization %, and Status.
   - Filters: Search (asset tag or name), Department, Status.
   - *Schema Limitation:* The provisional `EquipmentRead` schema does not currently include a `category` column, so equipment category filtering is omitted until team contract alignment.

**Read-Only Limitations:** All four resource pages are strictly read-only. Bed assignment, discharge, staff shift edits, stock ordering, equipment maintenance scheduling, and approval executions are intentionally disabled until authentication and approval milestones are implemented.

---

## 5. Agent Activity Monitor (Milestone 6 — Mock Fixtures Only)

- **Route:** `/agents` (`frontend/src/pages/AgentActivityMonitorPage.tsx`)
- **Isolated Mock Service:** `frontend/src/services/mockAgentActivity.ts` + `frontend/src/hooks/useAgentActivity.ts`
- **Features:**
  - Prominent banner: `DEMO MODE — MOCK FIXTURES — NOT REAL AGENT EXECUTION`
  - Six conceptual agent cards (`Bed Agent`, `Staff Agent`, `Emergency Agent`, `Inventory Agent`, `Equipment Agent`, `Patient Flow Agent`)
  - Interactive `@xyflow/react` workflow graph (`Orchestrator → Six Specialized Agents → Human Approval Gate`)
  - Searchable, filterable simulated trace table and `TraceDetailPanel` (user-facing explanation, simulated tool calls, policy references, approval requirement, and execution steps)
- **Limitations:** Does not call Groq or connect to Member 1's LangGraph orchestrator; all metrics and traces are clearly labelled synthetic mock fixtures pending shared contract sign-off.

---

## 6. Real-Time WebSocket Updates (Provisional)

- **Endpoint:** `WS /ws/operations` (derived automatically from `VITE_API_BASE_URL` via `frontend/src/services/ws.ts`)
- **Hook:** `frontend/src/hooks/useRealtimeOverview.ts` (mounted once in `AppLayout.tsx`)
- **Behavior:**
  - Receives `overview_snapshot` JSON events and updates TanStack Query's `["overview"]` cache automatically.
  - Displays live connection status (`Live: connected` / `reconnecting` / `offline`) in `AppHeader.tsx`.
  - Automatically reconnects with exponential backoff when disconnected; Command Center `Refresh` sends `"refresh"` over WebSocket when connected.

---

## 7. Installation & Environment Configuration

```bash
cd frontend
npm install
cp .env.example .env
```

`frontend/.env.example`:
- `VITE_API_BASE_URL=http://127.0.0.1:8000` (never store API keys, database passwords, or Groq keys in `frontend/.env`).

---

## 8. Starting Backend & Frontend

1. **Terminal 1 (FastAPI Backend):**
   ```bash
   source .venv/bin/activate
   uvicorn backend.main:app --reload
   ```
2. **Terminal 2 (React + Vite Frontend):**
   ```bash
   cd frontend
   npm run dev
   ```
   Open `http://127.0.0.1:5173`.

---

## 9. Testing & Production Build

```bash
npm --prefix frontend run typecheck
npm --prefix frontend test
npm --prefix frontend run build
```

Backend regression tests:
```bash
.venv/bin/python -m pytest tests/test_backend -v
```
