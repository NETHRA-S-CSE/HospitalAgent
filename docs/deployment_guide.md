# HospitalAgent — Free-Tier Deployment & CI Guide (Milestone 14)

> **Prototype Disclaimer:** HospitalAgent runs exclusively on **synthetic operational data**. It is **not clinically validated** and must never process real patient records or execute unapproved actions.

---

## 1. Approved Free-Tier Stack

| Component | Service / Tool | Free-Tier Usage Notes |
| :--- | :--- | :--- |
| **Frontend** | Vercel (Hobby Free) | Builds `frontend/` (`npm run build` -> `frontend/dist`) with `frontend/vercel.json` SPA rewrites |
| **Backend API** | Render (Free Web Service) | Built via root `Dockerfile` / `render.yaml`; exposes `/health` and runs `alembic upgrade head` on start |
| **Auth & PostgreSQL** | Supabase (Free Tier) | Supabase Auth (JWKS/ES256 or HS256 JWT verification in FastAPI) + hosted PostgreSQL (`DATABASE_URL`) |
| **LLM Reasoning** | Groq API (Free Tier) | Server-side only (`GROQ_API_KEY`, `GROQ_MODEL`); falls back deterministically when offline; never Gemini |
| **Local Containers** | Docker Compose | `docker-compose.yml` launches PostgreSQL 16, FastAPI backend, and Vite frontend together |
| **CI Pipeline** | GitHub Actions | `.github/workflows/ci.yml` runs Pytest (backend + agents), TypeScript `tsc --noEmit`, Vitest, and Vite build |

---

## 2. Local Docker Compose Quickstart

1. Prepare environment files (never commit real secrets):
   ```bash
   cp .env.example .env
   cp frontend/.env.example frontend/.env
   ```
2. Build and start PostgreSQL, FastAPI backend, and Vite frontend:
   ```bash
   docker compose up --build
   ```
3. Verify:
   - Backend health: `http://127.0.0.1:8000/health`
   - Swagger UI: `http://127.0.0.1:8000/docs`
   - Frontend console: `http://127.0.0.1:5173`

---

## 3. Supabase Configuration (Database & Authentication)

1. Copy your Supabase PostgreSQL URI into server `.env` as `DATABASE_URL`.
2. Copy your Supabase Project URL and Publishable Key:
   - Root `.env`: `SUPABASE_URL`, `SUPABASE_JWT_AUDIENCE=authenticated`, and `ADMIN_BOOTSTRAP_EMAILS`.
   - `frontend/.env`: `VITE_API_BASE_URL`, `VITE_SUPABASE_URL`, `VITE_SUPABASE_PUBLISHABLE_KEY`.
3. Never place `DATABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, `SUPABASE_JWT_SECRET`, or `GROQ_API_KEY` inside `frontend/.env`.

---

## 4. Production Deployment Steps (Free Tier)

### A. Backend on Render (`render.yaml` + `Dockerfile`)
1. Connect the GitHub repository to Render and point to `render.yaml` (Docker runtime).
2. Set `sync: false` secrets securely in the Render dashboard (`DATABASE_URL`, `SUPABASE_URL`, `CORS_ORIGINS`, `ADMIN_BOOTSTRAP_EMAILS`, `GROQ_API_KEY`).
3. The container reproduces Member 2's XGBoost bundles during image build (`python -m intelligence.reproduce_artifacts`), runs `alembic upgrade head`, runs idempotent seed setup, and launches Uvicorn on `$PORT`.

### B. Frontend on Vercel (`frontend/`)
1. Import the repository into Vercel with **Root Directory** set to `frontend`.
2. Configure environment variables (`VITE_API_BASE_URL`, `VITE_SUPABASE_URL`, `VITE_SUPABASE_PUBLISHABLE_KEY`).
3. Vercel uses `frontend/vercel.json` so deep links like `/agents`, `/digital-twin`, and `/approvals` rewrite cleanly to `index.html`.

