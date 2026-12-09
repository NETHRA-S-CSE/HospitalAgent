import { useState } from "react";
import {
  ArrowRight,
  BedDouble,
  Bot,
  CheckCircle2,
  ClipboardCheck,
  Code2,
  Cpu,
  Database,
  FileCheck2,
  HeartPulse,
  Lock,
  ShieldCheck,
} from "lucide-react";
import { Link } from "react-router-dom";
import commandArtwork from "@/assets/hospital-command-artwork.svg";
import floorplanPreview from "@/assets/hospital-floorplan.svg";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

type PreviewTab = "queue" | "api" | "agent";

const CAPABILITIES = [
  {
    title: "Bed & Shift Telemetry",
    description:
      "Track ward bed availability, clinician shift coverage, low-stock consumables, and medical equipment over REST and WebSockets.",
    icon: BedDouble,
    tag: "PostgreSQL + WS",
  },
  {
    title: "Gated Bed Requests & Approvals",
    description:
      "Coordinators submit bed booking requests while Operations Managers and Admins approve or reject after live constraint revalidation.",
    icon: ClipboardCheck,
    tag: "POST /approvals",
  },
  {
    title: "Agent Activity Monitor",
    description:
      "Conceptual LangGraph workflow visualization and simulated trace inspection across six specialized hospital agent roles.",
    icon: Bot,
    tag: "Mock Fixtures",
  },
  {
    title: "Digital Twin Previews",
    description:
      "Test arrival surge percentages, discharge delays, and ICU reserve buffers before proposing operational changes.",
    icon: Cpu,
    tag: "What-If Sim",
  },
  {
    title: "Server-Enforced RBAC",
    description:
      "Supabase Auth sessions verified by FastAPI JWT checks and PostgreSQL role policies on every endpoint and WebSocket.",
    icon: Lock,
    tag: "JWT + Roles",
  },
  {
    title: "Immutable Audit Trail",
    description:
      "Every bed booking request, conflict check, approval decision, and role change records the verified actor in PostgreSQL.",
    icon: FileCheck2,
    tag: "Audit Logs",
  },
];

const ROLES = [
  {
    name: "Viewer",
    scope: "Read-Only",
    summary: "Inspect hospital KPIs, beds, staff shifts, inventory thresholds, and equipment status.",
  },
  {
    name: "Coordinator",
    scope: "Default Sign-Up",
    summary: "Browse live bed availability, submit bed reservation requests, and track approvals.",
  },
  {
    name: "Operations Manager",
    scope: "Approver",
    summary: "Review pending queues, run live bed revalidation, approve/reject, and inspect audit logs.",
  },
  {
    name: "Admin",
    scope: "Governance",
    summary: "Full approval authority plus server-side user role assignment and access control.",
  },
];

const ARCHITECTURE_STEPS = [
  { label: "React + TypeScript", detail: "Clinical UI & Protected Routes" },
  { label: "FastAPI Security Layer", detail: "JWT Verification, RBAC & WS" },
  { label: "LangGraph + Groq", detail: "6 Specialized Agent Roles" },
  { label: "ML & OR-Tools", detail: "Forecasting & Optimization" },
  { label: "PostgreSQL Truth", detail: "Live State & Immutable Audit" },
];

const PLATFORM_HIGHLIGHTS = [
  { metric: "5 Units", label: "ER, ICU, General Med, Surgery & Pediatrics capacity tracked live" },
  { metric: "4 RBAC Roles", label: "Viewer, Coordinator, Operations Manager & Admin policies" },
  { metric: "100% Gated", label: "Bed updates revalidate PostgreSQL availability before commit" },
  { metric: "Audit Logged", label: "Every request, conflict & decision attributed to verified identity" },
];

export function LandingPage() {
  const [activeTab, setActiveTab] = useState<PreviewTab>("queue");

  return (
    <div className="min-h-screen bg-[#f8fafc] text-slate-900">
      {/* Medplum-clean sticky header */}
      <header className="sticky top-0 z-30 border-b border-slate-200/80 bg-white/95 backdrop-blur-md">
        <div className="mx-auto flex min-h-16 max-w-6xl flex-wrap items-center justify-between gap-2 px-4 py-2 sm:gap-4 sm:px-6">
          <Link to="/" className="flex min-w-0 items-center gap-2.5">
            <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-[#0b1938] text-white">
              <HeartPulse className="h-4 w-4" aria-hidden="true" />
            </span>
            <div className="min-w-0 leading-tight">
              <span className="block truncate text-sm font-bold tracking-tight text-slate-900">
                HospitalAgent
              </span>
              <span className="hidden text-[11px] text-slate-500 sm:block">
                Clinical Operations Platform
              </span>
            </div>
          </Link>

          <nav
            aria-label="Landing sections"
            className="hidden items-center gap-7 text-xs font-medium text-slate-600 md:flex"
          >
            <a href="#overview" className="transition hover:text-indigo-600">
              Overview
            </a>
            <a href="#capabilities" className="transition hover:text-indigo-600">
              Capabilities
            </a>
            <a href="#architecture" className="transition hover:text-indigo-600">
              Architecture
            </a>
            <a href="#governance" className="transition hover:text-indigo-600">
              RBAC Roles
            </a>
          </nav>

          <div className="flex shrink-0 items-center gap-2">
            <Link
              to="/login"
              className="inline-flex h-9 items-center rounded-lg border border-slate-200 bg-white px-3 text-xs font-semibold text-slate-700 transition hover:border-slate-300 hover:bg-slate-50 sm:px-3.5"
            >
              Sign In
            </Link>
            <Link
              to="/login?mode=signup"
              className="inline-flex h-9 items-center gap-1.5 rounded-lg bg-indigo-600 px-3 text-xs font-semibold text-white shadow-2xs transition hover:bg-indigo-700 sm:px-3.5"
            >
              Get Started
              <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
            </Link>
          </div>
        </div>
      </header>

      {/* Hero section — Medplum-inspired clean white + subtle grid + tabbed interactive preview */}
      <section className="relative overflow-hidden border-b border-slate-200/80 bg-white">
        <div
          aria-hidden="true"
          className="pointer-events-none absolute inset-0 bg-[radial-gradient(ellipse_at_top_right,_rgba(79,70,229,0.08),_transparent_55%),radial-gradient(ellipse_at_bottom_left,_rgba(37,99,235,0.06),_transparent_50%)]"
        />
        <div className="relative mx-auto grid max-w-6xl gap-10 px-4 py-12 sm:px-6 lg:grid-cols-12 lg:items-center lg:py-16">
          <div className="space-y-6 lg:col-span-6">
            <div className="inline-flex items-center gap-2 rounded-full border border-indigo-200/80 bg-indigo-50/70 px-3 py-1 text-[11px] font-semibold text-indigo-700">
              <span className="h-1.5 w-1.5 rounded-full bg-indigo-600" aria-hidden="true" />
              PostgreSQL Source of Truth · Human-Gated Control
            </div>

            <h1 className="text-3xl font-bold tracking-tight text-slate-950 sm:text-4xl lg:text-[44px] lg:leading-[1.12]">
              Hospital Bed, Staffing &amp; Approval Operations
            </h1>

            <p className="max-w-xl text-base leading-relaxed text-slate-600">
              A structured clinical operations workspace built with FastAPI, React, and Supabase
              Auth—combining real-time bed capacity, role-gated booking requests, live constraint
              revalidation, and conceptual multi-agent orchestration.
            </p>

            <div className="flex flex-col gap-3 pt-1 sm:flex-row sm:flex-wrap sm:items-center">
              <Link
                to="/login"
                className="inline-flex h-11 w-full items-center justify-center gap-2 rounded-lg bg-[#0b1938] px-5 text-sm font-semibold text-white shadow-sm transition hover:bg-indigo-950 sm:w-auto"
              >
                Open Operations Console
                <ArrowRight className="h-4 w-4" aria-hidden="true" />
              </Link>
              <Link
                to="/login?mode=signup"
                className="inline-flex h-11 w-full items-center justify-center gap-2 rounded-lg border border-slate-200 bg-white px-5 text-sm font-semibold text-slate-800 transition hover:border-indigo-300 hover:bg-indigo-50/40 sm:w-auto"
              >
                Create Coordinator Account
              </Link>
            </div>

            <div className="flex flex-wrap items-center gap-x-5 gap-y-2 pt-1 text-xs text-slate-500">
              <span className="inline-flex items-center gap-1.5">
                <Database className="h-3.5 w-3.5 text-indigo-600" aria-hidden="true" />
                Live PostgreSQL &amp; WebSockets
              </span>
              <span className="inline-flex items-center gap-1.5">
                <ShieldCheck className="h-3.5 w-3.5 text-emerald-600" aria-hidden="true" />
                Zero autonomous DB writes
              </span>
            </div>
          </div>

          {/* Interactive 3-tab Medplum-style workbench preview */}
          <div className="lg:col-span-6">
            <Card className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-md shadow-indigo-950/5">
              <CardHeader className="border-b border-slate-200/80 bg-[#0b1938] px-4 py-3 text-white sm:px-5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <CardTitle className="text-xs font-semibold tracking-wide text-slate-100 uppercase">
                    Sample Bed Queue Preview
                  </CardTitle>
                  <div
                    role="tablist"
                    aria-label="Workbench preview mode"
                    className="inline-flex rounded-lg bg-white/10 p-0.5 text-[11px] font-medium"
                  >
                    <button
                      type="button"
                      role="tab"
                      aria-selected={activeTab === "queue"}
                      onClick={() => setActiveTab("queue")}
                      className={`rounded-md px-2.5 py-1 transition ${
                        activeTab === "queue"
                          ? "bg-white text-[#0b1938] shadow-2xs"
                          : "text-slate-200 hover:text-white"
                      }`}
                    >
                      Bed Queue
                    </button>
                    <button
                      type="button"
                      role="tab"
                      aria-selected={activeTab === "api"}
                      onClick={() => setActiveTab("api")}
                      className={`rounded-md px-2.5 py-1 transition ${
                        activeTab === "api"
                          ? "bg-white text-[#0b1938] shadow-2xs"
                          : "text-slate-200 hover:text-white"
                      }`}
                    >
                      RBAC API
                    </button>
                    <button
                      type="button"
                      role="tab"
                      aria-selected={activeTab === "agent"}
                      onClick={() => setActiveTab("agent")}
                      className={`rounded-md px-2.5 py-1 transition ${
                        activeTab === "agent"
                          ? "bg-white text-[#0b1938] shadow-2xs"
                          : "text-slate-200 hover:text-white"
                      }`}
                    >
                      Agent Trace
                    </button>
                  </div>
                </div>
              </CardHeader>

              <CardContent className="p-4 sm:p-5">
                {activeTab === "queue" && (
                  <div className="space-y-4">
                    <div className="overflow-hidden rounded-lg border border-slate-200/90 bg-slate-50">
                      <img
                        src={floorplanPreview}
                        alt="Hospital ward bed capacity floorplan preview"
                        className="h-auto w-full object-cover"
                      />
                    </div>

                    <div className="flex flex-wrap items-center gap-4 text-[11px] font-medium text-slate-600">
                      <span className="inline-flex items-center gap-1.5">
                        <span className="h-2.5 w-2.5 rounded-xs border border-emerald-600 bg-emerald-100" />
                        Available
                      </span>
                      <span className="inline-flex items-center gap-1.5">
                        <span className="h-2.5 w-2.5 rounded-xs border border-blue-700 bg-blue-100" />
                        Occupied
                      </span>
                      <span className="inline-flex items-center gap-1.5">
                        <span className="h-2.5 w-2.5 rounded-xs border border-amber-600 bg-amber-100" />
                        Pending Approval (MED-202)
                      </span>
                    </div>

                    <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-3.5">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div>
                          <p className="font-mono text-[11px] font-semibold text-slate-500">
                            PLAN-SYNTH-001 · Bed Reallocation
                          </p>
                          <p className="mt-0.5 text-xs font-semibold text-slate-900">
                            Reserve MED-202 as ER overflow step-down bed
                          </p>
                        </div>
                        <span className="rounded-md border border-amber-200 bg-amber-50 px-2 py-0.5 text-[11px] font-medium text-amber-800">
                          Pending Approval
                        </span>
                      </div>
                      <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-slate-200/70 pt-2.5 text-[11px] text-slate-500">
                        <span className="inline-flex items-center gap-1 text-slate-700">
                          <CheckCircle2
                            className="h-3.5 w-3.5 text-emerald-600"
                            aria-hidden="true"
                          />
                          Checked live before commit
                        </span>
                        <span className="font-medium text-indigo-700">
                          Ops Manager / Admin Only
                        </span>
                      </div>
                    </div>
                  </div>
                )}

                {activeTab === "api" && (
                  <div className="space-y-3">
                    <div className="flex items-center justify-between text-xs">
                      <span className="inline-flex items-center gap-1.5 font-mono font-semibold text-indigo-700">
                        <Code2 className="h-3.5 w-3.5" aria-hidden="true" />
                        POST /api/v1/approvals/1/decision
                      </span>
                      <span className="rounded bg-emerald-50 px-2 py-0.5 font-mono text-[11px] font-semibold text-emerald-700">
                        200 OK · Admin JWT
                      </span>
                    </div>
                    <pre className="overflow-x-auto rounded-lg border border-slate-800 bg-[#0b1938] p-4 font-mono text-[11px] leading-relaxed text-slate-100">
{`{
  "approval": {
    "plan_reference": "PLAN-SYNTH-001",
    "status": "approved",
    "reviewed_by": "ops.manager@hospital.org"
  },
  "revalidation_passed": true,
  "executed": true,
  "audit_log": {
    "action_type": "approval_approved",
    "entity_id": "PLAN-SYNTH-001",
    "details": { "bed_number": "MED-202", "new_status": "reserved" }
  }
}`}
                    </pre>
                    <p className="text-[11px] text-slate-500">
                      FastAPI rejects missing/expired tokens (`401`), blocks Coordinators (`403`),
                      and aborts stale bed conflicts (`409 Conflict`).
                    </p>
                  </div>
                )}

                {activeTab === "agent" && (
                  <div className="space-y-3 text-xs">
                    <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-amber-200 bg-amber-50/70 px-3 py-2 text-[11px] font-medium text-amber-950">
                      <span>DEMO FIXTURE · Conceptual LangGraph Output (Executable: False)</span>
                    </div>
                    <div className="space-y-2 rounded-lg border border-slate-200 bg-slate-50 p-3.5 font-mono text-[11px] text-slate-700">
                      <p>
                        <strong className="text-slate-900">Selected Agent:</strong> bed_agent
                      </p>
                      <p>
                        <strong className="text-slate-900">Outcome:</strong> synthetic_plan_review
                        (Projected shortage: 2)
                      </p>
                      <p>
                        <strong className="text-slate-900">Policy Check:</strong> POL-BED-04
                        (Human approval required)
                      </p>
                      <p>
                        <strong className="text-slate-900">Execution Performed:</strong>{" "}
                        <span className="font-semibold text-indigo-700">
                          False (Held at Approval Gate)
                        </span>
                      </p>
                    </div>
                    <p className="text-[11px] text-slate-500">
                      Agents remain isolated from direct PostgreSQL mutations; human approval in
                      Approval Center is mandatory.
                    </p>
                  </div>
                )}
              </CardContent>
            </Card>
          </div>
        </div>
      </section>

      {/* Clinical Wing Artwork & Safeguards Band */}
      <section id="overview" className="mx-auto max-w-6xl px-4 pt-12 sm:px-6">
        <div className="grid overflow-hidden rounded-2xl border border-slate-200/90 bg-white shadow-xs lg:grid-cols-12">
          <div className="bg-[#0b1938] p-4 sm:p-6 lg:col-span-6">
            <img
              src={commandArtwork}
              alt="Modern hospital architectural wing and live operational telemetry illustration"
              className="h-full w-full rounded-xl object-cover"
            />
          </div>

          <div className="flex flex-col justify-center space-y-6 p-6 sm:p-8 lg:col-span-6">
            <div className="space-y-2">
              <p className="text-xs font-semibold tracking-wider text-indigo-700 uppercase">
                Clinical Safeguards
              </p>
              <h2 className="text-2xl font-bold tracking-tight text-slate-900">
                Built Around Accountability &amp; Real-Time State
              </h2>
              <p className="text-sm leading-relaxed text-slate-600">
                Every allocation change follows a verifiable path from operational telemetry and
                coordinator request to server-side constraint revalidation and permanent audit logs.
              </p>
            </div>

            <div className="grid gap-4 sm:grid-cols-2">
              {PLATFORM_HIGHLIGHTS.map((item) => (
                <div
                  key={item.metric}
                  className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-3.5"
                >
                  <p className="text-base font-bold text-[#0b1938]">{item.metric}</p>
                  <p className="mt-1 text-xs leading-relaxed text-slate-600">{item.label}</p>
                </div>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* Capabilities grid */}
      <section id="capabilities" className="mx-auto max-w-6xl px-4 py-14 sm:px-6">
        <div className="mb-8 max-w-2xl space-y-2">
          <p className="text-xs font-semibold tracking-wider text-indigo-700 uppercase">
            Capabilities
          </p>
          <h2 className="text-2xl font-bold tracking-tight text-slate-900">
            Operational Visibility Without Autonomous Risk
          </h2>
          <p className="text-sm text-slate-600">
            Clear boundaries between live PostgreSQL operational tables, human approval gates, and
            simulated agent/planning previews.
          </p>
        </div>

        <div className="grid gap-5 sm:grid-cols-2 lg:grid-cols-3">
          {CAPABILITIES.map((cap) => {
            const Icon = cap.icon;
            return (
              <div
                key={cap.title}
                className="group rounded-xl border border-slate-200/90 bg-white p-5 transition hover:border-indigo-200 hover:shadow-xs"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="inline-flex h-10 w-10 items-center justify-center rounded-xl bg-indigo-50 text-indigo-700 ring-1 ring-indigo-100">
                    <Icon className="h-4 w-4" aria-hidden="true" />
                  </span>
                  <span className="font-mono text-[11px] font-medium text-slate-400">
                    {cap.tag}
                  </span>
                </div>
                <h3 className="mt-4 text-sm font-semibold text-slate-900">{cap.title}</h3>
                <p className="mt-1.5 text-xs leading-relaxed text-slate-600">{cap.description}</p>
              </div>
            );
          })}
        </div>
      </section>

      {/* Deep Navy Architecture Band */}
      <section id="architecture" className="border-y border-slate-800 bg-[#0b1938] text-white">
        <div className="mx-auto max-w-6xl px-4 py-14 sm:px-6">
          <div className="mb-8 max-w-2xl space-y-2">
            <p className="text-xs font-semibold tracking-wider text-sky-300 uppercase">
              Architecture
            </p>
            <h2 className="text-2xl font-bold tracking-tight text-white">
              Layered Backend, Auth &amp; Simulation Stack
            </h2>
            <p className="text-sm text-slate-300">
              PostgreSQL remains the operational source of truth, protected by FastAPI JWT
              verification and human-in-the-loop approval checks.
            </p>
          </div>

          <div className="grid gap-3.5 sm:grid-cols-2 lg:grid-cols-5">
            {ARCHITECTURE_STEPS.map((step, index) => (
              <div
                key={step.label}
                className="flex flex-col justify-between rounded-xl border border-white/15 bg-white/[0.06] p-4"
              >
                <span className="inline-flex h-6 w-6 items-center justify-center rounded-md bg-indigo-500 text-xs font-bold text-white">
                  {index + 1}
                </span>
                <div className="mt-4">
                  <p className="text-sm font-semibold text-white">{step.label}</p>
                  <p className="mt-1 text-xs text-slate-300">{step.detail}</p>
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Role governance summary */}
      <section id="governance" className="mx-auto max-w-6xl px-4 py-14 sm:px-6">
        <div className="mb-8 flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
          <div className="max-w-2xl space-y-2">
            <p className="text-xs font-semibold tracking-wider text-indigo-700 uppercase">
              Role-Based Access Control
            </p>
            <h2 className="text-2xl font-bold tracking-tight text-slate-900">
              Clear Permissions for Every Staff Role
            </h2>
          </div>
          <Link
            to="/login?mode=signup"
            className="inline-flex h-9 items-center gap-1.5 rounded-lg bg-indigo-600 px-4 text-xs font-semibold text-white transition hover:bg-indigo-700"
          >
            Sign Up &amp; Try Workflow
            <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
          </Link>
        </div>

        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {ROLES.map((role) => (
            <div key={role.name} className="rounded-xl border border-slate-200/90 bg-white p-5">
              <p className="text-[11px] font-semibold tracking-wide text-indigo-700 uppercase">
                {role.scope}
              </p>
              <h3 className="mt-1 text-base font-bold text-slate-900">{role.name}</h3>
              <p className="mt-2 text-xs leading-relaxed text-slate-600">{role.summary}</p>
            </div>
          ))}
        </div>
      </section>

      <footer className="border-t border-slate-200/80 bg-white px-4 py-6 text-center text-xs text-slate-500">
        HospitalAgent Prototype · Synthetic operational data only · Not clinically validated
      </footer>
    </div>
  );
}
