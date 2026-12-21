import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes } from "@/App";
import { useAuthStore } from "@/store/authStore";

const ACTIVITY_RESPONSE = {
  capabilities: [
    {
      agent_key: "bed_agent",
      display_name: "Bed Agent",
      module_path: "agents/bed_agent.py",
      status: "implemented",
      notes: "Implemented Member 1 LangGraph agent.",
    },
    {
      agent_key: "staff_agent",
      display_name: "Staff Agent",
      module_path: "agents/staff_agent.py",
      status: "implemented",
      notes: "Implemented Member 1 LangGraph agent.",
    },
    {
      agent_key: "orchestrator",
      display_name: "Central Orchestrator",
      module_path: "agents/orchestrator.py",
      status: "deferred_placeholder",
      notes: "0-byte placeholder in Member 1 branch.",
    },
  ],
  recent_runs: [],
  groq_configured: false,
  synthetic_only: true,
};

const ANALYZE_RESPONSE = {
  event_id: "evt-stage7-01",
  department_code: "ER",
  agent_scope: "both",
  disposition: "further_planning_required",
  runs: [
    {
      id: 1,
      run_id: "run-bed-stage7-1",
      agent_name: "bed_agent",
      department_code: "ER",
      event_type: "emergency_surge",
      outcome: "synthetic_plan_review",
      snapshot_id: "snap-bed-7",
      traces: [
        {
          trace_id: "trc-1",
          agent_name: "bed_agent",
          activity: "resources_retrieved",
          message: "Retrieved 3 PostgreSQL bed records for ER.",
          created_at: "2026-12-18T05:00:00Z",
        },
        {
          trace_id: "trc-2",
          agent_name: "bed_agent",
          activity: "optimization_completed",
          message: "OR-Tools staged feasible proposal requiring human approval.",
          created_at: "2026-12-18T05:00:01Z",
        },
      ],
      findings: [
        {
          finding_id: "fnd-1",
          agent_name: "bed_agent",
          department_code: "ER",
          status: "success",
          severity: "warning",
          summary: "ER synthetic surge: 2 beds shortage projected; proposal staged for review.",
        },
      ],
      approval_action_id: 42,
      requested_by: "coordinator@hospital.org",
      is_synthetic: true,
      created_at: "2026-12-18T05:00:02Z",
    },
  ],
  staged_approval_ids: [42],
  deferred_modules: ["orchestrator"],
  policy_explanation: {
    workflow_id: "evt-stage7-01",
    reasoning: "grounded_policy_citations",
    encoder_mode: "minilm_local",
    results: [
      {
        request: { domain: "bed", department: "ER" },
        outcome: "retrieved",
        evidence: [{ citation: "bed.md#Bed Transfer & Surge Policy", distance: 0.21 }],
      },
    ],
  },
  groq_configured: false,
  synthetic_only: true,
  executable: false,
};

function renderAgentsMonitor() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
  });
  return render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter initialEntries={["/agents"]}>
        <AppRoutes />
      </MemoryRouter>
    </QueryClientProvider>
  );
}

describe("Stage 7 Live Member 1 Agent Integration", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    useAuthStore.setState({
      isInitializing: false,
      accessToken: "coord-jwt",
      profile: {
        user_id: "coord-uuid",
        email: "coordinator@hospital.org",
        full_name: "Stage 7 Coordinator",
        role: "coordinator",
        capabilities: {
          can_view_operations: true,
          can_submit_bed_requests: true,
          can_view_all_approvals: false,
          can_decide_approvals: false,
          can_view_audit_logs: false,
          can_manage_roles: false,
        },
      },
      authError: null,
    });
  });

  it("displays readiness registry, triggers live agent analysis, and shows staged approval", async () => {
    const user = userEvent.setup();
    let runs: typeof ANALYZE_RESPONSE.runs = [];
    let analyzePayload: string | null = null;

    vi.spyOn(globalThis, "fetch").mockImplementation((input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.endsWith("/health")) {
        return Promise.resolve(
          new Response(JSON.stringify({ status: "healthy", application: "HospitalAgent API" }), {
            status: 200,
          })
        );
      }
      if (url.includes("/api/v1/agents/activity")) {
        return Promise.resolve(
          new Response(JSON.stringify({ ...ACTIVITY_RESPONSE, recent_runs: runs }), {
            status: 200,
          })
        );
      }
      if (url.endsWith("/api/v1/agents/analyze") && init?.method === "POST") {
        analyzePayload = String(init.body ?? "");
        runs = ANALYZE_RESPONSE.runs;
        return Promise.resolve(new Response(JSON.stringify(ANALYZE_RESPONSE), { status: 200 }));
      }
      return Promise.reject(new Error(`Unexpected URL: ${url}`));
    });

    renderAgentsMonitor();

    await waitFor(() => {
      expect(screen.getByText("Central Orchestrator")).toBeInTheDocument();
    });
    expect(screen.getAllByText("Implemented").length).toBeGreaterThanOrEqual(2);
    expect(screen.getByText("Deferred Placeholder")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /run live agent analysis/i }));

    await waitFor(() => {
      expect(analyzePayload).not.toBeNull();
    });
    expect(JSON.parse(analyzePayload!).department_code).toBe("ER");

    await waitFor(() => {
      expect(
        screen.getByText(/ER synthetic surge: 2 beds shortage projected; proposal staged for review/i)
      ).toBeInTheDocument();
    });
    expect(screen.getByText(/Staged Approval #42 \(Non-Executable\)/i)).toBeInTheDocument();
    expect(screen.getByTestId("policy-rag-citations")).toHaveTextContent(
      /bed\.md#Bed Transfer & Surge Policy/i
    );
    expect(
      screen.getByText(/OR-Tools staged feasible proposal requiring human approval/i)
    ).toBeInTheDocument();
  });

  it("hides execution trigger for viewer role and renders API errors cleanly", async () => {
    const user = userEvent.setup();
    vi.spyOn(globalThis, "fetch").mockImplementation((input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.endsWith("/health")) {
        return Promise.resolve(
          new Response(JSON.stringify({ status: "healthy", application: "HospitalAgent API" }), {
            status: 200,
          })
        );
      }
      if (url.includes("/api/v1/agents/activity")) {
        return Promise.resolve(new Response(JSON.stringify(ACTIVITY_RESPONSE), { status: 200 }));
      }
      if (url.endsWith("/api/v1/agents/analyze") && init?.method === "POST") {
        return Promise.resolve(
          new Response(JSON.stringify({ detail: "Invalid department scope" }), {
            status: 422,
            headers: { "Content-Type": "application/json" },
          })
        );
      }
      return Promise.reject(new Error(`Unexpected URL: ${url}`));
    });

    // First verify coordinator sees 422 error cleanly
    renderAgentsMonitor();
    await waitFor(() => {
      expect(screen.getByRole("button", { name: /run live agent analysis/i })).toBeInTheDocument();
    });
    await user.click(screen.getByRole("button", { name: /run live agent analysis/i }));
    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(/Invalid department scope/i);
    });

    // Switch to viewer role and confirm trigger disappears cleanly
    act(() => {
      useAuthStore.setState({
        profile: {
          user_id: "viewer-uuid",
          email: "viewer@hospital.org",
          full_name: "Viewer",
          role: "viewer",
          capabilities: {
            can_view_operations: true,
            can_submit_bed_requests: false,
            can_view_all_approvals: false,
            can_decide_approvals: false,
            can_view_audit_logs: false,
            can_manage_roles: false,
          },
        },
      });
    });

    await waitFor(() => {
      expect(
        screen.queryByRole("button", { name: /run live agent analysis/i })
      ).not.toBeInTheDocument();
    });
    expect(screen.getByText(/Read-only viewer role/i)).toBeInTheDocument();
  });
});
