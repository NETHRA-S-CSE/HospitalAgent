import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes } from "@/App";
import { useAuthStore } from "@/store/authStore";

const CATALOG = {
  scenarios: [
    {
      scenario_id: "SCEN-01",
      scenario_name: "normal_operations",
      description: "Normal baseline",
      default_duration_hours: 24,
    },
    {
      scenario_id: "SCEN-02",
      scenario_name: "emergency_surge",
      description: "ER/ICU surge window",
      default_duration_hours: 24,
    },
  ],
  recent_jobs: [],
  synthetic_only: true,
  is_clinically_validated: false,
};

const COMPLETED_JOB = {
  job_id: "SIM-TEST-01",
  scenario_name: "emergency_surge",
  allocation_strategy: "optimized",
  snapshot_source: "postgresql",
  status: "completed",
  requested_by: "coord@hospital.org",
  config: {},
  result: {
    simulation_id: "sim-1234",
    scenario_name: "emergency_surge",
    allocation_strategy: "optimized",
    simulation_duration_hours: 6,
    policy_source: "synthetic_test_policy",
    mode: "strategy_comparison",
    execution_time_ms: 175.4,
    metrics: {
      total_incoming_requests: 29,
      admitted_patients: 24,
      unfulfilled_requests: 5,
      admission_fulfillment_rate: 0.828,
      mean_admitted_waiting_time_mins: 18.5,
      time_weighted_bed_utilization_pct: 79.1,
      inventory_stockout_count: 0,
      hard_constraint_violations: 0,
    },
    department_metrics: {},
    rule_based_baseline: {
      simulation_id: "sim-1233",
      scenario_name: "emergency_surge",
      allocation_strategy: "rule_based",
      simulation_duration_hours: 6,
      execution_time_ms: 92.0,
      metrics: {
        total_incoming_requests: 29,
        admitted_patients: 19,
        unfulfilled_requests: 10,
        admission_fulfillment_rate: 0.655,
        mean_admitted_waiting_time_mins: 31.0,
        time_weighted_bed_utilization_pct: 72.0,
        inventory_stockout_count: 0,
        hard_constraint_violations: 0,
      },
      department_metrics: {},
      requires_human_approval: true,
      executable: false,
      synthetic_only: true,
      is_clinically_validated: false,
    },
    requires_human_approval: true,
    executable: false,
    synthetic_only: true,
    is_clinically_validated: false,
  },
  error_message: null,
  synthetic_only: true,
  is_clinically_validated: false,
  executable: false,
  created_at: "2026-12-18T05:10:00Z",
  completed_at: "2026-12-18T05:10:01Z",
};

function renderDigitalTwin() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
  });
  return render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter initialEntries={["/digital-twin"]}>
        <AppRoutes />
      </MemoryRouter>
    </QueryClientProvider>
  );
}

describe("Stage 8 Async SimPy Digital Twin Integration", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    useAuthStore.setState({
      isInitializing: false,
      accessToken: "coord-jwt",
      profile: {
        user_id: "coord-uuid",
        email: "coord@hospital.org",
        full_name: "Coordinator",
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

  it("queues 202 simulation job, fetches completed SimPy metrics, and shows comparison", async () => {
    const user = userEvent.setup();
    let submitted: string | null = null;

    vi.spyOn(globalThis, "fetch").mockImplementation((input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.endsWith("/health")) {
        return Promise.resolve(
          new Response(JSON.stringify({ status: "healthy", application: "HospitalAgent API" }), {
            status: 200,
          })
        );
      }
      if (url.includes("/api/v1/simulations?")) {
        return Promise.resolve(new Response(JSON.stringify(CATALOG), { status: 200 }));
      }
      if (url.endsWith("/api/v1/simulations/run") && init?.method === "POST") {
        submitted = String(init.body ?? "");
        return Promise.resolve(
          new Response(
            JSON.stringify({
              ...COMPLETED_JOB,
              status: "queued",
              result: null,
              completed_at: null,
            }),
            { status: 202 }
          )
        );
      }
      if (url.endsWith("/api/v1/simulations/SIM-TEST-01")) {
        return Promise.resolve(new Response(JSON.stringify(COMPLETED_JOB), { status: 200 }));
      }
      return Promise.reject(new Error(`Unexpected URL: ${url}`));
    });

    renderDigitalTwin();

    await waitFor(() => {
      expect(screen.getByRole("button", { name: /run async simpy simulation/i })).toBeInTheDocument();
    });

    await user.click(screen.getByRole("checkbox", { name: /compare rule-based vs\. optimized/i }));
    await user.click(screen.getByRole("button", { name: /run async simpy simulation/i }));

    await waitFor(() => {
      expect(submitted).not.toBeNull();
    });
    expect(JSON.parse(submitted!).compare_strategies).toBe(true);

    await waitFor(() => {
      expect(screen.getByText("SIM-TEST-01")).toBeInTheDocument();
      expect(screen.getByText("79.1%")).toBeInTheDocument();
      expect(screen.getByText("83%")).toBeInTheDocument();
    });
    expect(screen.getByText(/Paired Strategy Comparison/i)).toBeInTheDocument();
    expect(screen.getByText(/Executable: false/i)).toBeInTheDocument();
  });

  it("renders 409 duplicate conflict error and enforces viewer read-only mode", async () => {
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
      if (url.includes("/api/v1/simulations?")) {
        return Promise.resolve(new Response(JSON.stringify(CATALOG), { status: 200 }));
      }
      if (url.endsWith("/api/v1/simulations/run") && init?.method === "POST") {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              detail: "Simulation job 'SIM-ACTIVE-1' for scenario 'emergency_surge' is already queued.",
            }),
            { status: 409, headers: { "Content-Type": "application/json" } }
          )
        );
      }
      return Promise.reject(new Error(`Unexpected URL: ${url}`));
    });

    renderDigitalTwin();
    await waitFor(() => {
      expect(screen.getByRole("button", { name: /run async simpy simulation/i })).toBeInTheDocument();
    });

    await user.click(screen.getByRole("button", { name: /run async simpy simulation/i }));
    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(/already queued/i);
    });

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
        screen.queryByRole("button", { name: /run async simpy simulation/i })
      ).not.toBeInTheDocument();
    });
    expect(screen.getByText(/Read-only viewer role/i)).toBeInTheDocument();
  });
});

