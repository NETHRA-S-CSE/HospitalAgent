import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes } from "@/App";
import * as mockAgentService from "@/services/mockAgentActivity";
import { useAuthStore } from "@/store/authStore";

function renderAgentsRoute() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter initialEntries={["/agents"]}>
        <AppRoutes />
      </MemoryRouter>
    </QueryClientProvider>
  );
}

describe("Agent Activity Monitor Page (Milestone 6)", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.spyOn(globalThis, "fetch").mockImplementation((input) => {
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
          new Response(JSON.stringify({ detail: "Mock offline in isolated fixture test" }), {
            status: 503,
            headers: { "Content-Type": "application/json" },
          })
        );
      }
      return Promise.resolve(new Response("{}", { status: 200 }));
    });
    useAuthStore.setState({
      isInitializing: false,
      accessToken: "test-jwt-token",
      profile: {
        user_id: "viewer-uuid",
        email: "viewer@hospital.org",
        full_name: "Viewer Test",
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
      authError: null,
    });
  });

  it("renders mock disclaimer, KPIs, 6 conceptual agents, workflow graph, and trace detail", async () => {
    const user = userEvent.setup();
    renderAgentsRoute();

    await waitFor(() => {
      expect(screen.getByText("TRC-DEMO-101")).toBeInTheDocument();
    });

    expect(screen.getByRole("heading", { name: "Agent Activity Monitor" })).toBeInTheDocument();
    expect(
      screen.getByText(/DEMO MODE — MOCK FIXTURES — NOT REAL AGENT EXECUTION/i)
    ).toBeInTheDocument();

    // KPI cards marked DEMO DATA
    expect(screen.getByText("Conceptual Agents")).toBeInTheDocument();
    expect(screen.getByText("Simulated Trace Runs")).toBeInTheDocument();
    expect(screen.getByText("Simulated Policy Checks")).toBeInTheDocument();
    expect(screen.getByText("Approval-Gated Proposals")).toBeInTheDocument();

    // All 6 conceptual agents rendered
    for (const agentName of [
      "Bed Agent",
      "Staff Agent",
      "Emergency Agent",
      "Inventory Agent",
      "Equipment Agent",
      "Patient Flow Agent",
    ]) {
      expect(screen.getAllByText(agentName).length).toBeGreaterThanOrEqual(1);
    }

    // Workflow graph container
    expect(screen.getByTestId("agent-workflow-graph")).toBeInTheDocument();
    expect(
      screen.getByText(/Conceptual demonstration only — not a live execution graph/i)
    ).toBeInTheDocument();
    expect(screen.getAllByText("Simulated Running").length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText("Demo Active").length).toBeGreaterThanOrEqual(1);

    // Default trace detail rendered, then switch to TRC-DEMO-102
    const detailPanel = screen.getByTestId("trace-detail-panel");
    expect(detailPanel).toHaveTextContent("TRC-DEMO-101");
    expect(detailPanel).toHaveTextContent("POL-BED-04");
    expect(detailPanel).toHaveTextContent("query_bed_capacity_tool");

    await user.click(screen.getByText("TRC-DEMO-102"));
    expect(detailPanel).toHaveTextContent("TRC-DEMO-102");
    expect(detailPanel).toHaveTextContent("POL-INV-02");
    expect(detailPanel).toHaveTextContent("scan_inventory_thresholds_tool");
  });

  it("supports search and filter controls and shows empty state when no traces match", async () => {
    const user = userEvent.setup();
    renderAgentsRoute();

    await waitFor(() => {
      expect(screen.getByText("TRC-DEMO-101")).toBeInTheDocument();
    });

    await user.selectOptions(screen.getByLabelText("Agent"), "staff-agent");
    expect(screen.getByText("TRC-DEMO-103")).toBeInTheDocument();
    expect(screen.queryByText("TRC-DEMO-101")).not.toBeInTheDocument();

    await user.selectOptions(screen.getByLabelText("Agent"), "ALL");
    await user.type(screen.getByPlaceholderText(/TRC-DEMO-101/i), "no-such-trace");
    expect(screen.getByText("No matching simulated traces found")).toBeInTheDocument();
  });

  it("renders loading, error, retry, and full empty state cleanly", async () => {
    const user = userEvent.setup();
    const spy = vi
      .spyOn(mockAgentService, "fetchMockAgentActivity")
      .mockImplementationOnce(
        () => new Promise((_resolve, reject) => setTimeout(() => reject(new Error("Mock load failed")), 30))
      )
      .mockResolvedValueOnce({
        isMockFixture: true,
        disclaimer: "DEMO MODE — MOCK FIXTURES — NOT REAL AGENT EXECUTION",
        agents: [],
        traces: [],
      });

    renderAgentsRoute();

    expect(screen.getByRole("status", { name: /loading mock agent activity/i })).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByRole("alert")).toBeInTheDocument();
    });
    expect(screen.getByText(/Mock load failed/i)).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /retry/i }));

    await waitFor(() => {
      expect(screen.getByText("No simulated agent activity available")).toBeInTheDocument();
    });
    expect(spy).toHaveBeenCalledTimes(2);
  });
});
