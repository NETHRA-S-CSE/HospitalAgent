import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes } from "@/App";
import { useAuthStore } from "@/store/authStore";

function renderPath(path: string) {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter initialEntries={[path]}>
        <AppRoutes />
      </MemoryRouter>
    </QueryClientProvider>
  );
}

describe("Emergency, Digital Twin, and Analytics Demo Pages", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    useAuthStore.setState({
      isInitializing: false,
      accessToken: "test-jwt-token",
      profile: {
        user_id: "coord-uuid",
        email: "coord@hospital.org",
        full_name: "Coordinator Test",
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
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ status: "healthy", application: "HospitalAgent API" }), {
        status: 200,
      })
    );
  });

  it("Emergency Response Center renders scenarios and switches demo posture", async () => {
    const user = userEvent.setup();
    renderPath("/emergency");

    await waitFor(() => {
      expect(screen.getByText("EMG-01")).toBeInTheDocument();
    });

    expect(
      screen.getByText(/DEMO MODE — MOCK FIXTURES — NOT LIVE EMERGENCY DISPATCH/i)
    ).toBeInTheDocument();

    await user.selectOptions(screen.getByLabelText("Emergency Scenario"), "mass-casualty-drill");
    expect(screen.getByText("EMG-11")).toBeInTheDocument();
    expect(screen.getByText("Posture: Critical")).toBeInTheDocument();
  });

  it("Digital Twin renders scenario controls, updates demo preview, and shows chart", async () => {
    const user = userEvent.setup();
    renderPath("/digital-twin");

    expect(screen.getByRole("heading", { name: "Digital Twin" })).toBeInTheDocument();
    expect(screen.getByTestId("digital-twin-chart")).toBeInTheDocument();

    const surgeInput = screen.getByLabelText("Arrival Surge (%)");
    await user.clear(surgeInput);
    await user.type(surgeInput, "60");
    await user.click(screen.getByRole("button", { name: /run demo preview/i }));

    await waitFor(() => {
      expect(screen.getByText(/Mock hourly comparison for \+60% arrivals/i)).toBeInTheDocument();
    });
  });

  it("Performance Analytics renders demo KPIs and comparison charts", async () => {
    renderPath("/analytics");

    await waitFor(() => {
      expect(screen.getByTestId("analytics-charts")).toBeInTheDocument();
    });

    expect(screen.getByRole("heading", { name: "Performance Analytics" })).toBeInTheDocument();
    expect(screen.getByText("93.4%")).toBeInTheDocument();
    expect(
      screen.getByText(/7-Day Bed Demand Forecast vs\. Synthetic Actuals/i)
    ).toBeInTheDocument();
  });
});

