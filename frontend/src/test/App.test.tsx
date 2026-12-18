import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes } from "@/App";
import { NAV_ITEMS } from "@/components/layout/navigation";
import { useAuthStore } from "@/store/authStore";
import { useUiStore } from "@/store/uiStore";

const SAMPLE_OVERVIEW = {
  total_departments: 5,
  total_beds: 15,
  available_beds: 6,
  occupied_beds: 6,
  reserved_beds: 2,
  maintenance_beds: 1,
  bed_occupancy_rate_pct: 40.0,
  total_staff: 12,
  available_staff: 7,
  total_inventory_items: 8,
  low_stock_inventory_count: 3,
  total_equipment: 10,
  available_equipment: 5,
  maintenance_equipment: 1,
  pending_approvals: 1,
  contract_status: "provisional",
};

const SAMPLE_BEDS = [
  {
    id: 1,
    bed_number: "ICU-301",
    department_id: 3,
    ward_type: "icu",
    status: "occupied",
    is_critical: true,
    updated_at: "2026-12-04T10:00:00Z",
    department: { id: 3, code: "ICU", name: "ICU", floor: "Floor 3" },
  },
];

const SAMPLE_STAFF = [
  {
    id: 1,
    employee_code: "DOC-101",
    full_name: "Dr. Synthetic Physician 1",
    role: "doctor",
    department_id: 1,
    shift: "day",
    availability_status: "available",
    workload_score: 45,
    updated_at: "2026-12-04T10:00:00Z",
    department: { id: 1, code: "ER", name: "Emergency", floor: "Floor 1" },
  },
];

const SAMPLE_INVENTORY = [
  {
    id: 1,
    sku: "SUP-MSK-002",
    name: "N95 Respirator Masks",
    category: "ppe",
    quantity: 40,
    reorder_threshold: 50,
    unit: "boxes",
    updated_at: "2026-12-04T10:00:00Z",
    is_low_stock: true,
  },
];

const SAMPLE_EQUIPMENT = [
  {
    id: 1,
    asset_tag: "EQ-VENT-001",
    name: "ICU Mechanical Ventilator A1",
    department_id: 3,
    status: "available",
    utilization_pct: 22,
    updated_at: "2026-12-04T10:00:00Z",
    department: { id: 3, code: "ICU", name: "ICU", floor: "Floor 3" },
  },
];

const MOCK_APPROVALS = [
  {
    id: 1,
    plan_reference: "PLAN-SYNTH-001",
    requested_by_agent: "bed_agent",
    action_type: "bed_reallocation_proposal",
    summary: "Reserve MED-202",
    reasoning: null,
    proposed_payload: { bed_number: "MED-202", target_status: "reserved" },
    status: "pending",
    reviewed_by: null,
    review_note: null,
    created_at: "2026-12-04T10:00:00Z",
    reviewed_at: null,
  },
];

function mockApiSuccess() {
  return vi.spyOn(globalThis, "fetch").mockImplementation((input) => {
    const url = typeof input === "string" ? input : input.toString();
    if (url.endsWith("/health")) {
      return Promise.resolve(
        new Response(
          JSON.stringify({ status: "healthy", application: "HospitalAgent API" }),
          { status: 200 }
        )
      );
    }
    if (url.endsWith("/api/v1/overview")) {
      return Promise.resolve(new Response(JSON.stringify(SAMPLE_OVERVIEW), { status: 200 }));
    }
    if (url.endsWith("/api/v1/beds")) {
      return Promise.resolve(new Response(JSON.stringify(SAMPLE_BEDS), { status: 200 }));
    }
    if (url.endsWith("/api/v1/staff")) {
      return Promise.resolve(new Response(JSON.stringify(SAMPLE_STAFF), { status: 200 }));
    }
    if (url.endsWith("/api/v1/inventory")) {
      return Promise.resolve(new Response(JSON.stringify(SAMPLE_INVENTORY), { status: 200 }));
    }
    if (url.endsWith("/api/v1/equipment")) {
      return Promise.resolve(new Response(JSON.stringify(SAMPLE_EQUIPMENT), { status: 200 }));
    }
    if (url.endsWith("/api/v1/approvals")) {
      return Promise.resolve(new Response(JSON.stringify(MOCK_APPROVALS), { status: 200 }));
    }
    if (url.includes("/api/v1/audit-logs")) {
      return Promise.resolve(new Response(JSON.stringify([]), { status: 200 }));
    }
    if (url.endsWith("/api/v1/admin/users")) {
      return Promise.resolve(new Response(JSON.stringify([]), { status: 200 }));
    }
    return Promise.reject(new Error(`Unexpected URL: ${url}`));
  });
}

function renderWithRouter(initialEntries: string[] = ["/"]) {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false },
    },
  });
  return render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter initialEntries={initialEntries}>
        <AppRoutes />
      </MemoryRouter>
    </QueryClientProvider>
  );
}

describe("HospitalAgent Milestone 5 Frontend", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    useUiStore.setState({ isSidebarCollapsed: false, isMobileNavOpen: false });
    useAuthStore.setState({
      isInitializing: false,
      accessToken: "test-jwt-token",
      profile: {
        user_id: "test-admin-uuid",
        email: "admin@hospital.org",
        full_name: "Admin Reviewer",
        role: "admin",
        capabilities: {
          can_view_operations: true,
          can_submit_bed_requests: true,
          can_view_all_approvals: true,
          can_decide_approvals: true,
          can_view_audit_logs: true,
          can_manage_roles: true,
        },
      },
      authError: null,
    });
  });

  it("renders application layout, sidebar with all 10 routes, and active highlight", async () => {
    mockApiSuccess();
    renderWithRouter(["/"]);

    expect(screen.getByLabelText("Desktop sidebar")).toBeInTheDocument();
    for (const item of NAV_ITEMS) {
      expect(screen.getByRole("link", { name: item.title })).toBeInTheDocument();
    }

    const commandLink = screen.getByRole("link", { name: "Command Center" });
    expect(commandLink).toHaveAttribute("aria-current", "page");
  });

  it("renders Command Center KPIs, Recharts container, and React Flow prototype", async () => {
    mockApiSuccess();
    renderWithRouter(["/"]);

    expect(screen.getByRole("status", { name: /loading hospital overview/i })).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByText("6 / 15")).toBeInTheDocument();
    });

    expect(screen.getByRole("heading", { name: "HospitalAgent Command Center" })).toBeInTheDocument();
    expect(screen.getByText("API: healthy")).toBeInTheDocument();
    expect(screen.getByText("WS: connecting")).toBeInTheDocument();
    expect(screen.getByText("Agents: Bed/Staff live · 4 conceptual")).toBeInTheDocument();
    expect(screen.getByText("7 / 12")).toBeInTheDocument();
    expect(screen.getByText("5 / 10")).toBeInTheDocument();
    expect(screen.getByText(/3 item\(s\) at or below reorder threshold/i)).toBeInTheDocument();
    expect(screen.getByTestId("guided-workflow-card")).toBeInTheDocument();
    expect(screen.getByTestId("resource-overview-charts")).toBeInTheDocument();
    expect(screen.getByText("Bed Status Distribution")).toBeInTheDocument();
    expect(screen.getByText("Resource Availability Overview")).toBeInTheDocument();
    expect(screen.getByTestId("architecture-flow-prototype")).toBeInTheDocument();
    expect(screen.getByText("Static Architecture Prototype")).toBeInTheDocument();
  });

  it("renders error state and retries fetching when retry button is clicked", async () => {
    const user = userEvent.setup();
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockRejectedValue(new Error("Network error"));

    renderWithRouter(["/"]);

    await waitFor(() => {
      expect(screen.getByRole("alert")).toBeInTheDocument();
    });

    expect(screen.getByText(/unable to reach fastapi backend/i)).toBeInTheDocument();
    expect(screen.getByText("API: offline")).toBeInTheDocument();

    fetchMock.mockRestore();
    mockApiSuccess();

    await user.click(screen.getByRole("button", { name: /retry/i }));

    await waitFor(() => {
      expect(screen.getByText("6 / 15")).toBeInTheDocument();
    });
  });

  it("toggles Zustand sidebar collapsed state via sidebar button", async () => {
    const user = userEvent.setup();
    mockApiSuccess();
    renderWithRouter(["/"]);

    expect(useUiStore.getState().isSidebarCollapsed).toBe(false);
    await user.click(screen.getByRole("button", { name: "Collapse sidebar" }));
    expect(useUiStore.getState().isSidebarCollapsed).toBe(true);

    await user.click(screen.getByRole("button", { name: "Expand sidebar" }));
    expect(useUiStore.getState().isSidebarCollapsed).toBe(false);
  });

  it.each(NAV_ITEMS.filter((item) => item.path !== "/"))(
    "renders route $path ($title) and highlights active link",
    async (item) => {
      mockApiSuccess();
      renderWithRouter([item.path]);

      expect(screen.getByRole("heading", { name: item.title })).toBeInTheDocument();
      expect(screen.getByRole("link", { name: item.title })).toHaveAttribute(
        "aria-current",
        "page"
      );
    }
  );

  it("navigates via sidebar to all four read-only resource pages", async () => {
    const user = userEvent.setup();
    mockApiSuccess();
    renderWithRouter(["/"]);

    await user.click(screen.getByRole("link", { name: "Bed Management" }));
    await waitFor(() => {
      expect(screen.getByText("ICU-301")).toBeInTheDocument();
    });

    await user.click(screen.getByRole("link", { name: "Staff Management" }));
    await waitFor(() => {
      expect(screen.getByText("DOC-101")).toBeInTheDocument();
    });

    await user.click(screen.getByRole("link", { name: "Inventory" }));
    await waitFor(() => {
      expect(screen.getByText("SUP-MSK-002")).toBeInTheDocument();
    });

    await user.click(screen.getByRole("link", { name: "Equipment" }));
    await waitFor(() => {
      expect(screen.getByText("EQ-VENT-001")).toBeInTheDocument();
    });

    await user.click(screen.getByRole("link", { name: "Agent Activity Monitor" }));
    await waitFor(() => {
      expect(screen.getByText("TRC-DEMO-101")).toBeInTheDocument();
    });
  });

  it("renders 404 page for unknown routes", () => {
    mockApiSuccess();
    renderWithRouter(["/non-existent-route"]);

    expect(screen.getByText("404 — Page Not Found")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /go to command center/i })).toBeInTheDocument();
  });

  it("submits React Hook Form preview and updates operational summary", async () => {
    const user = userEvent.setup();
    mockApiSuccess();
    renderWithRouter(["/"]);

    await waitFor(() => {
      expect(screen.getByText("6 / 15")).toBeInTheDocument();
    });

    const select = screen.getByLabelText("Department Focus");
    await user.selectOptions(select, "ICU");
    await user.click(screen.getByRole("button", { name: /apply ui preview/i }));

    await waitFor(() => {
      expect(screen.getByText(/Focus: ICU/i)).toBeInTheDocument();
    });
  });
});
