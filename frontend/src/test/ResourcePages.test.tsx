import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes } from "@/App";
import { useAuthStore } from "@/store/authStore";

const MOCK_BEDS = [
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
  {
    id: 2,
    bed_number: "ER-102",
    department_id: 1,
    ward_type: "emergency",
    status: "available",
    is_critical: false,
    updated_at: "2026-12-04T10:00:00Z",
    department: { id: 1, code: "ER", name: "Emergency", floor: "Floor 1" },
  },
  {
    id: 3,
    bed_number: "MED-204",
    department_id: 2,
    ward_type: "general",
    status: "maintenance",
    is_critical: false,
    updated_at: "2026-12-04T10:00:00Z",
    department: { id: 2, code: "MED", name: "General Medicine", floor: "Floor 2" },
  },
];

const MOCK_STAFF = [
  {
    id: 1,
    employee_code: "DOC-101",
    full_name: "Dr. Synthetic Physician 1",
    role: "doctor",
    department_id: 1,
    shift: "day",
    availability_status: "on_duty",
    workload_score: 78,
    updated_at: "2026-12-04T10:00:00Z",
    department: { id: 1, code: "ER", name: "Emergency", floor: "Floor 1" },
  },
  {
    id: 2,
    employee_code: "NRS-203",
    full_name: "Nurse Synthetic Staff 3",
    role: "nurse",
    department_id: 2,
    shift: "evening",
    availability_status: "available",
    workload_score: 40,
    updated_at: "2026-12-04T10:00:00Z",
    department: { id: 2, code: "MED", name: "General Medicine", floor: "Floor 2" },
  },
];

const MOCK_INVENTORY = [
  {
    id: 1,
    sku: "SUP-GLV-001",
    name: "Nitrile Examination Gloves",
    category: "ppe",
    quantity: 450,
    reorder_threshold: 150,
    unit: "boxes",
    updated_at: "2026-12-04T10:00:00Z",
    is_low_stock: false,
  },
  {
    id: 2,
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

const MOCK_EQUIPMENT = [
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
  {
    id: 2,
    asset_tag: "EQ-MON-003",
    name: "Pediatric Patient Monitor M3",
    department_id: 5,
    status: "maintenance",
    utilization_pct: 0,
    updated_at: "2026-12-04T10:00:00Z",
    department: { id: 5, code: "PED", name: "Pediatrics", floor: "Floor 2" },
  },
];

function renderRoute(path: string) {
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

function mockEndpoints(overrides?: { failResource?: boolean }) {
  return vi.spyOn(globalThis, "fetch").mockImplementation((input) => {
    const url = typeof input === "string" ? input : input.toString();
    if (url.endsWith("/health")) {
      return Promise.resolve(
        new Response(JSON.stringify({ status: "healthy", application: "HospitalAgent API" }), {
          status: 200,
        })
      );
    }
    if (overrides?.failResource) {
      return Promise.reject(new Error("Backend unreachable"));
    }
    if (url.endsWith("/api/v1/beds")) {
      return Promise.resolve(new Response(JSON.stringify(MOCK_BEDS), { status: 200 }));
    }
    if (url.endsWith("/api/v1/staff")) {
      return Promise.resolve(new Response(JSON.stringify(MOCK_STAFF), { status: 200 }));
    }
    if (url.endsWith("/api/v1/inventory")) {
      return Promise.resolve(new Response(JSON.stringify(MOCK_INVENTORY), { status: 200 }));
    }
    if (url.endsWith("/api/v1/equipment")) {
      return Promise.resolve(new Response(JSON.stringify(MOCK_EQUIPMENT), { status: 200 }));
    }
    return Promise.reject(new Error(`Unexpected URL: ${url}`));
  });
}

describe("Resource Management Read-Only Pages", () => {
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
  });

  it("Bed Management renders KPIs, table, search/filters, loading and error/retry states", async () => {
    const user = userEvent.setup();
    const fetchSpy = mockEndpoints({ failResource: true });

    renderRoute("/beds");
    expect(screen.getByRole("status", { name: /loading bed inventory/i })).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByRole("alert")).toBeInTheDocument();
    });

    fetchSpy.mockRestore();
    mockEndpoints();
    await user.click(screen.getByRole("button", { name: /retry/i }));

    await waitFor(() => {
      expect(screen.getByText("ICU-301")).toBeInTheDocument();
    });

    expect(screen.getByRole("heading", { name: "Bed Management" })).toBeInTheDocument();
    expect(screen.getByText("33.3% current occupancy")).toBeInTheDocument();
    expect(screen.getByText("ER-102")).toBeInTheDocument();
    expect(screen.getByText("MED-204")).toBeInTheDocument();

    await user.selectOptions(screen.getByLabelText("Bed Status"), "available");
    expect(screen.getByText("ER-102")).toBeInTheDocument();
    expect(screen.queryByText("ICU-301")).not.toBeInTheDocument();

    await user.selectOptions(screen.getByLabelText("Bed Status"), "ALL");
    await user.type(screen.getByPlaceholderText(/ICU-301/i), "MED-204");
    expect(screen.getByText("MED-204")).toBeInTheDocument();
    expect(screen.queryByText("ER-102")).not.toBeInTheDocument();
  });

  it("Staff Management renders KPIs, department distribution, filters, and error/retry", async () => {
    const user = userEvent.setup();
    const fetchSpy = mockEndpoints({ failResource: true });

    renderRoute("/staff");
    expect(screen.getByRole("status", { name: /loading staff roster/i })).toBeInTheDocument();
    await waitFor(() => expect(screen.getByRole("alert")).toBeInTheDocument());

    fetchSpy.mockRestore();
    mockEndpoints();
    await user.click(screen.getByRole("button", { name: /retry/i }));

    await waitFor(() => expect(screen.getByText("DOC-101")).toBeInTheDocument());

    expect(screen.getByRole("heading", { name: "Staff Management" })).toBeInTheDocument();
    expect(screen.getByText("Department-Wise Staff Distribution")).toBeInTheDocument();
    expect(screen.getByText("Nurse Synthetic Staff 3")).toBeInTheDocument();

    await user.selectOptions(screen.getByLabelText("Availability"), "available");
    expect(screen.getByText("NRS-203")).toBeInTheDocument();
    expect(screen.queryByText("DOC-101")).not.toBeInTheDocument();

    await user.selectOptions(screen.getByLabelText("Availability"), "ALL");
    await user.type(screen.getByPlaceholderText(/DOC-101/i), "Physician");
    expect(screen.getByText("DOC-101")).toBeInTheDocument();
    expect(screen.queryByText("NRS-203")).not.toBeInTheDocument();
  });

  it("Inventory renders KPIs, low-stock indicators, filters, and error/retry", async () => {
    const user = userEvent.setup();
    const fetchSpy = mockEndpoints({ failResource: true });

    renderRoute("/inventory");
    expect(screen.getByRole("status", { name: /loading medical inventory/i })).toBeInTheDocument();
    await waitFor(() => expect(screen.getByRole("alert")).toBeInTheDocument());

    fetchSpy.mockRestore();
    mockEndpoints();
    await user.click(screen.getByRole("button", { name: /retry/i }));

    await waitFor(() => expect(screen.getByText("SUP-MSK-002")).toBeInTheDocument());

    expect(screen.getByRole("heading", { name: "Inventory" })).toBeInTheDocument();
    expect(screen.getByText("Low Stock")).toBeInTheDocument();
    expect(screen.getByText("In Stock")).toBeInTheDocument();
    expect(screen.getByText("490")).toBeInTheDocument();

    await user.selectOptions(screen.getByLabelText("Stock Status"), "low_stock");
    expect(screen.getByText("N95 Respirator Masks")).toBeInTheDocument();
    expect(screen.queryByText("Nitrile Examination Gloves")).not.toBeInTheDocument();

    await user.selectOptions(screen.getByLabelText("Stock Status"), "ALL");
    await user.type(screen.getByPlaceholderText(/Masks/i), "Gloves");
    expect(screen.getByText("Nitrile Examination Gloves")).toBeInTheDocument();
    expect(screen.queryByText("N95 Respirator Masks")).not.toBeInTheDocument();
  });

  it("Equipment renders KPIs, status badges, filters, and error/retry", async () => {
    const user = userEvent.setup();
    const fetchSpy = mockEndpoints({ failResource: true });

    renderRoute("/equipment");
    expect(screen.getByRole("status", { name: /loading equipment catalog/i })).toBeInTheDocument();
    await waitFor(() => expect(screen.getByRole("alert")).toBeInTheDocument());

    fetchSpy.mockRestore();
    mockEndpoints();
    await user.click(screen.getByRole("button", { name: /retry/i }));

    await waitFor(() => expect(screen.getByText("EQ-VENT-001")).toBeInTheDocument());

    expect(screen.getByRole("heading", { name: "Equipment" })).toBeInTheDocument();
    expect(screen.getByText("ICU Mechanical Ventilator A1")).toBeInTheDocument();
    expect(screen.getByText("Pediatric Patient Monitor M3")).toBeInTheDocument();
    expect(screen.getByText("22%")).toBeInTheDocument();

    await user.selectOptions(screen.getByLabelText("Status"), "maintenance");
    expect(screen.getByText("EQ-MON-003")).toBeInTheDocument();
    expect(screen.queryByText("EQ-VENT-001")).not.toBeInTheDocument();

    await user.selectOptions(screen.getByLabelText("Status"), "ALL");
    await user.type(screen.getByPlaceholderText(/EQ-VENT-001/i), "Ventilator");
    expect(screen.getByText("EQ-VENT-001")).toBeInTheDocument();
    expect(screen.queryByText("EQ-MON-003")).not.toBeInTheDocument();
  });

  it.each([
    { path: "/beds", apiPath: "/api/v1/beds", emptyHeading: "No matching beds found" },
    { path: "/staff", apiPath: "/api/v1/staff", emptyHeading: "No matching staff members found" },
    { path: "/inventory", apiPath: "/api/v1/inventory", emptyHeading: "No matching inventory items found" },
    { path: "/equipment", apiPath: "/api/v1/equipment", emptyHeading: "No matching equipment found" },
  ])("renders empty state on $path when API returns []", async ({ path, apiPath, emptyHeading }) => {
    vi.spyOn(globalThis, "fetch").mockImplementation((input) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.endsWith("/health")) {
        return Promise.resolve(
          new Response(JSON.stringify({ status: "healthy", application: "HospitalAgent API" }), {
            status: 200,
          })
        );
      }
      if (url.endsWith(apiPath)) {
        return Promise.resolve(new Response(JSON.stringify([]), { status: 200 }));
      }
      return Promise.reject(new Error(`Unexpected URL: ${url}`));
    });

    renderRoute(path);

    await waitFor(() => {
      expect(screen.getByText(emptyHeading)).toBeInTheDocument();
    });
  });
});
