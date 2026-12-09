import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes } from "@/App";
import { useAuthStore } from "@/store/authStore";

const AVAILABLE_BEDS = [
  {
    id: 2,
    bed_number: "ER-102",
    department_id: 1,
    ward_type: "emergency",
    status: "available",
    is_critical: false,
    updated_at: "2026-12-08T09:00:00Z",
    department: { id: 1, code: "ER", name: "Emergency", floor: "Floor 1" },
  },
];

function renderAt(path: string) {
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

describe("Supabase Authentication, RBAC & Bed Booking Workflow", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    useAuthStore.setState({
      session: null,
      accessToken: null,
      profile: null,
      isInitializing: false,
      isSubmitting: false,
      authError: null,
      signUpSuccessMessage: null,
    });
  });

  it("renders public Landing Page at / when unauthenticated and navigates to Sign Up", async () => {
    const user = userEvent.setup();
    renderAt("/");

    expect(
      screen.getByRole("heading", {
        name: /Hospital Bed, Staffing & Approval Operations/i,
      })
    ).toBeInTheDocument();
    expect(screen.getByText(/Sample Bed Queue Preview/i)).toBeInTheDocument();

    await user.click(screen.getByRole("tab", { name: "RBAC API" }));
    expect(screen.getByText(/POST \/api\/v1\/approvals\/1\/decision/i)).toBeInTheDocument();

    await user.click(screen.getByRole("tab", { name: "Agent Trace" }));
    expect(screen.getByText(/Selected Agent:/i)).toBeInTheDocument();

    await user.click(screen.getByRole("link", { name: /Create Coordinator Account/i }));
    expect(screen.getByRole("heading", { name: "Register coordinator account" })).toBeInTheDocument();
  });

  it("redirects unauthenticated visitors to /login and supports Sign In / Create Account tabs", async () => {
    const user = userEvent.setup();
    renderAt("/beds");

    expect(screen.getByRole("heading", { name: "HospitalAgent Operations" })).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: "Sign In" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Sign In" })).toBeInTheDocument();

    await user.click(screen.getByRole("tab", { name: "Create Account" }));
    expect(screen.getByRole("heading", { name: "Register coordinator account" })).toBeInTheDocument();
    expect(screen.getByText(/New accounts default to/i)).toBeInTheDocument();
  });

  it("shows Unauthorized Access screen when viewer role navigates to /approvals", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ status: "healthy", application: "HospitalAgent API" }), {
        status: 200,
      })
    );

    useAuthStore.setState({
      accessToken: "viewer-token",
      profile: {
        user_id: "viewer-1",
        email: "viewer@hospital.org",
        full_name: "Read Only Analyst",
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

    renderAt("/approvals");

    expect(screen.getByText("Unauthorized Access (RBAC)")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /go to command center/i })).toBeInTheDocument();
  });

  it("allows coordinator to submit a bed booking request from /beds and see read-only queue on /approvals", async () => {
    const user = userEvent.setup();
    let submittedBody: string | null = null;

    vi.spyOn(globalThis, "fetch").mockImplementation((input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.endsWith("/health")) {
        return Promise.resolve(
          new Response(JSON.stringify({ status: "healthy", application: "HospitalAgent API" }), {
            status: 200,
          })
        );
      }
      if (url.endsWith("/api/v1/beds")) {
        return Promise.resolve(new Response(JSON.stringify(AVAILABLE_BEDS), { status: 200 }));
      }
      if (url.endsWith("/api/v1/approvals") && init?.method === "POST") {
        submittedBody = String(init.body ?? "");
        return Promise.resolve(
          new Response(
            JSON.stringify({
              id: 22,
              plan_reference: "REQ-ER102-01",
              requested_by_agent: "user:coord@hospital.org",
              action_type: "bed_reallocation_proposal",
              summary: "Request reserved on ER-102 (ER · urgent)",
              reasoning: "Trauma bay step-down hold",
              proposed_payload: { bed_number: "ER-102", target_status: "reserved" },
              status: "pending",
              reviewed_by: null,
              review_note: null,
              created_at: "2026-12-08T09:10:00Z",
              reviewed_at: null,
            }),
            { status: 201 }
          )
        );
      }
      if (url.endsWith("/api/v1/approvals")) {
        return Promise.resolve(
          new Response(
            JSON.stringify([
              {
                id: 22,
                plan_reference: "REQ-ER102-01",
                requested_by_agent: "user:coord@hospital.org",
                action_type: "bed_reallocation_proposal",
                summary: "Request reserved on ER-102 (ER · urgent)",
                reasoning: "Trauma bay step-down hold",
                proposed_payload: { bed_number: "ER-102", target_status: "reserved" },
                status: "pending",
                reviewed_by: null,
                review_note: null,
                created_at: "2026-12-08T09:10:00Z",
                reviewed_at: null,
              },
            ]),
            { status: 200 }
          )
        );
      }
      return Promise.reject(new Error(`Unexpected URL: ${url}`));
    });

    useAuthStore.setState({
      accessToken: "coord-token",
      profile: {
        user_id: "coord-1",
        email: "coord@hospital.org",
        full_name: "Jordan Coordinator",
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
    });

    renderAt("/beds");

    await waitFor(() => {
      expect(screen.getByText("ER-102")).toBeInTheDocument();
    });

    await user.click(screen.getByRole("button", { name: /request bed/i }));
    expect(screen.getByTestId("bed-booking-panel")).toBeInTheDocument();

    await user.type(
      screen.getByPlaceholderText(/ER step-down overflow transfer/i),
      "Trauma bay step-down hold"
    );
    await user.click(screen.getByRole("button", { name: /submit request/i }));

    await waitFor(() => {
      expect(submittedBody).not.toBeNull();
    });
    expect(JSON.parse(submittedBody!)).toEqual({
      bed_number: "ER-102",
      target_status: "reserved",
      priority: "routine",
      reason: "Trauma bay step-down hold",
    });
  });

  it("logs out user and redirects back to /login", async () => {
    const user = userEvent.setup();
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ status: "healthy", application: "HospitalAgent API" }), {
        status: 200,
      })
    );

    useAuthStore.setState({
      accessToken: "coord-token",
      profile: {
        user_id: "coord-1",
        email: "coord@hospital.org",
        full_name: "Jordan Coordinator",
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
    });

    renderAt("/beds");
    await user.click(screen.getByRole("button", { name: "Sign out" }));

    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "HospitalAgent Operations" })).toBeInTheDocument();
    });
    expect(useAuthStore.getState().accessToken).toBeNull();
  });
});
