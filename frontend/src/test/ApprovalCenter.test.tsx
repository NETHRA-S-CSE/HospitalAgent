import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes } from "@/App";
import { useAuthStore } from "@/store/authStore";

const MOCK_APPROVALS = [
  {
    id: 1,
    plan_reference: "PLAN-SYNTH-001",
    requested_by_agent: "bed_agent",
    action_type: "bed_reallocation_proposal",
    summary: "Reserve MED-202 as overflow step-down bed for Emergency triage",
    reasoning: "Synthetic seed sample: ER occupancy is elevated.",
    proposed_payload: { bed_number: "MED-202", target_status: "reserved" },
    status: "pending",
    reviewed_by: null,
    review_note: null,
    created_at: "2026-12-04T10:00:00Z",
    reviewed_at: null,
  },
];

const MOCK_AUDIT_LOGS = [
  {
    id: 1,
    actor: "Ops Manager (Prototype)",
    action_type: "approval_approved",
    entity_type: "approval_actions",
    entity_id: "PLAN-SYNTH-001",
    details: { bed_number: "MED-202", executed: true },
    created_at: "2026-12-04T10:05:00Z",
  },
];

function renderApprovals() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter initialEntries={["/approvals"]}>
        <AppRoutes />
      </MemoryRouter>
    </QueryClientProvider>
  );
}

describe("Approval Center Page", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    useAuthStore.setState({
      isInitializing: false,
      accessToken: "test-jwt-token",
      profile: {
        user_id: "ops-mgr-uuid",
        email: "ops-manager@hospital.org",
        full_name: "Ops Manager",
        role: "operations_manager",
        capabilities: {
          can_view_operations: true,
          can_submit_bed_requests: true,
          can_view_all_approvals: true,
          can_decide_approvals: true,
          can_view_audit_logs: true,
          can_manage_roles: false,
        },
      },
      authError: null,
    });
  });

  it("renders approval proposals, submits decision, and shows audit logs", async () => {
    const user = userEvent.setup();
    let submittedPayload: string | null = null;

    vi.spyOn(globalThis, "fetch").mockImplementation((input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.endsWith("/health")) {
        return Promise.resolve(
          new Response(JSON.stringify({ status: "healthy", application: "HospitalAgent API" }), {
            status: 200,
          })
        );
      }
      if (url.endsWith("/api/v1/approvals")) {
        return Promise.resolve(new Response(JSON.stringify(MOCK_APPROVALS), { status: 200 }));
      }
      if (url.includes("/api/v1/audit-logs")) {
        return Promise.resolve(new Response(JSON.stringify(MOCK_AUDIT_LOGS), { status: 200 }));
      }
      if (url.endsWith("/api/v1/approvals/1/decision") && init?.method === "POST") {
        submittedPayload = String(init.body ?? "");
        return Promise.resolve(
          new Response(
            JSON.stringify({
              approval: {
                ...MOCK_APPROVALS[0],
                status: "approved",
                reviewed_by: "Ops Manager (Prototype)",
                review_note: "Approved after bed check",
              },
              audit_log: MOCK_AUDIT_LOGS[0],
              revalidation_passed: true,
              executed: true,
              contract_status: "provisional",
            }),
            { status: 200 }
          )
        );
      }
      return Promise.reject(new Error(`Unexpected URL: ${url}`));
    });

    renderApprovals();

    expect(screen.getByRole("status", { name: /loading approval queue/i })).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getAllByText("PLAN-SYNTH-001").length).toBeGreaterThanOrEqual(1);
    });

    expect(screen.getByRole("heading", { name: "Approval Center" })).toBeInTheDocument();
    expect(screen.getByText("Verified Reviewer (Server-Attributed)")).toBeInTheDocument();
    expect(screen.getByText("Immutable Audit Log Trail")).toBeInTheDocument();
    expect(screen.getByText("Recorded At")).toBeInTheDocument();
    expect(screen.getByText(/bed_number:/i)).toBeInTheDocument();

    const noteInput = screen.getByPlaceholderText(/Document clinical\/operational reason/i);
    await user.type(noteInput, "Approved after bed check");
    await user.click(screen.getByRole("button", { name: /submit decision/i }));

    await waitFor(() => {
      expect(submittedPayload).not.toBeNull();
    });
    expect(JSON.parse(submittedPayload!)).toEqual({
      decision: "approve",
      review_note: "Approved after bed check",
    });
  });

  it("renders error state with retry and empty state when queue is empty", async () => {
    const user = userEvent.setup();
    let shouldFail = true;

    vi.spyOn(globalThis, "fetch").mockImplementation((input) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.endsWith("/health")) {
        return Promise.resolve(
          new Response(JSON.stringify({ status: "healthy", application: "HospitalAgent API" }), {
            status: 200,
          })
        );
      }
      if (shouldFail) {
        return Promise.reject(new Error("Approval API unavailable"));
      }
      return Promise.resolve(new Response(JSON.stringify([]), { status: 200 }));
    });

    renderApprovals();

    await waitFor(() => {
      expect(screen.getByRole("alert")).toBeInTheDocument();
    });

    shouldFail = false;
    await user.click(screen.getByRole("button", { name: /retry/i }));

    await waitFor(() => {
      expect(screen.getByText("No approval proposals found")).toBeInTheDocument();
      expect(screen.getByText("No audit log entries yet")).toBeInTheDocument();
    });
  });
});

