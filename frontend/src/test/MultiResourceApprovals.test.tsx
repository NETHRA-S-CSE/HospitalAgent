import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes } from "@/App";
import { useAuthStore } from "@/store/authStore";

const MULTI_RESOURCE_PROPOSAL = {
  id: 10,
  plan_reference: "OPT-EMERG-10",
  requested_by_agent: "or_tools_emergency_optimizer",
  action_type: "emergency_bundle_proposal",
  summary: "Emergency surge bundle for ED (bed, staff, equipment)",
  reasoning: "Stage 5 OR-Tools optimization output staged for human approval.",
  proposed_payload: {
    optimization_id: "opt-10",
    operation_type: "emergency",
    snapshot_id: "snap-10",
    snapshot_timestamp: "2026-12-18T04:00:00+00:00",
    policy_source: "synthetic_test_policy",
    policy_version: "demo-benchmark-v1",
    solver_status: "optimal",
    fulfillment_status: "partial",
    assignments: [
      {
        assignment_id: "asg-bed-1",
        resource_category: "bed",
        request_id: "emerg-bed-1",
        resource_id: "BED-ED-01",
        target_department_code: "ED",
        source_department_code: "ED",
        is_transfer: false,
        start_time: "2026-12-18T04:05:00+00:00",
        end_time: "2026-12-18T10:05:00+00:00",
      },
      {
        assignment_id: "asg-staff-1",
        resource_category: "staff",
        request_id: "emerg-staff-1",
        resource_id: "EMP-102",
        target_department_code: "ED",
        source_department_code: "ED",
        is_transfer: false,
        role: "er_nurse",
        start_time: "2026-12-18T04:05:00+00:00",
        end_time: "2026-12-18T10:05:00+00:00",
      },
      {
        assignment_id: "asg-eq-1",
        resource_category: "equipment",
        request_id: "emerg-eq-1",
        resource_id: "EQ-VENT-01",
        target_department_code: "ED",
        source_department_code: "ICU",
        is_transfer: true,
        equipment_type: "ventilator",
        start_time: "2026-12-18T04:05:00+00:00",
        end_time: "2026-12-18T10:05:00+00:00",
      },
    ],
    unallocated_requests: [
      {
        request_id: "emerg-eq-2",
        resource_category: "equipment",
        explanation: "No second portable ventilator free in window",
      },
    ],
    executable: false,
    requires_human_approval: true,
    backend_revalidation_required: true,
  },
  status: "pending",
  reviewed_by: null,
  review_note: null,
  created_at: "2026-12-18T04:00:05Z",
  reviewed_at: null,
};

function renderApprovalCenter() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
  });
  return render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter initialEntries={["/approvals"]}>
        <AppRoutes />
      </MemoryRouter>
    </QueryClientProvider>
  );
}

describe("Approval Center Multi-Resource Proposals", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    useAuthStore.setState({
      isInitializing: false,
      accessToken: "ops-jwt-token",
      profile: {
        user_id: "ops-uuid",
        email: "ops@hospital.org",
        full_name: "Ops Lead",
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

  it("renders structured multi-resource assignments and executes atomic approval", async () => {
    const user = userEvent.setup();
    let decisionBody: string | null = null;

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
        return Promise.resolve(
          new Response(JSON.stringify([MULTI_RESOURCE_PROPOSAL]), { status: 200 })
        );
      }
      if (url.includes("/api/v1/audit-logs")) {
        return Promise.resolve(new Response(JSON.stringify([]), { status: 200 }));
      }
      if (url.endsWith("/api/v1/approvals/10/decision") && init?.method === "POST") {
        decisionBody = String(init.body ?? "");
        return Promise.resolve(
          new Response(
            JSON.stringify({
              approval: {
                ...MULTI_RESOURCE_PROPOSAL,
                status: "approved",
                reviewed_by: "ops@hospital.org",
                review_note: "Revalidated and approved ED surge bundle",
              },
              audit_log: {
                id: 55,
                actor: "ops@hospital.org",
                action_type: "approval_approved",
                entity_type: "approval_actions",
                entity_id: "OPT-EMERG-10",
                details: { executed: true, executed_assignments: 3 },
                created_at: "2026-12-18T04:02:00Z",
              },
              revalidation_passed: true,
              executed: true,
              contract_status: "stage6_multi_resource_validated",
            }),
            { status: 200 }
          )
        );
      }
      return Promise.reject(new Error(`Unexpected URL: ${url}`));
    });

    renderApprovalCenter();

    await waitFor(() => {
      expect(screen.getAllByText("OPT-EMERG-10").length).toBeGreaterThanOrEqual(1);
    });

    expect(screen.getByText("Policy: synthetic_test_policy")).toBeInTheDocument();
    expect(screen.getByText("Not Executed (Awaiting Approval)")).toBeInTheDocument();
    expect(screen.getByText("2026-12-18T04:00:00+00:00")).toBeInTheDocument();
    expect(screen.getByText("Proposed Assignments (3)")).toBeInTheDocument();
    expect(screen.getByText("BED-ED-01")).toBeInTheDocument();
    expect(screen.getByText("EMP-102")).toBeInTheDocument();
    expect(screen.getByText("EQ-VENT-01")).toBeInTheDocument();
    expect(
      screen.getAllByText(/No second portable ventilator free in window/i).length
    ).toBeGreaterThanOrEqual(1);

    const noteInput = screen.getByPlaceholderText(/Document clinical\/operational reason/i);
    await user.type(noteInput, "Revalidated and approved ED surge bundle");
    await user.click(screen.getByRole("button", { name: /submit decision/i }));

    await waitFor(() => {
      expect(decisionBody).not.toBeNull();
    });
    expect(JSON.parse(decisionBody!)).toEqual({
      decision: "approve",
      review_note: "Revalidated and approved ED surge bundle",
    });
  });

  it("displays 409 Conflict revalidation errors clearly without claiming execution", async () => {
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
      if (url.endsWith("/api/v1/approvals")) {
        return Promise.resolve(
          new Response(JSON.stringify([MULTI_RESOURCE_PROPOSAL]), { status: 200 })
        );
      }
      if (url.includes("/api/v1/audit-logs")) {
        return Promise.resolve(new Response(JSON.stringify([]), { status: 200 }));
      }
      if (url.endsWith("/api/v1/approvals/10/decision") && init?.method === "POST") {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              detail:
                "Approval revalidation failed: Snapshot exceeded max age (60 minutes). Generate a fresh optimization proposal.",
            }),
            { status: 409, headers: { "Content-Type": "application/json" } }
          )
        );
      }
      return Promise.reject(new Error(`Unexpected URL: ${url}`));
    });

    renderApprovalCenter();

    await waitFor(() => {
      expect(screen.getByText("BED-ED-01")).toBeInTheDocument();
    });

    const noteInput = screen.getByPlaceholderText(/Document clinical\/operational reason/i);
    await user.type(noteInput, "Attempt stale approval");
    await user.click(screen.getByRole("button", { name: /submit decision/i }));

    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(
        /Snapshot exceeded max age \(60 minutes\)/i
      );
    });
    expect(screen.getByText("Not Executed (Awaiting Approval)")).toBeInTheDocument();
  });
});
