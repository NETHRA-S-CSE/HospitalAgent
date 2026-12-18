import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { OptimizationProposalPanel } from "@/components/optimization/OptimizationProposalPanel";
import { useAuthStore } from "@/store/authStore";

function renderPanel() {
  const qc = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
  });
  return render(
    <QueryClientProvider client={qc}>
      <MemoryRouter>
        <OptimizationProposalPanel />
      </MemoryRouter>
    </QueryClientProvider>
  );
}

describe("OptimizationProposalPanel (Stage 5 Integration)", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    useAuthStore.setState({
      isInitializing: false,
      accessToken: "test-jwt",
      profile: {
        user_id: "coord-1",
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
    });
  });

  it("submits optimization request, displays proposed assignment, and links staged approval", async () => {
    const user = userEvent.setup();
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(
        JSON.stringify({
          optimization_result: {
            optimization_id: "opt-stage5test",
            optimization_type: "bed",
            solver_engine: "ortools_cp_sat",
            solver_status: "OPTIMAL",
            fulfillment_status: "COMPLETE",
            snapshot_id: "snap-123",
            snapshot_timestamp: "2026-12-18T10:00:00+00:00",
            proposed_assignments: [
              {
                assignment_id: "prop-1",
                resource_category: "bed",
                request_id: "REQ-BED-1",
                resource_id: "ER-102",
                target_department_code: "ER",
                source_department_code: "ER",
                is_transfer: false,
                start_time: "2026-12-18T10:00:00+00:00",
                end_time: "2026-12-18T14:00:00+00:00",
              },
            ],
            unallocated_requests: [],
            constraint_violations: [],
            diagnostics: [],
            execution_time_ms: 12.5,
            validation_passed: true,
            requires_human_approval: true,
            backend_revalidation_required: true,
            executable: false,
            synthetic_only: true,
            is_clinically_validated: false,
            policy_version: "synthetic_benchmark_policy_v0.1",
            policy_source: "synthetic_test_policy",
          },
          policy_source: "synthetic_test_policy",
          is_demo_only: true,
          clinically_approved: false,
          validation_passed: true,
          validation_violations: [],
          approval_action: {
            id: 42,
            plan_reference: "PLAN-OPT-STAGE5TEST",
            requested_by_agent: "optimization_service",
            action_type: "bed_allocation_batch_proposal",
            summary: "[BED] 1 proposed assignment(s)",
            reasoning: "Test",
            proposed_payload: {},
            status: "pending",
            created_at: "2026-12-18T10:00:01+00:00",
          },
          executed: false,
          requires_human_approval: true,
          synthetic_only: true,
          is_clinically_validated: false,
        }),
        { status: 200 }
      )
    );

    renderPanel();
    await user.click(screen.getByRole("button", { name: /generate proposal/i }));

    await waitFor(() => {
      expect(screen.getByText("opt-stage5test")).toBeInTheDocument();
    });
    expect(screen.getByText("ER-102")).toBeInTheDocument();
    expect(screen.getByText("PLAN-OPT-STAGE5TEST")).toBeInTheDocument();
    expect(screen.getByText(/DEMO POLICY ONLY/i)).toBeInTheDocument();
  });

  it("handles missing policy rejection cleanly without masking errors", async () => {
    const user = userEvent.setup();
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(
        JSON.stringify({
          detail: "MISSING_POLICY: No caller-approved OptimizationPolicyConfig was supplied.",
        }),
        { status: 422 }
      )
    );

    renderPanel();
    const optInCheckbox = screen.getByRole("checkbox");
    await user.click(optInCheckbox); // uncheck demo opt-in
    await user.click(screen.getByRole("button", { name: /generate proposal/i }));

    await waitFor(() => {
      expect(screen.getByText(/Optimization Blocked/i)).toBeInTheDocument();
    });
    expect(screen.getByText(/MISSING_POLICY/i)).toBeInTheDocument();
  });
});

