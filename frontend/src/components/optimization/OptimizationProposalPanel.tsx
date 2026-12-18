import { useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { AlertTriangle, CheckCircle2, Cpu, ShieldAlert } from "lucide-react";
import { Link } from "react-router-dom";
import { toast } from "sonner";
import { StatusBadge } from "@/components/common/StatusBadge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { runOptimization } from "@/services/api";
import { useAuthStore } from "@/store/authStore";
import type {
  OptimizationDomain,
  OptimizationRunRequestPayload,
  OptimizationRunResponse,
} from "@/types/optimization";

const DEPARTMENTS = ["ER", "MED", "ICU", "SURG", "PED"] as const;

export function OptimizationProposalPanel() {
  const queryClient = useQueryClient();
  const profile = useAuthStore((state) => state.profile);
  const canSubmit = profile?.capabilities.can_submit_bed_requests ?? false;

  const [domain, setDomain] = useState<OptimizationDomain>("bed");
  const [department, setDepartment] = useState<string>("ER");
  const [fulfillmentMode, setFulfillmentMode] = useState<"strict" | "partial">("strict");
  const [allowDemoPolicy, setAllowDemoPolicy] = useState<boolean>(true);
  const [lastResult, setLastResult] = useState<OptimizationRunResponse | null>(null);
  const [lastError, setLastError] = useState<string | null>(null);

  const mutation = useMutation({
    mutationFn: (payload: OptimizationRunRequestPayload) => runOptimization(payload),
    onSuccess: async (res) => {
      setLastResult(res);
      setLastError(null);
      if (res.approval_action) {
        toast.success(`Staged proposal ${res.approval_action.plan_reference}`, {
          description: "Pending Operations Manager / Admin approval in Approval Center.",
        });
        await queryClient.invalidateQueries({ queryKey: ["approvals"] });
      }
    },
    onError: (err) => {
      const msg = err instanceof Error ? err.message : "Optimization run failed.";
      setLastError(msg);
      toast.error("Optimization request failed", { description: msg });
    },
  });

  const handleRun = () => {
    const start = new Date();
    const end = new Date(start.getTime() + 4 * 3600 * 1000);
    const reqSuffix = Math.random().toString(36).slice(2, 8).toUpperCase();

    const payload: OptimizationRunRequestPayload = {
      operation_type: domain,
      fulfillment_mode: fulfillmentMode,
      allow_synthetic_demo_policy: allowDemoPolicy,
      persist_approval_proposal: true,
    };

    if (domain === "bed") {
      payload.bed_requests = [
        {
          request_id: `REQ-BED-${reqSuffix}`,
          patient_id: `PAT-${reqSuffix}`,
          department_code: department,
          priority_level: department === "ER" || department === "ICU" ? "critical" : "standard",
          start_time: start.toISOString(),
          end_time: end.toISOString(),
        },
      ];
    } else if (domain === "staff") {
      payload.staff_shifts = [
        {
          shift_id: `SHF-${reqSuffix}`,
          department_code: department,
          role: "nurse",
          shift_category: "day",
          start_time: start.toISOString(),
          end_time: new Date(start.getTime() + 8 * 3600 * 1000).toISOString(),
          required_count: 1,
        },
      ];
    } else if (domain === "equipment") {
      payload.equipment_requests = [
        {
          request_id: `REQ-EQ-${reqSuffix}`,
          department_code: department,
          equipment_type: "ventilator",
          start_time: start.toISOString(),
          end_time: end.toISOString(),
          required_quantity: 1,
        },
      ];
    } else {
      payload.emergency_requests = [
        {
          request_id: `REQ-EMG-${reqSuffix}`,
          patient_id: `PAT-${reqSuffix}`,
          department_code: department,
          start_time: start.toISOString(),
          end_time: end.toISOString(),
          requires_bed: true,
          required_staff_roles: { support: 1 },
          required_equipment_types: { ventilator: 1 },
        },
      ];
    }

    mutation.mutate(payload);
  };

  return (
    <Card className="border-slate-200 bg-white" data-testid="optimization-proposal-panel">
      <CardHeader className="flex flex-col gap-3 border-b border-slate-100 pb-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <Cpu className="h-4 w-4 text-blue-600" aria-hidden="true" />
            <CardTitle className="text-base font-semibold text-slate-900">
              OR-Tools Constrained Optimization Proposal Runner
            </CardTitle>
            <StatusBadge status="warning" label="NON-EXECUTABLE · HUMAN APPROVAL REQUIRED" />
          </div>
          <p className="mt-1 text-xs text-slate-500">
            Runs CP-SAT optimization against live hospital capacity and stages valid proposals in{" "}
            <Link to="/approvals" className="font-medium text-blue-700 underline">
              Approval Center
            </Link>
            .
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            aria-label="Optimization domain"
            value={domain}
            onChange={(e) => setDomain(e.target.value as OptimizationDomain)}
            className="h-9 rounded-lg border border-slate-200 bg-white px-2.5 text-xs font-medium text-slate-700"
          >
            <option value="bed">Bed Allocation</option>
            <option value="staff">Staff Shift Coverage</option>
            <option value="equipment">Equipment Assignment</option>
            <option value="emergency">Emergency Bundle</option>
          </select>

          <select
            aria-label="Optimization department"
            value={department}
            onChange={(e) => setDepartment(e.target.value)}
            className="h-9 rounded-lg border border-slate-200 bg-white px-2.5 text-xs font-medium text-slate-700"
          >
            {DEPARTMENTS.map((d) => (
              <option key={d} value={d}>
                Dept: {d}
              </option>
            ))}
          </select>

          <select
            aria-label="Fulfillment mode"
            value={fulfillmentMode}
            onChange={(e) => setFulfillmentMode(e.target.value as "strict" | "partial")}
            className="h-9 rounded-lg border border-slate-200 bg-white px-2.5 text-xs font-medium text-slate-700"
          >
            <option value="strict">Strict Fulfillment</option>
            <option value="partial">Partial Permitted</option>
          </select>

          {canSubmit && (
            <Button size="sm" onClick={handleRun} disabled={mutation.isPending}>
              {mutation.isPending ? "Solving..." : "Generate Proposal"}
            </Button>
          )}
        </div>
      </CardHeader>

      <CardContent className="space-y-4 pt-4">
        <label className="flex items-center gap-2 text-xs text-slate-600">
          <input
            type="checkbox"
            checked={allowDemoPolicy}
            onChange={(e) => setAllowDemoPolicy(e.target.checked)}
          />
          <span>
            Opt-in to prototype benchmark policy (<code className="font-mono">synthetic_test_policy</code> — not clinically/HR approved)
          </span>
        </label>

        {!canSubmit && (
          <p className="text-xs text-slate-500">
            Viewer role is read-only; coordinator, operations_manager, or admin access is required to stage optimization proposals.
          </p>
        )}

        {lastError && (
          <div
            role="alert"
            className="flex items-start gap-2 rounded-lg border border-rose-200 bg-rose-50 p-3 text-xs text-rose-900"
          >
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" aria-hidden="true" />
            <div>
              <p className="font-semibold">Optimization Blocked</p>
              <p className="mt-0.5">{lastError}</p>
            </div>
          </div>
        )}

        {lastResult && (
          <div className="space-y-3 rounded-xl border border-slate-200 bg-slate-50 p-4 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-mono font-semibold text-slate-900">
                  {lastResult.optimization_result.optimization_id}
                </span>
                <StatusBadge
                  status={
                    lastResult.optimization_result.solver_status === "OPTIMAL" ||
                    lastResult.optimization_result.solver_status === "FEASIBLE"
                      ? "healthy"
                      : "critical"
                  }
                  label={`${lastResult.optimization_result.solver_status} · ${lastResult.optimization_result.fulfillment_status}`}
                />
                <StatusBadge
                  status="prototype"
                  label={lastResult.is_demo_only ? "DEMO POLICY ONLY" : "APPROVED POLICY"}
                />
              </div>
              <span className="text-slate-500">
                Executed: <strong>{String(lastResult.executed)}</strong> · Human Approval Required:{" "}
                <strong>{String(lastResult.requires_human_approval)}</strong>
              </span>
            </div>

            {lastResult.optimization_result.proposed_assignments.length > 0 ? (
              <div className="space-y-1.5">
                <p className="font-semibold text-slate-800">
                  Proposed Assignments ({lastResult.optimization_result.proposed_assignments.length})
                </p>
                <ul className="space-y-1">
                  {lastResult.optimization_result.proposed_assignments.map((prop) => (
                    <li
                      key={prop.assignment_id}
                      className="flex items-center justify-between rounded-lg border border-slate-200 bg-white px-3 py-2"
                    >
                      <span>
                        <strong className="uppercase">{prop.resource_category}</strong>:{" "}
                        <span className="font-mono font-semibold">{prop.resource_id}</span> →{" "}
                        {prop.target_department_code} (req{" "}
                        <span className="font-mono">{prop.request_id}</span>)
                      </span>
                      <span className="text-slate-500">
                        {prop.is_transfer ? "Cross-Dept Transfer" : "In-Dept"}
                      </span>
                    </li>
                  ))}
                </ul>
              </div>
            ) : (
              <div className="flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 p-2.5 text-amber-900">
                <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
                <div>
                  <p className="font-semibold">No Assignments Proposed</p>
                  <p>
                    {lastResult.optimization_result.unallocated_requests[0]?.explanation ??
                      "Constraints or current resource availability prevented allocation."}
                  </p>
                </div>
              </div>
            )}

            {lastResult.approval_action && (
              <div className="flex items-center justify-between rounded-lg border border-emerald-200 bg-emerald-50 px-3 py-2 text-emerald-900">
                <span className="flex items-center gap-1.5 font-medium">
                  <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                  Staged as pending proposal{" "}
                  <span className="font-mono font-semibold">
                    {lastResult.approval_action.plan_reference}
                  </span>
                </span>
                <Link to="/approvals" className="font-semibold underline">
                  Review in Approval Center →
                </Link>
              </div>
            )}
          </div>
        )}
      </CardContent>
    </Card>
  );
}

