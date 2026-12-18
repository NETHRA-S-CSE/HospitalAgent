import { useMemo, useState } from "react";
import { useForm } from "react-hook-form";
import {
  BedDouble,
  CheckCircle2,
  ClipboardCheck,
  Clock,
  FileCheck2,
  RefreshCw,
  ShieldAlert,
  Users,
  XCircle,
} from "lucide-react";
import { Link } from "react-router-dom";
import { toast } from "sonner";
import { DataTable, type TableColumn } from "@/components/common/DataTable";
import { EmptyState } from "@/components/common/EmptyState";
import { ErrorState } from "@/components/common/ErrorState";
import { KpiCard } from "@/components/common/KpiCard";
import { LoadingState } from "@/components/common/LoadingState";
import { NoticeBanner } from "@/components/common/NoticeBanner";
import { PageHeader } from "@/components/common/PageHeader";
import { ResourceFilterBar } from "@/components/common/ResourceFilterBar";
import { StatusBadge, type OperationalStatus } from "@/components/common/StatusBadge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import {
  useAdminUsers,
  useApprovalDecision,
  useApprovals,
  useAuditLogs,
  useUpdateAdminUserRole,
} from "@/hooks/useApprovals";
import { formatLabel } from "@/lib/resourceUtils";
import { useAuthStore } from "@/store/authStore";
import type { UserRoleAssignmentRecord, UserRoleName } from "@/types/auth";
import type {
  ApprovalActionRecord,
  ApprovalDecisionPayload,
  AuditLogRecord,
} from "@/types/hospital";

const APPROVAL_STATUS_OPTIONS = [
  { value: "pending", label: "Pending Review" },
  { value: "approved", label: "Approved" },
  { value: "rejected", label: "Rejected" },
];

function mapApprovalBadge(status: string): OperationalStatus {
  switch (status.toLowerCase()) {
    case "approved":
      return "healthy";
    case "pending":
      return "warning";
    case "rejected":
      return "critical";
    default:
      return "coming_soon";
  }
}

export function ApprovalCenterPage() {
  const profile = useAuthStore((state) => state.profile);
  const canDecide = profile?.capabilities.can_decide_approvals ?? false;
  const canViewAuditLogs = profile?.capabilities.can_view_audit_logs ?? false;
  const canManageRoles = profile?.capabilities.can_manage_roles ?? false;

  const approvalsQuery = useApprovals(true);
  const auditLogsQuery = useAuditLogs(canViewAuditLogs);
  const adminUsersQuery = useAdminUsers(canManageRoles);
  const decisionMutation = useApprovalDecision();
  const roleMutation = useUpdateAdminUserRole();

  const [search, setSearch] = useState("");
  const [statusFilter, setStatusFilter] = useState("ALL");
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [decisionError, setDecisionError] = useState<string | null>(null);

  const approvals = approvalsQuery.data ?? [];
  const auditLogs = auditLogsQuery.data ?? [];
  const adminUsers = adminUsersQuery.data ?? [];

  const {
    register,
    handleSubmit,
    reset,
    formState: { errors },
  } = useForm<ApprovalDecisionPayload>({
    defaultValues: {
      decision: "approve",
      review_note: "",
    },
  });

  const metrics = useMemo(() => {
    const pending = approvals.filter((item) => item.status === "pending").length;
    const approved = approvals.filter((item) => item.status === "approved").length;
    const rejected = approvals.filter((item) => item.status === "rejected").length;
    return { pending, approved, rejected, auditCount: auditLogs.length };
  }, [approvals, auditLogs]);

  const filteredApprovals = useMemo(() => {
    const query = search.trim().toLowerCase();
    return approvals.filter((item) => {
      const matchesSearch =
        !query ||
        item.plan_reference.toLowerCase().includes(query) ||
        item.summary.toLowerCase().includes(query) ||
        item.requested_by_agent.toLowerCase().includes(query);
      const matchesStatus = statusFilter === "ALL" || item.status === statusFilter;
      return matchesSearch && matchesStatus;
    });
  }, [approvals, search, statusFilter]);

  const activeApproval: ApprovalActionRecord | null = useMemo(() => {
    if (filteredApprovals.length === 0) return null;
    if (selectedId !== null) {
      const match = filteredApprovals.find((item) => item.id === selectedId);
      if (match) return match;
    }
    return filteredApprovals[0];
  }, [filteredApprovals, selectedId]);

  const handleRefresh = async () => {
    const tasks: Array<Promise<unknown>> = [approvalsQuery.refetch()];
    if (canViewAuditLogs) tasks.push(auditLogsQuery.refetch());
    if (canManageRoles) tasks.push(adminUsersQuery.refetch());
    await Promise.all(tasks);
  };

  const onSubmitDecision = async (values: ApprovalDecisionPayload) => {
    if (!activeApproval) return;
    setDecisionError(null);
    try {
      const result = await decisionMutation.mutateAsync({
        approvalId: activeApproval.id,
        payload: {
          decision: values.decision,
          review_note: values.review_note,
        },
      });
      reset({
        decision: "approve",
        review_note: "",
      });
      toast.success(
        result.executed
          ? `Approved and executed ${result.approval.plan_reference}`
          : `Recorded decision for ${result.approval.plan_reference}`,
        {
          description: `Audit entry #${result.audit_log.id} (${result.audit_log.action_type}) persisted.`,
        }
      );
    } catch (err) {
      const message = err instanceof Error ? err.message : "Failed to submit decision";
      setDecisionError(message);
      toast.error("Approval decision blocked", { description: message });
    }
  };

  const handleRoleChange = async (userRecord: UserRoleAssignmentRecord, nextRole: UserRoleName) => {
    try {
      await roleMutation.mutateAsync({
        supabaseUserId: userRecord.supabase_user_id,
        payload: {
          role: nextRole,
          is_active: userRecord.is_active,
          reason: `Role updated to ${nextRole} via Approval Center`,
        },
      });
      toast.success(`Updated role for ${userRecord.email || userRecord.supabase_user_id}`, {
        description: `New server role: ${formatLabel(nextRole)}`,
      });
    } catch (err) {
      const message = err instanceof Error ? err.message : "Failed to update role";
      toast.error("Role update rejected", { description: message });
    }
  };

  const approvalColumns: Array<TableColumn<ApprovalActionRecord>> = [
    {
      key: "plan_reference",
      header: "Plan Ref",
      render: (item) => (
        <div className="space-y-0.5">
          <span className="block font-mono text-xs font-semibold text-slate-900">
            {item.plan_reference}
          </span>
          <span className="block text-[11px] text-slate-500">
            {formatLabel(item.action_type)}
          </span>
        </div>
      ),
    },
    {
      key: "requested_by_agent",
      header: "Agent",
      render: (item) => (
        <span className="font-medium text-slate-800">{formatLabel(item.requested_by_agent)}</span>
      ),
    },
    {
      key: "summary",
      header: "Proposed Action",
      className: "min-w-[16rem] max-w-md whitespace-normal leading-relaxed",
      render: (item) => <span className="text-slate-700">{item.summary}</span>,
    },
    {
      key: "status",
      header: "Status",
      render: (item) => (
        <StatusBadge status={mapApprovalBadge(item.status)} label={formatLabel(item.status)} />
      ),
    },
    {
      key: "select",
      header: "Review",
      className: "text-right",
      headerClassName: "text-right",
      render: (item) => {
        const isSelected = activeApproval?.id === item.id;
        return (
          <Button
            size="sm"
            variant={isSelected ? "default" : "outline"}
            onClick={() => {
              setSelectedId(item.id);
              setDecisionError(null);
            }}
          >
            {isSelected ? "Selected" : "Review"}
          </Button>
        );
      },
    },
  ];

  const auditColumns: Array<TableColumn<AuditLogRecord>> = [
    {
      key: "actor",
      header: "Actor",
      render: (log) => <span className="font-medium text-slate-900">{log.actor}</span>,
    },
    {
      key: "action_type",
      header: "Action",
      render: (log) => (
        <StatusBadge
          status={
            log.action_type.includes("approved")
              ? "healthy"
              : log.action_type.includes("failed") || log.action_type.includes("rejected")
                ? "critical"
                : "prototype"
          }
          label={formatLabel(log.action_type)}
        />
      ),
    },
    {
      key: "entity",
      header: "Entity",
      render: (log) => (
        <span className="font-mono text-xs text-slate-700">
          {log.entity_type}:{log.entity_id}
        </span>
      ),
    },
    {
      key: "details",
      header: "Audit Details",
      className: "min-w-[15rem] max-w-md whitespace-normal",
      render: (log) => {
        const entries = Object.entries(log.details ?? {});
        if (entries.length === 0) {
          return <span className="text-xs text-slate-400">No extra details</span>;
        }
        return (
          <div className="flex flex-wrap gap-1.5">
            {entries.map(([key, value]) => (
              <span
                key={key}
                className="inline-flex items-center rounded-md border border-slate-200 bg-slate-50 px-2 py-0.5 font-mono text-[11px] break-all text-slate-700"
              >
                <span className="font-semibold text-slate-900">{key}:</span>&nbsp;
                {String(value)}
              </span>
            ))}
          </div>
        );
      },
    },
    {
      key: "created_at",
      header: "Recorded At",
      render: (log) => (
        <span className="text-xs tabular-nums text-slate-500">
          {new Date(log.created_at).toLocaleString()}
        </span>
      ),
    },
  ];

  const userColumns: Array<TableColumn<UserRoleAssignmentRecord>> = [
    {
      key: "user",
      header: "Account",
      render: (user) => (
        <div className="space-y-0.5">
          <span className="block font-medium text-slate-900">
            {user.full_name || user.email || user.supabase_user_id}
          </span>
          {user.email && <span className="block text-xs text-slate-500">{user.email}</span>}
        </div>
      ),
    },
    {
      key: "role",
      header: "Assigned RBAC Role",
      render: (user) => (
        <select
          aria-label={`Role for ${user.email || user.supabase_user_id}`}
          value={user.role}
          disabled={user.supabase_user_id === profile?.user_id || roleMutation.isPending}
          onChange={(event) => void handleRoleChange(user, event.target.value as UserRoleName)}
          className="h-9 rounded-lg border border-slate-200 bg-white px-2.5 text-xs font-medium text-slate-800 disabled:opacity-60"
        >
          <option value="viewer">Viewer (Read-Only)</option>
          <option value="coordinator">Coordinator (View + Request Beds)</option>
          <option value="operations_manager">Operations Manager (Approve / Reject)</option>
          <option value="admin">Admin (Full Governance)</option>
        </select>
      ),
    },
    {
      key: "status",
      header: "Account Status",
      render: (user) => (
        <StatusBadge
          status={user.is_active ? "healthy" : "critical"}
          label={user.is_active ? "Active" : "Suspended"}
        />
      ),
    },
  ];

  const isLoading =
    approvalsQuery.isLoading ||
    (canViewAuditLogs && auditLogsQuery.isLoading) ||
    (canManageRoles && adminUsersQuery.isLoading);
  const error =
    approvalsQuery.error ??
    (canViewAuditLogs ? auditLogsQuery.error : null) ??
    (canManageRoles ? adminUsersQuery.error : null);

  return (
    <div className="space-y-6">
      <NoticeBanner
        lead={
          canDecide
            ? "Authenticated Approval & Audit Workflow:"
            : "Coordinator Bed Request Queue:"
        }
      >
        {canDecide
          ? "Verified Operations Managers and Admins can approve or reject proposals. Every decision revalidates live operational availability before execution and logs the verified actor."
          : "Showing your submitted bed booking requests. Requests stay pending until an authorized Operations Manager or Admin reviews and approves them."}
      </NoticeBanner>

      <PageHeader
        title={canDecide ? "Approval Center" : "My Bed Requests & Approvals"}
        description={
          canDecide
            ? "Human-in-the-loop review queue, live constraint revalidation, and immutable audit trail."
            : "Track pending, approved, and rejected bed requests submitted under your authenticated account."
        }
        icon={ClipboardCheck}
        badges={
          <>
            <StatusBadge
              status="prototype"
              label={`Role: ${profile ? formatLabel(profile.role) : "Guest"}`}
            />
            <StatusBadge
              status={canDecide ? "warning" : "coming_soon"}
              label={canDecide ? "Approval Authority Enabled" : "Read-Only Request Tracking"}
            />
          </>
        }
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <Link
              to="/beds"
              className="inline-flex h-9 items-center gap-2 rounded-xl border border-slate-200 bg-white px-3.5 text-sm font-medium text-slate-700 shadow-2xs hover:border-slate-300 hover:bg-slate-50"
            >
              <BedDouble className="h-4 w-4" aria-hidden="true" />
              Request Bed
            </Link>
            <Button
              variant="outline"
              onClick={() => void handleRefresh()}
              disabled={approvalsQuery.isFetching || auditLogsQuery.isFetching}
            >
              <RefreshCw
                className={`h-4 w-4 ${
                  approvalsQuery.isFetching || auditLogsQuery.isFetching ? "animate-spin" : ""
                }`}
                aria-hidden="true"
              />
              Refresh
            </Button>
          </div>
        }
      />

      {isLoading && <LoadingState label="Loading approval queue" count={4} />}

      {!isLoading && error && (
        <ErrorState
          message={error.message}
          hint="Verify the backend API server is running and reachable."
          onRetry={() => void handleRefresh()}
        />
      )}

      {!isLoading && !error && (
        <>
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <KpiCard
              title="Pending Review"
              value={metrics.pending}
              subtitle="Awaiting authorized human decision"
              icon={Clock}
              tone={metrics.pending > 0 ? "amber" : "green"}
            />
            <KpiCard
              title="Approved Proposals"
              value={metrics.approved}
              subtitle="Revalidated & persisted"
              icon={CheckCircle2}
              tone="green"
            />
            <KpiCard
              title="Rejected Proposals"
              value={metrics.rejected}
              subtitle="Declined without mutation"
              icon={XCircle}
              tone="red"
            />
            {canViewAuditLogs && (
              <KpiCard
                title="Audit Log Entries"
                value={metrics.auditCount}
                subtitle="Immutable audit trail"
                icon={FileCheck2}
                tone="blue"
              />
            )}
          </div>

          <ResourceFilterBar
            searchLabel="Search Plan Reference, Agent, or Summary"
            searchValue={search}
            onSearchChange={setSearch}
            searchPlaceholder="e.g. PLAN-SYNTH-001 or bed_agent"
            filters={[
              {
                id: "status",
                label: "Approval Status",
                value: statusFilter,
                onChange: setStatusFilter,
                options: APPROVAL_STATUS_OPTIONS,
                allLabel: "All Statuses",
              },
            ]}
            totalCount={approvals.length}
            filteredCount={filteredApprovals.length}
            onReset={() => {
              setSearch("");
              setStatusFilter("ALL");
            }}
          />

          <DataTable
            ariaLabel="Approval proposals table"
            rows={filteredApprovals}
            columns={approvalColumns}
            getRowKey={(item) => item.id}
            emptyTitle="No approval proposals found"
            emptyDescription="No proposals match your filter, or no proposals have been seeded yet."
          />

          <Card data-testid="approval-review-panel">
            <CardHeader>
              <CardTitle className="text-base font-semibold text-slate-900">
                Proposal Review & Revalidation Panel
              </CardTitle>
            </CardHeader>
            <CardContent>
              {!activeApproval ? (
                <EmptyState
                  title="Select a proposal to review"
                  description="Choose any row in the approvals table above to inspect its payload and record a human decision."
                />
              ) : (
                <div className="space-y-5">
                  <div className="grid gap-4 rounded-xl border border-slate-200 bg-slate-50/80 p-4 lg:grid-cols-2">
                    <div className="min-w-0 space-y-1.5 text-sm">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-mono text-xs font-bold text-slate-900">
                          {activeApproval.plan_reference}
                        </span>
                        <StatusBadge
                          status={mapApprovalBadge(activeApproval.status)}
                          label={formatLabel(activeApproval.status)}
                        />
                      </div>
                      <p className="font-semibold text-slate-900">{activeApproval.summary}</p>
                      {activeApproval.reasoning && (
                        <p className="text-xs leading-relaxed text-slate-600">
                          {activeApproval.reasoning}
                        </p>
                      )}
                    </div>

                    <div className="min-w-0 space-y-2 text-xs">
                      <p className="font-semibold text-slate-700 uppercase">Proposed Payload</p>
                      {Array.isArray(activeApproval.proposed_payload?.assignments) ? (
                        <div className="space-y-2.5 rounded-lg border border-slate-200 bg-white p-3">
                          <div className="flex flex-wrap items-center gap-1.5">
                            {typeof activeApproval.proposed_payload.policy_source === "string" && (
                              <StatusBadge
                                status={
                                  activeApproval.proposed_payload.policy_source ===
                                  "caller_approved_policy"
                                    ? "healthy"
                                    : "prototype"
                                }
                                label={`Policy: ${activeApproval.proposed_payload.policy_source}`}
                              />
                            )}
                            {typeof activeApproval.proposed_payload.fulfillment_status ===
                              "string" && (
                              <StatusBadge
                                status={
                                  activeApproval.proposed_payload.fulfillment_status === "fulfilled"
                                    ? "healthy"
                                    : "warning"
                                }
                                label={formatLabel(
                                  activeApproval.proposed_payload.fulfillment_status
                                )}
                              />
                            )}
                            <StatusBadge
                              status="warning"
                              label={
                                activeApproval.status === "approved"
                                  ? "Executed via Revalidation"
                                  : "Not Executed (Awaiting Approval)"
                              }
                            />
                          </div>

                          {typeof activeApproval.proposed_payload.snapshot_timestamp === "string" && (
                            <p className="text-[11px] text-slate-500">
                              Snapshot UTC:{" "}
                              <span className="font-mono text-slate-700">
                                {activeApproval.proposed_payload.snapshot_timestamp}
                              </span>
                            </p>
                          )}

                          <div className="space-y-1.5">
                            <p className="font-semibold text-slate-700">
                              Proposed Assignments (
                              {activeApproval.proposed_payload.assignments.length})
                            </p>
                            <ul className="space-y-1.5">
                              {activeApproval.proposed_payload.assignments.map(
                                (rawAssignment, index) => {
                                  const assignment = rawAssignment as Record<string, unknown>;
                                  const category = String(
                                    assignment.resource_category ?? "resource"
                                  );
                                  const resourceId = String(assignment.resource_id ?? "—");
                                  const targetDept = String(
                                    assignment.target_department_code ?? "—"
                                  );
                                  const startTime =
                                    typeof assignment.start_time === "string"
                                      ? assignment.start_time
                                      : null;
                                  const endTime =
                                    typeof assignment.end_time === "string"
                                      ? assignment.end_time
                                      : null;
                                  return (
                                    <li
                                      key={String(assignment.assignment_id ?? index)}
                                      className="rounded-md border border-slate-200 bg-slate-50 px-2.5 py-2"
                                    >
                                      <div className="flex flex-wrap items-center justify-between gap-2">
                                        <span className="font-semibold text-slate-900">
                                          {formatLabel(category)} ·{" "}
                                          <span className="font-mono">{resourceId}</span>
                                        </span>
                                        <span className="rounded bg-blue-50 px-1.5 py-0.5 font-mono text-[11px] font-medium text-blue-800">
                                          → {targetDept}
                                        </span>
                                      </div>
                                      {(startTime || endTime) && (
                                        <p className="mt-1 font-mono text-[11px] text-slate-500">
                                          {startTime ?? "?"} → {endTime ?? "?"}
                                        </p>
                                      )}
                                    </li>
                                  );
                                }
                              )}
                            </ul>
                          </div>

                          {Array.isArray(activeApproval.proposed_payload.unallocated_requests) &&
                            activeApproval.proposed_payload.unallocated_requests.length > 0 && (
                              <div className="rounded-md border border-amber-200 bg-amber-50/70 p-2 text-[11px] text-amber-950">
                                <p className="font-semibold">
                                  Unallocated Requests (
                                  {activeApproval.proposed_payload.unallocated_requests.length})
                                </p>
                                <ul className="mt-1 list-disc pl-4">
                                  {activeApproval.proposed_payload.unallocated_requests.map(
                                    (rawUnalloc, idx) => {
                                      const unalloc = rawUnalloc as Record<string, unknown>;
                                      return (
                                        <li key={String(unalloc.request_id ?? idx)}>
                                          {String(unalloc.request_id ?? "request")}:{" "}
                                          {String(unalloc.explanation ?? "Unallocated")}
                                        </li>
                                      );
                                    }
                                  )}
                                </ul>
                              </div>
                            )}

                          <details className="text-[11px] text-slate-500">
                            <summary className="cursor-pointer font-medium hover:text-slate-800">
                              Raw JSON Payload
                            </summary>
                            <pre className="mt-1.5 overflow-x-auto rounded-lg border border-slate-200 bg-slate-50 p-2 font-mono text-slate-800">
                              {JSON.stringify(activeApproval.proposed_payload, null, 2)}
                            </pre>
                          </details>
                        </div>
                      ) : (
                        <pre className="overflow-x-auto rounded-lg border border-slate-200 bg-white p-2.5 font-mono text-slate-800">
                          {JSON.stringify(activeApproval.proposed_payload, null, 2)}
                        </pre>
                      )}
                    </div>
                  </div>

                  {decisionError && (
                    <div
                      role="alert"
                      className="rounded-xl border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-xs text-rose-900"
                    >
                      <p className="font-semibold">Revalidation or Approval Conflict</p>
                      <p className="mt-0.5">{decisionError}</p>
                    </div>
                  )}

                  {activeApproval.status === "pending" && canDecide ? (
                    <form onSubmit={handleSubmit(onSubmitDecision)} className="space-y-4">
                      <div className="grid gap-4 sm:grid-cols-2">
                        <div className="space-y-1.5 text-xs font-medium text-slate-600">
                          <span>Verified Reviewer (Server-Attributed)</span>
                          <div className="flex h-10 items-center justify-between rounded-xl border border-slate-200 bg-slate-50 px-3 text-sm text-slate-800">
                            <span className="truncate font-medium">
                              {profile?.full_name || profile?.email || "Authenticated User"}
                            </span>
                            <span className="ml-2 shrink-0 text-xs text-slate-500">
                              {profile ? formatLabel(profile.role) : ""}
                            </span>
                          </div>
                        </div>

                        <label className="space-y-1.5 text-xs font-medium text-slate-600">
                          <span>Decision</span>
                          <select
                            aria-label="Decision"
                            {...register("decision")}
                            className="h-10 w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-sm text-slate-900 transition focus:border-blue-600 focus:ring-2 focus:ring-blue-600/15 focus:outline-none"
                          >
                            <option value="approve">Approve & Revalidate</option>
                            <option value="reject">Reject Proposal</option>
                          </select>
                        </label>
                      </div>

                      <div className="flex flex-col gap-3 sm:flex-row sm:items-end">
                        <label className="flex-1 space-y-1.5 text-xs font-medium text-slate-600">
                          <span>Review Note (Required for Audit Log)</span>
                          <input
                            type="text"
                            placeholder="Document clinical/operational reason for approval or rejection"
                            {...register("review_note", {
                              required: "Review note is required",
                              minLength: { value: 3, message: "Minimum 3 characters" },
                            })}
                            className="h-10 w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-sm text-slate-900 transition focus:border-blue-600 focus:ring-2 focus:ring-blue-600/15 focus:outline-none"
                          />
                          {errors.review_note && (
                            <span className="block text-xs text-rose-600">
                              {errors.review_note.message}
                            </span>
                          )}
                        </label>

                        <Button
                          type="submit"
                          disabled={decisionMutation.isPending}
                          className="h-10 w-full shrink-0 sm:w-auto"
                        >
                          <ShieldAlert className="h-4 w-4" aria-hidden="true" />
                          {decisionMutation.isPending ? "Submitting…" : "Submit Decision"}
                        </Button>
                      </div>
                    </form>
                  ) : activeApproval.status === "pending" ? (
                    <div className="rounded-xl border border-amber-200 bg-amber-50/70 p-3 text-xs text-amber-950">
                      Awaiting review by an authorized <strong>Operations Manager</strong> or{" "}
                      <strong>Admin</strong>. Your current role (
                      <strong>{profile ? formatLabel(profile.role) : "Coordinator"}</strong>) cannot
                      approve or reject proposals.
                    </div>
                  ) : (
                    <div className="rounded-xl border border-slate-200 bg-slate-50 p-3 text-xs text-slate-700">
                      Reviewed by <strong>{activeApproval.reviewed_by ?? "Unknown"}</strong>:{" "}
                      {activeApproval.review_note ?? "No note recorded."}
                    </div>
                  )}
                </div>
              )}
            </CardContent>
          </Card>

          {canViewAuditLogs && (
            <section aria-label="Audit Log History" className="space-y-3">
              <h2 className="text-base font-semibold text-slate-900">
                Immutable Audit Log Trail
              </h2>
              <DataTable
                ariaLabel="Audit logs table"
                rows={auditLogs}
                columns={auditColumns}
                getRowKey={(log) => log.id}
                emptyTitle="No audit log entries yet"
                emptyDescription="Approval, rejection, and booking request events will appear here automatically."
              />
            </section>
          )}

          {canManageRoles && (
            <section aria-label="Access Control & User Roles" className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 className="flex items-center gap-2 text-base font-semibold text-slate-900">
                  <Users className="h-4 w-4 text-blue-800" aria-hidden="true" />
                  User Access &amp; RBAC Role Management (Admin)
                </h2>
                <span className="text-xs text-slate-500">
                  Changes take effect server-side immediately and are recorded in the audit log.
                </span>
              </div>
              <DataTable
                ariaLabel="User role assignments table"
                rows={adminUsers}
                columns={userColumns}
                getRowKey={(user) => user.supabase_user_id}
                emptyTitle="No registered user profiles yet"
                emptyDescription="Users appear here after their first verified Supabase Auth API request."
              />
            </section>
          )}
        </>
      )}
    </div>
  );
}

