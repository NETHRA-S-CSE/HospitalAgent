import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  fetchAdminUsers,
  fetchApprovals,
  fetchAuditLogs,
  submitApprovalDecision,
  submitBedBookingRequest,
  updateAdminUserRole,
} from "@/services/api";
import type { UpdateUserRolePayload } from "@/types/auth";
import type { ApprovalDecisionPayload, BedBookingRequestPayload } from "@/types/hospital";

export function useApprovals(enabled = true) {
  return useQuery({
    queryKey: ["approvals"],
    queryFn: () => fetchApprovals(),
    enabled,
  });
}

export function useAuditLogs(enabled = true) {
  return useQuery({
    queryKey: ["audit-logs"],
    queryFn: () => fetchAuditLogs(),
    enabled,
  });
}

export function useAdminUsers(enabled = false) {
  return useQuery({
    queryKey: ["admin-users"],
    queryFn: () => fetchAdminUsers(),
    enabled,
  });
}

export function useSubmitBedBookingRequest() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (payload: BedBookingRequestPayload) => submitBedBookingRequest(payload),
    onSuccess: async () => {
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: ["approvals"] }),
        queryClient.invalidateQueries({ queryKey: ["overview"] }),
        queryClient.invalidateQueries({ queryKey: ["beds"] }),
      ]);
    },
  });
}

export function useApprovalDecision() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: ({
      approvalId,
      payload,
    }: {
      approvalId: number;
      payload: ApprovalDecisionPayload;
    }) => submitApprovalDecision(approvalId, payload),
    onSuccess: async () => {
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: ["approvals"] }),
        queryClient.invalidateQueries({ queryKey: ["audit-logs"] }),
        queryClient.invalidateQueries({ queryKey: ["overview"] }),
        queryClient.invalidateQueries({ queryKey: ["beds"] }),
      ]);
    },
  });
}

export function useUpdateAdminUserRole() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: ({
      supabaseUserId,
      payload,
    }: {
      supabaseUserId: string;
      payload: UpdateUserRolePayload;
    }) => updateAdminUserRole(supabaseUserId, payload),
    onSuccess: async () => {
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: ["admin-users"] }),
        queryClient.invalidateQueries({ queryKey: ["audit-logs"] }),
      ]);
    },
  });
}
