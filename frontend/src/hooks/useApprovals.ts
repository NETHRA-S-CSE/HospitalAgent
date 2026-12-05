import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { fetchApprovals, fetchAuditLogs, submitApprovalDecision } from "@/services/api";
import type { ApprovalDecisionPayload } from "@/types/hospital";

export function useApprovals() {
  return useQuery({
    queryKey: ["approvals"],
    queryFn: () => fetchApprovals(),
  });
}

export function useAuditLogs() {
  return useQuery({
    queryKey: ["audit-logs"],
    queryFn: () => fetchAuditLogs(),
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

