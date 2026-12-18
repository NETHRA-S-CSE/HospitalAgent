import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { fetchLiveAgentActivity, runAgentAnalysis } from "@/services/api";
import { fetchMockAgentActivity } from "@/services/mockAgentActivity";
import type { LiveAgentAnalyzeRequest } from "@/types/agentActivity";

/** TanStack Query hook wrapping isolated mock agent activity fixtures. */
export function useAgentActivity() {
  return useQuery({
    queryKey: ["agent-activity-mock"],
    queryFn: fetchMockAgentActivity,
  });
}

/** Query live Member 1 readiness registry and persisted PostgreSQL agent_runs. */
export function useLiveAgentActivity(limit = 20, enabled = true) {
  return useQuery({
    queryKey: ["agents-live-activity", limit],
    queryFn: () => fetchLiveAgentActivity(limit),
    enabled,
    retry: false,
  });
}

/** Execute implemented Member 1 LangGraph agent nodes and refresh live runs + approvals. */
export function useRunAgentAnalysis() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (payload: LiveAgentAnalyzeRequest) => runAgentAnalysis(payload),
    onSuccess: async () => {
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: ["agents-live-activity"] }),
        queryClient.invalidateQueries({ queryKey: ["approvals"] }),
        queryClient.invalidateQueries({ queryKey: ["audit-logs"] }),
      ]);
    },
  });
}
