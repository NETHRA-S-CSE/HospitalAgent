import { useQuery } from "@tanstack/react-query";
import { fetchMockAgentActivity } from "@/services/mockAgentActivity";

/** TanStack Query hook wrapping isolated mock agent activity fixtures. */
export function useAgentActivity() {
  return useQuery({
    queryKey: ["agent-activity-mock"],
    queryFn: fetchMockAgentActivity,
  });
}
