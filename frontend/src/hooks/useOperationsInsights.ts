import { useQuery } from "@tanstack/react-query";
import { fetchMockOperationsInsights } from "@/services/mockOperationsInsights";

/** TanStack Query hook wrapping isolated mock Emergency/Simulation/Analytics fixtures. */
export function useOperationsInsights() {
  return useQuery({
    queryKey: ["operations-insights-mock"],
    queryFn: fetchMockOperationsInsights,
  });
}

