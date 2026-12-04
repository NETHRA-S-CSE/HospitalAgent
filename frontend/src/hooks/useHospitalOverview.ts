import { useQuery } from "@tanstack/react-query";
import { fetchHealth, fetchOverview } from "@/services/api";

/** Fetch FastAPI health and operational overview KPIs via TanStack Query. */
export function useHospitalOverview() {
  const healthQuery = useQuery({
    queryKey: ["health"],
    queryFn: fetchHealth,
  });

  const overviewQuery = useQuery({
    queryKey: ["overview"],
    queryFn: fetchOverview,
  });

  const refetchAll = async () => {
    await Promise.all([healthQuery.refetch(), overviewQuery.refetch()]);
  };

  return {
    healthQuery,
    overviewQuery,
    isLoading: healthQuery.isLoading || overviewQuery.isLoading,
    isFetching: healthQuery.isFetching || overviewQuery.isFetching,
    error: overviewQuery.error ?? healthQuery.error,
    refetchAll,
  };
}
