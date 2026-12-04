import { useQuery } from "@tanstack/react-query";
import { fetchBeds, fetchEquipment, fetchInventory, fetchStaff } from "@/services/api";

/** TanStack Query hook for read-only bed records. */
export function useBeds() {
  return useQuery({
    queryKey: ["beds"],
    queryFn: () => fetchBeds(),
  });
}

/** TanStack Query hook for read-only staff records. */
export function useStaff() {
  return useQuery({
    queryKey: ["staff"],
    queryFn: () => fetchStaff(),
  });
}

/** TanStack Query hook for read-only medical inventory records. */
export function useInventory() {
  return useQuery({
    queryKey: ["inventory"],
    queryFn: () => fetchInventory(),
  });
}

/** TanStack Query hook for read-only equipment records. */
export function useEquipment() {
  return useQuery({
    queryKey: ["equipment"],
    queryFn: () => fetchEquipment(),
  });
}
