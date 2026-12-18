import { useQuery } from "@tanstack/react-query";
import {
  fetchAdmissionForecast,
  fetchBedForecast,
  fetchInventoryForecast,
  fetchStaffForecast,
} from "@/services/api";

export function useBedForecast(departmentCode: string, hours: number, enabled = true) {
  return useQuery({
    queryKey: ["forecast", "beds", departmentCode, hours],
    queryFn: () => fetchBedForecast({ department_code: departmentCode, hours }),
    enabled: Boolean(departmentCode) && enabled,
    retry: false,
  });
}

export function useAdmissionForecast(departmentCode: string, hours: number, enabled = true) {
  return useQuery({
    queryKey: ["forecast", "admissions", departmentCode, hours],
    queryFn: () => fetchAdmissionForecast({ department_code: departmentCode, hours }),
    enabled: Boolean(departmentCode) && enabled,
    retry: false,
  });
}

export function useStaffForecast(
  departmentCode: string,
  role: string,
  hours: number,
  enabled = true
) {
  return useQuery({
    queryKey: ["forecast", "staff", departmentCode, role, hours],
    queryFn: () => fetchStaffForecast({ department_code: departmentCode, role, hours }),
    enabled: Boolean(departmentCode) && Boolean(role) && enabled,
    retry: false,
  });
}

export function useInventoryForecast(sku: string, days: number, enabled = true) {
  return useQuery({
    queryKey: ["forecast", "inventory", sku, days],
    queryFn: () => fetchInventoryForecast({ sku, days }),
    enabled: Boolean(sku) && enabled,
    retry: false,
  });
}

