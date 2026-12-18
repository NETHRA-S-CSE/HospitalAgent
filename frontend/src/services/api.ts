/** Typed REST API client for the HospitalAgent FastAPI backend. */

import { getActiveAccessToken, useAuthStore } from "@/store/authStore";
import type {
  LiveAgentActivityResponse,
  LiveAgentAnalyzeRequest,
  LiveAgentAnalyzeResponse,
} from "@/types/agentActivity";
import type {
  AuthProfile,
  UpdateUserRolePayload,
  UserRoleAssignmentRecord,
} from "@/types/auth";
import type {
  OptimizationRunRequestPayload,
  OptimizationRunResponse,
} from "@/types/optimization";
import type {
  SimulationCatalogResponse,
  SimulationJobResponse,
  SimulationRunPayload,
} from "@/types/simulation";
import type {
  AdmissionForecastResponse,
  BedForecastResponse,
  InventoryForecastResponse,
  StaffForecastResponse,
} from "@/types/forecasts";
import type {
  ApprovalActionRecord,
  ApprovalDecisionPayload,
  ApprovalDecisionResponse,
  AuditLogRecord,
  BedBookingRequestPayload,
  BedRecord,
  EquipmentRecord,
  HealthResponse,
  HospitalOverview,
  InventoryRecord,
  StaffRecord,
} from "@/types/hospital";

export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL?.replace(/\/$/, "") || "http://127.0.0.1:8000";

function buildQuery(params?: Record<string, string | boolean | undefined>): string {
  if (!params) return "";
  const search = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined && value !== "") {
      search.set(key, String(value));
    }
  }
  const encoded = search.toString();
  return encoded ? `?${encoded}` : "";
}

function buildAuthHeaders(extra?: Record<string, string>): Record<string, string> {
  const headers: Record<string, string> = {
    Accept: "application/json",
    ...extra,
  };
  const token = getActiveAccessToken();
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }
  return headers;
}

async function parseErrorDetail(response: Response, fallback: string): Promise<string> {
  try {
    const errBody = (await response.json()) as { detail?: string };
    if (errBody.detail) {
      return errBody.detail;
    }
  } catch {
    // Keep default message
  }
  return fallback;
}

async function requestJson<T>(
  path: string,
  init: RequestInit = {},
  options: { skipAuthRedirect?: boolean } = {}
): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...init,
    headers: buildAuthHeaders(init.headers as Record<string, string> | undefined),
  });
  if (response.status === 401 && !options.skipAuthRedirect) {
    useAuthStore.getState().handleSessionExpired();
  }
  if (!response.ok) {
    const detail = await parseErrorDetail(
      response,
      `API request failed (${response.status}) for ${path}`
    );
    throw new Error(detail);
  }
  return (await response.json()) as T;
}

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/health", {}, { skipAuthRedirect: true });
}

export function fetchAuthProfile(): Promise<AuthProfile> {
  return requestJson<AuthProfile>("/api/v1/auth/me", {}, { skipAuthRedirect: true });
}

export function fetchAdminUsers(): Promise<UserRoleAssignmentRecord[]> {
  return requestJson<UserRoleAssignmentRecord[]>("/api/v1/admin/users");
}

export function updateAdminUserRole(
  supabaseUserId: string,
  payload: UpdateUserRolePayload
): Promise<UserRoleAssignmentRecord> {
  return requestJson<UserRoleAssignmentRecord>(
    `/api/v1/admin/users/${encodeURIComponent(supabaseUserId)}/role`,
    {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }
  );
}

export function fetchOverview(): Promise<HospitalOverview> {
  return requestJson<HospitalOverview>("/api/v1/overview");
}

export function fetchBeds(filters?: {
  department_code?: string;
  status?: string;
  ward_type?: string;
  is_critical?: boolean;
}): Promise<BedRecord[]> {
  return requestJson<BedRecord[]>(`/api/v1/beds${buildQuery(filters)}`);
}

export function fetchStaff(filters?: {
  department_code?: string;
  role?: string;
  availability_status?: string;
  shift?: string;
}): Promise<StaffRecord[]> {
  return requestJson<StaffRecord[]>(`/api/v1/staff${buildQuery(filters)}`);
}

export function fetchInventory(filters?: {
  category?: string;
  low_stock_only?: boolean;
}): Promise<InventoryRecord[]> {
  return requestJson<InventoryRecord[]>(`/api/v1/inventory${buildQuery(filters)}`);
}

export function fetchEquipment(filters?: {
  department_code?: string;
  status?: string;
}): Promise<EquipmentRecord[]> {
  return requestJson<EquipmentRecord[]>(`/api/v1/equipment${buildQuery(filters)}`);
}

export function fetchApprovals(status?: string): Promise<ApprovalActionRecord[]> {
  return requestJson<ApprovalActionRecord[]>(`/api/v1/approvals${buildQuery({ status })}`);
}

export function submitBedBookingRequest(
  payload: BedBookingRequestPayload
): Promise<ApprovalActionRecord> {
  return requestJson<ApprovalActionRecord>("/api/v1/approvals", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function fetchAuditLogs(limit = 50): Promise<AuditLogRecord[]> {
  return requestJson<AuditLogRecord[]>(`/api/v1/audit-logs?limit=${limit}`);
}

export function submitApprovalDecision(
  approvalId: number,
  payload: ApprovalDecisionPayload
): Promise<ApprovalDecisionResponse> {
  return requestJson<ApprovalDecisionResponse>(`/api/v1/approvals/${approvalId}/decision`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function fetchBedForecast(params: {
  department_code: string;
  hours: number;
}): Promise<BedForecastResponse> {
  return requestJson<BedForecastResponse>(
    `/api/v1/forecasts/beds${buildQuery({
      department_code: params.department_code,
      hours: String(params.hours),
    })}`
  );
}

export function fetchAdmissionForecast(params: {
  department_code: string;
  hours: number;
}): Promise<AdmissionForecastResponse> {
  return requestJson<AdmissionForecastResponse>(
    `/api/v1/forecasts/admissions${buildQuery({
      department_code: params.department_code,
      hours: String(params.hours),
    })}`
  );
}

export function fetchStaffForecast(params: {
  department_code: string;
  role: string;
  hours: number;
}): Promise<StaffForecastResponse> {
  return requestJson<StaffForecastResponse>(
    `/api/v1/forecasts/staff${buildQuery({
      department_code: params.department_code,
      role: params.role,
      hours: String(params.hours),
    })}`
  );
}

export function fetchInventoryForecast(params: {
  sku: string;
  days: number;
}): Promise<InventoryForecastResponse> {
  return requestJson<InventoryForecastResponse>(
    `/api/v1/forecasts/inventory${buildQuery({
      sku: params.sku,
      days: String(params.days),
    })}`
  );
}

export function runOptimization(
  payload: OptimizationRunRequestPayload
): Promise<OptimizationRunResponse> {
  return requestJson<OptimizationRunResponse>("/api/v1/optimization/run", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function fetchLiveAgentActivity(
  limit = 20
): Promise<LiveAgentActivityResponse> {
  return requestJson<LiveAgentActivityResponse>(
    `/api/v1/agents/activity${buildQuery({ limit: String(limit) })}`
  );
}

export function runAgentAnalysis(
  payload: LiveAgentAnalyzeRequest
): Promise<LiveAgentAnalyzeResponse> {
  return requestJson<LiveAgentAnalyzeResponse>("/api/v1/agents/analyze", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function fetchSimulationCatalog(
  limit = 15
): Promise<SimulationCatalogResponse> {
  return requestJson<SimulationCatalogResponse>(
    `/api/v1/simulations${buildQuery({ limit: String(limit) })}`
  );
}

export function runSimulationJob(
  payload: SimulationRunPayload
): Promise<SimulationJobResponse> {
  return requestJson<SimulationJobResponse>("/api/v1/simulations/run", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function fetchSimulationJob(
  jobId: string
): Promise<SimulationJobResponse> {
  return requestJson<SimulationJobResponse>(
    `/api/v1/simulations/${encodeURIComponent(jobId)}`
  );
}
