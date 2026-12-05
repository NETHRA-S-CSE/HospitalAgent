/** Typed REST API client for the HospitalAgent FastAPI backend. */

import type {
  ApprovalActionRecord,
  ApprovalDecisionPayload,
  ApprovalDecisionResponse,
  AuditLogRecord,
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

async function fetchJson<T>(path: string): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    headers: { Accept: "application/json" },
  });
  if (!response.ok) {
    throw new Error(`API request failed (${response.status}) for ${path}`);
  }
  return (await response.json()) as T;
}

export function fetchHealth(): Promise<HealthResponse> {
  return fetchJson<HealthResponse>("/health");
}

export function fetchOverview(): Promise<HospitalOverview> {
  return fetchJson<HospitalOverview>("/api/v1/overview");
}

export function fetchBeds(filters?: {
  department_code?: string;
  status?: string;
  ward_type?: string;
  is_critical?: boolean;
}): Promise<BedRecord[]> {
  return fetchJson<BedRecord[]>(`/api/v1/beds${buildQuery(filters)}`);
}

export function fetchStaff(filters?: {
  department_code?: string;
  role?: string;
  availability_status?: string;
  shift?: string;
}): Promise<StaffRecord[]> {
  return fetchJson<StaffRecord[]>(`/api/v1/staff${buildQuery(filters)}`);
}

export function fetchInventory(filters?: {
  category?: string;
  low_stock_only?: boolean;
}): Promise<InventoryRecord[]> {
  return fetchJson<InventoryRecord[]>(`/api/v1/inventory${buildQuery(filters)}`);
}

export function fetchEquipment(filters?: {
  department_code?: string;
  status?: string;
}): Promise<EquipmentRecord[]> {
  return fetchJson<EquipmentRecord[]>(`/api/v1/equipment${buildQuery(filters)}`);
}

export function fetchApprovals(status?: string): Promise<ApprovalActionRecord[]> {
  return fetchJson<ApprovalActionRecord[]>(`/api/v1/approvals${buildQuery({ status })}`);
}

export function fetchAuditLogs(limit = 50): Promise<AuditLogRecord[]> {
  return fetchJson<AuditLogRecord[]>(`/api/v1/audit-logs?limit=${limit}`);
}

export async function submitApprovalDecision(
  approvalId: number,
  payload: ApprovalDecisionPayload
): Promise<ApprovalDecisionResponse> {
  const response = await fetch(`${API_BASE_URL}/api/v1/approvals/${approvalId}/decision`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "application/json",
    },
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    let detail = `Approval request failed (${response.status})`;
    try {
      const errBody = (await response.json()) as { detail?: string };
      if (errBody.detail) {
        detail = errBody.detail;
      }
    } catch {
      // Keep default message
    }
    throw new Error(detail);
  }
  return (await response.json()) as ApprovalDecisionResponse;
}
