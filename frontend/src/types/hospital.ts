/** Shared TypeScript interfaces for HospitalAgent frontend (provisional contracts). */

export interface HealthResponse {
  status: string;
  application: string;
}

export interface HospitalOverview {
  total_departments: number;
  total_beds: number;
  available_beds: number;
  occupied_beds: number;
  reserved_beds: number;
  maintenance_beds: number;
  bed_occupancy_rate_pct: number;
  total_staff: number;
  available_staff: number;
  total_inventory_items: number;
  low_stock_inventory_count: number;
  total_equipment: number;
  available_equipment: number;
  maintenance_equipment: number;
  pending_approvals: number;
  contract_status: string;
}

export interface DepartmentSummary {
  id: number;
  code: string;
  name: string;
  floor: string | null;
}

export interface BedRecord {
  id: number;
  bed_number: string;
  department_id: number;
  ward_type: string;
  status: string;
  is_critical: boolean;
  updated_at: string;
  department: DepartmentSummary | null;
}

export interface StaffRecord {
  id: number;
  employee_code: string;
  full_name: string;
  role: string;
  department_id: number;
  shift: string;
  availability_status: string;
  workload_score: number;
  updated_at: string;
  department: DepartmentSummary | null;
}

export interface InventoryRecord {
  id: number;
  sku: string;
  name: string;
  category: string;
  quantity: number;
  reorder_threshold: number;
  unit: string;
  updated_at: string;
  is_low_stock: boolean;
}

export interface EquipmentRecord {
  id: number;
  asset_tag: string;
  name: string;
  department_id: number | null;
  status: string;
  utilization_pct: number;
  updated_at: string;
  department: DepartmentSummary | null;
}

export type OperationalTone = "blue" | "green" | "amber" | "red" | "slate";
