/** TypeScript interfaces for Stage 5 Member 2 OR-Tools optimization requests & proposals. */

import type { ApprovalActionRecord } from "@/types/hospital";

export type OptimizationDomain = "bed" | "staff" | "equipment" | "emergency" | "multi_resource";

export interface AllocationProposalRecord {
  assignment_id: string;
  resource_category: "bed" | "staff" | "equipment";
  request_id: string;
  resource_id: string;
  target_department_code: string;
  source_department_code: string;
  is_transfer: boolean;
  start_time: string;
  end_time: string;
  role?: string | null;
  equipment_type?: string | null;
  patient_id?: string | null;
}

export interface UnallocatedRequestRecord {
  request_id: string;
  resource_category: "bed" | "staff" | "equipment" | "emergency";
  requested_quantity: number;
  allocated_quantity: number;
  missing_resource_categories: string[];
  diagnostic_codes: string[];
  explanation: string;
}

export interface ConstraintViolationRecord {
  violation_code: string;
  severity: string;
  resource_category: string;
  resource_id?: string | null;
  message: string;
}

export interface OptimizationResultPayload {
  optimization_id: string;
  optimization_type: OptimizationDomain;
  solver_engine: string;
  solver_status: "OPTIMAL" | "FEASIBLE" | "INFEASIBLE" | "MODEL_INVALID" | "UNKNOWN";
  fulfillment_status: string;
  snapshot_id: string;
  snapshot_timestamp: string;
  proposed_assignments: AllocationProposalRecord[];
  unallocated_requests: UnallocatedRequestRecord[];
  constraint_violations: ConstraintViolationRecord[];
  diagnostics: string[];
  execution_time_ms: number;
  validation_passed: boolean;
  requires_human_approval: true;
  backend_revalidation_required: true;
  executable: false;
  synthetic_only: true;
  is_clinically_validated: false;
  policy_version?: string | null;
  policy_source: string;
}

export interface OptimizationRunRequestPayload {
  operation_type: OptimizationDomain;
  fulfillment_mode?: "strict" | "partial";
  allow_synthetic_demo_policy: boolean;
  persist_approval_proposal?: boolean;
  bed_requests?: Array<{
    request_id: string;
    patient_id: string;
    department_code: string;
    requires_critical?: boolean;
    priority_level?: "critical" | "urgent" | "standard" | "scheduled";
    start_time: string;
    end_time: string;
  }>;
  staff_shifts?: Array<{
    shift_id: string;
    department_code: string;
    role: "doctor" | "nurse" | "support";
    shift_category: "day" | "evening" | "night";
    start_time: string;
    end_time: string;
    required_count: number;
  }>;
  equipment_requests?: Array<{
    request_id: string;
    department_code: string;
    equipment_type: string;
    start_time: string;
    end_time: string;
    required_quantity: number;
  }>;
  emergency_requests?: Array<{
    request_id: string;
    patient_id: string;
    department_code: string;
    start_time: string;
    end_time: string;
    requires_bed?: boolean;
    requires_critical_bed?: boolean;
    required_staff_roles?: Record<string, number>;
    required_equipment_types?: Record<string, number>;
  }>;
}

export interface OptimizationRunResponse {
  optimization_result: OptimizationResultPayload;
  policy_source: "synthetic_test_policy" | "caller_approved_policy";
  is_demo_only: boolean;
  clinically_approved: boolean;
  validation_passed: boolean;
  validation_violations: ConstraintViolationRecord[];
  approval_action: ApprovalActionRecord | null;
  executed: false;
  requires_human_approval: true;
  synthetic_only: true;
  is_clinically_validated: false;
}

