export type UserRoleName = "viewer" | "coordinator" | "operations_manager" | "admin";

export interface AuthCapabilities {
  can_view_operations: boolean;
  can_submit_bed_requests: boolean;
  can_view_all_approvals: boolean;
  can_decide_approvals: boolean;
  can_view_audit_logs: boolean;
  can_manage_roles: boolean;
}

export interface AuthProfile {
  user_id: string;
  email: string | null;
  full_name: string | null;
  role: UserRoleName;
  capabilities: AuthCapabilities;
}

export interface UserRoleAssignmentRecord {
  id: number;
  supabase_user_id: string;
  email: string | null;
  full_name: string | null;
  role: UserRoleName;
  is_active: boolean;
  created_at: string;
  updated_at: string;
}

export interface UpdateUserRolePayload {
  role: UserRoleName;
  is_active: boolean;
  reason: string;
}

