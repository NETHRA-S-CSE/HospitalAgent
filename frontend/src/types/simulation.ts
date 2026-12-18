export interface SimulationScenarioInfo {
  scenario_id: string;
  scenario_name: string;
  description: string;
  default_duration_hours: number;
}

export interface SimulationRunPayload {
  scenario_name: string;
  duration_hours: number;
  allocation_strategy: "rule_based" | "optimized" | "forecast_assisted";
  compare_strategies: boolean;
  snapshot_source: "postgresql" | "synthetic_dataset";
  random_seed: number;
  arrival_rate_multiplier: number;
  allow_cross_dept_transfers: boolean;
  policy_source: "synthetic_test_policy" | "caller_approved_policy";
}

export interface SimulationDepartmentMetrics {
  department_code: string;
  bed_capacity: number;
  incoming_requests: number;
  admitted_patients: number;
  admission_fulfillment_rate: number;
  time_weighted_occupancy_pct: number;
}

export interface SimulationResultPayload {
  simulation_id: string;
  scenario_name: string;
  allocation_strategy: string;
  simulation_duration_hours: number;
  policy_source?: string;
  mode?: "single_strategy" | "strategy_comparison";
  execution_time_ms: number;
  metrics: {
    total_incoming_requests: number;
    admitted_patients: number;
    unfulfilled_requests: number;
    admission_fulfillment_rate: number;
    mean_admitted_waiting_time_mins: number | null;
    time_weighted_bed_utilization_pct: number;
    inventory_stockout_count: number;
    hard_constraint_violations: number;
  };
  department_metrics: Record<string, SimulationDepartmentMetrics>;
  comparison_summary?: Record<string, unknown>;
  rule_based_baseline?: SimulationResultPayload;
  assumptions?: string[];
  limitations?: string[];
  requires_human_approval: true;
  executable: false;
  synthetic_only: true;
  is_clinically_validated: false;
}

export interface SimulationJobResponse {
  job_id: string;
  scenario_name: string;
  allocation_strategy: string;
  snapshot_source: "postgresql" | "synthetic_dataset";
  status: "queued" | "running" | "completed" | "failed";
  requested_by: string | null;
  config: Record<string, unknown>;
  result: SimulationResultPayload | null;
  error_message: string | null;
  synthetic_only: true;
  is_clinically_validated: false;
  executable: false;
  created_at: string;
  completed_at: string | null;
}

export interface SimulationCatalogResponse {
  scenarios: SimulationScenarioInfo[];
  recent_jobs: SimulationJobResponse[];
  synthetic_only: true;
  is_clinically_validated: false;
}

