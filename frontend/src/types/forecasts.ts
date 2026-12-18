/** TypeScript interfaces for Stage 4 Member 2 ML Forecast API responses. */

export type BedHorizon = 1 | 6 | 12 | 24;
export type StaffHorizon = 8 | 16 | 24;
export type InventoryHorizon = 1 | 3 | 7;

export interface ForecastFreshness {
  row_count: number;
  latest_timestamp?: string | null;
  snapshot_captured_at?: string;
  freshness_limit_hours?: number;
  freshness_limit_days?: number;
  all_synthetic?: boolean;
  data_sources?: string[];
}

export interface BedForecastResponse {
  department: string;
  department_code: string;
  forecast_hours: number;
  horizon_label: string;
  issue_timestamp: string;
  target_timestamp: string;
  current_occupancy: number;
  total_capacity: number;
  available_beds: number;
  reserved_beds: number;
  maintenance_beds: number;
  predicted_occupied_beds: number;
  predicted_unmet_bed_demand: number;
  overflow_event_threshold: number;
  overflow_event_predicted: boolean;
  predicted_demand: number;
  predicted_shortage: number;
  predicted_additional_demand_proxy: number;
  data_source: string;
  model_version: string;
  synthetic_only: boolean;
  is_clinically_validated: boolean;
  generated_at: string;
  history_is_synthetic: boolean;
  history_row_count: number;
  data_freshness: ForecastFreshness;
  warnings: string[];
  assumptions: string[];
}

export interface AdmissionForecastResponse {
  department: string;
  department_code: string;
  forecast_hours: number;
  horizon_label: string;
  forecast_issued_at: string;
  forecast_interval_start: string;
  forecast_interval_end: string;
  expected_admissions: number;
  predicted_admissions: number;
  expected_incoming_requests: number;
  predicted_incoming_requests: number;
  expected_overflow: number;
  predicted_expected_overflow: number;
  monotonicity_adjusted: boolean;
  model_version: string;
  selected_architecture: string;
  data_source: string;
  synthetic_only: boolean;
  is_clinically_validated: boolean;
  generated_at: string;
  history_is_synthetic: boolean;
  history_row_count: number;
  data_freshness: ForecastFreshness;
  warnings: string[];
  assumptions: string[];
}

export interface StaffForecastResponse {
  department: string;
  department_code: string;
  role: string;
  forecast_hours: number;
  horizon_label: string;
  forecast_issued_at: string;
  historical_feature_cutoff: string;
  target_shift_start: string;
  target_shift_end: string;
  target_shift_category: string;
  is_ongoing_shift: boolean;
  target_shift_status: string;
  scheduled_roster_count: number | null;
  expected_available_staff: number;
  predicted_available_staff: number;
  expected_absent_staff: number;
  predicted_absent_staff: number;
  predicted_workload: number;
  predicted_assignment_slots: number;
  required_staff: number | null;
  predicted_staff_shortage: number | null;
  staffing_policy_status: string;
  model_version: string;
  selected_architecture: string;
  data_source: string;
  synthetic_only: boolean;
  is_clinically_validated: boolean;
  generated_at: string;
  history_is_synthetic: boolean;
  history_row_count: number;
  data_freshness: ForecastFreshness;
  warnings: string[];
  assumptions: string[];
}

export interface InventoryForecastResponse {
  scope: string;
  sku: string;
  item_name: string;
  category: string;
  unit: string;
  forecast_days: number;
  horizon_label: string;
  forecast_issued_at: string;
  forecast_interval_start: string;
  forecast_interval_end: string;
  total_expected_consumption: number;
  total_predicted_consumption: number;
  total_predicted_consumption_by_horizon: Record<string, number>;
  current_stock?: number;
  reorder_threshold?: number;
  projected_ending_stock?: number;
  reorder_alert_triggered?: boolean;
  model_version: string;
  selected_architecture: string;
  data_source: string;
  synthetic_only: boolean;
  is_clinically_validated: boolean;
  generated_at?: string;
  history_is_synthetic: boolean;
  history_row_count: number;
  data_freshness: ForecastFreshness;
  warnings: string[];
}

