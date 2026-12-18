/** Provisional mock-fixture TypeScript types for Milestone 6 Agent Activity Monitor. */

export type SimulatedAgentStatus =
  | "active"
  | "awaiting_approval"
  | "completed"
  | "idle";

export type SimulatedTraceStatus =
  | "completed"
  | "awaiting_approval"
  | "running"
  | "flagged";

export interface ConceptualAgentCardData {
  id: string;
  name: string;
  responsibility: string;
  simulatedStatus: SimulatedAgentStatus;
  simulatedTaskCount: number;
  lastActivity: string;
  isMockFixture: true;
}

export interface SimulatedToolCall {
  toolName: string;
  inputSummary: string;
  outputSummary: string;
}

export interface SimulatedPolicyReference {
  policyId: string;
  title: string;
  outcome: "passed" | "requires_human_approval";
}

export interface SimulatedExecutionStep {
  stepNumber: number;
  label: string;
  status: "completed" | "awaiting_approval" | "pending";
  detail: string;
}

export interface AgentTraceRecord {
  traceId: string;
  agentId: string;
  agentName: string;
  simulatedTask: string;
  status: SimulatedTraceStatus;
  timestamp: string;
  durationMs: number;
  actionExplanation: string;
  humanApprovalRequired: boolean;
  simulatedToolCalls: SimulatedToolCall[];
  simulatedPolicyReferences: SimulatedPolicyReference[];
  simulatedExecutionSteps: SimulatedExecutionStep[];
  isMockFixture: true;
}

export interface AgentActivitySnapshot {
  isMockFixture: true;
  disclaimer: string;
  agents: ConceptualAgentCardData[];
  traces: AgentTraceRecord[];
}

export type AgentImplementationStatus =
  | "implemented"
  | "implemented_deterministic"
  | "deferred_placeholder";

export interface AgentCapabilityStatus {
  agent_key: string;
  display_name: string;
  module_path: string;
  status: AgentImplementationStatus;
  notes: string;
}

export interface LiveAgentRunItem {
  id: number;
  run_id: string;
  agent_name: string;
  department_code: string;
  event_type: string;
  outcome: string;
  snapshot_id: string | null;
  traces: Array<{
    trace_id?: string;
    agent_name?: string;
    activity?: string;
    message?: string;
    created_at?: string;
  }>;
  findings: Array<{
    finding_id?: string;
    agent_name?: string;
    department_code?: string;
    status?: string;
    severity?: string;
    summary?: string;
  }>;
  approval_action_id: number | null;
  requested_by: string | null;
  is_synthetic: boolean;
  created_at: string;
}

export interface LiveAgentActivityResponse {
  capabilities: AgentCapabilityStatus[];
  recent_runs: LiveAgentRunItem[];
  groq_configured: boolean;
  synthetic_only: true;
}

export interface LiveAgentAnalyzeRequest {
  department_code: string;
  agent_scope: "bed_agent" | "staff_agent" | "both";
  event_type:
    | "resource_check"
    | "bed_shortage"
    | "staff_shortage"
    | "emergency_surge"
    | "patient_flow_alert";
  shift: "day" | "evening" | "night";
  forecast_hours: number;
  description: string;
  use_groq_reasoning: boolean;
  policy_source: "synthetic_test_policy" | "caller_approved_policy";
}

export interface LiveAgentAnalyzeResponse {
  event_id: string;
  department_code: string;
  agent_scope: "bed_agent" | "staff_agent" | "both";
  runs: LiveAgentRunItem[];
  staged_approval_ids: number[];
  deferred_modules: string[];
  groq_configured: boolean;
  synthetic_only: true;
  executable: false;
}
