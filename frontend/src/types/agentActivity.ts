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
