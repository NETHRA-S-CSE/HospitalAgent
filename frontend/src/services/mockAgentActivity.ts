/** Isolated mock service for Agent Activity Monitor (Milestone 6).
 *
 * Replace this module with the agreed FastAPI integration once Member 1
 * finalizes LangGraph trace contracts. Do NOT call Groq or LLMs from frontend.
 */

import type {
  AgentActivitySnapshot,
  AgentTraceRecord,
  ConceptualAgentCardData,
} from "@/types/agentActivity";

export const MOCK_CONCEPTUAL_AGENTS: ConceptualAgentCardData[] = [
  {
    id: "bed-agent",
    name: "Bed Agent",
    responsibility: "Monitors ward capacity, turnover readiness, and overflow routing.",
    simulatedStatus: "awaiting_approval",
    simulatedTaskCount: 4,
    lastActivity: "2 mins ago (Demo)",
    isMockFixture: true,
  },
  {
    id: "staff-agent",
    name: "Staff Agent",
    responsibility: "Evaluates shift coverage, nurse-to-bed ratios, and workload balance.",
    simulatedStatus: "completed",
    simulatedTaskCount: 3,
    lastActivity: "6 mins ago (Demo)",
    isMockFixture: true,
  },
  {
    id: "emergency-agent",
    name: "Emergency Agent",
    responsibility: "Coordinates surge preparedness and trauma bay readiness proposals.",
    simulatedStatus: "active",
    simulatedTaskCount: 2,
    lastActivity: "1 min ago (Demo)",
    isMockFixture: true,
  },
  {
    id: "inventory-agent",
    name: "Inventory Agent",
    responsibility: "Tracks consumable stock levels against reorder thresholds.",
    simulatedStatus: "completed",
    simulatedTaskCount: 5,
    lastActivity: "11 mins ago (Demo)",
    isMockFixture: true,
  },
  {
    id: "equipment-agent",
    name: "Equipment Agent",
    responsibility: "Checks ventilator, monitor, and pump availability across units.",
    simulatedStatus: "idle",
    simulatedTaskCount: 1,
    lastActivity: "18 mins ago (Demo)",
    isMockFixture: true,
  },
  {
    id: "patient-flow-agent",
    name: "Patient Flow Agent",
    responsibility: "Estimates discharge bottlenecks and inter-ward transfer pacing.",
    simulatedStatus: "completed",
    simulatedTaskCount: 3,
    lastActivity: "9 mins ago (Demo)",
    isMockFixture: true,
  },
];

export const MOCK_AGENT_TRACES: AgentTraceRecord[] = [
  {
    traceId: "TRC-DEMO-101",
    agentId: "bed-agent",
    agentName: "Bed Agent",
    simulatedTask: "Propose step-down overflow bed reservation (MED-202)",
    status: "awaiting_approval",
    timestamp: "2026-12-04 15:40 UTC",
    durationMs: 640,
    actionExplanation:
      "DEMO EXPLANATION: Suggests reserving general medicine bed MED-202 as overflow capacity after observing elevated simulated Emergency occupancy.",
    humanApprovalRequired: true,
    simulatedToolCalls: [
      {
        toolName: "query_bed_capacity_tool",
        inputSummary: "departments=['ER', 'MED']",
        outputSummary: "ER: 1 available, MED: 2 available (synthetic fixture)",
      },
      {
        toolName: "validate_ward_constraints_tool",
        inputSummary: "candidate_bed='MED-202', care_level='standard'",
        outputSummary: "Constraint check passed; requires human approval",
      },
    ],
    simulatedPolicyReferences: [
      {
        policyId: "POL-BED-04",
        title: "Inter-Department Bed Reassignment Gate",
        outcome: "requires_human_approval",
      },
    ],
    simulatedExecutionSteps: [
      {
        stepNumber: 1,
        label: "Orchestrator Dispatched Bed Check",
        status: "completed",
        detail: "Simulated LangGraph router assigned capacity evaluation to Bed Agent.",
      },
      {
        stepNumber: 2,
        label: "Policy RAG Validation",
        status: "completed",
        detail: "Matched POL-BED-04 requiring operations manager authorization.",
      },
      {
        stepNumber: 3,
        label: "Human Approval Gate",
        status: "awaiting_approval",
        detail: "Held at Approval Gate — no live database change executed.",
      },
    ],
    isMockFixture: true,
  },
  {
    traceId: "TRC-DEMO-102",
    agentId: "inventory-agent",
    agentName: "Inventory Agent",
    simulatedTask: "Flag low-stock PPE and IV fluid SKUs against thresholds",
    status: "flagged",
    timestamp: "2026-12-04 15:32 UTC",
    durationMs: 410,
    actionExplanation:
      "DEMO EXPLANATION: Summarizes simulated items at or below reorder threshold (N95 Masks, IV Normal Saline, Oxygen Masks) for supply review.",
    humanApprovalRequired: true,
    simulatedToolCalls: [
      {
        toolName: "scan_inventory_thresholds_tool",
        inputSummary: "low_stock_only=true",
        outputSummary: "3 SKUs flagged at or below threshold (synthetic fixture)",
      },
    ],
    simulatedPolicyReferences: [
      {
        policyId: "POL-INV-02",
        title: "Critical Consumables Reorder Alert Policy",
        outcome: "requires_human_approval",
      },
    ],
    simulatedExecutionSteps: [
      {
        stepNumber: 1,
        label: "Stock Scan Completed",
        status: "completed",
        detail: "Compared synthetic quantities with configured reorder thresholds.",
      },
      {
        stepNumber: 2,
        label: "Supply Review Queued",
        status: "awaiting_approval",
        detail: "Procurement orders require authorized manager sign-off.",
      },
    ],
    isMockFixture: true,
  },
  {
    traceId: "TRC-DEMO-103",
    agentId: "staff-agent",
    agentName: "Staff Agent",
    simulatedTask: "Evaluate day-shift nurse coverage across ICU and Emergency",
    status: "completed",
    timestamp: "2026-12-04 15:25 UTC",
    durationMs: 520,
    actionExplanation:
      "DEMO EXPLANATION: Reports simulated nurse availability across ER and ICU shifts with no shift reassignment proposed.",
    humanApprovalRequired: false,
    simulatedToolCalls: [
      {
        toolName: "read_shift_roster_tool",
        inputSummary: "shift='day', role='nurse'",
        outputSummary: "4 day-shift nurses inspected (synthetic fixture)",
      },
    ],
    simulatedPolicyReferences: [
      {
        policyId: "POL-STF-01",
        title: "Minimum Nurse-to-Bed Ratio Baseline",
        outcome: "passed",
      },
    ],
    simulatedExecutionSteps: [
      {
        stepNumber: 1,
        label: "Roster Snapshot Read",
        status: "completed",
        detail: "Aggregated simulated shift counts by department.",
      },
      {
        stepNumber: 2,
        label: "Advisory Summary Published",
        status: "completed",
        detail: "Read-only summary only; no shift modification performed.",
      },
    ],
    isMockFixture: true,
  },
  {
    traceId: "TRC-DEMO-104",
    agentId: "emergency-agent",
    agentName: "Emergency Agent",
    simulatedTask: "Prepare simulated trauma surge readiness checklist",
    status: "running",
    timestamp: "2026-12-04 15:44 UTC",
    durationMs: 310,
    actionExplanation:
      "DEMO EXPLANATION: Gathers simulated ER bed, transport ventilator, and triage staffing counts for surge readiness visibility.",
    humanApprovalRequired: true,
    simulatedToolCalls: [
      {
        toolName: "check_er_readiness_tool",
        inputSummary: "department='ER'",
        outputSummary: "1 ER bed available, 1 transport ventilator ready (synthetic fixture)",
      },
    ],
    simulatedPolicyReferences: [
      {
        policyId: "POL-EMG-03",
        title: "Emergency Surge Escalation Protocol",
        outcome: "requires_human_approval",
      },
    ],
    simulatedExecutionSteps: [
      {
        stepNumber: 1,
        label: "ER Snapshot Collected",
        status: "completed",
        detail: "Compiled synthetic ER bed and equipment counts.",
      },
      {
        stepNumber: 2,
        label: "Await Human Triage Confirmation",
        status: "pending",
        detail: "Clinical triage actions always require authorized human decision.",
      },
    ],
    isMockFixture: true,
  },
  {
    traceId: "TRC-DEMO-105",
    agentId: "equipment-agent",
    agentName: "Equipment Agent",
    simulatedTask: "Verify ICU ventilator availability and maintenance status",
    status: "completed",
    timestamp: "2026-12-04 15:18 UTC",
    durationMs: 280,
    actionExplanation:
      "DEMO EXPLANATION: Confirms simulated standby ventilator EQ-VENT-002 is available while EQ-MON-003 remains in maintenance.",
    humanApprovalRequired: false,
    simulatedToolCalls: [
      {
        toolName: "query_equipment_status_tool",
        inputSummary: "asset_type='ventilator'",
        outputSummary: "2 available, 1 in_use (synthetic fixture)",
      },
    ],
    simulatedPolicyReferences: [
      {
        policyId: "POL-EQP-01",
        title: "Critical Care Standby Equipment Reserve",
        outcome: "passed",
      },
    ],
    simulatedExecutionSteps: [
      {
        stepNumber: 1,
        label: "Equipment Registry Inspected",
        status: "completed",
        detail: "Read synthetic utilization and maintenance flags.",
      },
    ],
    isMockFixture: true,
  },
  {
    traceId: "TRC-DEMO-106",
    agentId: "patient-flow-agent",
    agentName: "Patient Flow Agent",
    simulatedTask: "Estimate synthetic ward transfer turnaround window",
    status: "completed",
    timestamp: "2026-12-04 15:29 UTC",
    durationMs: 470,
    actionExplanation:
      "DEMO EXPLANATION: Summarizes simulated discharge readiness pacing between ICU and General Medicine without patient-level data.",
    humanApprovalRequired: false,
    simulatedToolCalls: [
      {
        toolName: "simulate_flow_window_tool",
        inputSummary: "source='ICU', target='MED'",
        outputSummary: "Estimated 35 min turnover window (synthetic fixture)",
      },
    ],
    simulatedPolicyReferences: [
      {
        policyId: "POL-FLW-02",
        title: "De-identified Flow Telemetry Constraint",
        outcome: "passed",
      },
    ],
    simulatedExecutionSteps: [
      {
        stepNumber: 1,
        label: "Flow Metrics Aggregated",
        status: "completed",
        detail: "Computed de-identified synthetic transfer pacing.",
      },
    ],
    isMockFixture: true,
  },
];

export async function fetchMockAgentActivity(): Promise<AgentActivitySnapshot> {
  return Promise.resolve({
    isMockFixture: true,
    disclaimer: "DEMO MODE — MOCK FIXTURES — NOT REAL AGENT EXECUTION",
    agents: MOCK_CONCEPTUAL_AGENTS,
    traces: MOCK_AGENT_TRACES,
  });
}
