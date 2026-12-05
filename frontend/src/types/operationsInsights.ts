/** Isolated mock-fixture TypeScript types for Emergency, Digital Twin, and Analytics. */

export interface MockEmergencyPlanItem {
  id: string;
  department: string;
  resourceType: string;
  readinessStatus: "ready" | "standby" | "requires_approval";
  allocatedSummary: string;
  requiresHumanSignOff: boolean;
}

export interface MockEmergencyScenario {
  id: string;
  name: string;
  surgeLevel: "normal" | "elevated" | "critical";
  traumaBaysReady: number;
  standbyStaffCount: number;
  pendingEscalations: number;
  summary: string;
  planItems: MockEmergencyPlanItem[];
}

export interface MockSimulationPoint {
  hour: string;
  baselineOccupancyPct: number;
  scenarioOccupancyPct: number;
  estimatedWaitMins: number;
}

export interface MockForecastPoint {
  day: string;
  syntheticActualBeds: number;
  mockForecastBeds: number;
}

export interface MockOptimizationComparison {
  metric: string;
  baseline: number;
  optimizedDemo: number;
  unit: string;
}

export interface MockOperationsInsightsSnapshot {
  isMockFixture: true;
  emergencyScenarios: MockEmergencyScenario[];
  forecastSeries: MockForecastPoint[];
  optimizationComparisons: MockOptimizationComparison[];
}

