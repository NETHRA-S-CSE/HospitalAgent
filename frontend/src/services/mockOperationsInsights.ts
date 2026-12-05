/** Isolated mock fixtures for Emergency, Digital Twin, and Performance Analytics.
 *
 * Replace with agreed FastAPI / Member 1 / Member 2 endpoints once contracts
 * are finalized. Never claim mock metrics are real ML or SimPy outputs.
 */

import type {
  MockOperationsInsightsSnapshot,
  MockSimulationPoint,
} from "@/types/operationsInsights";

export const MOCK_OPERATIONS_INSIGHTS: MockOperationsInsightsSnapshot = {
  isMockFixture: true,
  emergencyScenarios: [
    {
      id: "baseline-watch",
      name: "Standard Emergency Baseline (Demo)",
      surgeLevel: "normal",
      traumaBaysReady: 4,
      standbyStaffCount: 5,
      pendingEscalations: 1,
      summary:
        "DEMO FIXTURE: Normal triage flow with standby ICU step-down reservation queued for human review.",
      planItems: [
        {
          id: "EMG-01",
          department: "Emergency (ER)",
          resourceType: "Trauma Bays",
          readinessStatus: "ready",
          allocatedSummary: "4 of 6 bays clear for immediate intake",
          requiresHumanSignOff: false,
        },
        {
          id: "EMG-02",
          department: "General Medicine (MED)",
          resourceType: "Overflow Bed Reserve",
          readinessStatus: "requires_approval",
          allocatedSummary: "Reserve MED-202 for step-down transfer",
          requiresHumanSignOff: true,
        },
        {
          id: "EMG-03",
          department: "ICU",
          resourceType: "Transport Ventilator",
          readinessStatus: "standby",
          allocatedSummary: "EQ-VENT-003 staged on standby",
          requiresHumanSignOff: false,
        },
      ],
    },
    {
      id: "mass-casualty-drill",
      name: "Mass Casualty Drill (Demo)",
      surgeLevel: "critical",
      traumaBaysReady: 6,
      standbyStaffCount: 9,
      pendingEscalations: 3,
      summary:
        "DEMO FIXTURE: High-intake drill requiring authorized human sign-off for surgery deferrals and ICU bed reallocation.",
      planItems: [
        {
          id: "EMG-11",
          department: "Surgery (SURG)",
          resourceType: "Elective Bay Reassignment",
          readinessStatus: "requires_approval",
          allocatedSummary: "Hold SURG-402/403 for trauma recovery",
          requiresHumanSignOff: true,
        },
        {
          id: "EMG-12",
          department: "Emergency (ER)",
          resourceType: "On-Call Nursing Surge",
          readinessStatus: "requires_approval",
          allocatedSummary: "Activate 3 standby evening-shift nurses",
          requiresHumanSignOff: true,
        },
        {
          id: "EMG-13",
          department: "Inventory",
          resourceType: "PPE & IV Saline Kit",
          readinessStatus: "standby",
          allocatedSummary: "Pre-stage 20 emergency trauma packs",
          requiresHumanSignOff: false,
        },
      ],
    },
    {
      id: "respiratory-surge",
      name: "Seasonal Respiratory Surge (Demo)",
      surgeLevel: "elevated",
      traumaBaysReady: 3,
      standbyStaffCount: 7,
      pendingEscalations: 2,
      summary:
        "DEMO FIXTURE: Elevated respiratory admissions tracking ventilator reserve and N95 mask stock.",
      planItems: [
        {
          id: "EMG-21",
          department: "ICU",
          resourceType: "Mechanical Ventilator Pool",
          readinessStatus: "ready",
          allocatedSummary: "2 standby ventilators verified ready",
          requiresHumanSignOff: false,
        },
        {
          id: "EMG-22",
          department: "Inventory",
          resourceType: "N95 & Oxygen Masks",
          readinessStatus: "requires_approval",
          allocatedSummary: "Emergency stock replenishment request",
          requiresHumanSignOff: true,
        },
      ],
    },
  ],
  forecastSeries: [
    { day: "Mon", syntheticActualBeds: 62, mockForecastBeds: 64 },
    { day: "Tue", syntheticActualBeds: 68, mockForecastBeds: 67 },
    { day: "Wed", syntheticActualBeds: 74, mockForecastBeds: 72 },
    { day: "Thu", syntheticActualBeds: 71, mockForecastBeds: 73 },
    { day: "Fri", syntheticActualBeds: 79, mockForecastBeds: 77 },
    { day: "Sat", syntheticActualBeds: 83, mockForecastBeds: 81 },
    { day: "Sun", syntheticActualBeds: 75, mockForecastBeds: 76 },
  ],
  optimizationComparisons: [
    { metric: "Avg ER Wait (min)", baseline: 46, optimizedDemo: 31, unit: "min" },
    { metric: "Bed Turnaround (min)", baseline: 58, optimizedDemo: 39, unit: "min" },
    { metric: "Overtime Shifts", baseline: 14, optimizedDemo: 8, unit: "shifts" },
  ],
};

export function buildMockSimulationCurve(params: {
  arrivalSurgePct: number;
  dischargeDelayMins: number;
  reservedIcuBeds: number;
}): MockSimulationPoint[] {
  const hours = ["08:00", "10:00", "12:00", "14:00", "16:00", "18:00", "20:00"];
  const baseCurve = [58, 63, 70, 76, 74, 69, 64];

  return hours.map((hour, idx) => {
    const base = baseCurve[idx];
    const surgeImpact = (params.arrivalSurgePct / 100) * 18;
    const delayImpact = (params.dischargeDelayMins / 60) * 7;
    const bufferOffset = params.reservedIcuBeds * 2.5;
    const scenario = Math.min(
      100,
      Math.max(35, Math.round((base + surgeImpact + delayImpact - bufferOffset) * 10) / 10)
    );
    const waitMins = Math.max(
      12,
      Math.round(22 + surgeImpact * 0.9 + params.dischargeDelayMins * 0.25 - bufferOffset * 1.4)
    );
    return {
      hour,
      baselineOccupancyPct: base,
      scenarioOccupancyPct: scenario,
      estimatedWaitMins: waitMins,
    };
  });
}

export async function fetchMockOperationsInsights(): Promise<MockOperationsInsightsSnapshot> {
  return Promise.resolve(MOCK_OPERATIONS_INSIGHTS);
}

