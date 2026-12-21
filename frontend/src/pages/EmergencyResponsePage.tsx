import { useState } from "react";
import { BedDouble, ClipboardCheck, ShieldAlert, Siren, Users } from "lucide-react";
import { OptimizationProposalPanel } from "@/components/optimization/OptimizationProposalPanel";
import { DataTable, type TableColumn } from "@/components/common/DataTable";
import { ErrorState } from "@/components/common/ErrorState";
import { KpiCard } from "@/components/common/KpiCard";
import { LoadingState } from "@/components/common/LoadingState";
import { NoticeBanner } from "@/components/common/NoticeBanner";
import { PageHeader } from "@/components/common/PageHeader";
import { StatusBadge, type OperationalStatus } from "@/components/common/StatusBadge";
import { Card, CardHeader, CardTitle } from "@/components/ui/card";
import { useOperationsInsights } from "@/hooks/useOperationsInsights";
import { formatLabel } from "@/lib/resourceUtils";
import type { MockEmergencyPlanItem } from "@/types/operationsInsights";

function mapSurgeBadge(level: string): OperationalStatus {
  switch (level) {
    case "critical":
      return "critical";
    case "elevated":
      return "warning";
    default:
      return "healthy";
  }
}

function mapReadinessBadge(status: MockEmergencyPlanItem["readinessStatus"]): OperationalStatus {
  switch (status) {
    case "ready":
      return "healthy";
    case "standby":
      return "prototype";
    case "requires_approval":
      return "warning";
  }
}

export function EmergencyResponsePage() {
  const { data, isLoading, error, refetch } = useOperationsInsights();
  const [selectedScenarioId, setSelectedScenarioId] = useState("baseline-watch");

  const scenarios = data?.emergencyScenarios ?? [];
  const activeScenario =
    scenarios.find((scenario) => scenario.id === selectedScenarioId) ?? scenarios[0];

  const columns: Array<TableColumn<MockEmergencyPlanItem>> = [
    {
      key: "id",
      header: "Plan ID",
      render: (item) => <span className="font-mono text-xs font-semibold">{item.id}</span>,
    },
    {
      key: "department",
      header: "Department",
      render: (item) => <span className="font-medium text-slate-900">{item.department}</span>,
    },
    {
      key: "resourceType",
      header: "Resource Type",
      render: (item) => <span>{item.resourceType}</span>,
    },
    {
      key: "allocatedSummary",
      header: "Demo Plan Summary",
      className: "whitespace-normal max-w-md",
      render: (item) => <span className="text-slate-700">{item.allocatedSummary}</span>,
    },
    {
      key: "readinessStatus",
      header: "Readiness",
      render: (item) => (
        <StatusBadge
          status={mapReadinessBadge(item.readinessStatus)}
          label={formatLabel(item.readinessStatus)}
        />
      ),
    },
    {
      key: "humanGate",
      header: "Human Decision",
      render: (item) =>
        item.requiresHumanSignOff ? (
          <StatusBadge status="warning" label="Approval Required" />
        ) : (
          <StatusBadge status="healthy" label="Read-Only Ready" />
        ),
    },
  ];

  return (
    <div className="space-y-6">
      <NoticeBanner lead="SYNTHETIC OPERATIONAL DATA — HUMAN APPROVAL REQUIRED.">
        OR-Tools optimization queries live operational state and stages proposals for review in
        Approval Center; offline reference drills appear below.
      </NoticeBanner>

      <PageHeader
        title="Emergency Response Center"
        description="Coordinated OR-Tools emergency & multi-resource optimization over live hospital capacity plus surge presets."
        icon={Siren}
        badges={
          <>
            <StatusBadge status="healthy" label="OR-Tools Live Connected" />
            <StatusBadge status="warning" label="Human Approval Required" />
          </>
        }
      />

      <OptimizationProposalPanel />

      {isLoading && <LoadingState label="Loading emergency demo scenarios" count={4} />}
      {!isLoading && error && (
        <ErrorState message={error.message} onRetry={() => void refetch()} />
      )}

      {!isLoading && !error && activeScenario && (
        <div className="space-y-6 rounded-2xl border border-slate-200/80 bg-slate-50/60 p-5 sm:p-6">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Reference Drills · Offline Surge Scenario Presets
              </h2>
              <p className="text-xs text-slate-500">
                Static tabletop drills for surge training only. Use the OR-Tools runner above for
                live optimization against hospital capacity.
              </p>
            </div>
            <StatusBadge status="coming_soon" label="Secondary · Offline Reference" />
          </div>

          <NoticeBanner lead="DEMO MODE — MOCK FIXTURES — NOT LIVE EMERGENCY DISPATCH.">
            Offline scenario readiness presets below are isolated mock fixtures for reference.
          </NoticeBanner>

          <Card>
            <CardHeader className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
              <div>
                <CardTitle className="text-base font-semibold text-slate-900">
                  Select Demo Surge Scenario
                </CardTitle>
                <p className="mt-1 text-xs text-slate-600">{activeScenario.summary}</p>
              </div>
              <label className="w-full space-y-1.5 text-xs font-medium text-slate-600 sm:w-auto">
                <span>Scenario Fixture</span>
                <select
                  aria-label="Emergency Scenario"
                  value={activeScenario.id}
                  onChange={(event) => setSelectedScenarioId(event.target.value)}
                  className="h-10 w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-sm text-slate-900 transition focus:border-blue-600 focus:ring-2 focus:ring-blue-600/15 focus:outline-none sm:w-auto"
                >
                  {scenarios.map((scenario) => (
                    <option key={scenario.id} value={scenario.id}>
                      {scenario.name}
                    </option>
                  ))}
                </select>
              </label>
            </CardHeader>
          </Card>

          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <KpiCard
              title="Surge Level"
              value={formatLabel(activeScenario.surgeLevel)}
              subtitle="DEMO DATA · Scenario posture"
              icon={ShieldAlert}
              tone={
                activeScenario.surgeLevel === "critical"
                  ? "red"
                  : activeScenario.surgeLevel === "elevated"
                    ? "amber"
                    : "green"
              }
            />
            <KpiCard
              title="Trauma Bays Ready"
              value={activeScenario.traumaBaysReady}
              subtitle="DEMO DATA · Simulated ER intake"
              icon={BedDouble}
              tone="blue"
            />
            <KpiCard
              title="Standby Staff"
              value={activeScenario.standbyStaffCount}
              subtitle="DEMO DATA · On-call pool"
              icon={Users}
              tone="green"
            />
            <KpiCard
              title="Human Escalations"
              value={activeScenario.pendingEscalations}
              subtitle="DEMO DATA · Require authorization"
              icon={ClipboardCheck}
              tone="amber"
            />
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-base font-semibold text-slate-900">
              Emergency Resource Readiness Plan (DEMO DATA)
            </h2>
            <StatusBadge
              status={mapSurgeBadge(activeScenario.surgeLevel)}
              label={`Posture: ${formatLabel(activeScenario.surgeLevel)}`}
            />
          </div>

          <DataTable
            ariaLabel="Emergency response plan table"
            rows={activeScenario.planItems}
            columns={columns}
            getRowKey={(item) => item.id}
            emptyTitle="No emergency plan items"
            emptyDescription="Select a demo scenario above to inspect mock emergency plans."
          />
        </div>
      )}
    </div>
  );
}
