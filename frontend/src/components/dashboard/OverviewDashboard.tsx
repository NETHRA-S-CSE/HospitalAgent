import { useState, type ComponentType } from "react";
import {
  ArrowRight,
  BedDouble,
  Building2,
  ClipboardCheck,
  LayoutDashboard,
  Package,
  RefreshCw,
  Stethoscope,
  Users,
} from "lucide-react";
import { Link } from "react-router-dom";
import { toast } from "sonner";
import { ErrorState } from "@/components/common/ErrorState";
import { KpiCard } from "@/components/common/KpiCard";
import { LoadingState } from "@/components/common/LoadingState";
import { NoticeBanner } from "@/components/common/NoticeBanner";
import { PageHeader } from "@/components/common/PageHeader";
import { StatusBadge } from "@/components/common/StatusBadge";
import { ArchitectureFlowPrototype } from "@/components/dashboard/ArchitectureFlowPrototype";
import { DashboardFilterPreviewForm } from "@/components/dashboard/DashboardFilterPreviewForm";
import { ResourceOverviewChart } from "@/components/dashboard/ResourceOverviewChart";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { useHospitalOverview } from "@/hooks/useHospitalOverview";
import { API_BASE_URL } from "@/services/api";
import { sendOperationsWsRefresh } from "@/services/ws";
import { useUiStore } from "@/store/uiStore";
import type { HospitalOverview, OperationalTone } from "@/types/hospital";

interface KpiDefinition {
  id: string;
  title: string;
  value: string | number;
  subtitle: string;
  icon: ComponentType<{ className?: string }>;
  tone: OperationalTone;
}

function formatMetric(value: number | undefined | null, suffix = ""): string {
  if (value === undefined || value === null) {
    return "Unavailable";
  }
  return `${value}${suffix}`;
}

function buildKpis(overview: HospitalOverview, warningThreshold: number): KpiDefinition[] {
  const highOccupancy = overview.bed_occupancy_rate_pct >= warningThreshold;
  return [
    {
      id: "departments",
      title: "Total Departments",
      value: formatMetric(overview.total_departments),
      subtitle: `${formatMetric(overview.reserved_beds)} reserved · ${formatMetric(overview.maintenance_beds)} beds in maintenance`,
      icon: Building2,
      tone: "blue",
    },
    {
      id: "beds",
      title: "Bed Capacity",
      value: `${formatMetric(overview.available_beds)} / ${formatMetric(overview.total_beds)}`,
      subtitle: `${formatMetric(overview.occupied_beds)} occupied · ${formatMetric(overview.bed_occupancy_rate_pct, "%")} occupancy`,
      icon: BedDouble,
      tone: highOccupancy ? "amber" : "green",
    },
    {
      id: "staff",
      title: "Staff Availability",
      value: `${formatMetric(overview.available_staff)} / ${formatMetric(overview.total_staff)}`,
      subtitle: "Available now across active shifts",
      icon: Users,
      tone: overview.available_staff > 0 ? "green" : "amber",
    },
    {
      id: "inventory",
      title: "Medical Inventory",
      value: formatMetric(overview.total_inventory_items),
      subtitle: `${formatMetric(overview.low_stock_inventory_count)} item(s) at or below reorder threshold`,
      icon: Package,
      tone: overview.low_stock_inventory_count > 0 ? "amber" : "green",
    },
    {
      id: "equipment",
      title: "Equipment Availability",
      value: `${formatMetric(overview.available_equipment)} / ${formatMetric(overview.total_equipment)}`,
      subtitle: `${formatMetric(overview.maintenance_equipment)} in maintenance`,
      icon: Stethoscope,
      tone: overview.maintenance_equipment > 0 ? "blue" : "green",
    },
    {
      id: "approvals",
      title: "Pending Approvals",
      value: formatMetric(overview.pending_approvals),
      subtitle: "Critical actions require authorized human approval",
      icon: ClipboardCheck,
      tone: overview.pending_approvals > 0 ? "red" : "slate",
    },
  ];
}

export function OverviewDashboard() {
  const { overviewQuery, isLoading, isFetching, error, refetchAll } = useHospitalOverview();
  const wsStatus = useUiStore((state) => state.wsStatus);
  const [warningThreshold, setWarningThreshold] = useState(80);
  const [departmentFocus, setDepartmentFocus] = useState("ALL");

  const handleRefresh = async () => {
    sendOperationsWsRefresh();
    await refetchAll();
    toast.success("Dashboard telemetry refreshed", {
      description:
        wsStatus === "connected"
          ? "Synced live overview metrics over WebSocket and REST."
          : "Fetched latest overview metrics from FastAPI.",
    });
  };

  return (
    <div className="space-y-6">
      <NoticeBanner lead="Synthetic Prototype Notice:">
        This dashboard displays synthetic hospital operational data from PostgreSQL via provisional
        APIs. It is not clinically validated and does not trigger autonomous hospital actions.
      </NoticeBanner>

      <PageHeader
        title="HospitalAgent Command Center"
        description={`Live hospital operational overview served by FastAPI (${API_BASE_URL}).`}
        icon={LayoutDashboard}
        badges={
          overviewQuery.data ? (
            <StatusBadge
              status="coming_soon"
              label={`Contract: ${overviewQuery.data.contract_status}`}
            />
          ) : undefined
        }
        actions={
          <>
            <Link
              to="/beds"
              className="inline-flex h-9 items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 text-xs font-semibold text-slate-700 transition hover:border-slate-300 hover:bg-slate-50"
            >
              Manage Beds
              <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
            </Link>
            <Button variant="outline" onClick={() => void handleRefresh()} disabled={isFetching}>
              <RefreshCw
                className={`h-4 w-4 ${isFetching ? "animate-spin" : ""}`}
                aria-hidden="true"
              />
              Refresh
            </Button>
          </>
        }
      />

      {isLoading && <LoadingState label="Loading hospital overview" count={6} />}

      {!isLoading && error && (
        <ErrorState
          message={error.message}
          hint={`Ensure FastAPI is running on ${API_BASE_URL} (uvicorn backend.main:app --reload).`}
          onRetry={() => void refetchAll()}
        />
      )}

      {!isLoading && !error && overviewQuery.data && (
        <>
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {buildKpis(overviewQuery.data, warningThreshold).map((kpi) => (
              <KpiCard
                key={kpi.id}
                title={kpi.title}
                value={kpi.value}
                subtitle={kpi.subtitle}
                icon={kpi.icon}
                tone={kpi.tone}
              />
            ))}
          </div>

          <Card>
            <CardHeader className="pb-3">
              <CardTitle className="text-base font-semibold text-slate-900">
                Operational Summary
              </CardTitle>
            </CardHeader>
            <CardContent className="grid gap-4 text-sm text-slate-700 sm:grid-cols-3">
              <div className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-4">
                <div className="flex items-center justify-between text-xs font-medium text-slate-500">
                  <span>Occupancy & Threshold</span>
                  <span className="tabular-nums font-semibold text-slate-700">
                    {overviewQuery.data.bed_occupancy_rate_pct}%
                  </span>
                </div>
                <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-slate-200">
                  <div
                    className={`h-full rounded-full transition-all ${
                      overviewQuery.data.bed_occupancy_rate_pct >= warningThreshold
                        ? "bg-amber-500"
                        : "bg-blue-900"
                    }`}
                    style={{
                      width: `${Math.min(100, Math.max(0, overviewQuery.data.bed_occupancy_rate_pct))}%`,
                    }}
                  />
                </div>
                <p className="mt-2 text-xs font-medium text-slate-800">
                  {overviewQuery.data.bed_occupancy_rate_pct}% occupied (UI warning at{" "}
                  {warningThreshold}% · Focus: {departmentFocus})
                </p>
              </div>
              <div className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-4">
                <p className="text-xs font-medium text-slate-500">Supply Alerts</p>
                <p className="mt-2 text-lg font-bold text-slate-900 tabular-nums">
                  {overviewQuery.data.low_stock_inventory_count} /{" "}
                  {overviewQuery.data.total_inventory_items}
                </p>
                <div className="mt-1 flex items-center justify-between gap-2 text-xs">
                  <span className="font-medium text-slate-700">
                    {overviewQuery.data.low_stock_inventory_count} at/below threshold
                  </span>
                  <Link to="/inventory" className="font-semibold text-blue-700 hover:underline">
                    View →
                  </Link>
                </div>
              </div>
              <div className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-4">
                <p className="text-xs font-medium text-slate-500">Human-in-the-Loop</p>
                <p className="mt-2 text-lg font-bold text-slate-900 tabular-nums">
                  {overviewQuery.data.pending_approvals} pending
                </p>
                <div className="mt-1 flex items-center justify-between gap-2 text-xs">
                  <span className="font-medium text-slate-700">
                    {overviewQuery.data.pending_approvals} proposal(s) awaiting review
                  </span>
                  <Link to="/approvals" className="font-semibold text-blue-700 hover:underline">
                    Review →
                  </Link>
                </div>
              </div>
            </CardContent>
          </Card>

          <ResourceOverviewChart overview={overviewQuery.data} />

          <DashboardFilterPreviewForm
            onApplyPreview={(values) => {
              setDepartmentFocus(values.departmentFocus);
              setWarningThreshold(values.occupancyWarningThreshold);
            }}
          />
        </>
      )}

      <ArchitectureFlowPrototype />
    </div>
  );
}
