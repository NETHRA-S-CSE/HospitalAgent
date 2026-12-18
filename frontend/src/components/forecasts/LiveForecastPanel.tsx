import { useState } from "react";
import { AlertTriangle, Clock, RefreshCw, TrendingUp } from "lucide-react";
import { StatusBadge } from "@/components/common/StatusBadge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import {
  useAdmissionForecast,
  useBedForecast,
  useInventoryForecast,
  useStaffForecast,
} from "@/hooks/useForecasts";

export type ForecastPanelDomain = "beds" | "admissions" | "staff" | "inventory";

interface LiveForecastPanelProps {
  domain: ForecastPanelDomain;
  departments?: string[];
  skus?: string[];
  defaultDepartment?: string;
  defaultSku?: string;
  title?: string;
}

const DEFAULT_DEPARTMENTS = ["ER", "MED", "ICU", "SURG", "PED"];
const DEFAULT_SKUS = [
  "SUP-GLV-001",
  "SUP-MSK-002",
  "SUP-SYR-003",
  "SUP-IVF-004",
  "SUP-SUT-005",
  "SUP-OXY-006",
  "SUP-SAN-007",
  "SUP-BCT-008",
];

const BED_HORIZONS = [1, 6, 12, 24] as const;
const STAFF_HORIZONS = [8, 16, 24] as const;
const INVENTORY_HORIZONS = [1, 3, 7] as const;

function formatUtcTimestamp(iso?: string | null): string {
  if (!iso) return "Unavailable";
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) return iso;
  return `${dt.toISOString().replace("T", " ").slice(0, 16)} UTC`;
}

export function LiveForecastPanel({
  domain,
  departments = DEFAULT_DEPARTMENTS,
  skus = DEFAULT_SKUS,
  defaultDepartment = "ER",
  defaultSku = "SUP-GLV-001",
  title,
}: LiveForecastPanelProps) {
  const [department, setDepartment] = useState(defaultDepartment);
  const [bedHours, setBedHours] = useState<number>(6);
  const [staffHours, setStaffHours] = useState<number>(8);
  const [staffRole, setStaffRole] = useState<string>("nurse");
  const [inventorySku, setInventorySku] = useState<string>(defaultSku);
  const [inventoryDays, setInventoryDays] = useState<number>(7);

  const bedQuery = useBedForecast(department, bedHours, domain === "beds");
  const admQuery = useAdmissionForecast(department, bedHours, domain === "admissions");
  const staffQuery = useStaffForecast(department, staffRole, staffHours, domain === "staff");
  const invQuery = useInventoryForecast(inventorySku, inventoryDays, domain === "inventory");

  const activeQuery =
    domain === "beds"
      ? bedQuery
      : domain === "admissions"
      ? admQuery
      : domain === "staff"
      ? staffQuery
      : invQuery;

  const heading =
    title ??
    (domain === "beds"
      ? "Short-Horizon Bed Occupancy Forecast (XGBoost)"
      : domain === "admissions"
      ? "Cumulative Admission Demand Forecast (XGBoost)"
      : domain === "staff"
      ? "8-Hour Shift Staff Forecast (XGBoost)"
      : "Hospital Pool SKU Consumption Forecast (XGBoost)");

  const horizonSuffix =
    domain === "inventory" ? `${inventoryDays}d` : domain === "staff" ? `${staffHours}h` : `${bedHours}h`;

  return (
    <Card className="border-slate-200 bg-white" data-testid={`live-forecast-panel-${domain}`}>
      <CardHeader className="flex flex-col gap-3 border-b border-slate-100 pb-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <TrendingUp className="h-4 w-4 text-blue-600" aria-hidden="true" />
            <CardTitle className="text-base font-semibold text-slate-900">{heading}</CardTitle>
            <StatusBadge status="prototype" label="SYNTHETIC PROTOTYPE · NOT CLINICALLY VALIDATED" />
          </div>
          <p className="mt-1 text-xs text-slate-500">
            Queries trained XGBoost demand models ({horizonSuffix} horizon). Values remain
            forecasts, never executed allocations.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {domain !== "inventory" ? (
            <select
              aria-label={`Forecast department (${domain})`}
              value={department}
              onChange={(e) => setDepartment(e.target.value)}
              className="h-9 rounded-lg border border-slate-200 bg-white px-2.5 text-xs font-medium text-slate-700"
            >
              {departments.map((d) => (
                <option key={d} value={d}>
                  Dept: {d}
                </option>
              ))}
            </select>
          ) : (
            <select
              aria-label="Forecast SKU"
              value={inventorySku}
              onChange={(e) => setInventorySku(e.target.value)}
              className="h-9 rounded-lg border border-slate-200 bg-white px-2.5 text-xs font-medium text-slate-700"
            >
              {skus.map((s) => (
                <option key={s} value={s}>
                  SKU: {s}
                </option>
              ))}
            </select>
          )}

          {domain === "staff" && (
            <select
              aria-label="Forecast staff role"
              value={staffRole}
              onChange={(e) => setStaffRole(e.target.value)}
              className="h-9 rounded-lg border border-slate-200 bg-white px-2.5 text-xs font-medium text-slate-700"
            >
              <option value="doctor">Role: Doctor</option>
              <option value="nurse">Role: Nurse</option>
              <option value="support">Role: Support</option>
            </select>
          )}

          <select
            aria-label={`Forecast horizon (${domain})`}
            value={domain === "inventory" ? inventoryDays : domain === "staff" ? staffHours : bedHours}
            onChange={(e) => {
              const val = Number(e.target.value);
              if (domain === "inventory") setInventoryDays(val);
              else if (domain === "staff") setStaffHours(val);
              else setBedHours(val);
            }}
            className="h-9 rounded-lg border border-slate-200 bg-white px-2.5 text-xs font-medium text-slate-700"
          >
            {(domain === "inventory"
              ? INVENTORY_HORIZONS.map((d) => ({ value: d, label: `${d} day${d > 1 ? "s" : ""}` }))
              : domain === "staff"
              ? STAFF_HORIZONS.map((h) => ({ value: h, label: `${h}h shift` }))
              : BED_HORIZONS.map((h) => ({ value: h, label: `${h}h horizon` }))
            ).map((opt) => (
              <option key={opt.value} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>

          <Button
            size="sm"
            variant="outline"
            onClick={() => void activeQuery.refetch()}
            disabled={activeQuery.isFetching}
          >
            <RefreshCw className={`h-3.5 w-3.5 ${activeQuery.isFetching ? "animate-spin" : ""}`} />
            Refresh
          </Button>
        </div>
      </CardHeader>

      <CardContent className="pt-4">
        {activeQuery.isLoading && (
          <p className="text-xs text-slate-500">Loading ML forecast from FastAPI...</p>
        )}

        {!activeQuery.isLoading && activeQuery.error && (
          <div
            role="status"
            className="flex items-start gap-2.5 rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900"
          >
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" aria-hidden="true" />
            <div>
              <p className="font-semibold">Forecast Unavailable (No Fabricated Estimates)</p>
              <p className="mt-0.5 text-amber-800">{activeQuery.error.message}</p>
            </div>
          </div>
        )}

        {!activeQuery.isLoading && !activeQuery.error && bedQuery.data && domain === "beds" && (
          <div className="space-y-3">
            <div className="grid gap-3 sm:grid-cols-4">
              <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
                <p className="text-[11px] font-medium text-slate-500">Actual Operational Occupancy</p>
                <p className="mt-1 text-lg font-bold text-slate-900">
                  {bedQuery.data.current_occupancy} / {bedQuery.data.total_capacity} beds
                </p>
                <p className="text-[11px] text-slate-500">
                  {bedQuery.data.available_beds} available now
                </p>
              </div>
              <div className="rounded-lg border border-blue-200 bg-blue-50/60 p-3">
                <p className="text-[11px] font-medium text-blue-700">
                  Forecasted Occupied ({bedQuery.data.horizon_label})
                </p>
                <p className="mt-1 text-lg font-bold text-blue-950">
                  {bedQuery.data.predicted_occupied_beds} beds
                </p>
                <p className="text-[11px] text-blue-700">Model: {bedQuery.data.model_version}</p>
              </div>
              <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
                <p className="text-[11px] font-medium text-slate-500">Forecasted Unmet Overflow</p>
                <p className="mt-1 text-lg font-bold text-slate-900">
                  {bedQuery.data.predicted_unmet_bed_demand} req/hr
                </p>
                <p className="text-[11px] text-slate-500">
                  Shortage est.: {bedQuery.data.predicted_shortage} beds
                </p>
              </div>
              <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
                <p className="flex items-center gap-1 text-[11px] font-medium text-slate-500">
                  <Clock className="h-3 w-3" /> Freshness & Provenance
                </p>
                <p className="mt-1 text-xs font-semibold text-slate-800">
                  {bedQuery.data.history_row_count} hourly rows ({bedQuery.data.history_is_synthetic ? "Synthetic" : "Mixed"})
                </p>
                <p className="text-[11px] text-slate-500">
                  Generated: {formatUtcTimestamp(bedQuery.data.generated_at)}
                </p>
              </div>
            </div>
            <p className="text-[11px] text-slate-500">
              Issue: {formatUtcTimestamp(bedQuery.data.issue_timestamp)} → Target:{" "}
              {formatUtcTimestamp(bedQuery.data.target_timestamp)} · Latest history:{" "}
              {formatUtcTimestamp(bedQuery.data.data_freshness?.latest_timestamp)}
            </p>
          </div>
        )}

        {!activeQuery.isLoading && !activeQuery.error && admQuery.data && domain === "admissions" && (
          <div className="space-y-3">
            <div className="grid gap-3 sm:grid-cols-3">
              <div className="rounded-lg border border-blue-200 bg-blue-50/60 p-3">
                <p className="text-[11px] font-medium text-blue-700">
                  Forecasted Incoming Requests ({admQuery.data.horizon_label})
                </p>
                <p className="mt-1 text-lg font-bold text-blue-950">
                  {admQuery.data.predicted_incoming_requests} patients
                </p>
                <p className="text-[11px] text-blue-700">
                  Expected continuous: {admQuery.data.expected_incoming_requests}
                </p>
              </div>
              <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
                <p className="text-[11px] font-medium text-slate-500">Forecasted Accepted Admissions</p>
                <p className="mt-1 text-lg font-bold text-slate-900">
                  {admQuery.data.predicted_admissions} admitted
                </p>
                <p className="text-[11px] text-slate-500">
                  Est. overflow: {admQuery.data.predicted_expected_overflow}
                </p>
              </div>
              <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
                <p className="text-[11px] font-medium text-slate-500">Freshness & Model</p>
                <p className="mt-1 text-xs font-semibold text-slate-800">
                  {admQuery.data.history_row_count} hourly rows · {admQuery.data.model_version}
                </p>
                <p className="text-[11px] text-slate-500">
                  Generated: {formatUtcTimestamp(admQuery.data.generated_at)}
                </p>
              </div>
            </div>
          </div>
        )}

        {!activeQuery.isLoading && !activeQuery.error && staffQuery.data && domain === "staff" && (
          <div className="space-y-3">
            <div className="grid gap-3 sm:grid-cols-4">
              <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
                <p className="text-[11px] font-medium text-slate-500">Actual Assigned Shift Roster</p>
                <p className="mt-1 text-lg font-bold text-slate-900">
                  {staffQuery.data.scheduled_roster_count ?? "N/A"} {staffQuery.data.role}(s)
                </p>
                <p className="text-[11px] text-slate-500">
                  Target shift: {staffQuery.data.target_shift_category} ({staffQuery.data.target_shift_status})
                </p>
              </div>
              <div className="rounded-lg border border-blue-200 bg-blue-50/60 p-3">
                <p className="text-[11px] font-medium text-blue-700">
                  Forecasted Available ({staffQuery.data.horizon_label})
                </p>
                <p className="mt-1 text-lg font-bold text-blue-950">
                  {staffQuery.data.predicted_available_staff} available
                </p>
                <p className="text-[11px] text-blue-700">
                  Est. absent: {staffQuery.data.predicted_absent_staff}
                </p>
              </div>
              <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
                <p className="text-[11px] font-medium text-slate-500">Forecasted Workload & Slots</p>
                <p className="mt-1 text-lg font-bold text-slate-900">
                  {staffQuery.data.predicted_workload.toFixed(1)} / 100
                </p>
                <p className="text-[11px] text-slate-500">
                  {staffQuery.data.predicted_assignment_slots} assignment slots
                </p>
              </div>
              <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
                <p className="text-[11px] font-medium text-slate-500">Freshness & Policy</p>
                <p className="mt-1 text-xs font-semibold text-slate-800">
                  {staffQuery.data.history_row_count} completed shifts
                </p>
                <p className="text-[11px] text-slate-500">
                  Generated: {formatUtcTimestamp(staffQuery.data.generated_at)}
                </p>
              </div>
            </div>
            {staffQuery.data.warnings.length > 0 && (
              <p className="text-xs text-amber-700">
                Warning: {staffQuery.data.warnings.join(" ")}
              </p>
            )}
          </div>
        )}

        {!activeQuery.isLoading && !activeQuery.error && invQuery.data && domain === "inventory" && (
          <div className="space-y-3">
            <div className="grid gap-3 sm:grid-cols-4">
              <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
                <p className="text-[11px] font-medium text-slate-500">Actual Hospital Stock</p>
                <p className="mt-1 text-lg font-bold text-slate-900">
                  {invQuery.data.current_stock ?? "—"} {invQuery.data.unit}
                </p>
                <p className="text-[11px] text-slate-500">
                  Threshold: {invQuery.data.reorder_threshold ?? "—"} {invQuery.data.unit}
                </p>
              </div>
              <div className="rounded-lg border border-blue-200 bg-blue-50/60 p-3">
                <p className="text-[11px] font-medium text-blue-700">
                  Forecasted {invQuery.data.horizon_label} Consumption
                </p>
                <p className="mt-1 text-lg font-bold text-blue-950">
                  {invQuery.data.total_predicted_consumption} {invQuery.data.unit}
                </p>
                <p className="text-[11px] text-blue-700">
                  Pool scope: {invQuery.data.scope}
                </p>
              </div>
              <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
                <p className="text-[11px] font-medium text-slate-500">Projected Ending Stock</p>
                <p className="mt-1 text-lg font-bold text-slate-900">
                  {invQuery.data.projected_ending_stock ?? "—"} {invQuery.data.unit}
                </p>
                <p className="text-[11px] text-slate-500">
                  {invQuery.data.reorder_alert_triggered ? "Reorder Alert Triggered" : "Within Threshold"}
                </p>
              </div>
              <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
                <p className="text-[11px] font-medium text-slate-500">Freshness & Model</p>
                <p className="mt-1 text-xs font-semibold text-slate-800">
                  {invQuery.data.history_row_count} daily rows · {invQuery.data.model_version}
                </p>
                <p className="text-[11px] text-slate-500">
                  Latest day: {invQuery.data.data_freshness?.latest_timestamp ?? "N/A"}
                </p>
              </div>
            </div>
          </div>
        )}
      </CardContent>
    </Card>
  );
}

