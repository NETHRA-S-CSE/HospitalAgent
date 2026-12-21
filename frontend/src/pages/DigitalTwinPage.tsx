import { useMemo, useState } from "react";
import { useForm } from "react-hook-form";
import { Activity, Clock, Cpu, Gauge, Play, ShieldAlert } from "lucide-react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { toast } from "sonner";
import { KpiCard } from "@/components/common/KpiCard";
import { NoticeBanner } from "@/components/common/NoticeBanner";
import { PageHeader } from "@/components/common/PageHeader";
import { StatusBadge } from "@/components/common/StatusBadge";
import { LiveSimulationPanel } from "@/components/simulation/LiveSimulationPanel";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { buildMockSimulationCurve } from "@/services/mockOperationsInsights";

interface SimulationFormValues {
  arrivalSurgePct: number;
  dischargeDelayMins: number;
  reservedIcuBeds: number;
}

const TOOLTIP_STYLE = {
  borderRadius: "12px",
  border: "1px solid #e2e8f0",
  boxShadow: "0 8px 20px -4px rgba(15, 23, 42, 0.12)",
  fontSize: "12px",
};

export function DigitalTwinPage() {
  const [params, setParams] = useState<SimulationFormValues>({
    arrivalSurgePct: 25,
    dischargeDelayMins: 30,
    reservedIcuBeds: 2,
  });

  const {
    register,
    handleSubmit,
    formState: { errors },
  } = useForm<SimulationFormValues>({
    defaultValues: params,
  });

  const curve = useMemo(() => buildMockSimulationCurve(params), [params]);

  const summary = useMemo(() => {
    const peakOccupancy = Math.max(...curve.map((pt) => pt.scenarioOccupancyPct));
    const avgWait = Math.round(
      curve.reduce((sum, pt) => sum + pt.estimatedWaitMins, 0) / curve.length
    );
    const margin = Math.round((100 - peakOccupancy) * 10) / 10;
    return { peakOccupancy, avgWait, margin };
  }, [curve]);

  const onRunPreview = (values: SimulationFormValues) => {
    setParams(values);
    toast.info("Updated Digital Twin demo preview", {
      description: `Simulated +${values.arrivalSurgePct}% arrival surge (offline quick preview curve).`,
    });
  };

  return (
    <div className="space-y-6">
      <NoticeBanner lead="SYNTHETIC DIGITAL TWIN — NON-EXECUTABLE — NOT CLINICALLY VALIDATED.">
        SimPy jobs simulate synthetic operational trajectories asynchronously without modifying live
        hospital resources. The interactive curve below provides quick offline parameter previews.
      </NoticeBanner>

      <PageHeader
        title="Digital Twin"
        description="Asynchronous SimPy discrete-event simulation engine plus quick offline what-if occupancy previews."
        icon={Cpu}
        badges={
          <>
            <StatusBadge status="warning" label="SYNTHETIC DIGITAL TWIN" />
            <StatusBadge status="prototype" label="SimPy Async Engine Connected" />
          </>
        }
      />

      <LiveSimulationPanel />

      <div className="space-y-6 rounded-2xl border border-slate-200/80 bg-slate-50/60 p-5 sm:p-6">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Quick What-If Curve Sketch (Offline Client Preview)
            </h2>
            <p className="text-xs text-slate-500">
              Instant offline formula preview without waiting on SimPy. Use the Async SimPy Engine
              above for real discrete-event simulation runs.
            </p>
          </div>
          <StatusBadge status="coming_soon" label="Secondary · Offline Preview" />
        </div>

      <Card>
        <CardHeader>
          <CardTitle className="text-base font-semibold text-slate-900">
            Scenario Parameters (Mock Preview)
          </CardTitle>
        </CardHeader>
        <CardContent>
          <form
            onSubmit={handleSubmit(onRunPreview)}
            className="grid gap-4 sm:grid-cols-2 sm:items-end lg:grid-cols-4"
          >
            <label className="space-y-1.5 text-xs font-medium text-slate-600">
              <span>Arrival Surge (%)</span>
              <input
                type="number"
                {...register("arrivalSurgePct", {
                  valueAsNumber: true,
                  min: { value: 0, message: "Min 0%" },
                  max: { value: 100, message: "Max 100%" },
                })}
                className="h-10 w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-sm text-slate-900 transition focus:border-blue-600 focus:ring-2 focus:ring-blue-600/15 focus:outline-none"
              />
              {errors.arrivalSurgePct && (
                <span className="block text-xs text-rose-600">
                  {errors.arrivalSurgePct.message}
                </span>
              )}
            </label>

            <label className="space-y-1.5 text-xs font-medium text-slate-600">
              <span>Discharge Delay (min)</span>
              <input
                type="number"
                {...register("dischargeDelayMins", {
                  valueAsNumber: true,
                  min: { value: 0, message: "Min 0 min" },
                  max: { value: 240, message: "Max 240 min" },
                })}
                className="h-10 w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-sm text-slate-900 transition focus:border-blue-600 focus:ring-2 focus:ring-blue-600/15 focus:outline-none"
              />
              {errors.dischargeDelayMins && (
                <span className="block text-xs text-rose-600">
                  {errors.dischargeDelayMins.message}
                </span>
              )}
            </label>

            <label className="space-y-1.5 text-xs font-medium text-slate-600">
              <span>Reserved ICU Buffer Beds</span>
              <input
                type="number"
                {...register("reservedIcuBeds", {
                  valueAsNumber: true,
                  min: { value: 0, message: "Min 0" },
                  max: { value: 10, message: "Max 10" },
                })}
                className="h-10 w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-sm text-slate-900 transition focus:border-blue-600 focus:ring-2 focus:ring-blue-600/15 focus:outline-none"
              />
              {errors.reservedIcuBeds && (
                <span className="block text-xs text-rose-600">
                  {errors.reservedIcuBeds.message}
                </span>
              )}
            </label>

            <Button type="submit" className="h-10">
              <Play className="h-4 w-4" aria-hidden="true" />
              Run Demo Preview
            </Button>
          </form>
        </CardContent>
      </Card>

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <KpiCard
          title="Simulated Peak Occupancy"
          value={`${summary.peakOccupancy}%`}
          subtitle="DEMO DATA · Peak scenario load"
          icon={Gauge}
          tone={summary.peakOccupancy >= 85 ? "red" : "amber"}
        />
        <KpiCard
          title="Est. Avg Wait Time"
          value={`${summary.avgWait} min`}
          subtitle="DEMO DATA · Mock triage delay"
          icon={Clock}
          tone="blue"
        />
        <KpiCard
          title="Capacity Buffer Margin"
          value={`${summary.margin}%`}
          subtitle="DEMO DATA · Headroom at peak"
          icon={Activity}
          tone={summary.margin < 15 ? "red" : "green"}
        />
        <KpiCard
          title="ICU Reserve Buffer"
          value={`${params.reservedIcuBeds} beds`}
          subtitle="DEMO DATA · Scenario input"
          icon={ShieldAlert}
          tone="slate"
        />
      </div>

      <Card data-testid="digital-twin-chart">
        <CardHeader>
          <CardTitle className="text-base font-semibold text-slate-900">
            Baseline vs. Simulated Surge Occupancy (DEMO DATA)
          </CardTitle>
          <p className="text-xs text-slate-500">
            Mock hourly comparison for +{params.arrivalSurgePct}% arrivals and{" "}
            {params.dischargeDelayMins} min discharge delay.
          </p>
        </CardHeader>
        <CardContent>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height={270} minWidth={0}>
              <AreaChart data={curve}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                <XAxis dataKey="hour" tick={{ fontSize: 12, fill: "#475569" }} axisLine={false} tickLine={false} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 12, fill: "#64748b" }} axisLine={false} tickLine={false} />
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <Legend iconType="circle" wrapperStyle={{ fontSize: "12px" }} />
                <Area
                  type="monotone"
                  dataKey="baselineOccupancyPct"
                  name="Baseline Occupancy (%)"
                  stroke="#64748b"
                  fill="#e2e8f0"
                  strokeWidth={2}
                />
                <Area
                  type="monotone"
                  dataKey="scenarioOccupancyPct"
                  name="Scenario Occupancy (%)"
                  stroke="#1e3a8a"
                  fill="#bfdbfe"
                  strokeWidth={2.5}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </CardContent>
      </Card>
      </div>
    </div>
  );
}

