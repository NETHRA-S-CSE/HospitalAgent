import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { EmptyState } from "@/components/common/EmptyState";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import type { HospitalOverview } from "@/types/hospital";

interface ResourceOverviewChartProps {
  overview: HospitalOverview;
}

const BED_STATUS_COLORS = ["#10b981", "#1e3a8a", "#f59e0b", "#ef4444"];

const TOOLTIP_STYLE = {
  borderRadius: "12px",
  border: "1px solid #e2e8f0",
  boxShadow: "0 8px 20px -4px rgba(15, 23, 42, 0.12)",
  fontSize: "12px",
};

export function ResourceOverviewChart({ overview }: ResourceOverviewChartProps) {
  const bedDistributionData = [
    { name: "Available", value: overview.available_beds },
    { name: "Occupied", value: overview.occupied_beds },
    { name: "Reserved", value: overview.reserved_beds },
    { name: "Maintenance", value: overview.maintenance_beds },
  ];

  const resourceAvailabilityData = [
    {
      resource: "Beds",
      Available: overview.available_beds,
      Unavailable: Math.max(0, overview.total_beds - overview.available_beds),
    },
    {
      resource: "Staff",
      Available: overview.available_staff,
      Unavailable: Math.max(0, overview.total_staff - overview.available_staff),
    },
    {
      resource: "Equipment",
      Available: overview.available_equipment,
      Unavailable: Math.max(0, overview.total_equipment - overview.available_equipment),
    },
  ];

  const hasAnyData =
    overview.total_beds > 0 || overview.total_staff > 0 || overview.total_equipment > 0;

  if (!hasAnyData) {
    return (
      <EmptyState
        title="No resource telemetry available yet"
        description="Run the synthetic database seed script to populate bed, staff, and equipment distributions."
      />
    );
  }

  return (
    <div className="grid gap-4 lg:grid-cols-2" data-testid="resource-overview-charts">
      <Card>
        <CardHeader>
          <CardTitle className="text-base font-semibold text-slate-900">
            Bed Status Distribution
          </CardTitle>
          <p className="text-xs text-slate-500">
            Live breakdown of {overview.total_beds} total beds ({overview.bed_occupancy_rate_pct}%
            occupied)
          </p>
        </CardHeader>
        <CardContent>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height={240} minWidth={260}>
              <PieChart>
                <Pie
                  data={bedDistributionData}
                  dataKey="value"
                  nameKey="name"
                  cx="50%"
                  cy="50%"
                  innerRadius={52}
                  outerRadius={82}
                  paddingAngle={2}
                >
                  {bedDistributionData.map((entry, index) => (
                    <Cell
                      key={entry.name}
                      fill={BED_STATUS_COLORS[index % BED_STATUS_COLORS.length]}
                    />
                  ))}
                </Pie>
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <Legend iconType="circle" wrapperStyle={{ fontSize: "12px" }} />
              </PieChart>
            </ResponsiveContainer>
          </div>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle className="text-base font-semibold text-slate-900">
            Resource Availability Overview
          </CardTitle>
          <p className="text-xs text-slate-500">
            Available vs. occupied/allocated capacity across core hospital resources
          </p>
        </CardHeader>
        <CardContent>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height={240} minWidth={260}>
              <BarChart data={resourceAvailabilityData} barGap={6}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                <XAxis dataKey="resource" tick={{ fontSize: 12, fill: "#475569" }} axisLine={false} tickLine={false} />
                <YAxis allowDecimals={false} tick={{ fontSize: 12, fill: "#64748b" }} axisLine={false} tickLine={false} />
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <Legend iconType="circle" wrapperStyle={{ fontSize: "12px" }} />
                <Bar dataKey="Available" fill="#10b981" radius={[6, 6, 0, 0]} />
                <Bar dataKey="Unavailable" fill="#1e3a8a" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
