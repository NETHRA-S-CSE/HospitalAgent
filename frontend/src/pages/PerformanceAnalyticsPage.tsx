import { BarChart3, CheckCircle2, Clock, ShieldCheck, TrendingUp } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { ErrorState } from "@/components/common/ErrorState";
import { KpiCard } from "@/components/common/KpiCard";
import { LoadingState } from "@/components/common/LoadingState";
import { NoticeBanner } from "@/components/common/NoticeBanner";
import { PageHeader } from "@/components/common/PageHeader";
import { StatusBadge } from "@/components/common/StatusBadge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { useOperationsInsights } from "@/hooks/useOperationsInsights";

const TOOLTIP_STYLE = {
  borderRadius: "12px",
  border: "1px solid #e2e8f0",
  boxShadow: "0 8px 20px -4px rgba(15, 23, 42, 0.12)",
  fontSize: "12px",
};

export function PerformanceAnalyticsPage() {
  const { data, isLoading, error, refetch } = useOperationsInsights();

  return (
    <div className="space-y-6">
      <NoticeBanner lead="DEMO MODE — MOCK FIXTURES — XGBOOST & OR-TOOLS PENDING MEMBER 2.">
        Charts below use synthetic fixture data until Member 2 evaluation pipelines are integrated.
      </NoticeBanner>

      <PageHeader
        title="Performance Analytics"
        description="Forecasting accuracy previews and optimization vs. baseline comparisons using isolated mock fixtures."
        icon={BarChart3}
        badges={
          <>
            <StatusBadge status="warning" label="DEMO DATA" />
            <StatusBadge status="prototype" label="ML Evaluation Pending Member 2" />
          </>
        }
      />

      {isLoading && <LoadingState label="Loading analytics fixtures" count={4} />}
      {!isLoading && error && (
        <ErrorState message={error.message} onRetry={() => void refetch()} />
      )}

      {!isLoading && !error && data && (
        <>
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <KpiCard
              title="Forecast Fit (Demo)"
              value="93.4%"
              subtitle="DEMO DATA · Target XGBoost benchmark"
              icon={TrendingUp}
              tone="blue"
            />
            <KpiCard
              title="Est. Wait Reduction"
              value="-32.6%"
              subtitle="DEMO DATA · vs static baseline"
              icon={Clock}
              tone="green"
            />
            <KpiCard
              title="Turnaround Gain"
              value="-19 min"
              subtitle="DEMO DATA · OR-Tools scenario"
              icon={CheckCircle2}
              tone="green"
            />
            <KpiCard
              title="Constraint Compliance"
              value="100%"
              subtitle="DEMO DATA · Policy RAG & OR-Tools"
              icon={ShieldCheck}
              tone="slate"
            />
          </div>

          <div className="grid gap-4 lg:grid-cols-2" data-testid="analytics-charts">
            <Card>
              <CardHeader>
                <CardTitle className="text-base font-semibold text-slate-900">
                  7-Day Bed Demand Forecast vs. Synthetic Actuals (DEMO DATA)
                </CardTitle>
                <p className="text-xs text-slate-500">
                  Illustrative fixture comparing daily occupied beds and forecast curve.
                </p>
              </CardHeader>
              <CardContent>
                <div className="h-64 w-full">
                  <ResponsiveContainer width="100%" height={240} minWidth={0}>
                    <LineChart data={data.forecastSeries}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                      <XAxis dataKey="day" tick={{ fontSize: 12, fill: "#475569" }} axisLine={false} tickLine={false} />
                      <YAxis tick={{ fontSize: 12, fill: "#64748b" }} axisLine={false} tickLine={false} />
                      <Tooltip contentStyle={TOOLTIP_STYLE} />
                      <Legend iconType="circle" wrapperStyle={{ fontSize: "12px" }} />
                      <Line
                        type="monotone"
                        dataKey="syntheticActualBeds"
                        name="Synthetic Actuals"
                        stroke="#1e3a8a"
                        strokeWidth={2.5}
                      />
                      <Line
                        type="monotone"
                        dataKey="mockForecastBeds"
                        name="Mock Forecast"
                        stroke="#10b981"
                        strokeWidth={2.5}
                        strokeDasharray="4 4"
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle className="text-base font-semibold text-slate-900">
                  Baseline vs. Optimization Demo Comparison (DEMO DATA)
                </CardTitle>
                <p className="text-xs text-slate-500">
                  Lower values indicate reduced wait times, turnaround, and overtime shifts.
                </p>
              </CardHeader>
              <CardContent>
                <div className="h-64 w-full">
                  <ResponsiveContainer width="100%" height={240} minWidth={0}>
                    <BarChart data={data.optimizationComparisons} barGap={6}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" vertical={false} />
                      <XAxis dataKey="metric" tick={{ fontSize: 11, fill: "#475569" }} axisLine={false} tickLine={false} />
                      <YAxis tick={{ fontSize: 12, fill: "#64748b" }} axisLine={false} tickLine={false} />
                      <Tooltip contentStyle={TOOLTIP_STYLE} />
                      <Legend iconType="circle" wrapperStyle={{ fontSize: "12px" }} />
                      <Bar dataKey="baseline" name="Static Baseline" fill="#94a3b8" radius={[8, 8, 0, 0]} />
                      <Bar dataKey="optimizedDemo" name="Optimized (Demo)" fill="#2563eb" radius={[8, 8, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </CardContent>
            </Card>
          </div>
        </>
      )}
    </div>
  );
}

