import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Cpu, Play, RefreshCw } from "lucide-react";
import { StatusBadge, type OperationalStatus } from "@/components/common/StatusBadge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { formatLabel } from "@/lib/resourceUtils";
import {
  fetchSimulationCatalog,
  fetchSimulationJob,
  runSimulationJob,
} from "@/services/api";
import { useAuthStore } from "@/store/authStore";
import type { SimulationJobResponse, SimulationRunPayload } from "@/types/simulation";

function mapJobStatusBadge(status: SimulationJobResponse["status"]): OperationalStatus {
  switch (status) {
    case "completed":
      return "healthy";
    case "queued":
    case "running":
      return "prototype";
    case "failed":
      return "critical";
  }
}

export function LiveSimulationPanel() {
  const profile = useAuthStore((state) => state.profile);
  const canExecute = profile?.capabilities.can_submit_bed_requests ?? false;
  const queryClient = useQueryClient();

  const [scenarioName, setScenarioName] = useState("emergency_surge");
  const [strategy, setStrategy] =
    useState<SimulationRunPayload["allocation_strategy"]>("optimized");
  const [durationHours, setDurationHours] = useState(6);
  const [snapshotSource, setSnapshotSource] =
    useState<SimulationRunPayload["snapshot_source"]>("postgresql");
  const [arrivalMultiplier, setArrivalMultiplier] = useState(1.0);
  const [compareStrategies, setCompareStrategies] = useState(false);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);

  const catalogQuery = useQuery({
    queryKey: ["simulation-catalog"],
    queryFn: () => fetchSimulationCatalog(15),
    retry: false,
  });

  const activeJobQuery = useQuery({
    queryKey: ["simulation-job", activeJobId],
    queryFn: () => fetchSimulationJob(activeJobId!),
    enabled: Boolean(activeJobId),
    retry: false,
    refetchInterval: (query) => {
      const status = query.state.data?.status;
      return status === "queued" || status === "running" ? 1000 : false;
    },
  });

  const runMutation = useMutation({
    mutationFn: (payload: SimulationRunPayload) => runSimulationJob(payload),
    onSuccess: async (job) => {
      setActiveJobId(job.job_id);
      await queryClient.invalidateQueries({ queryKey: ["simulation-catalog"] });
    },
  });

  const catalog = catalogQuery.data;
  const recentJobs = catalog?.recent_jobs ?? [];
  const selectedJob =
    activeJobQuery.data ??
    recentJobs.find((item) => item.job_id === activeJobId) ??
    (recentJobs.length > 0 ? recentJobs[0] : null);

  const handleLaunchSimulation = async (event: React.FormEvent) => {
    event.preventDefault();
    try {
      await runMutation.mutateAsync({
        scenario_name: scenarioName,
        duration_hours: durationHours,
        allocation_strategy: strategy,
        compare_strategies: compareStrategies,
        snapshot_source: snapshotSource,
        random_seed: 42,
        arrival_rate_multiplier: arrivalMultiplier,
        allow_cross_dept_transfers: false,
        policy_source: "synthetic_test_policy",
      });
    } catch {
      // Inline alert renders runMutation.error
    }
  };

  return (
    <Card data-testid="live-simulation-panel">
      <CardHeader className="flex flex-col gap-2 border-b border-slate-100 pb-4 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <CardTitle className="flex items-center gap-2 text-base font-semibold text-slate-900">
              <Cpu className="h-4 w-4 text-blue-800" aria-hidden="true" />
              Async Discrete-Event Digital Twin (SimPy)
            </CardTitle>
            <StatusBadge status="warning" label="SYNTHETIC · NON-EXECUTABLE" />
            <StatusBadge status="prototype" label="Not Clinically Validated" />
          </div>
          <p className="mt-1 text-xs text-slate-500">
            Runs discrete-event SimPy simulations asynchronously against live hospital capacity or
            a 130-bed synthetic benchmark without modifying operational records.
          </p>
        </div>
        <Button
          type="button"
          variant="outline"
          size="sm"
          onClick={() => {
            void catalogQuery.refetch();
            if (activeJobId) void activeJobQuery.refetch();
          }}
          disabled={catalogQuery.isFetching || activeJobQuery.isFetching}
        >
          <RefreshCw
            className={`h-3.5 w-3.5 ${
              catalogQuery.isFetching || activeJobQuery.isFetching ? "animate-spin" : ""
            }`}
            aria-hidden="true"
          />
          Refresh Jobs
        </Button>
      </CardHeader>

      <CardContent className="space-y-4 pt-4">
        {catalogQuery.isError && (
          <div className="rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-xs text-slate-600">
            Live SimPy simulation endpoint unavailable (
            {catalogQuery.error instanceof Error ? catalogQuery.error.message : "offline"}). Demo
            preview curve below remains interactive.
          </div>
        )}

        {catalog && (
          <>
            {canExecute ? (
              <form
                onSubmit={(e) => void handleLaunchSimulation(e)}
                className="space-y-3 rounded-xl border border-blue-100 bg-blue-50/50 p-3.5"
              >
                <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
                  <label className="space-y-1 text-xs font-medium text-slate-700">
                    <span>SimPy Scenario</span>
                    <select
                      aria-label="SimPy Scenario"
                      value={scenarioName}
                      onChange={(e) => setScenarioName(e.target.value)}
                      className="h-9 w-full rounded-lg border border-slate-200 bg-white px-2.5 text-xs text-slate-900"
                    >
                      {catalog.scenarios.map((scen) => (
                        <option key={scen.scenario_id} value={scen.scenario_name}>
                          {scen.scenario_id}: {formatLabel(scen.scenario_name)}
                        </option>
                      ))}
                    </select>
                  </label>

                  <label className="space-y-1 text-xs font-medium text-slate-700">
                    <span>Allocation Strategy</span>
                    <select
                      aria-label="Allocation Strategy"
                      value={strategy}
                      onChange={(e) =>
                        setStrategy(e.target.value as SimulationRunPayload["allocation_strategy"])
                      }
                      className="h-9 w-full rounded-lg border border-slate-200 bg-white px-2.5 text-xs text-slate-900"
                    >
                      <option value="optimized">OR-Tools Optimized</option>
                      <option value="rule_based">Rule-Based Baseline</option>
                      <option value="forecast_assisted">Forecast-Assisted</option>
                    </select>
                  </label>

                  <label className="space-y-1 text-xs font-medium text-slate-700">
                    <span>Horizon (Hours)</span>
                    <select
                      aria-label="Simulation Horizon"
                      value={durationHours}
                      onChange={(e) => setDurationHours(Number(e.target.value))}
                      className="h-9 w-full rounded-lg border border-slate-200 bg-white px-2.5 text-xs text-slate-900"
                    >
                      <option value={4}>4 Hours</option>
                      <option value={6}>6 Hours</option>
                      <option value={12}>12 Hours</option>
                      <option value={24}>24 Hours</option>
                    </select>
                  </label>

                  <label className="space-y-1 text-xs font-medium text-slate-700">
                    <span>Snapshot Source</span>
                    <select
                      aria-label="Snapshot Source"
                      value={snapshotSource}
                      onChange={(e) =>
                        setSnapshotSource(
                          e.target.value as SimulationRunPayload["snapshot_source"]
                        )
                      }
                      className="h-9 w-full rounded-lg border border-slate-200 bg-white px-2.5 text-xs text-slate-900"
                    >
                      <option value="postgresql">Live Hospital Capacity</option>
                      <option value="synthetic_dataset">130-Bed Synthetic Benchmark</option>
                    </select>
                  </label>

                  <label className="space-y-1 text-xs font-medium text-slate-700">
                    <span>Arrival Multiplier</span>
                    <select
                      aria-label="Arrival Multiplier"
                      value={arrivalMultiplier}
                      onChange={(e) => setArrivalMultiplier(Number(e.target.value))}
                      className="h-9 w-full rounded-lg border border-slate-200 bg-white px-2.5 text-xs text-slate-900"
                    >
                      <option value={1}>1.0x (Scenario Default)</option>
                      <option value={1.25}>1.25x Surge</option>
                      <option value={1.5}>1.5x Surge</option>
                      <option value={2}>2.0x Surge</option>
                    </select>
                  </label>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-3">
                  <label className="flex items-center gap-2 text-xs text-slate-700">
                    <input
                      type="checkbox"
                      checked={compareStrategies}
                      onChange={(e) => setCompareStrategies(e.target.checked)}
                    />
                    Compare Rule-Based vs. Optimized on identical exogenous trace
                  </label>
                  <Button type="submit" size="sm" disabled={runMutation.isPending}>
                    <Play className="h-3.5 w-3.5" aria-hidden="true" />
                    {runMutation.isPending ? "Queuing Job…" : "Run Async SimPy Simulation"}
                  </Button>
                </div>

                {runMutation.isError && (
                  <div
                    role="alert"
                    className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-900"
                  >
                    {runMutation.error instanceof Error
                      ? runMutation.error.message
                      : "Failed to queue simulation job"}
                  </div>
                )}
              </form>
            ) : (
              <div className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-600">
                Read-only viewer role: coordinators, operations managers, and admins can launch async
                SimPy simulations.
              </div>
            )}

            {selectedJob && (
              <div className="space-y-3 rounded-xl border border-slate-200 bg-slate-50/70 p-3.5 text-xs">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-mono font-bold text-slate-900">{selectedJob.job_id}</span>
                    <span className="font-medium text-slate-700">
                      {formatLabel(selectedJob.scenario_name)} ·{" "}
                      {formatLabel(selectedJob.allocation_strategy)}
                    </span>
                    <StatusBadge
                      status={mapJobStatusBadge(selectedJob.status)}
                      label={formatLabel(selectedJob.status)}
                    />
                  </div>
                  <span className="text-[11px] text-slate-500">
                    Source: {selectedJob.snapshot_source} · Executable: false
                  </span>
                </div>

                {selectedJob.error_message && (
                  <p className="rounded border border-rose-200 bg-rose-50 px-2.5 py-1.5 text-rose-900">
                    {selectedJob.error_message}
                  </p>
                )}

                {selectedJob.result && (
                  <div className="space-y-3">
                    <div className="grid gap-2 sm:grid-cols-3 lg:grid-cols-6">
                      <div className="rounded-lg border border-slate-200 bg-white p-2.5">
                        <p className="text-[11px] text-slate-500">Incoming Requests</p>
                        <p className="text-sm font-bold text-slate-900">
                          {selectedJob.result.metrics.total_incoming_requests}
                        </p>
                      </div>
                      <div className="rounded-lg border border-slate-200 bg-white p-2.5">
                        <p className="text-[11px] text-slate-500">Admitted</p>
                        <p className="text-sm font-bold text-slate-900">
                          {selectedJob.result.metrics.admitted_patients}
                        </p>
                      </div>
                      <div className="rounded-lg border border-slate-200 bg-white p-2.5">
                        <p className="text-[11px] text-slate-500">Fulfillment Rate</p>
                        <p className="text-sm font-bold text-slate-900">
                          {Math.round(selectedJob.result.metrics.admission_fulfillment_rate * 100)}%
                        </p>
                      </div>
                      <div className="rounded-lg border border-slate-200 bg-white p-2.5">
                        <p className="text-[11px] text-slate-500">Bed Utilization</p>
                        <p className="text-sm font-bold text-slate-900">
                          {selectedJob.result.metrics.time_weighted_bed_utilization_pct.toFixed(1)}%
                        </p>
                      </div>
                      <div className="rounded-lg border border-slate-200 bg-white p-2.5">
                        <p className="text-[11px] text-slate-500">Mean Wait (min)</p>
                        <p className="text-sm font-bold text-slate-900">
                          {selectedJob.result.metrics.mean_admitted_waiting_time_mins !== null
                            ? selectedJob.result.metrics.mean_admitted_waiting_time_mins.toFixed(1)
                            : "—"}
                        </p>
                      </div>
                      <div className="rounded-lg border border-slate-200 bg-white p-2.5">
                        <p className="text-[11px] text-slate-500">Sim Runtime</p>
                        <p className="text-sm font-bold text-slate-900">
                          {selectedJob.result.execution_time_ms.toFixed(0)} ms
                        </p>
                      </div>
                    </div>

                    {selectedJob.result.rule_based_baseline && (
                      <div className="rounded-lg border border-blue-200 bg-blue-50/70 px-3 py-2 text-[11px] text-blue-950">
                        Paired Strategy Comparison — Rule-Based Admitted:{" "}
                        <strong>
                          {selectedJob.result.rule_based_baseline.metrics.admitted_patients}
                        </strong>{" "}
                        ({Math.round(
                          selectedJob.result.rule_based_baseline.metrics
                            .admission_fulfillment_rate * 100
                        )}
                        %) vs. Optimized Admitted:{" "}
                        <strong>{selectedJob.result.metrics.admitted_patients}</strong> (
                        {Math.round(
                          selectedJob.result.metrics.admission_fulfillment_rate * 100
                        )}
                        %).
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}
          </>
        )}
      </CardContent>
    </Card>
  );
}

