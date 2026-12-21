import { useState } from "react";
import { ArrowRight, Bot, Play, RefreshCw, ShieldCheck } from "lucide-react";
import { Link } from "react-router-dom";
import { StatusBadge, type OperationalStatus } from "@/components/common/StatusBadge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { useLiveAgentActivity, useRunAgentAnalysis } from "@/hooks/useAgentActivity";
import { formatLabel } from "@/lib/resourceUtils";
import { useAuthStore } from "@/store/authStore";
import type {
  AgentImplementationStatus,
  LiveAgentAnalyzeRequest,
  LiveAgentRunItem,
} from "@/types/agentActivity";

const DEPARTMENTS = ["ER", "ICU", "SURG", "MED", "PED"] as const;

function mapCapabilityBadge(status: AgentImplementationStatus): {
  status: OperationalStatus;
  label: string;
} {
  switch (status) {
    case "implemented":
      return { status: "healthy", label: "Implemented" };
    case "implemented_deterministic":
      return { status: "prototype", label: "Implemented (Deterministic)" };
    case "deferred_placeholder":
      return { status: "coming_soon", label: "Deferred Placeholder" };
  }
}

function mapOutcomeBadge(outcome: string): OperationalStatus {
  const lower = outcome.toLowerCase();
  if (lower === "no_shortage" || lower === "synthetic_plan_review") return "healthy";
  if (lower === "shortage_detected" || lower === "insufficient_data") return "warning";
  if (lower === "optimization_infeasible" || lower === "failed") return "critical";
  return "prototype";
}

export function LiveAgentAnalysisPanel() {
  const profile = useAuthStore((state) => state.profile);
  const canExecute = profile?.capabilities.can_submit_bed_requests ?? false;

  const activityQuery = useLiveAgentActivity(15, true);
  const analyzeMutation = useRunAgentAnalysis();

  const [departmentCode, setDepartmentCode] = useState<string>("ER");
  const [agentScope, setAgentScope] = useState<LiveAgentAnalyzeRequest["agent_scope"]>("both");
  const [eventType, setEventType] =
    useState<LiveAgentAnalyzeRequest["event_type"]>("resource_check");
  const [shift, setShift] = useState<LiveAgentAnalyzeRequest["shift"]>("day");
  const [forecastHours, setForecastHours] = useState<number>(24);
  const [description, setDescription] = useState<string>(
    "Synthetic department readiness & shortage check"
  );
  const [useGroq, setUseGroq] = useState<boolean>(false);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);

  const liveData = activityQuery.data;
  const runs: LiveAgentRunItem[] = liveData?.recent_runs ?? [];
  const activeRun =
    runs.find((item) => item.run_id === selectedRunId) ?? (runs.length > 0 ? runs[0] : null);

  const handleAnalyze = async (event: React.FormEvent) => {
    event.preventDefault();
    try {
      const res = await analyzeMutation.mutateAsync({
        department_code: departmentCode,
        agent_scope: agentScope,
        event_type: eventType,
        shift,
        forecast_hours: forecastHours,
        description,
        use_groq_reasoning: useGroq,
        include_policy_rag: true,
        policy_source: "synthetic_test_policy",
      });
      if (res.runs.length > 0) {
        setSelectedRunId(res.runs[0].run_id);
      }
    } catch {
      // Error state is captured cleanly by analyzeMutation.error for inline alert rendering.
    }
  };

  return (
    <Card data-testid="live-agent-execution-panel">
      <CardHeader className="flex flex-col gap-2 border-b border-slate-100 pb-4 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <CardTitle className="flex items-center gap-2 text-base font-semibold text-slate-900">
              <Bot className="h-4 w-4 text-blue-800" aria-hidden="true" />
              Live Multi-Agent Execution (Orchestrator &amp; 6 Agents)
            </CardTitle>
            <StatusBadge
              status={liveData?.groq_configured ? "healthy" : "prototype"}
              label={liveData?.groq_configured ? "Groq Key Ready" : "Deterministic Reasoning Mode"}
            />
          </div>
          <p className="mt-1 text-xs text-slate-500">
            Runs LangGraph HospitalOrchestrator across all 6 agents with live capacity, ML demand
            forecasts, OR-Tools optimization, and ChromaDB Policy RAG—staging proposals safely for
            human approval.
          </p>
        </div>
        <Button
          type="button"
          variant="outline"
          size="sm"
          onClick={() => void activityQuery.refetch()}
          disabled={activityQuery.isFetching}
        >
          <RefreshCw
            className={`h-3.5 w-3.5 ${activityQuery.isFetching ? "animate-spin" : ""}`}
            aria-hidden="true"
          />
          Refresh Live Runs
        </Button>
      </CardHeader>

      <CardContent className="space-y-5 pt-4">
        {activityQuery.isError && (
          <div className="rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-xs text-slate-600">
            Live backend agent activity endpoint unavailable (
            {activityQuery.error instanceof Error
              ? activityQuery.error.message
              : "backend offline"}
            ). Conceptual mock fixtures below remain active.
          </div>
        )}

        {liveData && (
          <>
            <div className="space-y-2">
              <p className="text-xs font-semibold tracking-wide text-slate-600 uppercase">
                Agent Module Capabilities
              </p>
              <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
                {liveData.capabilities.map((cap) => {
                  const badge = mapCapabilityBadge(cap.status);
                  return (
                    <div
                      key={cap.agent_key}
                      className="rounded-lg border border-slate-200 bg-slate-50/70 p-2.5 text-xs"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-1.5">
                        <span className="font-semibold text-slate-900">{cap.display_name}</span>
                        <StatusBadge status={badge.status} label={badge.label} />
                      </div>
                      <p className="mt-1 font-mono text-[11px] text-slate-500">
                        {cap.module_path}
                      </p>
                      <p className="mt-1 text-[11px] leading-snug text-slate-600">{cap.notes}</p>
                    </div>
                  );
                })}
              </div>
            </div>

            {canExecute ? (
              <form
                onSubmit={(e) => void handleAnalyze(e)}
                className="space-y-3 rounded-xl border border-blue-100 bg-blue-50/50 p-3.5"
              >
                <p className="text-xs font-semibold text-blue-950">
                  Run Implemented LangGraph Agent Analysis (Non-Executable · Synthetic Benchmark
                  Policy)
                </p>
                <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
                  <label className="space-y-1 text-xs font-medium text-slate-700">
                    <span>Department</span>
                    <select
                      aria-label="Agent Department"
                      value={departmentCode}
                      onChange={(e) => setDepartmentCode(e.target.value)}
                      className="h-9 w-full rounded-lg border border-slate-200 bg-white px-2.5 text-xs text-slate-900"
                    >
                      {DEPARTMENTS.map((dept) => (
                        <option key={dept} value={dept}>
                          {dept}
                        </option>
                      ))}
                    </select>
                  </label>

                  <label className="space-y-1 text-xs font-medium text-slate-700">
                    <span>Agent Scope</span>
                    <select
                      aria-label="Agent Scope"
                      value={agentScope}
                      onChange={(e) =>
                        setAgentScope(e.target.value as LiveAgentAnalyzeRequest["agent_scope"])
                      }
                      className="h-9 w-full rounded-lg border border-slate-200 bg-white px-2.5 text-xs text-slate-900"
                    >
                      <option value="both">Bed + Staff Agents</option>
                      <option value="orchestrator">Hospital Orchestrator (Auto-Route)</option>
                      <option value="bed_agent">Bed Agent Only</option>
                      <option value="staff_agent">Staff Agent Only</option>
                      <option value="emergency_agent">Emergency Agent</option>
                      <option value="inventory_agent">Inventory Agent (SKU Pool)</option>
                      <option value="equipment_agent">Equipment Agent</option>
                      <option value="patient_flow_agent">Patient Flow Agent</option>
                    </select>
                  </label>

                  <label className="space-y-1 text-xs font-medium text-slate-700">
                    <span>Event Type</span>
                    <select
                      aria-label="Agent Event Type"
                      value={eventType}
                      onChange={(e) =>
                        setEventType(e.target.value as LiveAgentAnalyzeRequest["event_type"])
                      }
                      className="h-9 w-full rounded-lg border border-slate-200 bg-white px-2.5 text-xs text-slate-900"
                    >
                      <option value="resource_check">Resource Check</option>
                      <option value="emergency_surge">Emergency Surge</option>
                      <option value="bed_shortage">Bed Shortage</option>
                      <option value="staff_shortage">Staff Shortage</option>
                      <option value="inventory_alert">Inventory Alert (3d Pool)</option>
                      <option value="equipment_alert">Equipment Alert</option>
                      <option value="patient_flow_alert">Patient Flow Alert</option>
                    </select>
                  </label>

                  <label className="space-y-1 text-xs font-medium text-slate-700">
                    <span>Shift (Staff Agent)</span>
                    <select
                      aria-label="Agent Shift"
                      value={shift}
                      onChange={(e) =>
                        setShift(e.target.value as LiveAgentAnalyzeRequest["shift"])
                      }
                      className="h-9 w-full rounded-lg border border-slate-200 bg-white px-2.5 text-xs text-slate-900"
                    >
                      <option value="day">Day</option>
                      <option value="evening">Evening</option>
                      <option value="night">Night</option>
                    </select>
                  </label>

                  <label className="space-y-1 text-xs font-medium text-slate-700">
                    <span>Horizon (Hours)</span>
                    <select
                      aria-label="Agent Forecast Hours"
                      value={forecastHours}
                      onChange={(e) => setForecastHours(Number(e.target.value))}
                      className="h-9 w-full rounded-lg border border-slate-200 bg-white px-2.5 text-xs text-slate-900"
                    >
                      <option value={8}>8h (Staff + Bed)</option>
                      <option value={24}>24h (Staff + Bed)</option>
                      <option value={6}>6h (Bed Only)</option>
                      <option value={12}>12h (Bed Only)</option>
                    </select>
                  </label>
                </div>

                <div className="flex flex-col gap-3 sm:flex-row sm:items-center">
                  <input
                    type="text"
                    aria-label="Analysis Context"
                    value={description}
                    onChange={(e) => setDescription(e.target.value)}
                    placeholder="Operational event summary for audit log"
                    className="h-9 flex-1 rounded-lg border border-slate-200 bg-white px-3 text-xs text-slate-900"
                  />
                  <label className="flex items-center gap-1.5 text-xs text-slate-700">
                    <input
                      type="checkbox"
                      checked={useGroq}
                      onChange={(e) => setUseGroq(e.target.checked)}
                    />
                    Use Groq Reasoning (if configured)
                  </label>
                  <Button type="submit" size="sm" disabled={analyzeMutation.isPending}>
                    <Play className="h-3.5 w-3.5" aria-hidden="true" />
                    {analyzeMutation.isPending ? "Running Agents…" : "Run Live Agent Analysis"}
                  </Button>
                </div>

                {analyzeMutation.isError && (
                  <div
                    role="alert"
                    className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-900"
                  >
                    {analyzeMutation.error instanceof Error
                      ? analyzeMutation.error.message
                      : "Agent analysis failed"}
                  </div>
                )}

                {analyzeMutation.data && (
                  <div className="space-y-2">
                    <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-emerald-200 bg-emerald-50/70 px-3 py-2 text-xs text-emerald-950">
                      <span>
                        Completed event{" "}
                        <span className="font-mono font-semibold">
                          {analyzeMutation.data.event_id}
                        </span>{" "}
                        ({analyzeMutation.data.runs.length} agent run(s) recorded
                        {analyzeMutation.data.disposition
                          ? ` · disposition: ${analyzeMutation.data.disposition}`
                          : ""}
                        · staged safely without auto-execution).
                      </span>
                      {analyzeMutation.data.staged_approval_ids.length > 0 && (
                        <Link
                          to="/approvals"
                          className="inline-flex items-center gap-1 font-semibold text-blue-800 hover:underline"
                        >
                          Review{" "}
                          {analyzeMutation.data.staged_approval_ids
                            .map((id) => `Approval #${id}`)
                            .join(", ")}{" "}
                          in Approval Center
                          <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
                        </Link>
                      )}
                    </div>

                    {analyzeMutation.data.policy_explanation && (
                      <div
                        data-testid="policy-rag-citations"
                        className="rounded-lg border border-blue-200 bg-white px-3 py-2.5 text-xs text-slate-700"
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span className="font-semibold text-blue-950">
                            Policy RAG Grounded Citations
                          </span>
                          <span className="font-mono text-[11px] text-slate-500">
                            {analyzeMutation.data.policy_explanation.reasoning ?? "retrieved"} ·{" "}
                            {analyzeMutation.data.policy_explanation.encoder_mode ?? "minilm_local"}
                          </span>
                        </div>
                        <ul className="mt-1.5 space-y-1">
                          {(analyzeMutation.data.policy_explanation.results ?? []).map(
                            (resItem, idx) => (
                              <li key={idx} className="text-[11px] text-slate-600">
                                <span className="font-semibold text-slate-800">
                                  {resItem.request?.domain ?? "policy"}
                                </span>
                                :{" "}
                                {resItem.evidence && resItem.evidence.length > 0
                                  ? resItem.evidence
                                      .map(
                                        (ev) =>
                                          ev.citation ||
                                          ev.chunk?.section ||
                                          ev.chunk?.source ||
                                          "policy excerpt"
                                      )
                                      .join(" · ")
                                  : resItem.outcome ?? "no_relevant_policy"}
                              </li>
                            )
                          )}
                        </ul>
                      </div>
                    )}
                  </div>
                )}
              </form>
            ) : (
              <div className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-600">
                Read-only viewer role: coordinators, operations managers, and admins can trigger live
                Bed/Staff agent analyses.
              </div>
            )}

            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <p className="text-xs font-semibold tracking-wide text-slate-600 uppercase">
                  Recent Live Agent Runs ({runs.length})
                </p>
                {activeRun?.approval_action_id && (
                  <Link
                    to="/approvals"
                    className="inline-flex items-center gap-1 text-xs font-medium text-blue-800 hover:underline"
                  >
                    <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />
                    Staged Approval #{activeRun.approval_action_id} (Non-Executable)
                  </Link>
                )}
              </div>

              {runs.length === 0 ? (
                <p className="rounded-lg border border-dashed border-slate-200 px-3 py-4 text-center text-xs text-slate-500">
                  No persisted agent runs recorded yet. Trigger an analysis above to inspect live
                  LangGraph findings and trace steps.
                </p>
              ) : (
                <div className="grid gap-3 lg:grid-cols-2">
                  <ul className="space-y-1.5">
                    {runs.map((run) => {
                      const isSelected = activeRun?.run_id === run.run_id;
                      return (
                        <li key={run.run_id}>
                          <button
                            type="button"
                            onClick={() => setSelectedRunId(run.run_id)}
                            className={`w-full rounded-lg border px-3 py-2 text-left text-xs transition ${
                              isSelected
                                ? "border-blue-600 bg-blue-50/70"
                                : "border-slate-200 bg-white hover:border-slate-300"
                            }`}
                          >
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <span className="font-semibold text-slate-900">
                                {formatLabel(run.agent_name)} · {run.department_code}
                              </span>
                              <StatusBadge
                                status={mapOutcomeBadge(run.outcome)}
                                label={formatLabel(run.outcome)}
                              />
                            </div>
                            <p className="mt-0.5 font-mono text-[11px] text-slate-500">
                              {run.run_id} · {run.traces.length} trace(s)
                              {run.approval_action_id
                                ? ` · Staged Approval #${run.approval_action_id}`
                                : ""}
                            </p>
                          </button>
                        </li>
                      );
                    })}
                  </ul>

                  {activeRun && (
                    <div className="space-y-2 rounded-lg border border-slate-200 bg-slate-50/70 p-3 text-xs">
                      <p className="font-semibold text-slate-900">
                        Run Detail: {formatLabel(activeRun.agent_name)} ({activeRun.department_code})
                      </p>
                      {activeRun.findings[0]?.summary && (
                        <p className="rounded border border-slate-200 bg-white p-2 text-slate-800">
                          {activeRun.findings[0].summary}
                        </p>
                      )}
                      <div className="space-y-1">
                        <p className="font-semibold text-slate-700">LangGraph Trace Steps</p>
                        <ol className="space-y-1">
                          {activeRun.traces.map((trace, idx) => (
                            <li
                              key={trace.trace_id ?? idx}
                              className="rounded border border-slate-200 bg-white px-2 py-1 text-[11px] text-slate-700"
                            >
                              <span className="font-mono font-semibold text-slate-900">
                                {trace.activity ?? "step"}
                              </span>
                              : {trace.message}
                            </li>
                          ))}
                        </ol>
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          </>
        )}
      </CardContent>
    </Card>
  );
}
