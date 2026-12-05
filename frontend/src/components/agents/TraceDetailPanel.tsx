import { CheckCircle2, Clock, FileText, ShieldCheck, Wrench } from "lucide-react";
import { EmptyState } from "@/components/common/EmptyState";
import { StatusBadge } from "@/components/common/StatusBadge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { formatLabel } from "@/lib/resourceUtils";
import type { AgentTraceRecord, SimulatedTraceStatus } from "@/types/agentActivity";

interface TraceDetailPanelProps {
  trace: AgentTraceRecord | null;
}

function mapTraceBadge(status: SimulatedTraceStatus) {
  switch (status) {
    case "completed":
      return "healthy";
    case "awaiting_approval":
      return "warning";
    case "running":
      return "prototype";
    case "flagged":
      return "critical";
  }
}

function mapTraceStatusLabel(status: SimulatedTraceStatus): string {
  switch (status) {
    case "running":
      return "Simulated Running";
    case "awaiting_approval":
      return "Awaiting Approval (Demo)";
    case "flagged":
      return "Demo Flagged";
    case "completed":
      return "Demo Completed";
  }
}

export function TraceDetailPanel({ trace }: TraceDetailPanelProps) {
  if (!trace) {
    return (
      <Card data-testid="trace-detail-panel">
        <CardHeader>
          <CardTitle className="text-base font-semibold text-slate-900">
            Trace Detail Inspector (Demo Fixture)
          </CardTitle>
        </CardHeader>
        <CardContent>
          <EmptyState
            title="Select a simulated trace to inspect"
            description="Choose any row in the trace table to view its mock explanation, simulated tool calls, policy references, and approval gate status."
          />
        </CardContent>
      </Card>
    );
  }

  return (
    <Card data-testid="trace-detail-panel">
      <CardHeader className="flex flex-col gap-2 border-b border-slate-100 pb-4 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <CardTitle className="text-base font-semibold text-slate-900">
              {trace.traceId} — {trace.agentName}
            </CardTitle>
            <StatusBadge
              status={mapTraceBadge(trace.status)}
              label={mapTraceStatusLabel(trace.status)}
            />
            <StatusBadge
              status={trace.humanApprovalRequired ? "warning" : "healthy"}
              label={
                trace.humanApprovalRequired
                  ? "Human Approval Required"
                  : "Advisory Only (No Mutation)"
              }
            />
          </div>
          <p className="mt-1 text-xs text-slate-500">
            {trace.simulatedTask} · {trace.timestamp} · {trace.durationMs} ms · Demo Fixture
          </p>
        </div>
      </CardHeader>

      <CardContent className="space-y-5 pt-4">
        <section className="rounded-lg border border-blue-100 bg-blue-50/70 p-3.5">
          <h4 className="flex items-center gap-1.5 text-xs font-semibold tracking-wide text-blue-950 uppercase">
            <FileText className="h-3.5 w-3.5" aria-hidden="true" />
            Action Explanation (Mock Fixture)
          </h4>
          <p className="mt-1.5 text-sm text-slate-800">{trace.actionExplanation}</p>
        </section>

        <div className="grid gap-4 lg:grid-cols-2">
          <section className="space-y-2">
            <h4 className="flex items-center gap-1.5 text-xs font-semibold tracking-wide text-slate-700 uppercase">
              <Wrench className="h-3.5 w-3.5" aria-hidden="true" />
              Simulated Tool Calls
            </h4>
            <div className="space-y-2">
              {trace.simulatedToolCalls.map((tool, index) => (
                <div
                  key={`${tool.toolName}-${index}`}
                  className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs"
                >
                  <p className="font-mono font-semibold text-slate-900">{tool.toolName}</p>
                  <p className="mt-1 text-slate-600">
                    <span className="font-medium text-slate-700">Input:</span>{" "}
                    {tool.inputSummary}
                  </p>
                  <p className="mt-0.5 text-slate-600">
                    <span className="font-medium text-slate-700">Mock Output:</span>{" "}
                    {tool.outputSummary}
                  </p>
                </div>
              ))}
            </div>
          </section>

          <section className="space-y-2">
            <h4 className="flex items-center gap-1.5 text-xs font-semibold tracking-wide text-slate-700 uppercase">
              <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />
              Simulated Policy References
            </h4>
            <div className="space-y-2">
              {trace.simulatedPolicyReferences.map((policy) => (
                <div
                  key={policy.policyId}
                  className="flex items-start justify-between gap-2 rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs"
                >
                  <div>
                    <p className="font-semibold text-slate-900">
                      {policy.policyId} — {policy.title}
                    </p>
                  </div>
                  <StatusBadge
                    status={
                      policy.outcome === "requires_human_approval" ? "warning" : "healthy"
                    }
                    label={formatLabel(policy.outcome)}
                  />
                </div>
              ))}
            </div>
          </section>
        </div>

        <section className="space-y-2">
          <h4 className="flex items-center gap-1.5 text-xs font-semibold tracking-wide text-slate-700 uppercase">
            <Clock className="h-3.5 w-3.5" aria-hidden="true" />
            Simulated Execution Steps
          </h4>
          <ol className="space-y-2">
            {trace.simulatedExecutionSteps.map((step) => (
              <li
                key={step.stepNumber}
                className="flex items-start gap-3 rounded-lg border border-slate-200 bg-white p-3 text-xs"
              >
                <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-blue-50 font-semibold text-blue-900">
                  {step.stepNumber}
                </span>
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <p className="font-semibold text-slate-900">{step.label}</p>
                    <StatusBadge
                      status={
                        step.status === "completed"
                          ? "healthy"
                          : step.status === "awaiting_approval"
                            ? "warning"
                            : "coming_soon"
                      }
                      label={formatLabel(step.status)}
                      icon={
                        step.status === "completed" ? (
                          <CheckCircle2 className="h-3 w-3" aria-hidden="true" />
                        ) : undefined
                      }
                    />
                  </div>
                  <p className="mt-1 text-slate-600">{step.detail}</p>
                </div>
              </li>
            ))}
          </ol>
        </section>
      </CardContent>
    </Card>
  );
}
