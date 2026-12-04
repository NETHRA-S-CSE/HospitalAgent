import { useMemo, useState } from "react";
import { Activity, Bot, ClipboardCheck, RefreshCw, ShieldCheck } from "lucide-react";
import { AgentFlowGraph } from "@/components/agents/AgentFlowGraph";
import { TraceDetailPanel } from "@/components/agents/TraceDetailPanel";
import { EmptyState } from "@/components/common/EmptyState";
import { ErrorState } from "@/components/common/ErrorState";
import { KpiCard } from "@/components/common/KpiCard";
import { LoadingState } from "@/components/common/LoadingState";
import { PageHeader } from "@/components/common/PageHeader";
import { ResourceFilterBar } from "@/components/common/ResourceFilterBar";
import { StatusBadge, type OperationalStatus } from "@/components/common/StatusBadge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { useAgentActivity } from "@/hooks/useAgentActivity";
import { formatLabel } from "@/lib/resourceUtils";
import { cn } from "@/lib/utils";
import type {
  AgentTraceRecord,
  SimulatedAgentStatus,
  SimulatedTraceStatus,
} from "@/types/agentActivity";

const TRACE_STATUS_OPTIONS = [
  { value: "awaiting_approval", label: "Awaiting Approval" },
  { value: "running", label: "Running" },
  { value: "flagged", label: "Flagged" },
  { value: "completed", label: "Completed" },
];

const APPROVAL_FILTER_OPTIONS = [
  { value: "required", label: "Approval Required" },
  { value: "advisory", label: "Advisory Only" },
];

function mapAgentStatusBadge(status: SimulatedAgentStatus): OperationalStatus {
  switch (status) {
    case "completed":
      return "healthy";
    case "active":
      return "prototype";
    case "awaiting_approval":
      return "warning";
    case "idle":
      return "coming_soon";
  }
}

function mapTraceStatusBadge(status: SimulatedTraceStatus): OperationalStatus {
  switch (status) {
    case "completed":
      return "healthy";
    case "running":
      return "prototype";
    case "awaiting_approval":
      return "warning";
    case "flagged":
      return "critical";
  }
}

export function AgentActivityMonitorPage() {
  const { data, isLoading, isFetching, error, refetch } = useAgentActivity();
  const [search, setSearch] = useState("");
  const [selectedAgentId, setSelectedAgentId] = useState<string | null>(null);
  const [statusFilter, setStatusFilter] = useState("ALL");
  const [approvalFilter, setApprovalFilter] = useState("ALL");
  const [selectedTraceId, setSelectedTraceId] = useState<string | null>(null);

  const agents = data?.agents ?? [];
  const traces = data?.traces ?? [];

  const agentOptions = useMemo(
    () => agents.map((agent) => ({ value: agent.id, label: agent.name })),
    [agents]
  );

  const metrics = useMemo(() => {
    const policyChecks = traces.reduce(
      (sum, trace) => sum + trace.simulatedPolicyReferences.length,
      0
    );
    const gatedProposals = traces.filter((trace) => trace.humanApprovalRequired).length;
    return {
      conceptualAgents: agents.length,
      traceRuns: traces.length,
      policyChecks,
      gatedProposals,
    };
  }, [agents, traces]);

  const filteredTraces = useMemo(() => {
    const query = search.trim().toLowerCase();
    return traces.filter((trace) => {
      const matchesSearch =
        !query ||
        trace.traceId.toLowerCase().includes(query) ||
        trace.agentName.toLowerCase().includes(query) ||
        trace.simulatedTask.toLowerCase().includes(query);
      const matchesAgent = !selectedAgentId || trace.agentId === selectedAgentId;
      const matchesStatus = statusFilter === "ALL" || trace.status === statusFilter;
      const matchesApproval =
        approvalFilter === "ALL" ||
        (approvalFilter === "required" && trace.humanApprovalRequired) ||
        (approvalFilter === "advisory" && !trace.humanApprovalRequired);
      return matchesSearch && matchesAgent && matchesStatus && matchesApproval;
    });
  }, [traces, search, selectedAgentId, statusFilter, approvalFilter]);

  const activeTrace: AgentTraceRecord | null = useMemo(() => {
    if (filteredTraces.length === 0) return null;
    if (selectedTraceId) {
      const match = filteredTraces.find((trace) => trace.traceId === selectedTraceId);
      if (match) return match;
    }
    return filteredTraces[0];
  }, [filteredTraces, selectedTraceId]);

  const resetFilters = () => {
    setSearch("");
    setSelectedAgentId(null);
    setStatusFilter("ALL");
    setApprovalFilter("ALL");
  };

  return (
    <div className="space-y-6">
      <div
        role="note"
        className="rounded-xl border border-amber-300 bg-amber-50 px-4 py-3 text-xs font-semibold text-amber-950"
      >
        DEMO MODE — MOCK FIXTURES — NOT REAL AGENT EXECUTION. Simulated conceptual data only;
        Member 1 LangGraph orchestrator and Groq LLM calls are not connected.
      </div>

      <PageHeader
        title="Agent Activity Monitor"
        description="Conceptual multi-agent orchestration and simulated trace viewer using isolated mock fixtures."
        icon={Bot}
        badges={
          <>
            <StatusBadge status="warning" label="DEMO DATA" />
            <StatusBadge status="prototype" label="Mock Fixtures" />
          </>
        }
        actions={
          <Button variant="outline" onClick={() => void refetch()} disabled={isFetching}>
            <RefreshCw
              className={`h-4 w-4 ${isFetching ? "animate-spin" : ""}`}
              aria-hidden="true"
            />
            Refresh Demo Data
          </Button>
        }
      />

      {isLoading && <LoadingState label="Loading mock agent activity" count={4} />}

      {!isLoading && error && (
        <ErrorState
          title="Unable to load mock agent activity fixtures"
          message={error.message}
          onRetry={() => void refetch()}
        />
      )}

      {!isLoading && !error && agents.length === 0 && traces.length === 0 && (
        <EmptyState
          title="No simulated agent activity available"
          description="Mock agent cards and trace fixtures are currently empty."
        />
      )}

      {!isLoading && !error && (agents.length > 0 || traces.length > 0) && (
        <>
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <KpiCard
              title="Conceptual Agents"
              value={metrics.conceptualAgents}
              subtitle="DEMO DATA · Specialized agent roles"
              icon={Bot}
              tone="blue"
            />
            <KpiCard
              title="Simulated Trace Runs"
              value={metrics.traceRuns}
              subtitle="DEMO DATA · Mock execution logs"
              icon={Activity}
              tone="green"
            />
            <KpiCard
              title="Simulated Policy Checks"
              value={metrics.policyChecks}
              subtitle="DEMO DATA · Policy RAG checks"
              icon={ShieldCheck}
              tone="slate"
            />
            <KpiCard
              title="Approval-Gated Proposals"
              value={metrics.gatedProposals}
              subtitle="DEMO DATA · Require human review"
              icon={ClipboardCheck}
              tone="amber"
            />
          </div>

          <section aria-label="Conceptual Specialized Agents" className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-base font-semibold text-slate-900">
                Conceptual Specialized Agents (DEMO DATA)
              </h2>
              <span className="text-xs text-slate-500">
                Prototype representations — click a card to filter traces
              </span>
            </div>

            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
              {agents.map((agent) => {
                const isSelected = selectedAgentId === agent.id;
                return (
                  <Card
                    key={agent.id}
                    className={cn(
                      "transition hover:border-blue-300",
                      isSelected && "border-blue-800 ring-2 ring-blue-100"
                    )}
                  >
                    <CardHeader className="flex-row items-start justify-between gap-2 space-y-0">
                      <div>
                        <CardTitle className="text-sm font-semibold text-slate-900">
                          {agent.name}
                        </CardTitle>
                        <p className="mt-1 text-xs text-slate-600">{agent.responsibility}</p>
                      </div>
                      <StatusBadge
                        status={mapAgentStatusBadge(agent.simulatedStatus)}
                        label={formatLabel(agent.simulatedStatus)}
                      />
                    </CardHeader>
                    <CardContent className="flex items-center justify-between border-t border-slate-100 pt-3 text-xs text-slate-600">
                      <div>
                        <span className="font-semibold text-slate-900">
                          {agent.simulatedTaskCount}
                        </span>{" "}
                        simulated tasks · {agent.lastActivity}
                      </div>
                      <Button
                        size="sm"
                        variant={isSelected ? "default" : "ghost"}
                        onClick={() => setSelectedAgentId(isSelected ? null : agent.id)}
                      >
                        {isSelected ? "Filtered" : "Filter"}
                      </Button>
                    </CardContent>
                  </Card>
                );
              })}
            </div>
          </section>

          <AgentFlowGraph
            agents={agents}
            selectedAgentId={selectedAgentId}
            onSelectAgent={setSelectedAgentId}
          />

          <section aria-label="Simulated Agent Trace Viewer" className="space-y-4">
            <h2 className="text-base font-semibold text-slate-900">
              Simulated Execution Traces (DEMO DATA)
            </h2>

            <ResourceFilterBar
              searchLabel="Search Trace ID, Agent, or Task"
              searchValue={search}
              onSearchChange={setSearch}
              searchPlaceholder="e.g. TRC-DEMO-101 or overflow"
              filters={[
                {
                  id: "agent",
                  label: "Agent",
                  value: selectedAgentId ?? "ALL",
                  onChange: (value) => setSelectedAgentId(value === "ALL" ? null : value),
                  options: agentOptions,
                  allLabel: "All Agents",
                },
                {
                  id: "status",
                  label: "Simulated Status",
                  value: statusFilter,
                  onChange: setStatusFilter,
                  options: TRACE_STATUS_OPTIONS,
                  allLabel: "All Statuses",
                },
                {
                  id: "approval",
                  label: "Approval Gate",
                  value: approvalFilter,
                  onChange: setApprovalFilter,
                  options: APPROVAL_FILTER_OPTIONS,
                  allLabel: "All Proposals",
                },
              ]}
              totalCount={traces.length}
              filteredCount={filteredTraces.length}
              onReset={resetFilters}
            />

            {filteredTraces.length === 0 ? (
              <EmptyState
                title="No matching simulated traces found"
                description="Adjust your search or filters to view available mock agent traces."
                action={
                  <Button variant="outline" size="sm" onClick={resetFilters}>
                    Reset filters
                  </Button>
                }
              />
            ) : (
              <div className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-xs">
                <div className="overflow-x-auto">
                  <table
                    aria-label="Simulated agent traces table"
                    className="min-w-full divide-y divide-slate-200 text-left text-sm"
                  >
                    <thead className="bg-slate-50 text-xs font-semibold tracking-wide text-slate-600 uppercase">
                      <tr>
                        <th scope="col" className="px-4 py-3 whitespace-nowrap">
                          Trace ID
                        </th>
                        <th scope="col" className="px-4 py-3 whitespace-nowrap">
                          Agent
                        </th>
                        <th scope="col" className="px-4 py-3">
                          Simulated Task
                        </th>
                        <th scope="col" className="px-4 py-3 whitespace-nowrap">
                          Status
                        </th>
                        <th scope="col" className="px-4 py-3 whitespace-nowrap">
                          Timestamp
                        </th>
                        <th scope="col" className="px-4 py-3 whitespace-nowrap">
                          Duration
                        </th>
                        <th scope="col" className="px-4 py-3 whitespace-nowrap">
                          Inspect
                        </th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 bg-white text-slate-800">
                      {filteredTraces.map((trace) => {
                        const isSelected = activeTrace?.traceId === trace.traceId;
                        return (
                          <tr
                            key={trace.traceId}
                            onClick={() => setSelectedTraceId(trace.traceId)}
                            className={cn(
                              "cursor-pointer transition-colors hover:bg-slate-50",
                              isSelected && "bg-blue-50/70"
                            )}
                          >
                            <td className="px-4 py-3 font-mono text-xs font-semibold whitespace-nowrap text-slate-900">
                              {trace.traceId}
                            </td>
                            <td className="px-4 py-3 whitespace-nowrap">{trace.agentName}</td>
                            <td className="px-4 py-3 text-slate-700">{trace.simulatedTask}</td>
                            <td className="px-4 py-3 whitespace-nowrap">
                              <StatusBadge
                                status={mapTraceStatusBadge(trace.status)}
                                label={formatLabel(trace.status)}
                              />
                            </td>
                            <td className="px-4 py-3 text-xs whitespace-nowrap text-slate-600">
                              {trace.timestamp}
                            </td>
                            <td className="px-4 py-3 text-xs whitespace-nowrap text-slate-600">
                              {trace.durationMs} ms
                            </td>
                            <td className="px-4 py-3 whitespace-nowrap">
                              <Button
                                size="sm"
                                variant={isSelected ? "default" : "outline"}
                                onClick={(event) => {
                                  event.stopPropagation();
                                  setSelectedTraceId(trace.traceId);
                                }}
                              >
                                {isSelected ? "Selected" : "Inspect"}
                              </Button>
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            )}

            <TraceDetailPanel trace={activeTrace} />
          </section>
        </>
      )}
    </div>
  );
}
