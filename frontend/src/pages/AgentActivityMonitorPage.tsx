import { useMemo, useState } from "react";
import { Activity, Bot, ClipboardCheck, RefreshCw, ShieldCheck } from "lucide-react";
import { AgentFlowGraph } from "@/components/agents/AgentFlowGraph";
import { LiveAgentAnalysisPanel } from "@/components/agents/LiveAgentAnalysisPanel";
import { TraceDetailPanel } from "@/components/agents/TraceDetailPanel";
import { DataTable, type TableColumn } from "@/components/common/DataTable";
import { EmptyState } from "@/components/common/EmptyState";
import { ErrorState } from "@/components/common/ErrorState";
import { KpiCard } from "@/components/common/KpiCard";
import { LoadingState } from "@/components/common/LoadingState";
import { NoticeBanner } from "@/components/common/NoticeBanner";
import { PageHeader } from "@/components/common/PageHeader";
import { ResourceFilterBar } from "@/components/common/ResourceFilterBar";
import { StatusBadge, type OperationalStatus } from "@/components/common/StatusBadge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { useAgentActivity } from "@/hooks/useAgentActivity";
import { cn } from "@/lib/utils";
import type {
  AgentTraceRecord,
  SimulatedAgentStatus,
  SimulatedTraceStatus,
} from "@/types/agentActivity";

const TRACE_STATUS_OPTIONS = [
  { value: "awaiting_approval", label: "Awaiting Approval (Demo)" },
  { value: "running", label: "Simulated Running" },
  { value: "flagged", label: "Demo Flagged" },
  { value: "completed", label: "Demo Completed" },
];

const APPROVAL_FILTER_OPTIONS = [
  { value: "required", label: "Approval Required" },
  { value: "advisory", label: "Advisory Only" },
];

function mapAgentStatusLabel(status: SimulatedAgentStatus): string {
  switch (status) {
    case "active":
      return "Demo Active";
    case "awaiting_approval":
      return "Awaiting Approval (Demo)";
    case "completed":
      return "Demo Completed";
    case "idle":
      return "Demo Idle";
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

  const traceColumns: Array<TableColumn<AgentTraceRecord>> = [
    {
      key: "traceId",
      header: "Trace ID",
      render: (trace) => (
        <span className="font-mono text-xs font-semibold text-slate-900">{trace.traceId}</span>
      ),
    },
    {
      key: "agentName",
      header: "Agent",
      render: (trace) => <span className="font-medium text-slate-900">{trace.agentName}</span>,
    },
    {
      key: "simulatedTask",
      header: "Simulated Task",
      className: "min-w-[16rem] max-w-md whitespace-normal leading-relaxed",
      render: (trace) => <span className="text-slate-700">{trace.simulatedTask}</span>,
    },
    {
      key: "status",
      header: "Status",
      render: (trace) => (
        <StatusBadge
          status={mapTraceStatusBadge(trace.status)}
          label={mapTraceStatusLabel(trace.status)}
        />
      ),
    },
    {
      key: "timestamp",
      header: "Timestamp",
      render: (trace) => <span className="text-xs text-slate-500">{trace.timestamp}</span>,
    },
    {
      key: "durationMs",
      header: "Duration",
      render: (trace) => (
        <span className="tabular-nums text-xs text-slate-500">{trace.durationMs} ms</span>
      ),
    },
    {
      key: "inspect",
      header: "Inspect",
      className: "text-right",
      headerClassName: "text-right",
      render: (trace) => {
        const isSelected = activeTrace?.traceId === trace.traceId;
        return (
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
        );
      },
    },
  ];

  return (
    <div className="space-y-6">
      <NoticeBanner lead="SYNTHETIC OPERATIONAL DATA — HUMAN APPROVAL REQUIRED.">
        HospitalOrchestrator, all 6 specialized LangGraph agents, and ChromaDB Policy RAG are
        connected below; proposals require human approval before execution.
      </NoticeBanner>

      <PageHeader
        title="Agent Activity Monitor"
        description="Live LangGraph orchestrator across all 6 agents, Policy RAG citations, and persisted run traces."
        icon={Bot}
        badges={
          <>
            <StatusBadge status="healthy" label="6 Agents + Orchestrator Live" />
            <StatusBadge status="prototype" label="Policy RAG Grounded" />
          </>
        }
        actions={
          <Button variant="outline" onClick={() => void refetch()} disabled={isFetching}>
            <RefreshCw
              className={`h-4 w-4 ${isFetching ? "animate-spin" : ""}`}
              aria-hidden="true"
            />
            Refresh View
          </Button>
        }
      />

      <LiveAgentAnalysisPanel />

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
        <div className="space-y-6 rounded-2xl border border-slate-200/80 bg-slate-50/60 p-5 sm:p-6">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Conceptual 6-Agent Architecture &amp; Simulated Trace Reference
              </h2>
              <p className="text-xs text-slate-500">
                Visualizes the full 6-agent design (including 4 deferred conceptual roles). All
                live execution runs in the panel above.
              </p>
            </div>
            <StatusBadge status="coming_soon" label="Secondary · Offline Conceptual View" />
          </div>

          <NoticeBanner lead="DEMO MODE — MOCK FIXTURES — NOT REAL AGENT EXECUTION.">
            Conceptual 6-agent overview and simulated trace fixtures below (the 4 deferred roles
            are represented as conceptual demo nodes only).
          </NoticeBanner>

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
              subtitle="DEMO DATA · Simulated trace logs (not live)"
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
                    <CardHeader className="flex-row flex-wrap items-start justify-between gap-2 space-y-0">
                      <div className="min-w-0 flex-1">
                        <CardTitle className="text-sm font-semibold text-slate-900">
                          {agent.name}
                        </CardTitle>
                        <p className="mt-1 text-xs text-slate-600">{agent.responsibility}</p>
                      </div>
                      <StatusBadge
                        status={mapAgentStatusBadge(agent.simulatedStatus)}
                        label={mapAgentStatusLabel(agent.simulatedStatus)}
                      />
                    </CardHeader>
                    <CardContent className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-3 text-xs text-slate-600">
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

            <DataTable
              ariaLabel="Simulated agent traces table"
              rows={filteredTraces}
              columns={traceColumns}
              getRowKey={(trace) => trace.traceId}
              getRowClassName={(trace) =>
                activeTrace?.traceId === trace.traceId ? "bg-blue-50/70" : ""
              }
              onRowClick={(trace) => setSelectedTraceId(trace.traceId)}
              emptyTitle="No matching simulated traces found"
              emptyDescription="Adjust your search or filters to view available mock agent traces."
              emptyAction={
                <Button variant="outline" size="sm" onClick={resetFilters}>
                  Reset filters
                </Button>
              }
            />

            <TraceDetailPanel trace={activeTrace} />
          </section>
        </div>
      )}
    </div>
  );
}
