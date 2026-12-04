import { useMemo } from "react";
import {
  Background,
  Controls,
  MarkerType,
  ReactFlow,
  type Edge,
  type Node,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { StatusBadge } from "@/components/common/StatusBadge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { formatLabel } from "@/lib/resourceUtils";
import type { ConceptualAgentCardData, SimulatedAgentStatus } from "@/types/agentActivity";

interface AgentFlowGraphProps {
  agents: ConceptualAgentCardData[];
  selectedAgentId: string | null;
  onSelectAgent: (agentId: string | null) => void;
}

const NODE_STATUS_STYLES: Record<
  SimulatedAgentStatus,
  { background: string; border: string; color: string }
> = {
  active: { background: "#eff6ff", border: "2px solid #1d4ed8", color: "#1e3a8a" },
  awaiting_approval: { background: "#fffbeb", border: "2px solid #d97706", color: "#78350f" },
  completed: { background: "#ecfdf5", border: "2px solid #059669", color: "#064e3b" },
  idle: { background: "#f8fafc", border: "1px solid #94a3b8", color: "#334155" },
};

export function AgentFlowGraph({
  agents,
  selectedAgentId,
  onSelectAgent,
}: AgentFlowGraphProps) {
  const { nodes, edges } = useMemo(() => {
    const orchestratorNode: Node = {
      id: "orchestrator",
      position: { x: 20, y: 155 },
      data: { label: "HospitalAgent Orchestrator (Conceptual)" },
      style: {
        background: "#1e3a8a",
        border: "2px solid #1e3a8a",
        borderRadius: 10,
        color: "#ffffff",
        fontSize: 12,
        fontWeight: 600,
        width: 210,
        cursor: "pointer",
      },
    };

    const agentNodes: Node[] = agents.map((agent, index) => {
      const palette = NODE_STATUS_STYLES[agent.simulatedStatus];
      const isSelected = selectedAgentId === agent.id;
      return {
        id: agent.id,
        position: { x: 310, y: index * 64 },
        data: {
          label: `${agent.name} · ${formatLabel(agent.simulatedStatus)}`,
        },
        style: {
          background: palette.background,
          border: isSelected ? "3px solid #0f172a" : palette.border,
          borderRadius: 10,
          color: palette.color,
          fontSize: 12,
          fontWeight: 600,
          width: 235,
          cursor: "pointer",
        },
      };
    });

    const approvalGateNode: Node = {
      id: "approval-gate",
      position: { x: 630, y: 155 },
      data: { label: "Human Approval Gate (Required)" },
      style: {
        background: "#fffbeb",
        border: "2px solid #d97706",
        borderRadius: 10,
        color: "#78350f",
        fontSize: 12,
        fontWeight: 600,
        width: 205,
        cursor: "pointer",
      },
    };

    const builtEdges: Edge[] = [];
    for (const agent of agents) {
      builtEdges.push({
        id: `e-orch-${agent.id}`,
        source: "orchestrator",
        target: agent.id,
        animated: agent.simulatedStatus === "active",
        markerEnd: { type: MarkerType.ArrowClosed },
      });
      builtEdges.push({
        id: `e-${agent.id}-gate`,
        source: agent.id,
        target: "approval-gate",
        markerEnd: { type: MarkerType.ArrowClosed },
      });
    }

    return {
      nodes: [orchestratorNode, ...agentNodes, approvalGateNode],
      edges: builtEdges,
    };
  }, [agents, selectedAgentId]);

  return (
    <Card data-testid="agent-workflow-graph">
      <CardHeader className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <CardTitle className="text-base font-semibold text-slate-900">
            LangGraph Multi-Agent Workflow (Conceptual Demonstration)
          </CardTitle>
          <p className="text-xs text-slate-500">
            Conceptual demonstration only — not a live execution graph. Click any agent node to
            filter simulated traces.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <StatusBadge status="prototype" label="Conceptual Demo — Not Live" />
          {selectedAgentId && (
            <button
              type="button"
              onClick={() => onSelectAgent(null)}
              className="rounded-md border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              Clear node filter
            </button>
          )}
        </div>
      </CardHeader>
      <CardContent className="space-y-3">
        <div className="h-80 w-full overflow-hidden rounded-lg border border-slate-200 bg-slate-50">
          <ReactFlow
            nodes={nodes}
            edges={edges}
            fitView
            nodesDraggable={false}
            nodesConnectable={false}
            onNodeClick={(_event, node) => {
              if (node.id === "orchestrator" || node.id === "approval-gate") {
                onSelectAgent(null);
                return;
              }
              onSelectAgent(selectedAgentId === node.id ? null : node.id);
            }}
            proOptions={{ hideAttribution: true }}
          >
            <Background gap={16} size={1} color="#cbd5e1" />
            <Controls showInteractive={false} />
          </ReactFlow>
        </div>

        <div className="flex flex-wrap items-center gap-4 text-xs text-slate-600">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-blue-600" /> Active (Demo)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-amber-500" /> Awaiting Approval (Demo)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-emerald-600" /> Completed (Demo)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-slate-400" /> Idle (Demo)
          </span>
        </div>
      </CardContent>
    </Card>
  );
}
