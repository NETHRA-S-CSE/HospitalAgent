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

const PROTOTYPE_NODES: Node[] = [
  {
    id: "request",
    position: { x: 20, y: 70 },
    data: { label: "1. Hospital Operations Request" },
    style: {
      background: "#eff6ff",
      border: "1px solid #1e3a8a",
      borderRadius: 10,
      fontSize: 12,
      fontWeight: 600,
      color: "#0f172a",
      width: 190,
    },
  },
  {
    id: "orchestrator",
    position: { x: 250, y: 70 },
    data: { label: "2. LangGraph Orchestrator" },
    style: {
      background: "#1e3a8a",
      border: "1px solid #1e3a8a",
      borderRadius: 10,
      fontSize: 12,
      fontWeight: 600,
      color: "#ffffff",
      width: 190,
    },
  },
  {
    id: "agents",
    position: { x: 480, y: 70 },
    data: { label: "3. Specialized Agents (Groq)" },
    style: {
      background: "#f8fafc",
      border: "1px solid #94a3b8",
      borderRadius: 10,
      fontSize: 12,
      fontWeight: 600,
      color: "#0f172a",
      width: 195,
    },
  },
  {
    id: "tools",
    position: { x: 715, y: 70 },
    data: { label: "4. Resource Intelligence Tools" },
    style: {
      background: "#f8fafc",
      border: "1px solid #94a3b8",
      borderRadius: 10,
      fontSize: 12,
      fontWeight: 600,
      color: "#0f172a",
      width: 205,
    },
  },
  {
    id: "approval",
    position: { x: 960, y: 70 },
    data: { label: "5. Human Approval" },
    style: {
      background: "#fffbeb",
      border: "1px solid #d97706",
      borderRadius: 10,
      fontSize: 12,
      fontWeight: 600,
      color: "#78350f",
      width: 170,
    },
  },
  {
    id: "update",
    position: { x: 1170, y: 70 },
    data: { label: "6. Hospital Operations Update" },
    style: {
      background: "#ecfdf5",
      border: "1px solid #059669",
      borderRadius: 10,
      fontSize: 12,
      fontWeight: 600,
      color: "#064e3b",
      width: 195,
    },
  },
];

const PROTOTYPE_EDGES: Edge[] = [
  {
    id: "e-request-orchestrator",
    source: "request",
    target: "orchestrator",
    markerEnd: { type: MarkerType.ArrowClosed },
  },
  {
    id: "e-orchestrator-agents",
    source: "orchestrator",
    target: "agents",
    markerEnd: { type: MarkerType.ArrowClosed },
  },
  {
    id: "e-agents-tools",
    source: "agents",
    target: "tools",
    markerEnd: { type: MarkerType.ArrowClosed },
  },
  {
    id: "e-tools-approval",
    source: "tools",
    target: "approval",
    markerEnd: { type: MarkerType.ArrowClosed },
  },
  {
    id: "e-approval-update",
    source: "approval",
    target: "update",
    markerEnd: { type: MarkerType.ArrowClosed },
  },
];

export function ArchitectureFlowPrototype() {
  return (
    <Card data-testid="architecture-flow-prototype">
      <CardHeader className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <CardTitle className="text-base font-semibold text-slate-900">
            HospitalAgent Architecture Workflow (Static Prototype)
          </CardTitle>
          <p className="text-xs text-slate-500">
            Static visualization only — live LangGraph and Groq agents are not connected in this
            prototype.
          </p>
        </div>
        <StatusBadge status="prototype" label="Static Architecture Prototype" />
      </CardHeader>
      <CardContent>
        <div className="h-56 w-full overflow-hidden rounded-lg border border-slate-200 bg-slate-50">
          <ReactFlow
            nodes={PROTOTYPE_NODES}
            edges={PROTOTYPE_EDGES}
            fitView
            nodesDraggable={false}
            nodesConnectable={false}
            elementsSelectable={false}
            proOptions={{ hideAttribution: true }}
          >
            <Background gap={16} size={1} color="#cbd5e1" />
            <Controls showInteractive={false} />
          </ReactFlow>
        </div>
      </CardContent>
    </Card>
  );
}
