import {
  BarChart3,
  BedDouble,
  Bot,
  ClipboardCheck,
  Cpu,
  LayoutDashboard,
  Package,
  Siren,
  Stethoscope,
  Users,
} from "lucide-react";
import type { ComponentType } from "react";

export interface NavItem {
  path: string;
  title: string;
  shortTitle: string;
  description: string;
  milestoneHint: string;
  icon: ComponentType<{ className?: string }>;
}

export const NAV_ITEMS: NavItem[] = [
  {
    path: "/",
    title: "Command Center",
    shortTitle: "Command",
    description:
      "Hospital KPIs, live resource availability, synthetic prototype warnings, and architecture overview.",
    milestoneHint: "Active — Command Center",
    icon: LayoutDashboard,
  },
  {
    path: "/beds",
    title: "Bed Management",
    shortTitle: "Beds",
    description: "Bed capacity, live occupancy tracking, and short-term ward demand forecasts.",
    milestoneHint: "Active — Booking Requests",
    icon: BedDouble,
  },
  {
    path: "/staff",
    title: "Staff Management",
    shortTitle: "Staff",
    description: "Clinician availability, shift allocations, and department workload monitoring.",
    milestoneHint: "Active — Read-Only",
    icon: Users,
  },
  {
    path: "/emergency",
    title: "Emergency Response Center",
    shortTitle: "Emergency",
    description: "Surge readiness plans and coordinated emergency resource allocation proposals.",
    milestoneHint: "Active — OR-Tools Live",
    icon: Siren,
  },
  {
    path: "/inventory",
    title: "Inventory",
    shortTitle: "Inventory",
    description: "Medical consumables stock levels, reorder thresholds, and shortage alerts.",
    milestoneHint: "Active — Read-Only",
    icon: Package,
  },
  {
    path: "/equipment",
    title: "Equipment",
    shortTitle: "Equipment",
    description: "Critical medical device availability, maintenance status, and utilization metrics.",
    milestoneHint: "Active — Read-Only",
    icon: Stethoscope,
  },
  {
    path: "/agents",
    title: "Agent Activity Monitor",
    shortTitle: "Agents",
    description:
      "Live LangGraph HospitalOrchestrator across all 6 agents, Policy RAG citations, and trace viewer.",
    milestoneHint: "Active — 6 Agents + RAG",
    icon: Bot,
  },
  {
    path: "/digital-twin",
    title: "Digital Twin",
    shortTitle: "Digital Twin",
    description: "What-if hospital scenario inputs and SimPy discrete-event simulation results.",
    milestoneHint: "Active — SimPy Async",
    icon: Cpu,
  },
  {
    path: "/approvals",
    title: "Approval Center",
    shortTitle: "Approvals",
    description:
      "Authorized human review, rejection, approval, and audit persistence for critical actions.",
    milestoneHint: "Active — RBAC & Execution",
    icon: ClipboardCheck,
  },
  {
    path: "/analytics",
    title: "Performance Analytics",
    shortTitle: "Analytics",
    description: "Forecasting accuracy, OR-Tools optimization gains, and baseline comparisons.",
    milestoneHint: "Active — ML Forecasts Live",
    icon: BarChart3,
  },
];

export function findNavItemByPath(pathname: string): NavItem | undefined {
  return NAV_ITEMS.find((item) => item.path === pathname);
}
