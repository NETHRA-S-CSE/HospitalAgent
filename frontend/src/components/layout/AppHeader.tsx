import { Activity, Bot, Menu, PanelLeft, Radio, UserCircle2 } from "lucide-react";
import { useLocation } from "react-router-dom";
import { StatusBadge, type OperationalStatus } from "@/components/common/StatusBadge";
import { findNavItemByPath } from "@/components/layout/navigation";
import { Button } from "@/components/ui/button";
import { useHospitalOverview } from "@/hooks/useHospitalOverview";
import { useUiStore } from "@/store/uiStore";
import type { WebSocketStatus } from "@/types/hospital";

function mapWsBadge(status: WebSocketStatus): OperationalStatus {
  switch (status) {
    case "connected":
      return "healthy";
    case "reconnecting":
      return "warning";
    case "offline":
      return "offline";
    case "connecting":
      return "coming_soon";
  }
}

export function AppHeader() {
  const location = useLocation();
  const activeRoute = findNavItemByPath(location.pathname);
  const pageTitle = activeRoute?.title ?? "HospitalAgent";

  const toggleMobileNav = useUiStore((state) => state.toggleMobileNav);
  const toggleSidebar = useUiStore((state) => state.toggleSidebar);
  const wsStatus = useUiStore((state) => state.wsStatus);
  const { healthQuery } = useHospitalOverview();

  return (
    <header className="sticky top-0 z-30 flex min-h-16 shrink-0 flex-wrap items-center justify-between gap-x-4 gap-y-2 border-b border-slate-200/90 bg-white/95 px-4 py-2.5 backdrop-blur-md sm:px-6">
      <div className="flex min-w-0 flex-1 items-center gap-3">
        <Button
          variant="outline"
          size="icon"
          onClick={toggleMobileNav}
          className="shrink-0 lg:hidden"
          aria-label="Open navigation menu"
        >
          <Menu className="h-4 w-4" />
        </Button>

        <Button
          variant="ghost"
          size="icon"
          onClick={toggleSidebar}
          className="hidden shrink-0 lg:inline-flex"
          aria-label="Toggle sidebar width"
          title="Toggle sidebar"
        >
          <PanelLeft className="h-4 w-4" />
        </Button>

        <div className="min-w-0">
          <p className="truncate text-sm font-semibold tracking-tight text-slate-900 sm:text-base">
            {pageTitle}
          </p>
          <p className="hidden truncate text-xs text-slate-500 sm:block">
            HospitalAgent Operations Console · Prototype
          </p>
        </div>
      </div>

      <div
        aria-label="System connectivity and execution statuses"
        className="flex flex-wrap items-center gap-2"
      >
        {healthQuery.data ? (
          <span title="FastAPI REST API health status">
            <StatusBadge
              status={healthQuery.data.status === "healthy" ? "healthy" : "warning"}
              label={`API: ${healthQuery.data.status}`}
              icon={<Activity className="h-3.5 w-3.5" aria-hidden="true" />}
            />
          </span>
        ) : healthQuery.isError ? (
          <span title="FastAPI REST API unreachable">
            <StatusBadge status="offline" label="API: offline" />
          </span>
        ) : (
          <span title="Checking FastAPI REST API health">
            <StatusBadge status="coming_soon" label="API: checking" />
          </span>
        )}

        <span title="WebSocket real-time telemetry channel (/ws/operations)">
          <StatusBadge
            status={mapWsBadge(wsStatus)}
            label={`WS: ${wsStatus}`}
            icon={<Radio className="h-3.5 w-3.5" aria-hidden="true" />}
          />
        </span>

        <span title="AI agent execution is isolated in mock fixtures; LangGraph and Groq are not connected">
          <StatusBadge
            status="prototype"
            label="Agents: simulated"
            icon={<Bot className="h-3.5 w-3.5" aria-hidden="true" />}
          />
        </span>

        <div className="hidden items-center gap-2 rounded-full border border-slate-200 bg-slate-50/90 px-3 py-1 shadow-2xs md:flex">
          <UserCircle2 className="h-4 w-4 text-blue-900" aria-hidden="true" />
          <div className="text-left leading-tight">
            <p className="text-xs font-semibold text-slate-800">Ops Manager</p>
            <p className="text-[10px] text-slate-500">Prototype Profile</p>
          </div>
        </div>
      </div>
    </header>
  );
}
