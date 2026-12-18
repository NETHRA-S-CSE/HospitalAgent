import { useQueryClient } from "@tanstack/react-query";
import { LogOut, Menu, PanelLeft, UserCircle2 } from "lucide-react";
import { useLocation, useNavigate } from "react-router-dom";
import { findNavItemByPath } from "@/components/layout/navigation";
import { Button } from "@/components/ui/button";
import { useHospitalOverview } from "@/hooks/useHospitalOverview";
import { formatLabel } from "@/lib/resourceUtils";
import { cn } from "@/lib/utils";
import { useAuthStore } from "@/store/authStore";
import { useUiStore } from "@/store/uiStore";
import type { WebSocketStatus } from "@/types/hospital";

function wsDotClass(status: WebSocketStatus): string {
  switch (status) {
    case "connected":
      return "bg-emerald-500";
    case "reconnecting":
      return "bg-amber-500";
    case "offline":
      return "bg-rose-500";
    case "connecting":
      return "bg-slate-400";
  }
}

export function AppHeader() {
  const location = useLocation();
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const activeRoute = findNavItemByPath(location.pathname);
  const pageTitle = activeRoute?.title ?? "HospitalAgent";

  const toggleMobileNav = useUiStore((state) => state.toggleMobileNav);
  const toggleSidebar = useUiStore((state) => state.toggleSidebar);
  const wsStatus = useUiStore((state) => state.wsStatus);
  const profile = useAuthStore((state) => state.profile);
  const signOut = useAuthStore((state) => state.signOut);
  const { healthQuery } = useHospitalOverview();

  const handleSignOut = async () => {
    await signOut();
    queryClient.clear();
    navigate("/login", { replace: true });
  };

  const apiLabel = healthQuery.data
    ? `API: ${healthQuery.data.status}`
    : healthQuery.isError
      ? "API: offline"
      : "API: checking";
  const apiDotClass = healthQuery.data
    ? healthQuery.data.status === "healthy"
      ? "bg-emerald-500"
      : "bg-amber-500"
    : healthQuery.isError
      ? "bg-rose-500"
      : "bg-slate-400";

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
            HospitalAgent Operations Console
          </p>
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-2.5">
        <div
          aria-label="System connectivity and execution statuses"
          className="inline-flex flex-wrap items-center divide-x divide-slate-200 rounded-lg border border-slate-200/90 bg-slate-50/80 text-[11px] font-medium text-slate-700"
        >
          <span
            title="FastAPI REST API health status"
            className="inline-flex items-center gap-1.5 px-2.5 py-1"
          >
            <span className={cn("h-1.5 w-1.5 rounded-full", apiDotClass)} aria-hidden="true" />
            <span>{apiLabel}</span>
          </span>

          <span
            title="WebSocket real-time telemetry channel (/ws/operations)"
            className="inline-flex items-center gap-1.5 px-2.5 py-1"
          >
            <span
              className={cn("h-1.5 w-1.5 rounded-full", wsDotClass(wsStatus))}
              aria-hidden="true"
            />
            <span>{`WS: ${wsStatus}`}</span>
          </span>

          <span
            title="Live BedAgent & StaffAgent run via LangGraph + Groq; 4 planned agents remain conceptual"
            className="inline-flex items-center gap-1.5 px-2.5 py-1 text-slate-600"
          >
            <span className="h-1.5 w-1.5 rounded-full bg-blue-600" aria-hidden="true" />
            <span>Agents: Bed/Staff live · 4 conceptual</span>
          </span>
        </div>

        {profile && (
          <div className="flex items-center gap-2 rounded-lg border border-slate-200/90 bg-white py-1 pr-1.5 pl-2.5">
            <UserCircle2 className="h-4 w-4 shrink-0 text-[#0f1f44]" aria-hidden="true" />
            <div className="hidden text-left leading-tight md:block">
              <p className="max-w-36 truncate text-xs font-semibold text-slate-800">
                {profile.full_name || profile.email || "Authenticated User"}
              </p>
              <p className="text-[10px] text-slate-500">{formatLabel(profile.role)}</p>
            </div>
            <Button
              variant="ghost"
              size="icon"
              onClick={() => void handleSignOut()}
              aria-label="Sign out"
              title="Sign out"
              className="h-7 w-7 rounded-md text-slate-500 hover:bg-slate-100 hover:text-slate-900"
            >
              <LogOut className="h-3.5 w-3.5" aria-hidden="true" />
            </Button>
          </div>
        )}
      </div>
    </header>
  );
}
