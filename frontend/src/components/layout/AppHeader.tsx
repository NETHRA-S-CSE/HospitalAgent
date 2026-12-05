import { Activity, Menu, PanelLeft, UserCircle2 } from "lucide-react";
import { useLocation } from "react-router-dom";
import { StatusBadge } from "@/components/common/StatusBadge";
import { findNavItemByPath } from "@/components/layout/navigation";
import { Button } from "@/components/ui/button";
import { useHospitalOverview } from "@/hooks/useHospitalOverview";
import { useUiStore } from "@/store/uiStore";

export function AppHeader() {
  const location = useLocation();
  const activeRoute = findNavItemByPath(location.pathname);
  const pageTitle = activeRoute?.title ?? "HospitalAgent";

  const toggleMobileNav = useUiStore((state) => state.toggleMobileNav);
  const toggleSidebar = useUiStore((state) => state.toggleSidebar);
  const { healthQuery } = useHospitalOverview();

  return (
    <header className="sticky top-0 z-30 flex h-16 shrink-0 items-center justify-between border-b border-slate-200/90 bg-white/90 px-4 backdrop-blur-md sm:px-6">
      <div className="flex items-center gap-3">
        <Button
          variant="outline"
          size="icon"
          onClick={toggleMobileNav}
          className="lg:hidden"
          aria-label="Open navigation menu"
        >
          <Menu className="h-4 w-4" />
        </Button>

        <Button
          variant="ghost"
          size="icon"
          onClick={toggleSidebar}
          className="hidden lg:inline-flex"
          aria-label="Toggle sidebar width"
          title="Toggle sidebar"
        >
          <PanelLeft className="h-4 w-4" />
        </Button>

        <div>
          <p className="text-base font-semibold tracking-tight text-slate-900">{pageTitle}</p>
          <p className="hidden text-xs text-slate-500 sm:block">
            HospitalAgent Operations Console · Prototype
          </p>
        </div>
      </div>

      <div className="flex items-center gap-3">
        {healthQuery.data ? (
          <StatusBadge
            status={healthQuery.data.status === "healthy" ? "healthy" : "warning"}
            label={`API: ${healthQuery.data.status}`}
            icon={<Activity className="h-3.5 w-3.5" aria-hidden="true" />}
          />
        ) : healthQuery.isError ? (
          <StatusBadge status="offline" label="API: offline" />
        ) : (
          <StatusBadge status="coming_soon" label="API: checking" />
        )}

        <div className="hidden items-center gap-2 rounded-full border border-slate-200 bg-slate-50/90 px-3 py-1 shadow-2xs sm:flex">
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
