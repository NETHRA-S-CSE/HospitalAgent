import { ChevronLeft, ChevronRight, HeartPulse, X } from "lucide-react";
import { NavLink } from "react-router-dom";
import { NAV_ITEMS } from "@/components/layout/navigation";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { useUiStore } from "@/store/uiStore";

function SidebarLinks({
  collapsed,
  onNavigate,
}: {
  collapsed: boolean;
  onNavigate?: () => void;
}) {
  return (
    <nav aria-label="Primary navigation" className="flex-1 space-y-1 overflow-y-auto px-2.5 py-3">
      {NAV_ITEMS.map((item) => {
        const Icon = item.icon;
        return (
          <NavLink
            key={item.path}
            to={item.path}
            end={item.path === "/"}
            onClick={onNavigate}
            title={collapsed ? item.title : undefined}
            className={({ isActive }) =>
              cn(
                "flex items-center gap-3 rounded-lg px-3 py-2 text-sm font-medium transition-colors",
                collapsed && "justify-center px-2",
                isActive
                  ? "bg-blue-900 text-white shadow-xs"
                  : "text-slate-700 hover:bg-blue-50/80 hover:text-blue-900"
              )
            }
          >
            <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
            {!collapsed && <span className="truncate">{item.title}</span>}
          </NavLink>
        );
      })}
    </nav>
  );
}

export function AppSidebar() {
  const isSidebarCollapsed = useUiStore((state) => state.isSidebarCollapsed);
  const isMobileNavOpen = useUiStore((state) => state.isMobileNavOpen);
  const toggleSidebar = useUiStore((state) => state.toggleSidebar);
  const setMobileNavOpen = useUiStore((state) => state.setMobileNavOpen);

  return (
    <>
      {/* Desktop collapsible sidebar */}
      <aside
        aria-label="Desktop sidebar"
        className={cn(
          "hidden shrink-0 flex-col border-r border-slate-200 bg-white transition-all duration-200 lg:flex",
          isSidebarCollapsed ? "w-18" : "w-64"
        )}
      >
        <div
          className={cn(
            "flex h-16 items-center border-b border-slate-200 px-3",
            isSidebarCollapsed ? "justify-center" : "justify-between"
          )}
        >
          <div className="flex items-center gap-2.5 overflow-hidden">
            <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-blue-900 text-white">
              <HeartPulse className="h-5 w-5" aria-hidden="true" />
            </span>
            {!isSidebarCollapsed && (
              <div className="min-w-0">
                <p className="truncate text-sm font-bold text-slate-900">HospitalAgent</p>
                <p className="truncate text-[11px] font-medium text-blue-800">
                  Resource Optimizer
                </p>
              </div>
            )}
          </div>

          {!isSidebarCollapsed && (
            <Button
              variant="ghost"
              size="icon"
              onClick={toggleSidebar}
              aria-label="Collapse sidebar"
              title="Collapse sidebar"
            >
              <ChevronLeft className="h-4 w-4" />
            </Button>
          )}
        </div>

        {isSidebarCollapsed && (
          <div className="flex justify-center border-b border-slate-100 py-2">
            <Button
              variant="ghost"
              size="icon"
              onClick={toggleSidebar}
              aria-label="Expand sidebar"
              title="Expand sidebar"
            >
              <ChevronRight className="h-4 w-4" />
            </Button>
          </div>
        )}

        <SidebarLinks collapsed={isSidebarCollapsed} />

        {!isSidebarCollapsed && (
          <div className="border-t border-slate-200 p-3 text-[11px] text-slate-500">
            <p className="font-medium text-slate-700">Prototype Environment</p>
            <p>Synthetic data only · Not clinically validated</p>
          </div>
        )}
      </aside>

      {/* Mobile slide-over drawer */}
      {isMobileNavOpen && (
        <div className="fixed inset-0 z-40 flex lg:hidden" role="dialog" aria-modal="true" aria-label="Mobile navigation">
          <div
            className="fixed inset-0 bg-slate-900/40"
            onClick={() => setMobileNavOpen(false)}
            aria-hidden="true"
          />
          <div className="relative z-50 flex w-72 max-w-[85vw] flex-col bg-white shadow-xl">
            <div className="flex h-16 items-center justify-between border-b border-slate-200 px-4">
              <div className="flex items-center gap-2.5">
                <span className="flex h-9 w-9 items-center justify-center rounded-lg bg-blue-900 text-white">
                  <HeartPulse className="h-5 w-5" aria-hidden="true" />
                </span>
                <div>
                  <p className="text-sm font-bold text-slate-900">HospitalAgent</p>
                  <p className="text-[11px] font-medium text-blue-800">Resource Optimizer</p>
                </div>
              </div>
              <Button
                variant="ghost"
                size="icon"
                onClick={() => setMobileNavOpen(false)}
                aria-label="Close navigation menu"
              >
                <X className="h-4 w-4" />
              </Button>
            </div>
            <SidebarLinks collapsed={false} onNavigate={() => setMobileNavOpen(false)} />
          </div>
        </div>
      )}
    </>
  );
}
