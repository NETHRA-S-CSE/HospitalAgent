import { ChevronLeft, ChevronRight, HeartPulse, X } from "lucide-react";
import { NavLink } from "react-router-dom";
import { NAV_ITEMS, type NavItem } from "@/components/layout/navigation";
import { Button } from "@/components/ui/button";
import { useHospitalOverview } from "@/hooks/useHospitalOverview";
import { cn } from "@/lib/utils";
import { useUiStore } from "@/store/uiStore";

const OPERATIONS_PATHS = new Set([
  "/",
  "/beds",
  "/staff",
  "/emergency",
  "/inventory",
  "/equipment",
]);

function NavGroup({
  title,
  items,
  collapsed,
  pendingApprovals,
  onNavigate,
}: {
  title: string;
  items: NavItem[];
  collapsed: boolean;
  pendingApprovals: number;
  onNavigate?: () => void;
}) {
  return (
    <div className="space-y-1">
      {!collapsed && (
        <p className="px-3 pt-2 pb-1 text-[10px] font-semibold tracking-wider text-blue-300/80 uppercase">
          {title}
        </p>
      )}
      {items.map((item) => {
        const Icon = item.icon;
        const isMockFixture = item.milestoneHint.includes("Mock");
        const isLiveApi = item.milestoneHint.startsWith("Active") && !isMockFixture;
        const showPendingBadge = item.path === "/approvals" && pendingApprovals > 0;
        return (
          <NavLink
            key={item.path}
            to={item.path}
            end={item.path === "/"}
            onClick={onNavigate}
            aria-label={item.title}
            title={
              collapsed
                ? showPendingBadge
                  ? `${item.title} (${pendingApprovals} pending)`
                  : item.title
                : undefined
            }
            className={({ isActive }) =>
              cn(
                "group flex items-center justify-between gap-2 rounded-xl px-2.5 py-2.5 text-sm font-medium transition-all",
                collapsed && "justify-center px-2",
                isActive
                  ? "bg-blue-600 text-white shadow-sm ring-1 ring-blue-400/40"
                  : "text-slate-200 hover:bg-white/10 hover:text-white"
              )
            }
          >
            <span className="flex min-w-0 items-center gap-2.5">
              <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
              {!collapsed && <span className="leading-snug">{item.title}</span>}
            </span>
            {!collapsed &&
              (showPendingBadge ? (
                <span
                  aria-hidden="true"
                  className="inline-flex h-5 min-w-5 shrink-0 items-center justify-center rounded-full bg-amber-400 px-1.5 text-[11px] font-bold text-slate-950 tabular-nums"
                >
                  {pendingApprovals}
                </span>
              ) : (
                <span
                  aria-hidden="true"
                  className={cn(
                    "h-1.5 w-1.5 shrink-0 rounded-full",
                    isLiveApi
                      ? "bg-emerald-400"
                      : isMockFixture
                        ? "bg-amber-400/90"
                        : "bg-slate-500/70"
                  )}
                />
              ))}
          </NavLink>
        );
      })}
    </div>
  );
}

function SidebarLinks({
  collapsed,
  onNavigate,
}: {
  collapsed: boolean;
  onNavigate?: () => void;
}) {
  const { overviewQuery } = useHospitalOverview();
  const pendingApprovals = overviewQuery.data?.pending_approvals ?? 0;
  const operationsItems = NAV_ITEMS.filter((item) => OPERATIONS_PATHS.has(item.path));
  const intelligenceItems = NAV_ITEMS.filter((item) => !OPERATIONS_PATHS.has(item.path));

  return (
    <nav aria-label="Primary navigation" className="flex-1 space-y-4 overflow-y-auto px-3 py-4">
      <NavGroup
        title="Hospital Operations"
        items={operationsItems}
        collapsed={collapsed}
        pendingApprovals={pendingApprovals}
        onNavigate={onNavigate}
      />
      <NavGroup
        title="AI & Governance"
        items={intelligenceItems}
        collapsed={collapsed}
        pendingApprovals={pendingApprovals}
        onNavigate={onNavigate}
      />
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
      {/* Desktop collapsible navy sidebar */}
      <aside
        aria-label="Desktop sidebar"
        className={cn(
          "hidden shrink-0 flex-col border-r border-slate-800 bg-[#0f1f44] text-slate-100 transition-all duration-200 lg:flex",
          isSidebarCollapsed ? "w-18" : "w-72"
        )}
      >
        <div
          className={cn(
            "flex h-16 items-center border-b border-white/10 px-3.5",
            isSidebarCollapsed ? "justify-center" : "justify-between"
          )}
        >
          <div className="flex items-center gap-3 overflow-hidden">
            <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-blue-600 text-white shadow-sm ring-1 ring-blue-400/40">
              <HeartPulse className="h-5 w-5" aria-hidden="true" />
            </span>
            {!isSidebarCollapsed && (
              <div className="min-w-0">
                <p className="truncate text-sm font-bold tracking-tight text-white">
                  HospitalAgent
                </p>
                <p className="truncate text-[11px] font-medium text-blue-200">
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
              className="text-slate-300 hover:bg-white/10 hover:text-white"
            >
              <ChevronLeft className="h-4 w-4" />
            </Button>
          )}
        </div>

        {isSidebarCollapsed && (
          <div className="flex justify-center border-b border-white/10 py-2">
            <Button
              variant="ghost"
              size="icon"
              onClick={toggleSidebar}
              aria-label="Expand sidebar"
              title="Expand sidebar"
              className="text-slate-300 hover:bg-white/10 hover:text-white"
            >
              <ChevronRight className="h-4 w-4" />
            </Button>
          </div>
        )}

        <SidebarLinks collapsed={isSidebarCollapsed} />

        {!isSidebarCollapsed && (
          <div className="m-3 rounded-xl border border-white/10 bg-white/5 p-3 text-[11px] text-slate-300">
            <p className="font-semibold text-white">Prototype Environment</p>
            <p className="mt-0.5 text-slate-300/90">
              Synthetic operational data · Not clinically validated
            </p>
          </div>
        )}
      </aside>

      {/* Mobile slide-over drawer */}
      {isMobileNavOpen && (
        <div
          className="fixed inset-0 z-40 flex lg:hidden"
          role="dialog"
          aria-modal="true"
          aria-label="Mobile navigation"
        >
          <div
            className="fixed inset-0 bg-slate-950/50 backdrop-blur-[1px]"
            onClick={() => setMobileNavOpen(false)}
            aria-hidden="true"
          />
          <div className="relative z-50 flex w-72 max-w-[85vw] flex-col bg-[#0f1f44] text-slate-100 shadow-2xl">
            <div className="flex h-16 items-center justify-between border-b border-white/10 px-4">
              <div className="flex items-center gap-3">
                <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-blue-600 text-white">
                  <HeartPulse className="h-5 w-5" aria-hidden="true" />
                </span>
                <div>
                  <p className="text-sm font-bold text-white">HospitalAgent</p>
                  <p className="text-[11px] font-medium text-blue-200">Resource Optimizer</p>
                </div>
              </div>
              <Button
                variant="ghost"
                size="icon"
                onClick={() => setMobileNavOpen(false)}
                aria-label="Close navigation menu"
                className="text-slate-300 hover:bg-white/10 hover:text-white"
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
