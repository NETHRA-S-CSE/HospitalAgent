import { Outlet } from "react-router-dom";
import { AppHeader } from "@/components/layout/AppHeader";
import { AppSidebar } from "@/components/layout/AppSidebar";
import { useRealtimeOverview } from "@/hooks/useRealtimeOverview";

export function AppLayout() {
  useRealtimeOverview();

  return (
    <div className="flex min-h-screen bg-slate-50/80 text-slate-900">
      <AppSidebar />
      <div className="flex min-w-0 flex-1 flex-col">
        <AppHeader />
        <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-6 lg:px-8">
          <Outlet />
        </main>
        <footer className="border-t border-slate-200/80 bg-white px-4 py-3 text-center text-xs text-slate-500 sm:px-6">
          HospitalAgent Prototype · Synthetic operational data only · Not clinically validated
        </footer>
      </div>
    </div>
  );
}
