import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import { Toaster } from "sonner";
import { AppLayout } from "@/components/layout/AppLayout";
import { NAV_ITEMS } from "@/components/layout/navigation";
import { AgentActivityMonitorPage } from "@/pages/AgentActivityMonitorPage";
import { BedManagementPage } from "@/pages/BedManagementPage";
import { CommandCenterPage } from "@/pages/CommandCenterPage";
import { EquipmentPage } from "@/pages/EquipmentPage";
import { InventoryPage } from "@/pages/InventoryPage";
import { NotFoundPage } from "@/pages/NotFoundPage";
import { PlaceholderPage } from "@/pages/PlaceholderPage";
import { StaffManagementPage } from "@/pages/StaffManagementPage";

export function createAppQueryClient() {
  return new QueryClient({
    defaultOptions: {
      queries: {
        staleTime: 15_000,
        refetchOnWindowFocus: false,
        retry: 1,
      },
    },
  });
}

const defaultQueryClient = createAppQueryClient();

const IMPLEMENTED_PATHS = new Set([
  "/",
  "/beds",
  "/staff",
  "/inventory",
  "/equipment",
  "/agents",
]);

export function AppRoutes() {
  return (
    <Routes>
      <Route element={<AppLayout />}>
        <Route path="/" element={<CommandCenterPage />} />
        <Route path="/beds" element={<BedManagementPage />} />
        <Route path="/staff" element={<StaffManagementPage />} />
        <Route path="/inventory" element={<InventoryPage />} />
        <Route path="/equipment" element={<EquipmentPage />} />
        <Route path="/agents" element={<AgentActivityMonitorPage />} />
        {NAV_ITEMS.filter((item) => !IMPLEMENTED_PATHS.has(item.path)).map((item) => (
          <Route
            key={item.path}
            path={item.path}
            element={<PlaceholderPage item={item} />}
          />
        ))}
        <Route path="*" element={<NotFoundPage />} />
      </Route>
    </Routes>
  );
}

export function App() {
  return (
    <QueryClientProvider client={defaultQueryClient}>
      <BrowserRouter>
        <AppRoutes />
      </BrowserRouter>
      <Toaster position="top-right" richColors />
    </QueryClientProvider>
  );
}

export default App;
