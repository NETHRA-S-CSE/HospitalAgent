import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import { Toaster } from "sonner";
import { AppLayout } from "@/components/layout/AppLayout";
import { AgentActivityMonitorPage } from "@/pages/AgentActivityMonitorPage";
import { ApprovalCenterPage } from "@/pages/ApprovalCenterPage";
import { BedManagementPage } from "@/pages/BedManagementPage";
import { CommandCenterPage } from "@/pages/CommandCenterPage";
import { DigitalTwinPage } from "@/pages/DigitalTwinPage";
import { EmergencyResponsePage } from "@/pages/EmergencyResponsePage";
import { EquipmentPage } from "@/pages/EquipmentPage";
import { InventoryPage } from "@/pages/InventoryPage";
import { NotFoundPage } from "@/pages/NotFoundPage";
import { PerformanceAnalyticsPage } from "@/pages/PerformanceAnalyticsPage";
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

export function AppRoutes() {
  return (
    <Routes>
      <Route element={<AppLayout />}>
        <Route path="/" element={<CommandCenterPage />} />
        <Route path="/beds" element={<BedManagementPage />} />
        <Route path="/staff" element={<StaffManagementPage />} />
        <Route path="/emergency" element={<EmergencyResponsePage />} />
        <Route path="/inventory" element={<InventoryPage />} />
        <Route path="/equipment" element={<EquipmentPage />} />
        <Route path="/agents" element={<AgentActivityMonitorPage />} />
        <Route path="/digital-twin" element={<DigitalTwinPage />} />
        <Route path="/approvals" element={<ApprovalCenterPage />} />
        <Route path="/analytics" element={<PerformanceAnalyticsPage />} />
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
