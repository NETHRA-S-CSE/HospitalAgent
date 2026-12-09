import { useEffect } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import { Toaster } from "sonner";
import { ProtectedRoute } from "@/components/auth/ProtectedRoute";
import { AppLayout } from "@/components/layout/AppLayout";
import { AgentActivityMonitorPage } from "@/pages/AgentActivityMonitorPage";
import { ApprovalCenterPage } from "@/pages/ApprovalCenterPage";
import { BedManagementPage } from "@/pages/BedManagementPage";
import { CommandCenterPage } from "@/pages/CommandCenterPage";
import { DigitalTwinPage } from "@/pages/DigitalTwinPage";
import { EmergencyResponsePage } from "@/pages/EmergencyResponsePage";
import { EquipmentPage } from "@/pages/EquipmentPage";
import { InventoryPage } from "@/pages/InventoryPage";
import { LandingPage } from "@/pages/LandingPage";
import { LoginPage } from "@/pages/LoginPage";
import { NotFoundPage } from "@/pages/NotFoundPage";
import { PerformanceAnalyticsPage } from "@/pages/PerformanceAnalyticsPage";
import { StaffManagementPage } from "@/pages/StaffManagementPage";
import { UnauthorizedPage } from "@/pages/UnauthorizedPage";
import { useAuthStore } from "@/store/authStore";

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

function RootEntry() {
  const isInitializing = useAuthStore((state) => state.isInitializing);
  const accessToken = useAuthStore((state) => state.accessToken);
  const profile = useAuthStore((state) => state.profile);

  if (isInitializing || (accessToken && profile)) {
    return (
      <ProtectedRoute>
        <AppLayout />
      </ProtectedRoute>
    );
  }

  return <LandingPage />;
}

export function AppRoutes() {
  return (
    <Routes>
      <Route path="/welcome" element={<LandingPage />} />
      <Route path="/login" element={<LoginPage />} />
      <Route path="/unauthorized" element={<UnauthorizedPage />} />
      <Route path="/" element={<RootEntry />}>
        <Route index element={<CommandCenterPage />} />
      </Route>
      <Route
        element={
          <ProtectedRoute>
            <AppLayout />
          </ProtectedRoute>
        }
      >
        <Route path="/beds" element={<BedManagementPage />} />
        <Route path="/staff" element={<StaffManagementPage />} />
        <Route path="/emergency" element={<EmergencyResponsePage />} />
        <Route path="/inventory" element={<InventoryPage />} />
        <Route path="/equipment" element={<EquipmentPage />} />
        <Route path="/agents" element={<AgentActivityMonitorPage />} />
        <Route path="/digital-twin" element={<DigitalTwinPage />} />
        <Route
          path="/approvals"
          element={
            <ProtectedRoute allowedRoles={["coordinator", "operations_manager", "admin"]}>
              <ApprovalCenterPage />
            </ProtectedRoute>
          }
        />
        <Route path="/analytics" element={<PerformanceAnalyticsPage />} />
        <Route path="*" element={<NotFoundPage />} />
      </Route>
    </Routes>
  );
}

export function App() {
  const initializeAuth = useAuthStore((state) => state.initializeAuth);

  useEffect(() => {
    return initializeAuth();
  }, [initializeAuth]);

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
