import type { ReactNode } from "react";
import { Navigate, useLocation } from "react-router-dom";
import { LoadingState } from "@/components/common/LoadingState";
import { UnauthorizedPage } from "@/pages/UnauthorizedPage";
import { useAuthStore } from "@/store/authStore";
import type { UserRoleName } from "@/types/auth";

interface ProtectedRouteProps {
  children: ReactNode;
  allowedRoles?: UserRoleName[];
}

export function ProtectedRoute({ children, allowedRoles }: ProtectedRouteProps) {
  const location = useLocation();
  const isInitializing = useAuthStore((state) => state.isInitializing);
  const accessToken = useAuthStore((state) => state.accessToken);
  const profile = useAuthStore((state) => state.profile);

  if (isInitializing) {
    return (
      <div className="mx-auto max-w-4xl p-6">
        <LoadingState label="Verifying authenticated session" count={3} />
      </div>
    );
  }

  if (!accessToken || !profile) {
    return <Navigate to="/login" state={{ from: location }} replace />;
  }

  if (allowedRoles && !allowedRoles.includes(profile.role)) {
    return <UnauthorizedPage requiredRoles={allowedRoles} />;
  }

  return <>{children}</>;
}

