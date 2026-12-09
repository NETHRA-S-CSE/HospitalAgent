import { ArrowLeft, LogOut, ShieldAlert } from "lucide-react";
import { Link } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { formatLabel } from "@/lib/resourceUtils";
import { useAuthStore } from "@/store/authStore";
import type { UserRoleName } from "@/types/auth";

interface UnauthorizedPageProps {
  requiredRoles?: UserRoleName[];
}

export function UnauthorizedPage({ requiredRoles }: UnauthorizedPageProps) {
  const profile = useAuthStore((state) => state.profile);
  const signOut = useAuthStore((state) => state.signOut);

  return (
    <div className="mx-auto max-w-lg py-12">
      <Card>
        <CardHeader className="space-y-2 text-center">
          <span className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl bg-rose-50 text-rose-600 ring-1 ring-rose-100">
            <ShieldAlert className="h-6 w-6" aria-hidden="true" />
          </span>
          <CardTitle className="text-lg font-bold text-slate-900">
            Unauthorized Access (RBAC)
          </CardTitle>
        </CardHeader>
        <CardContent className="space-y-4 text-center text-sm text-slate-600">
          <p>
            Your signed-in role (
            <strong className="text-slate-900">
              {profile ? formatLabel(profile.role) : "Unknown"}
            </strong>
            ) does not have permission to access this screen.
          </p>
          {requiredRoles && requiredRoles.length > 0 && (
            <p className="text-xs text-slate-500">
              Required role(s):{" "}
              <span className="font-medium text-slate-700">
                {requiredRoles.map((role) => formatLabel(role)).join(", ")}
              </span>
            </p>
          )}
          <div className="flex flex-wrap justify-center gap-2.5 pt-2">
            <Link
              to="/"
              className="inline-flex h-9 items-center gap-2 rounded-xl bg-blue-800 px-4 text-sm font-medium text-white shadow-2xs hover:bg-blue-700"
            >
              <ArrowLeft className="h-4 w-4" aria-hidden="true" />
              Go to Command Center
            </Link>
            <Button variant="outline" onClick={() => void signOut()}>
              <LogOut className="h-4 w-4" aria-hidden="true" />
              Sign Out
            </Button>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}

