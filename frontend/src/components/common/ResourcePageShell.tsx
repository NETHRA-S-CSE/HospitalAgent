import type { ComponentType, ReactNode } from "react";
import { RefreshCw } from "lucide-react";
import { ErrorState } from "@/components/common/ErrorState";
import { LoadingState } from "@/components/common/LoadingState";
import { PageHeader } from "@/components/common/PageHeader";
import { StatusBadge } from "@/components/common/StatusBadge";
import { Button } from "@/components/ui/button";
import { API_BASE_URL } from "@/services/api";

interface ResourcePageShellProps {
  title: string;
  description: string;
  icon: ComponentType<{ className?: string }>;
  isLoading: boolean;
  isFetching: boolean;
  error: Error | null;
  onRefresh: () => void;
  loadingLabel: string;
  children: ReactNode;
}

export function ResourcePageShell({
  title,
  description,
  icon,
  isLoading,
  isFetching,
  error,
  onRefresh,
  loadingLabel,
  children,
}: ResourcePageShellProps) {
  return (
    <div className="space-y-6">
      <div
        role="note"
        className="rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-900"
      >
        <span className="font-semibold">Read-Only Synthetic Prototype View:</span> Displaying
        live PostgreSQL synthetic data via provisional APIs. Resource mutations and approvals are
        disabled in this milestone.
      </div>

      <PageHeader
        title={title}
        description={description}
        icon={icon}
        badges={
          <>
            <StatusBadge status="prototype" label="Read-Only" />
            <StatusBadge status="warning" label="Synthetic Prototype Data" />
          </>
        }
        actions={
          <Button variant="outline" onClick={onRefresh} disabled={isFetching}>
            <RefreshCw
              className={`h-4 w-4 ${isFetching ? "animate-spin" : ""}`}
              aria-hidden="true"
            />
            Refresh
          </Button>
        }
      />

      {isLoading && <LoadingState label={loadingLabel} count={4} />}

      {!isLoading && error && (
        <ErrorState
          message={error.message}
          hint={`Ensure FastAPI is running on ${API_BASE_URL} (uvicorn backend.main:app --reload).`}
          onRetry={onRefresh}
        />
      )}

      {!isLoading && !error && children}
    </div>
  );
}
