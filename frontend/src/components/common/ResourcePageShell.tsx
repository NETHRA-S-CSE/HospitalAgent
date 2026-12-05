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
        className="flex items-center gap-2 rounded-xl border border-amber-200/90 bg-amber-50/80 px-4 py-2.5 text-xs text-amber-950"
      >
        <span className="h-2 w-2 shrink-0 rounded-full bg-amber-500" aria-hidden="true" />
        <p>
          <span className="font-semibold">Read-Only Synthetic Prototype View:</span> Displaying
          live PostgreSQL synthetic data via provisional APIs. Resource mutations and approvals are
          disabled in this milestone.
        </p>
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
