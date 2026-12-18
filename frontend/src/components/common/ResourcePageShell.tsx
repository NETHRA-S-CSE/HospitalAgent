import type { ComponentType, ReactNode } from "react";
import { RefreshCw } from "lucide-react";
import { ErrorState } from "@/components/common/ErrorState";
import { LoadingState } from "@/components/common/LoadingState";
import { NoticeBanner } from "@/components/common/NoticeBanner";
import { PageHeader } from "@/components/common/PageHeader";
import { StatusBadge } from "@/components/common/StatusBadge";
import { Button } from "@/components/ui/button";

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
      <NoticeBanner lead="Synthetic Operational View:">
        Displaying live operational data using synthetic prototype records. Resource mutations
        require authorization in Approval Center.
      </NoticeBanner>

      <PageHeader
        title={title}
        description={description}
        icon={icon}
        badges={
          <>
            <StatusBadge status="prototype" label="Operational View" />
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
          hint="Verify the backend API server is running and reachable."
          onRetry={onRefresh}
        />
      )}

      {!isLoading && !error && children}
    </div>
  );
}
