import { AlertTriangle, RotateCcw } from "lucide-react";
import { Button } from "@/components/ui/button";

interface ErrorStateProps {
  title?: string;
  message: string;
  hint?: string;
  onRetry?: () => void;
}

export function ErrorState({
  title = "Unable to reach FastAPI backend",
  message,
  hint,
  onRetry,
}: ErrorStateProps) {
  return (
    <div
      role="alert"
      className="flex flex-col justify-between gap-4 rounded-xl border border-rose-200 bg-rose-50 p-4 text-rose-900 sm:flex-row sm:items-center"
    >
      <div className="flex items-start gap-3">
        <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-rose-600" aria-hidden="true" />
        <div className="space-y-1 text-sm">
          <p className="font-semibold">{title}</p>
          <p className="text-rose-800">{message}</p>
          {hint && <p className="text-xs text-rose-700">{hint}</p>}
        </div>
      </div>

      {onRetry && (
        <Button variant="outline" size="sm" onClick={onRetry} className="shrink-0 border-rose-300 text-rose-900 hover:bg-rose-100">
          <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
          Retry
        </Button>
      )}
    </div>
  );
}
