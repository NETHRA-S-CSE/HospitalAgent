import { Card, CardContent, CardHeader } from "@/components/ui/card";

interface LoadingStateProps {
  label?: string;
  count?: number;
}

export function LoadingState({
  label = "Loading hospital overview",
  count = 6,
}: LoadingStateProps) {
  return (
    <div
      role="status"
      aria-label={label}
      className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3"
    >
      {Array.from({ length: count }).map((_, index) => (
        <Card key={index} className="animate-pulse">
          <CardHeader>
            <div className="h-4 w-32 rounded bg-slate-200" />
          </CardHeader>
          <CardContent>
            <div className="mb-2 h-8 w-20 rounded bg-slate-200" />
            <div className="h-3 w-48 rounded bg-slate-100" />
          </CardContent>
        </Card>
      ))}
    </div>
  );
}
