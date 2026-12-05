import type { ComponentType } from "react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { cn } from "@/lib/utils";
import type { OperationalTone } from "@/types/hospital";

const TONE_STYLES: Record<OperationalTone, string> = {
  blue: "bg-blue-50 text-blue-700 ring-1 ring-blue-100",
  green: "bg-emerald-50 text-emerald-700 ring-1 ring-emerald-100",
  amber: "bg-amber-50 text-amber-700 ring-1 ring-amber-100",
  red: "bg-rose-50 text-rose-700 ring-1 ring-rose-100",
  slate: "bg-slate-100 text-slate-600 ring-1 ring-slate-200/80",
};

interface KpiCardProps {
  title: string;
  value: string | number;
  subtitle: string;
  icon: ComponentType<{ className?: string }>;
  tone?: OperationalTone;
}

export function KpiCard({
  title,
  value,
  subtitle,
  icon: Icon,
  tone = "blue",
}: KpiCardProps) {
  const iconTone = TONE_STYLES[tone];
  return (
    <Card className="overflow-hidden">
      <CardHeader className="flex-row items-center justify-between gap-3 space-y-0 pb-2">
        <CardTitle className="text-xs font-semibold tracking-wide text-slate-500 uppercase">
          {title}
        </CardTitle>
        <span
          className={cn(
            "flex h-10 w-10 shrink-0 items-center justify-center rounded-xl",
            iconTone
          )}
        >
          <Icon className="h-4 w-4" aria-hidden="true" />
        </span>
      </CardHeader>
      <CardContent>
        <div className="tabular-nums text-2xl font-bold tracking-tight text-slate-900 sm:text-3xl">
          {value}
        </div>
        <p className="mt-1.5 text-xs leading-relaxed text-slate-500">{subtitle}</p>
      </CardContent>
    </Card>
  );
}
