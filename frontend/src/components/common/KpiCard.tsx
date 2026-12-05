import type { ComponentType } from "react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { cn } from "@/lib/utils";
import type { OperationalTone } from "@/types/hospital";

const TONE_STYLES: Record<
  OperationalTone,
  { icon: string; accent: string }
> = {
  blue: {
    icon: "bg-blue-50 text-blue-900 ring-1 ring-blue-100",
    accent: "border-t-2 border-t-blue-800",
  },
  green: {
    icon: "bg-emerald-50 text-emerald-700 ring-1 ring-emerald-100",
    accent: "border-t-2 border-t-emerald-600",
  },
  amber: {
    icon: "bg-amber-50 text-amber-700 ring-1 ring-amber-100",
    accent: "border-t-2 border-t-amber-500",
  },
  red: {
    icon: "bg-rose-50 text-rose-700 ring-1 ring-rose-100",
    accent: "border-t-2 border-t-rose-600",
  },
  slate: {
    icon: "bg-slate-100 text-slate-700 ring-1 ring-slate-200",
    accent: "border-t-2 border-t-slate-400",
  },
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
  const styles = TONE_STYLES[tone];
  return (
    <Card className={cn("overflow-hidden", styles.accent)}>
      <CardHeader className="flex-row items-center justify-between space-y-0 pb-2">
        <CardTitle className="text-xs font-semibold tracking-wide text-slate-500 uppercase">
          {title}
        </CardTitle>
        <span className={cn("rounded-xl p-2.5", styles.icon)}>
          <Icon className="h-4 w-4" aria-hidden="true" />
        </span>
      </CardHeader>
      <CardContent>
        <div className="tabular-nums text-3xl font-bold tracking-tight text-slate-900">
          {value}
        </div>
        <p className="mt-1.5 text-xs leading-relaxed text-slate-500">{subtitle}</p>
      </CardContent>
    </Card>
  );
}
