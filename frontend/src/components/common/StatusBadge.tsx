import type { ReactNode } from "react";
import { Badge, type BadgeVariant } from "@/components/ui/badge";

export type OperationalStatus =
  | "healthy"
  | "warning"
  | "critical"
  | "offline"
  | "prototype"
  | "coming_soon";

const STATUS_STYLE: Record<
  OperationalStatus,
  { variant: BadgeVariant; dotClass: string }
> = {
  healthy: { variant: "success", dotClass: "bg-emerald-500" },
  warning: { variant: "warning", dotClass: "bg-amber-500" },
  critical: { variant: "danger", dotClass: "bg-rose-500" },
  offline: { variant: "danger", dotClass: "bg-rose-600" },
  prototype: { variant: "default", dotClass: "bg-blue-600" },
  coming_soon: { variant: "neutral", dotClass: "bg-slate-400" },
};

interface StatusBadgeProps {
  status: OperationalStatus;
  label: string;
  icon?: ReactNode;
}

export function StatusBadge({ status, label, icon }: StatusBadgeProps) {
  const style = STATUS_STYLE[status];
  return (
    <Badge variant={style.variant}>
      {icon ?? <span className={`h-2 w-2 rounded-full ${style.dotClass}`} aria-hidden="true" />}
      {label}
    </Badge>
  );
}
