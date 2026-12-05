import type { HTMLAttributes } from "react";
import { cn } from "@/lib/utils";

export type BadgeVariant = "default" | "success" | "warning" | "danger" | "neutral";

const VARIANT_CLASSES: Record<BadgeVariant, string> = {
  default: "bg-blue-50/90 text-blue-900 border-blue-200/80",
  success: "bg-emerald-50/90 text-emerald-800 border-emerald-200/80",
  warning: "bg-amber-50/90 text-amber-900 border-amber-200/80",
  danger: "bg-rose-50/90 text-rose-800 border-rose-200/80",
  neutral: "bg-slate-100/90 text-slate-700 border-slate-200/80",
};

interface BadgeProps extends HTMLAttributes<HTMLSpanElement> {
  variant?: BadgeVariant;
}

export function Badge({ className, variant = "default", ...props }: BadgeProps) {
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium whitespace-nowrap",
        VARIANT_CLASSES[variant],
        className
      )}
      {...props}
    />
  );
}
