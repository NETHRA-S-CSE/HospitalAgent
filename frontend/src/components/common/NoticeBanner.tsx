import type { ReactNode } from "react";
import { AlertTriangle } from "lucide-react";

interface NoticeBannerProps {
  lead?: string;
  children: ReactNode;
}

export function NoticeBanner({ lead, children }: NoticeBannerProps) {
  return (
    <div
      role="note"
      className="flex items-start gap-2.5 rounded-xl border border-amber-200/80 border-l-4 border-l-amber-500 bg-white px-4 py-2.5 text-xs leading-relaxed text-slate-700 shadow-[0_1px_2px_rgba(15,23,42,0.03)] sm:items-center"
    >
      <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-500 sm:mt-0" aria-hidden="true" />
      <p>
        {lead && <span className="font-semibold text-slate-900">{lead} </span>}
        {children}
      </p>
    </div>
  );
}

