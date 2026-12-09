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
      className="flex items-start gap-2 rounded-lg border border-slate-200/90 border-l-2 border-l-amber-500 bg-white px-3.5 py-2 text-[11px] leading-relaxed text-slate-600 sm:items-center"
    >
      <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-500 sm:mt-0" aria-hidden="true" />
      <p>
        {lead && <span className="font-semibold text-slate-800">{lead} </span>}
        {children}
      </p>
    </div>
  );
}

