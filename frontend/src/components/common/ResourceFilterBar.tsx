import { RotateCcw, Search } from "lucide-react";
import { Button } from "@/components/ui/button";

export interface FilterOption {
  value: string;
  label: string;
}

export interface SelectFilterConfig {
  id: string;
  label: string;
  value: string;
  onChange: (value: string) => void;
  options: FilterOption[];
  allLabel?: string;
}

interface ResourceFilterBarProps {
  searchValue: string;
  onSearchChange: (value: string) => void;
  searchPlaceholder: string;
  searchLabel?: string;
  filters: SelectFilterConfig[];
  totalCount: number;
  filteredCount: number;
  onReset: () => void;
}

export function ResourceFilterBar({
  searchValue,
  onSearchChange,
  searchPlaceholder,
  searchLabel = "Search",
  filters,
  totalCount,
  filteredCount,
  onReset,
}: ResourceFilterBarProps) {
  const hasActiveFilter =
    searchValue.trim().length > 0 || filters.some((filter) => filter.value !== "ALL");

  return (
    <div className="space-y-3 rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <label className="space-y-1 text-xs font-medium text-slate-700">
          <span>{searchLabel}</span>
          <div className="relative">
            <Search
              className="pointer-events-none absolute top-2.5 left-3 h-4 w-4 text-slate-400"
              aria-hidden="true"
            />
            <input
              type="search"
              value={searchValue}
              onChange={(event) => onSearchChange(event.target.value)}
              placeholder={searchPlaceholder}
              className="w-full rounded-lg border border-slate-300 bg-white py-2 pr-3 pl-9 text-sm text-slate-900 placeholder:text-slate-400 focus:border-blue-700 focus:outline-none"
            />
          </div>
        </label>

        {filters.map((filter) => (
          <label key={filter.id} className="space-y-1 text-xs font-medium text-slate-700">
            <span>{filter.label}</span>
            <select
              aria-label={filter.label}
              value={filter.value}
              onChange={(event) => filter.onChange(event.target.value)}
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-blue-700 focus:outline-none"
            >
              <option value="ALL">{filter.allLabel ?? "All"}</option>
              {filter.options.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
          </label>
        ))}
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-2.5 text-xs text-slate-500">
        <span>
          Showing <strong className="text-slate-800">{filteredCount}</strong> of{" "}
          <strong className="text-slate-800">{totalCount}</strong> records
        </span>
        {hasActiveFilter && (
          <Button variant="ghost" size="sm" onClick={onReset}>
            <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
            Reset filters
          </Button>
        )}
      </div>
    </div>
  );
}
