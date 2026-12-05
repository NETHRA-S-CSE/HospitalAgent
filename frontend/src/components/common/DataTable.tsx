import type { ReactNode } from "react";
import { EmptyState } from "@/components/common/EmptyState";
import { cn } from "@/lib/utils";

export interface TableColumn<T> {
  key: string;
  header: string;
  render: (row: T) => ReactNode;
  className?: string;
  headerClassName?: string;
}

interface DataTableProps<T> {
  rows: T[];
  columns: Array<TableColumn<T>>;
  getRowKey: (row: T) => string | number;
  getRowClassName?: (row: T) => string;
  onRowClick?: (row: T) => void;
  emptyTitle: string;
  emptyDescription: string;
  emptyAction?: ReactNode;
  ariaLabel: string;
}

export function DataTable<T>({
  rows,
  columns,
  getRowKey,
  getRowClassName,
  onRowClick,
  emptyTitle,
  emptyDescription,
  emptyAction,
  ariaLabel,
}: DataTableProps<T>) {
  if (rows.length === 0) {
    return (
      <EmptyState
        title={emptyTitle}
        description={emptyDescription}
        action={emptyAction}
      />
    );
  }

  return (
    <div className="overflow-hidden rounded-2xl border border-slate-200/80 bg-white shadow-[0_1px_2px_0_rgba(15,23,42,0.04)]">
      <div className="overflow-x-auto">
        <table aria-label={ariaLabel} className="min-w-full divide-y divide-slate-200/80 text-left text-sm">
          <thead className="bg-slate-50/75 text-[11px] font-semibold tracking-wider text-slate-500 uppercase">
            <tr>
              {columns.map((column) => (
                <th
                  key={column.key}
                  scope="col"
                  className={cn("px-4 py-3.5 whitespace-nowrap", column.headerClassName)}
                >
                  {column.header}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100 bg-white text-slate-700">
            {rows.map((row) => (
              <tr
                key={getRowKey(row)}
                onClick={onRowClick ? () => onRowClick(row) : undefined}
                className={cn(
                  "transition-colors hover:bg-blue-50/35",
                  onRowClick && "cursor-pointer",
                  getRowClassName?.(row)
                )}
              >
                {columns.map((column) => (
                  <td
                    key={column.key}
                    className={cn("px-4 py-3.5 align-top whitespace-nowrap", column.className)}
                  >
                    {column.render(row)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
