import type { OperationalStatus } from "@/components/common/StatusBadge";
import type { DepartmentSummary } from "@/types/hospital";

/** Build sorted dropdown options from department objects present on records. */
export function extractDepartmentOptions(
  records: Array<{ department: DepartmentSummary | null }>
): Array<{ value: string; label: string }> {
  const byCode = new Map<string, string>();
  for (const record of records) {
    if (record.department) {
      byCode.set(record.department.code, `${record.department.name} (${record.department.code})`);
    }
  }
  return Array.from(byCode.entries())
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([value, label]) => ({ value, label }));
}

/** Convert snake_case status or role identifiers into Title Case labels. */
export function formatLabel(value: string): string {
  return value
    .split("_")
    .filter(Boolean)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(" ");
}

/** Map resource status strings to semantic OperationalStatus badge variants. */
export function mapResourceStatus(status: string): OperationalStatus {
  switch (status.toLowerCase()) {
    case "available":
      return "healthy";
    case "occupied":
    case "in_use":
    case "on_duty":
      return "prototype";
    case "reserved":
    case "busy":
    case "off_duty":
      return "warning";
    case "maintenance":
    case "on_leave":
      return "critical";
    default:
      return "coming_soon";
  }
}
