import { useMemo, useState } from "react";
import { Building2, UserCheck, Users, UserX } from "lucide-react";
import { LiveForecastPanel } from "@/components/forecasts/LiveForecastPanel";
import { DataTable, type TableColumn } from "@/components/common/DataTable";
import { KpiCard } from "@/components/common/KpiCard";
import { ResourceFilterBar } from "@/components/common/ResourceFilterBar";
import { ResourcePageShell } from "@/components/common/ResourcePageShell";
import { StatusBadge } from "@/components/common/StatusBadge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { useStaff } from "@/hooks/useResources";
import { extractDepartmentOptions, formatLabel, mapResourceStatus } from "@/lib/resourceUtils";
import type { StaffRecord } from "@/types/hospital";

const AVAILABILITY_OPTIONS = [
  { value: "available", label: "Available" },
  { value: "on_duty", label: "On Duty" },
  { value: "busy", label: "Busy" },
  { value: "off_duty", label: "Off Duty" },
  { value: "on_leave", label: "On Leave" },
];

const SHIFT_OPTIONS = [
  { value: "day", label: "Day" },
  { value: "evening", label: "Evening" },
  { value: "night", label: "Night" },
];

export function StaffManagementPage() {
  const { data: staff = [], isLoading, isFetching, error, refetch } = useStaff();
  const [search, setSearch] = useState("");
  const [departmentFilter, setDepartmentFilter] = useState("ALL");
  const [availabilityFilter, setAvailabilityFilter] = useState("ALL");
  const [shiftFilter, setShiftFilter] = useState("ALL");

  const departmentOptions = useMemo(() => extractDepartmentOptions(staff), [staff]);

  const metrics = useMemo(() => {
    const total = staff.length;
    const available = staff.filter((member) => member.availability_status === "available").length;
    const unavailable = total - available;

    const deptCounts = new Map<string, { name: string; total: number; available: number }>();
    for (const member of staff) {
      const code = member.department?.code ?? "UNASSIGNED";
      const name = member.department?.name ?? "Unassigned";
      const existing = deptCounts.get(code) ?? { name, total: 0, available: 0 };
      existing.total += 1;
      if (member.availability_status === "available") {
        existing.available += 1;
      }
      deptCounts.set(code, existing);
    }

    return {
      total,
      available,
      unavailable,
      departmentBreakdown: Array.from(deptCounts.entries()).sort(([a], [b]) =>
        a.localeCompare(b)
      ),
    };
  }, [staff]);

  const filteredStaff = useMemo(() => {
    const query = search.trim().toLowerCase();
    return staff.filter((member) => {
      const matchesSearch =
        !query ||
        member.full_name.toLowerCase().includes(query) ||
        member.employee_code.toLowerCase().includes(query) ||
        member.role.toLowerCase().includes(query);
      const matchesDept =
        departmentFilter === "ALL" || member.department?.code === departmentFilter;
      const matchesAvailability =
        availabilityFilter === "ALL" || member.availability_status === availabilityFilter;
      const matchesShift = shiftFilter === "ALL" || member.shift === shiftFilter;
      return matchesSearch && matchesDept && matchesAvailability && matchesShift;
    });
  }, [staff, search, departmentFilter, availabilityFilter, shiftFilter]);

  const resetFilters = () => {
    setSearch("");
    setDepartmentFilter("ALL");
    setAvailabilityFilter("ALL");
    setShiftFilter("ALL");
  };

  const columns: Array<TableColumn<StaffRecord>> = [
    {
      key: "employee_code",
      header: "Staff ID",
      render: (member) => (
        <span className="font-semibold text-slate-900">{member.employee_code}</span>
      ),
    },
    {
      key: "full_name",
      header: "Name",
      render: (member) => <span>{member.full_name}</span>,
    },
    {
      key: "role",
      header: "Role",
      render: (member) => <span>{formatLabel(member.role)}</span>,
    },
    {
      key: "department",
      header: "Department",
      render: (member) =>
        member.department ? (
          <span>
            {member.department.name}{" "}
            <span className="text-xs text-slate-500">({member.department.code})</span>
          </span>
        ) : (
          <span className="text-slate-400">Unassigned</span>
        ),
    },
    {
      key: "shift",
      header: "Shift",
      render: (member) => <span>{formatLabel(member.shift)}</span>,
    },
    {
      key: "workload_score",
      header: "Workload",
      render: (member) => <span>{member.workload_score}%</span>,
    },
    {
      key: "availability_status",
      header: "Availability",
      render: (member) => (
        <StatusBadge
          status={mapResourceStatus(member.availability_status)}
          label={formatLabel(member.availability_status)}
        />
      ),
    },
  ];

  return (
    <ResourcePageShell
      title="Staff Management"
      description="Read-only hospital clinician and support staff roster, shifts, and live availability."
      icon={Users}
      isLoading={isLoading}
      isFetching={isFetching}
      error={error}
      onRefresh={() => void refetch()}
      loadingLabel="Loading staff roster"
    >
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <KpiCard
          title="Total Staff"
          value={metrics.total}
          subtitle="Across active hospital rosters"
          icon={Users}
          tone="blue"
        />
        <KpiCard
          title="Available Staff"
          value={metrics.available}
          subtitle="Ready for assignment"
          icon={UserCheck}
          tone="green"
        />
        <KpiCard
          title="Unavailable / Busy"
          value={metrics.unavailable}
          subtitle="On duty, busy, or on leave"
          icon={UserX}
          tone="amber"
        />
        <KpiCard
          title="Departments Covered"
          value={metrics.departmentBreakdown.length}
          subtitle="Units with assigned staff"
          icon={Building2}
          tone="slate"
        />
      </div>

      {metrics.departmentBreakdown.length > 0 && (
        <Card>
          <CardHeader>
            <CardTitle className="text-sm font-semibold text-slate-900">
              Department-Wise Staff Distribution
            </CardTitle>
          </CardHeader>
          <CardContent className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
            {metrics.departmentBreakdown.map(([code, info]) => (
              <div key={code} className="rounded-lg border border-slate-200 bg-slate-50 p-3">
                <p className="text-xs font-semibold text-slate-700">
                  {info.name} ({code})
                </p>
                <p className="mt-1 text-lg font-bold text-slate-900">
                  {info.available} / {info.total}
                </p>
                <p className="text-[11px] text-slate-500">available of total</p>
              </div>
            ))}
          </CardContent>
        </Card>
      )}

      <ResourceFilterBar
        searchLabel="Search Name, ID, or Role"
        searchValue={search}
        onSearchChange={setSearch}
        searchPlaceholder="e.g. DOC-101 or nurse"
        filters={[
          {
            id: "department",
            label: "Department",
            value: departmentFilter,
            onChange: setDepartmentFilter,
            options: departmentOptions,
            allLabel: "All Departments",
          },
          {
            id: "availability",
            label: "Availability",
            value: availabilityFilter,
            onChange: setAvailabilityFilter,
            options: AVAILABILITY_OPTIONS,
            allLabel: "All Statuses",
          },
          {
            id: "shift",
            label: "Shift",
            value: shiftFilter,
            onChange: setShiftFilter,
            options: SHIFT_OPTIONS,
            allLabel: "All Shifts",
          },
        ]}
        totalCount={staff.length}
        filteredCount={filteredStaff.length}
        onReset={resetFilters}
      />

      <DataTable
        ariaLabel="Hospital staff table"
        rows={filteredStaff}
        columns={columns}
        getRowKey={(member) => member.id}
        emptyTitle="No matching staff members found"
        emptyDescription="Adjust your search or filters, or verify that synthetic staff data has been seeded."
      />

      <LiveForecastPanel domain="staff" />
    </ResourcePageShell>
  );
}
