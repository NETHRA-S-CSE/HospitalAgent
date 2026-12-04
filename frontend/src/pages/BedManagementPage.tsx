import { useMemo, useState } from "react";
import { BedDouble, CheckCircle2, ShieldAlert, Wrench } from "lucide-react";
import { DataTable, type TableColumn } from "@/components/common/DataTable";
import { KpiCard } from "@/components/common/KpiCard";
import { ResourceFilterBar } from "@/components/common/ResourceFilterBar";
import { ResourcePageShell } from "@/components/common/ResourcePageShell";
import { StatusBadge } from "@/components/common/StatusBadge";
import { useBeds } from "@/hooks/useResources";
import { extractDepartmentOptions, formatLabel, mapResourceStatus } from "@/lib/resourceUtils";
import type { BedRecord } from "@/types/hospital";

const BED_STATUS_OPTIONS = [
  { value: "available", label: "Available" },
  { value: "occupied", label: "Occupied" },
  { value: "reserved", label: "Reserved" },
  { value: "maintenance", label: "Maintenance" },
];

export function BedManagementPage() {
  const { data: beds = [], isLoading, isFetching, error, refetch } = useBeds();
  const [search, setSearch] = useState("");
  const [departmentFilter, setDepartmentFilter] = useState("ALL");
  const [statusFilter, setStatusFilter] = useState("ALL");

  const departmentOptions = useMemo(() => extractDepartmentOptions(beds), [beds]);

  const metrics = useMemo(() => {
    const total = beds.length;
    const available = beds.filter((b) => b.status === "available").length;
    const occupied = beds.filter((b) => b.status === "occupied").length;
    const reserved = beds.filter((b) => b.status === "reserved").length;
    const maintenance = beds.filter((b) => b.status === "maintenance").length;
    const occupancyPct = total > 0 ? Math.round((occupied / total) * 1000) / 10 : 0;
    return { total, available, occupied, reserved, maintenance, occupancyPct };
  }, [beds]);

  const filteredBeds = useMemo(() => {
    const query = search.trim().toLowerCase();
    return beds.filter((bed) => {
      const matchesSearch =
        !query ||
        bed.bed_number.toLowerCase().includes(query) ||
        bed.ward_type.toLowerCase().includes(query);
      const matchesDept =
        departmentFilter === "ALL" || bed.department?.code === departmentFilter;
      const matchesStatus = statusFilter === "ALL" || bed.status === statusFilter;
      return matchesSearch && matchesDept && matchesStatus;
    });
  }, [beds, search, departmentFilter, statusFilter]);

  const resetFilters = () => {
    setSearch("");
    setDepartmentFilter("ALL");
    setStatusFilter("ALL");
  };

  const columns: Array<TableColumn<BedRecord>> = [
    {
      key: "bed_number",
      header: "Bed ID",
      render: (bed) => <span className="font-semibold text-slate-900">{bed.bed_number}</span>,
    },
    {
      key: "department",
      header: "Department",
      render: (bed) =>
        bed.department ? (
          <span>
            {bed.department.name}{" "}
            <span className="text-xs text-slate-500">({bed.department.code})</span>
          </span>
        ) : (
          <span className="text-slate-400">Unassigned</span>
        ),
    },
    {
      key: "ward_type",
      header: "Ward Type",
      render: (bed) => <span>{formatLabel(bed.ward_type)}</span>,
    },
    {
      key: "care_level",
      header: "Care Level",
      render: (bed) =>
        bed.is_critical ? (
          <StatusBadge status="critical" label="Critical Care" />
        ) : (
          <span className="text-xs text-slate-600">Standard</span>
        ),
    },
    {
      key: "status",
      header: "Status",
      render: (bed) => (
        <StatusBadge status={mapResourceStatus(bed.status)} label={formatLabel(bed.status)} />
      ),
    },
  ];

  return (
    <ResourcePageShell
      title="Bed Management"
      description="Read-only live hospital bed capacity, ward types, and occupancy status from PostgreSQL."
      icon={BedDouble}
      isLoading={isLoading}
      isFetching={isFetching}
      error={error}
      onRefresh={() => void refetch()}
      loadingLabel="Loading bed inventory"
    >
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <KpiCard
          title="Total Beds"
          value={metrics.total}
          subtitle={`${metrics.occupancyPct}% current occupancy`}
          icon={BedDouble}
          tone="blue"
        />
        <KpiCard
          title="Available Beds"
          value={metrics.available}
          subtitle="Ready for immediate allocation"
          icon={CheckCircle2}
          tone="green"
        />
        <KpiCard
          title="Occupied Beds"
          value={metrics.occupied}
          subtitle={`${metrics.reserved} reserved`}
          icon={ShieldAlert}
          tone="amber"
        />
        <KpiCard
          title="Under Maintenance"
          value={metrics.maintenance}
          subtitle="Temporarily offline"
          icon={Wrench}
          tone={metrics.maintenance > 0 ? "red" : "slate"}
        />
      </div>

      <ResourceFilterBar
        searchLabel="Search Bed ID or Ward"
        searchValue={search}
        onSearchChange={setSearch}
        searchPlaceholder="e.g. ICU-301 or emergency"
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
            id: "status",
            label: "Bed Status",
            value: statusFilter,
            onChange: setStatusFilter,
            options: BED_STATUS_OPTIONS,
            allLabel: "All Statuses",
          },
        ]}
        totalCount={beds.length}
        filteredCount={filteredBeds.length}
        onReset={resetFilters}
      />

      <DataTable
        ariaLabel="Hospital beds table"
        rows={filteredBeds}
        columns={columns}
        getRowKey={(bed) => bed.id}
        emptyTitle="No matching beds found"
        emptyDescription="Adjust your search or filters, or verify that synthetic bed data has been seeded."
      />
    </ResourcePageShell>
  );
}
