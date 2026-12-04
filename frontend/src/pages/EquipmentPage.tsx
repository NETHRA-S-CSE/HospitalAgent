import { useMemo, useState } from "react";
import { Activity, CheckCircle2, Stethoscope, Wrench } from "lucide-react";
import { DataTable, type TableColumn } from "@/components/common/DataTable";
import { KpiCard } from "@/components/common/KpiCard";
import { ResourceFilterBar } from "@/components/common/ResourceFilterBar";
import { ResourcePageShell } from "@/components/common/ResourcePageShell";
import { StatusBadge } from "@/components/common/StatusBadge";
import { useEquipment } from "@/hooks/useResources";
import { extractDepartmentOptions, formatLabel, mapResourceStatus } from "@/lib/resourceUtils";
import type { EquipmentRecord } from "@/types/hospital";

const EQUIPMENT_STATUS_OPTIONS = [
  { value: "available", label: "Available" },
  { value: "in_use", label: "In Use" },
  { value: "reserved", label: "Reserved" },
  { value: "maintenance", label: "Maintenance" },
];

export function EquipmentPage() {
  const { data: equipment = [], isLoading, isFetching, error, refetch } = useEquipment();
  const [search, setSearch] = useState("");
  const [departmentFilter, setDepartmentFilter] = useState("ALL");
  const [statusFilter, setStatusFilter] = useState("ALL");

  const departmentOptions = useMemo(() => extractDepartmentOptions(equipment), [equipment]);

  const metrics = useMemo(() => {
    const total = equipment.length;
    const available = equipment.filter((item) => item.status === "available").length;
    const inUse = equipment.filter((item) => item.status === "in_use").length;
    const maintenance = equipment.filter((item) => item.status === "maintenance").length;
    return { total, available, inUse, maintenance };
  }, [equipment]);

  const filteredEquipment = useMemo(() => {
    const query = search.trim().toLowerCase();
    return equipment.filter((item) => {
      const matchesSearch =
        !query ||
        item.name.toLowerCase().includes(query) ||
        item.asset_tag.toLowerCase().includes(query);
      const matchesDept =
        departmentFilter === "ALL" || item.department?.code === departmentFilter;
      const matchesStatus = statusFilter === "ALL" || item.status === statusFilter;
      return matchesSearch && matchesDept && matchesStatus;
    });
  }, [equipment, search, departmentFilter, statusFilter]);

  const resetFilters = () => {
    setSearch("");
    setDepartmentFilter("ALL");
    setStatusFilter("ALL");
  };

  const columns: Array<TableColumn<EquipmentRecord>> = [
    {
      key: "asset_tag",
      header: "Asset Tag",
      render: (item) => <span className="font-semibold text-slate-900">{item.asset_tag}</span>,
    },
    {
      key: "name",
      header: "Equipment Name",
      render: (item) => <span>{item.name}</span>,
    },
    {
      key: "department",
      header: "Department / Location",
      render: (item) =>
        item.department ? (
          <span>
            {item.department.name}{" "}
            <span className="text-xs text-slate-500">
              ({item.department.code}
              {item.department.floor ? ` · ${item.department.floor}` : ""})
            </span>
          </span>
        ) : (
          <span className="text-slate-400">Central Pool</span>
        ),
    },
    {
      key: "utilization_pct",
      header: "Utilization",
      render: (item) => (
        <div className="flex items-center gap-2">
          <div className="h-2 w-16 overflow-hidden rounded-full bg-slate-200">
            <div
              className="h-full rounded-full bg-blue-900"
              style={{ width: `${Math.min(100, Math.max(0, item.utilization_pct))}%` }}
            />
          </div>
          <span className="text-xs text-slate-700">{item.utilization_pct}%</span>
        </div>
      ),
    },
    {
      key: "status",
      header: "Status",
      render: (item) => (
        <StatusBadge status={mapResourceStatus(item.status)} label={formatLabel(item.status)} />
      ),
    },
  ];

  return (
    <ResourcePageShell
      title="Equipment"
      description="Read-only hospital equipment availability, department location, utilization, and maintenance status."
      icon={Stethoscope}
      isLoading={isLoading}
      isFetching={isFetching}
      error={error}
      onRefresh={() => void refetch()}
      loadingLabel="Loading equipment catalog"
    >
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <KpiCard
          title="Total Equipment"
          value={metrics.total}
          subtitle="Tracked biomedical assets"
          icon={Stethoscope}
          tone="blue"
        />
        <KpiCard
          title="Available"
          value={metrics.available}
          subtitle="Ready for clinical deployment"
          icon={CheckCircle2}
          tone="green"
        />
        <KpiCard
          title="In Use"
          value={metrics.inUse}
          subtitle="Currently deployed"
          icon={Activity}
          tone="amber"
        />
        <KpiCard
          title="Under Maintenance"
          value={metrics.maintenance}
          subtitle="Offline for servicing"
          icon={Wrench}
          tone={metrics.maintenance > 0 ? "red" : "slate"}
        />
      </div>

      <ResourceFilterBar
        searchLabel="Search Asset Tag or Name"
        searchValue={search}
        onSearchChange={setSearch}
        searchPlaceholder="e.g. EQ-VENT-001 or Ventilator"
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
            label: "Status",
            value: statusFilter,
            onChange: setStatusFilter,
            options: EQUIPMENT_STATUS_OPTIONS,
            allLabel: "All Statuses",
          },
        ]}
        totalCount={equipment.length}
        filteredCount={filteredEquipment.length}
        onReset={resetFilters}
      />

      <DataTable
        ariaLabel="Hospital equipment table"
        rows={filteredEquipment}
        columns={columns}
        getRowKey={(item) => item.id}
        emptyTitle="No matching equipment found"
        emptyDescription="Adjust your search or filters, or verify that synthetic equipment data has been seeded."
      />
    </ResourcePageShell>
  );
}
