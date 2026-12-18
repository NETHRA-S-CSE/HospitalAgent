import { useMemo, useState } from "react";
import { useForm } from "react-hook-form";
import { BedDouble, CalendarPlus, CheckCircle2, ShieldAlert, Wrench, X } from "lucide-react";
import { toast } from "sonner";
import { LiveForecastPanel } from "@/components/forecasts/LiveForecastPanel";
import { DataTable, type TableColumn } from "@/components/common/DataTable";
import { KpiCard } from "@/components/common/KpiCard";
import { ResourceFilterBar } from "@/components/common/ResourceFilterBar";
import { ResourcePageShell } from "@/components/common/ResourcePageShell";
import { StatusBadge } from "@/components/common/StatusBadge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { useSubmitBedBookingRequest } from "@/hooks/useApprovals";
import { useBeds } from "@/hooks/useResources";
import { extractDepartmentOptions, formatLabel, mapResourceStatus } from "@/lib/resourceUtils";
import { useAuthStore } from "@/store/authStore";
import type { BedBookingRequestPayload, BedRecord } from "@/types/hospital";

const BED_STATUS_OPTIONS = [
  { value: "available", label: "Available" },
  { value: "occupied", label: "Occupied" },
  { value: "reserved", label: "Reserved" },
  { value: "maintenance", label: "Maintenance" },
];

export function BedManagementPage() {
  const { data: beds = [], isLoading, isFetching, error, refetch } = useBeds();
  const profile = useAuthStore((state) => state.profile);
  const submitBookingMutation = useSubmitBedBookingRequest();

  const [search, setSearch] = useState("");
  const [departmentFilter, setDepartmentFilter] = useState("ALL");
  const [statusFilter, setStatusFilter] = useState("ALL");
  const [requestedBed, setRequestedBed] = useState<BedRecord | null>(null);

  const canRequestBed = profile?.capabilities.can_submit_bed_requests ?? false;

  const {
    register,
    handleSubmit,
    reset,
    formState: { errors },
  } = useForm<BedBookingRequestPayload>({
    defaultValues: {
      bed_number: "",
      target_status: "reserved",
      priority: "routine",
      reason: "",
    },
  });

  const openRequestPanel = (bed: BedRecord) => {
    setRequestedBed(bed);
    reset({
      bed_number: bed.bed_number,
      target_status: "reserved",
      priority: bed.is_critical ? "urgent" : "routine",
      reason: "",
    });
  };

  const onSubmitBedRequest = async (values: BedBookingRequestPayload) => {
    try {
      const created = await submitBookingMutation.mutateAsync(values);
      toast.success(`Submitted request ${created.plan_reference} for ${values.bed_number}`, {
        description: "Pending Admin / Operations Manager approval before bed allocation updates.",
      });
      setRequestedBed(null);
      reset();
    } catch (err) {
      const message = err instanceof Error ? err.message : "Unable to submit bed booking request";
      toast.error("Bed request rejected", { description: message });
    }
  };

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
    ...(canRequestBed
      ? [
          {
            key: "request",
            header: "Booking Request",
            className: "text-right",
            headerClassName: "text-right",
            render: (bed: BedRecord) =>
              bed.status === "available" ? (
                <Button size="sm" variant="outline" onClick={() => openRequestPanel(bed)}>
                  <CalendarPlus className="h-3.5 w-3.5" aria-hidden="true" />
                  Request Bed
                </Button>
              ) : (
                <span className="text-xs text-slate-400">Unavailable</span>
              ),
          },
        ]
      : []),
  ];

  return (
    <ResourcePageShell
      title="Bed Management"
      description="Live hospital bed capacity, ward occupancy, and human-gated booking requests."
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

      <LiveForecastPanel domain="beds" />

      {requestedBed && (
        <Card data-testid="bed-booking-panel" className="border-blue-200/90">
          <CardHeader className="flex flex-row items-center justify-between gap-2 border-b border-slate-100 pb-3">
            <div>
              <CardTitle className="text-base font-semibold text-slate-900">
                Submit Bed Booking Request — {requestedBed.bed_number}
              </CardTitle>
              <p className="text-xs text-slate-500">
                Creates a pending approval request requiring Admin / Operations Manager approval
                before reserving the bed.
              </p>
            </div>
            <Button
              variant="ghost"
              size="icon"
              aria-label="Close bed booking form"
              onClick={() => setRequestedBed(null)}
            >
              <X className="h-4 w-4" />
            </Button>
          </CardHeader>
          <CardContent className="pt-4">
            <form onSubmit={handleSubmit(onSubmitBedRequest)} className="space-y-4">
              <input type="hidden" {...register("bed_number")} />
              <div className="grid gap-4 sm:grid-cols-2">
                <label className="space-y-1.5 text-xs font-medium text-slate-600">
                  <span>Requested Bed State</span>
                  <select
                    aria-label="Requested Bed State"
                    {...register("target_status")}
                    className="h-10 w-full rounded-xl border border-slate-200 bg-white px-3 text-sm text-slate-900 focus:border-blue-600 focus:ring-2 focus:ring-blue-600/15 focus:outline-none"
                  >
                    <option value="reserved">Reserve Bed (Hold for Incoming Patient)</option>
                    <option value="occupied">Allocate Occupied</option>
                  </select>
                </label>

                <label className="space-y-1.5 text-xs font-medium text-slate-600">
                  <span>Clinical Priority</span>
                  <select
                    aria-label="Clinical Priority"
                    {...register("priority")}
                    className="h-10 w-full rounded-xl border border-slate-200 bg-white px-3 text-sm text-slate-900 focus:border-blue-600 focus:ring-2 focus:ring-blue-600/15 focus:outline-none"
                  >
                    <option value="routine">Routine Transfer</option>
                    <option value="urgent">Urgent Admission</option>
                    <option value="emergency">Emergency Surge</option>
                  </select>
                </label>
              </div>

              <div className="flex flex-col gap-3 sm:flex-row sm:items-end">
                <label className="flex-1 space-y-1.5 text-xs font-medium text-slate-600">
                  <span>Operational Justification (De-identified)</span>
                  <input
                    type="text"
                    placeholder="e.g. ER step-down overflow transfer (no patient PII)"
                    {...register("reason", {
                      required: "Justification reason is required",
                      minLength: { value: 5, message: "Minimum 5 characters" },
                    })}
                    className="h-10 w-full rounded-xl border border-slate-200 bg-white px-3 text-sm text-slate-900 focus:border-blue-600 focus:ring-2 focus:ring-blue-600/15 focus:outline-none"
                  />
                  {errors.reason && (
                    <span className="block text-xs text-rose-600">{errors.reason.message}</span>
                  )}
                </label>

                <Button
                  type="submit"
                  disabled={submitBookingMutation.isPending}
                  className="h-10 w-full shrink-0 sm:w-auto"
                >
                  <CalendarPlus className="h-4 w-4" aria-hidden="true" />
                  {submitBookingMutation.isPending ? "Submitting…" : "Submit Request"}
                </Button>
              </div>
            </form>
          </CardContent>
        </Card>
      )}
    </ResourcePageShell>
  );
}
