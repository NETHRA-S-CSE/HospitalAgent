import { useForm } from "react-hook-form";
import { toast } from "sonner";
import { StatusBadge } from "@/components/common/StatusBadge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

interface DisplayFilterValues {
  departmentFocus: string;
  occupancyWarningThreshold: number;
}

interface DashboardFilterPreviewFormProps {
  onApplyPreview?: (values: DisplayFilterValues) => void;
}

/** Lightweight React Hook Form + Sonner example for local UI view preferences only. */
export function DashboardFilterPreviewForm({
  onApplyPreview,
}: DashboardFilterPreviewFormProps) {
  const {
    register,
    handleSubmit,
    formState: { errors },
  } = useForm<DisplayFilterValues>({
    defaultValues: {
      departmentFocus: "ALL",
      occupancyWarningThreshold: 80,
    },
  });

  const onSubmit = (values: DisplayFilterValues) => {
    onApplyPreview?.(values);
    toast.info("Local view preference applied", {
      description: `Previewing ${values.departmentFocus} with ${values.occupancyWarningThreshold}% occupancy alert threshold (UI preview only — no hospital action executed).`,
    });
  };

  return (
    <Card>
      <CardHeader className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <CardTitle className="text-base font-semibold text-slate-900">
            Dashboard Alert Threshold Preview
          </CardTitle>
          <p className="text-xs text-slate-500">
            Local UI preference example using React Hook Form and Sonner notifications.
          </p>
        </div>
        <StatusBadge status="prototype" label="Local UI Only" />
      </CardHeader>
      <CardContent>
        <form
          onSubmit={handleSubmit(onSubmit)}
          className="grid gap-4 sm:grid-cols-3 sm:items-end"
        >
          <label className="space-y-1.5 text-xs font-medium text-slate-600">
            <span>Department Focus</span>
            <select
              {...register("departmentFocus")}
              className="h-10 w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-sm text-slate-900 transition focus:border-blue-600 focus:ring-2 focus:ring-blue-600/15 focus:outline-none"
            >
              <option value="ALL">All Departments</option>
              <option value="ER">Emergency (ER)</option>
              <option value="ICU">Intensive Care (ICU)</option>
              <option value="MED">General Medicine (MED)</option>
              <option value="SURG">Surgery (SURG)</option>
              <option value="PED">Pediatrics (PED)</option>
            </select>
          </label>

          <label className="space-y-1.5 text-xs font-medium text-slate-600">
            <span>Occupancy Warning Threshold (%)</span>
            <input
              type="number"
              {...register("occupancyWarningThreshold", {
                valueAsNumber: true,
                min: { value: 10, message: "Minimum threshold is 10%" },
                max: { value: 100, message: "Maximum threshold is 100%" },
              })}
              className="h-10 w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-sm text-slate-900 transition focus:border-blue-600 focus:ring-2 focus:ring-blue-600/15 focus:outline-none"
            />
            {errors.occupancyWarningThreshold && (
              <span className="block text-xs text-rose-600">
                {errors.occupancyWarningThreshold.message}
              </span>
            )}
          </label>

          <Button type="submit" variant="outline" className="h-10">
            Apply UI Preview
          </Button>
        </form>
      </CardContent>
    </Card>
  );
}
