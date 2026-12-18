import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { LiveForecastPanel } from "@/components/forecasts/LiveForecastPanel";
import { useAuthStore } from "@/store/authStore";

function renderPanel(ui: React.ReactElement) {
  const qc = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(<QueryClientProvider client={qc}>{ui}</QueryClientProvider>);
}

describe("LiveForecastPanel (Stage 4 Integration)", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    useAuthStore.setState({
      isInitializing: false,
      accessToken: "test-jwt",
      profile: null,
    });
  });

  it("renders actual vs forecasted values, freshness metadata, and only supported bed horizons", async () => {
    const user = userEvent.setup();
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(
        JSON.stringify({
          department: "ER",
          department_code: "ER",
          forecast_hours: 6,
          horizon_label: "6h",
          issue_timestamp: "2026-12-18T09:00:00+00:00",
          target_timestamp: "2026-12-18T15:00:00+00:00",
          current_occupancy: 2,
          total_capacity: 3,
          available_beds: 1,
          reserved_beds: 0,
          maintenance_beds: 0,
          predicted_occupied_beds: 3,
          predicted_unmet_bed_demand: 1,
          overflow_event_threshold: 0.5,
          overflow_event_predicted: true,
          predicted_demand: 4,
          predicted_shortage: 1,
          predicted_additional_demand_proxy: 2,
          data_source: "intelligence",
          model_version: "bed_xgb_v1.0.0",
          synthetic_only: true,
          is_clinically_validated: false,
          generated_at: "2026-12-18T09:00:01+00:00",
          history_is_synthetic: true,
          history_row_count: 175,
          data_freshness: {
            row_count: 175,
            latest_timestamp: "2026-12-18T09:00:00+00:00",
          },
          warnings: [],
          assumptions: [],
        }),
        { status: 200 }
      )
    );

    renderPanel(<LiveForecastPanel domain="beds" />);

    await waitFor(() => {
      expect(screen.getByText("3 beds")).toBeInTheDocument();
    });
    expect(screen.getByText("2 / 3 beds")).toBeInTheDocument();
    expect(screen.getByText(/175 hourly rows/i)).toBeInTheDocument();
    expect(screen.getByText(/bed_xgb_v1.0.0/i)).toBeInTheDocument();
    expect(screen.getByText(/SYNTHETIC PROTOTYPE/i)).toBeInTheDocument();

    // Only supported horizons (1h, 6h, 12h, 24h) — no 7-day bed extrapolation
    const horizonSelect = screen.getByLabelText("Forecast horizon (beds)");
    const optionValues = Array.from(horizonSelect.querySelectorAll("option")).map((o) => o.value);
    expect(optionValues).toEqual(["1", "6", "12", "24"]);

    await user.selectOptions(horizonSelect, "24");
    await waitFor(() => {
      expect(fetchSpy).toHaveBeenCalledWith(
        expect.stringContaining("/api/v1/forecasts/beds?department_code=ER&hours=24"),
        expect.any(Object)
      );
    });
  });

  it("displays explicit warning without fabricating numbers when history is insufficient", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(
        JSON.stringify({
          detail: "INSUFFICIENT_HISTORY: found 0 rows, requires >= 169 consecutive hourly rows.",
        }),
        { status: 422 }
      )
    );

    renderPanel(<LiveForecastPanel domain="beds" />);

    await waitFor(() => {
      expect(screen.getByText(/Forecast Unavailable/i)).toBeInTheDocument();
    });
    expect(screen.getByText(/INSUFFICIENT_HISTORY/i)).toBeInTheDocument();
  });

  it("renders staff horizons (8, 16, 24) and inventory horizons (1, 3, 7)", () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ detail: "INSUFFICIENT_HISTORY" }), { status: 422 })
    );

    renderPanel(
      <div>
        <LiveForecastPanel domain="staff" />
        <LiveForecastPanel domain="inventory" />
      </div>
    );

    const staffOpts = Array.from(
      screen.getByLabelText("Forecast horizon (staff)").querySelectorAll("option")
    ).map((o) => o.value);
    expect(staffOpts).toEqual(["8", "16", "24"]);

    const invOpts = Array.from(
      screen.getByLabelText("Forecast horizon (inventory)").querySelectorAll("option")
    ).map((o) => o.value);
    expect(invOpts).toEqual(["1", "3", "7"]);
  });
});

