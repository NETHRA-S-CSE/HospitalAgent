import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes } from "@/App";
import { buildOperationsWsUrl } from "@/services/ws";
import { useAuthStore } from "@/store/authStore";
import { useUiStore } from "@/store/uiStore";

const INITIAL_OVERVIEW = {
  total_departments: 5,
  total_beds: 15,
  available_beds: 6,
  occupied_beds: 6,
  reserved_beds: 2,
  maintenance_beds: 1,
  bed_occupancy_rate_pct: 40.0,
  total_staff: 12,
  available_staff: 7,
  total_inventory_items: 8,
  low_stock_inventory_count: 3,
  total_equipment: 10,
  available_equipment: 5,
  maintenance_equipment: 1,
  pending_approvals: 1,
  contract_status: "provisional",
};

class MockWebSocket {
  static readonly CONNECTING = 0;
  static readonly OPEN = 1;
  static readonly CLOSING = 2;
  static readonly CLOSED = 3;
  static instances: MockWebSocket[] = [];

  readyState = MockWebSocket.CONNECTING;
  url: string;
  sentMessages: string[] = [];
  onopen: (() => void) | null = null;
  onmessage: ((event: MessageEvent) => void) | null = null;
  onerror: (() => void) | null = null;
  onclose: (() => void) | null = null;

  constructor(url: string) {
    this.url = url;
    MockWebSocket.instances.push(this);
  }

  send(data: string) {
    this.sentMessages.push(data);
  }

  close() {
    this.readyState = MockWebSocket.CLOSED;
  }

  triggerOpen() {
    this.readyState = MockWebSocket.OPEN;
    this.onopen?.();
  }

  triggerMessage(payload: unknown) {
    this.onmessage?.({ data: JSON.stringify(payload) } as MessageEvent);
  }

  triggerClose() {
    this.readyState = MockWebSocket.CLOSED;
    this.onclose?.();
  }
}

describe("WebSocket Real-Time Updates", () => {
  const OriginalWebSocket = globalThis.WebSocket;

  beforeEach(() => {
    MockWebSocket.instances = [];
    vi.stubGlobal("WebSocket", MockWebSocket);
    useUiStore.setState({ wsStatus: "connecting", lastWsSyncAt: null });
    useAuthStore.setState({
      isInitializing: false,
      accessToken: "test-jwt-token",
      profile: {
        user_id: "coord-uuid",
        email: "coord@hospital.org",
        full_name: "Coordinator Test",
        role: "coordinator",
        capabilities: {
          can_view_operations: true,
          can_submit_bed_requests: true,
          can_view_all_approvals: false,
          can_decide_approvals: false,
          can_view_audit_logs: false,
          can_manage_roles: false,
        },
      },
      authError: null,
    });

    vi.spyOn(globalThis, "fetch").mockImplementation((input) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.endsWith("/health")) {
        return Promise.resolve(
          new Response(JSON.stringify({ status: "healthy", application: "HospitalAgent API" }), {
            status: 200,
          })
        );
      }
      if (url.endsWith("/api/v1/overview")) {
        return Promise.resolve(new Response(JSON.stringify(INITIAL_OVERVIEW), { status: 200 }));
      }
      return Promise.reject(new Error(`Unexpected URL: ${url}`));
    });
  });

  afterEach(() => {
    vi.restoreAllMocks();
    globalThis.WebSocket = OriginalWebSocket;
  });

  it("builds ws:// and wss:// URLs cleanly from HTTP(S) base URLs", () => {
    expect(buildOperationsWsUrl("http://127.0.0.1:8000")).toBe(
      "ws://127.0.0.1:8000/ws/operations"
    );
    expect(buildOperationsWsUrl("https://api.hospitalagent.dev/")).toBe(
      "wss://api.hospitalagent.dev/ws/operations"
    );
  });

  it("updates Command Center KPIs live from WebSocket snapshots and sends refresh", async () => {
    const user = userEvent.setup();
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });

    render(
      <QueryClientProvider client={queryClient}>
        <MemoryRouter initialEntries={["/"]}>
          <AppRoutes />
        </MemoryRouter>
      </QueryClientProvider>
    );

    await waitFor(() => {
      expect(screen.getByText("6 / 15")).toBeInTheDocument();
    });

    expect(MockWebSocket.instances).toHaveLength(1);
    const socket = MockWebSocket.instances[0];
    expect(socket.url).toContain("/ws/operations");

    act(() => {
      socket.triggerOpen();
      socket.triggerMessage({
        event: "overview_snapshot",
        contract_status: "provisional",
        timestamp: "2026-12-06T00:50:00Z",
        data: {
          ...INITIAL_OVERVIEW,
          available_beds: 8,
          occupied_beds: 4,
          bed_occupancy_rate_pct: 26.7,
        },
      });
    });

    await waitFor(() => {
      expect(screen.getByText("8 / 15")).toBeInTheDocument();
      expect(screen.getByText("API: healthy")).toBeInTheDocument();
      expect(screen.getByText("WS: connected")).toBeInTheDocument();
      expect(screen.getByText("Agents: Bed/Staff live · 4 conceptual")).toBeInTheDocument();
    });

    expect(socket.sentMessages).toContain(JSON.stringify({ type: "auth", token: "test-jwt-token" }));

    await user.click(screen.getByRole("button", { name: /refresh/i }));
    expect(socket.sentMessages).toContain("refresh");

    act(() => {
      socket.triggerClose();
    });

    await waitFor(() => {
      expect(screen.getByText("WS: reconnecting")).toBeInTheDocument();
    });
  });
});

