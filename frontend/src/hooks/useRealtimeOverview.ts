import { useEffect } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { buildOperationsWsUrl, setActiveOperationsSocket } from "@/services/ws";
import { useUiStore } from "@/store/uiStore";
import type { OperationsWsEvent } from "@/types/hospital";

const MAX_RECONNECT_DELAY_MS = 15_000;

/** Maintain a single provisional WebSocket connection synced with TanStack Query. */
export function useRealtimeOverview() {
  const queryClient = useQueryClient();
  const setWsState = useUiStore((state) => state.setWsState);

  useEffect(() => {
    if (typeof WebSocket === "undefined") {
      setWsState("offline");
      return;
    }

    let cancelled = false;
    let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
    let socket: WebSocket | null = null;
    let attempt = 0;

    const connect = () => {
      if (cancelled) return;
      setWsState(attempt === 0 ? "connecting" : "reconnecting");

      try {
        socket = new WebSocket(buildOperationsWsUrl());
      } catch {
        setWsState("offline");
        return;
      }

      socket.onopen = () => {
        if (cancelled) return;
        attempt = 0;
        setActiveOperationsSocket(socket);
        setWsState("connected");
      };

      socket.onmessage = (messageEvent) => {
        if (cancelled) return;
        try {
          const parsed = JSON.parse(String(messageEvent.data)) as OperationsWsEvent;
          if (parsed.event === "overview_snapshot" && parsed.data) {
            queryClient.setQueryData(["overview"], parsed.data);
            setWsState("connected", parsed.timestamp);
          }
        } catch {
          // Ignore malformed frames cleanly
        }
      };

      socket.onerror = () => {
        if (!cancelled) {
          setWsState("reconnecting");
        }
      };

      socket.onclose = () => {
        setActiveOperationsSocket(null);
        if (cancelled) return;
        attempt += 1;
        const delay = Math.min(1000 * Math.pow(2, attempt - 1), MAX_RECONNECT_DELAY_MS);
        setWsState("reconnecting");
        reconnectTimer = setTimeout(connect, delay);
      };
    };

    connect();

    return () => {
      cancelled = true;
      setActiveOperationsSocket(null);
      if (reconnectTimer) {
        clearTimeout(reconnectTimer);
      }
      if (socket && (socket.readyState === WebSocket.OPEN || socket.readyState === WebSocket.CONNECTING)) {
        socket.close();
      }
    };
  }, [queryClient, setWsState]);
}

