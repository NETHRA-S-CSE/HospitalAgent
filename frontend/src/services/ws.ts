/** Provisional WebSocket client utilities for HospitalAgent real-time updates. */

import { API_BASE_URL } from "@/services/api";

let activeSocket: WebSocket | null = null;

/** Convert configured HTTP(S) API base URL into a WS(S) `/ws/operations` URL. */
export function buildOperationsWsUrl(baseUrl: string = API_BASE_URL): string {
  const normalized = baseUrl.replace(/\/$/, "");
  if (normalized.startsWith("https://")) {
    return `wss://${normalized.slice("https://".length)}/ws/operations`;
  }
  if (normalized.startsWith("http://")) {
    return `ws://${normalized.slice("http://".length)}/ws/operations`;
  }
  return `ws://${normalized}/ws/operations`;
}

export function setActiveOperationsSocket(socket: WebSocket | null): void {
  activeSocket = socket;
}

/** Ask the active WebSocket connection to emit a fresh overview snapshot. */
export function sendOperationsWsRefresh(): boolean {
  if (activeSocket && activeSocket.readyState === WebSocket.OPEN) {
    activeSocket.send("refresh");
    return true;
  }
  return false;
}

