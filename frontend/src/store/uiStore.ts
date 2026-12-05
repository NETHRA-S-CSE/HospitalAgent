import { create } from "zustand";
import type { WebSocketStatus } from "@/types/hospital";

interface UiState {
  isSidebarCollapsed: boolean;
  isMobileNavOpen: boolean;
  wsStatus: WebSocketStatus;
  lastWsSyncAt: string | null;
  toggleSidebar: () => void;
  setSidebarCollapsed: (collapsed: boolean) => void;
  setMobileNavOpen: (open: boolean) => void;
  toggleMobileNav: () => void;
  setWsState: (status: WebSocketStatus, lastSyncAt?: string | null) => void;
}

/** Zustand store strictly for client-side layout/UI and socket connection state. */
export const useUiStore = create<UiState>((set) => ({
  isSidebarCollapsed: false,
  isMobileNavOpen: false,
  wsStatus: "connecting",
  lastWsSyncAt: null,
  toggleSidebar: () =>
    set((state) => ({ isSidebarCollapsed: !state.isSidebarCollapsed })),
  setSidebarCollapsed: (collapsed) => set({ isSidebarCollapsed: collapsed }),
  setMobileNavOpen: (open) => set({ isMobileNavOpen: open }),
  toggleMobileNav: () =>
    set((state) => ({ isMobileNavOpen: !state.isMobileNavOpen })),
  setWsState: (wsStatus, lastSyncAt) =>
    set((state) => ({
      wsStatus,
      lastWsSyncAt: lastSyncAt !== undefined ? lastSyncAt : state.lastWsSyncAt,
    })),
}));
