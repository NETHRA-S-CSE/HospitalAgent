"""WebSocket connection manager for HospitalAgent real-time updates."""

from typing import Any

from fastapi import WebSocket


class ConnectionManager:
    """Manage active WebSocket clients and safe JSON broadcasts."""

    def __init__(self) -> None:
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket) -> None:
        """Accept and register a new WebSocket connection."""
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket) -> None:
        """Remove a WebSocket connection if present."""
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def send_json(self, websocket: WebSocket, payload: dict[str, Any]) -> None:
        """Send a JSON payload to a single WebSocket client."""
        await websocket.send_json(payload)

    async def broadcast_json(self, payload: dict[str, Any]) -> None:
        """Broadcast a JSON payload to all active clients, pruning broken sockets."""
        disconnected: list[WebSocket] = []
        for connection in list(self.active_connections):
            try:
                await connection.send_json(payload)
            except Exception:
                disconnected.append(connection)
        for connection in disconnected:
            self.disconnect(connection)


ws_manager = ConnectionManager()

