"""Provisional WebSocket endpoint for real-time HospitalAgent operational updates."""

from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from backend.database import connection as db_connection
from backend.services.overview_service import get_hospital_overview
from backend.services.ws_manager import ws_manager

router = APIRouter(tags=["WebSockets (Provisional)"])


def _utc_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


def build_overview_event() -> dict[str, Any]:
    """Read current KPI snapshot using a short-lived DB session."""
    with db_connection.SessionLocal() as session:
        overview = get_hospital_overview(session)
    return {
        "event": "overview_snapshot",
        "contract_status": "provisional",
        "timestamp": _utc_iso(),
        "data": overview.model_dump(),
    }


@router.websocket("/ws/operations")
async def operations_websocket(websocket: WebSocket) -> None:
    """Stream provisional hospital overview snapshots and handle ping/refresh messages."""
    await ws_manager.connect(websocket)
    try:
        await ws_manager.send_json(websocket, build_overview_event())

        while True:
            raw_message = await websocket.receive_text()
            command = raw_message.strip().lower()
            if command == "ping":
                await ws_manager.send_json(
                    websocket,
                    {
                        "event": "pong",
                        "contract_status": "provisional",
                        "timestamp": _utc_iso(),
                    },
                )
            elif command == "refresh":
                await ws_manager.send_json(websocket, build_overview_event())
            else:
                await ws_manager.send_json(
                    websocket,
                    {
                        "event": "ack",
                        "contract_status": "provisional",
                        "timestamp": _utc_iso(),
                        "received": raw_message,
                    },
                )
    except WebSocketDisconnect:
        ws_manager.disconnect(websocket)
    except Exception:
        ws_manager.disconnect(websocket)

