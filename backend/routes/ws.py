"""Provisional WebSocket endpoint for real-time HospitalAgent operational updates."""

import asyncio
from datetime import datetime, timezone
import json
from typing import Any

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect, status as http_status

from backend.auth.dependencies import resolve_user_from_token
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


def _extract_bearer_token(header_value: str | None) -> str | None:
    """Extract raw token from an Authorization Bearer header."""
    if not header_value:
        return None
    parts = header_value.strip().split(" ", 1)
    if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
        return parts[1].strip()
    return None


@router.websocket("/ws/operations")
async def operations_websocket(websocket: WebSocket) -> None:
    """Authenticate caller and stream provisional hospital overview snapshots."""
    token = _extract_bearer_token(websocket.headers.get("authorization"))

    await websocket.accept()
    try:
        if not token:
            raw_auth = await asyncio.wait_for(websocket.receive_text(), timeout=5.0)
            parsed = json.loads(raw_auth)
            if isinstance(parsed, dict) and parsed.get("type") == "auth":
                candidate = parsed.get("token")
                if isinstance(candidate, str) and candidate.strip():
                    token = candidate.strip()

        if not token:
            await websocket.close(code=http_status.WS_1008_POLICY_VIOLATION)
            return

        with db_connection.SessionLocal() as session:
            resolve_user_from_token(token, session)
    except (asyncio.TimeoutError, json.JSONDecodeError, HTTPException):
        await websocket.close(code=http_status.WS_1008_POLICY_VIOLATION)
        return

    ws_manager.active_connections.append(websocket)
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

