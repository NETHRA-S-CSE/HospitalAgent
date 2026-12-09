"""Automated tests for HospitalAgent provisional WebSocket endpoints."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.auth.dependencies import AuthenticatedUser
from backend.database import connection as db_connection
from backend.database.connection import Base
from backend.database.seed import seed_database
from backend.main import app
from backend.services.ws_manager import ConnectionManager


@pytest.fixture()
def isolated_ws_db(monkeypatch: pytest.MonkeyPatch):
    """Provide an isolated seeded SQLite SessionLocal for WebSocket tests."""
    test_engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=test_engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    with TestingSessionLocal() as session:
        seed_database(session)

    monkeypatch.setattr(db_connection, "SessionLocal", TestingSessionLocal)
    yield TestingSessionLocal
    Base.metadata.drop_all(bind=test_engine)
    test_engine.dispose()


def test_websocket_operations_snapshot_ping_and_refresh(
    isolated_ws_db, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify /ws/operations authenticates caller, sends overview_snapshot, and handles commands."""
    monkeypatch.setattr(
        "backend.routes.ws.resolve_user_from_token",
        lambda token, session: AuthenticatedUser(
            user_id="ws-test-user",
            email="ws@hospital.org",
            full_name="WS Test",
            role="coordinator",
        ),
    )

    with TestClient(app) as client:
        with client.websocket_connect(
            "/ws/operations", headers={"Authorization": "Bearer test-ws-token"}
        ) as websocket:
            initial = websocket.receive_json()
            assert initial["event"] == "overview_snapshot"
            assert initial["contract_status"] == "provisional"
            assert initial["data"]["total_beds"] == 15
            assert initial["data"]["available_beds"] == 6

            websocket.send_text("ping")
            pong = websocket.receive_json()
            assert pong["event"] == "pong"
            assert pong["contract_status"] == "provisional"

            websocket.send_text("refresh")
            refreshed = websocket.receive_json()
            assert refreshed["event"] == "overview_snapshot"
            assert refreshed["data"]["total_staff"] == 12

            websocket.send_text("status")
            ack = websocket.receive_json()
            assert ack["event"] == "ack"
            assert ack["received"] == "status"


def test_connection_manager_prunes_broken_sockets() -> None:
    """Verify broadcast_json removes sockets that fail during send."""
    manager = ConnectionManager()
    healthy_ws = MagicMock()
    healthy_ws.accept = AsyncMock()
    healthy_ws.send_json = AsyncMock()

    broken_ws = MagicMock()
    broken_ws.accept = AsyncMock()
    broken_ws.send_json = AsyncMock(side_effect=RuntimeError("Socket closed"))

    async def exercise() -> None:
        await manager.connect(healthy_ws)
        await manager.connect(broken_ws)
        assert len(manager.active_connections) == 2

        await manager.broadcast_json({"event": "ping"})
        assert manager.active_connections == [healthy_ws]
        healthy_ws.send_json.assert_awaited_once_with({"event": "ping"})

    asyncio.run(exercise())

