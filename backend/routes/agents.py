"""Agent orchestration routes connecting FastAPI to ready Member 1 LangGraph agents."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from backend.auth.dependencies import AuthenticatedUser, get_current_user, require_roles
from backend.database.connection import get_db
from backend.schemas.agents import (
    AgentActivityResponse,
    AgentAnalyzeRequest,
    AgentAnalyzeResponse,
)
from backend.services.agent_service import execute_agent_analysis, list_agent_activity
from backend.services.ws_manager import ws_manager
from intelligence.forecasting.bed_forecast import InvalidDepartmentError

router = APIRouter(prefix="/api/v1/agents", tags=["Agents"])


@router.get("/activity", response_model=AgentActivityResponse)
async def get_agent_activity(
    limit: int = Query(default=25, ge=1, le=100),
    _: AuthenticatedUser = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AgentActivityResponse:
    """List Member 1 module implementation readiness and recent persisted agent_runs."""
    return list_agent_activity(db, limit=limit)


@router.post("/analyze", response_model=AgentAnalyzeResponse)
async def run_agent_analysis(
    payload: AgentAnalyzeRequest,
    current_user: AuthenticatedUser = Depends(
        require_roles("coordinator", "operations_manager", "admin")
    ),
    db: Session = Depends(get_db),
) -> AgentAnalyzeResponse:
    """Execute implemented Member 1 LangGraph agents against PostgreSQL & Member 2 tools."""
    try:
        response = execute_agent_analysis(db, payload=payload, requester=current_user)
    except (InvalidDepartmentError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    await ws_manager.broadcast_json(
        {
            "type": "agent_run_recorded",
            "event_id": response.event_id,
            "department_code": response.department_code,
            "run_count": len(response.runs),
            "staged_approval_ids": response.staged_approval_ids,
        }
    )
    return response
