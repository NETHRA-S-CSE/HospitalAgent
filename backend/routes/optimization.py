"""Authenticated REST routes for Member 2 OR-Tools resource optimization."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import ValidationError
from sqlalchemy.orm import Session

from backend.auth.dependencies import AuthenticatedUser, require_roles
from backend.database.connection import get_db
from backend.routes.ws import build_overview_event
from backend.schemas.optimization import OptimizationRunRequest, OptimizationRunResponse
from backend.services.optimization_service import run_optimization_and_stage_proposal
from backend.services.snapshot_builder_service import SnapshotValidationError
from backend.services.ws_manager import ws_manager
from intelligence.optimization.schemas import (
    InvalidOptimizationInputError,
    MissingOptimizationPolicyError,
    StaleSnapshotError,
)

router = APIRouter(prefix="/api/v1/optimization", tags=["Optimization"])


@router.post("/run", response_model=OptimizationRunResponse)
async def run_optimization(
    payload: OptimizationRunRequest,
    current_user: AuthenticatedUser = Depends(
        require_roles("coordinator", "operations_manager", "admin")
    ),
    db: Session = Depends(get_db),
) -> OptimizationRunResponse:
    """Execute OR-Tools optimization on live snapshot and stage valid proposals for human approval."""
    try:
        response = run_optimization_and_stage_proposal(
            db,
            payload=payload,
            requester=current_user,
        )
    except MissingOptimizationPolicyError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"MISSING_POLICY: {exc}",
        ) from exc
    except StaleSnapshotError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"STALE_SNAPSHOT: {exc}",
        ) from exc
    except (InvalidOptimizationInputError, SnapshotValidationError, ValidationError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"INVALID_INPUT: {exc}",
        ) from exc

    if response.optimization_result.solver_status == "MODEL_INVALID":
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="MODEL_INVALID: Optimization solver reported invalid internal model.",
        )

    if response.approval_action is not None:
        await ws_manager.broadcast_json(build_overview_event())

    return response

