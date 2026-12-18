"""Authenticated REST routes for Stage 8 asynchronous SimPy digital twin simulations."""

from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session, sessionmaker

from backend.auth.dependencies import AuthenticatedUser, get_current_user, require_roles
from backend.database.connection import get_db
from backend.schemas.simulation import (
    SimulationCatalogResponse,
    SimulationJobResponse,
    SimulationRunRequest,
)
from backend.services.simulation_service import (
    DuplicateSimulationJobError,
    UnknownScenarioError,
    create_simulation_job,
    get_simulation_job,
    list_simulation_catalog,
    run_simulation_background_task,
)
from intelligence.optimization.schemas import MissingOptimizationPolicyError

router = APIRouter(prefix="/api/v1/simulations", tags=["Simulations"])


@router.get("", response_model=SimulationCatalogResponse)
async def get_simulations(
    limit: int = Query(default=20, ge=1, le=100),
    _: AuthenticatedUser = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> SimulationCatalogResponse:
    """List Member 2 simulation scenarios and recent asynchronous simulation jobs."""
    return list_simulation_catalog(db, limit=limit)


@router.post(
    "/run",
    response_model=SimulationJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def trigger_simulation(
    payload: SimulationRunRequest,
    background_tasks: BackgroundTasks,
    current_user: AuthenticatedUser = Depends(
        require_roles("coordinator", "operations_manager", "admin")
    ),
    db: Session = Depends(get_db),
) -> SimulationJobResponse:
    """Queue an asynchronous SimPy digital twin run and return HTTP 202 + job_id."""
    try:
        job = create_simulation_job(db, payload=payload, requester=current_user)
    except UnknownScenarioError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except DuplicateSimulationJobError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except MissingOptimizationPolicyError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"MISSING_POLICY: {exc}",
        ) from exc

    job_session_factory = sessionmaker(
        autocommit=False,
        autoflush=False,
        bind=db.get_bind(),
    )
    background_tasks.add_task(
        run_simulation_background_task,
        job.job_id,
        session_factory=job_session_factory,
    )
    return job


@router.get("/{job_id}", response_model=SimulationJobResponse)
async def fetch_simulation_job(
    job_id: str,
    _: AuthenticatedUser = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> SimulationJobResponse:
    """Retrieve status and non-executable results for a queued/completed simulation job."""
    job = get_simulation_job(db, job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Simulation job '{job_id}' was not found.",
        )
    return job

