"""Provisional REST route for HospitalAgent operational overview KPIs."""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.auth.dependencies import ALLOWED_ROLES, AuthenticatedUser, require_roles
from backend.database.connection import get_db
from backend.schemas.overview import HospitalOverviewResponse
from backend.services.overview_service import get_hospital_overview

router = APIRouter(prefix="/api/v1", tags=["Overview (Provisional)"])


@router.get("/overview", response_model=HospitalOverviewResponse)
def read_hospital_overview(
    _current_user: AuthenticatedUser = Depends(require_roles(*ALLOWED_ROLES)),
    db: Session = Depends(get_db),
) -> HospitalOverviewResponse:
    """Return operational hospital KPIs computed from current database records."""
    return get_hospital_overview(db)
