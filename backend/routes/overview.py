"""Provisional REST route for HospitalAgent operational overview KPIs."""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.database.connection import get_db
from backend.schemas.overview import HospitalOverviewResponse
from backend.services.overview_service import get_hospital_overview

router = APIRouter(prefix="/api/v1", tags=["Overview (Provisional)"])


@router.get("/overview", response_model=HospitalOverviewResponse)
def read_hospital_overview(db: Session = Depends(get_db)) -> HospitalOverviewResponse:
    """Return operational hospital KPIs computed from current database records."""
    return get_hospital_overview(db)
