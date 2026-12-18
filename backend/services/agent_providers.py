"""Member 3 backend providers adapting PostgreSQL & Member 2 ML/OR-Tools to Member 1 agents."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from agents.core.enums import DataSource, StaffShift
from agents.core.exceptions import (
    InvalidForecastError,
    InvalidResourceDataError,
    ProviderUnavailableError,
)
from agents.core.forecast_models import BedForecastRequest, BedForecastResult
from agents.core.planning_models import (
    OptimizationRequest as AgentBedOptimizationRequest,
    OptimizationResult as AgentBedOptimizationResult,
)
from agents.core.staff_forecast_models import (
    StaffForecastRequest,
    StaffForecastResult,
    StaffRoleRequirement,
)
from agents.core.staff_optimization_models import (
    StaffOptimizationRequest,
    StaffOptimizationResult,
    StaffRoleCoverage,
)
from agents.tools.optimization_adapter import InvalidOptimizationResponse
from agents.tools.staff_optimization_adapter import InvalidStaffOptimizationResponse
from backend.database.integration_models import DepartmentExtension
from backend.database.models import Bed, Department, StaffMember
from backend.services.forecast_service import generate_bed_forecast, generate_staff_forecast
from backend.services.policy_service import resolve_optimization_policy, resolve_staffing_policy
from backend.services.snapshot_builder_service import build_operational_snapshot
from intelligence.forecasting.bed_forecast import (
    InsufficientHistoryError,
    InvalidDepartmentError,
    InvalidOperationalInputError,
    UnsupportedHorizonError,
)
from intelligence.forecasting.staff_forecast import SUPPORTED_ROLES, UnsupportedRoleError
from intelligence.optimization.resource_optimizer import optimize_hospital_resources
from intelligence.optimization.schemas import (
    OptimizationResult as M2OptimizationResult,
    PatientAllocationRequest,
    StaffShiftRequirement,
)


_WARD_TYPE_FALLBACK = {
    "ER": "emergency",
    "ICU": "icu",
    "SURG": "surgical",
    "PED": "pediatric",
    "MED": "general",
}


def _to_aware_utc(dt: datetime | None) -> datetime:
    if dt is None:
        return datetime.now(timezone.utc)
    if dt.tzinfo is None or dt.utcoffset() is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _normalize_staff_role(role: str) -> str:
    cleaned = role.strip().lower()
    if cleaned in {"physician", "doctor"}:
        return "doctor"
    if cleaned in {"nurse", "rn"}:
        return "nurse"
    if cleaned in {"support", "technician"}:
        return "support"
    return cleaned


def _normalize_staff_status(status: str) -> str:
    cleaned = status.strip().lower()
    if cleaned in {"available", "on_duty", "busy", "off_duty", "on_leave"}:
        return cleaned
    return "off_duty"


class PostgresResourceProvider:
    """Implements Member 1 ResourceProvider using live PostgreSQL beds and departments."""

    def __init__(self, db: Session):
        self.db = db

    @property
    def data_source(self) -> DataSource:
        return DataSource.BACKEND

    def list_beds(self, department_code: str) -> list[dict]:
        code = department_code.strip().upper()
        dept = self.db.scalar(select(Department).where(Department.code == code))
        if dept is None:
            raise InvalidResourceDataError(f"Unknown department_code '{code}'.")

        dept_ext = self.db.scalar(
            select(DepartmentExtension).where(DepartmentExtension.department_id == dept.id)
        )
        ward_type = (
            dept_ext.ward_type.strip().lower()
            if dept_ext is not None and dept_ext.ward_type
            else _WARD_TYPE_FALLBACK.get(code, "general")
        )

        beds = list(
            self.db.scalars(
                select(Bed)
                .where(Bed.department_id == dept.id)
                .order_by(Bed.bed_number.asc())
            ).all()
        )
        return [
            {
                "bed_number": bed.bed_number,
                "department_code": code,
                "ward_type": ward_type,
                "status": bed.status.strip().lower(),
                "is_critical": bool(bed.is_critical),
                "updated_at": _to_aware_utc(bed.updated_at),
            }
            for bed in beds
        ]


class PostgresStaffResourceProvider:
    """Implements Member 1 StaffResourceProvider using live PostgreSQL staff rosters."""

    def __init__(self, db: Session):
        self.db = db

    @property
    def data_source(self) -> DataSource:
        return DataSource.BACKEND

    def list_staff(self, department_code: str, shift: str) -> list[dict]:
        code = department_code.strip().upper()
        shift_norm = StaffShift(shift.strip().lower()).value
        dept = self.db.scalar(select(Department).where(Department.code == code))
        if dept is None:
            raise InvalidResourceDataError(f"Unknown department_code '{code}'.")

        staff_rows = list(
            self.db.scalars(
                select(StaffMember)
                .options(joinedload(StaffMember.department))
                .where(
                    StaffMember.department_id == dept.id,
                    StaffMember.shift == shift_norm,
                )
                .order_by(StaffMember.employee_code.asc())
            ).all()
        )
        return [
            {
                "employee_code": member.employee_code,
                "department_code": code,
                "role": _normalize_staff_role(member.role),
                "shift": shift_norm,
                "availability_status": _normalize_staff_status(member.availability_status),
                "workload_score": float(member.workload_score),
                "updated_at": _to_aware_utc(member.updated_at),
            }
            for member in staff_rows
        ]


class IntelligenceBedForecastProvider:
    """Implements Member 1 ForecastProvider using Member 2's XGBoost bed demand forecaster."""

    def __init__(self, db: Session, *, model_dir: Path | None = None):
        self.db = db
        self.model_dir = model_dir

    @property
    def data_source(self) -> DataSource:
        return DataSource.INTELLIGENCE

    def predict_bed_demand(self, request: BedForecastRequest) -> dict:
        try:
            payload = generate_bed_forecast(
                self.db,
                department_code=request.department_code,
                hours=request.forecast_hours,
                model_dir=self.model_dir,
            )
        except (
            InsufficientHistoryError,
            InvalidDepartmentError,
            InvalidOperationalInputError,
            UnsupportedHorizonError,
        ) as exc:
            raise InvalidForecastError(str(exc)) from exc
        except FileNotFoundError as exc:
            raise ProviderUnavailableError(str(exc)) from exc

        additional_proxy = max(0, int(round(float(payload["predicted_additional_demand_proxy"]))))
        model_version = str(payload.get("model_version", "member2-xgboost"))

        result = BedForecastResult(
            snapshot_id=request.snapshot_id,
            department_code=request.department_code,
            forecast_hours=request.forecast_hours,
            predicted_additional_demand=additional_proxy,
            assumed_departures=0,
            data_source=self.data_source,
            generated_at=datetime.now(timezone.utc),
            assumptions=[
                f"Member 2 bed forecast model ({model_version}) from PostgreSQL history.",
                "Assumed departures fixed at 0 per BedAgent evidence protocol.",
                "Synthetic operational prototype data only; not clinically validated.",
            ],
        )
        return result.model_dump(mode="json")


class IntelligenceStaffForecastProvider:
    """Implements Member 1 StaffForecastProvider across doctor/nurse/support via Member 2."""

    def __init__(
        self,
        db: Session,
        *,
        policy_source: str = "synthetic_test_policy",
        staffing_policy: dict[str, Any] | None = None,
        model_dir: Path | None = None,
    ):
        self.db = db
        self.policy_source = policy_source
        self.staffing_policy = staffing_policy
        self.model_dir = model_dir

    @property
    def data_source(self) -> DataSource:
        return DataSource.INTELLIGENCE

    def predict_staff_demand(self, request: StaffForecastRequest) -> dict:
        validated_req = StaffForecastRequest.model_validate(request.model_dump())
        resolved_staffing_policy, effective_policy_source = resolve_staffing_policy(
            staffing_policy=self.staffing_policy,
            allow_synthetic_demo_policy=(self.policy_source == "synthetic_test_policy"),
        )
        role_requirements: list[StaffRoleRequirement] = []
        versions: list[str] = []

        for role in SUPPORTED_ROLES:
            try:
                payload = generate_staff_forecast(
                    self.db,
                    department_code=validated_req.department_code,
                    role=role,
                    hours=validated_req.forecast_hours,
                    target_shift=validated_req.shift.value,
                    staffing_policy=resolved_staffing_policy,
                    model_dir=self.model_dir,
                )
            except (
                InsufficientHistoryError,
                InvalidDepartmentError,
                InvalidOperationalInputError,
                UnsupportedHorizonError,
                UnsupportedRoleError,
            ) as exc:
                raise InvalidForecastError(str(exc)) from exc
            except FileNotFoundError as exc:
                raise ProviderUnavailableError(str(exc)) from exc

            raw_required = payload.get("required_staff")
            if raw_required is None:
                raise InvalidForecastError(
                    "Staffing policy minimums not configured; supply an explicit staffing policy."
                )
            required = max(0, int(raw_required))
            role_requirements.append(StaffRoleRequirement(role=role, required_staff=required))
            versions.append(str(payload.get("model_version", "member2-staff-xgb")))

        result = StaffForecastResult(
            snapshot_id=validated_req.snapshot_id,
            department_code=validated_req.department_code,
            shift=validated_req.shift,
            forecast_hours=validated_req.forecast_hours,
            role_requirements=role_requirements,
            data_source=self.data_source,
            generated_at=datetime.now(timezone.utc),
            assumptions=[
                f"Aggregated Member 2 staff forecasts ({', '.join(sorted(set(versions)))}) from PostgreSQL history.",
                f"Staffing minimums source: {effective_policy_source}.",
                "Covers doctor, nurse, and support roles on the requested shift.",
                "Synthetic operational prototype data only; not HR/clinically approved.",
            ],
        )
        return result.model_dump(mode="json")


class IntelligenceBedOptimizationProvider:
    """Implements Member 1 OptimizationProvider using Member 2 OR-Tools strict bed solver."""

    def __init__(
        self,
        db: Session,
        *,
        policy_source: str = "synthetic_test_policy",
        approved_policy: dict[str, Any] | None = None,
    ):
        self.db = db
        self.policy_source = policy_source
        self.approved_policy = approved_policy
        self.last_m2_result: M2OptimizationResult | None = None
        self.last_requests: list[PatientAllocationRequest] = []
        self.last_policy_source: str = policy_source

    @property
    def data_source(self) -> DataSource:
        return DataSource.INTELLIGENCE

    def optimize_beds(self, request: AgentBedOptimizationRequest) -> dict:
        now_utc = datetime.now(timezone.utc)
        end_utc = now_utc + timedelta(hours=request.forecast_hours)
        try:
            policy_res = resolve_optimization_policy(
                approved_policy=self.approved_policy,
                allow_synthetic_demo_policy=(self.policy_source == "synthetic_test_policy"),
                domain="bed",
                fulfillment_mode="strict",
            )
            snapshot = build_operational_snapshot(self.db, reference_time=now_utc)
            bed_requests = [
                PatientAllocationRequest(
                    request_id=f"{request.assessment_id[:12]}-bed-{idx + 1}",
                    patient_id=f"PAT-AGENT-{request.department_code}-{idx + 1}",
                    department_code=request.department_code,
                    priority_level="urgent",
                    start_time=now_utc,
                    end_time=end_utc,
                )
                for idx in range(request.projected_shortage)
            ]
            m2_result = optimize_hospital_resources(
                "bed",
                snapshot,
                policy=policy_res.policy,
                bed_requests=bed_requests,
                reference_time=now_utc,
            )
        except Exception as exc:
            raise InvalidOptimizationResponse(f"Bed optimization failed: {exc}") from exc

        self.last_m2_result = m2_result
        self.last_requests = bed_requests
        self.last_policy_source = policy_res.policy_source

        is_feasible = (
            m2_result.solver_status in {"optimal", "feasible"}
            and m2_result.fulfillment_status == "fulfilled"
        )
        covered = request.projected_shortage if is_feasible else 0
        status = "feasible" if is_feasible else "infeasible"
        constraints = [
            f"Member 2 OR-Tools bed optimization using {policy_res.policy_source}.",
            "Strict fulfillment required by Member 1 BedAgent OptimizationResult contract.",
            "Human approval and Stage 6 PostgreSQL revalidation mandatory before execution.",
        ]
        explanation = (
            f"OR-Tools found {len(m2_result.proposed_assignments)} feasible bed assignment(s) "
            f"for {request.department_code} (policy={policy_res.policy_source}, executable=False)."
            if is_feasible
            else (
                f"OR-Tools reported {m2_result.solver_status}/{m2_result.fulfillment_status} "
                f"for {request.projected_shortage} bed(s) in {request.department_code}."
            )
        )
        mapped = AgentBedOptimizationResult(
            assessment_id=request.assessment_id,
            snapshot_id=request.snapshot_id,
            department_code=request.department_code,
            status=status,
            requested_shortage=request.projected_shortage,
            covered_shortage=covered,
            constraints=constraints,
            explanation=explanation,
            data_source=self.data_source,
            executable=False,
        )
        return mapped.model_dump(mode="json")


class IntelligenceStaffOptimizationProvider:
    """Implements Member 1 StaffOptimizationProvider using Member 2 OR-Tools strict staff solver."""

    def __init__(
        self,
        db: Session,
        *,
        policy_source: str = "synthetic_test_policy",
        approved_policy: dict[str, Any] | None = None,
    ):
        self.db = db
        self.policy_source = policy_source
        self.approved_policy = approved_policy
        self.last_m2_result: M2OptimizationResult | None = None
        self.last_shifts: list[StaffShiftRequirement] = []
        self.last_policy_source: str = policy_source

    @property
    def data_source(self) -> DataSource:
        return DataSource.INTELLIGENCE

    def optimize_staff(self, request: StaffOptimizationRequest) -> dict:
        validated = StaffOptimizationRequest.model_validate(request.model_dump())
        now_utc = datetime.now(timezone.utc)
        end_utc = now_utc + timedelta(hours=validated.forecast_hours)
        try:
            policy_res = resolve_optimization_policy(
                approved_policy=self.approved_policy,
                allow_synthetic_demo_policy=(self.policy_source == "synthetic_test_policy"),
                domain="staff",
                fulfillment_mode="strict",
            )
            snapshot = build_operational_snapshot(self.db, reference_time=now_utc)
            staff_shifts = [
                StaffShiftRequirement(
                    shift_id=f"{validated.assessment_id[:10]}-stf-{idx + 1}",
                    department_code=validated.department_code,
                    role=item.role,  # type: ignore[arg-type]
                    shift_category=validated.shift.value,  # type: ignore[arg-type]
                    required_count=item.projected_shortage,
                    start_time=now_utc,
                    end_time=end_utc,
                )
                for idx, item in enumerate(validated.role_shortages)
            ]
            m2_result = optimize_hospital_resources(
                "staff",
                snapshot,
                policy=policy_res.policy,
                staff_shifts=staff_shifts,
                reference_time=now_utc,
            )
        except Exception as exc:
            raise InvalidStaffOptimizationResponse(f"Staff optimization failed: {exc}") from exc

        self.last_m2_result = m2_result
        self.last_shifts = staff_shifts
        self.last_policy_source = policy_res.policy_source

        is_feasible = (
            m2_result.solver_status in {"optimal", "feasible"}
            and m2_result.fulfillment_status == "fulfilled"
        )
        role_coverage = [
            StaffRoleCoverage(
                role=item.role,
                requested_shortage=item.projected_shortage,
                covered_shortage=item.projected_shortage if is_feasible else 0,
            )
            for item in validated.role_shortages
        ]
        total_req = sum(r.requested_shortage for r in role_coverage)
        total_cov = sum(r.covered_shortage for r in role_coverage)
        result = StaffOptimizationResult(
            assessment_id=validated.assessment_id,
            snapshot_id=validated.snapshot_id,
            forecast_id=validated.forecast_id,
            department_code=validated.department_code,
            shift=validated.shift,
            forecast_hours=validated.forecast_hours,
            status="feasible" if is_feasible else "infeasible",
            role_coverage=role_coverage,
            total_requested_shortage=total_req,
            total_covered_shortage=total_cov,
            total_remaining_shortage=total_req - total_cov,
            constraints=[
                f"Member 2 OR-Tools staff optimization using {policy_res.policy_source}.",
                "Strict per-role coverage enforced without role substitution.",
                "Human approval and Stage 6 PostgreSQL revalidation mandatory before execution.",
            ],
            explanation=(
                f"OR-Tools found {len(m2_result.proposed_assignments)} feasible staff assignment(s) "
                f"for {validated.department_code} {validated.shift.value} shift (executable=False)."
                if is_feasible
                else (
                    f"OR-Tools reported {m2_result.solver_status}/{m2_result.fulfillment_status} "
                    f"for staffing shortage in {validated.department_code} {validated.shift.value}."
                )
            ),
            data_source=self.data_source,
            generated_at=datetime.now(timezone.utc),
        )
        return result.model_dump(mode="json")
