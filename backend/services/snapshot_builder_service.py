"""PostgreSQL-backed snapshot builder compatible with Member 2 schemas.

Reads current operational resources (departments, beds, staff, equipment,
inventory), additive Stage 2 extension records, and active time-windowed
commitments from PostgreSQL, normalizes all timestamps to UTC, enforces
freshness/future guards, and constructs validated ``OperationalResourceSnapshot``
objects without inventing missing clinical/HR attributes.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from backend.database.integration_models import (
    BedExtension,
    DepartmentExtension,
    EquipmentExtension,
    ResourceCommitment,
    StaffExtension,
)
from backend.database.models import (
    Bed,
    Department,
    EquipmentItem,
    InventoryItem,
    StaffMember,
)
from intelligence.optimization.constraints import validate_snapshot_freshness
from intelligence.optimization.schemas import (
    BedResource,
    DepartmentInfo,
    EquipmentResource,
    InvalidOptimizationInputError,
    OperationalResourceSnapshot,
    StaffResource,
    StaleSnapshotError,
    TimeInterval,
)

ASSET_TAG_PREFIX_TO_TYPE: dict[str, str] = {
    "EQ-VENT-": "ventilator",
    "EQ-MON-": "patient_monitor",
    "EQ-INF-": "infusion_pump",
    "EQ-WCH-": "wheelchair",
}

DEFAULT_MAX_SNAPSHOT_STALENESS_MINS = 60.0
DEFAULT_FUTURE_SKEW_TOLERANCE_SECS = 5.0
ALLOWED_STAFF_ROLES = frozenset({"doctor", "nurse", "support"})
ALLOWED_SHIFTS = frozenset({"day", "evening", "night"})


class SnapshotValidationError(InvalidOptimizationInputError):
    """Raised when operational DB state is missing or structurally invalid."""


class FutureSnapshotError(StaleSnapshotError):
    """Raised when a snapshot timestamp lies ahead of reference_time."""


@dataclass(frozen=True)
class InventoryPoolItem:
    """Centralized hospital inventory snapshot row (outside optimization pool)."""

    id: int
    sku: str
    name: str
    category: str
    quantity: int
    reorder_threshold: int
    unit: str
    is_low_stock: bool
    updated_at: datetime


@dataclass(frozen=True)
class OperationalSnapshotBundle:
    """Combined resource snapshot, inventory pool, and missing-extension audit."""

    resource_snapshot: OperationalResourceSnapshot
    inventory_pool: tuple[InventoryPoolItem, ...]
    department_bed_states: dict[str, dict[str, Any]]
    missing_extensions: dict[str, tuple[str, ...]]
    is_synthetic: bool = True


def ensure_utc_datetime(value: datetime | None, field_name: str) -> datetime:
    """Require an aware datetime and normalize it cleanly to UTC."""
    if value is None:
        raise SnapshotValidationError(f"{field_name} must not be None.")
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise SnapshotValidationError(
            f"{field_name} must be a timezone-aware UTC datetime (naive datetime rejected)."
        )
    return value.astimezone(timezone.utc)


def validate_snapshot_timing(
    snapshot: OperationalResourceSnapshot,
    *,
    reference_time: datetime | None = None,
    future_skew_tolerance_seconds: float = DEFAULT_FUTURE_SKEW_TOLERANCE_SECS,
) -> None:
    """Enforce UTC, non-future, and max-staleness rules on an operational snapshot."""
    snap_ts = ensure_utc_datetime(snapshot.snapshot_timestamp, "snapshot_timestamp")
    ref_ts = (
        ensure_utc_datetime(reference_time, "reference_time")
        if reference_time is not None
        else datetime.now(timezone.utc)
    )

    if snap_ts > ref_ts + timedelta(seconds=future_skew_tolerance_seconds):
        lead_secs = (snap_ts - ref_ts).total_seconds()
        raise FutureSnapshotError(
            f"Snapshot '{snapshot.snapshot_id}' is future-dated by {lead_secs:.1f}s "
            f"relative to UTC reference time."
        )

    validate_snapshot_freshness(snapshot, reference_time=ref_ts)


def _coerce_legacy_db_utc(
    db: Session,
    value: datetime | None,
    field_name: str,
) -> datetime:
    """Enforce UTC on ``models.py`` DateTime(timezone=True) columns.

    ``models.py`` is preserved unchanged; SQLite test engines strip ``tzinfo`` on
    standard ``DateTime(timezone=True)`` columns when reading rows back, whereas
    PostgreSQL preserves offsets cleanly.
    """
    if value is None:
        raise SnapshotValidationError(f"{field_name} must not be None.")
    bind = db.get_bind()
    dialect_name = bind.dialect.name if bind is not None else ""
    if dialect_name == "sqlite" and (value.tzinfo is None or value.utcoffset() is None):
        return value.replace(tzinfo=timezone.utc)
    return ensure_utc_datetime(value, field_name)


def _infer_equipment_type_from_tag(asset_tag: str) -> str | None:
    upper = asset_tag.strip().upper()
    for prefix, eq_type in ASSET_TAG_PREFIX_TO_TYPE.items():
        if upper.startswith(prefix):
            return eq_type
    return None


def _build_intervals_by_resource(
    commitments: list[ResourceCommitment],
) -> tuple[
    dict[str, list[TimeInterval]],
    dict[str, list[TimeInterval]],
    dict[str, list[TimeInterval]],
    dict[str, list[TimeInterval]],
]:
    bed_bookings: dict[str, list[TimeInterval]] = {}
    staff_shifts: dict[str, list[TimeInterval]] = {}
    equip_bookings: dict[str, list[TimeInterval]] = {}
    equip_maintenance: dict[str, list[TimeInterval]] = {}

    for row in commitments:
        start_utc = ensure_utc_datetime(row.start_time, f"commitment[{row.id}].start_time")
        end_utc = ensure_utc_datetime(row.end_time, f"commitment[{row.id}].end_time")
        if end_utc <= start_utc:
            raise SnapshotValidationError(
                f"Resource commitment {row.id} has end_time <= start_time."
            )
        reason = f"{row.commitment_kind}:{row.request_id}" if row.request_id else row.commitment_kind
        interval = TimeInterval(start_time=start_utc, end_time=end_utc, reason=reason)

        if row.resource_type == "bed":
            bed_bookings.setdefault(row.resource_code, []).append(interval)
        elif row.resource_type == "staff":
            staff_shifts.setdefault(row.resource_code, []).append(interval)
        elif row.resource_type == "equipment":
            if row.commitment_kind == "maintenance":
                equip_maintenance.setdefault(row.resource_code, []).append(interval)
            else:
                equip_bookings.setdefault(row.resource_code, []).append(interval)

    return bed_bookings, staff_shifts, equip_bookings, equip_maintenance


def build_hospital_snapshot_bundle(
    db: Session,
    *,
    snapshot_timestamp: datetime | None = None,
    reference_time: datetime | None = None,
    max_snapshot_staleness_mins: float = DEFAULT_MAX_SNAPSHOT_STALENESS_MINS,
    snapshot_version: str = "stage3_v1",
    strict_extensions: bool = False,
    allow_synthetic_operational_data: bool = True,
) -> OperationalSnapshotBundle:
    """Assemble a validated Member 2 snapshot + inventory + dept-state bundle from PostgreSQL."""
    if not allow_synthetic_operational_data:
        raise SnapshotValidationError(
            "Current PostgreSQL operational dataset is synthetic; set "
            "allow_synthetic_operational_data=True only for authorized prototype runs."
        )

    ref_ts = (
        ensure_utc_datetime(reference_time, "reference_time")
        if reference_time is not None
        else datetime.now(timezone.utc)
    )
    snap_ts = (
        ensure_utc_datetime(snapshot_timestamp, "snapshot_timestamp")
        if snapshot_timestamp is not None
        else ref_ts
    )

    departments = list(db.scalars(select(Department).order_by(Department.code.asc())).all())
    if not departments:
        raise SnapshotValidationError("No departments found in PostgreSQL operational database.")

    dept_by_id: dict[int, Department] = {dept.id: dept for dept in departments}

    beds = list(
        db.scalars(select(Bed).options(joinedload(Bed.department)).order_by(Bed.bed_number.asc())).all()
    )
    staff_rows = list(
        db.scalars(
            select(StaffMember)
            .options(joinedload(StaffMember.department))
            .order_by(StaffMember.employee_code.asc())
        ).all()
    )
    equip_rows = list(
        db.scalars(
            select(EquipmentItem)
            .options(joinedload(EquipmentItem.department))
            .order_by(EquipmentItem.asset_tag.asc())
        ).all()
    )
    inv_rows = list(db.scalars(select(InventoryItem).order_by(InventoryItem.sku.asc())).all())

    dept_exts = {
        ext.department_id: ext
        for ext in db.scalars(select(DepartmentExtension)).all()
    }
    bed_exts = {
        ext.bed_id: ext
        for ext in db.scalars(select(BedExtension)).all()
    }
    staff_exts = {
        ext.staff_id: ext
        for ext in db.scalars(select(StaffExtension)).all()
    }
    equip_exts = {
        ext.equipment_id: ext
        for ext in db.scalars(select(EquipmentExtension)).all()
    }

    commitments = list(
        db.scalars(select(ResourceCommitment).order_by(ResourceCommitment.start_time.asc())).all()
    )
    bed_bookings, staff_shifts, equip_bookings, equip_maintenance = _build_intervals_by_resource(
        commitments
    )

    missing_dept_ext: list[str] = []
    missing_bed_ext: list[str] = []
    missing_staff_ext: list[str] = []
    missing_equip_ext: list[str] = []

    beds_by_dept_id: dict[int, list[Bed]] = {dept.id: [] for dept in departments}
    for bed in beds:
        if bed.department_id not in dept_by_id:
            raise SnapshotValidationError(
                f"Bed '{bed.bed_number}' references missing department_id={bed.department_id}."
            )
        beds_by_dept_id[bed.department_id].append(bed)

    dept_infos: list[DepartmentInfo] = []
    dept_states: dict[str, dict[str, Any]] = {}
    for dept in departments:
        dept_beds = beds_by_dept_id[dept.id]
        ext = dept_exts.get(dept.id)
        if ext is None:
            missing_dept_ext.append(dept.code)
            if strict_extensions:
                raise SnapshotValidationError(
                    f"Missing department_extensions record for department '{dept.code}'."
                )
            # Never invent ward compatibility; use explicit unconfigured placeholder.
            ward_type = "unconfigured"
        else:
            ward_type = ext.ward_type.strip().lower()

        code_upper = dept.code.strip().upper()
        dept_infos.append(
            DepartmentInfo(
                id=dept.id,
                code=code_upper,
                name=dept.name,
                floor=dept.floor,
                ward_type=ward_type,
                bed_capacity=len(dept_beds),
            )
        )

        counts = {"available": 0, "occupied": 0, "reserved": 0, "maintenance": 0}
        for b in dept_beds:
            status_norm = b.status.strip().lower()
            if status_norm not in counts:
                raise SnapshotValidationError(
                    f"Bed '{b.bed_number}' has unsupported status '{b.status}'."
                )
            counts[status_norm] += 1

        dept_states[code_upper] = {
            "department_code": code_upper,
            "total_capacity": len(dept_beds),
            "occupied_beds": counts["occupied"],
            "available_beds": counts["available"],
            "reserved_beds": counts["reserved"],
            "maintenance_beds": counts["maintenance"],
            "captured_at": snap_ts.isoformat(),
        }

    bed_resources: list[BedResource] = []
    for bed in beds:
        dept = dept_by_id[bed.department_id]
        b_ext = bed_exts.get(bed.id)
        if b_ext is None:
            missing_bed_ext.append(bed.bed_number)
            if strict_extensions:
                raise SnapshotValidationError(
                    f"Missing bed_extensions record for bed '{bed.bed_number}'."
                )
            reserved_req_id = None
            locked_req_id = None
            avail_from = None
        else:
            reserved_req_id = b_ext.reserved_for_request_id
            locked_req_id = b_ext.locked_for_request_id
            avail_from = (
                ensure_utc_datetime(
                    b_ext.confirmed_available_from,
                    f"bed_extensions[{bed.bed_number}].confirmed_available_from",
                )
                if b_ext.confirmed_available_from is not None
                else None
            )

        bed_bookings_list = bed_bookings.get(bed.bed_number, [])
        bed_resources.append(
            BedResource(
                id=bed.id,
                bed_number=bed.bed_number,
                department_id=dept.id,
                department_code=dept.code,
                ward_type=bed.ward_type,
                status=bed.status.strip().lower(),  # type: ignore[arg-type]
                is_critical=bool(bed.is_critical),
                reserved_for_request_id=reserved_req_id,
                locked_for_request_id=locked_req_id,
                confirmed_available_from=avail_from,
                existing_bookings=bed_bookings_list,
                updated_at=_coerce_legacy_db_utc(
                    db, bed.updated_at, f"beds[{bed.bed_number}].updated_at"
                ),
            )
        )

    staff_resources: list[StaffResource] = []
    for member in staff_rows:
        if member.department_id not in dept_by_id:
            raise SnapshotValidationError(
                f"Staff '{member.employee_code}' references missing department_id={member.department_id}."
            )
        dept = dept_by_id[member.department_id]
        role_norm = member.role.strip().lower()
        shift_norm = member.shift.strip().lower()
        if role_norm not in ALLOWED_STAFF_ROLES:
            raise SnapshotValidationError(
                f"Staff '{member.employee_code}' has unsupported role '{member.role}'."
            )
        if shift_norm not in ALLOWED_SHIFTS:
            raise SnapshotValidationError(
                f"Staff '{member.employee_code}' has unsupported shift '{member.shift}'."
            )

        s_ext = staff_exts.get(member.id)
        if s_ext is None:
            missing_staff_ext.append(member.employee_code)
            if strict_extensions:
                raise SnapshotValidationError(
                    f"Missing staff_extensions record for staff '{member.employee_code}'."
                )
            # Fail closed: never invent qualifications, availability, or cross-dept rights.
            confirmed_available = False
            qualifications: list[str] = []
            hours_worked = 0.0
            committed_outside = 0.0
            max_weekly = None
            last_shift_end = None
            allowed_depts: list[str] = []
        else:
            confirmed_available = bool(s_ext.confirmed_available)
            qualifications = [str(q) for q in (s_ext.qualifications or [])]
            hours_worked = float(s_ext.hours_worked_week_to_date)
            committed_outside = float(s_ext.committed_hours_outside_horizon)
            max_weekly = float(s_ext.max_weekly_hours) if s_ext.max_weekly_hours is not None else None
            last_shift_end = (
                ensure_utc_datetime(
                    s_ext.last_shift_end_utc,
                    f"staff_extensions[{member.employee_code}].last_shift_end_utc",
                )
                if s_ext.last_shift_end_utc is not None
                else None
            )
            allowed_depts = [str(d) for d in (s_ext.allowed_departments or [])]

        avail_norm = member.availability_status.strip().lower()
        staff_shift_list = staff_shifts.get(member.employee_code, [])
        staff_resources.append(
            StaffResource(
                id=member.id,
                employee_code=member.employee_code,
                full_name=member.full_name,
                role=role_norm,  # type: ignore[arg-type]
                department_id=dept.id,
                department_code=dept.code,
                home_shift=shift_norm,  # type: ignore[arg-type]
                availability_status=avail_norm,  # type: ignore[arg-type]
                confirmed_available=confirmed_available,
                is_on_leave_or_absent=(avail_norm == "on_leave"),
                qualifications=qualifications,
                hours_worked_week_to_date=hours_worked,
                committed_hours_outside_horizon=committed_outside,
                max_weekly_hours=max_weekly,
                last_shift_end_utc=last_shift_end,
                existing_shift_intervals=staff_shift_list,
                workload_score=float(member.workload_score),
                allowed_departments=allowed_depts,
            )
        )

    equipment_resources: list[EquipmentResource] = []
    for eq in equip_rows:
        if eq.department_id is None or eq.department_id not in dept_by_id:
            raise SnapshotValidationError(
                f"Equipment '{eq.asset_tag}' must belong to a valid department in PostgreSQL."
            )
        dept = dept_by_id[eq.department_id]
        e_ext = equip_exts.get(eq.id)
        if e_ext is None:
            missing_equip_ext.append(eq.asset_tag)
            if strict_extensions:
                raise SnapshotValidationError(
                    f"Missing equipment_extensions record for equipment '{eq.asset_tag}'."
                )
            inferred_type = _infer_equipment_type_from_tag(eq.asset_tag)
            eq_type = inferred_type if inferred_type is not None else "unknown"
            # Fail closed: never invent portability or cross-department transfer permissions.
            is_portable = False
            supporting_patient_id = None
            reserved_req_id = None
            locked_req_id = None
            transfer_setup_mins = 0
            allowed_transfers: list[str] = []
        else:
            eq_type = e_ext.equipment_type.strip().lower()
            is_portable = bool(e_ext.is_portable)
            supporting_patient_id = e_ext.supporting_patient_id
            reserved_req_id = e_ext.reserved_for_request_id
            locked_req_id = e_ext.locked_for_request_id
            transfer_setup_mins = int(e_ext.transfer_setup_mins)
            allowed_transfers = [str(d) for d in (e_ext.allowed_transfer_departments or [])]

        equipment_resources.append(
            EquipmentResource(
                id=eq.id,
                asset_tag=eq.asset_tag,
                name=eq.name,
                equipment_type=eq_type,
                department_id=dept.id,
                department_code=dept.code,
                is_portable=is_portable,
                status=eq.status.strip().lower(),  # type: ignore[arg-type]
                utilization_pct=float(eq.utilization_pct),
                supporting_patient_id=supporting_patient_id,
                reserved_for_request_id=reserved_req_id,
                locked_for_request_id=locked_req_id,
                maintenance_intervals=equip_maintenance.get(eq.asset_tag, []),
                existing_bookings=equip_bookings.get(eq.asset_tag, []),
                transfer_setup_mins=transfer_setup_mins,
                allowed_transfer_departments=allowed_transfers,
                updated_at=_coerce_legacy_db_utc(
                    db, eq.updated_at, f"equipment[{eq.asset_tag}].updated_at"
                ),
            )
        )

    snapshot = OperationalResourceSnapshot(
        snapshot_timestamp=snap_ts,
        snapshot_version=snapshot_version,
        max_snapshot_staleness_mins=max_snapshot_staleness_mins,
        departments=dept_infos,
        beds=bed_resources,
        staff=staff_resources,
        equipment=equipment_resources,
        existing_bed_commitments=bed_bookings,
        existing_staff_commitments=staff_shifts,
        existing_equipment_commitments=equip_bookings,
    )
    validate_snapshot_timing(snapshot, reference_time=ref_ts)

    inventory_pool = tuple(
        InventoryPoolItem(
            id=item.id,
            sku=item.sku,
            name=item.name,
            category=item.category,
            quantity=int(item.quantity),
            reorder_threshold=int(item.reorder_threshold),
            unit=item.unit,
            is_low_stock=int(item.quantity) <= int(item.reorder_threshold),
            updated_at=_coerce_legacy_db_utc(
                db, item.updated_at, f"inventory_items[{item.sku}].updated_at"
            ),
        )
        for item in inv_rows
    )

    return OperationalSnapshotBundle(
        resource_snapshot=snapshot,
        inventory_pool=inventory_pool,
        department_bed_states=dept_states,
        missing_extensions={
            "departments": tuple(missing_dept_ext),
            "beds": tuple(missing_bed_ext),
            "staff": tuple(missing_staff_ext),
            "equipment": tuple(missing_equip_ext),
        },
        is_synthetic=True,
    )


def build_operational_snapshot(
    db: Session,
    *,
    snapshot_timestamp: datetime | None = None,
    reference_time: datetime | None = None,
    max_snapshot_staleness_mins: float = DEFAULT_MAX_SNAPSHOT_STALENESS_MINS,
    snapshot_version: str = "stage3_v1",
    strict_extensions: bool = False,
) -> OperationalResourceSnapshot:
    """Build and return only the validated Member 2 ``OperationalResourceSnapshot``."""
    bundle = build_hospital_snapshot_bundle(
        db,
        snapshot_timestamp=snapshot_timestamp,
        reference_time=reference_time,
        max_snapshot_staleness_mins=max_snapshot_staleness_mins,
        snapshot_version=snapshot_version,
        strict_extensions=strict_extensions,
    )
    return bundle.resource_snapshot
