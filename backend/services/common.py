"""Shared query helpers for HospitalAgent resource services."""

from typing import Any, TypeVar

from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from backend.database.models import Department

ModelT = TypeVar("ModelT")


def apply_department_code_filter(
    stmt: Any,
    model: type[Any],
    department_code: str | None,
) -> Any:
    """Filter a department-linked query by case-insensitive department code."""
    if not department_code:
        return stmt
    return stmt.join(model.department).where(
        Department.code == department_code.strip().upper()
    )


def get_record_by_id(
    db: Session,
    model: type[ModelT],
    record_id: int,
    *,
    load_department: bool = False,
) -> ModelT | None:
    """Fetch a single ORM record by primary key, optionally eager-loading department."""
    stmt = select(model).where(model.id == record_id)  # type: ignore[attr-defined]
    if load_department:
        stmt = stmt.options(joinedload(model.department))  # type: ignore[attr-defined]
    return db.scalars(stmt).first()
