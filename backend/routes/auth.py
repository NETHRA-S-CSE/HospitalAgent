"""Authentication profile and admin RBAC management routes."""

from fastapi import APIRouter, Depends, HTTPException, status as http_status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.auth.dependencies import AuthenticatedUser, get_current_user, require_roles
from backend.database.auth_models import UserRoleAssignment
from backend.database.connection import get_db
from backend.database.models import AuditLog
from backend.schemas.auth import (
    AuthCapabilities,
    AuthProfileResponse,
    UpdateUserRoleRequest,
    UserRoleAssignmentRead,
    UserRoleName,
)

router = APIRouter(prefix="/api/v1", tags=["Authentication & RBAC"])


def build_capabilities(role: str) -> AuthCapabilities:
    """Compute server-authoritative capability flags from a verified role."""
    is_approver = role in {"operations_manager", "admin"}
    is_admin = role == "admin"
    return AuthCapabilities(
        can_view_operations=True,
        can_submit_bed_requests=role in {"coordinator", "operations_manager", "admin"},
        can_view_all_approvals=is_approver,
        can_decide_approvals=is_approver,
        can_view_audit_logs=is_approver,
        can_manage_roles=is_admin,
    )


@router.get("/auth/me", response_model=AuthProfileResponse)
def read_current_auth_profile(
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> AuthProfileResponse:
    """Return the verified caller identity, role, and permitted capabilities."""
    role_name: UserRoleName = current_user.role  # type: ignore[assignment]
    return AuthProfileResponse(
        user_id=current_user.user_id,
        email=current_user.email,
        full_name=current_user.full_name,
        role=role_name,
        capabilities=build_capabilities(current_user.role),
    )


@router.get("/admin/users", response_model=list[UserRoleAssignmentRead])
def list_user_roles(
    _admin: AuthenticatedUser = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> list[UserRoleAssignmentRead]:
    """List registered user role assignments (admin only)."""
    stmt = select(UserRoleAssignment).order_by(UserRoleAssignment.created_at.desc())
    return list(db.scalars(stmt).all())


@router.patch("/admin/users/{supabase_user_id}/role", response_model=UserRoleAssignmentRead)
def update_user_role(
    supabase_user_id: str,
    payload: UpdateUserRoleRequest,
    admin_user: AuthenticatedUser = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> UserRoleAssignmentRead:
    """Update a user's RBAC role and record an immutable audit log entry (admin only)."""
    target = db.scalars(
        select(UserRoleAssignment).where(
            UserRoleAssignment.supabase_user_id == supabase_user_id
        )
    ).first()
    if target is None:
        raise HTTPException(
            status_code=http_status.HTTP_404_NOT_FOUND,
            detail=f"User role record '{supabase_user_id}' was not found.",
        )

    if target.supabase_user_id == admin_user.user_id and (
        payload.role != "admin" or not payload.is_active
    ):
        raise HTTPException(
            status_code=http_status.HTTP_409_CONFLICT,
            detail="Administrators cannot revoke or deactivate their own active admin role.",
        )

    previous_role = target.role
    previous_active = target.is_active
    target.role = payload.role
    target.is_active = payload.is_active

    audit = AuditLog(
        actor=admin_user.actor_label,
        action_type="user_role_updated",
        entity_type="user_roles",
        entity_id=target.supabase_user_id,
        details={
            "actor_user_id": admin_user.user_id,
            "target_email": target.email,
            "previous_role": previous_role,
            "new_role": payload.role,
            "previous_active": previous_active,
            "new_active": payload.is_active,
            "reason": payload.reason.strip(),
        },
    )
    db.add(audit)
    db.commit()
    db.refresh(target)
    return target

