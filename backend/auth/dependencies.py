"""FastAPI authentication and server-side RBAC dependencies."""

from collections.abc import Callable
from dataclasses import dataclass

from fastapi import Depends, HTTPException, status as http_status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend import config as backend_config
from backend.auth.jwt import VerifiedTokenClaims, verify_supabase_jwt
from backend.database.auth_models import UserRoleAssignment
from backend.database.connection import get_db

ALLOWED_ROLES = ("viewer", "coordinator", "operations_manager", "admin")
DEFAULT_SIGNUP_ROLE = "coordinator"

_bearer_scheme = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class AuthenticatedUser:
    """Verified caller identity and authoritative server-resolved role."""

    user_id: str
    email: str | None
    full_name: str | None
    role: str

    @property
    def actor_label(self) -> str:
        """Canonical non-spoofable actor string recorded on audit logs and approvals."""
        return self.email or self.user_id


def _sync_user_role_record(
    db: Session,
    claims: VerifiedTokenClaims,
) -> UserRoleAssignment:
    """Fetch or provision the server-side role record for a verified Supabase user."""
    settings = backend_config.settings
    is_bootstrapped_admin = bool(
        claims.email and claims.email.lower() in settings.admin_bootstrap_emails
    )

    record = db.scalars(
        select(UserRoleAssignment).where(UserRoleAssignment.supabase_user_id == claims.user_id)
    ).first()

    if record is None:
        record = UserRoleAssignment(
            supabase_user_id=claims.user_id,
            email=claims.email,
            full_name=claims.full_name,
            role="admin" if is_bootstrapped_admin else DEFAULT_SIGNUP_ROLE,
            is_active=True,
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        return record

    changed = False
    if claims.email and record.email != claims.email:
        record.email = claims.email
        changed = True
    if claims.full_name and record.full_name != claims.full_name:
        record.full_name = claims.full_name
        changed = True
    if is_bootstrapped_admin and record.role != "admin":
        record.role = "admin"
        changed = True

    if changed:
        db.commit()
        db.refresh(record)

    if not record.is_active:
        raise HTTPException(
            status_code=http_status.HTTP_403_FORBIDDEN,
            detail="User account is inactive. Contact an administrator.",
        )

    if record.role not in ALLOWED_ROLES:
        raise HTTPException(
            status_code=http_status.HTTP_403_FORBIDDEN,
            detail="Assigned user role is invalid.",
        )

    return record


def resolve_user_from_token(token: str, db: Session) -> AuthenticatedUser:
    """Verify a raw Bearer token and resolve the authoritative RBAC profile."""
    claims = verify_supabase_jwt(token)
    record = _sync_user_role_record(db, claims)
    return AuthenticatedUser(
        user_id=record.supabase_user_id,
        email=record.email,
        full_name=record.full_name,
        role=record.role,
    )


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    db: Session = Depends(get_db),
) -> AuthenticatedUser:
    """Authenticate an HTTP request using an `Authorization: Bearer <jwt>` header."""
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise HTTPException(
            status_code=http_status.HTTP_401_UNAUTHORIZED,
            detail="Authentication credentials were not provided.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return resolve_user_from_token(credentials.credentials, db)


def require_roles(*allowed_roles: str) -> Callable[[AuthenticatedUser], AuthenticatedUser]:
    """Build a FastAPI dependency enforcing that the caller holds one of `allowed_roles`."""
    allowed_set = frozenset(allowed_roles)

    def _check_role(
        current_user: AuthenticatedUser = Depends(get_current_user),
    ) -> AuthenticatedUser:
        if current_user.role not in allowed_set:
            raise HTTPException(
                status_code=http_status.HTTP_403_FORBIDDEN,
                detail=f"Role '{current_user.role}' is not authorized to perform this action.",
            )
        return current_user

    return _check_role

