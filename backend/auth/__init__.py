"""Supabase JWT verification and RBAC dependencies for FastAPI."""

from backend.auth.dependencies import (
    ALLOWED_ROLES,
    AuthenticatedUser,
    get_current_user,
    require_roles,
    resolve_user_from_token,
)

__all__ = [
    "ALLOWED_ROLES",
    "AuthenticatedUser",
    "get_current_user",
    "require_roles",
    "resolve_user_from_token",
]

