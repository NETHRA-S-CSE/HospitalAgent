"""Pydantic schemas for authenticated user profiles and admin RBAC role management."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

UserRoleName = Literal["viewer", "coordinator", "operations_manager", "admin"]


class AuthCapabilities(BaseModel):
    """Server-computed UI convenience flags (authorization is always enforced server-side)."""

    can_view_operations: bool
    can_submit_bed_requests: bool
    can_view_all_approvals: bool
    can_decide_approvals: bool
    can_view_audit_logs: bool
    can_manage_roles: bool


class AuthProfileResponse(BaseModel):
    """Verified caller identity and authoritative server-assigned role."""

    user_id: str
    email: str | None = None
    full_name: str | None = None
    role: UserRoleName
    capabilities: AuthCapabilities


class UserRoleAssignmentRead(BaseModel):
    """Admin-facing read schema for PostgreSQL `user_roles` records."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    supabase_user_id: str
    email: str | None = None
    full_name: str | None = None
    role: UserRoleName
    is_active: bool
    created_at: datetime
    updated_at: datetime


class UpdateUserRoleRequest(BaseModel):
    """Payload for updating a user's RBAC role or active flag."""

    role: UserRoleName
    is_active: bool = True
    reason: str = Field(default="Role updated by administrator", min_length=3, max_length=255)

