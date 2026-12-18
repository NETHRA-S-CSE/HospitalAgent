"""Policy service providing validated Member 2 ``OptimizationPolicyConfig`` objects.

Separates demo-only benchmark policy defaults (``policy_source="synthetic_test_policy"``)
from formally approved hospital rules (``policy_source="caller_approved_policy"``) and
fails closed whenever mandatory clinical or HR policy configuration is absent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from intelligence.optimization.schemas import (
    MissingOptimizationPolicyError,
    OptimizationDomain,
    OptimizationPolicyConfig,
)

FulfillmentMode = Literal["strict", "partial"]

# Demo/benchmark-only ward compatibility rules; NEVER treated as clinically approved.
DEMO_BENCHMARK_BED_COMPATIBILITY_RULES: dict[str, list[str]] = {
    "ER": ["emergency", "general"],
    "SURG": ["surgical", "general"],
    "PED": ["pediatric"],
    "ICU": ["icu"],
    "MED": ["general"],
}


@dataclass(frozen=True)
class PolicyResolution:
    """Resolved optimization policy paired with explicit provenance metadata."""

    policy: OptimizationPolicyConfig
    policy_source: Literal["synthetic_test_policy", "caller_approved_policy"]
    is_demo_only: bool
    clinically_approved: bool


def validate_policy_for_domain(
    policy: OptimizationPolicyConfig,
    domain: OptimizationDomain = "multi_resource",
) -> None:
    """Fail closed if required policy configuration is unconfigured or incomplete."""
    if policy.policy_source == "unconfigured":
        raise MissingOptimizationPolicyError(
            "OptimizationPolicyConfig.policy_source cannot be 'unconfigured'."
        )

    needs_bed = domain in ("bed", "emergency", "multi_resource")
    needs_staff = domain in ("staff", "emergency", "multi_resource")
    needs_equip = domain in ("equipment", "emergency", "multi_resource")
    needs_emerg = domain in ("emergency", "multi_resource")

    if needs_bed:
        if not policy.bed_compatibility_rules or not policy.critical_bed_policy_configured:
            raise MissingOptimizationPolicyError(
                "Bed optimization requires explicit 'bed_compatibility_rules' and "
                "'critical_bed_policy_configured=True'."
            )

    if needs_staff:
        if (
            not policy.staffing_requirements_configured
            or policy.max_weekly_hours is None
            or policy.min_rest_hours_between_shifts is None
        ):
            raise MissingOptimizationPolicyError(
                "Staff optimization requires 'staffing_requirements_configured=True', "
                "'max_weekly_hours', and 'min_rest_hours_between_shifts'."
            )

    if needs_equip and not policy.equipment_policy_configured:
        raise MissingOptimizationPolicyError(
            "Equipment optimization requires 'equipment_policy_configured=True'."
        )

    if needs_emerg and not policy.emergency_policy_configured:
        raise MissingOptimizationPolicyError(
            "Emergency/multi-resource optimization requires 'emergency_policy_configured=True'."
        )


def get_demo_synthetic_policy(
    *,
    fulfillment_mode: FulfillmentMode = "strict",
    allow_cross_department_bed_transfer: bool = False,
    allow_staff_cross_dept_reassignment: bool = False,
    allow_equipment_transfers: bool = True,
    max_weekly_hours: float = 48.0,
    min_rest_hours_between_shifts: float = 12.0,
    max_transfer_time_mins: int = 60,
    min_reserve_beds_by_dept: dict[str, int] | None = None,
    min_reserve_equipment_by_type: dict[str, int] | None = None,
    domain: OptimizationDomain = "multi_resource",
) -> PolicyResolution:
    """Return an explicit demo-only policy tagged ``policy_source='synthetic_test_policy'``."""
    rules_copy = {dept: list(wards) for dept, wards in DEMO_BENCHMARK_BED_COMPATIBILITY_RULES.items()}
    policy = OptimizationPolicyConfig(
        policy_version="synthetic_benchmark_policy_v0.1",
        policy_source="synthetic_test_policy",
        fulfillment_mode=fulfillment_mode,
        bed_compatibility_rules=rules_copy,
        critical_bed_policy_configured=True,
        allow_cross_department_bed_transfer=allow_cross_department_bed_transfer,
        min_reserve_beds_by_dept=dict(min_reserve_beds_by_dept or {}),
        staffing_requirements_configured=True,
        max_weekly_hours=max_weekly_hours,
        min_rest_hours_between_shifts=min_rest_hours_between_shifts,
        allow_staff_cross_dept_reassignment=allow_staff_cross_dept_reassignment,
        equipment_policy_configured=True,
        allow_equipment_transfers=allow_equipment_transfers,
        max_transfer_time_mins=max_transfer_time_mins,
        min_reserve_equipment_by_type=dict(min_reserve_equipment_by_type or {}),
        emergency_policy_configured=True,
    )
    validate_policy_for_domain(policy, domain=domain)
    return PolicyResolution(
        policy=policy,
        policy_source="synthetic_test_policy",
        is_demo_only=True,
        clinically_approved=False,
    )


def build_caller_approved_policy(
    raw_policy: OptimizationPolicyConfig | dict[str, Any],
    *,
    domain: OptimizationDomain = "multi_resource",
    fulfillment_mode: FulfillmentMode | None = None,
) -> PolicyResolution:
    """Validate an explicitly supplied caller-approved hospital policy."""
    if isinstance(raw_policy, OptimizationPolicyConfig):
        policy = OptimizationPolicyConfig.model_validate(raw_policy.model_dump())
    elif isinstance(raw_policy, dict):
        policy = OptimizationPolicyConfig.model_validate(raw_policy)
    else:
        raise MissingOptimizationPolicyError(
            "Approved policy must be an OptimizationPolicyConfig or dictionary."
        )

    if policy.policy_source != "caller_approved_policy":
        raise MissingOptimizationPolicyError(
            "Approved hospital execution requires policy_source='caller_approved_policy'; "
            "synthetic defaults cannot masquerade as clinically approved policy."
        )

    if fulfillment_mode is not None:
        policy = policy.model_copy(update={"fulfillment_mode": fulfillment_mode})

    validate_policy_for_domain(policy, domain=domain)
    return PolicyResolution(
        policy=policy,
        policy_source="caller_approved_policy",
        is_demo_only=False,
        clinically_approved=True,
    )


def resolve_optimization_policy(
    *,
    approved_policy: OptimizationPolicyConfig | dict[str, Any] | None = None,
    allow_synthetic_demo_policy: bool = False,
    domain: OptimizationDomain = "multi_resource",
    fulfillment_mode: FulfillmentMode = "strict",
    allow_cross_department_bed_transfer: bool = False,
    allow_staff_cross_dept_reassignment: bool = False,
    allow_equipment_transfers: bool = True,
) -> PolicyResolution:
    """Resolve an optimization policy without ever silently inventing clinical approval."""
    if approved_policy is not None:
        return build_caller_approved_policy(
            approved_policy,
            domain=domain,
            fulfillment_mode=fulfillment_mode,
        )

    if not allow_synthetic_demo_policy:
        raise MissingOptimizationPolicyError(
            "No caller-approved OptimizationPolicyConfig was supplied. Clinical and HR policies "
            "cannot be silently assumed; provide an approved policy or explicitly opt into "
            "allow_synthetic_demo_policy=True for non-clinical demo runs."
        )

    return get_demo_synthetic_policy(
        fulfillment_mode=fulfillment_mode,
        allow_cross_department_bed_transfer=allow_cross_department_bed_transfer,
        allow_staff_cross_dept_reassignment=allow_staff_cross_dept_reassignment,
        allow_equipment_transfers=allow_equipment_transfers,
        domain=domain,
    )


DEMO_BENCHMARK_STAFFING_MINIMUMS: dict[str, int] = {
    f"{dept}:{role}:{shift}": (
        3 if (dept in {"ER", "ICU"} and role == "nurse") else (2 if dept in {"ER", "ICU"} else 1)
    )
    for dept in ("ER", "ICU", "SURG", "MED", "PED")
    for role in ("doctor", "nurse", "support")
    for shift in ("day", "evening", "night")
}


def resolve_staffing_policy(
    *,
    staffing_policy: dict[str, Any] | None = None,
    allow_synthetic_demo_policy: bool = False,
) -> tuple[dict[str, Any] | None, str]:
    """Return explicit caller staffing_policy or benchmark demo defaults when explicitly opted in."""
    if staffing_policy is not None:
        return staffing_policy, "caller_approved_policy"
    if allow_synthetic_demo_policy:
        return {"by_role_shift": dict(DEMO_BENCHMARK_STAFFING_MINIMUMS)}, "synthetic_test_policy"
    return None, "policy_not_configured"

