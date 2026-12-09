"""Deterministic role-wise emergency staffing assessment.

Internal Member 1 component.
Synthetic operational decision support only.

Assigned coverage is not spare capacity.
No staff reassignment or resource execution.
"""

from agents.core.emergency_models import (
    EmergencyEvidence,
)

from agents.core.emergency_demand_models import (
    ResolvedEmergencyDemand,
)

from agents.core.emergency_capacity_models import (
    EmergencyStaffRoleAssessment,
)

from agents.core.exceptions import (
    InvalidResourceDataError,
)

from agents.tools.emergency_demand_validator import (
    EmergencyDemandValidator,
)


class EmergencyStaffAssessor:
    """Calculate emergency staffing shortages by role."""

    def __init__(self):

        self._validator = EmergencyDemandValidator()

    def assess(
        self,
        evidence: EmergencyEvidence,
    ) -> list[EmergencyStaffRoleAssessment]:
        """Validate evidence and assess individual staff roles."""

        validated, _, resolved = (
            self._validator.validate(evidence)
        )

        return self._calculate(
            validated,
            resolved,
        )

    @staticmethod
    def _calculate(
        evidence: EmergencyEvidence,
        resolved: ResolvedEmergencyDemand,
    ) -> list[EmergencyStaffRoleAssessment]:
        """Calculate using already validated emergency evidence.

        This is not an independent validation boundary.
        The emergency demand validator must run first.
        """

        context = evidence.agent_input.context

        requirements = context.resource_requirements

        if (
            requirements is None
            or not requirements.is_complete
        ):

            raise InvalidResourceDataError(
                "Complete emergency requirements are required."
            )

        if (
            resolved.context_id != context.context_id
            or resolved.requirements_id
            != requirements.requirements_id
            or resolved.source_reference
            != requirements.source_reference
            or resolved.demand_scope
            != context.demand_scope
        ):

            raise InvalidResourceDataError(
                "Resolved emergency demand provenance mismatch."
            )

        result = evidence.staff_result

        if (
            result is None
            or result.snapshot is None
            or result.assessment is None
        ):

            raise InvalidResourceDataError(
                "Complete staff evidence is required."
            )

        snapshot = result.snapshot

        baseline = result.assessment

        if baseline.snapshot_id != snapshot.snapshot_id:

            raise InvalidResourceDataError(
                "Staff snapshot reference mismatch."
            )

        if (
            baseline.coverage_policy
            != "synthetic_assigned_coverage_v1"
        ):

            raise InvalidResourceDataError(
                "Unsupported staffing coverage policy."
            )

        baseline_roles = {
            item.role.strip().casefold(): item
            for item in baseline.role_assessments
        }

        if len(baseline_roles) != len(
            baseline.role_assessments
        ):

            raise InvalidResourceDataError(
                "Duplicate baseline staffing roles."
            )

        observed_roles = {
            item.role.strip().casefold(): item
            for item in snapshot.role_summaries
        }

        if len(observed_roles) != len(
            snapshot.role_summaries
        ):

            raise InvalidResourceDataError(
                "Duplicate observed staffing roles."
            )

        if not set(observed_roles).issubset(
            baseline_roles
        ):

            raise InvalidResourceDataError(
                "Observed staff role missing from baseline."
            )

        expected_incremental = {}

        for item in requirements.staff_requirements:

            role = item.role.strip().casefold()

            quantity = item.required_staff

            if quantity > 0 and role not in baseline_roles:

                raise InvalidResourceDataError(
                    f"Missing baseline staff role: {role}."
                )

            if context.demand_scope == "additional_to_forecast":

                expected_incremental[role] = quantity

        incremental = {
            item.role.strip().casefold(): item.required_staff
            for item in resolved.incremental_staff_demand
        }

        if len(incremental) != len(
            resolved.incremental_staff_demand
        ):

            raise InvalidResourceDataError(
                "Duplicate incremental staffing roles."
            )

        # Missing entries and explicit zero quantities are
        # equivalent after complete requirements validation.

        expected_positive = {
            role: quantity
            for role, quantity in expected_incremental.items()
            if quantity > 0
        }

        actual_positive = {
            role: quantity
            for role, quantity in incremental.items()
            if quantity > 0
        }

        if actual_positive != expected_positive:

            raise InvalidResourceDataError(
                "Resolved incremental staff demand mismatch."
            )

        assessments = []

        for role in sorted(baseline_roles):

            item = baseline_roles[role]

            observed = observed_roles.get(role)

            count_fields = (
                "total_staff",
                "available_staff",
                "on_duty_staff",
                "busy_staff",
                "off_duty_staff",
                "on_leave_staff",
            )

            for field in count_fields:

                observed_count = (
                    getattr(observed, field)
                    if observed is not None
                    else 0
                )

                if getattr(item, field) != observed_count:

                    raise InvalidResourceDataError(
                        f"Staff evidence mismatch for {role}: "
                        f"{field}."
                    )

            coverage = (
                observed.available_staff
                + observed.on_duty_staff
                + observed.busy_staff
                if observed is not None
                else 0
            )

            if coverage != item.assumed_coverage:

                raise InvalidResourceDataError(
                    f"Staff coverage mismatch for {role}."
                )

            baseline_required = item.required_staff

            incremental_required = incremental.get(
                role,
                0,
            )

            adjusted_required = (
                baseline_required
                + incremental_required
            )

            baseline_shortage = max(
                0,
                baseline_required - coverage,
            )

            adjusted_shortage = max(
                0,
                adjusted_required - coverage,
            )

            if baseline_shortage != item.projected_shortage:

                raise InvalidResourceDataError(
                    f"Baseline staff shortage mismatch for {role}."
                )

            assessments.append(
                EmergencyStaffRoleAssessment(
                    role=role,
                    baseline_required_staff=baseline_required,
                    incremental_required_staff=incremental_required,
                    assumed_coverage=coverage,
                    adjusted_required_staff=adjusted_required,
                    baseline_shortage=baseline_shortage,
                    adjusted_shortage=adjusted_shortage,
                )
            )

        if not assessments:

            raise InvalidResourceDataError(
                "Baseline staffing roles are required."
            )

        if sum(
            item.baseline_shortage
            for item in assessments
        ) != baseline.total_projected_shortage:

            raise InvalidResourceDataError(
                "Total baseline staff shortage mismatch."
            )

        if sum(
            item.assumed_coverage
            for item in assessments
        ) != baseline.total_assumed_coverage:

            raise InvalidResourceDataError(
                "Total baseline staff coverage mismatch."
            )

        return assessments
