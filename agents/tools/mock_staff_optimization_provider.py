"""Synthetic staff optimization provider.

Returns controlled hypothetical results.
Does not implement OR-Tools or allocate actual staff.
"""

from agents.core.enums import DataSource

from agents.core.models import utc_now

from agents.core.staff_optimization_models import (
    StaffOptimizationRequest,
    StaffOptimizationResult,
    StaffOptimizationStatus,
    StaffRoleCoverage,
)


class MockStaffOptimizationProvider:
    """Controlled synthetic optimization scenarios."""

    def __init__(
        self,
        status: StaffOptimizationStatus = "insufficient_data",
    ):

        if status not in (
            "feasible",
            "infeasible",
            "insufficient_data",
        ):
            raise ValueError(
                "Unsupported staff optimization scenario."
            )

        self.status = status

    @property
    def data_source(self) -> DataSource:

        return DataSource.SYNTHETIC_MOCK

    def optimize_staff(
        self,
        request: StaffOptimizationRequest,
    ) -> dict:

        request = StaffOptimizationRequest.model_validate(
            request.model_dump()
        )

        feasible = self.status == "feasible"

        role_coverage = [
            StaffRoleCoverage(
                role=item.role,
                requested_shortage=item.projected_shortage,
                covered_shortage=(
                    item.projected_shortage
                    if feasible
                    else 0
                ),
            )
            for item in request.role_shortages
        ]

        explanations = {
            "feasible": (
                "Controlled synthetic scenario assumes "
                "full role-specific shortage coverage. "
                "No actual staff allocation was evaluated."
            ),
            "infeasible": (
                "Controlled synthetic scenario represents "
                "an infeasible optimization outcome. "
                "No actual solver was executed."
            ),
            "insufficient_data": (
                "Staff eligibility, donor department coverage "
                "and scheduling constraints are not verified."
            ),
        }

        result = StaffOptimizationResult(
            assessment_id=request.assessment_id,
            snapshot_id=request.snapshot_id,
            forecast_id=request.forecast_id,
            department_code=request.department_code,
            shift=request.shift,
            forecast_hours=request.forecast_hours,
            status=self.status,
            role_coverage=role_coverage,
            total_requested_shortage=sum(
                item.requested_shortage
                for item in role_coverage
            ),
            total_covered_shortage=sum(
                item.covered_shortage
                for item in role_coverage
            ),
            total_remaining_shortage=sum(
                item.remaining_shortage
                for item in role_coverage
            ),
            constraints=[
                "Synthetic development scenario only.",
                "No actual OR-Tools solver was executed.",
                "Staff roles cannot substitute for one another.",
                "Staff qualifications must be verified.",
                "Donor department coverage must be protected.",
                "Shift and working-hour limits must be verified.",
                "Busy staff are not assumed available for reassignment.",
                "Human approval is required for resource changes.",
                "Backend revalidation is required before execution.",
            ],
            explanation=explanations[self.status],
            data_source=self.data_source,
            generated_at=utc_now(),
        )

        return result.model_dump(mode="json")
