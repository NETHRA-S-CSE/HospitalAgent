"""Synthetic planning responses for adapter testing.

No actual optimization or simulation is performed.
"""

from agents.core.enums import DataSource

from agents.core.planning_models import (
    OptimizationRequest,
    OptimizationResult,
    SimulationRequest,
    SimulationResult,
)


class MockOptimizationProvider:

    def __init__(
        self,
        status="insufficient_data",
    ):

        if status not in (
            "feasible",
            "infeasible",
            "insufficient_data",
        ):
            raise ValueError("Unknown mock scenario.")

        self.status = status

    @property
    def data_source(self) -> DataSource:

        return DataSource.SYNTHETIC_MOCK

    def optimize_beds(
        self,
        request: OptimizationRequest,
    ) -> dict:

        covered = (
            request.projected_shortage
            if self.status == "feasible"
            else 0
        )

        result = OptimizationResult(
            assessment_id=request.assessment_id,
            snapshot_id=request.snapshot_id,
            department_code=request.department_code,

            status=self.status,

            requested_shortage=request.projected_shortage,
            covered_shortage=covered,

            constraints=[
                "Synthetic scenario only.",
                "Actual resource eligibility not evaluated.",
                "Staffing and equipment must be verified.",
                "Authorized human approval required.",
                "Backend revalidation required.",
            ],

            explanation=(
                f"Fixed mock outcome: {self.status}. "
                "No actual solver was executed."
            ),

            data_source=self.data_source,
        )

        return result.model_dump(mode="json")


class MockSimulationProvider:

    @property
    def data_source(self) -> DataSource:

        return DataSource.SYNTHETIC_MOCK

    def simulate_bed_plan(
        self,
        request: SimulationRequest,
    ) -> dict:

        result = SimulationResult(
            optimization_id=request.optimization_id,
            assessment_id=request.assessment_id,
            snapshot_id=request.snapshot_id,
            department_code=request.department_code,

            forecast_hours=request.forecast_hours,

            baseline_shortage=request.baseline_shortage,

            simulated_shortage=0,

            assumptions=[
                "Fixed synthetic simulation outcome.",
                "No SimPy simulation was executed.",
                "Assumes hypothetical complete shortage coverage.",
                "No operational improvement has been measured.",
            ],

            data_source=self.data_source,
        )

        return result.model_dump(mode="json")
