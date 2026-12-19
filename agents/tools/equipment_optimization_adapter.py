"""Strict synthetic fixture validation. No solver or actual allocation."""

from collections import Counter
from datetime import timedelta
from typing import Literal, Protocol

from pydantic import AwareDatetime, ValidationError, model_validator

from agents.core.enums import DataSource
from agents.core.equipment_agent_models import (
    Advisory, Candidate, Checked, Count, EquipmentAssessment, KnownCategory, Ref, WINDOW, safety,
)
from agents.core.exceptions import ProviderUnavailableError
from agents.core.models import new_id, utc_now
from agents.tools.optimization_adapter import InvalidOptimizationResponse


def eligible_candidates(context, observation, assessment, at):
    if not assessment or not assessment.gaps or observation.snapshot.data_source != DataSource.SYNTHETIC_MOCK:
        return ()
    local = {asset.asset_tag for asset in observation.assets}
    return tuple(c for c in context.candidates if (
        c.asset.asset_tag not in local and c.asset.category in assessment.gaps
        and c.transfer_eligible and c.asset.is_available
        and c.target_department == assessment.department_code
        and timedelta(0) <= at - c.observed_at <= WINDOW
    ))


class PlanningRequest(Checked):
    run_id: Ref
    assessment: EquipmentAssessment
    candidates: tuple[Candidate, ...]
    requested_at: AwareDatetime
    captured_at: AwareDatetime
    data_source: Literal[DataSource.SYNTHETIC_MOCK]

    @model_validator(mode="after")
    def validate_request(self):
        a = self.assessment
        if (not a.gaps or not self.candidates
                or len({c.asset.asset_tag for c in self.candidates}) != len(self.candidates)
                or not self.captured_at <= a.assessed_at <= self.requested_at <= utc_now()
                or self.requested_at - self.captured_at > WINDOW
                or any(not c.transfer_eligible or not c.asset.is_available
                       or c.target_department != a.department_code or c.asset.category not in a.gaps
                       or not timedelta(0) <= self.requested_at - c.observed_at <= WINDOW
                       for c in self.candidates)):
            raise ValueError("Invalid planning evidence.")
        return self


class Allocation(Checked):
    asset_tag: Ref
    category: KnownCategory


class EquipmentPlan(Advisory):
    plan_id: Ref
    run_id: Ref
    snapshot_id: Ref
    requirements_id: Ref
    department_code: Ref
    requested: dict[KnownCategory, Count]
    covered: Count
    remaining: Count
    status: Literal["feasible", "infeasible"]
    allocations: tuple[Allocation, ...]
    generated_at: AwareDatetime
    hypothetical: Literal[True]
    data_source: Literal[DataSource.SYNTHETIC_MOCK]

    def verify(self, request: PlanningRequest, at):
        assessment = request.assessment
        assets = {c.asset.asset_tag: c.asset.category for c in request.candidates}
        tags = {a.asset_tag for a in self.allocations}
        expected = assessment.gaps if self.status == "feasible" else {}
        if (
            self.plan_id in (assessment.snapshot_id, assessment.requirements_id)
            or self.run_id != request.run_id or self.snapshot_id != assessment.snapshot_id
            or self.requirements_id != assessment.requirements_id
            or self.department_code != assessment.department_code or self.requested != assessment.gaps
            or not request.requested_at <= self.generated_at <= at
            or at - request.captured_at > WINDOW
            or any(at - c.observed_at > WINDOW for c in request.candidates)
            or len(tags) != len(self.allocations)
            or any(assets.get(a.asset_tag) != a.category for a in self.allocations)
            or Counter(a.category for a in self.allocations) != expected
            or self.covered != len(tags) or self.remaining != assessment.projected_shortage - len(tags)
        ):
            raise ValueError("Unsupported equipment plan.")


class EquipmentOptimizationProvider(Protocol):
    data_source: DataSource

    def optimize_equipment(self, request: PlanningRequest) -> EquipmentPlan | dict: ...


class EquipmentOptimizationAdapter:
    def __init__(self, provider: EquipmentOptimizationProvider):
        self.provider = provider

    def optimize(self, request: PlanningRequest) -> EquipmentPlan:
        try:
            request = PlanningRequest.model_validate(request)
            now = utc_now()
            if (self.provider.data_source != DataSource.SYNTHETIC_MOCK
                    or now - request.captured_at > WINDOW
                    or any(now - c.observed_at > WINDOW for c in request.candidates)):
                raise InvalidOptimizationResponse("Unsupported planning evidence.")
            raw = self.provider.optimize_equipment(request.model_copy(deep=True))
        except (TimeoutError, ConnectionError, ProviderUnavailableError):
            raise ProviderUnavailableError("Equipment planning unavailable.") from None
        except ValidationError:
            raise InvalidOptimizationResponse("Malformed planning evidence.") from None
        try:
            plan = EquipmentPlan.model_validate(raw)
            plan.verify(request, utc_now())
            return plan
        except ValueError:
            raise InvalidOptimizationResponse("Invalid equipment plan.") from None


class MockEquipmentOptimizationProvider:
    """Replay explicitly supplied synthetic allocations, never search for assets."""

    data_source = DataSource.SYNTHETIC_MOCK

    def __init__(self, allocations: tuple[Allocation, ...] = ()):
        self.allocations = allocations

    def optimize_equipment(self, request):
        a = request.assessment
        return EquipmentPlan(
            plan_id=new_id(), run_id=request.run_id, snapshot_id=a.snapshot_id,
            requirements_id=a.requirements_id, department_code=a.department_code,
            requested=a.gaps, covered=len(self.allocations),
            remaining=a.projected_shortage - len(self.allocations),
            status="feasible" if self.allocations else "infeasible",
            allocations=self.allocations, generated_at=utc_now(), hypothetical=True,
            data_source=self.data_source, **safety(),
        )
