"""Standalone equipment contracts for explicit local demand. No time-series forecast."""

from datetime import timedelta
from typing import Annotated, Literal

from pydantic import AwareDatetime, ConfigDict, Field, StrictBool, model_validator

from agents.core.emergency_capacity_models import EmergencyEquipmentAssessment as CategoryAssessment
from agents.core.emergency_requirement_models import (
    EmergencyEquipmentCategory as KnownCategory,
    EmergencyEquipmentRequirement as EquipmentRequirement,
)
from agents.core.enums import DataSource, EventType
from agents.core.equipment_models import EquipmentCapacitySnapshot, EquipmentResource
from agents.core.models import HospitalEvent, InternalModel, utc_now
from agents.core.validation import detached
from agents.tools.equipment_resource_adapter import EquipmentResourceAdapter


# Provisional observation window for the offline graph, not a service standard.
WINDOW = timedelta(minutes=5)
Ref = Annotated[str, Field(strict=True, min_length=1, max_length=128)]
Count = Annotated[int, Field(strict=True, ge=0)]


class Checked(InternalModel):
    model_config = ConfigDict(frozen=True, hide_input_in_errors=True, revalidate_instances="always")

    @model_validator(mode="before")
    @classmethod
    def detach(cls, value):
        return detached(value)


class Advisory(Checked):
    synthetic_only: Literal[True]
    executable: Literal[False]
    execution_performed: Literal[False]
    resource_change_requires_approval: Literal[True]
    backend_revalidation_required: Literal[True]


def safety() -> dict:
    return dict(synthetic_only=True, executable=False, execution_performed=False,
                resource_change_requires_approval=True, backend_revalidation_required=True)


class Candidate(Checked):
    """Explicitly offered synthetic asset outside the observed local pool."""

    asset: EquipmentResource
    target_department: Ref
    transfer_eligible: StrictBool
    eligibility_ref: Ref
    observed_at: AwareDatetime
    data_source: Literal[DataSource.SYNTHETIC_MOCK]

    @model_validator(mode="after")
    def validate_offer(self):
        if (
            not self.asset.department_code or self.asset.category == "unknown"
            or self.asset.department_code.upper() == self.target_department.upper()
            or self.asset.updated_at > self.observed_at or self.observed_at > utc_now()
        ):
            raise ValueError("Invalid candidate provenance.")
        return self


class EquipmentContext(Checked):
    requirements_id: Ref
    requirements: tuple[EquipmentRequirement, ...]
    candidates: tuple[Candidate, ...] = ()

    @model_validator(mode="after")
    def unique(self):
        categories = {r.category for r in self.requirements}
        if len(categories) != len(self.requirements):
            raise ValueError("Duplicate requirement.")
        if len({c.asset.asset_tag for c in self.candidates}) != len(self.candidates):
            raise ValueError("Duplicate candidate.")
        if any(c.asset.category not in categories for c in self.candidates):
            raise ValueError("Candidate outside requirement scope.")
        return self


class EquipmentAgentInput(Checked):
    event: HospitalEvent
    context: EquipmentContext | None = None

    @model_validator(mode="after")
    def validate_input(self):
        if self.event.event_type != EventType.EQUIPMENT_ALERT or self.event.created_at > utc_now():
            raise ValueError("Expected a current equipment alert.")
        self.event.department_code = self.event.department_code.upper()
        if self.context and any(c.target_department != self.event.department_code
                                for c in self.context.candidates):
            raise ValueError("Candidate destination mismatch.")
        return self


class Observation(Checked):
    snapshot: EquipmentCapacitySnapshot
    assets: tuple[EquipmentResource, ...]

    @model_validator(mode="before")
    @classmethod
    def require_snapshot_metadata(cls, value):
        data = dict(value) if isinstance(value, cls) else value
        if isinstance(data, dict):
            snapshot = data.get("snapshot")
            if not isinstance(snapshot, (EquipmentCapacitySnapshot, dict)) or not (
                EquipmentCapacitySnapshot.model_fields.keys() <= dict(snapshot).keys()
            ):
                raise ValueError("Incomplete snapshot.")
        return value

    @model_validator(mode="after")
    def check_assets(self):
        s = self.snapshot
        if (
            len({a.asset_tag for a in self.assets}) != len(self.assets)
            or any(a.department_code != s.department_code or a.updated_at > s.captured_at
                   for a in self.assets)
            or s.category_summaries != EquipmentResourceAdapter._summarize_categories(list(self.assets))
        ):
            raise ValueError("Snapshot does not match asset evidence.")
        return self

    def fresh(self, at):
        s = self.snapshot
        # Only fixture updates are stamped at observation. Backend updates may be much older.
        return timedelta(0) <= at - s.captured_at <= WINDOW and (
            s.data_source != DataSource.SYNTHETIC_MOCK
            or all(at - a.updated_at <= WINDOW for a in self.assets)
        )


class EquipmentAssessment(Checked):
    snapshot_id: Ref
    requirements_id: Ref
    department_code: Ref
    assessed_at: AwareDatetime
    categories: tuple[CategoryAssessment, ...]
    projected_shortage: Count

    @model_validator(mode="after")
    def totals(self):
        if (len({row.category for row in self.categories}) != len(self.categories)
                or sum(row.projected_shortage for row in self.categories) != self.projected_shortage):
            raise ValueError("Equipment shortage total or category mismatch.")
        return self

    @property
    def gaps(self):
        return {r.category: r.projected_shortage for r in self.categories if r.projected_shortage}


def assess_equipment(request: EquipmentAgentInput, observation: Observation) -> EquipmentAssessment:
    snapshot, context = observation.snapshot, request.context
    if context is None or request.event.department_code != snapshot.department_code:
        raise ValueError("Explicit requirements and matching observation required.")
    rows = []
    for requirement in context.requirements:
        summary = snapshot.get_category_summary(requirement.category)
        available = summary.available_equipment if summary else 0
        rows.append(CategoryAssessment(
            category=requirement.category, required_equipment=requirement.required_equipment,
            observed_total_equipment=summary.total_equipment if summary else 0,
            available_equipment=available,
            projected_shortage=max(0, requirement.required_equipment - available),
        ))
    return EquipmentAssessment(
        snapshot_id=snapshot.snapshot_id, department_code=snapshot.department_code,
        requirements_id=context.requirements_id, categories=rows, assessed_at=utc_now(),
        projected_shortage=sum(r.projected_shortage for r in rows),
    )


def validate_assessment(request, observation, assessment):
    if observation and observation.snapshot.department_code != request.event.department_code:
        raise ValueError("Equipment department mismatch.")
    if observation is None or request.context is None:
        if assessment is not None:
            raise ValueError("Assessment without evidence.")
        return
    s, context = observation.snapshot, request.context
    if (
        assessment is None or assessment.snapshot_id != s.snapshot_id
        or assessment.department_code != s.department_code
        or assessment.requirements_id != context.requirements_id
        or not observation.fresh(assessment.assessed_at)
        or len(assessment.categories) != len(context.requirements)
    ):
        raise ValueError("Assessment provenance mismatch.")
    for row, demand in zip(assessment.categories, context.requirements, strict=True):
        summary = s.get_category_summary(demand.category)
        if (row.category != demand.category or row.required_equipment != demand.required_equipment
                or row.available_equipment != (summary.available_equipment if summary else 0)
                or row.observed_total_equipment != (summary.total_equipment if summary else 0)):
            raise ValueError("Assessment differs from requirements or observed availability.")
