"""Deterministic emergency capacity assessment models.

Provisional internal Member 1 models.
Synthetic operational decision support only.
These models do not authorize resource changes.
"""

from typing import Annotated, Literal

from pydantic import (
    AwareDatetime,
    Field,
    field_validator,
    model_validator,
)

from agents.core.enums import StaffShift

from agents.core.models import (
    InternalModel,
    new_id,
    utc_now,
)

from agents.core.emergency_requirement_models import (
    EmergencyEquipmentCategory,
)


NonNegativeCount = Annotated[
    int,
    Field(ge=0, strict=True),
]


class EmergencyBedAssessment(InternalModel):
    """Baseline and adjusted emergency bed demand."""

    snapshot_id: str = Field(min_length=1)

    forecast_id: str = Field(min_length=1)

    baseline_assessment_id: str = Field(min_length=1)

    baseline_demand: NonNegativeCount

    incremental_demand: NonNegativeCount

    available_beds: NonNegativeCount

    adjusted_demand: NonNegativeCount

    baseline_shortage: NonNegativeCount

    adjusted_shortage: NonNegativeCount

    @model_validator(mode="after")
    def validate_calculations(self):

        if self.adjusted_demand != (
            self.baseline_demand
            + self.incremental_demand
        ):

            raise ValueError(
                "Adjusted bed demand is inconsistent."
            )

        if self.baseline_shortage != max(
            0,
            self.baseline_demand - self.available_beds,
        ):

            raise ValueError(
                "Baseline bed shortage is inconsistent."
            )

        if self.adjusted_shortage != max(
            0,
            self.adjusted_demand - self.available_beds,
        ):

            raise ValueError(
                "Adjusted bed shortage is inconsistent."
            )

        return self

    @property
    def shortage_increase(self) -> int:

        return (
            self.adjusted_shortage
            - self.baseline_shortage
        )

    @property
    def optimization_required(self) -> bool:

        return self.adjusted_shortage > 0


class EmergencyStaffRoleAssessment(InternalModel):
    """Emergency staffing assessment for one role."""

    role: str = Field(
        min_length=1,
        max_length=64,
    )

    baseline_required_staff: NonNegativeCount

    incremental_required_staff: NonNegativeCount

    assumed_coverage: NonNegativeCount

    adjusted_required_staff: NonNegativeCount

    baseline_shortage: NonNegativeCount

    adjusted_shortage: NonNegativeCount

    @field_validator("role")
    @classmethod
    def normalize_role(cls, value: str) -> str:

        return value.strip().casefold()

    @model_validator(mode="after")
    def validate_calculations(self):

        if self.adjusted_required_staff != (
            self.baseline_required_staff
            + self.incremental_required_staff
        ):

            raise ValueError(
                "Adjusted staffing requirement is inconsistent."
            )

        if self.baseline_shortage != max(
            0,
            self.baseline_required_staff
            - self.assumed_coverage,
        ):

            raise ValueError(
                "Baseline staffing shortage is inconsistent."
            )

        if self.adjusted_shortage != max(
            0,
            self.adjusted_required_staff
            - self.assumed_coverage,
        ):

            raise ValueError(
                "Adjusted staffing shortage is inconsistent."
            )

        return self

    @property
    def shortage_increase(self) -> int:

        return (
            self.adjusted_shortage
            - self.baseline_shortage
        )

    @property
    def optimization_required(self) -> bool:

        return self.adjusted_shortage > 0


class EmergencyEquipmentAssessment(InternalModel):
    """Explicit equipment demand against observed availability."""

    category: EmergencyEquipmentCategory

    required_equipment: NonNegativeCount

    observed_total_equipment: NonNegativeCount

    available_equipment: NonNegativeCount

    projected_shortage: NonNegativeCount

    @model_validator(mode="after")
    def validate_calculations(self):

        if self.available_equipment > (
            self.observed_total_equipment
        ):

            raise ValueError(
                "Available equipment exceeds observed total."
            )

        if self.projected_shortage != max(
            0,
            self.required_equipment
            - self.available_equipment,
        ):

            raise ValueError(
                "Equipment shortage is inconsistent."
            )

        return self

    @property
    def optimization_required(self) -> bool:

        return self.projected_shortage > 0


class EmergencyCapacityAssessment(InternalModel):
    """Combined non-executable emergency capacity assessment."""

    assessment_id: str = Field(
        default_factory=new_id,
        min_length=1,
    )

    evidence_id: str = Field(min_length=1)

    readiness_id: str = Field(min_length=1)

    resolution_id: str = Field(min_length=1)

    event_id: str = Field(min_length=1)

    context_id: str = Field(min_length=1)

    requirements_id: str = Field(min_length=1)

    source_reference: str = Field(
        min_length=1,
        max_length=128,
    )

    department_code: str = Field(
        min_length=1,
        max_length=32,
    )

    shift: StaffShift

    forecast_hours: int = Field(
        ge=1,
        le=24,
        strict=True,
    )

    demand_scope: Literal[
        "included_in_forecast",
        "additional_to_forecast",
    ]

    bed_assessment: EmergencyBedAssessment

    staff_snapshot_id: str = Field(min_length=1)

    staff_forecast_id: str = Field(min_length=1)

    staff_baseline_assessment_id: str = Field(
        min_length=1,
    )

    staff_assessments: list[
        EmergencyStaffRoleAssessment
    ] = Field(min_length=1)

    equipment_snapshot_id: str = Field(min_length=1)

    equipment_assessments: list[
        EmergencyEquipmentAssessment
    ]

    evidence_refs: list[str] = Field(min_length=1)

    assumptions: list[str] = Field(min_length=1)

    coverage_policy: Literal[
        "synthetic_assigned_coverage_v1"
    ] = "synthetic_assigned_coverage_v1"

    policy_version: Literal[
        "synthetic_emergency_capacity_v1"
    ] = "synthetic_emergency_capacity_v1"

    created_at: AwareDatetime = Field(
        default_factory=utc_now,
    )

    synthetic_only: Literal[True] = True

    executable: Literal[False] = False

    execution_performed: Literal[False] = False

    resource_change_requires_approval: Literal[True] = True

    backend_revalidation_required: Literal[True] = True

    @field_validator("department_code")
    @classmethod
    def normalize_department(cls, value: str) -> str:

        return value.strip().upper()

    @model_validator(mode="before")
    @classmethod
    def revalidate_nested_assessments(cls, data):

        if isinstance(data, cls):

            data = data.model_dump(mode="python")

        if not isinstance(data, dict):

            return data

        payload = dict(data)

        bed = payload.get("bed_assessment")

        if isinstance(bed, EmergencyBedAssessment):

            payload["bed_assessment"] = (
                EmergencyBedAssessment.model_validate(
                    bed.model_dump(mode="python")
                )
            )

        nested_models = {
            "staff_assessments":
                EmergencyStaffRoleAssessment,

            "equipment_assessments":
                EmergencyEquipmentAssessment,
        }

        for field_name, model_type in nested_models.items():

            values = payload.get(field_name)

            if isinstance(values, list):

                payload[field_name] = [
                    model_type.model_validate(
                        item.model_dump(mode="python")
                    )
                    if isinstance(item, model_type)
                    else item
                    for item in values
                ]

        return payload

    @model_validator(mode="after")
    def validate_assessment(self):

        roles = [
            item.role
            for item in self.staff_assessments
        ]

        if len(roles) != len(set(roles)):

            raise ValueError(
                "Duplicate emergency staff assessment roles."
            )

        categories = [
            item.category
            for item in self.equipment_assessments
        ]

        if len(categories) != len(set(categories)):

            raise ValueError(
                "Duplicate emergency equipment categories."
            )

        if self.demand_scope == "included_in_forecast":

            if self.bed_assessment.incremental_demand != 0:

                raise ValueError(
                    "Included bed demand cannot be added again."
                )

            if any(
                item.incremental_required_staff != 0
                for item in self.staff_assessments
            ):

                raise ValueError(
                    "Included staff demand cannot be added again."
                )

        if any(
            not reference.strip()
            for reference in self.evidence_refs
        ):

            raise ValueError(
                "Evidence references cannot be blank."
            )

        if len(self.evidence_refs) != len(
            set(self.evidence_refs)
        ):

            raise ValueError(
                "Duplicate capacity evidence references."
            )

        required_references = {
            self.context_id,
            self.requirements_id,
            self.bed_assessment.snapshot_id,
            self.bed_assessment.forecast_id,
            self.bed_assessment.baseline_assessment_id,
            self.staff_snapshot_id,
            self.staff_forecast_id,
            self.staff_baseline_assessment_id,
            self.equipment_snapshot_id,
        }

        if not required_references.issubset(
            set(self.evidence_refs)
        ):

            raise ValueError(
                "Required capacity evidence references are missing."
            )

        if any(
            not assumption.strip()
            for assumption in self.assumptions
        ):

            raise ValueError(
                "Capacity assumptions cannot be blank."
            )

        return self

    @property
    def baseline_bed_shortage(self) -> int:

        return self.bed_assessment.baseline_shortage

    @property
    def adjusted_bed_shortage(self) -> int:

        return self.bed_assessment.adjusted_shortage

    @property
    def total_baseline_staff_shortage(self) -> int:

        return sum(
            item.baseline_shortage
            for item in self.staff_assessments
        )

    @property
    def total_adjusted_staff_shortage(self) -> int:

        return sum(
            item.adjusted_shortage
            for item in self.staff_assessments
        )

    @property
    def total_equipment_shortage(self) -> int:

        return sum(
            item.projected_shortage
            for item in self.equipment_assessments
        )

    @property
    def total_adjusted_staff_requirement(self) -> int:

        return sum(
            item.adjusted_required_staff
            for item in self.staff_assessments
        )

    @property
    def total_assumed_staff_coverage(self) -> int:

        return sum(
            item.assumed_coverage
            for item in self.staff_assessments
        )

    @property
    def shortage_dimensions(self) -> list[str]:

        dimensions = []

        if self.adjusted_bed_shortage > 0:

            dimensions.append("beds")

        if self.total_adjusted_staff_shortage > 0:

            dimensions.append("staff")

        if self.total_equipment_shortage > 0:

            dimensions.append("equipment")

        return dimensions

    @property
    def optimization_required(self) -> bool:

        return bool(self.shortage_dimensions)

    def validated_copy(self):

        return type(self).model_validate(
            self.model_dump(mode="python")
        )
