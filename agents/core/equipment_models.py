"""Reusable equipment resource and capacity models.

Provisional internal models for synthetic operational analysis.
These models do not establish clinical equipment suitability.
"""

from typing import Literal

from pydantic import (
    AwareDatetime,
    Field,
    model_validator,
)

from agents.core.enums import (
    DataSource,
    EquipmentStatus,
)

from agents.core.models import (
    InternalModel,
    new_id,
    utc_now,
)


EquipmentCategory = Literal[
    "ventilator",
    "wheelchair",
    "patient_monitor",
    "infusion_pump",
    "unknown",
]


class EquipmentResource(InternalModel):
    """Validated individual equipment resource."""

    asset_tag: str = Field(
        min_length=1,
        max_length=64,
    )

    name: str = Field(
        min_length=1,
        max_length=160,
    )

    department_code: str | None = Field(
        default=None,
        min_length=1,
        max_length=32,
    )

    category: EquipmentCategory

    status: EquipmentStatus

    utilization_pct: float = Field(
        ge=0,
        le=100,
        strict=True,
        allow_inf_nan=False,
    )

    updated_at: AwareDatetime

    @property
    def is_available(self) -> bool:

        return self.status == EquipmentStatus.AVAILABLE


class EquipmentCategorySummary(InternalModel):
    """Equipment counts for a single category."""

    category: EquipmentCategory

    total_equipment: int = Field(
        ge=0,
        strict=True,
    )

    available_equipment: int = Field(
        ge=0,
        strict=True,
    )

    in_use_equipment: int = Field(
        ge=0,
        strict=True,
    )

    maintenance_equipment: int = Field(
        ge=0,
        strict=True,
    )

    reserved_equipment: int = Field(
        ge=0,
        strict=True,
    )

    average_utilization_pct: float | None = Field(
        default=None,
        ge=0,
        le=100,
        strict=True,
        allow_inf_nan=False,
    )

    @model_validator(mode="after")
    def validate_counts(self):

        status_total = (
            self.available_equipment
            + self.in_use_equipment
            + self.maintenance_equipment
            + self.reserved_equipment
        )

        if status_total != self.total_equipment:

            raise ValueError(
                "Equipment status counts must equal total equipment."
            )

        if self.total_equipment == 0:

            if self.average_utilization_pct is not None:

                raise ValueError(
                    "Empty categories cannot have average utilization."
                )

        elif self.average_utilization_pct is None:

            raise ValueError(
                "Nonempty categories require average utilization."
            )

        return self

    @property
    def availability_rate(self) -> float | None:

        if self.total_equipment == 0:

            return None

        return round(
            self.available_equipment
            / self.total_equipment
            * 100,
            2,
        )


class EquipmentCapacitySnapshot(InternalModel):
    """Department-level equipment capacity evidence."""

    snapshot_id: str = Field(
        default_factory=new_id,
        min_length=1,
    )

    department_code: str = Field(
        min_length=1,
        max_length=32,
    )

    total_equipment: int = Field(
        ge=0,
        strict=True,
    )

    category_summaries: list[
        EquipmentCategorySummary
    ] = Field(
        default_factory=list,
    )

    data_source: DataSource

    captured_at: AwareDatetime = Field(
        default_factory=utc_now,
    )

    synthetic_only: Literal[True] = True

    executable: Literal[False] = False

    execution_performed: Literal[False] = False

    resource_change_requires_approval: Literal[True] = True

    backend_revalidation_required: Literal[True] = True

    @model_validator(mode="after")
    def validate_snapshot(self):

        if self.data_source not in (
            DataSource.SYNTHETIC_MOCK,
            DataSource.BACKEND,
        ):

            raise ValueError(
                "Invalid equipment resource data source."
            )

        categories = [
            summary.category
            for summary in self.category_summaries
        ]

        if len(categories) != len(set(categories)):

            raise ValueError(
                "Duplicate equipment categories."
            )

        category_total = sum(
            summary.total_equipment
            for summary in self.category_summaries
        )

        if category_total != self.total_equipment:

            raise ValueError(
                "Category totals must equal total equipment."
            )

        return self

    @property
    def available_equipment(self) -> int:

        return sum(
            summary.available_equipment
            for summary in self.category_summaries
        )

    @property
    def in_use_equipment(self) -> int:

        return sum(
            summary.in_use_equipment
            for summary in self.category_summaries
        )

    @property
    def maintenance_equipment(self) -> int:

        return sum(
            summary.maintenance_equipment
            for summary in self.category_summaries
        )

    @property
    def reserved_equipment(self) -> int:

        return sum(
            summary.reserved_equipment
            for summary in self.category_summaries
        )

    @property
    def availability_rate(self) -> float | None:

        if self.total_equipment == 0:

            return None

        return round(
            self.available_equipment
            / self.total_equipment
            * 100,
            2,
        )

    @property
    def average_utilization_pct(self) -> float | None:

        if self.total_equipment == 0:

            return None

        weighted_total = sum(
            summary.total_equipment
            * summary.average_utilization_pct
            for summary in self.category_summaries
            if summary.average_utilization_pct is not None
        )

        return round(
            weighted_total / self.total_equipment,
            2,
        )

    def get_category_summary(
        self,
        category: EquipmentCategory,
    ) -> EquipmentCategorySummary | None:

        for summary in self.category_summaries:

            if summary.category == category:

                return summary

        return None
