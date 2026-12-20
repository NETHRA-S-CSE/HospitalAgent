"""Internal aggregate evidence for synthetic departmental flow reviews."""

from datetime import datetime, timedelta
from typing import Annotated, Literal

from pydantic import (
    AwareDatetime, BeforeValidator, ConfigDict, Field, StrictBool, field_validator, model_validator,
)

from agents.core.enums import DataSource, EventType
from agents.core.exceptions import StaleResourceDataError
from agents.core.models import HospitalEvent, InternalModel, utc_now
from agents.core.validation import detached


# flow-v1: max age five minutes, zero future skew. No assumption about clinical timelines.
MAX_AGE = timedelta(minutes=5)
Count = Annotated[int, Field(strict=True, ge=0)]
Minutes = Annotated[float, Field(strict=True, ge=0, allow_inf_nan=False)]
Identity = Annotated[str, Field(strict=True, min_length=1, max_length=128)]
Department = Annotated[str, Field(strict=True, min_length=1, max_length=32)]
Hours = Annotated[int, Field(strict=True)]


class FlowModel(InternalModel):
    model_config = ConfigDict(frozen=True, hide_input_in_errors=True, revalidate_instances="always")

    @model_validator(mode="before")
    @classmethod
    def revalidate(cls, value):
        return detached(value)

    @field_validator("window_hours", check_fields=False)
    @classmethod
    def supported_window(cls, hours):
        if hours is not None and hours not in (1, 6, 12, 24):
            raise ValueError("Unsupported mock estimation window.")
        return hours


class DepartmentRecord(FlowModel):
    department_code: Department

    @field_validator("department_code", mode="before")
    @classmethod
    def normalize(cls, value):
        return value.strip().upper() if isinstance(value, str) else value


def timestamp(value):
    if isinstance(value, datetime) or isinstance(value, str) and "T" in value:
        return value
    raise ValueError("Expected an aware ISO timestamp.")


Timestamp = Annotated[AwareDatetime, BeforeValidator(timestamp)]
ResourceSource = Literal[DataSource.SYNTHETIC_MOCK, DataSource.BACKEND]


class FlowPolicy(FlowModel):
    version: Identity
    queue_limit: Count
    admission_limit: Count
    wait_limit_minutes: Minutes
    capacity_review_at_or_below: Count | None = None
    synthetic_only: Literal[True]


class PatientFlowContext(FlowModel):
    policy: FlowPolicy | None = None
    window_hours: Hours | None = None


class PatientFlowAgentInput(FlowModel):
    event: HospitalEvent
    context: PatientFlowContext | None = None

    @model_validator(mode="after")
    def validate_event(self):
        if self.event.event_type != EventType.PATIENT_FLOW_ALERT or self.event.created_at > utc_now():
            raise ValueError("Expected a current patient flow alert.")
        self.event.department_code = self.event.department_code.upper()
        return self

    @property
    def window(self):
        return self.context.window_hours if self.context else None


class Evidence(DepartmentRecord):
    observed_at: Timestamp
    data_source: ResourceSource


class ClearanceEvidence(Evidence):
    evidence_id: Identity
    authorized_clearance_confirmed: StrictBool
    delayed_count: Count | None

    @model_validator(mode="after")
    def require_clearance(self):
        if not self.authorized_clearance_confirmed and self.delayed_count is not None:
            raise ValueError("Cannot assess logistics without clearance evidence.")
        return self


class CapacityEvidence(Evidence):
    evidence_id: Identity
    available_beds: Count


class FlowObservation(Evidence):
    observation_id: Identity
    unit: Literal["minutes"]
    queue_count: Count | None = None
    waiting_for_admission: Count | None = None
    observed_average_wait_minutes: Minutes | None = None
    transfer_delays: Count | None = None
    clearance: ClearanceEvidence | None = None
    capacity: CapacityEvidence | None = None

    @property
    def references(self):
        return (self.observation_id, *(e.evidence_id for e in (self.clearance, self.capacity) if e))

    @model_validator(mode="after")
    def relationships(self):
        if (self.queue_count is not None and self.waiting_for_admission is not None
                and self.waiting_for_admission > self.queue_count):
            raise ValueError("Admission subset exceeds the confirmed queue.")
        if len(set(self.references)) != len(self.references):
            raise ValueError("Duplicate observation evidence.")
        for item in (self.clearance, self.capacity):
            if item and (item.department_code != self.department_code or item.observed_at > self.observed_at):
                raise ValueError("Inconsistent observation evidence.")
        return self

    def require_fresh(self, at):
        for item in (self, self.clearance, self.capacity):
            if item and not timedelta(0) <= at - item.observed_at <= MAX_AGE:
                raise StaleResourceDataError("Refresh patient flow evidence.")


class WaitRequest(DepartmentRecord):
    request_id: Identity
    run_id: Identity
    event_id: str = Field(strict=True, min_length=1)
    observation_id: Identity
    observation_source: ResourceSource
    observed_at: Timestamp
    window_hours: Hours
    requested_at: Timestamp
    unit: Literal["minutes"]

    @model_validator(mode="after")
    def consistent(self):
        ids = (self.request_id, self.run_id, self.event_id, self.observation_id)
        if len(set(ids)) != len(ids) or not timedelta(0) <= self.requested_at - self.observed_at <= MAX_AGE:
            raise ValueError("Invalid waiting estimate request.")
        return self


class WaitEstimate(DepartmentRecord):
    estimate_id: Identity
    request_id: Identity
    observation_id: Identity
    window_hours: Hours
    generated_at: Timestamp
    unit: Literal["minutes"]
    estimated_average_wait_minutes: Minutes
    data_source: Literal[DataSource.SYNTHETIC_MOCK, DataSource.INTELLIGENCE]

    def verify(self, request, references, at):
        if (self.request_id != request.request_id or self.department_code != request.department_code
                or self.observation_id != request.observation_id or self.window_hours != request.window_hours
                or self.estimate_id in (*references, request.event_id, request.run_id, request.request_id)
                or not request.requested_at <= self.generated_at <= at
                or at - request.observed_at > MAX_AGE):
            raise ValueError("Waiting estimate provenance mismatch.")
