"""Provisional, single-workflow synthetic coordination evidence. No execution contract."""

from datetime import datetime, timedelta
from hashlib import sha256
from typing import Annotated, Literal, get_args

from pydantic import AwareDatetime, BeforeValidator, ConfigDict, Field, StrictBool, model_validator

from agents.core.enums import AgentName
from agents.core.equipment_agent_models import KnownCategory
from agents.core.exceptions import StaleResourceDataError
from agents.core.models import InternalModel
from agents.core.orchestrator_models import OrchestratorResult
from agents.core.validation import detached
from agents.tools.reasoning_policy import SYNTHETIC_DEPARTMENTS


MAX_AGE = timedelta(minutes=5)
MAX_ALTERNATIVES = 2
Key = Annotated[str, Field(strict=True, min_length=1, max_length=128)]
Count = Annotated[int, Field(strict=True, ge=0)]
Kind = Literal["bed", "staff", "equipment", "inventory"]
Unit = Literal["bed", "person", "asset", "boxes", "units", "bags", "packs", "bottles", "tubes"]
UNITS = {"bed": "bed", "staff": "person", "equipment": "asset"}
CATEGORIES = {
    "bed": {"icu", "general", "emergency", "surgical", "pediatric"},
    "staff": {"doctor", "nurse", "support"},
    "equipment": frozenset(get_args(KnownCategory)) - {"unknown"},
}
DOMAINS = {
    AgentName.BED: ("bed",), AgentName.STAFF: ("staff",),
    AgentName.EQUIPMENT: ("equipment",), AgentName.INVENTORY: ("inventory",),
    AgentName.EMERGENCY: ("bed", "staff", "equipment"),
}


def timestamp(value):
    if isinstance(value, datetime) or isinstance(value, str) and "T" in value:
        return value
    raise ValueError("Expected aware ISO time.")


Time = Annotated[AwareDatetime, BeforeValidator(timestamp)]


def unique(values):
    if len(values) != len(set(values)):
        raise ValueError("Duplicate coordination identity.")


class Checked(InternalModel):
    model_config = ConfigDict(frozen=True, hide_input_in_errors=True, revalidate_instances="always")

    @model_validator(mode="before")
    @classmethod
    def rebuild(cls, raw):
        return detached(raw)


class Item(Checked):
    kind: Kind
    category: Key  # Ward type, staff role, equipment type or SKU.
    unit: Unit
    department: Key
    start: Time
    end: Time

    @model_validator(mode="after")
    def scope(self):
        if self.start >= self.end or self.department not in SYNTHETIC_DEPARTMENTS:
            raise ValueError("Invalid interval or department.")
        if self.kind == "inventory":
            if self.unit in UNITS.values():
                raise ValueError("Inventory requires a stock unit.")
        elif self.unit != UNITS[self.kind] or self.category not in CATEGORIES[self.kind]:
            raise ValueError("Unit mismatch.")
        return self


class Requirement(Item):
    requirement_id: Key
    finding_id: Key
    quantity: Count


class Resource(Item):
    scenario_id: Key
    resource_id: Key
    snapshot_id: Key
    capacity: Count
    status: Literal["available", "reserved", "maintenance", "occupied", "in_use", "unavailable"]
    eligible_for: tuple[Key, ...] | None  # Explicit compatibility by requirement.
    transfer_allowed: StrictBool | None
    donor_protected: StrictBool | None

    @model_validator(mode="after")
    def exclusive(self):
        if self.kind != "inventory" and self.capacity != 1:
            raise ValueError("Exclusive resource capacity must be one.")
        unique(self.eligible_for or ())
        return self


class Claim(Checked):
    claim_id: Key
    requirement_id: Key
    resource_id: Key
    quantity: Annotated[int, Field(strict=True, gt=0)]
    unit: Unit


class Plan(Checked):
    plan_id: Key
    claims: tuple[Claim, ...] = Field(min_length=1, max_length=64)


class Candidate(Checked):
    """Plans coexist within one option. Distinct candidates are alternatives."""
    candidate_id: Key
    snapshot_id: Key
    scenario_id: Key
    plans: tuple[Plan, ...] = Field(min_length=1, max_length=16)
    fulfillment: Literal["full", "partial"]
    staff_schedule_verified: StrictBool | None  # Entire schedule including rest and hours.


class Policy(Checked):
    version: Literal["coordination-demo-v1"]
    mode: Literal["strict", "partial_review"]
    enabled: StrictBool
    synthetic_only: Literal[True]


def fingerprint(model):
    return sha256(model.model_dump_json().encode()).hexdigest()


def evidence_times(tree):
    if isinstance(tree, dict):
        for key, value in tree.items():
            if key in ("data_source", "resource_data_source", "forecast_data_source"):
                if value != "synthetic_mock":
                    raise ValueError("Only synthetic analysis evidence is supported.")
            if key.endswith("_at") and isinstance(value, datetime):
                yield value
            yield from evidence_times(value)
    elif isinstance(tree, (list, tuple)):
        for value in tree:
            yield from evidence_times(value)


def record_ids(tree):
    if isinstance(tree, dict):
        for key, value in tree.items():
            if key.endswith(("_id", "_reference")) and isinstance(value, str):
                yield value
            elif key == "evidence_refs":
                yield from value
            else:
                yield from record_ids(value)
    elif isinstance(tree, (tuple, list)):
        for value in tree:
            yield from record_ids(value)


class NegotiationContext(Checked):
    request_id: Key
    workflow_id: Key
    analysis_digest: Key
    evidence_refs: tuple[Key, ...] = Field(min_length=1)
    scenario_id: Key
    snapshot_id: Key
    observed_at: Time
    synthetic_only: Literal[True]
    policy: Policy | None
    requirements: tuple[Requirement, ...] | None = Field(max_length=64)
    resources: tuple[Resource, ...] = Field(max_length=128)
    candidates: tuple[Candidate, ...] = Field(max_length=16)

    def defined_ids(self):
        """Only new identities. Workflow, finding and assignment links are references."""
        yield self.request_id
        yield self.snapshot_id
        yield self.scenario_id
        for req in self.requirements or ():
            yield req.requirement_id
        for asset in self.resources:
            yield asset.resource_id
        for candidate in self.candidates:
            yield candidate.candidate_id
            for plan in candidate.plans:
                yield plan.plan_id
                for claim in plan.claims:
                    yield claim.claim_id

    def check_generated(self, analysis, run_id, traces=()):
        generated = [run_id, *(trace.trace_id for trace in traces)]
        unique(generated)
        reserved = set(record_ids(analysis.model_dump())).union(self.defined_ids())
        if reserved.intersection(generated):
            raise ValueError("Generated negotiation identity already in use.")

    @model_validator(mode="after")
    def check_catalog(self):
        unique([self.workflow_id, *self.evidence_refs, *self.defined_ids()])
        demands = {r.requirement_id: r for r in self.requirements or ()}
        assets = {r.resource_id: r for r in self.resources}
        for item in (*demands.values(), *assets.values()):
            if item.start < self.observed_at:
                raise ValueError("Window predates snapshot.")
        for resource in self.resources:
            if (resource.snapshot_id != self.snapshot_id or resource.scenario_id != self.scenario_id
                    or set(resource.eligible_for or ()) - demands.keys()):
                raise ValueError("Unexpected eligibility or snapshot.")
        for candidate in self.candidates:
            if candidate.snapshot_id != self.snapshot_id or candidate.scenario_id != self.scenario_id:
                raise ValueError("Incompatible candidate scope.")
            covered = dict.fromkeys(demands, 0)
            for plan in candidate.plans:
                for claim in plan.claims:
                    req, asset = demands.get(claim.requirement_id), assets.get(claim.resource_id)
                    if not req or not asset or (asset.kind, asset.category, asset.unit) != (
                        req.kind, req.category, req.unit
                    ) or claim.unit != req.unit:
                        raise ValueError("Unknown assignment or incompatible resource.")
                    if req.kind != "inventory" and claim.quantity != 1:
                        raise ValueError("Invalid exclusive quantity.")
                    covered[req.requirement_id] += claim.quantity
                    if covered[req.requirement_id] > req.quantity:
                        raise ValueError("Excess requirement coverage.")
            full = all(covered[k] == r.quantity for k, r in demands.items())
            if full != (candidate.fulfillment == "full"):
                raise ValueError("Contradictory coverage.")
        return self

    def bind(self, analysis: OrchestratorResult, at: datetime):
        findings = {f.finding_id: f.agent_name for f in analysis.findings}
        if (analysis.workflow_id != self.workflow_id or fingerprint(analysis) != self.analysis_digest
                or tuple(sorted(findings)) != self.evidence_refs
                or self.scenario_id != "synthetic-" + self.workflow_id
                or not findings or any(name not in DOMAINS for name in findings.values())):
            raise ValueError("Incompatible workflow evidence.")
        for req in self.requirements or ():
            if (req.department != analysis.event.department_code
                    or req.kind not in DOMAINS.get(findings.get(req.finding_id), ())):
                raise ValueError("Requirement outside specialist scope.")
        original = analysis.model_dump()
        reserved = set(record_ids(original))
        if reserved.intersection(self.defined_ids()):
            raise ValueError("Coordination identifier collides with analysis evidence.")
        stock = {(item.sku, item.unit) for record in analysis.agent_results
                 if record.agent_name == AgentName.INVENTORY and record.snapshot
                 for item in record.snapshot.items}
        for item in (*self.resources, *(self.requirements or ())):
            if item.kind == "inventory" and (item.category, item.unit) not in stock:
                raise ValueError("SKU or unit absent from inventory evidence.")
        times = tuple(evidence_times(original))
        if not times or max(times) > self.observed_at or self.observed_at > at:
            raise ValueError("Invalid evidence chronology.")
        if at - min(times) > MAX_AGE or any(r.start < at for r in self.requirements or ()):
            raise StaleResourceDataError("Refresh negotiation evidence.")


class Advisory(Checked):
    synthetic_only: Literal[True]
    hypothetical: Literal[True]
    executable: Literal[False]
    execution_performed: Literal[False]
    optimization_performed: Literal[False]
    resource_change_requires_approval: Literal[True]
    backend_revalidation_required: Literal[True]
    approval_status: Literal["not_requested"]


def safety():
    return dict(synthetic_only=True, hypothetical=True, executable=False, execution_performed=False,
                optimization_performed=False, resource_change_requires_approval=True,
                backend_revalidation_required=True, approval_status="not_requested")
