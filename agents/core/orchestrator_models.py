"""Internal Member 1 analysis models. These are not REST contracts."""

from collections import Counter
from datetime import timedelta
from enum import StrEnum
from types import MappingProxyType
from typing import Annotated, Literal

from pydantic import ConfigDict, Field, field_validator, model_validator

from agents.core.bed_agent_models import BedAgentResult
from agents.core.emergency_agent_models import EmergencyAgentResult
from agents.core.emergency_models import EmergencyContext
from agents.core.enums import AgentName, ApprovalStatus, EventType, StaffShift, WorkflowStatus
from agents.core.equipment_agent_models import EquipmentAgentInput, EquipmentContext
from agents.core.equipment_result import EquipmentAgentResult, eligible as equipment_eligible
from agents.core.inventory_agent_models import InventoryAgentResult, reasoning_eligible
from agents.core.inventory_assessment import InventorySummary
from agents.core.inventory_models import InventoryContext
from agents.core.models import (
    AgentFinding, AgentTrace, BedCapacitySnapshot, HospitalEvent, InternalModel, WorkflowError,
)
from agents.core.patient_flow_agent_models import PatientFlowAgentResult, eligible as flow_eligible
from agents.core.patient_flow_models import PatientFlowContext
from agents.core.staff_agent_models import StaffAgentResult
from agents.core.validation import detached


# Provisional scheduling policy. Empty routes explicitly identify unsupported events.
ROUTES = MappingProxyType({
    EventType.RESOURCE_CHECK: (AgentName.BED, AgentName.STAFF),
    EventType.BED_SHORTAGE: (AgentName.BED,),
    EventType.STAFF_SHORTAGE: (AgentName.STAFF,),
    EventType.EMERGENCY_SURGE: (AgentName.EMERGENCY,),
    EventType.INVENTORY_ALERT: (AgentName.INVENTORY,),
    EventType.EQUIPMENT_ALERT: (AgentName.EQUIPMENT,),
    EventType.PATIENT_FLOW_ALERT: (AgentName.PATIENT_FLOW,),
})


class AnalysisDisposition(StrEnum):
    NO_ACTION_NEEDED = "no_action_needed"
    FURTHER_PLANNING_REQUIRED = "further_planning_required"
    OPTIMIZATION_INFEASIBLE = "optimization_infeasible"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    ANALYSIS_FAILED = "analysis_failed"
    UNSUPPORTED_EVENT = "unsupported_event"


STATUS_BY_DISPOSITION = MappingProxyType({
    AnalysisDisposition.NO_ACTION_NEEDED: WorkflowStatus.NO_ACTION_REQUIRED,
    AnalysisDisposition.FURTHER_PLANNING_REQUIRED: WorkflowStatus.ANALYZING,
    AnalysisDisposition.OPTIMIZATION_INFEASIBLE: WorkflowStatus.ANALYZING,
    AnalysisDisposition.INSUFFICIENT_EVIDENCE: WorkflowStatus.ANALYZING,
    AnalysisDisposition.ANALYSIS_FAILED: WorkflowStatus.FAILED,
    AnalysisDisposition.UNSUPPORTED_EVENT: WorkflowStatus.INITIALIZED,
})


class OrchestratorRequest(InternalModel):
    """One event. Only emergency workflows accept emergency_context."""

    model_config = ConfigDict(frozen=True, hide_input_in_errors=True, revalidate_instances="always")
    event: HospitalEvent
    shift: StaffShift | None = None
    emergency_context: EmergencyContext | None = None
    inventory_context: InventoryContext | None = None
    equipment_context: EquipmentContext | None = None
    patient_flow_context: PatientFlowContext | None = None

    @model_validator(mode="before")
    @classmethod
    def detach_inputs(cls, data):
        return detached(data)

    @field_validator("event")
    @classmethod
    def normalize_department(cls, event: HospitalEvent) -> HospitalEvent:
        event.department_code = event.department_code.strip().upper()
        return event

    @model_validator(mode="after")
    def validate_route(self):
        route = ROUTES[self.event.event_type]
        if self.patient_flow_context is not None and AgentName.PATIENT_FLOW not in route:
            raise ValueError("Patient flow context only applies to patient flow alerts.")
        if AgentName.EQUIPMENT in route:
            EquipmentAgentInput(event=self.event, context=self.equipment_context)
        elif self.equipment_context is not None:
            raise ValueError("Equipment context only applies to equipment alerts.")
        if (AgentName.INVENTORY in route) != (self.inventory_context is not None):
            raise ValueError("Inventory context is required only for inventory alerts.")
        if (AgentName.STAFF in route or AgentName.EMERGENCY in route) and self.shift is None:
            raise ValueError("An explicit staff shift is required.")
        if (AgentName.EMERGENCY in route) != (self.emergency_context is not None):
            raise ValueError("Emergency context is required only for an emergency surge.")
        return self


Count = Annotated[int, Field(strict=True, ge=0)]


class Shortages(InternalModel):
    """Null means no usable count was reported for this dimension."""

    beds: Count | None = None
    staff: Count | None = None
    equipment: Count | None = None


AgentResult = Annotated[
    BedAgentResult | StaffAgentResult | EmergencyAgentResult
    | InventoryAgentResult | EquipmentAgentResult | PatientFlowAgentResult,
    Field(discriminator="agent_name"),
]


def _same_records(actual, expected) -> bool:
    """Compare reducer contents including multiplicity, independent of branch order."""
    return Counter(item.model_dump_json() for item in actual) == Counter(
        item.model_dump_json() for item in expected
    )


def _require_run_metadata(item: dict) -> None:
    """Prevent default factories from replacing omitted IDs and safety flags."""
    required = {
        "run_id", "agent_name", "execution_performed", "executable",
        "resource_change_requires_approval", "backend_revalidation_required",
    }
    if not isinstance(item, dict) or not required.issubset(item):
        raise ValueError("Missing result identity or safety fields.")
    if item["agent_name"] != AgentName.BED and "synthetic_only" not in item:
        raise ValueError("Missing synthetic-only flag.")
    if item["agent_name"] == AgentName.EMERGENCY:
        if "optimization_performed" not in item:
            raise ValueError("Missing emergency optimization flag.")
        evidence = item.get("evidence")
        if isinstance(evidence, dict):
            for key in ("bed_result", "staff_result"):
                if evidence.get(key) is not None:
                    _require_run_metadata(evidence[key])


def _check_reasoning_source(result: AgentResult) -> None:
    """Apply existing source policies to live and deserialized results alike."""
    if result.reasoning_source != "groq":
        return
    # Import only when needed so the request model does not initialize agent
    # modules. These checks operate on validated evidence and never call an LLM.
    if isinstance(result, EmergencyAgentResult):
        from agents.emergency_agent import EmergencyAgent

        eligible = (
            result.assessment is not None and result.evidence is not None
            and EmergencyAgent.is_reasoning_eligible(result.evidence, result.assessment)
        )
    elif isinstance(result, PatientFlowAgentResult):
        eligible = flow_eligible(result.event, result.observation, result.estimate, result.assessment)
    elif isinstance(result, EquipmentAgentResult):
        eligible = equipment_eligible(result, result.observation, result.reasoning)
    elif isinstance(result, InventoryAgentResult):
        eligible = reasoning_eligible(result.event, result.snapshot, result.forecasts)
    elif isinstance(result, BedAgentResult):
        from agents.bed_agent import BedAgent

        eligible = BedAgent.is_reasoning_eligible(result.model_dump(mode="json"))
    else:
        from agents.staff_agent import StaffAgent

        eligible = StaffAgent.is_reasoning_eligible(result.model_dump(mode="json"))
    if not eligible:
        raise ValueError("External reasoning provenance mismatch.")


def _usable_evidence(result: AgentResult) -> bool:
    """Check provenance, leaving live freshness and calculations to the agents."""
    if isinstance(result, EmergencyAgentResult):
        if result.assessment is None:
            return False
        return all(_usable_evidence(child) for child in (
            result.evidence.bed_result, result.evidence.staff_result
        ))
    if isinstance(result, InventoryAgentResult):
        # The inventory result already checked each SKU, unit, timestamp and source.
        return result.summary.complete
    if isinstance(result, PatientFlowAgentResult):
        return result.assessment.complete
    if isinstance(result, EquipmentAgentResult):
        # Explicit requirements replace forecasts for this specialist.
        return result.assessment is not None
    if result.snapshot is None or result.assessment is None:
        return False
    generated = result.assessment.forecast_generated_at
    # Both existing standalone adapters allow up to five seconds of clock skew.
    return (
        generated is not None
        and result.snapshot.captured_at <= generated
        and generated <= result.assessment.created_at + timedelta(seconds=5)
    )


class WorkflowRecords(OrchestratorRequest):
    """Typed view of the reducer output, validated before workflow evaluation."""

    workflow_id: str = Field(min_length=1)
    selected_agents: list[AgentName]
    completed_agents: list[AgentName]
    agent_results: list[AgentResult]
    findings: list[AgentFinding]
    bed_snapshots: list[BedCapacitySnapshot]
    errors: list[WorkflowError]
    traces: list[AgentTrace]
    proposals: list[dict] = Field(max_length=0)
    approval_status: Literal[ApprovalStatus.NOT_REQUESTED]
    iteration_count: int = Field(strict=True, ge=0, le=0)

    @field_validator("agent_results", mode="before")
    @classmethod
    def require_run_metadata(cls, results):
        if isinstance(results, list):
            for item in results:
                _require_run_metadata(item)
        return results

    @model_validator(mode="after")
    def validate_records(self):
        route = ROUTES[self.event.event_type]
        if tuple(self.selected_agents) != route or Counter(self.completed_agents) != Counter(route):
            raise ValueError("Workflow routing or completion mismatch.")
        if Counter(r.agent_name for r in self.agent_results) != Counter(route):
            raise ValueError("Expected exactly one result per selected agent.")

        snapshots = []
        run_ids = set()
        for result in self.agent_results:
            _check_reasoning_source(result)
            if isinstance(result, (StaffAgentResult, EmergencyAgentResult)):
                if result.shift != self.shift:
                    raise ValueError("Result shift mismatch.")
            if isinstance(result, InventoryAgentResult) and result.context != self.inventory_context:
                raise ValueError("Inventory context mismatch.")
            if isinstance(result, EquipmentAgentResult) and result.context != self.equipment_context:
                raise ValueError("Equipment context mismatch.")
            if isinstance(result, PatientFlowAgentResult) and result.context != self.patient_flow_context:
                raise ValueError("Patient flow context mismatch.")
            runs = [result]
            if isinstance(result, EmergencyAgentResult):
                if result.agent_input.context != self.emergency_context:
                    raise ValueError("Emergency context mismatch.")
                if result.evidence is not None:
                    runs.extend(child for child in (
                        result.evidence.bed_result, result.evidence.staff_result
                    ) if child is not None)

            for run in runs:
                if run is not result and run.reasoning_source != "deterministic_fallback":
                    raise ValueError("Emergency child reasoning must remain local.")
                if run.run_id in run_ids:
                    raise ValueError("Duplicate agent run identifier.")
                run_ids.add(run.run_id)
                if run.event != self.event:
                    raise ValueError("Result event mismatch.")
                if any(error.agent_name not in (None, run.agent_name) for error in run.errors):
                    raise ValueError("Error agent mismatch.")
                if Counter(run.finding.evidence_refs) != Counter(run.reasoning.evidence_refs):
                    raise ValueError("Finding references mismatch.")
                if isinstance(run, BedAgentResult) and run.snapshot is not None:
                    snapshots.append(run.snapshot)

        if not _same_records(self.bed_snapshots, snapshots):
            raise ValueError("Bed snapshot mismatch.")
        if not _same_records(self.findings, [r.finding for r in self.agent_results]):
            raise ValueError("Workflow findings mismatch.")
        if not _same_records(self.traces, [t for r in self.agent_results for t in r.traces]):
            raise ValueError("Workflow traces mismatch.")
        if not _same_records(self.errors, [e for r in self.agent_results for e in r.errors]):
            raise ValueError("Workflow errors mismatch.")
        return self

    def classify(self) -> AnalysisDisposition:
        outcomes = {r.outcome for r in self.agent_results}
        if not outcomes:
            return AnalysisDisposition.UNSUPPORTED_EVENT
        # The Bed Agent reports a stale forecast as failed. It needs new
        # evidence, whereas a genuine failed branch takes precedence.
        if any(
            result.outcome == "failed"
            and {error.error_code for error in result.errors} != {"stale_resource_data"}
            for result in self.agent_results
        ):
            return AnalysisDisposition.ANALYSIS_FAILED
        if outcomes.intersection({"failed", "insufficient_data"}) or any(
            not _usable_evidence(result) for result in self.agent_results
        ):
            return AnalysisDisposition.INSUFFICIENT_EVIDENCE
        if "optimization_infeasible" in outcomes:
            return AnalysisDisposition.OPTIMIZATION_INFEASIBLE
        if outcomes == {"no_shortage"} or outcomes == {"no_bottleneck"}:
            return AnalysisDisposition.NO_ACTION_NEEDED
        return AnalysisDisposition.FURTHER_PLANNING_REQUIRED

    def shortages_by_resource(self) -> Shortages:
        counts = Shortages()
        for result in self.agent_results:
            if not _usable_evidence(result):
                continue
            reasoning = result.reasoning
            if isinstance(result, EmergencyAgentResult):
                return Shortages(
                    beds=reasoning.projected_bed_shortage,
                    staff=reasoning.projected_staff_shortage,
                    equipment=reasoning.projected_equipment_shortage,
                )
            if isinstance(result, BedAgentResult):
                counts.beds = reasoning.projected_shortage
            elif isinstance(result, StaffAgentResult):
                counts.staff = reasoning.projected_shortage
            elif isinstance(result, EquipmentAgentResult):
                counts.equipment = reasoning.projected_equipment_shortage
        return counts

    def inventory_counts(self) -> InventorySummary | None:
        return next((r.summary for r in self.agent_results if isinstance(r, InventoryAgentResult)), None)

    def reasoning_failed(self) -> bool:
        return any(error.error_code in {
            "llm_failure", "inconsistent_response", "invalid_reasoning_evidence",
        } for error in self.errors)


class OrchestratorResult(WorkflowRecords):
    """Internal analysis only. Child plans remain hypothetical and nested."""

    disposition: AnalysisDisposition
    status: WorkflowStatus
    shortages: Shortages
    inventory_summary: InventorySummary | None = None
    optional_reasoning_failed: bool = Field(strict=True)
    synthetic_only: Literal[True] = True
    executable: Literal[False] = False
    execution_performed: Literal[False] = False
    resource_change_requires_approval: Literal[True] = True
    backend_revalidation_required: Literal[True] = True

    @model_validator(mode="after")
    def validate_summary(self):
        if (
            self.disposition != self.classify()
            or self.status != STATUS_BY_DISPOSITION[self.disposition]
            or self.shortages != self.shortages_by_resource()
            or self.inventory_summary != self.inventory_counts()
            or self.optional_reasoning_failed != self.reasoning_failed()
        ):
            raise ValueError("Workflow summary contradicts the analysis.")
        return self
