"""Internal inventory workflow outputs, checked against primary evidence on every load."""

from types import MappingProxyType
from typing import Literal, TypedDict

from pydantic import model_validator

from agents.core.enums import AgentName, DataSource, EventType, FindingSeverity, FindingStatus
from agents.core.inventory_assessment import (
    InventoryAssessment, InventorySummary, assess_current_stock, assess_projected_demand, summarize,
)
from agents.core.inventory_forecast_models import InventoryForecast, validate_forecasts
from agents.core.inventory_models import (
    InventoryContext, InventoryModel, InventorySnapshot, Reference, Timestamp,
)
from agents.core.models import AgentFinding, AgentTrace, HospitalEvent, WorkflowError, utc_now
from agents.tools.reasoning_policy import SYNTHETIC_DEPARTMENTS


Outcome = Literal["no_shortage", "review_required", "insufficient_data", "failed"]
Recommendation = Literal[
    "continue_monitoring", "review_replenishment", "review_and_retrieve_evidence",
    "retrieve_missing_evidence", "retry_analysis",
]
MESSAGES = MappingProxyType({
    "provider_unavailable": "Inventory data is unavailable.",
    "invalid_resource_data": "Inventory evidence failed validation.",
    "stale_resource_data": "Refresh inventory evidence.",
    "empty_inventory": "No SKUs were returned in the inventory snapshot.",
    "forecast_unavailable": "Inventory forecasts are unavailable.",
    "invalid_forecast": "Inventory forecasts failed validation.",
    "missing_forecast": "Forecast coverage is incomplete.",
    "llm_failure": "Optional inventory reasoning is unavailable.",
    "inconsistent_response": "Optional reasoning failed evidence checks.",
})
STEPS = (
    "initialize_workflow", "retrieve_inventory", "assess_current_stock", "retrieve_forecasts",
    "assess_projected_demand", "generate_reasoning", "generate_finding", "finalize_result",
)
CONSTRAINTS = (
    "Hospital-wide observed SKUs only. The department is the requester.",
    "Expiry is unknown. Recorded stock does not establish suitability.",
    "No inbound supply assumed. Deficits are not purchase quantities.",
)


class InventoryAgentInput(InventoryModel):
    event: HospitalEvent
    context: InventoryContext

    @model_validator(mode="after")
    def check_event(self):
        if self.event.created_at > utc_now():
            raise ValueError("Inventory event cannot be future-dated.")
        if self.event.event_type != EventType.INVENTORY_ALERT:
            raise ValueError("Expected an inventory alert.")
        self.event.department_code = self.event.department_code.upper()
        return self


class InventoryReasoning(InventoryModel):
    outcome: Outcome
    recommendation: Recommendation
    summary: InventorySummary
    evidence_refs: tuple[Reference, ...]


def reason(
    snapshot: InventorySnapshot | None, forecasts: tuple[InventoryForecast, ...],
    rows: tuple[InventoryAssessment, ...], errors: list[WorkflowError],
) -> InventoryReasoning:
    summary = summarize(snapshot, rows)
    refs = () if snapshot is None else (snapshot.snapshot_id, *(f.forecast_id for f in forecasts))
    if snapshot is None and errors and errors[0].error_code != "stale_resource_data":
        outcome, recommendation = "failed", "retry_analysis"
    elif not summary.complete:
        alert = summary.current_alert_sku_count or any(row.projected_shortage for row in rows)
        outcome = "insufficient_data"
        recommendation = "review_and_retrieve_evidence" if alert else "retrieve_missing_evidence"
    elif summary.affected_sku_count:
        outcome, recommendation = "review_required", "review_replenishment"
    else:
        outcome, recommendation = "no_shortage", "continue_monitoring"
    return InventoryReasoning(
        outcome=outcome, recommendation=recommendation, summary=summary, evidence_refs=refs,
    )


def finding_fields(reasoning: InventoryReasoning, event: HospitalEvent) -> dict:
    status = {
        "failed": FindingStatus.FAILED,
        "insufficient_data": FindingStatus.INSUFFICIENT_DATA,
    }.get(reasoning.outcome, FindingStatus.SUCCESS)
    counts = reasoning.summary
    current = counts.current_alert_sku_count
    projected = counts.projected_shortage_sku_count
    return dict(
        agent_name=AgentName.INVENTORY, department_code=event.department_code, status=status,
        severity=(FindingSeverity.INFO if reasoning.outcome == "no_shortage"
                  else FindingSeverity.WARNING),
        summary=(
            f"Hospital-wide stock review. Current alert SKUs {current if current is not None else 'unknown'}. "
            f"Projected shortage SKUs {projected if projected is not None else 'unknown'}. "
            f"Recommendation {reasoning.recommendation}. Expiry unavailable."
        ),
        evidence_refs=list(reasoning.evidence_refs), constraints=list(CONSTRAINTS),
    )


def reasoning_eligible(
    event: HospitalEvent, snapshot: InventorySnapshot | None, forecasts: tuple[InventoryForecast, ...],
) -> bool:
    return (
        event.department_code in SYNTHETIC_DEPARTMENTS and snapshot is not None
        and snapshot.data_source == DataSource.SYNTHETIC_MOCK
        and bool(snapshot.items) and len(forecasts) == len(snapshot.items)
        and all(f.data_source == DataSource.SYNTHETIC_MOCK for f in forecasts)
    )


class InventoryAgentResult(InventoryAgentInput):
    run_id: Reference
    agent_name: Literal[AgentName.INVENTORY]
    snapshot: InventorySnapshot | None
    forecasts: tuple[InventoryForecast, ...]
    assessments: tuple[InventoryAssessment, ...]
    assessed_at: Timestamp
    summary: InventorySummary
    outcome: Outcome
    reasoning: InventoryReasoning
    reasoning_source: Literal["deterministic_fallback", "groq"]
    finding: AgentFinding
    errors: list[WorkflowError]
    traces: list[AgentTrace]
    synthetic_only: Literal[True]
    executable: Literal[False]
    execution_performed: Literal[False]
    optimization_performed: Literal[False]
    resource_change_requires_approval: Literal[True]
    backend_revalidation_required: Literal[True]

    @model_validator(mode="before")
    @classmethod
    def require_metadata(cls, raw):
        data = dict(raw) if isinstance(raw, cls) else raw
        if isinstance(data, dict):
            for key, model in (("event", HospitalEvent), ("finding", AgentFinding),
                               ("errors", WorkflowError), ("traces", AgentTrace)):
                values = data.get(key)
                if key in ("event", "finding"):
                    values = [values]
                if not isinstance(values, (list, tuple)) or any(
                    not isinstance(value, (dict, model))
                    or not model.model_fields.keys() <= dict(value).keys() for value in values
                ):
                    raise ValueError("Missing inventory record metadata.")
        return raw

    def _validate_errors(self):
        codes = [e.error_code for e in self.errors]
        if any(
            e.agent_name != self.agent_name or e.message != MESSAGES.get(e.error_code)
            or e.retryable for e in self.errors
        ):
            raise ValueError("Invalid inventory error.")
        if self.snapshot is None:
            valid = codes in (["provider_unavailable"], ["invalid_resource_data"], ["stale_resource_data"])
        elif not self.snapshot.items:
            valid = codes == ["empty_inventory"]
        elif not self.summary.complete:
            valid = codes == ["missing_forecast"] or (
                not self.forecasts and codes in (["forecast_unavailable"], ["invalid_forecast"])
            )
        else:
            valid = not codes or codes in (["llm_failure"], ["inconsistent_response"])
            if codes or self.reasoning_source == "groq":
                valid = valid and reasoning_eligible(self.event, self.snapshot, self.forecasts)
        if not valid or self.reasoning_source == "groq" and (codes or not self.summary.complete):
            raise ValueError("Inventory error or reasoning provenance mismatch.")

    @model_validator(mode="after")
    def check_evidence(self):
        rows = ()
        if self.snapshot is not None:
            if not self.snapshot.fresh_at(self.assessed_at):
                raise ValueError("Invalid inventory observation window.")
            validate_forecasts(self.snapshot, self.context, self.forecasts, self.assessed_at)
            rows = assess_projected_demand(assess_current_stock(self.snapshot), self.forecasts)
        elif self.forecasts:
            raise ValueError("Forecast without inventory.")
        canonical = reason(self.snapshot, self.forecasts, rows, self.errors)
        if (
            self.assessments != rows or self.reasoning != canonical
            or self.outcome != canonical.outcome or self.summary != canonical.summary
        ):
            raise ValueError("Inventory result contradicts evidence.")
        self._validate_errors()
        if any(getattr(self.finding, key) != value for key, value in
               finding_fields(canonical, self.event).items()):
            raise ValueError("Inventory finding mismatch.")
        expected = STEPS if rows else STEPS[:2] + STEPS[5:]
        if (
            tuple(t.activity for t in self.traces) != expected
            or any(t.agent_name != self.agent_name or t.message != t.activity.replace("_", " ")
                   for t in self.traces)
            or len({t.trace_id for t in self.traces}) != len(expected)
            or any(a.created_at > b.created_at for a, b in zip(self.traces, self.traces[1:]))
            or not (
                self.event.created_at <= self.traces[0].created_at <= self.assessed_at
                <= self.finding.created_at <= self.traces[-1].created_at <= utc_now()
            )
            or (self.snapshot is not None and self.snapshot.captured_at > self.traces[1].created_at)
            or any(f.generated_at > self.traces[3].created_at for f in self.forecasts)
            or any(not self.traces[0].created_at <= e.created_at <= self.finding.created_at
                   for e in self.errors)
        ):
            raise ValueError("Invalid inventory trace or timestamp.")
        return self


class InventoryAgentState(TypedDict, total=False):
    agent_input: InventoryAgentInput
    run_id: str
    snapshot: InventorySnapshot | None
    forecasts: tuple[InventoryForecast, ...]
    assessments: tuple[InventoryAssessment, ...]
    assessed_at: Timestamp
    reasoning: InventoryReasoning
    reasoning_source: str
    finding: AgentFinding
    errors: list[WorkflowError]
    traces: list[AgentTrace]
    result: InventoryAgentResult
