"""One bounded, analysis-only HospitalState graph per request."""

from langgraph.graph import END, START, StateGraph

from agents.bed_agent import BedAgent
from agents.core.enums import AgentName, WorkflowStatus
from agents.core.exceptions import AgentError, ProviderUnavailableError, StaleResourceDataError
from agents.core.models import utc_now
from agents.core.patient_flow_agent_models import PatientFlowAgentResult
from agents.core.hospital_state import HospitalState, create_initial_state
from agents.core.orchestrator_models import (
    ROUTES,
    STATUS_BY_DISPOSITION,
    OrchestratorRequest,
    OrchestratorResult,
    WorkflowRecords,
)
from agents.emergency_agent import EmergencyAgent
from agents.integration.bed_node import build_bed_agent_node
from agents.integration.emergency_node import build_emergency_agent_node
from agents.integration.equipment_node import EquipmentRunner, build_equipment_agent_node
from agents.integration.inventory_node import InventoryRunner, build_inventory_agent_node
from agents.integration.patient_flow_node import PatientFlowRunner, build_patient_flow_agent_node
from agents.integration.staff_node import build_staff_agent_node
from agents.staff_agent import StaffAgent


RECURSION_LIMIT = 8


def _require_live_flow(records: WorkflowRecords) -> None:
    """Archived results validate at completion. Live decisions require fresh evidence now."""
    for record in records.agent_results:
        if isinstance(record, PatientFlowAgentResult) and record.observation:
            record.observation.require_fresh(utc_now())


def aggregate_results(
    request: OrchestratorRequest, state: HospitalState
) -> WorkflowRecords:
    """Check the joined state against the original, independent request."""
    data = dict(state)
    if data.pop("status", None) not in (
        WorkflowStatus.INITIALIZED, WorkflowStatus.ANALYZING,
        WorkflowStatus.NO_ACTION_REQUIRED, WorkflowStatus.FAILED,
    ):
        raise ValueError("Invalid workflow phase for analysis.")
    records = WorkflowRecords.model_validate({
        **data,
        "shift": request.shift,
        "emergency_context": request.emergency_context,
        "inventory_context": request.inventory_context,
        "equipment_context": request.equipment_context,
        "patient_flow_context": request.patient_flow_context,
    })
    if records.event != request.event:
        raise ValueError("Workflow event differs from the original request.")
    return records


class HospitalOrchestrator:
    """Coordinate existing agent nodes without owning any resource calculations."""

    def __init__(
        self, *, bed_agent: BedAgent, staff_agent: StaffAgent, emergency_agent: EmergencyAgent,
        inventory_agent: InventoryRunner | None = None,
        equipment_agent: EquipmentRunner | None = None,
        patient_flow_agent: PatientFlowRunner | None = None,
    ):
        self._bed = bed_agent
        self._staff = staff_agent
        self._emergency = emergency_agent
        self._inventory = inventory_agent
        self._equipment = equipment_agent
        self._patient_flow = patient_flow_agent
        from agents.approval import ApprovalWorkflow

        self._reviews = ApprovalWorkflow()

    def _node(self, name: AgentName, request: OrchestratorRequest):
        if name == AgentName.BED:
            return build_bed_agent_node(self._bed)
        if name == AgentName.STAFF:
            return build_staff_agent_node(self._staff, request.shift)
        if name == AgentName.PATIENT_FLOW:
            if self._patient_flow is None:
                raise ProviderUnavailableError("Patient Flow Agent is not configured.")
            return build_patient_flow_agent_node(self._patient_flow, request.patient_flow_context)
        if name == AgentName.EQUIPMENT:
            if self._equipment is None:
                raise ProviderUnavailableError("Equipment Agent is not configured.")
            return build_equipment_agent_node(self._equipment, request.equipment_context)
        if name == AgentName.INVENTORY:
            if self._inventory is None:
                raise ProviderUnavailableError("Inventory Agent is not configured.")
            return build_inventory_agent_node(self._inventory, request.inventory_context)
        if name == AgentName.EMERGENCY:
            # Emergency collects both children and equipment within its own graph.
            return build_emergency_agent_node(
                self._emergency, request.shift, request.emergency_context
            )
        raise ValueError("No integration node for this agent.")

    def build_graph(self, request: OrchestratorRequest):
        """Bind only selected nodes. A list edge is an explicit all-branches join."""
        bound = OrchestratorRequest.model_validate(request)
        route = ROUTES[bound.event.event_type]
        names = [agent.value for agent in route]

        def select_agents(state: HospitalState) -> dict:
            if state["event"] != bound.event.model_dump(mode="json"):
                raise ValueError("Workflow event mismatch.")
            return {
                "selected_agents": list(names),
                "status": (
                    WorkflowStatus.ANALYZING.value if names else WorkflowStatus.INITIALIZED.value
                ),
            }

        def aggregate_and_evaluate(state: HospitalState) -> dict:
            records = aggregate_results(bound, state)
            _require_live_flow(records)
            return {"status": STATUS_BY_DISPOSITION[records.classify()].value}

        graph = StateGraph(HospitalState)
        graph.add_node("select_agents", select_agents)
        graph.add_node("aggregate_results", aggregate_and_evaluate)
        graph.add_edge(START, "select_agents")
        for agent in route:
            graph.add_node(agent.value, self._node(agent, bound))
            graph.add_edge("select_agents", agent.value)
        if names:
            graph.add_edge(names, "aggregate_results")
        else:
            graph.add_edge("select_agents", "aggregate_results")
        graph.add_edge("aggregate_results", END)
        return graph.compile()

    def run(self, request: OrchestratorRequest | dict) -> OrchestratorResult:
        """Return fresh records. Mid-run flow expiry requires a new observation."""
        validated = OrchestratorRequest.model_validate(request)
        initial = create_initial_state(validated.event)
        graph = self.build_graph(validated)
        try:
            final = graph.invoke(initial, config={"recursion_limit": RECURSION_LIMIT})
        except ProviderUnavailableError:
            # Normal outages are returned by agents as structured results.
            # An escaping exception has no validated result to aggregate.
            raise ProviderUnavailableError("A workflow provider is unavailable.") from None
        except StaleResourceDataError:
            if AgentName.PATIENT_FLOW in ROUTES[validated.event.event_type]:
                raise StaleResourceDataError("Refresh patient flow evidence.") from None
            raise AgentError("A selected agent could not return a result.") from None
        except AgentError:
            raise AgentError("A selected agent could not return a result.") from None

        if final["workflow_id"] != initial["workflow_id"]:
            raise ValueError("Workflow identifier mismatch.")
        records = aggregate_results(validated, final)
        result = OrchestratorResult(
            **dict(records),
            disposition=records.classify(),
            status=final["status"],
            shortages=records.shortages_by_resource(),
            inventory_summary=records.inventory_counts(),
            optional_reasoning_failed=records.reasoning_failed(),
        )
        _require_live_flow(result)
        return result

    @staticmethod
    def negotiate(analysis: OrchestratorResult, context, provider):
        """Explicit post-analysis coordination. Never changes the completed workflow."""
        from agents.negotiation import Negotiator

        return Negotiator(provider).run(analysis, context)

    def prepare_approval(self, negotiation_result):
        """Prepare one non-executable portfolio review without rerunning analysis."""
        return self._reviews.prepare(negotiation_result)

    def apply_approval_decision(self, pending_review, decision=None, *, provider=None):
        """Apply an explicit synthetic decision to this instance's current review."""
        return self._reviews.apply(pending_review, decision, provider=provider)

    def durable(self, store):
        """Bind explicit local persistence without changing ordinary graph invocations."""
        from agents.replanning import DurableWorkflow

        return DurableWorkflow(self, store)
