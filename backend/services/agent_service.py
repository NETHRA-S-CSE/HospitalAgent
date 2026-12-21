"""Agent orchestration service connecting Member 1 LangGraph agents to FastAPI & PostgreSQL."""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import tempfile
from typing import Any
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session

from agents.bed_agent import BedAgent, SUPPORTED_EVENTS as BED_SUPPORTED_EVENTS
from agents.core.enums import AgentName, EventType, StaffShift
from agents.core.emergency_models import EmergencyContext
from agents.core.hospital_state import create_initial_state
from agents.core.inventory_models import InventoryContext
from agents.core.models import HospitalEvent
from agents.core.orchestrator_models import OrchestratorRequest, OrchestratorResult
from agents.core.patient_flow_models import FlowPolicy, PatientFlowContext
from agents.core.staff_agent_models import SUPPORTED_STAFF_EVENTS
from agents.emergency_agent import EmergencyAgent
from agents.equipment_agent import EquipmentAgent
from agents.integration.bed_node import build_bed_agent_node
from agents.integration.staff_node import build_staff_agent_node
from agents.inventory_agent import InventoryAgent
from agents.orchestrator import HospitalOrchestrator
from agents.patient_flow_agent import PatientFlowAgent
from agents.rag.embeddings import Fixture
from agents.rag.service import PolicyService
from agents.staff_agent import StaffAgent
from agents.tools.bed_reasoning_provider import GroqBedReasoningProvider
from agents.tools.emergency_reasoning_provider import GroqEmergencyReasoningProvider
from agents.tools.equipment_reasoning_provider import GroqEquipmentReasoningProvider
from agents.tools.equipment_resource_adapter import EquipmentResourceAdapter
from agents.tools.forecasting_adapter import ForecastingAdapter
from agents.tools.inventory_forecasting_adapter import InventoryForecastingAdapter
from agents.tools.inventory_reasoning_provider import GroqInventoryReasoningProvider
from agents.tools.inventory_resource_adapter import InventoryResourceAdapter
from agents.tools.optimization_adapter import OptimizationAdapter
from agents.tools.patient_flow_reasoning_provider import GroqPatientFlowReasoningProvider
from agents.tools.patient_flow_resource_adapter import PatientFlowResourceAdapter
from agents.tools.resource_adapter import ResourceAdapter
from agents.tools.staff_forecasting_adapter import StaffForecastingAdapter
from agents.tools.staff_optimization_adapter import StaffOptimizationAdapter
from agents.tools.staff_reasoning_provider import GroqStaffReasoningProvider
from agents.tools.staff_resource_adapter import StaffResourceAdapter
from backend.auth.dependencies import AuthenticatedUser
from backend.database.integration_models import AgentRunRecord
from backend.database.models import ApprovalAction, AuditLog, Department
from backend.schemas.agents import (
    AgentActivityResponse,
    AgentAnalyzeRequest,
    AgentAnalyzeResponse,
    AgentCapabilityStatus,
    AgentRunItem,
)
from backend.services.agent_providers import (
    IntelligenceBedForecastProvider,
    IntelligenceBedOptimizationProvider,
    IntelligenceInventoryForecastProvider,
    IntelligenceStaffForecastProvider,
    IntelligenceStaffOptimizationProvider,
    PostgresEquipmentResourceProvider,
    PostgresInventoryResourceProvider,
    PostgresPatientFlowProvider,
    PostgresResourceProvider,
    PostgresStaffResourceProvider,
)
from intelligence.forecasting.bed_forecast import InvalidDepartmentError
from intelligence.optimization.schemas import OptimizationResult as M2OptimizationResult


AGENT_CAPABILITY_REGISTRY: tuple[AgentCapabilityStatus, ...] = (
    AgentCapabilityStatus(
        agent_key="orchestrator",
        display_name="Central Orchestrator",
        module_path="agents/orchestrator.py",
        status="implemented",
        notes="Implemented Member 1 LangGraph HospitalOrchestrator routing all 7 operational event types.",
    ),
    AgentCapabilityStatus(
        agent_key="bed_agent",
        display_name="Bed Agent",
        module_path="agents/bed_agent.py",
        status="implemented",
        notes="Implemented Member 1 LangGraph agent wired to PostgreSQL, Member 2 XGBoost & OR-Tools, and optional Groq reasoning.",
    ),
    AgentCapabilityStatus(
        agent_key="staff_agent",
        display_name="Staff Agent",
        module_path="agents/staff_agent.py",
        status="implemented",
        notes="Implemented Member 1 LangGraph agent wired to PostgreSQL, Member 2 XGBoost & OR-Tools, and optional Groq reasoning.",
    ),
    AgentCapabilityStatus(
        agent_key="emergency_agent",
        display_name="Emergency Agent",
        module_path="agents/emergency_agent.py",
        status="implemented",
        notes="Implemented Member 1 multi-resource emergency surge coordinator (beds, staff, equipment) wired to PostgreSQL.",
    ),
    AgentCapabilityStatus(
        agent_key="inventory_agent",
        display_name="Inventory Agent",
        module_path="agents/inventory_agent.py",
        status="implemented",
        notes="Implemented Member 1 hospital-wide SKU stock & consumption monitor wired to PostgreSQL & Member 2 forecasts.",
    ),
    AgentCapabilityStatus(
        agent_key="equipment_agent",
        display_name="Equipment Agent",
        module_path="agents/equipment_agent.py",
        status="implemented",
        notes="Implemented Member 1 medical device capacity assessment wired to PostgreSQL equipment records.",
    ),
    AgentCapabilityStatus(
        agent_key="patient_flow_agent",
        display_name="Patient Flow Agent",
        module_path="agents/patient_flow_agent.py",
        status="implemented",
        notes="Implemented Member 1 departmental bottleneck reviewer wired to PostgreSQL bed & occupancy evidence.",
    ),
    AgentCapabilityStatus(
        agent_key="policy_rag",
        display_name="Policy RAG Store",
        module_path="agents/rag/service.py",
        status="implemented",
        notes="Implemented local ChromaDB policy RAG retrieving grounded citations across 9 synthetic hospital policy documents.",
    ),
    AgentCapabilityStatus(
        agent_key="emergency_capacity_assessor",
        display_name="Emergency Capacity Assessor",
        module_path="agents/tools/emergency_capacity_assessor.py",
        status="implemented_deterministic",
        notes="Deterministic capacity validator/assessor integrated inside EmergencyAgent.",
    ),
)


def is_groq_configured() -> bool:
    """Return True only when both GROQ_API_KEY (non-placeholder) and GROQ_MODEL are set."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    model = os.getenv("GROQ_MODEL", "").strip()
    return bool(api_key and api_key != "paste_your_actual_api_key_here" and model)


def _to_run_item(row: AgentRunRecord) -> AgentRunItem:
    ts = row.created_at
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    else:
        ts = ts.astimezone(timezone.utc)
    return AgentRunItem(
        id=row.id,
        run_id=row.run_id,
        agent_name=row.agent_name,
        department_code=row.department_code,
        event_type=row.event_type,
        outcome=row.outcome,
        snapshot_id=row.snapshot_id,
        traces=list(row.traces_payload or []),
        findings=list(row.findings_payload or []),
        approval_action_id=row.approval_action_id,
        requested_by=row.requested_by,
        is_synthetic=bool(row.is_synthetic),
        created_at=ts,
    )


def list_agent_activity(db: Session, *, limit: int = 25) -> AgentActivityResponse:
    """Return explicit Member 1 module capabilities plus recent persisted agent_runs."""
    rows = list(
        db.scalars(
            select(AgentRunRecord)
            .order_by(AgentRunRecord.created_at.desc(), AgentRunRecord.id.desc())
            .limit(limit)
        ).all()
    )
    return AgentActivityResponse(
        capabilities=list(AGENT_CAPABILITY_REGISTRY),
        recent_runs=[_to_run_item(row) for row in rows],
        groq_configured=is_groq_configured(),
        synthetic_only=True,
    )


def _stage_agent_approval(
    db: Session,
    *,
    action_type: str,
    agent_name: str,
    summary: str,
    reasoning: str,
    m2_result: M2OptimizationResult,
    requests_context: dict[str, Any],
    policy_source: str,
    approved_policy: dict[str, Any] | None,
    requester: AuthenticatedUser,
) -> ApprovalAction:
    plan_ref = f"PLAN-AGT-{m2_result.optimization_id.upper()}-{uuid4().hex[:6].upper()}"
    assignments_json = [item.model_dump(mode="json") for item in m2_result.proposed_assignments]
    unalloc_json = [item.model_dump(mode="json") for item in m2_result.unallocated_requests]
    approval = ApprovalAction(
        plan_reference=plan_ref,
        requested_by_agent=agent_name,
        action_type=action_type,
        summary=summary[:255],
        reasoning=reasoning,
        proposed_payload={
            "optimization_id": m2_result.optimization_id,
            "operation_type": m2_result.optimization_type,
            "snapshot_id": m2_result.snapshot_id,
            "snapshot_timestamp": m2_result.snapshot_timestamp.isoformat(),
            "policy_source": policy_source,
            "policy_version": m2_result.policy_version,
            "solver_status": m2_result.solver_status,
            "fulfillment_status": m2_result.fulfillment_status,
            "assignments": assignments_json,
            "unallocated_requests": unalloc_json,
            "requests_context": requests_context,
            "policy_context": {
                "policy_source": policy_source,
                "approved_policy": approved_policy,
            },
            "requested_by_user_id": requester.user_id,
            "requested_by_user": requester.actor_label,
            "executable": False,
            "requires_human_approval": True,
            "backend_revalidation_required": True,
        },
        status="pending",
    )
    db.add(approval)
    db.flush()
    return approval


_DEFAULT_CHROMA_DIR = Path(tempfile.gettempdir()) / "hospital_agent_policy_rag_chroma"
_DEFAULT_FLOW_POLICY = FlowPolicy(
    version="synthetic-flow-v1",
    queue_limit=10,
    admission_limit=8,
    wait_limit_minutes=60,
    capacity_review_at_or_below=3,
    synthetic_only=True,
)
_SCOPE_DEFAULT_EVENT = {
    "emergency_agent": EventType.EMERGENCY_SURGE,
    "inventory_agent": EventType.INVENTORY_ALERT,
    "equipment_agent": EventType.EQUIPMENT_ALERT,
    "patient_flow_agent": EventType.PATIENT_FLOW_ALERT,
}


def _build_policy_rag_explanation(
    orch_result: OrchestratorResult,
    *,
    rag_index_dir: Path | None = None,
    use_fixture_encoder: bool = False,
) -> dict[str, Any]:
    """Retrieve grounded synthetic policy citations from ChromaDB without mutating workflow."""
    index_root = rag_index_dir or _DEFAULT_CHROMA_DIR
    index_root.mkdir(parents=True, exist_ok=True)
    encoder_mode = "fixture_offline" if use_fixture_encoder else "minilm_local"
    with PolicyService(
        index_root,
        encoder=Fixture() if use_fixture_encoder else None,
    ) as svc:
        try:
            svc.build()
        except Exception:
            if not use_fixture_encoder:
                with PolicyService(index_root / "fixture_fallback", encoder=Fixture()) as fb_svc:
                    fb_svc.build()
                    exp = fb_svc.explain(orch_result)
                    data = exp.model_dump(mode="json")
                    data["encoder_mode"] = "fixture_offline_fallback"
                    return data
            raise
        explanation = svc.explain(orch_result)
        data = explanation.model_dump(mode="json")
        data["encoder_mode"] = encoder_mode
        return data


def _persist_bed_and_staff_approvals(
    db: Session,
    *,
    department_code: str,
    bed_opt_provider: IntelligenceBedOptimizationProvider,
    staff_opt_provider: IntelligenceStaffOptimizationProvider,
    agent_results: list[dict[str, Any]],
    approved_policy: dict[str, Any] | None,
    requester: AuthenticatedUser,
) -> tuple[dict[str, int], list[int]]:
    """Stage non-executable ApprovalAction rows whenever BedAgent or StaffAgent optimized."""
    approval_id_by_agent: dict[str, int] = {}
    staged_ids: list[int] = []

    if (
        bed_opt_provider.last_m2_result is not None
        and bed_opt_provider.last_m2_result.proposed_assignments
    ):
        bed_res = next((r for r in agent_results if r.get("agent_name") == AgentName.BED.value), None)
        run_id = bed_res.get("run_id", "orch-bed") if bed_res else "orch-bed"
        outcome = bed_res.get("outcome", "synthetic_plan_review") if bed_res else "synthetic_plan_review"
        r_src = bed_res.get("reasoning_source", "deterministic_fallback") if bed_res else "deterministic_fallback"
        dept = bed_res["event"]["department_code"] if bed_res else department_code
        approval = _stage_agent_approval(
            db,
            action_type="bed_allocation_batch_proposal",
            agent_name=AgentName.BED.value,
            summary=(
                f"[BED AGENT] {len(bed_opt_provider.last_m2_result.proposed_assignments)} "
                f"proposed bed assignment(s) for {dept}"
            ),
            reasoning=f"BedAgent run {run_id} ({outcome}, reasoning_source={r_src}).",
            m2_result=bed_opt_provider.last_m2_result,
            requests_context={
                "bed_requests": [req.model_dump(mode="json") for req in bed_opt_provider.last_requests]
            },
            policy_source=bed_opt_provider.last_policy_source,
            approved_policy=approved_policy,
            requester=requester,
        )
        approval_id_by_agent[AgentName.BED.value] = approval.id
        staged_ids.append(approval.id)

    if (
        staff_opt_provider.last_m2_result is not None
        and staff_opt_provider.last_m2_result.proposed_assignments
    ):
        staff_res = next((r for r in agent_results if r.get("agent_name") == AgentName.STAFF.value), None)
        run_id = staff_res.get("run_id", "orch-staff") if staff_res else "orch-staff"
        outcome = staff_res.get("outcome", "synthetic_plan_review") if staff_res else "synthetic_plan_review"
        r_src = staff_res.get("reasoning_source", "deterministic_fallback") if staff_res else "deterministic_fallback"
        dept = staff_res["event"]["department_code"] if staff_res else department_code
        approval = _stage_agent_approval(
            db,
            action_type="staff_allocation_proposal",
            agent_name=AgentName.STAFF.value,
            summary=(
                f"[STAFF AGENT] {len(staff_opt_provider.last_m2_result.proposed_assignments)} "
                f"proposed staff shift assignment(s) for {dept}"
            ),
            reasoning=f"StaffAgent run {run_id} ({outcome}, reasoning_source={r_src}).",
            m2_result=staff_opt_provider.last_m2_result,
            requests_context={
                "staff_shifts": [shift.model_dump(mode="json") for shift in staff_opt_provider.last_shifts]
            },
            policy_source=staff_opt_provider.last_policy_source,
            approved_policy=approved_policy,
            requester=requester,
        )
        approval_id_by_agent[AgentName.STAFF.value] = approval.id
        staged_ids.append(approval.id)

    return approval_id_by_agent, staged_ids


def execute_agent_analysis(
    db: Session,
    *,
    payload: AgentAnalyzeRequest,
    requester: AuthenticatedUser,
    bed_agent_override: BedAgent | None = None,
    staff_agent_override: StaffAgent | None = None,
    model_dir: Path | None = None,
    rag_index_dir: Path | None = None,
    use_fixture_rag_encoder: bool = False,
) -> AgentAnalyzeResponse:
    """Execute Member 1 LangGraph agents / HospitalOrchestrator on PostgreSQL + Member 2."""
    dept = db.scalar(select(Department).where(Department.code == payload.department_code))
    if dept is None:
        raise InvalidDepartmentError(f"Unknown or unseeded department_code '{payload.department_code}'.")

    event_enum = (
        _SCOPE_DEFAULT_EVENT[payload.agent_scope]
        if (payload.agent_scope in _SCOPE_DEFAULT_EVENT and payload.event_type == "resource_check")
        else EventType(payload.event_type)
    )
    event = HospitalEvent(
        event_type=event_enum,
        department_code=payload.department_code,
        description=payload.description,
        forecast_hours=payload.forecast_hours,
        created_at=datetime.now(timezone.utc),
    )

    groq_ready = is_groq_configured()
    bed_reasoning = GroqBedReasoningProvider() if (payload.use_groq_reasoning and groq_ready) else None
    staff_reasoning = (
        GroqStaffReasoningProvider() if (payload.use_groq_reasoning and groq_ready) else None
    )

    bed_opt_provider = IntelligenceBedOptimizationProvider(
        db,
        policy_source=payload.policy_source,
        approved_policy=payload.approved_policy,
    )
    staff_opt_provider = IntelligenceStaffOptimizationProvider(
        db,
        policy_source=payload.policy_source,
        approved_policy=payload.approved_policy,
    )

    bed_agent = bed_agent_override or BedAgent(
        resources=ResourceAdapter(PostgresResourceProvider(db)),
        forecasts=ForecastingAdapter(IntelligenceBedForecastProvider(db, model_dir=model_dir)),
        optimizer=OptimizationAdapter(bed_opt_provider),
        reasoning_provider=bed_reasoning,
    )
    staff_agent = staff_agent_override or StaffAgent(
        resources=StaffResourceAdapter(PostgresStaffResourceProvider(db)),
        forecasts=StaffForecastingAdapter(
            IntelligenceStaffForecastProvider(
                db,
                policy_source=payload.policy_source,
                model_dir=model_dir,
            )
        ),
        optimizer=StaffOptimizationAdapter(staff_opt_provider),
        reasoning_provider=staff_reasoning,
    )

    persisted_runs: list[AgentRunItem] = []
    staged_approval_ids: list[int] = []
    disposition: str | None = None
    policy_explanation: dict[str, Any] | None = None

    # Path A: Legacy/focused single or dual Bed+Staff node execution (preserves Stage 7/8 compatibility)
    if payload.agent_scope in {"bed_agent", "staff_agent", "both"}:
        run_bed = payload.agent_scope in {"bed_agent", "both"} and event_enum in BED_SUPPORTED_EVENTS
        run_staff = payload.agent_scope in {"staff_agent", "both"} and event_enum in SUPPORTED_STAFF_EVENTS
        if not run_bed and not run_staff:
            raise ValueError(
                f"event_type '{payload.event_type}' is not supported by agent_scope '{payload.agent_scope}'."
            )

        collected_results: list[dict[str, Any]] = []
        collected_updates: list[tuple[str, dict[str, Any]]] = []
        if run_bed:
            state = create_initial_state(event)
            state["selected_agents"] = [AgentName.BED.value]
            bed_update = build_bed_agent_node(bed_agent)(state)
            collected_results.append(bed_update["agent_results"][0])
            collected_updates.append((AgentName.BED.value, bed_update))
        if run_staff:
            state = create_initial_state(event)
            state["selected_agents"] = [AgentName.STAFF.value]
            staff_update = build_staff_agent_node(staff_agent, payload.shift)(state)
            collected_results.append(staff_update["agent_results"][0])
            collected_updates.append((AgentName.STAFF.value, staff_update))

        approval_by_agent, staged_approval_ids = _persist_bed_and_staff_approvals(
            db,
            department_code=payload.department_code,
            bed_opt_provider=bed_opt_provider,
            staff_opt_provider=staff_opt_provider,
            agent_results=collected_results,
            approved_policy=payload.approved_policy,
            requester=requester,
        )
        for agent_name, update_dict in collected_updates:
            agent_result = update_dict["agent_results"][0]
            run_row = AgentRunRecord(
                run_id=agent_result["run_id"],
                agent_name=agent_name,
                department_code=payload.department_code,
                event_type=event_enum.value,
                outcome=agent_result["outcome"],
                snapshot_id=(agent_result.get("snapshot") or {}).get("snapshot_id"),
                traces_payload=update_dict["traces"],
                findings_payload=update_dict["findings"],
                approval_action_id=approval_by_agent.get(agent_name),
                requested_by=requester.actor_label,
                is_synthetic=True,
            )
            db.add(run_row)
            db.flush()
            persisted_runs.append(_to_run_item(run_row))
    else:
        # Path B: Central LangGraph HospitalOrchestrator across all 6 specialized agents + Policy RAG
        if payload.agent_scope != "orchestrator":
            expected_event = _SCOPE_DEFAULT_EVENT[payload.agent_scope]
            if event_enum != expected_event:
                raise ValueError(
                    f"event_type '{event_enum.value}' does not match agent_scope '{payload.agent_scope}' (expected '{expected_event.value}')."
                )

        equip_adapter = EquipmentResourceAdapter(PostgresEquipmentResourceProvider(db))
        emergency_agent = EmergencyAgent(
            bed_agent=bed_agent,
            staff_agent=staff_agent,
            equipment_resources=equip_adapter,
            reasoning_provider=(
                GroqEmergencyReasoningProvider()
                if (payload.use_groq_reasoning and groq_ready)
                else None
            ),
        )
        inventory_agent = InventoryAgent(
            resources=InventoryResourceAdapter(PostgresInventoryResourceProvider(db)),
            forecasting=InventoryForecastingAdapter(
                IntelligenceInventoryForecastProvider(db, model_dir=model_dir)
            ),
            reasoning_provider=(
                GroqInventoryReasoningProvider()
                if (payload.use_groq_reasoning and groq_ready)
                else None
            ),
        )
        equipment_agent = EquipmentAgent(
            resources=equip_adapter,
            reasoning_provider=(
                GroqEquipmentReasoningProvider()
                if (payload.use_groq_reasoning and groq_ready)
                else None
            ),
        )
        patient_flow_agent = PatientFlowAgent(
            resources=PatientFlowResourceAdapter(PostgresPatientFlowProvider(db)),
            waiting=None,
            reasoning_provider=(
                GroqPatientFlowReasoningProvider()
                if (payload.use_groq_reasoning and groq_ready)
                else None
            ),
        )
        orchestrator = HospitalOrchestrator(
            bed_agent=bed_agent,
            staff_agent=staff_agent,
            emergency_agent=emergency_agent,
            inventory_agent=inventory_agent,
            equipment_agent=equipment_agent,
            patient_flow_agent=patient_flow_agent,
        )

        orch_request = OrchestratorRequest(
            event=event,
            shift=(
                StaffShift(payload.shift)
                if event_enum
                in (EventType.RESOURCE_CHECK, EventType.STAFF_SHORTAGE, EventType.EMERGENCY_SURGE)
                else None
            ),
            emergency_context=(
                EmergencyContext(
                    expected_arrivals=payload.expected_arrivals,
                    demand_scope="additional_to_forecast",
                )
                if event_enum == EventType.EMERGENCY_SURGE
                else None
            ),
            inventory_context=(
                InventoryContext(forecast_days=payload.inventory_forecast_days)
                if event_enum == EventType.INVENTORY_ALERT
                else None
            ),
            equipment_context=None,
            patient_flow_context=(
                PatientFlowContext(policy=_DEFAULT_FLOW_POLICY, window_hours=None)
                if event_enum == EventType.PATIENT_FLOW_ALERT
                else None
            ),
        )

        orch_result = orchestrator.run(orch_request)
        disposition = orch_result.disposition.value
        dumped_results = [r.model_dump(mode="json") for r in orch_result.agent_results]

        if payload.include_policy_rag:
            policy_explanation = _build_policy_rag_explanation(
                orch_result,
                rag_index_dir=rag_index_dir,
                use_fixture_encoder=use_fixture_rag_encoder,
            )

        approval_by_agent, staged_approval_ids = _persist_bed_and_staff_approvals(
            db,
            department_code=payload.department_code,
            bed_opt_provider=bed_opt_provider,
            staff_opt_provider=staff_opt_provider,
            agent_results=dumped_results,
            approved_policy=payload.approved_policy,
            requester=requester,
        )

        for record_dict in dumped_results:
            agent_name = str(record_dict["agent_name"])
            linked_approval = approval_by_agent.get(agent_name)
            if linked_approval is None and agent_name == AgentName.EMERGENCY.value and staged_approval_ids:
                linked_approval = staged_approval_ids[0]
            snapshot_obj = record_dict.get("snapshot") or {}
            finding_obj = record_dict.get("finding")
            run_row = AgentRunRecord(
                run_id=record_dict["run_id"],
                agent_name=agent_name,
                department_code=payload.department_code,
                event_type=event_enum.value,
                outcome=str(record_dict["outcome"]),
                snapshot_id=snapshot_obj.get("snapshot_id"),
                traces_payload=list(record_dict.get("traces") or []),
                findings_payload=[finding_obj] if finding_obj else [],
                approval_action_id=linked_approval,
                requested_by=requester.actor_label,
                is_synthetic=True,
            )
            db.add(run_row)
            db.flush()
            persisted_runs.append(_to_run_item(run_row))

    db.add(
        AuditLog(
            actor=requester.actor_label,
            action_type="agent_analysis_executed",
            entity_type="agent_runs",
            entity_id=event.event_id,
            details={
                "department_code": payload.department_code,
                "agent_scope": payload.agent_scope,
                "event_type": event_enum.value,
                "disposition": disposition,
                "run_ids": [item.run_id for item in persisted_runs],
                "outcomes": {item.agent_name: item.outcome for item in persisted_runs},
                "staged_approval_ids": staged_approval_ids,
                "policy_rag_included": policy_explanation is not None,
                "executable": False,
                "synthetic_only": True,
            },
        )
    )
    db.commit()

    return AgentAnalyzeResponse(
        event_id=event.event_id,
        department_code=payload.department_code,
        agent_scope=payload.agent_scope,
        disposition=disposition,
        runs=persisted_runs,
        staged_approval_ids=staged_approval_ids,
        deferred_modules=[
            cap.agent_key for cap in AGENT_CAPABILITY_REGISTRY if cap.status == "deferred_placeholder"
        ],
        policy_explanation=policy_explanation,
        groq_configured=groq_ready,
        synthetic_only=True,
        executable=False,
    )
