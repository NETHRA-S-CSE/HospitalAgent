"""Agent orchestration service connecting Member 1 LangGraph agents to FastAPI & PostgreSQL."""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
from typing import Any
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session

from agents.bed_agent import BedAgent, SUPPORTED_EVENTS as BED_SUPPORTED_EVENTS
from agents.core.enums import AgentName, EventType
from agents.core.hospital_state import create_initial_state
from agents.core.models import HospitalEvent
from agents.core.staff_agent_models import SUPPORTED_STAFF_EVENTS
from agents.integration.bed_node import build_bed_agent_node
from agents.integration.staff_node import build_staff_agent_node
from agents.staff_agent import StaffAgent
from agents.tools.bed_reasoning_provider import GroqBedReasoningProvider
from agents.tools.forecasting_adapter import ForecastingAdapter
from agents.tools.optimization_adapter import OptimizationAdapter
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
    IntelligenceStaffForecastProvider,
    IntelligenceStaffOptimizationProvider,
    PostgresResourceProvider,
    PostgresStaffResourceProvider,
)
from intelligence.forecasting.bed_forecast import InvalidDepartmentError
from intelligence.optimization.schemas import OptimizationResult as M2OptimizationResult


AGENT_CAPABILITY_REGISTRY: tuple[AgentCapabilityStatus, ...] = (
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
        agent_key="emergency_capacity_assessor",
        display_name="Emergency Capacity Assessor",
        module_path="agents/tools/emergency_capacity_assessor.py",
        status="implemented_deterministic",
        notes="Deterministic capacity validator/assessor ready in Member 1 tools; full LLM emergency agent awaits Member 1 completion.",
    ),
    AgentCapabilityStatus(
        agent_key="orchestrator",
        display_name="Central Orchestrator",
        module_path="agents/orchestrator.py",
        status="deferred_placeholder",
        notes="0-byte placeholder in Member 1 branch (b7a3fdb); Bed & Staff nodes are invoked through Member 3 coordination.",
    ),
    AgentCapabilityStatus(
        agent_key="emergency_agent",
        display_name="Emergency Agent",
        module_path="agents/emergency_agent.py",
        status="deferred_placeholder",
        notes="0-byte placeholder in Member 1 branch; deterministic emergency optimization remains available on /api/v1/optimization/run.",
    ),
    AgentCapabilityStatus(
        agent_key="equipment_agent",
        display_name="Equipment Agent",
        module_path="agents/equipment_agent.py",
        status="deferred_placeholder",
        notes="0-byte placeholder in Member 1 branch; equipment optimization remains available on /api/v1/optimization/run.",
    ),
    AgentCapabilityStatus(
        agent_key="inventory_agent",
        display_name="Inventory Agent",
        module_path="agents/inventory_agent.py",
        status="deferred_placeholder",
        notes="0-byte placeholder in Member 1 branch; inventory forecasting remains available on /api/v1/forecasts/inventory.",
    ),
    AgentCapabilityStatus(
        agent_key="patient_flow_agent",
        display_name="Patient Flow Agent",
        module_path="agents/patient_flow_agent.py",
        status="deferred_placeholder",
        notes="0-byte placeholder in Member 1 branch.",
    ),
    AgentCapabilityStatus(
        agent_key="policy_rag",
        display_name="Policy RAG Store",
        module_path="agents/rag/__init__.py",
        status="deferred_placeholder",
        notes="0-byte placeholder in Member 1 branch.",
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


def execute_agent_analysis(
    db: Session,
    *,
    payload: AgentAnalyzeRequest,
    requester: AuthenticatedUser,
    bed_agent_override: BedAgent | None = None,
    staff_agent_override: StaffAgent | None = None,
    model_dir: Path | None = None,
) -> AgentAnalyzeResponse:
    """Execute ready Member 1 LangGraph agent nodes on live PostgreSQL + Member 2 tools."""
    dept = db.scalar(select(Department).where(Department.code == payload.department_code))
    if dept is None:
        raise InvalidDepartmentError(f"Unknown or unseeded department_code '{payload.department_code}'.")

    event_enum = EventType(payload.event_type)
    event = HospitalEvent(
        event_type=event_enum,
        department_code=payload.department_code,
        description=payload.description,
        forecast_hours=payload.forecast_hours,
        created_at=datetime.now(timezone.utc),
    )

    run_bed = payload.agent_scope in {"bed_agent", "both"} and event_enum in BED_SUPPORTED_EVENTS
    run_staff = payload.agent_scope in {"staff_agent", "both"} and event_enum in SUPPORTED_STAFF_EVENTS
    if not run_bed and not run_staff:
        raise ValueError(
            f"event_type '{payload.event_type}' is not supported by agent_scope '{payload.agent_scope}'."
        )

    groq_ready = is_groq_configured()
    bed_reasoning = GroqBedReasoningProvider() if (payload.use_groq_reasoning and groq_ready) else None
    staff_reasoning = (
        GroqStaffReasoningProvider() if (payload.use_groq_reasoning and groq_ready) else None
    )

    persisted_runs: list[AgentRunItem] = []
    staged_approval_ids: list[int] = []

    if run_bed:
        bed_opt_provider = IntelligenceBedOptimizationProvider(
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
        state = create_initial_state(event)
        state["selected_agents"] = [AgentName.BED.value]
        bed_update = build_bed_agent_node(bed_agent)(state)
        agent_result = bed_update["agent_results"][0]

        approval_id: int | None = None
        if (
            bed_opt_provider.last_m2_result is not None
            and bed_opt_provider.last_m2_result.proposed_assignments
        ):
            approval = _stage_agent_approval(
                db,
                action_type="bed_allocation_batch_proposal",
                agent_name=AgentName.BED.value,
                summary=(
                    f"[BED AGENT] {len(bed_opt_provider.last_m2_result.proposed_assignments)} "
                    f"proposed bed assignment(s) for {payload.department_code}"
                ),
                reasoning=(
                    f"BedAgent run {agent_result['run_id']} ({agent_result['outcome']}, "
                    f"reasoning_source={agent_result['reasoning_source']})."
                ),
                m2_result=bed_opt_provider.last_m2_result,
                requests_context={
                    "bed_requests": [
                        req.model_dump(mode="json") for req in bed_opt_provider.last_requests
                    ]
                },
                policy_source=bed_opt_provider.last_policy_source,
                approved_policy=payload.approved_policy,
                requester=requester,
            )
            approval_id = approval.id
            staged_approval_ids.append(approval.id)

        run_row = AgentRunRecord(
            run_id=agent_result["run_id"],
            agent_name=AgentName.BED.value,
            department_code=payload.department_code,
            event_type=payload.event_type,
            outcome=agent_result["outcome"],
            snapshot_id=(agent_result.get("snapshot") or {}).get("snapshot_id"),
            traces_payload=bed_update["traces"],
            findings_payload=bed_update["findings"],
            approval_action_id=approval_id,
            requested_by=requester.actor_label,
            is_synthetic=True,
        )
        db.add(run_row)
        db.flush()
        persisted_runs.append(_to_run_item(run_row))

    if run_staff:
        staff_opt_provider = IntelligenceStaffOptimizationProvider(
            db,
            policy_source=payload.policy_source,
            approved_policy=payload.approved_policy,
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
        state = create_initial_state(event)
        state["selected_agents"] = [AgentName.STAFF.value]
        staff_update = build_staff_agent_node(staff_agent, payload.shift)(state)
        agent_result = staff_update["agent_results"][0]

        approval_id = None
        if (
            staff_opt_provider.last_m2_result is not None
            and staff_opt_provider.last_m2_result.proposed_assignments
        ):
            approval = _stage_agent_approval(
                db,
                action_type="staff_allocation_proposal",
                agent_name=AgentName.STAFF.value,
                summary=(
                    f"[STAFF AGENT] {len(staff_opt_provider.last_m2_result.proposed_assignments)} "
                    f"proposed staff shift assignment(s) for {payload.department_code}"
                ),
                reasoning=(
                    f"StaffAgent run {agent_result['run_id']} ({agent_result['outcome']}, "
                    f"reasoning_source={agent_result['reasoning_source']})."
                ),
                m2_result=staff_opt_provider.last_m2_result,
                requests_context={
                    "staff_shifts": [
                        shift.model_dump(mode="json") for shift in staff_opt_provider.last_shifts
                    ]
                },
                policy_source=staff_opt_provider.last_policy_source,
                approved_policy=payload.approved_policy,
                requester=requester,
            )
            approval_id = approval.id
            staged_approval_ids.append(approval.id)

        run_row = AgentRunRecord(
            run_id=agent_result["run_id"],
            agent_name=AgentName.STAFF.value,
            department_code=payload.department_code,
            event_type=payload.event_type,
            outcome=agent_result["outcome"],
            snapshot_id=(agent_result.get("snapshot") or {}).get("snapshot_id"),
            traces_payload=staff_update["traces"],
            findings_payload=staff_update["findings"],
            approval_action_id=approval_id,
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
                "run_ids": [item.run_id for item in persisted_runs],
                "outcomes": {item.agent_name: item.outcome for item in persisted_runs},
                "staged_approval_ids": staged_approval_ids,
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
        runs=persisted_runs,
        staged_approval_ids=staged_approval_ids,
        deferred_modules=[
            cap.agent_key for cap in AGENT_CAPABILITY_REGISTRY if cap.status == "deferred_placeholder"
        ],
        groq_configured=groq_ready,
        synthetic_only=True,
        executable=False,
    )
