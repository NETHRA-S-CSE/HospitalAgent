"""Asynchronous SimPy digital twin service connecting PostgreSQL & Member 2 simulation."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from fastapi.concurrency import run_in_threadpool
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from backend.auth.dependencies import AuthenticatedUser
from backend.database.connection import SessionLocal
from backend.database.integration_models import SimulationJobRecord
from backend.database.models import AuditLog
from backend.schemas.simulation import (
    SimulationCatalogResponse,
    SimulationJobResponse,
    SimulationRunRequest,
    SimulationScenarioInfo,
)
from backend.services.policy_service import resolve_optimization_policy
from backend.services.snapshot_builder_service import build_operational_snapshot
from backend.services.ws_manager import ws_manager
from intelligence.simulation.scenario_config import get_scenario_config, get_scenario_registry
from intelligence.simulation.scenarios import compare_allocation_strategies, run_scenario


class UnknownScenarioError(ValueError):
    """Raised when caller requests an unknown simulation scenario name."""


class DuplicateSimulationJobError(RuntimeError):
    """Raised when an identical simulation job is already queued or running."""


def _utc_ts(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _to_job_response(record: SimulationJobRecord) -> SimulationJobResponse:
    cfg = dict(record.config_payload or {})
    return SimulationJobResponse(
        job_id=record.job_id,
        scenario_name=record.scenario_name,
        allocation_strategy=record.allocation_strategy,
        snapshot_source=str(cfg.get("snapshot_source", "postgresql")),  # type: ignore[arg-type]
        status=record.status,  # type: ignore[arg-type]
        requested_by=record.requested_by,
        config=cfg,
        result=record.result_payload,
        error_message=record.error_message,
        synthetic_only=True,
        is_clinically_validated=False,
        executable=False,
        created_at=_utc_ts(record.created_at) or datetime.now(timezone.utc),
        completed_at=_utc_ts(record.completed_at),
    )


def list_simulation_catalog(db: Session, *, limit: int = 20) -> SimulationCatalogResponse:
    """Return all deterministic Member 2 simulation scenarios and recent persisted jobs."""
    registry = get_scenario_registry()
    scenarios = [
        SimulationScenarioInfo(
            scenario_id=cfg.scenario_id,
            scenario_name=cfg.scenario_name,
            description=cfg.description,
            default_duration_hours=float(cfg.duration_hours),
        )
        for cfg in registry.values()
    ]
    rows = list(
        db.scalars(
            select(SimulationJobRecord)
            .order_by(SimulationJobRecord.created_at.desc(), SimulationJobRecord.id.desc())
            .limit(limit)
        ).all()
    )
    return SimulationCatalogResponse(
        scenarios=scenarios,
        recent_jobs=[_to_job_response(row) for row in rows],
    )


def get_simulation_job(db: Session, job_id: str) -> SimulationJobResponse | None:
    """Fetch a single simulation job record by public job_id."""
    row = db.scalar(select(SimulationJobRecord).where(SimulationJobRecord.job_id == job_id))
    return _to_job_response(row) if row is not None else None


def create_simulation_job(
    db: Session,
    *,
    payload: SimulationRunRequest,
    requester: AuthenticatedUser,
) -> SimulationJobResponse:
    """Validate inputs, block active duplicates, persist queued job, and audit enqueue."""
    try:
        get_scenario_config(payload.scenario_name, duration_hours=payload.duration_hours)
    except ValueError as exc:
        raise UnknownScenarioError(str(exc)) from exc

    policy_res = resolve_optimization_policy(
        approved_policy=payload.approved_policy,
        allow_synthetic_demo_policy=(payload.policy_source == "synthetic_test_policy"),
        domain="multi_resource",
        fulfillment_mode="partial",
        allow_cross_department_bed_transfer=payload.allow_cross_dept_transfers,
    )

    active_rows = list(
        db.scalars(
            select(SimulationJobRecord).where(
                SimulationJobRecord.scenario_name == payload.scenario_name,
                SimulationJobRecord.allocation_strategy == payload.allocation_strategy,
                SimulationJobRecord.status.in_(("queued", "running")),
            )
        ).all()
    )
    for existing in active_rows:
        ex_cfg = dict(existing.config_payload or {})
        if (
            existing.requested_by == requester.actor_label
            and ex_cfg.get("snapshot_source", "postgresql") == payload.snapshot_source
            and bool(ex_cfg.get("compare_strategies", False)) == payload.compare_strategies
        ):
            raise DuplicateSimulationJobError(
                f"Simulation job '{existing.job_id}' for scenario '{payload.scenario_name}' "
                f"is already {existing.status}."
            )

    job_id = f"SIM-{uuid4().hex[:10].upper()}"
    config_payload = {
        "scenario_name": payload.scenario_name,
        "duration_hours": float(payload.duration_hours),
        "allocation_strategy": payload.allocation_strategy,
        "compare_strategies": payload.compare_strategies,
        "snapshot_source": payload.snapshot_source,
        "random_seed": payload.random_seed,
        "arrival_rate_multiplier": float(payload.arrival_rate_multiplier),
        "allow_cross_dept_transfers": payload.allow_cross_dept_transfers,
        "policy_source": policy_res.policy_source,
        "policy_version": policy_res.policy.policy_version,
        "approved_policy": payload.approved_policy,
    }
    row = SimulationJobRecord(
        job_id=job_id,
        scenario_name=payload.scenario_name,
        allocation_strategy=payload.allocation_strategy,
        status="queued",
        requested_by=requester.actor_label,
        config_payload=config_payload,
        result_payload=None,
        error_message=None,
        synthetic_only=True,
        is_clinically_validated=False,
    )
    db.add(row)
    db.add(
        AuditLog(
            actor=requester.actor_label,
            action_type="simulation_job_created",
            entity_type="simulation_jobs",
            entity_id=job_id,
            details={
                "scenario_name": payload.scenario_name,
                "allocation_strategy": payload.allocation_strategy,
                "snapshot_source": payload.snapshot_source,
                "compare_strategies": payload.compare_strategies,
                "executable": False,
                "synthetic_only": True,
            },
        )
    )
    db.commit()
    db.refresh(row)
    return _to_job_response(row)


def _compact_sim_result(res_dict: dict[str, Any]) -> dict[str, Any]:
    """Keep full quantitative KPIs & audit metadata while capping verbose per-event trace volume."""
    return {
        "simulation_id": res_dict["simulation_id"],
        "scenario_name": res_dict["scenario_name"],
        "allocation_strategy": res_dict["allocation_strategy"],
        "simulation_duration_hours": res_dict["simulation_duration_hours"],
        "random_seed": res_dict["random_seed"],
        "simulation_start_timestamp": res_dict["simulation_start_timestamp"],
        "simulation_end_timestamp": res_dict["simulation_end_timestamp"],
        "policy_version": res_dict.get("policy_version"),
        "policy_source": res_dict.get("policy_source"),
        "metrics": res_dict["metrics"],
        "department_metrics": res_dict["department_metrics"],
        "event_summary": res_dict["event_summary"],
        "completed_and_active_journeys_count": res_dict["completed_and_active_journeys_count"],
        "unresolved_requests_count": len(res_dict.get("unresolved_requests") or []),
        "constraint_violations_count": len(res_dict.get("constraint_violations") or []),
        "execution_time_ms": res_dict["execution_time_ms"],
        "assumptions": res_dict.get("assumptions") or [],
        "limitations": res_dict.get("limitations") or [],
        "requires_human_approval": True,
        "executable": False,
        "synthetic_only": True,
        "is_clinically_validated": False,
    }


def run_simulation_job_sync(
    job_id: str,
    *,
    session_factory: sessionmaker[Session] = SessionLocal,
) -> SimulationJobResponse | None:
    """Execute one persisted SimulationJobRecord safely without mutating operational resources."""
    with session_factory() as db:
        row = db.scalar(select(SimulationJobRecord).where(SimulationJobRecord.job_id == job_id))
        if row is None:
            return None
        row.status = "running"
        db.commit()
        cfg = dict(row.config_payload or {})

    try:
        scenario_cfg = get_scenario_config(
            str(cfg["scenario_name"]),
            duration_hours=float(cfg.get("duration_hours", 6.0)),
        )
        multiplier = float(cfg.get("arrival_rate_multiplier", 1.0))
        if multiplier != 1.0:
            base_mults = dict(scenario_cfg.arrival_rate_multipliers)
            for dept_code in ("ER", "MED", "ICU", "SURG", "PED"):
                base_mults[dept_code] = round(base_mults.get(dept_code, 1.0) * multiplier, 3)
            scenario_cfg = scenario_cfg.model_copy(
                update={
                    "arrival_rate_multipliers": base_mults,
                    "is_hypothetical_what_if": True,
                }
            )

        policy_res = resolve_optimization_policy(
            approved_policy=cfg.get("approved_policy"),
            allow_synthetic_demo_policy=(cfg.get("policy_source", "synthetic_test_policy") == "synthetic_test_policy"),
            domain="multi_resource",
            fulfillment_mode="partial",
            allow_cross_department_bed_transfer=bool(cfg.get("allow_cross_dept_transfers", False)),
        )

        snapshot = None
        if cfg.get("snapshot_source", "postgresql") == "postgresql":
            with session_factory() as snap_db:
                snapshot = build_operational_snapshot(snap_db)

        duration_hours = float(cfg.get("duration_hours", 6.0))
        random_seed = int(cfg.get("random_seed", 42))
        strategy = str(cfg.get("allocation_strategy", "optimized"))
        compare_mode = bool(cfg.get("compare_strategies", False))

        if compare_mode:
            comparison = compare_allocation_strategies(
                scenario_cfg,
                duration_hours=duration_hours,
                random_seed=random_seed,
                initial_snapshot=snapshot,
                policy=policy_res.policy,
            )
            opt_compact = _compact_sim_result(comparison.optimized_result.model_dump(mode="json"))
            rb_compact = _compact_sim_result(comparison.rule_based_result.model_dump(mode="json"))
            final_payload: dict[str, Any] = {
                **opt_compact,
                "mode": "strategy_comparison",
                "rule_based_baseline": rb_compact,
                "comparison_summary": comparison.comparison_summary,
            }
        else:
            sim_result = run_scenario(
                scenario_cfg,
                duration_hours=duration_hours,
                random_seed=random_seed,
                allocation_strategy=strategy,  # type: ignore[arg-type]
                initial_snapshot=snapshot,
                policy=policy_res.policy,
                enable_event_logging=False,
            )
            final_payload = {
                **_compact_sim_result(sim_result.model_dump(mode="json")),
                "mode": "single_strategy",
            }

        with session_factory() as db:
            row = db.scalar(select(SimulationJobRecord).where(SimulationJobRecord.job_id == job_id))
            if row is None:
                return None
            row.status = "completed"
            row.result_payload = final_payload
            row.error_message = None
            row.completed_at = datetime.now(timezone.utc)
            db.commit()
            db.refresh(row)
            return _to_job_response(row)

    except Exception as exc:  # pragma: no cover - defensive failure persistence
        safe_msg = str(exc)[:500] or "Simulation execution failed."
        with session_factory() as db:
            row = db.scalar(select(SimulationJobRecord).where(SimulationJobRecord.job_id == job_id))
            if row is None:
                return None
            row.status = "failed"
            row.error_message = safe_msg
            row.completed_at = datetime.now(timezone.utc)
            db.commit()
            db.refresh(row)
            return _to_job_response(row)


async def run_simulation_background_task(
    job_id: str,
    *,
    session_factory: sessionmaker[Session] = SessionLocal,
) -> None:
    """FastAPI BackgroundTasks entrypoint running SimPy off the event loop and pushing WS update."""
    await ws_manager.broadcast_json(
        {"type": "simulation_job_updated", "job_id": job_id, "status": "running"}
    )
    updated = await run_in_threadpool(
        run_simulation_job_sync,
        job_id,
        session_factory=session_factory,
    )
    if updated is not None:
        await ws_manager.broadcast_json(
            {
                "type": "simulation_job_updated",
                "job_id": updated.job_id,
                "status": updated.status,
                "scenario_name": updated.scenario_name,
            }
        )

