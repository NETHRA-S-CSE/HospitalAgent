"""Reusable Google OR-Tools CP-SAT solver construction and status helpers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Sequence
import time

from ortools.sat.python import cp_model
from pydantic import BaseModel

from intelligence.optimization.schemas import SolverStatus


_CP_STATUS_MAP: dict[int, SolverStatus] = {
    cp_model.OPTIMAL: "OPTIMAL",
    cp_model.FEASIBLE: "FEASIBLE",
    cp_model.INFEASIBLE: "INFEASIBLE",
    cp_model.MODEL_INVALID: "MODEL_INVALID",
    cp_model.UNKNOWN: "UNKNOWN",
}


@dataclass(frozen=True)
class SolverConfig:
    """Bounded deterministic CP-SAT solver execution settings.

    Note on integer scaling:
        CP-SAT solves strictly over 64-bit integer decision variables and linear
        integer objective terms. Fractional hours (for example 8.0h or 7.5h shifts)
        and minute-level durations are scaled by ``time_scale_minutes = 60`` (or
        integer ``hours * 60`` rounded to nearest minute) so weekly working-hour
        limits remain exact without floating-point drift.
    """

    time_limit_seconds: float = 5.0
    num_search_workers: int = 1
    random_seed: int = 42
    log_search_progress: bool = False


@dataclass(frozen=True)
class SolverOutcome:
    """Normalized CP-SAT solve outcome keeping OPTIMAL, FEASIBLE, INFEASIBLE, UNKNOWN distinct."""

    solver_status: SolverStatus
    has_solution: bool
    objective_value: float | None
    best_objective_bound: float | None
    optimality_gap: float | None
    execution_time_ms: float
    solver: cp_model.CpSolver | None


def create_cp_model() -> cp_model.CpModel:
    """Create a fresh CP-SAT integer/boolean model instance."""
    return cp_model.CpModel()


def add_interval_exclusivity_cliques(
    model: cp_model.CpModel,
    var_intervals: Sequence[tuple[Any, datetime, datetime]],
    *,
    extra_rest_hours: float = 0.0,
) -> int:
    """Enforce mutual exclusion over [start, end + rest) via maximal sweep-line cliques.

    In an interval graph, all maximal cliques occur when the sweep line crosses maximal
    active sets right before the earliest interval end. Emitting ``model.AddAtMostOne``
    per maximal clique is mathematically equivalent to O(n^2) pairwise exclusion while
    dramatically reducing constraint count and tightening CP-SAT linear relaxations.
    """
    n = len(var_intervals)
    if n <= 1:
        return 0

    rest_delta = (
        timedelta(hours=float(extra_rest_hours)) - timedelta(microseconds=3600)
        if extra_rest_hours > 0.0
        else timedelta(0)
    )
    events: list[tuple[datetime, int, int]] = []
    for idx, (_, start_t, end_t) in enumerate(var_intervals):
        eff_end = end_t + rest_delta
        if eff_end < start_t:
            eff_end = end_t
        events.append((start_t, 1, idx))
        events.append((eff_end, 0, idx))

    # End events (kind=0) are processed strictly before Start events (kind=1) at equal times
    events.sort(key=lambda item: (item[0], item[1], item[2]))

    active: set[int] = set()
    just_added = False
    cliques_added = 0
    for _, kind, idx in events:
        if kind == 1:
            active.add(idx)
            just_added = True
        else:
            if just_added and len(active) >= 2:
                model.AddAtMostOne([var_intervals[k][0] for k in sorted(active)])
                cliques_added += 1
            just_added = False
            active.discard(idx)
    return cliques_added


def scale_hours_to_minutes(hours: float) -> int:
    """Convert non-negative hours to integer minutes using standard nearest-minute rounding."""
    return int(round(float(hours) * 60.0))


def scale_to_int(value: float, factor: int = 1) -> int:
    """Scale a numeric coefficient to an integer using nearest-integer rounding."""
    return int(round(float(value) * factor))


def configure_cp_solver(config: SolverConfig) -> cp_model.CpSolver:
    """Instantiate and configure a bounded, deterministic CP-SAT solver."""
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(config.time_limit_seconds)
    solver.parameters.num_search_workers = int(config.num_search_workers)
    solver.parameters.random_seed = int(config.random_seed)
    solver.parameters.log_search_progress = bool(config.log_search_progress)
    return solver


def solve_cp_model(
    model: cp_model.CpModel,
    config: SolverConfig | None = None,
    *,
    has_objective: bool = True,
) -> SolverOutcome:
    """Solve a CP-SAT model cleanly without misreporting UNKNOWN or FEASIBLE."""
    cfg = config or SolverConfig()
    solver = configure_cp_solver(cfg)

    t0 = time.perf_counter_ns()
    raw_status = solver.Solve(model)
    elapsed_ms = round((time.perf_counter_ns() - t0) / 1_000_000.0, 3)

    status: SolverStatus = _CP_STATUS_MAP.get(raw_status, "UNKNOWN")
    has_solution = status in ("OPTIMAL", "FEASIBLE")

    obj_val: float | None = None
    best_bound: float | None = None
    gap: float | None = None

    if has_solution and has_objective:
        obj_val = float(solver.ObjectiveValue())
        best_bound = float(solver.BestObjectiveBound())
        if status == "OPTIMAL":
            gap = 0.0
        else:
            denom = max(1.0, abs(obj_val))
            gap = round(abs(best_bound - obj_val) / denom, 6)

    return SolverOutcome(
        solver_status=status,
        has_solution=has_solution,
        objective_value=obj_val,
        best_objective_bound=best_bound,
        optimality_gap=gap,
        execution_time_ms=elapsed_ms,
        solver=solver if has_solution else None,
    )


def solve_two_stage_lexicographic(
    model: cp_model.CpModel,
    primary_expr: Any,
    secondary_expr: Any | None,
    config: SolverConfig | None = None,
    *,
    decision_vars: Sequence[cp_model.IntVar] = (),
) -> tuple[SolverOutcome, dict[int, int], dict[str, Any]]:
    """Solve Stage 1 (primary fulfillment) then Stage 2 (bounded remaining time) cleanly.

    Guarantees:
    - Stage 2 locks ``primary_expr >= stage1_obj`` so lower-priority penalties can NEVER
      outweigh higher-priority fulfillment.
    - Stage 2 shares remaining wall budget from Stage 1 rather than restarting full budget.
    - Combined status is ``OPTIMAL`` only when Stage 1 is ``OPTIMAL`` and Stage 2 is ``OPTIMAL``
      (or unused). If Stage 1 is ``FEASIBLE``, combined status never claims ``OPTIMAL``.
    """
    cfg = config or SolverConfig()
    t_start_ns = time.perf_counter_ns()

    # Stage 1: Primary fulfillment objective
    model.Maximize(primary_expr)
    s1 = solve_cp_model(model, cfg, has_objective=True)

    stage_info: dict[str, Any] = {
        "lexicographic_two_stage": True,
        "stage1_solver_status": s1.solver_status,
        "stage1_objective_value": s1.objective_value,
        "stage1_solver_only_ms": s1.execution_time_ms,
        "stage2_solver_status": None,
        "stage2_solver_only_ms": 0.0,
        "total_solver_only_ms": s1.execution_time_ms,
    }

    if not s1.has_solution or s1.solver is None:
        return s1, {}, stage_info

    s1_vals = {id(v): int(s1.solver.Value(v)) for v in decision_vars}

    if secondary_expr is None or (isinstance(secondary_expr, (int, float)) and secondary_expr == 0):
        return s1, s1_vals, stage_info

    # Lock primary objective floor before optimizing secondary preferences
    stage1_floor = int(round(s1.objective_value or 0.0))
    model.Add(primary_expr >= stage1_floor)

    model.ClearHints()
    for var in decision_vars:
        model.AddHint(var, s1_vals[id(var)])

    elapsed_s = (time.perf_counter_ns() - t_start_ns) / 1e9
    rem_s = max(0.05, float(cfg.time_limit_seconds) - elapsed_s)
    s2_cfg = SolverConfig(
        time_limit_seconds=rem_s,
        num_search_workers=cfg.num_search_workers,
        random_seed=cfg.random_seed,
        log_search_progress=cfg.log_search_progress,
    )

    model.Maximize(secondary_expr)
    s2 = solve_cp_model(model, s2_cfg, has_objective=True)

    stage_info["stage2_solver_status"] = s2.solver_status
    stage_info["stage2_solver_only_ms"] = s2.execution_time_ms
    stage_info["total_solver_only_ms"] = round(s1.execution_time_ms + s2.execution_time_ms, 3)

    if s2.has_solution and s2.solver is not None:
        final_vals = {id(v): int(s2.solver.Value(v)) for v in decision_vars}
        # Never claim OPTIMAL lexicographically if either stage was only FEASIBLE
        combined_status: SolverStatus = (
            "OPTIMAL" if (s1.solver_status == "OPTIMAL" and s2.solver_status == "OPTIMAL") else "FEASIBLE"
        )
        obj_val = s2.objective_value
        best_bound = s2.best_objective_bound
        gap = 0.0 if combined_status == "OPTIMAL" else s2.optimality_gap
        fallback_solver = s2.solver
    else:
        # Stage 2 timed out without improving on Stage 1 hints; fall back cleanly to Stage 1 values
        final_vals = s1_vals
        combined_status = "FEASIBLE" if s1.solver_status in ("OPTIMAL", "FEASIBLE") else s1.solver_status
        obj_val = None
        best_bound = None
        gap = None
        fallback_solver = s1.solver

    combined = SolverOutcome(
        solver_status=combined_status,
        has_solution=True,
        objective_value=obj_val,
        best_objective_bound=best_bound,
        optimality_gap=gap,
        execution_time_ms=stage_info["total_solver_only_ms"],
        solver=fallback_solver,
    )
    return combined, final_vals, stage_info


def to_json_safe(obj: Any) -> Any:
    """Recursively convert Pydantic models, datetimes, and containers to JSON-safe primitives."""
    if isinstance(obj, BaseModel):
        return to_json_safe(obj.model_dump())
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {str(k): to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json_safe(item) for item in obj]
    return obj
