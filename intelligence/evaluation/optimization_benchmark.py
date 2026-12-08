"""Optimization audit (Scenarios A-J, lexicographic weights) & scalability benchmark."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from intelligence.evaluation.bed_forecast_evaluation import DEFAULT_EVAL_DIR
from intelligence.evaluation.optimization_evaluation import (
    DEFAULT_BED_RULES,
    run_optimization_evaluation,
)
from intelligence.optimization.bed_optimizer import optimize_bed_allocation
from intelligence.optimization.resource_optimizer import run_rule_based_baseline
from intelligence.optimization.schemas import (
    BedResource,
    DepartmentInfo,
    ObjectiveWeightsConfig,
    OperationalResourceSnapshot,
    OptimizationPolicyConfig,
    PatientAllocationRequest,
)
from intelligence.optimization.solver_utils import SolverConfig


def audit_lexicographic_objective_scaling() -> dict[str, Any]:
    """Mathematically audit ObjectiveWeightsConfig priority guarantees without altering weights."""
    w = ObjectiveWeightsConfig()
    min_fulfill_gain = w.fulfillment_weight  # prio == 1 ("scheduled" / default caller weight)
    max_wait_for_positive_net = (min_fulfill_gain - w.transfer_penalty) / max(1, w.waiting_time_penalty_per_min)

    # Demonstrate mathematically on a small boundary probe whether wait >= 50,000 mins flips fulfillment!
    t0 = datetime(2026, 12, 8, 8, 0, tzinfo=timezone.utc)
    snap = OperationalResourceSnapshot(
        snapshot_id="lex-audit",
        snapshot_timestamp=t0,
        departments=[DepartmentInfo(code="ER", ward_type="emergency", bed_capacity=1)],
        beds=[BedResource(bed_number="ER-101", department_code="ER", ward_type="emergency", status="available")],
    )
    # 1 standard/scheduled request with priority=1 and waiting_time=55000 mins (~38 days)
    extreme_req = [
        PatientAllocationRequest(
            request_id="LEX-EXTREME-WAIT",
            patient_id="PAT-LEX",
            department_code="ER",
            priority_level="scheduled",
            external_priority_weight=1,
            waiting_time_mins=55_000.0,
            start_time=t0,
            end_time=t0 + timedelta(hours=4),
        )
    ]
    pol = OptimizationPolicyConfig(
        policy_source="synthetic_test_policy",
        fulfillment_mode="partial",
        bed_compatibility_rules=DEFAULT_BED_RULES,
        critical_bed_policy_configured=True,
    )
    res = optimize_bed_allocation(snap, extreme_req, pol, reference_time=t0)
    guarantee_holds_always = len(res.proposed_assignments) == 1

    return {
        "weights_inspected": w.model_dump(),
        "guarantee_holds_unbounded_waits": guarantee_holds_always,
        "break_even_wait_minutes_at_prio_1": round(max_wait_for_positive_net, 1),
        "extreme_wait_test_fulfilled": len(res.proposed_assignments),
        "audit_finding": (
            "DEFECT DETECTED FOR EXTREME PENALTIES (logged for STEP 13): Because waiting_time_penalty_per_min (2) "
            f"and transfer_penalty ({w.transfer_penalty}) subtract directly from fulfillment_weight ({w.fulfillment_weight}), "
            f"a scheduled request waiting >= {max_wait_for_positive_net:.0f} minutes produces a negative objective contribution "
            "and is skipped in partial mode even when an eligible bed is empty. Emergency bundles with many partial components "
            "or large reserve shortfalls can similarly erode lexicographic dominance."
            if not guarantee_holds_always
            else "Lexicographic dominance held on boundary check."
        ),
        "recommended_step13_fix": "Cap per-request penalty strictly below fulfillment_weight (or set fulfillment_weight = (max_penalties_bound + 1) * scale) so primary fulfillment always remains strictly positive.",
    }


def run_optimization_scalability_benchmark(
    request_counts: tuple[int, ...] = (10, 25, 50, 100, 200),
    repeats: int = 3,
    *,
    eval_dir: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Benchmark OR-Tools CP-SAT vs rule-based baseline across N=10..200 requests."""
    out_dir = Path(eval_dir) if eval_dir is not None else DEFAULT_EVAL_DIR
    t0 = datetime(2026, 12, 8, 8, 0, tzinfo=timezone.utc)
    depts = ("ER", "MED", "ICU", "SURG", "PED")
    wards = {"ER": "emergency", "MED": "general", "ICU": "icu", "SURG": "surgical", "PED": "pediatric"}
    rng = np.random.default_rng(seed)

    rows: list[dict[str, Any]] = []
    for n_reqs in request_counts:
        # Physically consistent hospital scaled proportionally (~75% capacity pressure -> genuine contention)
        n_beds = max(8, int(round(n_reqs * 0.78)))
        beds: list[BedResource] = []
        dept_counts: dict[str, int] = {d: 0 for d in depts}
        for b_i in range(n_beds):
            d_code = depts[b_i % len(depts)]
            dept_counts[d_code] += 1
            beds.append(
                BedResource(
                    bed_number=f"{d_code}-{b_i + 1:04d}",
                    department_code=d_code,
                    ward_type=wards[d_code],
                    status="available",
                    is_critical=(d_code == "ICU" or (b_i % 4 == 0)),
                )
            )
        dept_infos = [
            DepartmentInfo(code=d, ward_type=wards[d], bed_capacity=dept_counts[d])
            for d in depts
        ]
        snap = OperationalResourceSnapshot(
            snapshot_id=f"scale-{n_reqs}",
            snapshot_timestamp=t0,
            departments=dept_infos,
            beds=beds,
        )

        reqs: list[PatientAllocationRequest] = []
        for r_i in range(n_reqs):
            d_code = depts[int(rng.integers(0, len(depts)))]
            prio_idx = int(rng.choice([0, 1, 2, 3], p=[0.18, 0.30, 0.35, 0.17]))
            prio = ("critical", "urgent", "standard", "scheduled")[prio_idx]
            prio_w = (10, 5, 2, 1)[prio_idx]
            start_off = float(rng.integers(0, 6))
            dur_h = float(rng.integers(4, 12))
            reqs.append(
                PatientAllocationRequest(
                    request_id=f"SC-{n_reqs}-{r_i + 1:04d}",
                    patient_id=f"PAT-SC-{r_i + 1:04d}",
                    department_code=d_code,
                    required_ward_types=[wards[d_code]],
                    requires_critical=(d_code == "ICU"),
                    priority_level=prio,  # type: ignore[arg-type]
                    external_priority_weight=prio_w,
                    start_time=t0 + timedelta(hours=start_off),
                    end_time=t0 + timedelta(hours=start_off + dur_h),
                    waiting_time_mins=float(rng.integers(0, 90)),
                    allowed_transfer_departments=list(depts),
                )
            )

        pol = OptimizationPolicyConfig(
            policy_source="synthetic_test_policy",
            fulfillment_mode="partial",
            bed_compatibility_rules=DEFAULT_BED_RULES,
            critical_bed_policy_configured=True,
            allow_cross_department_bed_transfer=True,
            solver_time_limit_seconds=5.0,
            solver_num_workers=1,
            random_seed=seed,
        )

        for strat in ("rule_based", "optimized"):
            latencies: list[float] = []
            statuses: list[str] = []
            last_res = None
            for _ in range(repeats):
                if strat == "rule_based":
                    last_res = run_rule_based_baseline("bed", snap, policy=pol, bed_requests=reqs, reference_time=t0)
                else:
                    last_res = optimize_bed_allocation(
                        snap,
                        reqs,
                        pol,
                        reference_time=t0,
                        solver_config=SolverConfig(time_limit_seconds=5.0, num_search_workers=1, random_seed=seed),
                    )
                latencies.append(float(last_res.execution_time_ms))
                statuses.append(last_res.solver_status)

            assert last_res is not None
            fulfilled = len(last_res.proposed_assignments)
            rows.append(
                {
                    "n_requests": n_reqs,
                    "n_beds": n_beds,
                    "strategy": strat,
                    "repeats": repeats,
                    "fulfilled_requests": fulfilled,
                    "unallocated_requests": n_reqs - fulfilled,
                    "fulfillment_rate": round(fulfilled / n_reqs, 4),
                    "bed_utilization_pct": round((fulfilled / n_beds) * 100.0, 2),
                    "transfers_count": sum(1 for p in last_res.proposed_assignments if p.is_transfer),
                    "hard_constraint_violations": len(last_res.constraint_violations),
                    "solver_status": last_res.solver_status,
                    "timeout_count": sum(1 for s in statuses if s == "UNKNOWN"),
                    "objective_value": last_res.objective_value,
                    "best_objective_bound": last_res.best_objective_bound,
                    "optimality_gap": last_res.optimality_gap,
                    "mean_latency_ms": round(float(np.mean(latencies)), 3),
                    "median_latency_ms": round(float(np.median(latencies)), 3),
                    "p95_latency_ms": round(float(np.percentile(latencies, 95)), 3),
                }
            )

    df = pd.DataFrame(rows)
    csv_path = out_dir / "optimization_scalability.csv"
    df.to_csv(csv_path, index=False)

    # Re-run Scenarios A-J verification cleanly
    scenarios_eval = run_optimization_evaluation(eval_dir=out_dir, generate_plots=False)
    lex_audit = audit_lexicographic_objective_scaling()

    return {
        "scalability_csv": str(csv_path),
        "scalability_rows": rows,
        "scenarios_a_j_count": len(scenarios_eval["scenarios"]),
        "scenarios_a_j_summary": scenarios_eval["scenarios"],
        "lexicographic_scaling_audit": lex_audit,
    }
