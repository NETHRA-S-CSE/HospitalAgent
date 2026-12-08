"""Command-line interface for running SimPy hospital digital twin simulations (STEP 11)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from intelligence.optimization.solver_utils import to_json_safe
from intelligence.simulation.scenario_config import get_scenario_registry
from intelligence.simulation.scenarios import compare_allocation_strategies, run_scenario


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run HospitalAgent SimPy Digital Twin.")
    parser.add_argument(
        "--scenario",
        type=str,
        default="normal_operations",
        choices=sorted(get_scenario_registry().keys()),
    )
    parser.add_argument("--duration-hours", type=float, default=24.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--strategy",
        type=str,
        default="optimized",
        choices=("rule_based", "optimized", "forecast_assisted"),
    )
    parser.add_argument("--compare", action="store_true", help="Compare rule_based vs optimized.")
    parser.add_argument("--batch-mins", type=float, default=0.0)
    parser.add_argument("--output-json", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.compare:
        comp = compare_allocation_strategies(
            args.scenario,
            duration_hours=args.duration_hours,
            random_seed=args.seed,
            verify_reproducibility=True,
            allocation_batch_mins=args.batch_mins,
        )
        payload = to_json_safe(comp)
        print(
            f"[{comp.scenario_name} | {comp.simulation_duration_hours}h] "
            f"rule_adm={comp.rule_based_result.metrics.admitted_patients}/"
            f"{comp.rule_based_result.metrics.total_incoming_requests}, "
            f"opt_adm={comp.optimized_result.metrics.admitted_patients}/"
            f"{comp.optimized_result.metrics.total_incoming_requests}, "
            f"repro={comp.reproducibility_verified}"
        )
    else:
        res = run_scenario(
            args.scenario,
            duration_hours=args.duration_hours,
            random_seed=args.seed,
            allocation_strategy=args.strategy,
            allocation_batch_mins=args.batch_mins,
        )
        payload = to_json_safe(res)
        print(
            f"[{res.scenario_name} | {res.allocation_strategy} | {res.simulation_duration_hours}h] "
            f"admitted={res.metrics.admitted_patients}/{res.metrics.total_incoming_requests}, "
            f"wait_mean={res.metrics.mean_admitted_waiting_time_mins}m, "
            f"violations={res.metrics.hard_constraint_violations}"
        )

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
