"""CLI entrypoint for running the complete STEP 12 benchmarking suite."""

from __future__ import annotations

import argparse
from pathlib import Path

from intelligence.evaluation.bed_forecast_evaluation import DEFAULT_EVAL_DIR
from intelligence.evaluation.benchmark_runner import run_full_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HospitalAgent STEP 12 Comprehensive Benchmark.")
    parser.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    parser.add_argument("--skip-multiday", action="store_true")
    parser.add_argument("--skip-forecast-assisted", action="store_true")
    args = parser.parse_args()

    out = run_full_benchmark(
        eval_dir=args.eval_dir,
        run_multiday=not args.skip_multiday,
        run_forecast_assisted_exp=not args.skip_forecast_assisted,
    )
    m = out["manifest"]
    print(
        f"STEP 12 Benchmark complete: runs={m['completed_individual_runs_count']}/{m['planned_individual_runs_count']}, "
        f"failed={len(m['failed_runs'])}, wall={m['total_wall_runtime_seconds']}s, plots={len(out['plot_paths'])}"
    )


if __name__ == "__main__":
    main()
