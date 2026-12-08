"""Model evaluation, statistical analysis, baseline comparisons, and benchmarking."""

from intelligence.evaluation.benchmark_config import BenchmarkConfig, save_benchmark_config, write_strict_json
from intelligence.evaluation.benchmark_runner import run_full_benchmark
from intelligence.evaluation.forecast_benchmark import audit_and_summarize_forecasts
from intelligence.evaluation.optimization_benchmark import (
    audit_lexicographic_objective_scaling,
    run_optimization_scalability_benchmark,
)
from intelligence.evaluation.simulation_benchmark import (
    measure_allocation_latency_breakdown,
    run_resumable_simulation_benchmark,
)
from intelligence.evaluation.statistical_analysis import (
    compute_event_classification_metrics,
    compute_mae,
    compute_percentage_point_change,
    compute_r2,
    compute_relative_increase_pct,
    compute_relative_reduction_pct,
    compute_rmse,
    compute_wape,
    describe_sample,
    paired_bootstrap_ci,
    summarize_paired_metric,
)

__all__ = [
    "BenchmarkConfig",
    "audit_and_summarize_forecasts",
    "audit_lexicographic_objective_scaling",
    "compute_event_classification_metrics",
    "compute_mae",
    "compute_percentage_point_change",
    "compute_r2",
    "compute_relative_increase_pct",
    "compute_relative_reduction_pct",
    "compute_rmse",
    "compute_wape",
    "describe_sample",
    "measure_allocation_latency_breakdown",
    "paired_bootstrap_ci",
    "run_full_benchmark",
    "run_optimization_scalability_benchmark",
    "run_resumable_simulation_benchmark",
    "save_benchmark_config",
    "summarize_paired_metric",
    "write_strict_json",
]
