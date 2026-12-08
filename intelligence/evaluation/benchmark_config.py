"""Frozen STEP 12 benchmark protocol, environment capture, and strict JSON utilities."""

from __future__ import annotations

import importlib.metadata
import json
import math
from pathlib import Path
import platform
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from intelligence.evaluation.bed_forecast_evaluation import DEFAULT_EVAL_DIR
from intelligence.simulation.hospital_environment import DEFAULT_RAW_DIR, compute_object_sha256, load_raw_simulation_tables


class BenchmarkConfig(BaseModel):
    """Frozen experimental protocol for STEP 12 evaluation and multi-seed benchmarking."""

    model_config = ConfigDict(extra="forbid")

    benchmark_version: str = "step12_benchmark_v1.0.0"
    exploratory_seed: int = 42
    main_seeds: tuple[int, ...] = (101, 102, 103, 104, 105, 106, 107, 108, 109, 110)
    multiday_seeds: tuple[int, ...] = (101, 102, 103)
    forecast_assisted_seeds: tuple[int, ...] = (101, 102, 103)
    scenarios_24h: tuple[str, ...] = (
        "normal_operations",
        "emergency_surge",
        "bed_shortage",
        "staff_absence",
        "equipment_failure",
        "inventory_shortage",
        "combined_crisis",
        "capacity_expansion",
        "prolonged_high_demand",
        "infeasible_resource_state",
    )
    multiday_scenarios: tuple[str, ...] = (
        "normal_operations",
        "emergency_surge",
        "combined_crisis",
        "prolonged_high_demand",
    )
    main_duration_hours: float = 24.0
    multiday_durations_hours: tuple[float, ...] = (72.0, 168.0)
    multiday_batch_mins: float = 15.0
    strategies: tuple[str, str] = ("rule_based", "optimized")
    scalability_request_counts: tuple[int, ...] = (10, 25, 50, 100, 200)
    scalability_repeats: int = 3
    bootstrap_resamples: int = 2000
    bootstrap_seed: int = 2026
    confidence_level: float = 0.95
    solver_time_limit_seconds: float = 2.0
    solver_num_workers: int = 1
    metric_definitions: dict[str, str] = Field(
        default_factory=lambda: {
            "admission_fulfillment_rate": "admitted_patients / total_incoming_requests",
            "immediate_admission_rate": "admitted_with_zero_wait / total_incoming_requests",
            "mean_admitted_waiting_time_mins": "mean waiting_time_mins among admitted patients only",
            "mean_waiting_censored_elapsed_mins": "mean (duration_minutes - arrival_minute) among unresolved waiting patients",
            "mean_all_arrival_restricted_waiting_time_mins": "mean (min(admitted_minute, duration_minutes) - arrival_minute) across all incoming arrivals",
            "time_weighted_avg_queue_length": "integral(queue_length(t) dt) / duration_minutes",
            "time_weighted_bed_utilization_pct": "integral(occupied_plus_reserved_beds(t) dt) / (total_physical_beds * duration_minutes) * 100",
            "percentage_point_change": "optimized_rate_pct - baseline_rate_pct",
            "relative_reduction_pct": "((baseline - optimized) / baseline) * 100 for lower-is-better metrics (null when baseline == 0)",
            "relative_increase_pct": "((optimized - baseline) / baseline) * 100 for higher-is-better metrics (null when baseline == 0)",
        }
    )


def sanitize_json_numbers(obj: Any) -> Any:
    """Convert NaN/Inf floats to None cleanly so JSON output obeys strict RFC 8259."""
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, dict):
        return {str(k): sanitize_json_numbers(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_numbers(v) for v in obj]
    return obj


def write_strict_json(path: Path, payload: Any) -> None:
    """Write strictly valid JSON with allow_nan=False."""
    cleaned = sanitize_json_numbers(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cleaned, indent=2, allow_nan=False), encoding="utf-8")


def collect_environment_metadata(raw_dir: Path | None = None) -> dict[str, Any]:
    """Capture CPU, Python, dependency versions, and dataset/model fingerprints."""
    deps = {}
    for pkg in ("pandas", "numpy", "scikit-learn", "xgboost", "ortools", "simpy", "pydantic", "matplotlib", "joblib"):
        try:
            deps[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            deps[pkg] = None

    tables, dataset_fp = load_raw_simulation_tables(raw_dir or DEFAULT_RAW_DIR)
    model_meta_dir = Path(__file__).resolve().parent.parent / "trained_models"
    model_versions: dict[str, Any] = {}
    for domain in ("bed_forecast", "admission_forecast", "staff_forecast", "inventory_forecast"):
        meta_path = model_meta_dir / domain / "model_metadata.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            model_versions[domain] = {
                "model_version": meta.get("model_version"),
                "dataset_fingerprint_sha256": meta.get("dataset_fingerprint_sha256"),
                "test_date_range": meta.get("date_ranges", {}).get("test"),
            }

    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "dependency_versions": deps,
        "input_dataset_fingerprint_sha256": dataset_fp,
        "raw_table_row_counts": {k: int(len(v)) for k, v in tables.items()},
        "trained_models": model_versions,
        "config_fingerprint_sha256": compute_object_sha256(BenchmarkConfig().model_dump()),
    }


def save_benchmark_config(eval_dir: Path | None = None, config: BenchmarkConfig | None = None) -> Path:
    out_dir = Path(eval_dir) if eval_dir is not None else DEFAULT_EVAL_DIR
    cfg = config or BenchmarkConfig()
    env = collect_environment_metadata()
    payload = {"benchmark_config": cfg.model_dump(), "environment": env}
    target = out_dir / "benchmark_config.json"
    write_strict_json(target, payload)
    return target
