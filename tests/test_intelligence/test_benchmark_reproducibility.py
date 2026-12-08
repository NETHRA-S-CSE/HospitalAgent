"""Pytest suite for paired seed alignment, fingerprint parity, and checkpoint/resume (STEP 12)."""

import json
from pathlib import Path

import pandas as pd

from intelligence.evaluation.benchmark_config import BenchmarkConfig
from intelligence.evaluation.simulation_benchmark import run_resumable_simulation_benchmark


def test_checkpoint_resume_paired_alignment_and_reproducibility(tmp_path: Path) -> None:
    """Pre-writes checkpoint rows for seed 101 and verifies resume completes seed 102 without redoing 101."""
    cfg = BenchmarkConfig(
        scenarios_24h=("normal_operations",),
        main_seeds=(101,),
        multiday_scenarios=(),
        multiday_durations_hours=(),
        bootstrap_resamples=200,
    )
    out1 = run_resumable_simulation_benchmark(
        cfg,
        eval_dir=tmp_path,
        run_multiday=False,
        run_forecast_assisted_exp=False,
    )
    assert len(out1["raw_df"]) == 2
    assert len(out1["paired_df"]) == 1
    assert bool(out1["paired_df"].iloc[0]["fingerprints_matched"]) is True
    assert json.loads((tmp_path / "benchmark_run_manifest.json").read_text(encoding="utf-8"))["completed_individual_runs_count"] == 2

    # Resume with additional seed 102 -> appends only seed 102 cleanly
    cfg2 = cfg.model_copy(update={"main_seeds": (101, 102)})
    out2 = run_resumable_simulation_benchmark(
        cfg2,
        eval_dir=tmp_path,
        run_multiday=False,
        run_forecast_assisted_exp=False,
    )
    assert len(out2["raw_df"]) == 4
    assert len(out2["paired_df"]) == 2
    assert sorted(out2["paired_df"]["seed"].tolist()) == [101, 102]
    assert all(out2["paired_df"]["fingerprints_matched"].tolist())
    assert out2["statistical_results"]["max_queue_conservation_error_mins"] < 0.5
