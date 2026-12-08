# HospitalAgent — Evaluation & Statistical Benchmarking Suite (STEP 12)

> **Synthetic Prototype Notice:** All evaluation datasets, simulation scenarios, optimization benchmarks, and confidence intervals are generated strictly from synthetic data (`is_clinically_validated=False`, `synthetic_only=True`). End-to-end human recommendation acceptance and agent negotiation metrics are **pending team integration evaluation** with Members 1 and 3.

---

## 1. Package Modules

- [`benchmark_config.py`](benchmark_config.py) — Frozen `BenchmarkConfig` protocol (`exploratory_seed=42`, `main_seeds=101..110`, `multiday_seeds=101..103`, `bootstrap_resamples=2000`, `bootstrap_seed=2026`), environment/CPU/dependency provenance capture, and strict JSON serialization (`allow_nan=False`).
- [`statistical_analysis.py`](statistical_analysis.py) — Exact MAE/RMSE/WAPE/R², safe event classification metrics, percentage-point & relative improvement formulas, non-parametric sample stats (`IQR`, median, min/max), and reproducible paired percentile bootstrap confidence intervals.
- [`forecast_benchmark.py`](forecast_benchmark.py) — Cross-domain held-out audit (`bed`, `admission`, `staff`, `inventory`) confirming chronological non-overlapping splits, train-only fit, validation-only selection, postprocessing parity, undefined zero-denominator handling, and missing standalone waiting-time ML model disclosure.
- [`optimization_benchmark.py`](optimization_benchmark.py) — Scenarios A–J re-verification, mathematical audit of lexicographic scaling in `ObjectiveWeightsConfig`, and synthetic scalability benchmarking (`N = 10, 25, 50, 100, 200` requests × `3` repeats).
- [`simulation_benchmark.py`](simulation_benchmark.py) — Checkpointed/resumable runner across `200` main 24h runs (`10` scenarios × `10` seeds × `2` strategies) + multi-day (`72h`, `168h`) runs + forecast-assisted comparison + identical-boundary latency audit + queue-time conservation check.
- [`benchmark_runner.py`](benchmark_runner.py) — End-to-end orchestrator producing CSVs, JSONs, and publication Matplotlib plots in `intelligence/evaluation/plots/`.
- [`report_generator.py`](report_generator.py) — Produces [`final_evaluation_report.md`](final_evaluation_report.md), [`research_findings.md`](research_findings.md), and [`limitations.md`](limitations.md).
- [`run_benchmark.py`](run_benchmark.py) — CLI entrypoint (`python -m intelligence.evaluation.run_benchmark`).

---

## 2. Reproducing All Artifacts

```powershell
# Run full STEP 12 benchmark (forecast audit, scalability N=10..200, 200 24h runs, 72h & 168h, plots, reports)
.venv\Scripts\python.exe -m intelligence.evaluation.run_benchmark

# Run full Member 2 Pytest regression suite
.venv\Scripts\python.exe -m pytest tests/test_intelligence/ -v --durations=10

# Run STEP 13 post-fix evaluation benchmarks (writes strictly to intelligence/evaluation/post_fix/)
.venv\Scripts\python.exe -m intelligence.evaluation.post_fix_benchmark --phase targeted
.venv\Scripts\python.exe -m intelligence.evaluation.post_fix_benchmark --phase full
```

Previous STEP 6–12 reports and raw results in `intelligence/evaluation/` are preserved unmodified; STEP 13 remediations, before/after comparisons, and post-fix plots live under `intelligence/evaluation/post_fix/` (`bug_fix_report.md`, `corrected_evaluation_report.md`, `remaining_limitations.md`).
