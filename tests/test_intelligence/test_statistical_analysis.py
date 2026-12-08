"""Pytest suite for deterministic bootstrap CIs, missing values, and non-parametric summaries (STEP 12)."""

from intelligence.evaluation.statistical_analysis import (
    describe_sample,
    paired_bootstrap_ci,
    summarize_paired_metric,
)


def test_deterministic_bootstrap_ci_and_sample_summary() -> None:
    """Identical bootstrap seed returns identical confidence bounds; known constant diffs stay exact."""
    d = describe_sample([10.0, 20.0, 30.0, 40.0])
    assert d["n"] == 4
    assert d["mean"] == 25.0
    assert d["median"] == 25.0
    assert d["min"] == 10.0
    assert d["max"] == 40.0
    assert d["iqr"] == 15.0

    ci_a = paired_bootstrap_ci([2.0, 4.0, 6.0, 8.0, 10.0], bootstrap_resamples=500, bootstrap_seed=2026)
    ci_b = paired_bootstrap_ci([2.0, 4.0, 6.0, 8.0, 10.0], bootstrap_resamples=500, bootstrap_seed=2026)
    assert ci_a == ci_b
    assert ci_a[0] is not None and ci_a[1] is not None
    assert ci_a[0] <= 6.0 <= ci_a[1]

    # Constant paired diff must have collapsed exact CI [5.0, 5.0]
    assert paired_bootstrap_ci([5.0, 5.0, 5.0, 5.0], bootstrap_resamples=200, bootstrap_seed=2026) == (5.0, 5.0)


def test_missing_metric_and_all_none_handling() -> None:
    """Missing values are skipped cleanly; all-None pairs yield nulls without crashing."""
    res = summarize_paired_metric([100.0, None, 80.0], [90.0, 50.0, 70.0], higher_is_better=False)
    assert res["n_completed_pairs"] == 2
    assert res["n_missing_pairs"] == 1
    assert res["paired_diff_opt_minus_base"]["mean"] == -10.0

    empty_res = summarize_paired_metric([None, None], [10.0, 20.0])
    assert empty_res["n_completed_pairs"] == 0
    assert empty_res["n_missing_pairs"] == 2
    assert empty_res["ci_95_mean_diff_low"] is None
    assert empty_res["relative_improvement_pct"] is None
