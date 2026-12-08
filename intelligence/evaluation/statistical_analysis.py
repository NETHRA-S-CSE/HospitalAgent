"""Reusable evaluation metrics, paired improvement math, and bootstrap CIs."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def compute_mae(y_true: Sequence[float], y_pred: Sequence[float]) -> float | None:
    """Compute Mean Absolute Error cleanly; return None for empty arrays."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if yt.size == 0 or yt.size != yp.size:
        return None
    return float(np.mean(np.abs(yt - yp)))


def compute_rmse(y_true: Sequence[float], y_pred: Sequence[float]) -> float | None:
    """Compute Root Mean Squared Error cleanly; return None for empty arrays."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if yt.size == 0 or yt.size != yp.size:
        return None
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def compute_wape(y_true: Sequence[float], y_pred: Sequence[float]) -> float | None:
    """Compute Weighted Absolute Percentage Error; return None when sum(|y_true|) == 0."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if yt.size == 0 or yt.size != yp.size:
        return None
    denom = float(np.sum(np.abs(yt)))
    if denom <= 0.0:
        return None
    return float(np.sum(np.abs(yt - yp)) / denom)


def compute_r2(y_true: Sequence[float], y_pred: Sequence[float]) -> float | None:
    """Compute coefficient of determination R²; return None if variance is zero."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if yt.size == 0 or yt.size != yp.size:
        return None
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    if ss_tot <= 0.0:
        return None
    ss_res = float(np.sum((yt - yp) ** 2))
    return float(1.0 - ss_res / ss_tot)


def compute_event_classification_metrics(
    y_true_events: Sequence[bool | int],
    y_pred_events: Sequence[bool | int],
) -> dict[str, float | int | None]:
    """Compute precision, recall, F1, and false-negative rate with safe zero-denominator nulls."""
    yt = np.asarray(y_true_events, dtype=bool)
    yp = np.asarray(y_pred_events, dtype=bool)
    tp = int(np.sum(yt & yp))
    fp = int(np.sum((~yt) & yp))
    fn = int(np.sum(yt & (~yp)))
    tn = int(np.sum((~yt) & (~yp)))

    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else None
    recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else None
    fnr = round(fn / (tp + fn), 4) if (tp + fn) > 0 else None
    f1 = (
        round(2.0 * precision * recall / (precision + recall), 4)
        if precision is not None and recall is not None and (precision + recall) > 0.0
        else (0.0 if (precision is not None and recall is not None) else None)
    )
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_negative_rate": fnr,
    }


def compute_percentage_point_change(
    baseline_rate: float | None,
    optimized_rate: float | None,
    *,
    is_fraction: bool = True,
) -> float | None:
    """Compute percentage-point delta: optimized_pct - baseline_pct."""
    if baseline_rate is None or optimized_rate is None:
        return None
    scale = 100.0 if is_fraction else 1.0
    return round((float(optimized_rate) - float(baseline_rate)) * scale, 4)


def compute_relative_reduction_pct(baseline: float | None, optimized: float | None) -> float | None:
    """For lower-is-better metrics: ((baseline - optimized) / baseline) * 100."""
    if baseline is None or optimized is None or abs(float(baseline)) <= 1e-12:
        return None
    return round(((float(baseline) - float(optimized)) / float(baseline)) * 100.0, 4)


def compute_relative_increase_pct(baseline: float | None, optimized: float | None) -> float | None:
    """For higher-is-better metrics: ((optimized - baseline) / baseline) * 100."""
    if baseline is None or optimized is None or abs(float(baseline)) <= 1e-12:
        return None
    return round(((float(optimized) - float(baseline)) / float(baseline)) * 100.0, 4)


def describe_sample(values: Sequence[float]) -> dict[str, float | int | None]:
    """Compute non-parametric and parametric sample statistics without concealing variance."""
    arr = np.asarray([float(v) for v in values], dtype=float)
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "median": None, "min": None, "max": None, "iqr": None}
    q25, q75 = np.percentile(arr, [25.0, 75.0])
    return {
        "n": n,
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr, ddof=1 if n > 1 else 0)), 4),
        "median": round(float(np.median(arr)), 4),
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
        "iqr": round(float(q75 - q25), 4),
    }


def paired_bootstrap_ci(
    differences: Sequence[float],
    *,
    bootstrap_resamples: int = 2000,
    bootstrap_seed: int = 2026,
    confidence_level: float = 0.95,
) -> tuple[float | None, float | None]:
    """Compute reproducible percentile bootstrap CI for the paired mean difference."""
    arr = np.asarray([float(v) for v in differences], dtype=float)
    n = arr.size
    if n == 0:
        return None, None
    if n == 1:
        val = round(float(arr[0]), 4)
        return val, val

    rng = np.random.default_rng(int(bootstrap_seed))
    idx = rng.integers(0, n, size=(int(bootstrap_resamples), n))
    boot_means = np.mean(arr[idx], axis=1)
    alpha = (1.0 - float(confidence_level)) * 0.5 * 100.0
    low, high = np.percentile(boot_means, [alpha, 100.0 - alpha])
    return round(float(low), 4), round(float(high), 4)


def summarize_paired_metric(
    baseline_values: Sequence[float | None],
    optimized_values: Sequence[float | None],
    *,
    higher_is_better: bool = True,
    is_rate_fraction: bool = False,
    bootstrap_resamples: int = 2000,
    bootstrap_seed: int = 2026,
) -> dict[str, Any]:
    """Summarize paired seed runs keeping missing/undefined values explicit."""
    valid_pairs = [
        (float(b), float(o))
        for b, o in zip(baseline_values, optimized_values)
        if b is not None and o is not None
    ]
    missing_count = len(list(zip(baseline_values, optimized_values))) - len(valid_pairs)
    if not valid_pairs:
        return {
            "n_completed_pairs": 0,
            "n_missing_pairs": missing_count,
            "baseline": describe_sample([]),
            "optimized": describe_sample([]),
            "paired_diff_opt_minus_base": describe_sample([]),
            "ci_95_mean_diff_low": None,
            "ci_95_mean_diff_high": None,
            "relative_improvement_pct": None,
            "percentage_point_change": None,
        }

    b_arr = [p[0] for p in valid_pairs]
    o_arr = [p[1] for p in valid_pairs]
    diffs = [o - b for b, o in valid_pairs]
    ci_low, ci_high = paired_bootstrap_ci(
        diffs,
        bootstrap_resamples=bootstrap_resamples,
        bootstrap_seed=bootstrap_seed,
    )
    b_mean = float(np.mean(b_arr))
    o_mean = float(np.mean(o_arr))

    rel_pct = (
        compute_relative_increase_pct(b_mean, o_mean)
        if higher_is_better
        else compute_relative_reduction_pct(b_mean, o_mean)
    )
    pp_change = (
        compute_percentage_point_change(b_mean, o_mean, is_fraction=True)
        if is_rate_fraction
        else None
    )

    return {
        "n_completed_pairs": len(valid_pairs),
        "n_missing_pairs": missing_count,
        "baseline": describe_sample(b_arr),
        "optimized": describe_sample(o_arr),
        "paired_diff_opt_minus_base": describe_sample(diffs),
        "ci_95_mean_diff_low": ci_low,
        "ci_95_mean_diff_high": ci_high,
        "relative_improvement_pct": rel_pct,
        "percentage_point_change": pp_change,
    }
