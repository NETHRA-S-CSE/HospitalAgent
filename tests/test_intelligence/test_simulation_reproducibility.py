"""Reproducibility, shared exogenous trace, and state isolation tests (STEP 11)."""

from intelligence.simulation.scenarios import compare_allocation_strategies


def test_seed_reproducibility_and_identical_exogenous_trace_between_strategies() -> None:
    """Identical random seeds yield exact identical metrics (excluding wall time) & event counts."""
    c1 = compare_allocation_strategies(
        "emergency_surge",
        duration_hours=24.0,
        random_seed=42,
        verify_reproducibility=True,
    )
    c2 = compare_allocation_strategies(
        "emergency_surge",
        duration_hours=24.0,
        random_seed=42,
        verify_reproducibility=False,
    )

    assert c1.reproducibility_verified is True
    assert c1.exogenous_trace_fingerprint == c2.exogenous_trace_fingerprint
    assert c1.initial_snapshot_fingerprint == c2.initial_snapshot_fingerprint
    assert c1.rule_based_result.exogenous_trace_fingerprint == c1.optimized_result.exogenous_trace_fingerprint
    assert c1.rule_based_result.metrics.total_incoming_requests == c1.optimized_result.metrics.total_incoming_requests

    m1 = c1.optimized_result.metrics.without_timing()
    m2 = c2.optimized_result.metrics.without_timing()
    assert m1 == m2
    assert c1.optimized_result.event_summary == c2.optimized_result.event_summary


def test_different_seed_produces_distinct_exogenous_trace() -> None:
    """Changing random seed produces a different deterministic exogenous arrival sequence."""
    c_42 = compare_allocation_strategies("normal_operations", duration_hours=12.0, random_seed=42)
    c_99 = compare_allocation_strategies("normal_operations", duration_hours=12.0, random_seed=99)
    assert c_42.exogenous_trace_fingerprint != c_99.exogenous_trace_fingerprint
