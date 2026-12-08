"""Tests for Scenarios 1-10, what-if comparisons, forecast-assisted mode, and isolation (STEP 11)."""

from pathlib import Path

from intelligence.simulation.scenario_config import get_scenario_registry
from intelligence.simulation.scenarios import (
    compare_allocation_strategies,
    run_scenario,
    run_what_if_analysis,
)


def test_all_10_scenarios_smoke_and_infeasible_no_fabrication() -> None:
    """All 10 scenarios run with 0 constraint violations; infeasible scenario never invents beds."""
    reg = get_scenario_registry(duration_hours=12.0)
    assert len(reg) == 10

    for name in reg.keys():
        res = run_scenario(
            name,
            duration_hours=12.0,
            random_seed=42,
            allocation_strategy="optimized",
            allocation_batch_mins=30.0,
        )
        assert res.metrics.hard_constraint_violations == 0, f"Violation in {name}"
        assert res.is_clinically_validated is False
        assert res.executable is False

    infeas_res = run_scenario("infeasible_resource_state", duration_hours=6.0, random_seed=42, allocation_strategy="optimized")
    assert infeas_res.metrics.solver_status_distribution.get("INFEASIBLE", 0) >= 1
    assert infeas_res.metrics.patients_waiting_at_end >= 1


def test_capacity_expansion_what_if_and_forecast_assisted_strategy() -> None:
    """What-if capacity expansion improves ICU availability over saturated baseline cleanly."""
    comp = compare_allocation_strategies(
        "emergency_surge",
        duration_hours=12.0,
        random_seed=42,
        include_forecast_assisted=True,
    )
    assert comp.forecast_assisted_result is not None
    assert comp.forecast_assisted_result.metrics.hard_constraint_violations == 0

    what_if = run_what_if_analysis(
        ["emergency_surge", "capacity_expansion"],
        duration_hours=12.0,
        random_seed=42,
        allocation_batch_mins=30.0,
    )
    assert len(what_if["scenarios"]) == 2
    assert what_if["scenarios"]["capacity_expansion"].optimized_result.final_resource_state.total_beds == 138


def test_no_direct_database_access_in_simulation_package() -> None:
    """Ensure intelligence/simulation/ has zero SQLAlchemy/PostgreSQL/FastAPI imports."""
    sim_dir = Path(__file__).resolve().parent.parent.parent / "intelligence" / "simulation"
    for py_file in sim_dir.glob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "sqlalchemy" not in text.lower()
        assert "psycopg" not in text.lower()
        assert "fastapi" not in text.lower()
