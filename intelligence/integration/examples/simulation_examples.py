"""Runnable examples for SimPy digital twin simulation and what-if scenario comparisons."""

from __future__ import annotations

import json
from typing import Any

from intelligence.simulation.digital_twin import run_hospital_simulation
from intelligence.simulation.scenario_config import get_scenario_config
from intelligence.simulation.scenarios import (
    compare_allocation_strategies,
    run_scenario,
    run_what_if_analysis,
)
from intelligence.simulation.schemas import SimulationConfig


def run_simulation_examples() -> dict[str, Any]:
    """Run direct digital twin execution, named scenario, paired comparison, and what-if."""
    scen_normal = get_scenario_config("normal_operations", duration_hours=4.0)
    direct_res = run_hospital_simulation(
        SimulationConfig(
            scenario_name="normal_operations",
            duration_hours=4.0,
            random_seed=42,
            allocation_strategy="optimized",
        ),
        scen_normal,
    )
    quick_res = run_scenario("bed_shortage", duration_hours=4.0, random_seed=42)
    paired_comp = compare_allocation_strategies(
        "emergency_surge",
        duration_hours=4.0,
        random_seed=42,
        verify_reproducibility=True,
    )
    what_if = run_what_if_analysis(
        ["emergency_surge", "capacity_expansion"],
        duration_hours=4.0,
        random_seed=42,
    )

    outputs = {
        "direct_simulation_metrics": direct_res.metrics.model_dump(mode="json"),
        "bed_shortage_4h_summary": {
            "admitted_patients": quick_res.metrics.admitted_patients,
            "total_incoming_requests": quick_res.metrics.total_incoming_requests,
            "admission_fulfillment_rate": quick_res.metrics.admission_fulfillment_rate,
            "time_weighted_bed_utilization_pct": quick_res.metrics.time_weighted_bed_utilization_pct,
        },
        "paired_emergency_surge_4h": {
            "reproducibility_verified": paired_comp.reproducibility_verified,
            "comparison_summary": paired_comp.comparison_summary,
        },
        "what_if_4h_summaries": {
            name: comp.comparison_summary
            for name, comp in what_if["scenarios"].items()
        },
    }
    json.dumps(outputs, allow_nan=False)
    return outputs


if __name__ == "__main__":
    print(json.dumps(run_simulation_examples(), indent=2))
