"""Runnable examples for all OR-Tools optimizers, baseline, and independent validator."""

from __future__ import annotations

import json
from typing import Any

from intelligence.integration.examples.common_fixtures import build_sample_optimization_bundle
from intelligence.optimization.bed_optimizer import optimize_bed_allocation
from intelligence.optimization.emergency_optimizer import optimize_emergency_resources
from intelligence.optimization.equipment_optimizer import optimize_equipment_allocation
from intelligence.optimization.resource_optimizer import (
    optimize_hospital_resources,
    run_rule_based_baseline,
)
from intelligence.optimization.staff_optimizer import optimize_staff_allocation
from intelligence.optimization.validation import validate_optimization_result


def run_optimization_examples() -> dict[str, Any]:
    """Run bed, staff, equipment, emergency, multi-resource, baseline, and validation."""
    snap, policy, bed_reqs, shift_reqs, eq_reqs, emg_reqs, t0 = build_sample_optimization_bundle()

    bed_res = optimize_bed_allocation(snap, bed_reqs, policy, reference_time=t0)
    staff_res = optimize_staff_allocation(snap, shift_reqs, policy, reference_time=t0)
    eq_res = optimize_equipment_allocation(snap, eq_reqs, policy, reference_time=t0)
    emg_res = optimize_emergency_resources(snap, emg_reqs, policy, reference_time=t0)

    multi_res = optimize_hospital_resources(
        "multi_resource",
        snap,
        policy=policy,
        bed_requests=bed_reqs,
        staff_shifts=shift_reqs,
        equipment_requests=eq_reqs,
        emergency_requests=emg_reqs,
        reference_time=t0,
    )
    baseline_res = run_rule_based_baseline(
        "multi_resource",
        snap,
        policy=policy,
        bed_requests=bed_reqs,
        staff_shifts=shift_reqs,
        equipment_requests=eq_reqs,
        emergency_requests=emg_reqs,
        reference_time=t0,
    )
    # Also include an explicit qualification-blocked emergency bundle diagnostic example
    blocked_snap = snap.model_copy(deep=True)
    for s in blocked_snap.staff:
        if s.employee_code == "NUR-ER-01":
            s.qualifications = ["triage"]  # lacks required 'acls'
    emg_blocked_res = optimize_emergency_resources(blocked_snap, emg_reqs, policy, reference_time=t0)
    revalidation_violations = validate_optimization_result(
        multi_res,
        snap,
        policy=policy,
        bed_requests=bed_reqs,
        staff_shifts=shift_reqs,
        equipment_requests=eq_reqs,
        emergency_requests=emg_reqs,
        reference_time=t0,
    )

    outputs = {
        "bed_optimization": bed_res.model_dump(mode="json"),
        "staff_optimization": staff_res.model_dump(mode="json"),
        "equipment_optimization": eq_res.model_dump(mode="json"),
        "emergency_optimization": emg_res.model_dump(mode="json"),
        "emergency_qualification_blocked_diagnostic": emg_blocked_res.model_dump(mode="json"),
        "multi_resource_optimization": multi_res.model_dump(mode="json"),
        "rule_based_baseline": baseline_res.model_dump(mode="json"),
        "independent_revalidation_violations_count": len(revalidation_violations),
    }
    json.dumps(outputs, allow_nan=False)
    return outputs


if __name__ == "__main__":
    print(json.dumps(run_optimization_examples(), indent=2))
