"""Explicit portfolio conflicts, scope and coverage."""

from copy import deepcopy
from datetime import timedelta

import pytest
from pydantic import ValidationError

from agents.core.negotiation_models import NegotiationContext
from agents.demo_negotiation import build_case, run_scenario


@pytest.fixture(scope="module")
def reference():
    return build_case("no_conflict")[2]


@pytest.fixture
def context(reference):
    return deepcopy(reference)


@pytest.mark.parametrize("bad", [-1, True, False, 1.5, float("nan"), float("inf"), "1"])
@pytest.mark.parametrize("target", ["required", "capacity", "claim"])
def test_strict_numbers(context, bad, target):
    if target == "required":
        context["requirements"][0]["quantity"] = bad
    elif target == "capacity":
        context["resources"][0]["capacity"] = bad
    else:
        context["candidates"][0]["plans"][0]["claims"][0]["quantity"] = bad
    with pytest.raises(ValidationError):
        NegotiationContext.model_validate(context)


@pytest.mark.parametrize("case", [
    "resource_id", "candidate_id", "plan_id", "claim_id", "requirement_id", "evidence", "unit",
    "category", "unknown", "excess", "scenario", "snapshot", "resource_snapshot", "kind",
    "missing_start", "missing_end", "missing_time", "naive", "reversed", "safety", "extra",
    "wrong_coverage", "invented", "invented_eligibility", "missing_capacity",
])
def test_catalog_rejection(context, case):
    c = context["candidates"][0]
    a, b = c["plans"]
    claim = a["claims"][0]
    item = context["resources"][0]
    req = context["requirements"][0]
    if case == "resource_id":
        item["resource_id"] = "demo-B"
    elif case == "candidate_id":
        context["candidates"].append(deepcopy(c))
    elif case == "plan_id":
        b["plan_id"] = a["plan_id"]
    elif case == "claim_id":
        b["claims"][0]["claim_id"] = claim["claim_id"]
    elif case == "requirement_id":
        req["requirement_id"] = "need-1"
    elif case == "evidence":
        context["evidence_refs"] *= 2
    elif case == "unit":
        claim["unit"] = "minutes"
    elif case == "category":
        item["category"] = "different"
    elif case == "unknown":
        claim["resource_id"] = "other"
    elif case == "excess":
        claim["quantity"] = 2
    elif case == "scenario":
        c["scenario_id"] = "elsewhere"
    elif case == "snapshot":
        c["snapshot_id"] = "other"
    elif case == "resource_snapshot":
        item["snapshot_id"] = "other"
    elif case == "kind":
        req["kind"] = "ambulance"
    elif case == "missing_start":
        del req["start"]
    elif case == "missing_end":
        del item["end"]
    elif case == "missing_time":
        del context["observed_at"]
    elif case == "naive":
        req["start"] = req["start"].replace(tzinfo=None)
    elif case == "reversed":
        req["start"] = req["end"]
    elif case == "safety":
        context["synthetic_only"] = 1
    elif case == "extra":
        c["priority_score"] = 100
    elif case == "wrong_coverage":
        c["fulfillment"] = "partial"
    elif case == "invented":
        claim["requirement_id"] = "invented"
    elif case == "invented_eligibility":
        item["eligible_for"].append("fake")
    else:
        del item["capacity"]
    with pytest.raises(ValidationError):
        NegotiationContext.model_validate(context)


@pytest.mark.parametrize("scenario,reason,count", [
    ("no_conflict", "explicit_checks_passed", 1), ("staff_adjacent", "explicit_checks_passed", 1),
    ("inventory_exact", "explicit_checks_passed", 1), ("resolved", "explicit_checks_passed", 2),
    ("infeasible", "provider_infeasible", 2), ("unranked", "unranked_alternatives", 1),
    ("missing_candidates", "missing_candidates", 0), ("missing_transfer", "missing_constraints", 1),
    ("aggregate_only", "missing_requirements", 0), ("stale_candidate", "invalid_response", 1),
    ("repeated", "repeated_candidate", 2), ("limit", "alternative_limit", 3),
    ("provider_failure", "provider_unavailable", 1), ("partial", "partial_review", 1),
    ("wrong_scenario", "invalid_response", 1), ("zero", "zero_scope_analysis_unresolved", 0),
    ("no_new_information", "no_new_information", 2), ("missing_policy", "policy_unavailable", 0),
])
def test_termination(scenario, reason, count):
    row = run_scenario(scenario)
    assert row["reason"] == reason and row["round_count"] == count
    assert row["human_review"] is True
    assert row["approval_status"] == "not_requested" and not row["simulation_available"]
    assert not row["executable"] and not row["execution_performed"] and not row["optimization_performed"]
    assert row["resource_change_requires_approval"] and row["backend_revalidation_required"]
    if reason == "explicit_checks_passed":
        assert row["outcome"] == "compatible_hypothetical" and row["candidate_id"]
    else:
        assert row["candidate_id"] is None
    if scenario == "unranked":
        options = row["rounds"][0]["candidates"]
        assert [o["candidate_id"] for o in options] == ["AB", "AC"]
        assert all(not o["conflicts"] for o in options)


@pytest.mark.parametrize("name,code", [
    ("duplicate_bed", "bed_overlap"), ("internal", "bed_overlap"), ("ventilator", "equipment_overlap"),
    ("staff_overlap", "staff_overlap"), ("inventory_conflict", "inventory_capacity"),
])
def test_explicit_conflict(name, code):
    result = run_scenario(name)
    assert result["outcome"] == "unresolved_conflict"
    conflict, = result["rounds"][0]["candidates"][0]["conflicts"]
    assert conflict["code"] == code and len(conflict["claim_ids"]) == 2
    assert conflict["scope"] == ("internal" if name == "internal" else "cross_plan")


@pytest.mark.parametrize("status", ["reserved", "maintenance", "unavailable", "occupied", "in_use"])
def test_status_blocks_plan(status):
    app, analysis, ctx, provider = build_case("no_conflict")
    ctx["resources"][0]["status"] = status
    result = app.negotiate(analysis, ctx, provider)
    assert result.rounds[0].assessments[0].conflicts[0].code == "unavailable"
    assert result.recommendation.candidate_id is None


@pytest.mark.parametrize("change,code", [
    ({"department": "MED", "transfer_allowed": False, "donor_protected": True}, "transfer_denied"),
    ({"department": "MED", "transfer_allowed": True}, "donor_unprotected"),
    ({"eligible_for": []}, "ineligible"), ({"eligible_for": None}, "missing_eligibility"),
])
def test_constraints(change, code):
    app, analysis, ctx, provider = build_case("no_conflict")
    ctx["resources"][0].update(change)
    result = app.negotiate(analysis, ctx, provider)
    assert result.rounds[0].assessments[0].conflicts[0].code == code
    assert result.recommendation.candidate_id is None


def test_no_rest_inference():
    app, analysis, ctx, provider = build_case("staff_adjacent")
    ctx["candidates"][0]["staff_schedule_verified"] = None
    result = app.negotiate(analysis, ctx, provider)
    assert result.recommendation.reason == "missing_constraints"


def test_divisible_units_and_no_automatic_replenishment():
    app, analysis, ctx, provider = build_case("inventory_conflict")
    for k in ("start", "end"):
        ctx["requirements"][1][k] += timedelta(hours=1)
    result = app.negotiate(analysis, ctx, provider)
    assert result.rounds[0].assessments[0].conflicts[0].code == "inventory_capacity"
    ctx["resources"][0]["unit"] = "bags"
    with pytest.raises(ValidationError):
        app.negotiate(analysis, ctx, provider)


@pytest.mark.parametrize("mode,reason", [("strict", "partial_disallowed"), ("partial_review", "partial_review")])
def test_partial(mode, reason):
    app, analysis, ctx, provider = build_case("partial")
    ctx["policy"]["mode"] = mode
    result = app.negotiate(analysis, ctx, provider)
    assert result.recommendation.reason == reason and result.recommendation.candidate_id is None
    rows = result.rounds[0].assessments[0].proposed_coverage
    assert [(r.requested, r.covered, r.remaining) for r in rows] == [(1, 1, 0), (1, 0, 1)]
