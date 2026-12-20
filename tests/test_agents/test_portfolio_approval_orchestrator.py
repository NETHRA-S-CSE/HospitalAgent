"""Orchestrator opt-in, independent invocations and review races."""

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from unittest.mock import Mock, patch

import pytest

from agents.core.approval_models import fresh
from agents.core.exceptions import ApprovalRequiredError
from agents.core.models import utc_now
from agents.demo_negotiation import build_case
from agents.demo_portfolio_review import decision_for, negotiation
from agents.orchestrator import HospitalOrchestrator


@pytest.mark.parametrize("scenario", ["central", "resolved", "emergency", "inventory_exact", "staff_adjacent"])
def test_one_request_no_side_effects(scenario):
    app, origin = negotiation(scenario)
    before = origin.model_dump_json()
    with (patch.object(app, "run", side_effect=AssertionError),
          patch.object(app, "negotiate", side_effect=AssertionError),
          patch("agents.llm.get_llm", side_effect=AssertionError),
          patch("sqlite3.connect", side_effect=AssertionError),
          patch("socket.create_connection", side_effect=AssertionError)):
        pending = app.prepare_approval(origin)
        request = pending.request
        candidate = next(c for c in origin.context.candidates if c.candidate_id == request.candidate_id)
        assert request.portfolio.candidate == candidate and request.portfolio.requirements == origin.context.requirements
        assert request.plan_refs == tuple(p.plan_id for p in candidate.plans)
        assert len(request.plan_refs) == 2
        assert request.portfolio.action.alternatives == (["AA"] if scenario == "resolved" else [])
        assert request.evidence_refs == origin.context.evidence_refs
        if scenario == "emergency":
            assert origin.analysis.completed_agents == ["emergency_agent"] and len(request.evidence_refs) == 1
        if scenario == "central":
            assert {r.unit for r in request.portfolio.requirements} == {"person", "bed"}
        assert len(request.resource_refs) == (1 if scenario in ("inventory_exact", "staff_adjacent") else 2)
        result = app.apply_approval_decision(pending, decision_for(pending, "approved"))
    assert result.origin.model_dump_json() == before == origin.model_dump_json()
    assert not result.origin.analysis.proposals and result.origin.approval_status == "not_requested"
    result.request.portfolio.action.constraints.clear()
    assert pending.request.portfolio.action.constraints and origin.model_dump_json() == before


def test_only_current_instance_and_pending_version():
    app, origin = negotiation()
    pending = app.prepare_approval(origin)
    other = HospitalOrchestrator(bed_agent=Mock(), staff_agent=Mock(), emergency_agent=Mock())
    provider = Mock()
    with pytest.raises(ApprovalRequiredError):
        other.apply_approval_decision(pending, provider=provider)
    newer = app.apply_approval_decision(pending)
    with pytest.raises(ApprovalRequiredError):
        app.apply_approval_decision(pending, provider=provider)
    provider.retrieve.assert_not_called()
    assert app.apply_approval_decision(newer, decision_for(newer, "rejected")).status == "rejected"


def test_concurrent_conflicting_responses_have_one_winner():
    app, origin = negotiation()
    pending = app.prepare_approval(origin)

    def submit(status):
        try:
            result = app.apply_approval_decision(pending, decision_for(pending, status))
            return result.approval_status
        except ApprovalRequiredError:
            return "blocked"

    with ThreadPoolExecutor(max_workers=2) as pool:
        states = list(pool.map(submit, ("approved", "rejected")))
    assert states.count("blocked") == 1 and set(states) & {"approved", "rejected"}


def test_concurrent_independent_origins():
    app, first = negotiation("central")
    _, second = negotiation("emergency")

    def check(origin):
        pending = app.prepare_approval(origin)
        return app.apply_approval_decision(pending, decision_for(pending, "approved"))

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(check, [first, second, first, second]))
    assert len({r.request.request_id for r in results}) == 4
    assert len({r.handoff.workflow_id for r in results}) == 2
    assert all(r.handoff.workflow_id == r.origin.analysis.workflow_id for r in results)


def test_provider_receives_detached_request():
    app, origin = negotiation()
    pending = app.prepare_approval(origin)

    def respond(request):
        request.portfolio.action.resource_references.clear()
        return decision_for(pending, "approved")

    provider = Mock()
    provider.retrieve.side_effect = respond
    result = app.apply_approval_decision(pending, provider=provider)
    provider.retrieve.assert_called_once()
    assert result.request == pending.request and result.handoff.resource_refs == pending.request.resource_refs


def test_decision_id_reuse_across_requests():
    app, origin = negotiation()
    first, second = app.prepare_approval(origin), app.prepare_approval(origin)
    record = decision_for(first, "rejected")
    app.apply_approval_decision(first, record)
    changed = dict(decision_for(second, "approved"), decision_id=record["decision_id"])
    with pytest.raises(ValueError):
        app.apply_approval_decision(second, changed)
    assert app.apply_approval_decision(second, decision_for(second, "rejected")).status == "rejected"


def test_exact_start_excludes_review_even_with_fresh_origin():
    app, analysis, ctx, provider = build_case("central")
    start = utc_now() + timedelta(minutes=2)
    for row in ctx["requirements"] + ctx["resources"]:
        row["start"] = start
    origin = app.negotiate(analysis, ctx, provider)
    assert fresh(origin, start - timedelta(microseconds=1))
    assert not fresh(origin, start)


def test_invalid_origin_cannot_request_review():
    app, origin = negotiation("partial")
    altered = origin.recommendation.model_copy(update={"candidate_id": "A", "outcome": "compatible_hypothetical"})
    with pytest.raises(ValueError):
        app.prepare_approval(origin.model_copy(update={"recommendation": altered}))
