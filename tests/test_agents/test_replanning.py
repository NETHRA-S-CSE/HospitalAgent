"""Replanning policy and history across independent application instances."""

from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest

from agents.demo_negotiation import build_case
from agents.demo_portfolio_review import decision_for, negotiation
from agents.demo_replanning import Inputs, SCENARIOS, feedback, reopen, run_scenario, start
from agents.replanning import AttemptLimit, Conflict, meaning
from agents.workflow_store import WorkflowStore


@pytest.mark.parametrize("case", SCENARIOS)
def test_replanning_scenarios(case):
    result = run_scenario(case)
    assert result["synthetic_only"] and not result["executable"] and not result["execution_performed"]


def test_split_claims_mean_same_portfolio():
    app, analysis, context, provider = build_case("inventory_exact")
    before = app.prepare_approval(app.negotiate(analysis, context, provider)).request
    claims = context["candidates"][0]["plans"][0]["claims"]
    claims[0]["quantity"] = 2
    claims.append(dict(claims[0], quantity=1, claim_id="second-half"))
    _, _, _, provider = build_case("inventory_exact")
    after = app.prepare_approval(app.negotiate(analysis, context, provider)).request
    assert meaning(before) == meaning(after)


def test_unrelated_context(tmp_path):
    flow, row = start(tmp_path / "local")
    _, _, context, mock = build_case("central")
    with patch.object(Inputs, "plan", return_value=(context, mock)):
        result = flow.replan(feedback(row), Inputs())
    assert result.outcome == "insufficient_evidence"


@pytest.mark.parametrize("change", [
    {"reason": "execute"}, {"source": "backend"}, {"trigger_id": " "}, {"parent": "other"},
    {"reason": "expired"}, {"reason": "backend_failure"}, {"reason": "rejected"}, {"extra": "data"},
])
def test_invalid_feedback(tmp_path, change):
    flow, row = start(tmp_path / "local")
    with pytest.raises(ValueError):
        flow.replan(feedback(row).model_copy(update=change), Inputs())
    assert flow.recover(row.root) == row


def test_replay_trigger(tmp_path):
    path = tmp_path / "local"
    flow, row = start(path)
    trigger = feedback(row)
    result = flow.replan(trigger, Inputs("missing"))
    for submitted in (trigger, trigger.model_copy(update={"parent": result.record_id})):
        with pytest.raises(Conflict):
            reopen(path).replan(submitted, Inputs())
    assert flow.recover(row.root) == result


def test_concurrent_last_attempt(tmp_path):
    path = tmp_path / "local"
    app, origin = negotiation()
    flow = app.durable(WorkflowStore(path, limit=1))
    row = flow.prepare(origin)

    def invoke(_):
        other = app.durable(WorkflowStore(path, limit=1))
        try:
            return other.replan(feedback(row), Inputs("missing"))
        except Conflict:
            return None

    with ThreadPoolExecutor(2) as pool:
        results = list(filter(None, pool.map(invoke, range(2))))
    assert len(results) == 1 and results[0].attempts == 1
    with pytest.raises(AttemptLimit):
        flow.replan(feedback(results[0]), Inputs())
    with pytest.raises(ValueError):
        WorkflowStore(path, limit=3)


def test_interruption_fences_worker(tmp_path):
    path = tmp_path / "local"
    flow, row = start(path)
    original = Inputs.plan

    def interrupt(inputs, analysis):
        other = reopen(path)
        other.abandon(other.recover(row.root))
        return original(inputs, analysis)

    with patch.object(Inputs, "plan", interrupt), pytest.raises(Conflict):
        flow.replan(feedback(row), Inputs())
    assert flow.recover(row.root).outcome == "interrupted"


def test_fresh_decision_after_replan(tmp_path):
    path = tmp_path / "local"
    flow, row = start(path)
    new = flow.replan(feedback(row), Inputs())
    result = reopen(path).decide(new, decision_for(new.review, "approved"))
    assert result.review.handoff.request_id == new.review.request.request_id
    assert flow.history(row.root)[0] == row


def test_expiry_during_planning(tmp_path):
    from datetime import timedelta
    from agents.core.models import utc_now

    flow, row = start(tmp_path / "local")
    clock = [None]

    def expire(_):
        clock[0] = utc_now() + timedelta(minutes=6)
        return None

    with patch("agents.replanning.utc_now", side_effect=lambda: clock[0] or utc_now()), \
            patch.object(Inputs, "plan", side_effect=expire):
        result = flow.replan(feedback(row), Inputs())
        assert result.outcome == "insufficient_evidence" and result.analysis is None


def test_unknown_trigger_root(tmp_path):
    flow, row = start(tmp_path / "local")
    with pytest.raises(Conflict):
        flow.replan(feedback(row).model_copy(update={"root": "unknown"}), Inputs())
    assert flow.recover(row.root) == row


def test_missing_planning_pair(tmp_path):
    flow, row = start(tmp_path / "local")
    with patch.object(Inputs, "plan", return_value=()):
        result = flow.replan(feedback(row), Inputs())
    assert result.outcome == "insufficient_evidence"


def test_preparation_of_replacement_cannot_fork_history(tmp_path):
    flow, row = start(tmp_path / "local")
    current = flow.replan(feedback(row), Inputs())
    with pytest.raises(Conflict):
        flow.prepare(current.review.origin)
    assert flow.recover(row.root) == current


def test_stale_request_stops_before_analysis(tmp_path):
    flow, row = start(tmp_path / "local")
    request = Inputs().request()
    with patch.object(Inputs, "request", return_value=request), patch.object(flow.app, "run", side_effect=AssertionError):
        assert flow.replan(feedback(row), Inputs()).outcome == "insufficient_evidence"


def test_before_replacement_preparation(tmp_path):
    flow, row = start(tmp_path / "local")
    with patch("agents.replanning.ApprovalWorkflow.prepare", side_effect=RuntimeError), pytest.raises(RuntimeError):
        flow.replan(feedback(row), Inputs())
    assert flow.recover(row.root).outcome == "recovery_required"

# Stage 14G final gate


@pytest.mark.parametrize("reason", ["expired", "backend_failure", "resource_change", "rejected"])
def test_reserved_attempt_blocks_all_feedback(tmp_path, reason):
    path = tmp_path / "local"
    flow, row = start(path)
    with patch.object(Inputs, "request", side_effect=RuntimeError), pytest.raises(RuntimeError):
        flow.replan(feedback(row), Inputs())
    other = reopen(path)
    reserved = other.recover(row.root)
    with pytest.raises(Conflict):
        other.replan(feedback(reserved, reason), Inputs())
    assert other.recover(row.root) == reserved and reserved.attempts == 1
    closed = other.abandon(reserved)
    assert flow.replan(feedback(closed), Inputs("missing")).attempts == 2


def backend_resources(analysis):
    from agents.core.orchestrator_models import OrchestratorResult

    data = analysis.model_dump(mode="json")
    for agent in data["agent_results"]:
        agent["snapshot"]["data_source"] = "backend"
        agent["assessment"]["resource_data_source"] = "backend"
    for snapshot in data["bed_snapshots"]:
        snapshot["data_source"] = "backend"
    return OrchestratorResult.model_validate(data)


@pytest.mark.parametrize("case", ["sufficient", "resource_check"])
def test_backend_resource_result_stops_without_success(tmp_path, case):
    path = tmp_path / "local"
    _, row = start(path, case == "sufficient")
    service = reopen(path, case)
    run = service.app.run

    def injected(request):
        result = backend_resources(run(request))
        assert result.disposition == ("no_action_needed" if case == "sufficient" else "further_planning_required")
        return result

    with patch.object(service.app, "run", injected), patch.object(Inputs, "plan", side_effect=AssertionError):
        final = service.replan(feedback(row), Inputs(case))
    assert final.outcome == "insufficient_evidence" and not final.review and not final.analysis
    assert service.recover(row.root) == final


def test_mixed_initial_evidence(tmp_path):
    app, origin = negotiation()
    altered = origin.model_copy(update={"analysis": backend_resources(origin.analysis)})
    service = app.durable(WorkflowStore(tmp_path / "local"))
    with pytest.raises(ValueError):
        service.prepare(altered)
    with pytest.raises(KeyError):
        service.recover(origin.analysis.workflow_id)


@pytest.mark.parametrize("change", ["candidate", "requirements", "resources", "plans", "split", "clock"])
def test_equivalent_inventory_portfolio(change):
    from datetime import timedelta
    from agents.tools.negotiation_provider import MockPlanningProvider

    app, analysis, context, provider = build_case("inventory_exact")
    first = app.prepare_approval(app.negotiate(analysis, context, provider)).request
    option = context["candidates"][0]
    plans = option["plans"]
    if change == "candidate":
        option["candidate_id"] = "renamed"
    elif change == "requirements":
        context["requirements"].reverse()
        for need in context["requirements"]:
            need["requirement_id"] += "-new"
        for asset in context["resources"]:
            asset["eligible_for"] = [key + "-new" for key in asset["eligible_for"]]
        for plan in plans:
            plan["claims"][0]["requirement_id"] += "-new"
    elif change == "resources":
        context["resources"].reverse()
        for asset in context["resources"]:
            asset["resource_id"] += "-new"
        for plan in plans:
            plan["claims"][0]["resource_id"] += "-new"
    elif change == "plans":
        plans.reverse()
    elif change == "clock":
        for item in context["requirements"] + context["resources"]:
            item["start"] += timedelta(hours=1)
            item["end"] += timedelta(hours=1)
    else:
        original = context["requirements"][0]
        original["quantity"] = 2
        context["requirements"].append(dict(original, requirement_id="extra", quantity=1))
        for asset in context["resources"]:
            asset["eligible_for"] = list(asset["eligible_for"]) + ["extra"]
        claim = plans[0]["claims"][0]
        claim["quantity"] = 2
        plans[0]["claims"].append(dict(claim, requirement_id="extra", quantity=1, claim_id="extra-claim"))
    mock = MockPlanningProvider([(option["candidate_id"],)])
    second = app.prepare_approval(app.negotiate(analysis, context, mock)).request
    assert meaning(first) == meaning(second)


def test_zero_only_group_cannot_reopen_unchanged_portfolio(tmp_path):
    flow, row = start(tmp_path / "local")
    original = Inputs.plan

    def add_zero(inputs, analysis):
        context, provider = original(inputs, analysis)
        context["requirements"].append(dict(context["requirements"][1], requirement_id="extra-zero",
                                            category="doctor", quantity=0))
        return context, provider

    with patch.object(Inputs, "plan", add_zero):
        result = flow.replan(feedback(row), Inputs("central"))
    assert result.outcome == "no_change" and not result.review
    assert flow.recover(row.root) == result
