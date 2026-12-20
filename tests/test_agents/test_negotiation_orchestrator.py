"""Live workflow binding, provider replay and result integrity."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import timedelta
from unittest.mock import Mock, patch

import pytest

from agents.core.exceptions import ProviderUnavailableError, StaleResourceDataError
from agents.core.models import utc_now
from agents.core.negotiation_models import fingerprint
from agents.core.negotiation_result import NegotiationResult
from agents.demo_negotiation import build_case
from agents.demo_orchestrator import build_scenario
from agents.negotiation import Negotiator


@pytest.fixture(scope="module")
def example():
    return build_case("central")


@pytest.mark.parametrize("key", ["department", "workflow_id", "request_id", "analysis_digest",
                                  "evidence_refs", "finding_id", "future", "stale", "disabled"])
def test_bound_request(example, key):
    app, analysis, raw, _ = example
    ctx = deepcopy(raw)
    provider = Mock()
    if key == "department":
        ctx["requirements"][0]["department"] = "ER"
    elif key == "finding_id":
        ctx["requirements"][0]["finding_id"] = "unknown"
    elif key == "evidence_refs":
        ctx[key] = ["unknown"]
    elif key == "future":
        ctx["observed_at"] += timedelta(minutes=1)
    elif key == "stale":
        with patch("agents.negotiation.utc_now", return_value=utc_now() + timedelta(minutes=6)):
            with pytest.raises(StaleResourceDataError):
                app.negotiate(analysis, ctx, provider)
        provider.retrieve.assert_not_called()
        return
    elif key == "request_id":
        ctx[key] = analysis.findings[0].evidence_refs[0]
    elif key == "disabled":
        ctx["policy"]["enabled"] = False
        assert app.negotiate(analysis, ctx, provider).recommendation.reason == "policy_unavailable"
        provider.retrieve.assert_not_called()
        return
    else:
        ctx[key] = "other"
    with pytest.raises(ValueError):
        app.negotiate(analysis, ctx, provider)
    provider.retrieve.assert_not_called()


@pytest.mark.parametrize("scenario", ["inventory_exact", "no_conflict"])
def test_consistent_but_unsupported_items(scenario):
    app, analysis, ctx, provider = build_case(scenario)
    for item in ctx["requirements"] + ctx["resources"]:
        if scenario == "inventory_exact":
            item["unit"] = "tubes"
        else:
            item["category"] = "NOT_A_SUPPORTED_WARD"
    if scenario == "inventory_exact":
        for p in ctx["candidates"][0]["plans"]:
            p["claims"][0]["unit"] = "tubes"
    with pytest.raises(ValueError):
        app.negotiate(analysis, ctx, provider)


def test_same_assignment_different_labels():
    app, analysis, ctx, provider = build_case("resolved")
    second = ctx["candidates"][1]
    second["plans"][1]["claims"][0]["resource_id"] = "demo-A"
    second["staff_schedule_verified"] = True
    assert app.negotiate(analysis, ctx, provider).recommendation.reason == "repeated_candidate"


@pytest.mark.parametrize("field", ["run_id", "request_id", "context_digest", "round_index", "snapshot_id",
                                     "scenario_id", "excluded", "requested_at"])
def test_query_replay(example, field):
    app, analysis, ctx, provider = example

    def change(query):
        value = {"round_index": 1, "excluded": ("AB",), "requested_at": utc_now() + timedelta(minutes=1)}
        return provider.retrieve(query).model_copy(update={"query": query.model_copy(
            update={field: value.get(field, "other")})})

    result = app.negotiate(analysis, ctx, Mock(retrieve=change))
    assert result.recommendation.reason == "invalid_response"


@pytest.mark.parametrize("change", [
    {"candidate_ids": ["unknown"]}, {"candidate_ids": ["AB", "AB"]}, {"status": "infeasible"},
    {"candidate_ids": []}, {"source": "intelligence"}, {"executable": True}, {"hypothetical": 1},
    {"generated_at": utc_now() + timedelta(days=1)}, {"unknown": "PRIVATE"},
])
def test_malformed_batch(example, change):
    app, analysis, ctx, provider = example
    bad = Mock(retrieve=lambda query: provider.retrieve(query).model_copy(update=change))
    result = app.negotiate(analysis, ctx, bad)
    assert result.recommendation.reason == "invalid_response"
    assert "PRIVATE" not in result.model_dump_json()


@pytest.mark.parametrize("failure", [TimeoutError, ConnectionError, ProviderUnavailableError, RuntimeError])
def test_provider_failure(example, failure):
    app, analysis, ctx, _ = example
    bad = Mock()
    bad.retrieve.side_effect = failure("PRIVATE")
    if failure == RuntimeError:
        with pytest.raises(RuntimeError):
            app.negotiate(analysis, ctx, bad)
    else:
        result = app.negotiate(analysis, ctx, bad)
        assert result.recommendation.reason == "provider_unavailable"
        assert "PRIVATE" not in result.model_dump_json()
    bad.retrieve.assert_called_once()


def test_missing_and_replayed_response(example):
    app, analysis, ctx, provider = example
    result = app.negotiate(analysis, ctx, provider)
    for value, reason in [(None, "missing_response"), (result.rounds[0].batch, "invalid_response"),
                          ({"private": True}, "invalid_response")]:
        bad = Mock()
        bad.retrieve.return_value = value
        assert app.negotiate(analysis, ctx, bad).recommendation.reason == reason


@pytest.mark.parametrize("boundary", [2, 3, 4])
def test_expiry_after_provider_finalize_and_return(example, boundary):
    app, analysis, ctx, provider = example
    calls = iter(range(10))

    def clock():
        return utc_now() + timedelta(minutes=6 if next(calls) >= boundary else 0)

    with patch("agents.negotiation.utc_now", side_effect=clock):
        with pytest.raises(StaleResourceDataError):
            app.negotiate(analysis, ctx, provider)


@pytest.mark.parametrize("key,value", [
    ("executable", True), ("synthetic_only", 1), ("approval_status", "approved"),
    ("execution_performed", True), ("optimization_performed", True), ("hypothetical", False),
    ("backend_revalidation_required", False), ("resource_change_requires_approval", False),
    ("recommendation.human_review", False), ("recommendation.simulation_available", 0),
    ("rounds.0.assessments.0.proposed_coverage.0.covered", 0), ("context.resources.0.capacity", 2),
    ("analysis.event.description", "changed"), ("traces.0.message", "approve"), ("rounds", []),
])
def test_result_mutation(example, key, value):
    app, analysis, ctx, provider = example
    result = app.negotiate(analysis, ctx, provider)
    target = result
    *path, field = key.split(".")
    for step in path:
        target = target[int(step)] if step.isdigit() else getattr(target, step)
    object.__setattr__(target, field, value)
    with pytest.raises(ValueError):
        NegotiationResult.model_validate(result)


def test_concurrent_runs_isolate_reducers_and_archive(example):
    app, analysis, ctx, provider = example
    before = analysis.model_dump_json(), deepcopy(ctx)
    graph = Negotiator(provider)
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda _: graph.run(analysis, ctx), range(4)))
    assert len({r.run_id for r in results}) == 4
    assert len({r.recommendation for r in results}) == 1
    with patch("agents.core.negotiation_result.utc_now", return_value=utc_now() + timedelta(hours=1)):
        assert NegotiationResult.model_validate_json(results[0].model_dump_json()) == results[0]
    results[0].analysis.findings.clear()
    assert results[1].analysis.findings
    assert before == (analysis.model_dump_json(), ctx)
    assert not analysis.proposals and analysis.disposition == "further_planning_required"


def test_emergency_parent_only():
    app, analysis, ctx, provider = build_case("emergency")
    with patch.object(app._emergency, "run") as run:
        result = app.negotiate(analysis, ctx, provider)
        run.assert_not_called()
    assert result.context.evidence_refs == (analysis.findings[0].finding_id,)
    assert analysis.completed_agents == ["emergency_agent"]
    ctx["requirements"][0]["finding_id"] = analysis.agent_results[0].evidence.bed_result.finding.finding_id
    with pytest.raises(ValueError):
        app.negotiate(analysis, ctx, provider)


def test_flow_capacity_never_satisfies_bed_request():
    app, request = build_scenario("patient_flow_alert")
    analysis = app.run(request)
    _, _, ctx, provider = build_case("no_conflict")
    scope = "synthetic-" + analysis.workflow_id
    ctx.update(workflow_id=analysis.workflow_id, analysis_digest=fingerprint(analysis),
               evidence_refs=[analysis.findings[0].finding_id], scenario_id=scope)
    ctx["candidates"][0]["scenario_id"] = scope
    for req in ctx["requirements"]:
        req["finding_id"] = analysis.findings[0].finding_id
    with pytest.raises(ValueError):
        app.negotiate(analysis, ctx, provider)


def test_independent_resource_snapshot_rejected():
    app, analysis, ctx, provider = build_case("no_conflict")
    other = build_case("no_conflict")[2]
    ctx["resources"][0] = other["resources"][0]
    with pytest.raises(ValueError):
        app.negotiate(analysis, ctx, provider)


def test_mixed_portfolio_preserves_resource_dimensions():
    app, analysis, ctx, provider = build_case("central")
    result = app.negotiate(analysis, ctx, provider)
    assert result.recommendation.candidate_id == "AB"
    assert {r.finding_id for r in result.context.requirements} == set(result.context.evidence_refs)
    assert [r.unit for r in result.rounds[0].assessments[0].proposed_coverage] == ["bed", "person"]


@pytest.mark.parametrize("origin", ["workflow", "finding", "nested", "event", "snapshot", "forecast", "plan"])
def test_catalog_definition_cannot_reuse_origin(example, origin):
    app, analysis, raw, _ = example
    bed = next(r for r in analysis.agent_results if r.agent_name == "bed_agent")
    ids = dict(workflow=analysis.workflow_id, finding=bed.finding.finding_id,
               nested=bed.assessment.assessment_id, event=analysis.event.event_id,
               snapshot=bed.snapshot.snapshot_id, forecast=bed.assessment.forecast_id,
               plan=bed.optimization.optimization_id)
    ctx = deepcopy(raw)
    ctx["candidates"][0]["plans"][0]["claims"][0]["claim_id"] = ids[origin]
    provider = Mock()
    with pytest.raises(ValueError):
        app.negotiate(analysis, ctx, provider)
    provider.retrieve.assert_not_called()


@pytest.mark.parametrize("key", ["request_id", "snapshot_id", "scenario_id", "resource_id",
                                 "requirement_id", "candidate_id", "plan_id", "claim_id"])
def test_definition_namespaces(example, key):
    from agents.core.negotiation_models import NegotiationContext

    _, analysis, raw, _ = example
    ctx = deepcopy(raw)
    plan = ctx["candidates"][0]["plans"][0]
    item = dict(resource_id=ctx["resources"][0], requirement_id=ctx["requirements"][0],
                candidate_id=ctx["candidates"][0], plan_id=plan, claim_id=plan["claims"][0]).get(key, ctx)
    item[key] = analysis.findings[0].finding_id
    with pytest.raises(ValueError):
        NegotiationContext.model_validate(ctx)


@pytest.mark.parametrize("which", ["finding", "asset", "claim", "event", "trace", "prior_trace"])
def test_generated_identity_collisions(example, which):
    app, analysis, raw, provider = example
    ctx = deepcopy(raw)
    if which == "trace":
        ctx["candidates"][0]["plans"][0]["claims"][0]["claim_id"] = "fixed-1"
    value = dict(finding=analysis.findings[0].finding_id, asset="demo-A", claim="AB-claim-0",
                 event=analysis.event.event_id, trace="fixed", prior_trace=analysis.traces[0].trace_id)[which]
    with patch("agents.negotiation.new_id", return_value=value):
        with pytest.raises(ValueError):
            app.negotiate(analysis, ctx, provider)


def test_plan_reference_is_reserved():
    from agents.core.negotiation_models import record_ids

    assert "existing" in set(record_ids({"plan_reference": "existing"}))


@pytest.mark.parametrize("route,demands,outcome,review", [
    ("resource_check", "zero", "no_negotiation_required", True),
    ("sufficient", "zero", "no_negotiation_required", False),
    ("resource_check", "missing", "insufficient_evidence", True),
    ("resource_check", "empty", "insufficient_evidence", True),
    ("mixed", "zero", "insufficient_evidence", True),
    ("provider_failure", "zero", "insufficient_evidence", True),
])
def test_zero_scope_preserves_analysis(route, demands, outcome, review):
    app, request = build_scenario(route)
    analysis = app.run(request)
    before = analysis.model_dump_json()
    provider = Mock()
    requirements = None if demands == "missing" else []
    now = utc_now()
    if demands == "zero":
        requirements.append(dict(requirement_id="need", kind="bed", category="general", unit="bed",
                                 department=analysis.event.department_code, quantity=0,
                                 finding_id=next(f.finding_id for f in analysis.findings
                                                 if f.agent_name == "bed_agent"),
                                 start=now + timedelta(hours=1), end=now + timedelta(hours=2)))
    ctx = dict(workflow_id=analysis.workflow_id, request_id="local", snapshot_id="snapshot",
               scenario_id="synthetic-" + analysis.workflow_id, observed_at=now,
               analysis_digest=fingerprint(analysis), evidence_refs=sorted(f.finding_id for f in analysis.findings),
               requirements=requirements, resources=[], candidates=[], policy=None, synthetic_only=True)
    result = app.negotiate(analysis, ctx, provider)
    assert result.recommendation.outcome == outcome
    assert result.recommendation.human_review is review
    assert result.analysis.model_dump_json() == before == analysis.model_dump_json()
    assert not result.rounds and result.approval_status == "not_requested"
    provider.retrieve.assert_not_called()


@pytest.mark.parametrize("mixed", ["new_valid", "new_conflict", "equivalent"])
def test_repetition_stops_entire_batch(mixed):
    from agents.tools.negotiation_provider import MockPlanningProvider

    app, analysis, ctx, _ = build_case("resolved" if mixed == "new_valid" else "limit")
    ids = ("AA", "AB") if mixed == "new_valid" else ("AA", "BB")
    if mixed == "equivalent":
        option = ctx["candidates"][1]
        for plan in option["plans"]:
            plan["claims"][0]["resource_id"] = "demo-A"
        option["staff_schedule_verified"] = True
        ids = ("BB", "CC")
    result = app.negotiate(analysis, ctx, MockPlanningProvider([("AA",), ids, ("CC",)]))
    assert len(result.rounds) == 2 and result.rounds[1].query.excluded == ("AA",)
    assert result.recommendation.reason == "repeated_candidate"
    assert result.recommendation.candidate_id is None and result.recommendation.human_review
    if mixed == "new_valid":
        assert result.rounds[-1].assessments[-1].disposition == "compatible"


@pytest.mark.parametrize("category", ["ventilator", "patient_monitor", "wheelchair", "infusion_pump", "unknown"])
def test_known_equipment_requires_eligibility(category):
    app, analysis, ctx, provider = build_case("emergency")
    for item in ctx["resources"] + ctx["requirements"]:
        item["category"] = category
    if category == "unknown":
        with pytest.raises(ValueError):
            app.negotiate(analysis, ctx, provider)
        return
    assert app.negotiate(analysis, ctx, provider).recommendation.candidate_id == "AB"
    ctx["resources"][0]["eligible_for"] = None
    assert app.negotiate(analysis, ctx, provider).recommendation.candidate_id is None


def test_emergency_source_reference_is_reserved():
    app, analysis, ctx, provider = build_case("emergency")
    ctx["request_id"] = analysis.agent_results[0].assessment.source_reference
    with pytest.raises(ValueError):
        app.negotiate(analysis, ctx, provider)


def test_run_cannot_reuse_plan_before_retrieval(example):
    app, analysis, ctx, _ = example
    provider = Mock()
    provider.retrieve.return_value = None
    with patch("agents.negotiation.new_id", return_value="AB-plan-0"):
        with pytest.raises(ValueError):
            app.negotiate(analysis, ctx, provider)
    provider.retrieve.assert_not_called()
