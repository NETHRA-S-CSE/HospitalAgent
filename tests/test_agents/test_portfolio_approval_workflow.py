"""Two-phase transition boundaries and controlled clocks."""

from datetime import timedelta
from unittest.mock import Mock, patch

import pytest

from agents.core.approval_models import Decision
from agents.core.approval_result import ApprovalResult
from agents.core.exceptions import ApprovalRequiredError, ProviderUnavailableError
from agents.core.models import utc_now
from agents.demo_portfolio_review import BLOCKED, decision_for, delayed, negotiation
from agents.tools.approval_provider import MockDecisionProvider


@pytest.fixture
def pending():
    app, origin = negotiation()
    return app, app.prepare_approval(origin)


@pytest.mark.parametrize("scenario", [*BLOCKED.values(), "mixed", "provider_failure", "sufficient"])
def test_no_request(scenario):
    app, origin = negotiation(scenario)
    result = app.prepare_approval(origin)
    assert result.request is result.handoff is result.decision is None
    assert result.approval_status == "not_requested" and result.status == origin.analysis.status
    assert result.human_review == origin.recommendation.human_review
    if scenario in ("sufficient", "zero"):
        assert result.human_review == (scenario == "zero")
    assert result.origin.analysis.findings == origin.analysis.findings
    with pytest.raises(ApprovalRequiredError):
        app.apply_approval_decision(result)


@pytest.mark.parametrize("status,expected", [
    ("approved", "approved_pending_backend_validation"), ("rejected", "rejected"),
    ("pending", "awaiting_approval"),
])
def test_explicit_record(pending, status, expected):
    app, review = pending
    assert review.approval_status == "pending" and review.status == "awaiting_approval"
    data = Decision.model_validate(decision_for(review, status))
    result = app.apply_approval_decision(review.model_dump(mode="json"), data)
    assert result.status == expected and result.approval_status == status
    assert result.decision == data and result.request == review.request
    assert result.synthetic_only and result.hypothetical and not result.executable
    assert not result.execution_performed and not result.optimization_performed
    assert result.resource_change_requires_approval and result.backend_revalidation_required
    if status == "approved":
        handoff = result.handoff
        assert handoff.authenticated_authorization_required and handoff.atomic_execution_required
        assert handoff.decision_id == data.decision_id and handoff.proposal_digest == data.proposal_digest
        assert handoff.plan_refs == review.request.plan_refs and handoff.resource_refs == review.request.resource_refs
    else:
        assert result.handoff is None
    with delayed():
        assert ApprovalResult.model_validate_json(result.model_dump_json()) == result
        assert ApprovalResult.model_validate(review) == review


@pytest.mark.parametrize("first", ["approved", "rejected"])
@pytest.mark.parametrize("second", ["approved", "rejected", "pending", None])
def test_terminal_rejects_all_replays(pending, first, second):
    app, review = pending
    data = decision_for(review, first)
    terminal = app.apply_approval_decision(review, data)
    next_data = data if first == second else decision_for(review, second) if second else None
    for state in (terminal, review, review.model_dump()):
        with pytest.raises(ApprovalRequiredError):
            app.apply_approval_decision(state, next_data)
    assert terminal.approval_status == first


@pytest.mark.parametrize("field", ["workflow_id", "candidate_id", "request_id", "proposal_digest", "request_digest",
                                   "recorded_at", "padding", "bytes", "candidate_padding"])
def test_wrong_binding(pending, field):
    app, review = pending
    data = decision_for(review, "approved")
    if field == "padding":
        data["proposal_digest"] = " " + data["proposal_digest"]
    elif field == "candidate_padding":
        data["candidate_id"] += " "
    elif field == "bytes":
        data["status"] = b"approved"
    elif field == "recorded_at":
        data[field] = review.request.created_at - timedelta(seconds=1)
    else:
        data[field] = "wrong"
    result = app.apply_approval_decision(review, data)
    assert result.error == "invalid_decision" and result.approval_status == "pending"
    assert result.handoff is None and result.decision is None


def test_backdated_after_pending(pending):
    app, review = pending
    older = decision_for(review, "approved")
    older["recorded_at"] = review.request.created_at
    newer = app.apply_approval_decision(review, decision_for(review, "pending"))
    result = app.apply_approval_decision(newer, older)
    assert result.error == "invalid_decision" and result.approval_status == "pending"


def test_replay_new_request_and_reviewer_retry(pending):
    app, review = pending
    second = app.prepare_approval(review.origin)
    assert second.request.request_id != review.request.request_id
    data = decision_for(review, "approved")
    invalid = app.apply_approval_decision(second, data)
    assert invalid.error == "invalid_decision" and invalid.approval_status == "pending"
    assert app.apply_approval_decision(invalid, decision_for(invalid, "rejected")).status == "rejected"


@pytest.mark.parametrize("failure", [TimeoutError, ProviderUnavailableError, ConnectionError, RuntimeError, ValueError])
def test_expected_outages_only(pending, failure):
    app, review = pending
    provider = Mock()
    provider.retrieve.side_effect = failure("PRIVATE")
    if failure in (RuntimeError, ValueError):
        with pytest.raises(failure, match="PRIVATE"):
            app.apply_approval_decision(review, provider=provider)
    else:
        result = app.apply_approval_decision(review, provider=provider)
        assert result.error == "provider_unavailable" and result.approval_status == "pending"
        assert "PRIVATE" not in result.model_dump_json()
    provider.retrieve.assert_called_once()


@pytest.mark.parametrize("response", [None, {"private": "PRIVATE"}, False, ["approved"]])
def test_missing_and_invalid_responses(pending, response):
    app, review = pending
    result = app.apply_approval_decision(review, provider=MockDecisionProvider(response))
    assert result.approval_status == "pending" and result.request == review.request
    assert result.error == ("missing_response" if response is None else "invalid_decision")
    assert "PRIVATE" not in result.model_dump_json()


def test_no_provider_by_default(pending):
    app, review = pending
    result = app.apply_approval_decision(review)
    assert result.status == "awaiting_approval" and result.error is result.decision is None
    assert result.request == review.request
    with pytest.raises(ValueError):
        app.apply_approval_decision(result, decision_for(result, "approved"), provider=Mock())


@pytest.mark.parametrize("boundary", [0, 1, 2])
def test_preparation_expiry(boundary):
    app, origin = negotiation()
    current = utc_now()
    times = iter([current] * boundary + [current + timedelta(minutes=6)] * 3)
    with delayed(), patch("agents.approval.utc_now", side_effect=lambda: next(times)):
        result = app.prepare_approval(origin)
    assert result.approval_status == "not_requested" and result.request is None
    assert result.reason == "refresh_and_review" and result.human_review


@pytest.mark.parametrize("boundary", [0, 1, 2])
def test_decision_expiry(pending, boundary):
    app, review = pending
    data = decision_for(review, "approved")
    now = utc_now()
    times = iter([now] * boundary + [now + timedelta(minutes=6)] * 3)
    with delayed(), patch("agents.approval.utc_now", side_effect=lambda: next(times)):
        result = app.apply_approval_decision(review, provider=MockDecisionProvider(data))
    assert result.approval_status == "pending" and result.request == review.request
    assert result.reason == "refresh_and_review" and result.handoff is result.decision is None


def test_historical_rejection(pending):
    app, review = pending
    with delayed() as at:
        record = decision_for(review, "rejected")
        record["recorded_at"] = at
        result = app.apply_approval_decision(review, record)
        assert result.status == "rejected" and result.handoff is None and not result.execution_performed
        assert result.request == review.request


def test_submitted_payload_is_not_silently_normalized(pending):
    app, review = pending
    raw = review.model_dump()
    raw["request"]["portfolio"]["candidate"]["plans"][0]["claims"][0]["resource_id"] += " "
    with pytest.raises(ValueError):
        app.apply_approval_decision(raw, decision_for(review, "approved"))


@pytest.mark.parametrize("via_provider", [False, True])
def test_nonstandard_decision_mapping(pending, via_provider):
    from types import MappingProxyType

    app, review = pending
    data = decision_for(review, "approved")
    data["status"] = b"approved"
    data["proposal_digest"] = " " + data["proposal_digest"]
    raw = MappingProxyType(data)
    if via_provider:
        provider = Mock()
        provider.retrieve.return_value = raw
        result = app.apply_approval_decision(review, provider=provider)
    else:
        result = app.apply_approval_decision(review, raw)
    assert result.error == "invalid_decision" and result.approval_status == "pending"
    assert result.handoff is None


@pytest.mark.parametrize("field", ["action", "references", "origin", "preparation"])
def test_nested_containers_and_origin_text(pending, field):
    from collections import UserDict, deque

    app, review = pending
    raw = review.model_dump()
    portfolio = raw["request"]["portfolio"]
    action = portfolio["action"]
    if field == "action":
        portfolio["action"] = UserDict(action, requires_approval=1, summary=" " + action["summary"])
    elif field == "references":
        action["resource_references"][0] += " "
        action["resource_references"] = deque(action["resource_references"])
    else:
        raw["origin"]["context"]["candidates"][0]["plans"][0]["claims"][0]["resource_id"] += " "
    with pytest.raises(ValueError):
        if field == "preparation":
            app.prepare_approval(raw["origin"])
        else:
            app.apply_approval_decision(raw, decision_for(review, "approved"))
