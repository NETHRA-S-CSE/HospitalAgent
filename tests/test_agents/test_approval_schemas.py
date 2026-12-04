"""Validation tests for internal approval schemas."""

import pytest

from pydantic import ValidationError

from agents.approval_schemas import (
    ApprovalProposal,
    ApprovalDecision,
)


@pytest.fixture
def proposal_data():

    return {
        "proposal_id": "proposal-001",
        "department": "ICU",
        "projected_shortage": 3,
        "proposed_action": "review_capacity_adjustment",
        "rationale": "Synthetic ICU shortage.",
        "constraints": [
            "Verify resource availability."
        ],
    }


@pytest.fixture
def decision_data():

    return {
        "proposal_id": "proposal-001",
        "decision": "approve",
        "reviewer_id": "synthetic-reviewer",
        "reason": "Approved for backend review.",
    }


def test_valid_proposal(proposal_data):

    proposal = ApprovalProposal(**proposal_data)

    assert proposal.projected_shortage == 3
    assert proposal.requires_approval is True
    assert proposal.data_source == "synthetic_demo"


def test_zero_shortage_proposal_rejected(proposal_data):

    proposal_data["projected_shortage"] = 0

    with pytest.raises(ValidationError):

        ApprovalProposal(**proposal_data)


def test_unsupported_proposed_action(proposal_data):

    proposal_data["proposed_action"] = (
        "automatically_modify_capacity"
    )

    with pytest.raises(ValidationError):

        ApprovalProposal(**proposal_data)


def test_approval_requirement_cannot_be_disabled(
    proposal_data,
):

    proposal_data["requires_approval"] = False

    with pytest.raises(ValidationError):

        ApprovalProposal(**proposal_data)


def test_valid_approval_decision(decision_data):

    decision = ApprovalDecision(**decision_data)

    assert decision.decision == "approve"


def test_valid_rejection_decision(decision_data):

    decision_data["decision"] = "reject"

    decision = ApprovalDecision(**decision_data)

    assert decision.decision == "reject"


def test_invalid_decision_type(decision_data):

    decision_data["decision"] = "execute"

    with pytest.raises(ValidationError):

        ApprovalDecision(**decision_data)


def test_empty_reviewer_id(decision_data):

    decision_data["reviewer_id"] = "   "

    with pytest.raises(ValidationError):

        ApprovalDecision(**decision_data)


def test_empty_decision_reason(decision_data):

    decision_data["reason"] = ""

    with pytest.raises(ValidationError):

        ApprovalDecision(**decision_data)


def test_excessively_long_reason(decision_data):

    decision_data["reason"] = "x" * 501

    with pytest.raises(ValidationError):

        ApprovalDecision(**decision_data)


def test_missing_proposal_id(decision_data):

    del decision_data["proposal_id"]

    with pytest.raises(ValidationError):

        ApprovalDecision(**decision_data)


def test_unexpected_execution_field(decision_data):

    decision_data["execution_performed"] = True

    with pytest.raises(ValidationError):

        ApprovalDecision(**decision_data)
