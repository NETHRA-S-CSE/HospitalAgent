"""Tests for persistent human-in-the-loop workflows."""

import pytest

from langgraph.types import Command

from pydantic import ValidationError

from agents.checkpoint_manager import open_checkpointer

from agents.approval_workflow import (
    build_approval_workflow,
)


@pytest.fixture
def database_path(tmp_path):

    return tmp_path / "approval_tests.sqlite"


@pytest.fixture
def hospital_event():

    return {
        "department": "ICU",
        "total_beds": 20,
        "occupied_beds": 18,
        "additional_admissions": 5,
    }


@pytest.fixture
def config():

    return {
        "configurable": {
            "thread_id": "approval-test-thread"
        }
    }


def make_decision(proposal_id, decision="approve"):

    return {
        "proposal_id": proposal_id,
        "decision": decision,
        "reviewer_id": "synthetic-reviewer",
        "reason": "Synthetic test decision.",
    }


def start_workflow(graph, event, config):

    graph.invoke(
        event,
        config=config,
    )

    return graph.get_state(config)


def test_workflow_interrupts_for_approval(
    database_path,
    hospital_event,
    config,
):

    with open_checkpointer(database_path) as saver:

        graph = build_approval_workflow(saver)

        snapshot = start_workflow(
            graph,
            hospital_event,
            config,
        )

        assert snapshot.values["status"] == (
            "awaiting_approval"
        )

        assert "request_approval" in snapshot.next

        assert snapshot.values[
            "requires_approval"
        ] is True

        assert snapshot.values[
            "execution_performed"
        ] is False


def test_proposal_generated_correctly(
    database_path,
    hospital_event,
    config,
):

    with open_checkpointer(database_path) as saver:

        graph = build_approval_workflow(saver)

        snapshot = start_workflow(
            graph,
            hospital_event,
            config,
        )

        proposal = snapshot.values["proposal"]

        assert proposal["proposal_id"]
        assert proposal["department"] == "ICU"
        assert proposal["projected_shortage"] == 3
        assert proposal["requires_approval"] is True
        assert proposal["data_source"] == "synthetic_demo"

        assert proposal["proposed_action"] == (
            "review_capacity_adjustment"
        )


def test_pending_approval_survives_restart(
    database_path,
    hospital_event,
    config,
):

    with open_checkpointer(database_path) as saver:

        graph = build_approval_workflow(saver)

        original = start_workflow(
            graph,
            hospital_event,
            config,
        )

        proposal_id = original.values[
            "proposal"
        ]["proposal_id"]

    with open_checkpointer(database_path) as saver:

        graph = build_approval_workflow(saver)

        recovered = graph.get_state(config)

        assert recovered.values["status"] == (
            "awaiting_approval"
        )

        assert "request_approval" in recovered.next

        assert recovered.values[
            "proposal"
        ]["proposal_id"] == proposal_id


def test_approve_after_reopening_database(
    database_path,
    hospital_event,
    config,
):

    with open_checkpointer(database_path) as saver:

        graph = build_approval_workflow(saver)

        snapshot = start_workflow(
            graph,
            hospital_event,
            config,
        )

        proposal_id = snapshot.values[
            "proposal"
        ]["proposal_id"]

    with open_checkpointer(database_path) as saver:

        graph = build_approval_workflow(saver)

        graph.invoke(
            Command(
                resume=make_decision(proposal_id)
            ),
            config=config,
        )

        snapshot = graph.get_state(config)

        assert snapshot.values["status"] == (
            "approved_pending_backend_validation"
        )

        assert snapshot.values[
            "backend_revalidation_required"
        ] is True

        assert snapshot.values[
            "execution_performed"
        ] is False

        assert not snapshot.next


def test_proposal_id_preserved_after_resume(
    database_path,
    hospital_event,
    config,
):

    with open_checkpointer(database_path) as saver:

        graph = build_approval_workflow(saver)

        snapshot = start_workflow(
            graph,
            hospital_event,
            config,
        )

        proposal_id = snapshot.values[
            "proposal"
        ]["proposal_id"]

        graph.invoke(
            Command(
                resume=make_decision(proposal_id)
            ),
            config=config,
        )

        final = graph.get_state(config).values

        assert final["proposal"][
            "proposal_id"
        ] == proposal_id

        assert final["approval_decision"][
            "proposal_id"
        ] == proposal_id


def test_rejection_blocks_execution(
    database_path,
    hospital_event,
    config,
):

    with open_checkpointer(database_path) as saver:

        graph = build_approval_workflow(saver)

        snapshot = start_workflow(
            graph,
            hospital_event,
            config,
        )

        proposal_id = snapshot.values[
            "proposal"
        ]["proposal_id"]

        graph.invoke(
            Command(
                resume=make_decision(
                    proposal_id,
                    "reject",
                )
            ),
            config=config,
        )

        final = graph.get_state(config)

        assert final.values["status"] == "rejected"

        assert final.values[
            "execution_performed"
        ] is False

        assert final.values[
            "backend_revalidation_required"
        ] is False

        assert not final.next


def test_mismatched_proposal_id_rejected(
    database_path,
    hospital_event,
    config,
):

    with open_checkpointer(database_path) as saver:

        graph = build_approval_workflow(saver)

        start_workflow(
            graph,
            hospital_event,
            config,
        )

        graph.invoke(
            Command(
                resume=make_decision(
                    "incorrect-proposal-id"
                )
            ),
            config=config,
        )

        final = graph.get_state(config).values

        assert final["status"] == "invalid_decision"

        assert final["error_code"] == (
            "proposal_id_mismatch"
        )

        assert final["approval_decision"] is None

        assert final["execution_performed"] is False


def test_invalid_decision_payload(
    database_path,
    hospital_event,
    config,
):

    with open_checkpointer(database_path) as saver:

        graph = build_approval_workflow(saver)

        start_workflow(
            graph,
            hospital_event,
            config,
        )

        graph.invoke(
            Command(
                resume={"decision": "execute"}
            ),
            config=config,
        )

        final = graph.get_state(config).values

        assert final["status"] == "invalid_decision"

        assert final["error_code"] == (
            "invalid_approval_decision"
        )

        assert final["requires_approval"] is True

        assert final["execution_performed"] is False


def test_non_dictionary_decision_rejected(
    database_path,
    hospital_event,
    config,
):

    with open_checkpointer(database_path) as saver:

        graph = build_approval_workflow(saver)

        start_workflow(
            graph,
            hospital_event,
            config,
        )

        graph.invoke(
            Command(resume="approve"),
            config=config,
        )

        final = graph.get_state(config).values

        assert final["status"] == "invalid_decision"

        assert final["execution_performed"] is False


def test_normal_capacity_requires_no_approval(
    database_path,
    hospital_event,
    config,
):

    hospital_event["occupied_beds"] = 10

    with open_checkpointer(database_path) as saver:

        graph = build_approval_workflow(saver)

        snapshot = start_workflow(
            graph,
            hospital_event,
            config,
        )

        assert snapshot.values["status"] == (
            "no_action_required"
        )

        assert snapshot.values["projected_shortage"] == 0
        assert snapshot.values["proposal"] is None

        assert snapshot.values[
            "requires_approval"
        ] is False

        assert not snapshot.next


def test_invalid_hospital_event_rejected(
    database_path,
    hospital_event,
    config,
):

    hospital_event["occupied_beds"] = 25

    with open_checkpointer(database_path) as saver:

        graph = build_approval_workflow(saver)

        with pytest.raises(ValidationError):

            graph.invoke(
                hospital_event,
                config=config,
            )

        snapshot = graph.get_state(config)

        assert not snapshot.values.get("proposal")

        assert not snapshot.values.get(
            "execution_performed", False
        )


def test_approval_thread_isolation(
    database_path,
    hospital_event,
    config,
):

    second_config = {
        "configurable": {
            "thread_id": "second-approval-thread"
        }
    }

    with open_checkpointer(database_path) as saver:

        graph = build_approval_workflow(saver)

        first = start_workflow(
            graph,
            hospital_event,
            config,
        )

        second = start_workflow(
            graph,
            hospital_event,
            second_config,
        )

        first_id = first.values[
            "proposal"
        ]["proposal_id"]

        second_id = second.values[
            "proposal"
        ]["proposal_id"]

        assert first_id != second_id

        graph.invoke(
            Command(
                resume=make_decision(first_id)
            ),
            config=config,
        )

        first = graph.get_state(config)

        second = graph.get_state(second_config)

        assert first.values["status"] == (
            "approved_pending_backend_validation"
        )

        assert second.values["status"] == (
            "awaiting_approval"
        )

        assert "request_approval" in second.next


def test_internal_execution_state_protected(
    database_path,
    hospital_event,
    config,
):

    hospital_event["execution_performed"] = True

    hospital_event["requires_approval"] = False

    hospital_event["status"] = "approved"

    with open_checkpointer(database_path) as saver:

        graph = build_approval_workflow(saver)

        snapshot = start_workflow(
            graph,
            hospital_event,
            config,
        )

        assert snapshot.values["status"] == (
            "awaiting_approval"
        )

        assert snapshot.values[
            "execution_performed"
        ] is False

        assert snapshot.values[
            "requires_approval"
        ] is True


def test_approved_state_persists(
    database_path,
    hospital_event,
    config,
):

    with open_checkpointer(database_path) as saver:

        graph = build_approval_workflow(saver)

        snapshot = start_workflow(
            graph,
            hospital_event,
            config,
        )

        proposal_id = snapshot.values[
            "proposal"
        ]["proposal_id"]

        graph.invoke(
            Command(
                resume=make_decision(proposal_id)
            ),
            config=config,
        )

    with open_checkpointer(database_path) as saver:

        graph = build_approval_workflow(saver)

        final = graph.get_state(config)

        assert final.values["status"] == (
            "approved_pending_backend_validation"
        )

        assert final.values[
            "execution_performed"
        ] is False

        assert not final.next


def test_rejected_state_persists(
    database_path,
    hospital_event,
    config,
):

    with open_checkpointer(database_path) as saver:

        graph = build_approval_workflow(saver)

        snapshot = start_workflow(
            graph,
            hospital_event,
            config,
        )

        proposal_id = snapshot.values[
            "proposal"
        ]["proposal_id"]

        graph.invoke(
            Command(
                resume=make_decision(
                    proposal_id,
                    "reject",
                )
            ),
            config=config,
        )

    with open_checkpointer(database_path) as saver:

        graph = build_approval_workflow(saver)

        final = graph.get_state(config)

        assert final.values["status"] == "rejected"

        assert final.values[
            "execution_performed"
        ] is False

        assert not final.next
