"""Automated tests for SQLite workflow checkpointing."""

import pytest

from pydantic import ValidationError

from agents.checkpoint_manager import open_checkpointer

from agents.checkpoint_workflow import (
    build_checkpoint_workflow,
)


@pytest.fixture
def database_path(tmp_path):

    return tmp_path / "test_checkpoints.sqlite"


@pytest.fixture
def hospital_event():

    return {
        "department": "ICU",
        "total_beds": 20,
        "occupied_beds": 18,
        "additional_admissions": 5,
    }


@pytest.fixture
def second_event():

    return {
        "department": "ICU",
        "total_beds": 20,
        "occupied_beds": 19,
        "additional_admissions": 4,
    }


def thread_config(thread_id):

    return {
        "configurable": {
            "thread_id": thread_id
        }
    }


def test_database_creation(database_path):

    with open_checkpointer(database_path):

        assert database_path.exists()

    assert database_path.stat().st_size > 0


def test_nested_database_directory(tmp_path):

    path = (
        tmp_path
        / "nested"
        / "checkpoints"
        / "test.sqlite"
    )

    with open_checkpointer(path):

        assert path.exists()

    assert path.parent.exists()


def test_initial_workflow_execution(
    database_path,
    hospital_event,
):

    with open_checkpointer(database_path) as saver:

        graph = build_checkpoint_workflow(saver)

        result = graph.invoke(
            hospital_event,
            config=thread_config("thread-1"),
        )

        assert result["event_count"] == 1
        assert result["available_beds"] == 2
        assert result["occupancy_rate"] == 90.0
        assert result["projected_shortage"] == 3

        assert result["status"] == (
            "shortage_detected"
        )

        assert len(result["event_history"]) == 1


def test_state_persistence_after_reopening(
    database_path,
    hospital_event,
):

    config = thread_config("persistent-thread")

    with open_checkpointer(database_path) as saver:

        graph = build_checkpoint_workflow(saver)

        original = graph.invoke(
            hospital_event,
            config=config,
        )

    with open_checkpointer(database_path) as saver:

        graph = build_checkpoint_workflow(saver)

        recovered = graph.get_state(config)

        assert recovered.values == original
        assert recovered.values["event_count"] == 1
        assert recovered.values["projected_shortage"] == 3


def test_continue_existing_thread(
    database_path,
    hospital_event,
    second_event,
):

    config = thread_config("continued-thread")

    with open_checkpointer(database_path) as saver:

        graph = build_checkpoint_workflow(saver)

        graph.invoke(
            hospital_event,
            config=config,
        )

    with open_checkpointer(database_path) as saver:

        graph = build_checkpoint_workflow(saver)

        result = graph.invoke(
            second_event,
            config=config,
        )

        assert result["event_count"] == 2
        assert result["available_beds"] == 1
        assert result["occupancy_rate"] == 95.0
        assert result["projected_shortage"] == 3

        assert len(result["event_history"]) == 2


def test_event_history_preserved(
    database_path,
    hospital_event,
    second_event,
):

    config = thread_config("history-thread")

    with open_checkpointer(database_path) as saver:

        graph = build_checkpoint_workflow(saver)

        graph.invoke(
            hospital_event,
            config=config,
        )

        result = graph.invoke(
            second_event,
            config=config,
        )

        history = result["event_history"]

        assert history[0]["event_number"] == 1
        assert history[0]["occupied_beds"] == 18
        assert history[0]["available_beds"] == 2

        assert history[1]["event_number"] == 2
        assert history[1]["occupied_beds"] == 19
        assert history[1]["available_beds"] == 1


def test_thread_isolation(
    database_path,
    hospital_event,
    second_event,
):

    first_config = thread_config("first-thread")
    second_config = thread_config("second-thread")

    with open_checkpointer(database_path) as saver:

        graph = build_checkpoint_workflow(saver)

        graph.invoke(
            hospital_event,
            config=first_config,
        )

        graph.invoke(
            second_event,
            config=first_config,
        )

        graph.invoke(
            hospital_event,
            config=second_config,
        )

        first = graph.get_state(first_config).values

        second = graph.get_state(second_config).values

        assert first["event_count"] == 2
        assert second["event_count"] == 1

        assert first["occupied_beds"] == 19
        assert second["occupied_beds"] == 18

        assert len(first["event_history"]) == 2
        assert len(second["event_history"]) == 1


def test_unknown_thread_has_no_state(
    database_path,
):

    with open_checkpointer(database_path) as saver:

        graph = build_checkpoint_workflow(saver)

        snapshot = graph.get_state(
            thread_config("unknown-thread")
        )

        assert not snapshot.values


def test_checkpoint_history_growth(
    database_path,
    hospital_event,
    second_event,
):

    config = thread_config("checkpoint-history")

    with open_checkpointer(database_path) as saver:

        graph = build_checkpoint_workflow(saver)

        graph.invoke(
            hospital_event,
            config=config,
        )

        first_history = list(
            graph.get_state_history(config)
        )

        graph.invoke(
            second_event,
            config=config,
        )

        second_history = list(
            graph.get_state_history(config)
        )

        assert len(first_history) > 0

        assert len(second_history) > len(
            first_history
        )


def test_completed_workflow_has_no_pending_nodes(
    database_path,
    hospital_event,
):

    config = thread_config("completed-thread")

    with open_checkpointer(database_path) as saver:

        graph = build_checkpoint_workflow(saver)

        graph.invoke(
            hospital_event,
            config=config,
        )

        snapshot = graph.get_state(config)

        assert not snapshot.next


def test_invalid_event_rejected(
    database_path,
    hospital_event,
):

    hospital_event["occupied_beds"] = 25

    config = thread_config("invalid-thread")

    with open_checkpointer(database_path) as saver:

        graph = build_checkpoint_workflow(saver)

        with pytest.raises(ValidationError):

            graph.invoke(
                hospital_event,
                config=config,
            )

        snapshot = graph.get_state(config)

        assert snapshot.values.get(
            "event_count", 0
        ) == 0

        assert not snapshot.values.get(
            "event_history", []
        )


def test_no_shortage_event(
    database_path,
    hospital_event,
):

    hospital_event["occupied_beds"] = 10

    with open_checkpointer(database_path) as saver:

        graph = build_checkpoint_workflow(saver)

        result = graph.invoke(
            hospital_event,
            config=thread_config("normal-thread"),
        )

        assert result["available_beds"] == 10
        assert result["projected_shortage"] == 0

        assert result["status"] == (
            "no_projected_shortage"
        )

        assert result["event_count"] == 1


def test_internal_state_cannot_be_injected(
    database_path,
    hospital_event,
):

    hospital_event["event_count"] = 999

    hospital_event["event_history"] = [
        {"event_number": 999}
    ]

    with open_checkpointer(database_path) as saver:

        graph = build_checkpoint_workflow(saver)

        result = graph.invoke(
            hospital_event,
            config=thread_config("injection-thread"),
        )

        assert result["event_count"] == 1

        assert len(result["event_history"]) == 1

        assert result["event_history"][0][
            "event_number"
        ] == 1
