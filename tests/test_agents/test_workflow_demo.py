
"""
Tests for the initial LangGraph workflow.

All tests run offline.
"""

import pytest

from agents.workflow_demo import build_demo_workflow


@pytest.fixture
def graph():

    return build_demo_workflow()


def test_shortage_detected(graph):

    result = graph.invoke({
        "department": "ICU",
        "total_beds": 20,
        "occupied_beds": 18,
        "additional_admissions": 5,
    })

    assert result["is_valid"] is True

    assert result["available_beds"] == 2

    assert result["occupancy_rate"] == 90.0

    assert result["projected_shortage"] == 3

    assert result["status"] == "shortage_detected"

    assert result["requires_approval"] is False


def test_no_shortage(graph):

    result = graph.invoke({
        "department": "General Ward",
        "total_beds": 30,
        "occupied_beds": 15,
        "additional_admissions": 5,
    })

    assert result["available_beds"] == 15

    assert result["projected_shortage"] == 0

    assert result["status"] == (
        "no_projected_shortage"
    )


def test_exact_capacity(graph):

    result = graph.invoke({
        "department": "ICU",
        "total_beds": 20,
        "occupied_beds": 18,
        "additional_admissions": 2,
    })

    assert result["projected_shortage"] == 0

    assert result["status"] == (
        "no_projected_shortage"
    )


def test_fully_occupied(graph):

    result = graph.invoke({
        "department": "ICU",
        "total_beds": 20,
        "occupied_beds": 20,
        "additional_admissions": 3,
    })

    assert result["available_beds"] == 0

    assert result["occupancy_rate"] == 100.0

    assert result["projected_shortage"] == 3


def test_zero_admissions(graph):

    result = graph.invoke({
        "department": "ICU",
        "total_beds": 20,
        "occupied_beds": 20,
        "additional_admissions": 0,
    })

    assert result["projected_shortage"] == 0

    assert result["status"] == (
        "no_projected_shortage"
    )


@pytest.mark.parametrize(
    "total, occupied, admissions",
    [
        (0, 0, 5),
        (-20, 10, 5),
        (20, -1, 5),
        (20, 25, 5),
        (20, 10, -5),
    ],
)
def test_invalid_resource_values(
    graph,
    total,
    occupied,
    admissions,
):

    result = graph.invoke({
        "department": "ICU",
        "total_beds": total,
        "occupied_beds": occupied,
        "additional_admissions": admissions,
    })

    assert result["is_valid"] is False

    assert result["status"] == "invalid_input"

    assert result["errors"]

    assert "projected_shortage" not in result


def test_missing_input(graph):

    result = graph.invoke({
        "department": "ICU",
        "total_beds": 20,
    })

    assert result["status"] == "invalid_input"

    assert result["errors"]


def test_invalid_department(graph):

    result = graph.invoke({
        "department": "",
        "total_beds": 20,
        "occupied_beds": 10,
        "additional_admissions": 5,
    })

    assert result["status"] == "invalid_input"


def test_invalid_input_type(graph):

    result = graph.invoke({
        "department": "ICU",
        "total_beds": "twenty",
        "occupied_beds": 10,
        "additional_admissions": 5,
    })

    assert result["status"] == "invalid_input"


def test_independent_workflow_invocations(graph):

    first = graph.invoke({
        "department": "ICU",
        "total_beds": 20,
        "occupied_beds": 18,
        "additional_admissions": 5,
    })

    second = graph.invoke({
        "department": "General Ward",
        "total_beds": 40,
        "occupied_beds": 10,
        "additional_admissions": 5,
    })

    assert first["projected_shortage"] == 3

    assert second["projected_shortage"] == 0

    assert second["department"] == "General Ward"
