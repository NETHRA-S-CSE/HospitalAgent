from unittest.mock import patch

import pytest

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
)

from agents.tool_workflow import (
    build_tool_workflow,
    MAX_MODEL_CALLS,
    MAX_TOOLS_PER_ROUND,
)


MOCK_TARGET = "agents.tool_workflow.get_llm"


@pytest.fixture
def initial_state():

    return {
        "messages": [
            HumanMessage(
                content="Check ICU bed availability."
            )
        ],
        "model_calls": 0,
        "tool_results": [],
        "error_code": None,
    }


def make_tool_call(name, args, call_id):

    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": name,
                "args": args,
                "id": call_id,
                "type": "tool_call",
            }
        ],
    )


@patch(MOCK_TARGET)
def test_successful_tool_execution(
    mock_get_llm,
    initial_state,
):

    model = (
        mock_get_llm.return_value
        .bind_tools.return_value
    )

    model.invoke.side_effect = [
        make_tool_call(
            "get_bed_availability",
            {"department": "ICU"},
            "call_1",
        ),
        AIMessage(content="Tool execution completed."),
    ]

    graph = build_tool_workflow()
    result = graph.invoke(initial_state)

    assert result["status"] == "tools_completed"
    assert result["model_calls"] == 2
    assert len(result["tool_results"]) == 1

    evidence = result["tool_results"][0]

    assert evidence["success"] is True
    assert evidence["result"]["available_beds"] == 2

    assert any(
        isinstance(message, ToolMessage)
        for message in result["messages"]
    )


@patch(MOCK_TARGET)
def test_multiple_tool_execution(
    mock_get_llm,
    initial_state,
):

    model = (
        mock_get_llm.return_value
        .bind_tools.return_value
    )

    model.invoke.side_effect = [
        make_tool_call(
            "get_bed_availability",
            {"department": "ICU"},
            "call_1",
        ),
        make_tool_call(
            "predict_bed_demand",
            {
                "department": "ICU",
                "hours": 6,
            },
            "call_2",
        ),
        AIMessage(content="Analysis completed."),
    ]

    result = build_tool_workflow().invoke(
        initial_state
    )

    assert result["status"] == "tools_completed"
    assert result["model_calls"] == 3
    assert len(result["tool_results"]) == 2

    assert result["tool_results"][1]["result"][
        "predicted_shortage"
    ] == 3


@patch(MOCK_TARGET)
def test_unknown_tool_rejected(
    mock_get_llm,
    initial_state,
):

    model = (
        mock_get_llm.return_value
        .bind_tools.return_value
    )

    model.invoke.side_effect = [
        make_tool_call(
            "modify_hospital_capacity",
            {"department": "ICU"},
            "call_1",
        ),
        AIMessage(content="Finished."),
    ]

    result = build_tool_workflow().invoke(
        initial_state
    )

    assert result["status"] == "tool_failure"

    assert result["tool_results"][0][
        "success"
    ] is False


@patch(MOCK_TARGET)
def test_invalid_tool_arguments(
    mock_get_llm,
    initial_state,
):

    model = (
        mock_get_llm.return_value
        .bind_tools.return_value
    )

    model.invoke.side_effect = [
        make_tool_call(
            "predict_bed_demand",
            {
                "department": "ICU",
                "hours": -6,
            },
            "call_1",
        ),
        AIMessage(content="Finished."),
    ]

    result = build_tool_workflow().invoke(
        initial_state
    )

    assert result["status"] == "tool_failure"
    assert result["tool_results"][0]["success"] is False


@patch(MOCK_TARGET)
def test_model_api_failure(
    mock_get_llm,
    initial_state,
):

    model = (
        mock_get_llm.return_value
        .bind_tools.return_value
    )

    model.invoke.side_effect = TimeoutError(
        "Simulated API timeout"
    )

    result = build_tool_workflow().invoke(
        initial_state
    )

    assert result["status"] == "llm_failure"
    assert result["error_code"] == "llm_failure"
    assert result["model_calls"] == 1
    assert result["tool_results"] == []


@patch(MOCK_TARGET)
def test_no_tool_evidence(
    mock_get_llm,
    initial_state,
):

    model = (
        mock_get_llm.return_value
        .bind_tools.return_value
    )

    model.invoke.return_value = AIMessage(
        content="Unverified hospital resource information."
    )

    result = build_tool_workflow().invoke(
        initial_state
    )

    assert result["status"] == "no_tool_evidence"
    assert result["tool_results"] == []


@patch(MOCK_TARGET)
def test_model_iteration_limit(
    mock_get_llm,
    initial_state,
):

    model = (
        mock_get_llm.return_value
        .bind_tools.return_value
    )

    model.invoke.side_effect = [
        make_tool_call(
            "get_bed_availability",
            {"department": "ICU"},
            f"call_{i}",
        )
        for i in range(MAX_MODEL_CALLS)
    ]

    result = build_tool_workflow().invoke(
        initial_state
    )

    assert result["status"] == (
        "iteration_limit_reached"
    )

    assert result["model_calls"] == MAX_MODEL_CALLS

    assert len(result["tool_results"]) == (
        MAX_MODEL_CALLS - 1
    )


@patch(MOCK_TARGET)
def test_tool_count_limit(
    mock_get_llm,
    initial_state,
):

    model = (
        mock_get_llm.return_value
        .bind_tools.return_value
    )

    model.invoke.return_value = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "get_bed_availability",
                "args": {"department": "ICU"},
                "id": f"call_{i}",
                "type": "tool_call",
            }
            for i in range(MAX_TOOLS_PER_ROUND + 1)
        ],
    )

    result = build_tool_workflow().invoke(
        initial_state
    )

    assert result["status"] == "tool_limit_reached"
    assert result["tool_results"] == []


@patch(MOCK_TARGET)
def test_malformed_tool_call(
    mock_get_llm,
    initial_state,
):

    model = (
        mock_get_llm.return_value
        .bind_tools.return_value
    )

    model.invoke.return_value = AIMessage(
        content="",
        invalid_tool_calls=[
            {
                "name": "get_bed_availability",
                "args": "invalid JSON",
                "id": "bad_call",
                "error": "Malformed arguments",
                "type": "invalid_tool_call",
            }
        ],
    )

    result = build_tool_workflow().invoke(
        initial_state
    )

    assert result["status"] == "invalid_tool_call"
    assert result["tool_results"] == []


@patch(MOCK_TARGET)
def test_independent_workflow_runs(
    mock_get_llm,
    initial_state,
):

    model = (
        mock_get_llm.return_value
        .bind_tools.return_value
    )

    model.invoke.side_effect = [
        make_tool_call(
            "get_bed_availability",
            {"department": "ICU"},
            "call_1",
        ),
        AIMessage(content="Completed."),
        AIMessage(content="No tools requested."),
    ]

    graph = build_tool_workflow()

    first = graph.invoke(initial_state)
    second = graph.invoke(initial_state)

    assert len(first["tool_results"]) == 1
    assert second["tool_results"] == []
    assert second["model_calls"] == 1
    assert second["status"] == "no_tool_evidence"
