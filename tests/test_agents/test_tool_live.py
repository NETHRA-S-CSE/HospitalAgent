import os

import pytest

from langchain_core.messages import HumanMessage

from agents.tool_workflow import (
    build_tool_workflow,
    MAX_MODEL_CALLS,
)


@pytest.mark.skipif(
    os.getenv("RUN_GROQ_LIVE_TESTS") != "1",
    reason="Live Groq tests disabled.",
)
def test_live_tool_calling():

    graph = build_tool_workflow()

    result = graph.invoke({
        "messages": [
            HumanMessage(
                content=(
                    "Retrieve ICU bed availability "
                    "and predict ICU bed demand "
                    "for the next 6 hours. "
                    "Use both relevant tools. "
                    "Do not execute resource changes."
                )
            )
        ],
        "model_calls": 0,
        "tool_results": [],
        "error_code": None,
    })

    assert result["status"] == "tools_completed"
    assert result["error_code"] is None
    assert result["model_calls"] <= MAX_MODEL_CALLS

    evidence = result["tool_results"]

    bed_results = [
        item for item in evidence
        if item["tool"] == "get_bed_availability"
        and item["success"]
        and item["arguments"] == {
            "department": "ICU"
        }
    ]

    forecast_results = [
        item for item in evidence
        if item["tool"] == "predict_bed_demand"
        and item["success"]
        and item["arguments"] == {
            "department": "ICU",
            "hours": 6,
        }
    ]

    assert bed_results, (
        "Required bed availability tool was not called."
    )

    assert forecast_results, (
        "Required forecast tool was not called."
    )

    assert bed_results[0]["result"][
        "available_beds"
    ] == 2

    assert forecast_results[0]["result"][
        "predicted_demand"
    ] == 23

    assert forecast_results[0]["result"][
        "predicted_shortage"
    ] == 3

    print("\nLive tool calling verified.")
    print("Model calls:", result["model_calls"])
    print("Workflow status:", result["status"])
