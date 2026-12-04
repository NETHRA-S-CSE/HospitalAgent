"""Bounded LangGraph tool-calling demonstration."""

import json
from typing import Annotated

from typing_extensions import TypedDict

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    SystemMessage,
    ToolMessage,
)

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

from agents.llm import get_llm
from agents.prompts.common import COMMON_SYSTEM_PROMPT

from agents.tools.mock_tools import (
    HOSPITAL_TOOLS,
    TOOL_REGISTRY,
)


MAX_MODEL_CALLS = 4
MAX_TOOLS_PER_ROUND = 4


class ToolWorkflowState(TypedDict, total=False):

    messages: Annotated[
        list[AnyMessage],
        add_messages,
    ]

    model_calls: int
    tool_results: list[dict]
    status: str
    error_code: str | None


TOOL_SYSTEM_PROMPT = COMMON_SYSTEM_PROMPT + """

You have access to synthetic hospital tools.

Rules:

1. Retrieve resource information using tools.
2. Never invent hospital resource counts.
3. Treat tool results as synthetic demonstration data.
4. Use only the supplied read-only tools.
5. Do not execute hospital resource changes.
6. Do not make clinical decisions.
7. Report missing information instead of guessing.
8. Stop requesting tools once enough information exists.
"""


def call_model(state: ToolWorkflowState) -> dict:

    calls = state.get("model_calls", 0) + 1

    try:
        model = get_llm().bind_tools(
            HOSPITAL_TOOLS
        )

        response = model.invoke([
            SystemMessage(
                content=TOOL_SYSTEM_PROMPT
            ),
            *state["messages"],
        ])

        return {
            "messages": [response],
            "model_calls": calls,
            "error_code": None,
        }

    except Exception:

        return {
            "model_calls": calls,
            "error_code": "llm_failure",
        }


def route_after_model(state: ToolWorkflowState) -> str:

    if state.get("error_code"):
        return "finalize"

    last_message = state["messages"][-1]

    if not isinstance(last_message, AIMessage):
        return "finalize"

    if last_message.invalid_tool_calls:
        return "finalize"

    if not last_message.tool_calls:
        return "finalize"

    if state.get("model_calls", 0) >= MAX_MODEL_CALLS:
        return "finalize"

    if len(last_message.tool_calls) > MAX_TOOLS_PER_ROUND:
        return "finalize"

    return "execute_tools"


def execute_tools(state: ToolWorkflowState) -> dict:

    last_message = state["messages"][-1]

    messages = []
    results = list(state.get("tool_results", []))

    for call in last_message.tool_calls:

        name = call["name"]
        arguments = call["args"]

        try:

            if name not in TOOL_REGISTRY:
                raise ValueError("Unknown tool")

            result = TOOL_REGISTRY[name].invoke(
                arguments
            )

            record = {
                "tool": name,
                "arguments": arguments,
                "result": result,
                "success": True,
            }

        except Exception:

            record = {
                "tool": name,
                "success": False,
                "error": "tool_execution_failed",
            }

        results.append(record)

        messages.append(
            ToolMessage(
                content=json.dumps(record),
                tool_call_id=call["id"],
                name=name,
            )
        )

    return {
        "messages": messages,
        "tool_results": results,
    }


def finalize(state: ToolWorkflowState) -> dict:

    if state.get("error_code"):
        return {"status": "llm_failure"}

    last_message = state["messages"][-1]

    if isinstance(last_message, AIMessage):

        if last_message.invalid_tool_calls:
            return {"status": "invalid_tool_call"}

        if last_message.tool_calls:

            if len(last_message.tool_calls) > MAX_TOOLS_PER_ROUND:
                return {"status": "tool_limit_reached"}

            return {"status": "iteration_limit_reached"}

    if not state.get("tool_results"):
        return {"status": "no_tool_evidence"}

    if any(
        not result["success"]
        for result in state["tool_results"]
    ):
        return {"status": "tool_failure"}

    return {"status": "tools_completed"}


def build_tool_workflow():

    graph = StateGraph(ToolWorkflowState)

    graph.add_node("call_model", call_model)
    graph.add_node("execute_tools", execute_tools)
    graph.add_node("finalize", finalize)

    graph.add_edge(START, "call_model")

    graph.add_conditional_edges(
        "call_model",
        route_after_model,
        {
            "execute_tools": "execute_tools",
            "finalize": "finalize",
        },
    )

    graph.add_edge("execute_tools", "call_model")
    graph.add_edge("finalize", END)

    return graph.compile()
