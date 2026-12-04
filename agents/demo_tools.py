"""Live Groq tool-calling demonstration."""

import json

from langchain_core.messages import HumanMessage

from agents.tool_workflow import build_tool_workflow


def main():

    graph = build_tool_workflow()

    query = (
        "Retrieve ICU bed availability and "
        "predict ICU bed demand for the next 6 hours. "
        "Use both relevant tools. "
        "Do not execute any resource changes."
    )

    print("\n" + "=" * 60)
    print("HOSPITALAGENT - TOOL CALLING DEMONSTRATION")
    print("=" * 60)

    print("\nRequest:", query)

    result = graph.invoke({
        "messages": [
            HumanMessage(content=query)
        ],
        "model_calls": 0,
        "tool_results": [],
        "error_code": None,
    })

    print("\nTool execution evidence:")

    print(json.dumps(
        result.get("tool_results", []),
        indent=2,
    ))

    print(
        "\nModel calls:",
        result.get("model_calls"),
    )

    print(
        "Workflow status:",
        result.get("status"),
    )

    print(
        "Error code:",
        result.get("error_code"),
    )

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
