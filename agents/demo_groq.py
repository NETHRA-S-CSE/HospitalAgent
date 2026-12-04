
"""
HospitalAgent - Member 1
Initial Groq reasoning demonstration.

Run from the project root:
    python -m agents.demo_groq
"""

import json

from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
)

from agents.llm import get_llm
from agents.prompts.common import COMMON_SYSTEM_PROMPT


def main():
    hospital_state = {
        "data_source": "synthetic_demo",
        "department": "ICU",
        "total_beds": 20,
        "occupied_beds": 18,
        "available_beds": 2,
        "forecast": {
            "source": "mock_forecast",
            "additional_admissions": 5,
            "forecast_hours": 6,
            "assumed_departures": 0,
            "projected_shortage": 3,
        },
    }

    user_prompt = f"""
    Analyze the following synthetic hospital state:

    {json.dumps(hospital_state, indent=2)}

    Provide:

    1. Current resource situation.
    2. Expected resource shortage.
    3. Operational risks.
    4. Recommended next investigation.
    5. Human approval requirements.

    The forecast is a mock result for demonstration.

    No optimization results have been provided.
    Do not invent a feasible allocation plan.
    """

    try:
        llm = get_llm()

        response = llm.invoke(
            [
                SystemMessage(
                    content=COMMON_SYSTEM_PROMPT
                ),
                HumanMessage(
                    content=user_prompt
                ),
            ]
        )

        print("\n" + "=" * 60)
        print("HOSPITALAGENT - GROQ DEMONSTRATION")
        print("=" * 60)

        print("\nHospital state:")
        print(json.dumps(hospital_state, indent=2))

        print("\nAI analysis:")
        print(response.content)

        print("\n" + "=" * 60)

    except Exception as error:
        print(
            "Groq demonstration failed:",
            type(error).__name__,
        )

        print(
            "Check your configuration, network, "
            "model availability, and API limits."
        )

        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
