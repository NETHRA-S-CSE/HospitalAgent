
"""
HospitalAgent - Member 1
Structured Groq analysis demonstration.

Run:
    python -m agents.demo_structured
"""

from agents.structured_analysis import (
    analyze_hospital_resources,
)


def main():

    hospital_data = {
        "department": "ICU",
        "total_beds": 20,
        "occupied_beds": 18,
        "additional_admissions": 5,
    }

    print("\n" + "=" * 60)

    print(
        "HOSPITALAGENT - STRUCTURED AI ANALYSIS"
    )

    print("=" * 60)

    try:

        result = analyze_hospital_resources(
            hospital_data
        )

        print(
            result.model_dump_json(
                indent=2
            )
        )

        print(
            "\nAnalysis source:",
            result.analysis_source,
        )

        if result.error_code:

            print(
                "Fallback reason:",
                result.error_code,
            )

    except ValueError as error:

        print("Input error:", str(error))

        raise SystemExit(1) from None

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
