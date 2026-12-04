import os

import pytest

from agents.structured_analysis import (
    analyze_hospital_resources,
)


@pytest.mark.skipif(
    os.getenv("RUN_GROQ_LIVE_TESTS") != "1",
    reason="Live Groq tests disabled.",
)
def test_live_structured_analysis():

    result = analyze_hospital_resources({
        "department": "ICU",
        "total_beds": 20,
        "occupied_beds": 18,
        "additional_admissions": 5,
    })

    print(
        "\n",
        result.model_dump_json(indent=2),
    )

    assert result.analysis_source == "groq", (
        f"Structured Groq request failed: "
        f"{result.error_code}"
    )

    assert result.projected_shortage == 3
    assert result.available_beds == 2
    assert result.approval_authority == "unknown"
    assert result.error_code is None
