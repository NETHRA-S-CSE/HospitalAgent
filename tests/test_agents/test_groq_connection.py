
"""
Opt-in live Groq API connection test.
"""

import os

import pytest

from agents.llm import get_llm


@pytest.mark.skipif(
    os.getenv("RUN_GROQ_LIVE_TESTS") != "1",
    reason="Live Groq tests are disabled by default.",
)
def test_groq_connection():
    llm = get_llm()

    response = llm.invoke(
        "Reply with a short confirmation "
        "that HospitalAgent is connected."
    )

    assert response.content

    print("\nGroq response:")
    print(response.content)
