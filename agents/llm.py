
"""
HospitalAgent - Member 1
Reusable Groq LLM client.
"""

from functools import lru_cache

from langchain_groq import ChatGroq

from agents.config import get_settings


@lru_cache(maxsize=1)
def get_llm() -> ChatGroq:
    """
    Create and cache the Groq chat client.

    All specialized agents can reuse this client.
    """

    settings = get_settings()

    return ChatGroq(
        api_key=settings.groq_api_key.get_secret_value(),
        model=settings.groq_model,
        temperature=settings.temperature,
        timeout=settings.timeout,
        max_retries=settings.max_retries,
    )
