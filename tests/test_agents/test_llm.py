
"""
Offline tests for the reusable Groq client.
"""

from unittest.mock import patch

import pytest

from agents.config import AgentSettings
from agents.llm import get_llm


@pytest.fixture(autouse=True)
def clear_llm_cache():
    get_llm.cache_clear()

    yield

    get_llm.cache_clear()


@patch("agents.llm.ChatGroq")
@patch("agents.llm.get_settings")
def test_llm_configuration(
    mock_settings,
    mock_chatgroq,
):
    mock_settings.return_value = AgentSettings(
        groq_api_key="test-key",
        groq_model="test-model",
        temperature=0,
        timeout=30,
        max_retries=2,
    )

    client = get_llm()

    mock_chatgroq.assert_called_once_with(
        api_key="test-key",
        model="test-model",
        temperature=0.0,
        timeout=30.0,
        max_retries=2,
    )

    assert client is mock_chatgroq.return_value


@patch("agents.llm.ChatGroq")
@patch("agents.llm.get_settings")
def test_llm_client_is_reused(
    mock_settings,
    mock_chatgroq,
):
    mock_settings.return_value = AgentSettings(
        groq_api_key="test-key",
        groq_model="test-model",
    )

    first_client = get_llm()
    second_client = get_llm()

    assert first_client is second_client

    mock_chatgroq.assert_called_once()
