
"""
Tests for HospitalAgent configuration.
"""

import pytest

from pydantic import ValidationError

from agents.config import AgentSettings


def test_valid_configuration():
    settings = AgentSettings(
        groq_api_key="test-key",
        groq_model="test-model",
    )

    assert settings.groq_model == "test-model"
    assert settings.temperature == 0.0
    assert settings.timeout == 30.0
    assert settings.max_retries == 2


def test_empty_api_key():
    with pytest.raises(ValidationError):
        AgentSettings(
            groq_api_key="",
            groq_model="test-model",
        )


def test_empty_model():
    with pytest.raises(ValidationError):
        AgentSettings(
            groq_api_key="test-key",
            groq_model="",
        )


def test_invalid_temperature():
    with pytest.raises(ValidationError):
        AgentSettings(
            groq_api_key="test-key",
            groq_model="test-model",
            temperature=-1,
        )


def test_invalid_timeout():
    with pytest.raises(ValidationError):
        AgentSettings(
            groq_api_key="test-key",
            groq_model="test-model",
            timeout=0,
        )


def test_invalid_retry_limit():
    with pytest.raises(ValidationError):
        AgentSettings(
            groq_api_key="test-key",
            groq_model="test-model",
            max_retries=10,
        )


def test_secret_is_masked():
    settings = AgentSettings(
        groq_api_key="private-test-key",
        groq_model="test-model",
    )

    assert "private-test-key" not in str(settings)
