
"""
HospitalAgent - Member 1
Central configuration for the Agentic AI module.
"""

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field, SecretStr, field_validator


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class AgentSettings(BaseModel):
    """Validated settings for the Groq LLM."""

    groq_api_key: SecretStr

    groq_model: str

    temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
    )

    timeout: float = Field(
        default=30.0,
        gt=0,
    )

    max_retries: int = Field(
        default=2,
        ge=0,
        le=3,
    )

    @field_validator("groq_api_key")
    @classmethod
    def validate_api_key(cls, value: SecretStr):
        key = value.get_secret_value().strip()

        if not key or key == "paste_your_actual_api_key_here":
            raise ValueError(
                "A valid GROQ_API_KEY must be configured."
            )

        return SecretStr(key)

    @field_validator("groq_model")
    @classmethod
    def validate_model(cls, value: str):
        value = value.strip()

        if not value:
            raise ValueError(
                "GROQ_MODEL must be configured."
            )

        return value


@lru_cache(maxsize=1)
def get_settings() -> AgentSettings:
    """Load and cache validated environment settings."""

    load_dotenv(
        dotenv_path=PROJECT_ROOT / ".env",
        override=False,
    )

    return AgentSettings(
        groq_api_key=os.getenv("GROQ_API_KEY", ""),
        groq_model=os.getenv("GROQ_MODEL", ""),
        temperature=os.getenv("GROQ_TEMPERATURE", "0"),
        timeout=os.getenv("GROQ_TIMEOUT", "30"),
        max_retries=os.getenv("GROQ_MAX_RETRIES", "2"),
    )
