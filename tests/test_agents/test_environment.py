
"""
HospitalAgent - Member 1
Development environment verification tests.
"""

import sys
import importlib

import pytest


def test_python_version():
    """Verify that Python 3.12 is being used."""

    assert sys.version_info[:2] == (3, 12), (
        "HospitalAgent requires Python 3.12"
    )


@pytest.mark.parametrize(
    "module_name",
    [
        "langgraph",
        "langchain",
        "langchain_groq",
        "pydantic",
        "dotenv",
        "langgraph.checkpoint.sqlite",
    ],
)
def test_required_packages(module_name):
    """Verify that required packages can be imported."""

    module = importlib.import_module(module_name)

    assert module is not None


def test_pydantic_validation():
    """Verify that Pydantic validation works."""

    from pydantic import BaseModel

    class EnvironmentCheck(BaseModel):
        project: str
        member: int

    result = EnvironmentCheck(
        project="HospitalAgent",
        member=1,
    )

    assert result.project == "HospitalAgent"
    assert result.member == 1
