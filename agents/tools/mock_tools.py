"""Synthetic read-only tools for Member 1 development."""

from typing import Literal

from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field


Department = Literal["ICU", "Emergency", "General Ward"]


class DepartmentInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    department: Department


class ForecastInput(DepartmentInput):
    hours: int = Field(ge=1, le=24, strict=True)


MOCK_BEDS = {
    "ICU": {
        "total_capacity": 20,
        "current_occupancy": 18,
    },
    "Emergency": {
        "total_capacity": 30,
        "current_occupancy": 25,
    },
    "General Ward": {
        "total_capacity": 60,
        "current_occupancy": 45,
    },
}


@tool(args_schema=DepartmentInput)
def get_bed_availability(department: str) -> dict:
    """Retrieve synthetic bed availability for a department."""

    data = MOCK_BEDS[department]

    return {
        "data_source": "synthetic_mock",
        "department": department,
        "total_capacity": data["total_capacity"],
        "current_occupancy": data["current_occupancy"],
        "available_beds": (
            data["total_capacity"]
            - data["current_occupancy"]
        ),
    }


@tool(args_schema=ForecastInput)
def predict_bed_demand(
    department: str,
    hours: int,
) -> dict:
    """Return mock additional admissions for a forecast horizon."""

    data = MOCK_BEDS[department]

    mock_admissions_per_six_hours = {
        "ICU": 5,
        "Emergency": 8,
        "General Ward": 6,
    }

    additional_admissions = (
        mock_admissions_per_six_hours[department]
        * hours + 5
    ) // 6

    predicted_demand = (
        data["current_occupancy"]
        + additional_admissions
    )

    return {
        "data_source": "synthetic_mock",
        "department": department,
        "current_occupancy": data["current_occupancy"],
        "total_capacity": data["total_capacity"],
        "predicted_demand": predicted_demand,
        "predicted_shortage": max(
            0,
            predicted_demand - data["total_capacity"],
        ),
        "forecast_hours": hours,
        "assumed_departures": 0,
    }


@tool(args_schema=DepartmentInput)
def get_staff_availability(department: str) -> dict:
    """Retrieve synthetic available staff counts."""

    staff = {
        "ICU": {"doctors": 2, "nurses": 5},
        "Emergency": {"doctors": 3, "nurses": 6},
        "General Ward": {"doctors": 2, "nurses": 8},
    }

    return {
        "data_source": "synthetic_mock",
        "department": department,
        "available_staff": staff[department],
    }


@tool(args_schema=DepartmentInput)
def get_equipment_availability(department: str) -> dict:
    """Retrieve synthetic available equipment counts."""

    equipment = {
        "ICU": {"ventilators": 2, "monitors": 3},
        "Emergency": {"ventilators": 1, "monitors": 4},
        "General Ward": {"ventilators": 0, "monitors": 5},
    }

    return {
        "data_source": "synthetic_mock",
        "department": department,
        "available_equipment": equipment[department],
    }


HOSPITAL_TOOLS = [
    get_bed_availability,
    predict_bed_demand,
    get_staff_availability,
    get_equipment_availability,
]

TOOL_REGISTRY = {
    tool.name: tool
    for tool in HOSPITAL_TOOLS
}
