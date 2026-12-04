import pytest

from pydantic import ValidationError

from agents.tools.mock_tools import (
    get_bed_availability,
    predict_bed_demand,
    get_staff_availability,
    get_equipment_availability,
    TOOL_REGISTRY,
)


def test_icu_bed_availability():

    result = get_bed_availability.invoke({
        "department": "ICU"
    })

    assert result["total_capacity"] == 20
    assert result["current_occupancy"] == 18
    assert result["available_beds"] == 2
    assert result["data_source"] == "synthetic_mock"


def test_emergency_bed_availability():

    result = get_bed_availability.invoke({
        "department": "Emergency"
    })

    assert result["available_beds"] == 5


def test_general_ward_bed_availability():

    result = get_bed_availability.invoke({
        "department": "General Ward"
    })

    assert result["available_beds"] == 15


def test_icu_demand_forecast():

    result = predict_bed_demand.invoke({
        "department": "ICU",
        "hours": 6,
    })

    assert result["predicted_demand"] == 23
    assert result["predicted_shortage"] == 3
    assert result["forecast_hours"] == 6
    assert result["assumed_departures"] == 0


def test_forecast_without_shortage():

    result = predict_bed_demand.invoke({
        "department": "General Ward",
        "hours": 6,
    })

    assert result["predicted_demand"] == 51
    assert result["predicted_shortage"] == 0


def test_staff_availability():

    result = get_staff_availability.invoke({
        "department": "ICU"
    })

    assert result["available_staff"]["doctors"] == 2
    assert result["available_staff"]["nurses"] == 5


def test_equipment_availability():

    result = get_equipment_availability.invoke({
        "department": "ICU"
    })

    assert result["available_equipment"]["ventilators"] == 2
    assert result["available_equipment"]["monitors"] == 3


def test_invalid_department():

    with pytest.raises(ValidationError):

        get_bed_availability.invoke({
            "department": "Unknown Department"
        })


@pytest.mark.parametrize("hours", [0, -1, 25, 100])
def test_invalid_forecast_duration(hours):

    with pytest.raises(ValidationError):

        predict_bed_demand.invoke({
            "department": "ICU",
            "hours": hours,
        })


def test_invalid_forecast_type():

    with pytest.raises(ValidationError):

        predict_bed_demand.invoke({
            "department": "ICU",
            "hours": "six",
        })


def test_missing_forecast_argument():

    with pytest.raises(ValidationError):

        predict_bed_demand.invoke({
            "department": "ICU"
        })


def test_unexpected_argument():

    with pytest.raises(ValidationError):

        get_bed_availability.invoke({
            "department": "ICU",
            "modify_capacity": True,
        })


def test_tool_registry():

    assert set(TOOL_REGISTRY) == {
        "get_bed_availability",
        "predict_bed_demand",
        "get_staff_availability",
        "get_equipment_availability",
    }
