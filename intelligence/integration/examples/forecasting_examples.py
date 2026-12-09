"""Runnable examples for all four Member 2 forecasting modules + stock assessment."""

from __future__ import annotations

import json
from typing import Any

from intelligence.forecasting.admission_forecast import (
    predict_admission_demand,
    predict_hospital_admission_demand,
)
from intelligence.forecasting.bed_forecast import predict_bed_demand
from intelligence.forecasting.inventory_forecast import (
    assess_inventory_stock,
    predict_hospital_inventory_demand,
    predict_inventory_demand,
)
from intelligence.forecasting.staff_forecast import predict_staff_demand
from intelligence.integration.examples.common_fixtures import build_caller_forecast_inputs


def run_forecasting_examples() -> dict[str, Any]:
    """Execute bed, admission, staff, and inventory inference examples with caller data."""
    inputs = build_caller_forecast_inputs()

    bed_6h = predict_bed_demand(
        "ER",
        6,
        operational_state=inputs["er_bed_state"],
        history_df=inputs["er_occ"],
        issue_timestamp=inputs["issue_ts"],
    )
    adm_24h = predict_admission_demand(
        "ER",
        24,
        issue_timestamp=inputs["issue_ts"],
        history_df=inputs["er_occ"],
        operational_state=inputs["er_bed_state"],
    )
    hosp_adm_6h = predict_hospital_admission_demand(
        6,
        issue_timestamp=inputs["issue_ts"],
        history_df=inputs["occ_with_emg"],
    )
    staff_no_policy = predict_staff_demand(
        "ER",
        8,
        role="nurse",
        issue_timestamp=inputs["staff_issue_ts"],
        shift_history_df=inputs["shifts_df"],
        hourly_occupancy_df=inputs["occ_with_emg"],
        operational_state={"scheduled_roster_count": 6},
        staffing_policy=None,
    )
    staff_with_policy = predict_staff_demand(
        "ER",
        8,
        role="nurse",
        issue_timestamp=inputs["staff_issue_ts"],
        shift_history_df=inputs["shifts_df"],
        hourly_occupancy_df=inputs["occ_with_emg"],
        operational_state={"scheduled_roster_count": 6},
        staffing_policy={"min_required_staff": 6},
    )
    staff_future_shift_16h = predict_staff_demand(
        "ER",
        16,
        role="nurse",
        issue_timestamp=inputs["staff_issue_ts"],
        shift_history_df=inputs["shifts_df"],
        hourly_occupancy_df=inputs["occ_with_emg"],
        operational_state={"scheduled_roster_count": 6},
        staffing_policy=None,
    )
    inv_7d = predict_inventory_demand(
        "SUP-GLV-001",
        "ER",
        7,
        issue_timestamp=inputs["inv_issue_ts"],
        consumption_history_df=inputs["cons_df"],
        occupancy_history_df=inputs["occ_with_emg"],
        current_stock=500,
        reorder_threshold=100,
        unit="boxes",
    )
    inv_hosp_7d = predict_hospital_inventory_demand(
        "SUP-GLV-001",
        7,
        issue_timestamp=inputs["inv_issue_ts"],
        consumption_history_df=inputs["cons_df"],
        occupancy_history_df=inputs["occ_with_emg"],
        current_hospital_stock=2000,
        reorder_threshold=300,
        unit="boxes",
    )
    stock_check = assess_inventory_stock(
        current_stock=120,
        predicted_consumption=inv_7d["predicted_consumption"],
        forecast_days=7,
        reorder_threshold=100,
        issue_timestamp=inputs["inv_issue_ts"],
        predictions_by_horizon=inv_7d["predicted_consumption_by_horizon"],
        confirmed_replenishments=[{"arrival_day": 5, "quantity": 100}],
    )

    outputs = {
        "bed_forecast_er_6h": bed_6h,
        "admission_forecast_er_24h": adm_24h,
        "hospital_admission_forecast_6h": hosp_adm_6h,
        "staff_forecast_no_policy": staff_no_policy,
        "staff_forecast_with_policy": staff_with_policy,
        "staff_forecast_future_shift_16h": staff_future_shift_16h,
        "inventory_forecast_er_gloves_7d": inv_7d,
        "hospital_inventory_forecast_gloves_7d": inv_hosp_7d,
        "standalone_stock_assessment": stock_check,
    }
    json.dumps(outputs, allow_nan=False)
    return outputs


if __name__ == "__main__":
    print(json.dumps(run_forecasting_examples(), indent=2))
