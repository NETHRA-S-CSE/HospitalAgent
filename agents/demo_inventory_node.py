"""Offline inventory node demonstrations using synthetic evidence only."""

import argparse
import json
from datetime import timedelta

from agents.core.enums import AgentName, EventType
from agents.core.exceptions import ProviderUnavailableError
from agents.core.hospital_state import create_initial_state
from agents.core.inventory_agent_models import InventoryAgentResult
from agents.core.inventory_models import InventoryContext
from agents.core.models import HospitalEvent
from agents.integration.inventory_node import build_inventory_agent_node
from agents.inventory_agent import InventoryAgent
from agents.tools.inventory_forecasting_adapter import InventoryForecastingAdapter
from agents.tools.inventory_resource_adapter import InventoryResourceAdapter
from agents.tools.mock_inventory_provider import MockInventoryForecastProvider, MockInventoryProvider


SCENARIOS = (
    "baseline", "below_threshold", "at_threshold", "zero_stock", "sufficient",
    "forecast_shortage", "low_without_shortage", "missing_forecast", "missing_inventory",
    "stale_inventory", "wrong_unit", "groq_failure", "expiry_unavailable", "empty_inventory",
    "partial_forecast",
)


class ScenarioInventory(MockInventoryProvider):
    def __init__(self, scenario):
        self.scenario = scenario

    def get_snapshot(self):
        if self.scenario == "missing_inventory":
            raise ProviderUnavailableError("Synthetic inventory outage.")
        snapshot = super().get_snapshot()
        if self.scenario == "stale_inventory":
            age = timedelta(hours=1)
            return snapshot.model_copy(update={
                "captured_at": snapshot.captured_at - age,
                "items": tuple(i.model_copy(update={"updated_at": i.updated_at - age})
                               for i in snapshot.items),
            })
        if self.scenario == "empty_inventory":
            return snapshot.model_copy(update={"items": ()})
        selected = {
            "below_threshold": "SUP-IVF-004", "at_threshold": "SUP-OXY-006",
            "low_without_shortage": "SUP-MSK-002", "zero_stock": "SUP-MSK-002",
            "sufficient": "SUP-GLV-001", "forecast_shortage": "SUP-GLV-001",
            "expiry_unavailable": "SUP-SUT-005",
        }.get(self.scenario)
        if selected:
            item = next(i for i in snapshot.items if i.sku == selected)
            if self.scenario == "zero_stock":
                item = item.model_copy(update={"quantity": 0})
            return snapshot.model_copy(update={"items": (item,)})
        return snapshot


class ScenarioForecast(MockInventoryForecastProvider):
    def __init__(self, scenario):
        self.scenario = scenario

    def forecast(self, snapshot, forecast_days):
        rows = super().forecast(snapshot, forecast_days)
        if self.scenario == "missing_forecast":
            return []
        if self.scenario == "partial_forecast":
            return rows[:2]
        if self.scenario == "wrong_unit":
            rows[0] = rows[0].model_copy(update={"unit": "bags"})
        if self.scenario == "forecast_shortage":
            rows[0] = rows[0].model_copy(update={"predicted_consumption": 475})
        return rows


class UnavailableReasoning:
    def reason(self, evidence):
        raise ProviderUnavailableError("Synthetic reasoning outage.")


def build_demo_inventory_agent(scenario: str = "baseline") -> InventoryAgent:
    if scenario not in SCENARIOS:
        raise ValueError("Unknown inventory scenario.")
    return InventoryAgent(
        InventoryResourceAdapter(ScenarioInventory(scenario)),
        InventoryForecastingAdapter(ScenarioForecast(scenario)),
        UnavailableReasoning() if scenario == "groq_failure" else None,
    )


def run_scenario(scenario: str) -> dict:
    state = create_initial_state(HospitalEvent(
        event_type=EventType.INVENTORY_ALERT, department_code="ICU",
        description="Synthetic hospital stock review.",
    ))
    state["selected_agents"] = [AgentName.INVENTORY.value]
    node = build_inventory_agent_node(build_demo_inventory_agent(scenario), InventoryContext(forecast_days=3))
    update = node(state)
    result = InventoryAgentResult.model_validate(update["agent_results"][0])
    return {
        "scenario": scenario, "outcome": result.outcome, "source": result.reasoning_source,
        "forecast_days": result.context.forecast_days, "recommendation": result.reasoning.recommendation,
        "summary": result.summary.model_dump(),
        "assessments": [row.model_dump(exclude={"forecast_id"}) for row in result.assessments],
        "errors": [error.error_code for error in result.errors],
        "approval_status": state["approval_status"], "proposals": len(state["proposals"]),
        "executable": result.executable, "execution_performed": result.execution_performed,
        "optimization_performed": result.optimization_performed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=(*SCENARIOS, "all"), default="all")
    args = parser.parse_args()
    for scenario in SCENARIOS if args.scenario == "all" else [args.scenario]:
        print(json.dumps(run_scenario(scenario), allow_nan=False))


if __name__ == "__main__":
    main()
