"""Optional structured acknowledgement of deterministic, mock-only SKU counts."""

import json
from typing import Literal, Protocol

from groq import GroqError
from httpx import TransportError
from langchain_core.exceptions import ModelError, OutputParserException
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ConfigDict, StrictStr, model_validator

from agents.core.exceptions import ProviderUnavailableError
from agents.core.inventory_agent_models import InventoryReasoning
from agents.core.inventory_models import CATALOG, Days, InventoryModel, Quantity
from agents.llm import get_llm
from agents.prompts.inventory_prompt import INVENTORY_SYSTEM_PROMPT


PROVIDER_ERRORS = (
    GroqError, ModelError, TransportError, TimeoutError, ConnectionError, ProviderUnavailableError,
)


class GroqInventoryReasoningResponse(InventoryModel):
    model_config = ConfigDict(str_strip_whitespace=False)

    forecast_days: Days
    observed_sku_count: Quantity
    current_alert_sku_count: Quantity
    projected_shortage_sku_count: Quantity
    affected_sku_count: Quantity
    outcome: Literal["no_shortage", "review_required"]
    recommendation: Literal["continue_monitoring", "review_replenishment"]
    evidence_refs: tuple[StrictStr, ...]

    @model_validator(mode="after")
    def check_canonical(self):
        count = self.observed_sku_count
        current, projected = self.current_alert_sku_count, self.projected_shortage_sku_count
        affected = self.affected_sku_count
        if (
            not 1 <= count <= len(CATALOG)
            or not max(current, projected) <= affected <= min(count, current + projected)
            or self.outcome != ("review_required" if affected else "no_shortage")
            or self.recommendation != ("review_replenishment" if affected else "continue_monitoring")
            or self.evidence_refs != tuple(f"EVIDENCE-{i:03d}" for i in range(1, count + 2))
        ):
            raise ValueError("Inconsistent inventory reasoning.")
        return self


class InventoryReasoningPayload(GroqInventoryReasoningResponse):
    synthetic_only: Literal[True]


def build_payload(reasoning: InventoryReasoning, days: int) -> InventoryReasoningPayload:
    summary = reasoning.summary
    return InventoryReasoningPayload(
        forecast_days=days, synthetic_only=True,
        observed_sku_count=summary.observed_sku_count,
        current_alert_sku_count=summary.current_alert_sku_count,
        projected_shortage_sku_count=summary.projected_shortage_sku_count,
        affected_sku_count=summary.affected_sku_count,
        outcome=reasoning.outcome, recommendation=reasoning.recommendation,
        evidence_refs=tuple(f"EVIDENCE-{i:03d}" for i in range(1, len(reasoning.evidence_refs) + 1)),
    )


def validate_response(response, payload: InventoryReasoningPayload) -> GroqInventoryReasoningResponse:
    validated = GroqInventoryReasoningResponse.model_validate(response)
    if validated.model_dump() != payload.model_dump(exclude={"synthetic_only"}):
        raise ValueError("Inventory reasoning contradicts evidence.")
    return validated


class InventoryReasoningProvider(Protocol):
    def reason(self, evidence: dict) -> GroqInventoryReasoningResponse | dict:
        ...


class GroqInventoryReasoningProvider:
    def reason(self, evidence: dict) -> GroqInventoryReasoningResponse:
        payload = InventoryReasoningPayload.model_validate(evidence)
        messages = [
            SystemMessage(content=INVENTORY_SYSTEM_PROMPT),
            HumanMessage(content=json.dumps(payload.model_dump(mode="json"), allow_nan=False)),
        ]
        try:
            client = get_llm().with_structured_output(
                GroqInventoryReasoningResponse, method="json_schema"
            )
        except (ValueError, *PROVIDER_ERRORS):
            raise ProviderUnavailableError("Inventory reasoning initialization failed.") from None
        try:
            return validate_response(client.invoke(messages), payload)
        except PROVIDER_ERRORS:
            raise ProviderUnavailableError("Inventory reasoning unavailable.") from None
        except (ValueError, OutputParserException):
            raise ValueError("Invalid inventory reasoning response.") from None
