"""Bounded synthetic-only explanation. No names, asset tags or free text."""

import json
from typing import Literal, Protocol

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ConfigDict, Field, StrictStr, model_validator

from agents.core.equipment_agent_models import Checked, Count, KnownCategory
from agents.core.equipment_result import RECOMMENDATIONS
from agents.core.exceptions import ProviderUnavailableError
from agents.llm import get_llm
from agents.prompts.common import COMMON_SYSTEM_PROMPT
from agents.tools.emergency_reasoning_provider import PROVIDER_ERRORS
from agents.tools.reasoning_policy import SyntheticDepartment


class EquipmentResponse(Checked):
    model_config = ConfigDict(str_strip_whitespace=False)
    department_code: SyntheticDepartment
    outcome: Literal["no_shortage", "shortage_detected"]
    recommendation: Literal["continue_monitoring", "review_shortage"]
    shortages: dict[KnownCategory, Count] = Field(min_length=1, max_length=4)
    projected_equipment_shortage: Count = Field(le=999999)
    evidence_refs: tuple[StrictStr, ...]

    @model_validator(mode="after")
    def check(self):
        count = self.projected_equipment_shortage
        if (sum(self.shortages.values()) != count
                or self.outcome != ("shortage_detected" if count else "no_shortage")
                or self.recommendation != RECOMMENDATIONS[self.outcome]
                or self.evidence_refs != ("EVIDENCE-001", "EVIDENCE-002")):
            raise ValueError("Inconsistent equipment reasoning.")
        return self


class EquipmentPayload(EquipmentResponse):
    synthetic_only: Literal[True]


def validate_response(response, payload):
    validated = EquipmentResponse.model_validate(response)
    if validated.model_dump() != payload.model_dump(exclude={"synthetic_only"}):
        raise ValueError("Equipment response contradicts evidence.")
    return validated


class EquipmentReasoningProvider(Protocol):
    def reason(self, payload: dict) -> EquipmentResponse | dict: ...


class GroqEquipmentReasoningProvider:
    def reason(self, payload):
        evidence = EquipmentPayload.model_validate(payload)
        messages = [
            SystemMessage(content=COMMON_SYSTEM_PROMPT + """
Return the supplied deterministic equipment review exactly, omitting synthetic_only.
No calculations, clinical advice, suitability decisions, allocations or extra fields."""),
            HumanMessage(content=json.dumps(evidence.model_dump(mode="json"), allow_nan=False)),
        ]
        try:
            client = get_llm().with_structured_output(EquipmentResponse, method="json_schema")
        except (ValueError, *PROVIDER_ERRORS):
            raise ProviderUnavailableError("Equipment reasoning initialization failed.") from None
        try:
            return validate_response(client.invoke(messages), evidence)
        except PROVIDER_ERRORS:
            raise ProviderUnavailableError("Equipment reasoning unavailable.") from None
        except (ValueError, OutputParserException):
            raise ValueError("Invalid equipment response.") from None
