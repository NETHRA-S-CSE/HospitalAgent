"""No free text, operational counts or private references in external flow payloads."""

import json
from typing import Literal, Protocol

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ConfigDict, Field, StrictStr, model_validator

from agents.core.exceptions import ProviderUnavailableError
from agents.core.patient_flow_agent_models import Bottleneck
from agents.core.patient_flow_models import FlowModel
from agents.llm import get_llm
from agents.prompts.common import COMMON_SYSTEM_PROMPT
from agents.tools.emergency_reasoning_provider import PROVIDER_ERRORS
from agents.tools.reasoning_policy import SyntheticDepartment


class FlowResponse(FlowModel):
    model_config = ConfigDict(str_strip_whitespace=False)
    department_code: SyntheticDepartment
    outcome: Literal["review_required", "no_bottleneck"]
    bottlenecks: tuple[Bottleneck, ...] = Field(max_length=7)
    recommendations: tuple[StrictStr, ...] = Field(min_length=1, max_length=7)
    evidence_refs: tuple[StrictStr, ...] = Field(min_length=2, max_length=4)

    @model_validator(mode="after")
    def canonical(self):
        codes = tuple("review_" + b.value for b in self.bottlenecks) or ("continue_monitoring",)
        if (len(set(self.bottlenecks)) != len(self.bottlenecks) or self.recommendations != codes
                or self.outcome != ("review_required" if self.bottlenecks else "no_bottleneck")
                or any(ref != f"EVIDENCE-{i:03d}" for i, ref in enumerate(self.evidence_refs, 1))):
            raise ValueError("Noncanonical flow response.")
        return self


class FlowPayload(FlowResponse):
    synthetic_only: Literal[True]


def validate_response(response, payload):
    result = FlowResponse.model_validate(response)
    if result.model_dump() != payload.model_dump(exclude={"synthetic_only"}):
        raise ValueError("Flow response contradicts evidence.")
    return result


class FlowReasoningProvider(Protocol):
    def reason(self, payload: dict) -> FlowResponse | dict: ...


class GroqPatientFlowReasoningProvider:
    def reason(self, payload):
        evidence = FlowPayload.model_validate(payload)
        messages = [
            SystemMessage(content=COMMON_SYSTEM_PROMPT + """
Return the exact operational review fields and ordered aliases except synthetic_only.
No calculations, clinical interpretation, discharge decisions, actions or added fields."""),
            HumanMessage(content=json.dumps(evidence.model_dump(mode="json"), allow_nan=False)),
        ]
        try:
            client = get_llm().with_structured_output(FlowResponse, method="json_schema")
        except (ValueError, *PROVIDER_ERRORS):
            raise ProviderUnavailableError("Flow reasoning initialization failed.") from None
        try:
            return validate_response(client.invoke(messages), evidence)
        except PROVIDER_ERRORS:
            raise ProviderUnavailableError("Flow reasoning unavailable.") from None
        except (ValueError, OutputParserException):
            raise ValueError("Invalid flow reasoning response.") from None
