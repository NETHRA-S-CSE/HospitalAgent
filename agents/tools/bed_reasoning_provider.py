"""Optional structured Groq reasoning for the Bed Agent."""

import json

from typing import Protocol

from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
)

from agents.llm import get_llm

from agents.core.bed_agent_models import BedReasoning

from agents.prompts.bed_prompt import BED_SYSTEM_PROMPT


class BedReasoningProvider(Protocol):

    def reason(
        self,
        evidence: dict,
    ) -> BedReasoning | dict:
        ...


class GroqBedReasoningProvider:

    def reason(
        self,
        evidence: dict,
    ) -> BedReasoning:

        structured_llm = get_llm().with_structured_output(
            BedReasoning,
            method="json_schema",
        )

        messages = [
            SystemMessage(
                content=BED_SYSTEM_PROMPT
            ),

            HumanMessage(
                content=(
                    "Interpret the following synthetic "
                    "computational evidence:\n\n"
                    + json.dumps(
                        evidence,
                        ensure_ascii=False,
                        indent=2,
                    )
                )
            ),
        ]

        response = structured_llm.invoke(messages)

        if isinstance(response, BedReasoning):

            return BedReasoning.model_validate(
                response.model_dump()
            )

        return BedReasoning.model_validate(response)
