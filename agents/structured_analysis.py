
import json

from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
)

from agents.llm import get_llm
from agents.prompts.common import COMMON_SYSTEM_PROMPT

from agents.schemas import (
    LLMResourceAnalysis,
    StructuredAnalysisResult,
)

from agents.workflow_demo import build_demo_workflow


def create_fallback_analysis(
    state: dict,
) -> LLMResourceAnalysis:

    shortage = state["projected_shortage"]

    if shortage > 0:

        risks = [
            "capacity_shortage",
            "possible_admission_delays",
        ]

        investigations = [
            "verify_forecast",
            "check_bed_availability",
            "check_staff_availability",
            "check_equipment_availability",
            "request_optimization",
        ]

    else:

        risks = []

        investigations = [
            "continue_monitoring",
        ]

    return LLMResourceAnalysis(
        department=state["department"],
        projected_shortage=shortage,
        risks=risks,
        investigations=investigations,
    )


def validate_llm_analysis(
    analysis: LLMResourceAnalysis,
    state: dict,
) -> bool:

    if analysis.department != state["department"]:
        return False

    if (
        analysis.projected_shortage
        != state["projected_shortage"]
    ):
        return False

    if not analysis.investigations:
        return False

    if len(analysis.risks) != len(
        set(analysis.risks)
    ):
        return False

    if len(analysis.investigations) != len(
        set(analysis.investigations)
    ):
        return False

    if state["projected_shortage"] > 0:

        required_investigations = {
            "verify_forecast",
            "check_bed_availability",
            "request_optimization",
        }

        if "capacity_shortage" not in analysis.risks:
            return False

        if not required_investigations.issubset(
            analysis.investigations
        ):
            return False

    else:

        if "capacity_shortage" in analysis.risks:
            return False

        if (
            "continue_monitoring"
            not in analysis.investigations
        ):
            return False

    return True


def request_structured_analysis(
    state: dict,
) -> LLMResourceAnalysis:

    llm = get_llm()

    structured_llm = llm.with_structured_output(
        LLMResourceAnalysis,
        method="json_schema",
    )

    hospital_data = {
        "data_source": "synthetic_demo",
        "department": state["department"],
        "total_beds": state["total_beds"],
        "occupied_beds": state["occupied_beds"],
        "available_beds": state["available_beds"],
        "occupancy_rate": state["occupancy_rate"],
        "additional_admissions": (
            state["additional_admissions"]
        ),
        "projected_shortage": (
            state["projected_shortage"]
        ),
        "assumed_departures": 0,
    }

    prompt = f"""
    Analyze this synthetic hospital resource state:

    {json.dumps(hospital_data, indent=2)}

    Rules:

    1. Copy the supplied department exactly.

    2. Copy the projected shortage exactly.
       Do not recalculate or change it.

    3. Select only risks and investigations
       permitted by the response schema.

    4. If shortage is greater than zero,
       include capacity_shortage and these
       required investigations:

       - verify_forecast
       - check_bed_availability
       - request_optimization

    5. If shortage is zero, do not include
       capacity_shortage. Include
       continue_monitoring.

    6. Do not repeat list entries.

    7. Do not generate executable actions.

    8. Staffing and equipment risks are
       possible risks, not confirmed shortages.

    Return the requested structured response.
    """

    response = structured_llm.invoke(
        [
            SystemMessage(
                content=COMMON_SYSTEM_PROMPT
            ),
            HumanMessage(content=prompt),
        ]
    )

    return LLMResourceAnalysis.model_validate(
        response
    )


def analyze_hospital_resources(
    hospital_data: dict,
) -> StructuredAnalysisResult:

    graph = build_demo_workflow()

    state = graph.invoke(hospital_data)

    if not state.get("is_valid"):

        raise ValueError(
            "Invalid hospital resource input."
        )

    source = "groq"
    error_code = None

    try:

        analysis = request_structured_analysis(
            state
        )

    except Exception:

        analysis = create_fallback_analysis(
            state
        )

        source = "deterministic_fallback"
        error_code = "llm_failure"

    else:

        if not validate_llm_analysis(
            analysis,
            state,
        ):

            analysis = create_fallback_analysis(
                state
            )

            source = "deterministic_fallback"
            error_code = "inconsistent_response"

    return StructuredAnalysisResult(
        department=state["department"],
        total_beds=state["total_beds"],
        occupied_beds=state["occupied_beds"],
        available_beds=state["available_beds"],
        occupancy_rate=state["occupancy_rate"],
        projected_shortage=(
            state["projected_shortage"]
        ),
        status=state["status"],
        risks=analysis.risks,
        investigations=analysis.investigations,
        analysis_source=source,
        error_code=error_code,
    )
