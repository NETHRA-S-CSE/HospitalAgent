
"""
HospitalAgent - Member 1
First LangGraph demonstration workflow.

Uses synthetic data and deterministic calculations.
No external API calls or resource-changing actions.

Run:
    python -m agents.workflow_demo
"""

import json

from langgraph.graph import StateGraph, START, END
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    model_validator,
)

from agents.state import DemoWorkflowState


# -------------------------------------------------
# 1. Input validation schema
# -------------------------------------------------

class DemoHospitalInput(BaseModel):

    model_config = ConfigDict(
        strict=True,
        str_strip_whitespace=True,
    )

    department: str = Field(min_length=1)

    total_beds: int = Field(gt=0)

    occupied_beds: int = Field(ge=0)

    additional_admissions: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_capacity(self):

        if self.occupied_beds > self.total_beds:
            raise ValueError(
                "Occupied beds cannot exceed "
                "total bed capacity."
            )

        return self


# -------------------------------------------------
# 2. Validation node
# -------------------------------------------------

def validate_input(
    state: DemoWorkflowState,
) -> dict:

    try:
        validated = DemoHospitalInput.model_validate(
            state
        )

        return {
            **validated.model_dump(),
            "is_valid": True,
            "errors": [],
        }

    except ValidationError as error:

        errors = []

        for item in error.errors():

            location = ".".join(
                str(part)
                for part in item["loc"]
            )

            errors.append(
                f"{location or 'input'}: "
                f"{item['msg']}"
            )

        return {
            "is_valid": False,
            "errors": errors,
        }


# -------------------------------------------------
# 3. Validation routing
# -------------------------------------------------

def route_after_validation(
    state: DemoWorkflowState,
) -> str:

    if state["is_valid"]:
        return "calculate_resources"

    return "handle_invalid_input"


# -------------------------------------------------
# 4. Resource calculation node
# -------------------------------------------------

def calculate_resources(
    state: DemoWorkflowState,
) -> dict:

    total = state["total_beds"]

    occupied = state["occupied_beds"]

    additional = state["additional_admissions"]

    available = total - occupied

    occupancy_rate = round(
        occupied / total * 100,
        2,
    )

    projected_shortage = max(
        0,
        additional - available,
    )

    return {
        "available_beds": available,
        "occupancy_rate": occupancy_rate,
        "projected_shortage": projected_shortage,
    }


# -------------------------------------------------
# 5. Shortage routing
# -------------------------------------------------

def route_after_calculation(
    state: DemoWorkflowState,
) -> str:

    if state["projected_shortage"] > 0:
        return "generate_shortage_alert"

    return "generate_normal_response"


# -------------------------------------------------
# 6. Shortage alert node
# -------------------------------------------------

def generate_shortage_alert(
    state: DemoWorkflowState,
) -> dict:

    department = state["department"]

    shortage = state["projected_shortage"]

    return {
        "status": "shortage_detected",

        "recommendation": (
            f"{department} has a projected "
            f"shortage of {shortage} bed(s). "
            "Retrieve verified resource availability "
            "and request a constraint-aware "
            "optimization plan. "
            "Any subsequent resource-changing action "
            "requires authorized human approval."
        ),

        "requires_approval": False,
    }


# -------------------------------------------------
# 7. Normal response node
# -------------------------------------------------

def generate_normal_response(
    state: DemoWorkflowState,
) -> dict:

    department = state["department"]

    return {
        "status": "no_projected_shortage",

        "recommendation": (
            f"No bed shortage is projected for "
            f"{department} under the supplied "
            "assumptions. Continue monitoring "
            "resource availability."
        ),

        "requires_approval": False,
    }


# -------------------------------------------------
# 8. Invalid input node
# -------------------------------------------------

def handle_invalid_input(
    state: DemoWorkflowState,
) -> dict:

    return {
        "status": "invalid_input",

        "recommendation": (
            "Hospital input data is invalid. "
            "Correct the input before proceeding."
        ),

        "requires_approval": False,
    }


# -------------------------------------------------
# 9. Build the LangGraph workflow
# -------------------------------------------------

def build_demo_workflow():

    workflow = StateGraph(DemoWorkflowState)

    # Register processing nodes
    workflow.add_node(
        "validate_input",
        validate_input,
    )

    workflow.add_node(
        "calculate_resources",
        calculate_resources,
    )

    workflow.add_node(
        "generate_shortage_alert",
        generate_shortage_alert,
    )

    workflow.add_node(
        "generate_normal_response",
        generate_normal_response,
    )

    workflow.add_node(
        "handle_invalid_input",
        handle_invalid_input,
    )

    # Entry point
    workflow.add_edge(
        START,
        "validate_input",
    )

    # Conditional validation routing
    workflow.add_conditional_edges(
        "validate_input",
        route_after_validation,
        {
            "calculate_resources":
                "calculate_resources",

            "handle_invalid_input":
                "handle_invalid_input",
        },
    )

    # Conditional shortage routing
    workflow.add_conditional_edges(
        "calculate_resources",
        route_after_calculation,
        {
            "generate_shortage_alert":
                "generate_shortage_alert",

            "generate_normal_response":
                "generate_normal_response",
        },
    )

    # Exit points
    workflow.add_edge(
        "generate_shortage_alert",
        END,
    )

    workflow.add_edge(
        "generate_normal_response",
        END,
    )

    workflow.add_edge(
        "handle_invalid_input",
        END,
    )

    return workflow.compile()


# -------------------------------------------------
# 10. Demonstration
# -------------------------------------------------

def main():

    graph = build_demo_workflow()

    hospital_data = {
        "department": "ICU",
        "total_beds": 20,
        "occupied_beds": 18,
        "additional_admissions": 5,
    }

    print("\n" + "=" * 60)
    print("HOSPITALAGENT - LANGGRAPH DEMONSTRATION")
    print("=" * 60)

    print("\nInput:")
    print(json.dumps(hospital_data, indent=2))

    result = graph.invoke(hospital_data)

    print("\nFinal workflow state:")
    print(json.dumps(result, indent=2))

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
