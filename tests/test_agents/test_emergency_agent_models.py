"""Tests for Emergency Agent reasoning and result models."""

import runpy

from copy import deepcopy
from pathlib import Path

import pytest

from pydantic import ValidationError

from agents.core.enums import (
    AgentName,
    EventType,
    FindingStatus,
)

from agents.core.models import (
    AgentFinding,
    AgentTrace,
    WorkflowError,
)

from agents.core.emergency_agent_models import (
    EmergencyReasoning,
    EmergencyAgentResult,
    EmergencyAgentState,
    SUPPORTED_EMERGENCY_EVENTS,
    OUTCOME_RECOMMENDATIONS,
    OUTCOME_FINDING_STATUS,
)

from agents.tools.emergency_capacity_assessor import (
    EmergencyCapacityAssessor,
)


make_evidence = runpy.run_path(
    str(
        Path(__file__).with_name(
            "test_emergency_demand_validator.py"
        )
    )
)["make_evidence"]


# =========================================================
# Test helpers
# =========================================================


def reasoning_payload(
    outcome="shortage_detected",
    counts=(5, 6, 2),
):

    dimensions = [
        name
        for name, count in zip(
            ("beds", "staff", "equipment"),
            counts,
        )
        if count is not None and count > 0
    ]

    return {
        "department_code": "ICU",
        "shift": "day",
        "outcome": outcome,
        "projected_bed_shortage": counts[0],
        "projected_staff_shortage": counts[1],
        "projected_equipment_shortage": counts[2],
        "shortage_dimensions": dimensions,
        "recommendation": OUTCOME_RECOMMENDATIONS[outcome],
        "evidence_refs": ["EVIDENCE-001"],
    }


def build_result(
    evidence,
    assessment=None,
    outcome=None,
    retain_evidence=True,
):

    agent_input = evidence.agent_input

    if assessment is not None:

        counts = (
            assessment.adjusted_bed_shortage,
            assessment.total_adjusted_staff_shortage,
            assessment.total_equipment_shortage,
        )

        if outcome is None:

            outcome = (
                "shortage_detected"
                if assessment.optimization_required
                else "no_shortage"
            )

    else:

        counts = (None, None, None)

        if outcome is None:
            outcome = "insufficient_data"

    references = [
        agent_input.context.context_id,
    ]

    requirements = (
        agent_input.context.resource_requirements
    )

    if requirements is not None:

        references.append(
            requirements.requirements_id
        )

    if retain_evidence:

        references = [
            evidence.evidence_id,
            *evidence.collect_evidence_refs(),
        ]

    if assessment is not None:

        references.extend([
            assessment.readiness_id,
            assessment.resolution_id,
            assessment.assessment_id,
        ])

    reasoning = reasoning_payload(
        outcome=outcome,
        counts=counts,
    )

    reasoning.update({
        "department_code": (
            agent_input.event.department_code
            .strip()
            .upper()
        ),
        "shift": agent_input.shift,
        "evidence_refs": references,
    })

    errors = []

    if outcome in (
        "insufficient_data",
        "failed",
    ):

        errors.append(
            WorkflowError(
                error_code="synthetic_test_error",
                message="Synthetic analysis unavailable.",
                agent_name=AgentName.EMERGENCY,
                retryable=True,
            )
        )

    return EmergencyAgentResult(
        agent_input=agent_input,
        outcome=outcome,
        evidence=(
            evidence
            if retain_evidence
            else None
        ),
        assessment=assessment,
        reasoning=EmergencyReasoning(
            **reasoning
        ),
        finding=AgentFinding(
            agent_name=AgentName.EMERGENCY,
            department_code=(
                agent_input.event.department_code
                .strip()
                .upper()
            ),
            status=OUTCOME_FINDING_STATUS[outcome],
            severity=(
                "info"
                if outcome == "no_shortage"
                else "warning"
            ),
            summary="Synthetic emergency analysis.",
            evidence_refs=references,
        ),
        errors=errors,
        traces=[
            AgentTrace(
                agent_name=AgentName.EMERGENCY,
                activity="analysis",
                message="Synthetic analysis completed.",
            )
        ],
    )


@pytest.fixture(scope="module")
def included_result():

    evidence = make_evidence(
        scope="included_in_forecast"
    )

    assessment = (
        EmergencyCapacityAssessor()
        .assess(evidence)
    )

    return build_result(
        evidence,
        assessment,
    )


@pytest.fixture(scope="module")
def additional_result():

    evidence = make_evidence(
        scope="additional_to_forecast"
    )

    assessment = (
        EmergencyCapacityAssessor()
        .assess(evidence)
    )

    return build_result(
        evidence,
        assessment,
    )


@pytest.fixture
def payload(additional_result):

    return additional_result.model_dump(
        mode="python"
    )


def reject(payload, message=None):

    with pytest.raises(
        ValidationError,
        match=message,
    ):

        EmergencyAgentResult.model_validate(
            payload
        )


# =========================================================
# 1. Outcome mappings
# =========================================================


def test_supported_event():

    assert SUPPORTED_EMERGENCY_EVENTS == {
        EventType.EMERGENCY_SURGE
    }


@pytest.mark.parametrize(
    "outcome,recommendation,status",
    [
        (
            "no_shortage",
            "continue_monitoring",
            FindingStatus.SUCCESS,
        ),
        (
            "shortage_detected",
            "request_optimization",
            FindingStatus.SUCCESS,
        ),
        (
            "insufficient_data",
            "retrieve_missing_evidence",
            FindingStatus.INSUFFICIENT_DATA,
        ),
        (
            "failed",
            "retry_analysis",
            FindingStatus.FAILED,
        ),
    ],
)
def test_outcome_mappings(
    outcome,
    recommendation,
    status,
):

    assert (
        OUTCOME_RECOMMENDATIONS[outcome]
        == recommendation
    )

    assert (
        OUTCOME_FINDING_STATUS[outcome]
        == status
    )


# =========================================================
# 2. Reasoning validation
# =========================================================


@pytest.mark.parametrize(
    "outcome,counts",
    [
        ("no_shortage", (0, 0, 0)),
        ("shortage_detected", (1, 0, 0)),
        ("shortage_detected", (0, 1, 0)),
        ("shortage_detected", (0, 0, 1)),
        ("shortage_detected", (1, 2, 0)),
        ("shortage_detected", (1, 0, 2)),
        ("shortage_detected", (0, 1, 2)),
        ("shortage_detected", (5, 6, 2)),
        ("insufficient_data", (None, None, None)),
        ("failed", (None, None, None)),
    ],
)
def test_valid_reasoning(outcome, counts):

    result = EmergencyReasoning.model_validate(
        reasoning_payload(outcome, counts)
    )

    assert result.outcome == outcome

    assert (
        result.projected_bed_shortage,
        result.projected_staff_shortage,
        result.projected_equipment_shortage,
    ) == counts


@pytest.mark.parametrize(
    "outcome,counts",
    [
        ("no_shortage", (1, 0, 0)),
        ("no_shortage", (0, 1, 0)),
        ("no_shortage", (0, 0, 1)),
        ("shortage_detected", (0, 0, 0)),
        ("shortage_detected", (None, 1, 1)),
        ("shortage_detected", (1, None, 1)),
        ("shortage_detected", (1, 1, None)),
        ("no_shortage", (None, 0, 0)),
        ("failed", (0, None, None)),
        ("failed", (None, 1, None)),
        ("insufficient_data", (None, None, 0)),
        ("insufficient_data", (1, 2, 3)),
    ],
)
def test_invalid_outcome_counts(
    outcome,
    counts,
):

    with pytest.raises(ValidationError):

        EmergencyReasoning.model_validate(
            reasoning_payload(outcome, counts)
        )


@pytest.mark.parametrize(
    "field",
    [
        "projected_bed_shortage",
        "projected_staff_shortage",
        "projected_equipment_shortage",
    ],
)
@pytest.mark.parametrize(
    "value",
    [-1, True, False, 1.5, "3"],
)
def test_strict_shortage_counts(
    field,
    value,
):

    data = reasoning_payload()

    data[field] = value

    with pytest.raises(ValidationError):

        EmergencyReasoning.model_validate(
            data
        )


@pytest.mark.parametrize(
    "recommendation",
    [
        "continue_monitoring",
        "retrieve_missing_evidence",
        "retry_analysis",
    ],
)
def test_incorrect_recommendation(
    recommendation,
):

    data = reasoning_payload()

    data["recommendation"] = recommendation

    with pytest.raises(
        ValidationError,
        match="Recommendation does not match",
    ):

        EmergencyReasoning.model_validate(
            data
        )


@pytest.mark.parametrize(
    "dimensions",
    [
        [],
        ["beds"],
        ["staff", "equipment"],
        ["staff", "beds", "equipment"],
        ["beds", "staff", "equipment", "beds"],
        ["inventory"],
    ],
)
def test_invalid_shortage_dimensions(
    dimensions,
):

    data = reasoning_payload()

    data["shortage_dimensions"] = dimensions

    with pytest.raises(ValidationError):

        EmergencyReasoning.model_validate(
            data
        )


@pytest.mark.parametrize(
    "references",
    [
        [],
        [""],
        ["   "],
        ["REF", "REF"],
    ],
)
def test_invalid_reasoning_references(
    references,
):

    data = reasoning_payload()

    data["evidence_refs"] = references

    with pytest.raises(ValidationError):

        EmergencyReasoning.model_validate(
            data
        )


@pytest.mark.parametrize(
    "outcome",
    ["failed", "insufficient_data"],
)
def test_standalone_failure_reasoning(
    outcome,
):

    data = reasoning_payload(
        outcome,
        (None, None, None),
    )

    data["evidence_refs"] = []

    result = EmergencyReasoning.model_validate(
        data
    )

    assert result.evidence_refs == []


# =========================================================
# 3. Valid complete results
# =========================================================


def test_included_result(included_result):

    result = included_result

    assert result.outcome == "shortage_detected"

    assert (
        result.reasoning.projected_bed_shortage,
        result.reasoning.projected_staff_shortage,
        result.reasoning.projected_equipment_shortage,
    ) == (2, 3, 2)

    assert result.finding.status == FindingStatus.SUCCESS


def test_additional_result(additional_result):

    result = additional_result

    assert result.outcome == "shortage_detected"

    assert (
        result.reasoning.projected_bed_shortage,
        result.reasoning.projected_staff_shortage,
        result.reasoning.projected_equipment_shortage,
    ) == (5, 6, 2)

    assert result.reasoning.shortage_dimensions == [
        "beds",
        "staff",
        "equipment",
    ]

    assert (
        result.reasoning.recommendation
        == "request_optimization"
    )


def test_result_properties(additional_result):

    result = additional_result

    assert result.event == result.agent_input.event

    assert result.shift == result.agent_input.shift

    assert result.department_code == "ICU"

    assert result.agent_name == "emergency_agent"


def test_result_evidence_chain(additional_result):

    result = additional_result

    expected = [
        result.evidence.evidence_id,
        *result.evidence.collect_evidence_refs(),
        result.assessment.readiness_id,
        result.assessment.resolution_id,
        result.assessment.assessment_id,
    ]

    assert result.collect_evidence_refs() == expected

    assert result.reasoning.evidence_refs == expected

    assert result.finding.evidence_refs == expected

    assert len(expected) == len(set(expected))


@pytest.mark.parametrize(
    "source",
    ["groq", "deterministic_fallback"],
)
def test_reasoning_source(payload, source):

    payload["reasoning_source"] = source

    result = EmergencyAgentResult.model_validate(
        payload
    )

    assert result.reasoning_source == source


# =========================================================
# 4. Unsuccessful results
# =========================================================


@pytest.mark.parametrize(
    "outcome",
    ["insufficient_data", "failed"],
)
@pytest.mark.parametrize(
    "retain_evidence",
    [True, False],
)
def test_unsuccessful_results(
    outcome,
    retain_evidence,
):

    evidence = make_evidence()

    result = build_result(
        evidence,
        outcome=outcome,
        retain_evidence=retain_evidence,
    )

    assert result.outcome == outcome

    assert result.assessment is None

    assert result.reasoning.projected_bed_shortage is None

    assert result.reasoning.projected_staff_shortage is None

    assert result.reasoning.projected_equipment_shortage is None

    assert result.errors

    assert result.optimization_performed is False

    assert (
        result.evidence is not None
    ) == retain_evidence


@pytest.mark.parametrize(
    "field",
    [
        "bed_result",
        "staff_result",
        "equipment_snapshot",
    ],
)
def test_partial_evidence_result(field):

    evidence = make_evidence()

    setattr(evidence, field, None)

    result = build_result(
        evidence,
        outcome="insufficient_data",
    )

    assert result.assessment is None

    assert getattr(result.evidence, field) is None

    assert result.errors


@pytest.mark.parametrize(
    "outcome",
    ["failed", "insufficient_data"],
)
def test_unsuccessful_requires_errors(outcome):

    result = build_result(
        make_evidence(),
        outcome=outcome,
    )

    data = result.model_dump(mode="python")

    data["errors"] = []

    reject(
        data,
        "requires structured errors",
    )


def test_success_requires_assessment(payload):

    payload["assessment"] = None

    reject(
        payload,
        "requires capacity assessment",
    )


def test_assessment_requires_evidence(payload):

    payload["evidence"] = None

    reject(
        payload,
        "requires emergency evidence",
    )


@pytest.mark.parametrize(
    "outcome",
    ["failed", "insufficient_data"],
)
def test_failure_cannot_claim_assessment(
    payload,
    outcome,
):

    payload["outcome"] = outcome

    payload["reasoning"].update({
        "outcome": outcome,
        "recommendation": (
            OUTCOME_RECOMMENDATIONS[outcome]
        ),
        "projected_bed_shortage": None,
        "projected_staff_shortage": None,
        "projected_equipment_shortage": None,
        "shortage_dimensions": [],
    })

    payload["finding"]["status"] = (
        OUTCOME_FINDING_STATUS[outcome]
    )

    reject(
        payload,
        "cannot claim a capacity assessment",
    )


# =========================================================
# 5. Context validation
# =========================================================


@pytest.mark.parametrize(
    "field,value,message",
    [
        (
            "department_code",
            "MED",
            "Reasoning department mismatch",
        ),
        (
            "shift",
            "night",
            "Reasoning shift mismatch",
        ),
    ],
)
def test_reasoning_context(
    payload,
    field,
    value,
    message,
):

    payload["reasoning"][field] = value

    reject(payload, message)


@pytest.mark.parametrize(
    "field,value",
    [
        ("event_id", "WRONG-EVENT"),
        ("context_id", "WRONG-CONTEXT"),
        ("department_code", "MED"),
        ("shift", "night"),
        ("forecast_hours", 12),
    ],
)
def test_assessment_context(
    payload,
    field,
    value,
):

    assessment = payload["assessment"]

    old_value = assessment[field]

    assessment[field] = value

    if field == "context_id":

        assessment["evidence_refs"] = [
            value if ref == old_value else ref
            for ref in assessment["evidence_refs"]
        ]

    reject(
        payload,
        f"Assessment {field} mismatch",
    )


def test_unsupported_event(payload):

    payload["agent_input"]["event"]["event_type"] = (
        "resource_check"
    )

    reject(payload)


def test_evidence_input_mismatch(payload):

    payload["agent_input"]["context"][
        "expected_arrivals"
    ] += 1

    reject(
        payload,
        "Emergency evidence input mismatch",
    )


# =========================================================
# 6. Evidence provenance
# =========================================================


def test_assessment_evidence_id(payload):

    payload["assessment"]["evidence_id"] = (
        "WRONG-EVIDENCE"
    )

    reject(
        payload,
        "Assessment evidence identifier mismatch",
    )


def test_assessment_requirements_id(payload):

    assessment = payload["assessment"]

    old = assessment["requirements_id"]

    assessment["requirements_id"] = (
        "WRONG-REQUIREMENTS"
    )

    assessment["evidence_refs"] = [
        "WRONG-REQUIREMENTS"
        if ref == old
        else ref
        for ref in assessment["evidence_refs"]
    ]

    reject(
        payload,
        "Assessment requirements identifier mismatch",
    )


def test_assessment_source_reference(payload):

    payload["assessment"]["source_reference"] = (
        "WRONG-SOURCE"
    )

    reject(
        payload,
        "Assessment requirement source mismatch",
    )


def test_extra_assessment_reference(payload):

    payload["assessment"]["evidence_refs"].append(
        "UNVERIFIED-REFERENCE"
    )

    reject(
        payload,
        "Assessment evidence references mismatch",
    )


@pytest.mark.parametrize(
    "field",
    ["reasoning", "finding"],
)
@pytest.mark.parametrize(
    "mutation",
    ["missing", "extra", "duplicate", "blank"],
)
def test_result_reference_corruption(
    payload,
    field,
    mutation,
):

    refs = payload[field]["evidence_refs"]

    if mutation == "missing":

        refs.pop()

    elif mutation == "extra":

        refs.append("UNVERIFIED")

    elif mutation == "duplicate":

        refs.append(refs[0])

    else:

        refs.append("   ")

    reject(payload)


@pytest.mark.parametrize(
    "field",
    ["readiness_id", "resolution_id", "assessment_id"],
)
def test_changed_assessment_identifier(
    payload,
    field,
):

    payload["assessment"][field] = "WRONG-ID"

    reject(
        payload,
        "Emergency result evidence references mismatch",
    )


def test_duplicate_chain_identifier(payload):

    payload["assessment"]["readiness_id"] = (
        payload["assessment"]["resolution_id"]
    )

    reject(
        payload,
        "Duplicate evidence identifiers",
    )


# =========================================================
# 7. Resource calculation consistency
# =========================================================


@pytest.mark.parametrize(
    "field",
    [
        "projected_bed_shortage",
        "projected_staff_shortage",
        "projected_equipment_shortage",
    ],
)
def test_reasoning_count_mismatch(
    payload,
    field,
):

    payload["reasoning"][field] += 1

    reject(
        payload,
        "Reasoning shortage counts mismatch",
    )


def test_bed_demand_tampering(payload):

    bed = payload["assessment"]["bed_assessment"]

    bed["baseline_demand"] += 1
    bed["adjusted_demand"] += 1
    bed["baseline_shortage"] += 1
    bed["adjusted_shortage"] += 1

    reject(
        payload,
        "Bed assessment baseline_demand mismatch",
    )


def test_bed_increment_tampering(payload):

    bed = payload["assessment"]["bed_assessment"]

    bed["incremental_demand"] += 1
    bed["adjusted_demand"] += 1
    bed["adjusted_shortage"] += 1

    reject(
        payload,
        "Bed assessment incremental_demand mismatch",
    )


def test_staff_requirement_tampering(payload):

    role = next(
        item
        for item in payload["assessment"]["staff_assessments"]
        if item["role"] == "doctor"
    )

    role["baseline_required_staff"] += 1
    role["adjusted_required_staff"] += 1
    role["baseline_shortage"] += 1
    role["adjusted_shortage"] += 1

    reject(
        payload,
        "Staff role doctor baseline_required_staff mismatch",
    )


def test_staff_increment_tampering(payload):

    role = next(
        item
        for item in payload["assessment"]["staff_assessments"]
        if item["role"] == "doctor"
    )

    role["incremental_required_staff"] += 1
    role["adjusted_required_staff"] += 1
    role["adjusted_shortage"] += 1

    reject(
        payload,
        "Staff role doctor incremental_required_staff mismatch",
    )


def test_missing_staff_role(payload):

    payload["assessment"]["staff_assessments"].pop()

    reject(
        payload,
        "Staff assessment role mismatch",
    )


def test_missing_equipment_category(payload):

    payload["assessment"]["equipment_assessments"].pop()

    reject(
        payload,
        "Equipment requirement categories mismatch",
    )


def test_equipment_requirement_tampering(payload):

    item = payload["assessment"][
        "equipment_assessments"
    ][0]

    item["required_equipment"] += 1

    item["projected_shortage"] = max(
        0,
        item["required_equipment"]
        - item["available_equipment"],
    )

    reject(
        payload,
        "required_equipment mismatch",
    )


def test_equipment_observed_total_tampering(payload):

    item = payload["assessment"][
        "equipment_assessments"
    ][0]

    item["observed_total_equipment"] += 1

    reject(
        payload,
        "observed_total_equipment mismatch",
    )


# =========================================================
# 8. Finding, error and trace consistency
# =========================================================


@pytest.mark.parametrize(
    "field,value,message",
    [
        (
            "agent_name",
            "bed_agent",
            "Finding agent mismatch",
        ),
        (
            "department_code",
            "MED",
            "Finding department mismatch",
        ),
        (
            "status",
            "failed",
            "Finding status mismatch",
        ),
    ],
)
def test_finding_validation(
    payload,
    field,
    value,
    message,
):

    payload["finding"][field] = value

    reject(payload, message)


def test_trace_agent_mismatch(payload):

    payload["traces"][0]["agent_name"] = (
        "staff_agent"
    )

    reject(
        payload,
        "Trace agent mismatch",
    )


def test_error_agent_mismatch(payload):

    payload["errors"] = [
        WorkflowError(
            error_code="synthetic_error",
            message="Synthetic error.",
            agent_name=AgentName.BED,
        ).model_dump(mode="python")
    ]

    reject(
        payload,
        "Error agent mismatch",
    )


@pytest.mark.parametrize(
    "agent_name",
    [None, AgentName.EMERGENCY],
)
def test_allowed_error_agent(agent_name):

    result = build_result(
        make_evidence(),
        outcome="failed",
    )

    data = result.model_dump(mode="python")

    data["errors"][0]["agent_name"] = agent_name

    restored = EmergencyAgentResult.model_validate(
        data
    )

    assert restored.errors[0].agent_name == agent_name


# =========================================================
# 9. Safety flags
# =========================================================


@pytest.mark.parametrize(
    "field,value",
    [
        ("synthetic_only", False),
        ("executable", True),
        ("execution_performed", True),
        ("resource_change_requires_approval", False),
        ("backend_revalidation_required", False),
        ("optimization_performed", True),
    ],
)
def test_safety_flag_override(
    payload,
    field,
    value,
):

    payload[field] = value

    reject(payload)


@pytest.mark.parametrize(
    "fixture_name",
    ["included_result", "additional_result"],
)
def test_safety_flags(request, fixture_name):

    result = request.getfixturevalue(
        fixture_name
    )

    assert result.synthetic_only is True

    assert result.executable is False

    assert result.execution_performed is False

    assert result.resource_change_requires_approval is True

    assert result.backend_revalidation_required is True

    assert result.optimization_performed is False


def test_extra_execution_payload_rejected(payload):

    payload["execution_command"] = {
        "allocate_beds": 5,
    }

    reject(payload)


# =========================================================
# 10. Nested revalidation and serialization
# =========================================================


@pytest.mark.parametrize(
    "fixture_name",
    ["included_result", "additional_result"],
)
def test_json_roundtrip(request, fixture_name):

    result = request.getfixturevalue(
        fixture_name
    )

    restored = (
        EmergencyAgentResult.model_validate_json(
            result.model_dump_json()
        )
    )

    assert restored == result

    assert restored.collect_evidence_refs() == (
        result.collect_evidence_refs()
    )


def test_validated_copy(additional_result):

    copied = additional_result.validated_copy()

    assert copied == additional_result

    assert copied is not additional_result

    assert copied.evidence is not additional_result.evidence

    assert copied.assessment is not additional_result.assessment

    assert copied.reasoning is not additional_result.reasoning


def test_copy_independence(additional_result):

    copied = additional_result.validated_copy()

    before = additional_result.model_dump(
        mode="python"
    )

    copied.reasoning.evidence_refs.append(
        "COPY-ONLY"
    )

    assert additional_result.model_dump(
        mode="python"
    ) == before


def test_corrupted_nested_reasoning(
    additional_result,
    payload,
):

    reasoning = additional_result.reasoning.model_copy(
        deep=True
    )

    reasoning.evidence_refs.append(
        reasoning.evidence_refs[0]
    )

    payload["reasoning"] = reasoning

    reject(
        payload,
        "Duplicate reasoning evidence references",
    )


def test_corrupted_nested_assessment(
    additional_result,
    payload,
):

    assessment = additional_result.assessment.model_copy(
        deep=True
    )

    object.__setattr__(
        assessment.bed_assessment,
        "adjusted_shortage",
        999,
    )

    payload["assessment"] = assessment

    reject(
        payload,
        "Adjusted bed shortage is inconsistent",
    )


def test_corrupted_nested_finding(
    additional_result,
    payload,
):

    finding = additional_result.finding.model_copy(
        deep=True
    )

    object.__setattr__(
        finding,
        "summary",
        "",
    )

    payload["finding"] = finding

    reject(payload)


def test_corrupted_nested_trace(
    additional_result,
    payload,
):

    trace = additional_result.traces[0].model_copy(
        deep=True
    )

    object.__setattr__(
        trace,
        "message",
        "",
    )

    payload["traces"] = [trace]

    reject(payload)


def test_validated_copy_rejects_corruption(
    additional_result,
):

    copied = additional_result.model_copy(
        deep=True
    )

    copied.reasoning.evidence_refs.append(
        "CORRUPTED"
    )

    with pytest.raises(ValidationError):

        copied.validated_copy()


def test_validation_does_not_mutate_payload(payload):

    before = deepcopy(payload)

    EmergencyAgentResult.model_validate(
        payload
    )

    assert payload == before


def test_independent_result_instances(payload):

    first = EmergencyAgentResult.model_validate(
        payload
    )

    second = EmergencyAgentResult.model_validate(
        payload
    )

    first.reasoning.evidence_refs.append(
        "FIRST-ONLY"
    )

    assert "FIRST-ONLY" not in (
        second.reasoning.evidence_refs
    )


# =========================================================
# 11. Internal graph state
# =========================================================


def test_emergency_state_fields():

    expected = {
        "run_id",
        "agent_input",
        "bed_result",
        "staff_result",
        "equipment_snapshot",
        "evidence",
        "assessment",
        "outcome",
        "reasoning",
        "reasoning_source",
        "finding",
        "errors",
        "traces",
        "result",
    }

    assert set(
        EmergencyAgentState.__annotations__
    ) == expected

    assert EmergencyAgentState.__total__ is False


def test_result_can_be_stored_in_state(
    additional_result,
):

    state: EmergencyAgentState = {
        "run_id": additional_result.run_id,
        "outcome": additional_result.outcome,
        "result": additional_result.model_dump(
            mode="json"
        ),
    }

    restored = EmergencyAgentResult.model_validate(
        state["result"]
    )

    assert restored == additional_result



# =========================================================
# 12. Cross-evidence demand hardening
# =========================================================


def replace_resource_requirements(data, requirements):
    """Keep both copies of the input synchronized."""

    data["agent_input"]["context"][
        "resource_requirements"
    ] = deepcopy(requirements)

    data["evidence"]["agent_input"]["context"][
        "resource_requirements"
    ] = deepcopy(requirements)


def test_included_bed_requirement_exceeds_forecast(
    included_result,
):

    data = included_result.model_dump(mode="python")

    requirements = deepcopy(
        data["agent_input"]["context"][
            "resource_requirements"
        ]
    )

    baseline = data["assessment"][
        "bed_assessment"
    ]["baseline_demand"]

    requirements["required_beds"] = baseline + 1

    replace_resource_requirements(
        data,
        requirements,
    )

    reject(data)


@pytest.mark.parametrize(
    "role",
    ["doctor", "nurse"],
)
def test_included_staff_requirement_exceeds_forecast(
    included_result,
    role,
):

    data = included_result.model_dump(mode="python")

    requirements = deepcopy(
        data["agent_input"]["context"][
            "resource_requirements"
        ]
    )

    baseline = next(
        item["baseline_required_staff"]
        for item in data["assessment"][
            "staff_assessments"
        ]
        if item["role"] == role
    )

    requirement = next(
        item
        for item in requirements[
            "staff_requirements"
        ]
        if item["role"] == role
    )

    requirement["required_staff"] = baseline + 1

    replace_resource_requirements(
        data,
        requirements,
    )

    reject(data)


@pytest.mark.parametrize(
    "fixture_name",
    ["included_result", "additional_result"],
)
def test_unknown_positive_staff_requirement(
    request,
    fixture_name,
):

    result = request.getfixturevalue(
        fixture_name
    )

    data = result.model_dump(mode="python")

    requirements = deepcopy(
        data["agent_input"]["context"][
            "resource_requirements"
        ]
    )

    requirements["staff_requirements"].append({
        "role": "unforecasted_synthetic_role",
        "required_staff": 1,
    })

    replace_resource_requirements(
        data,
        requirements,
    )

    reject(data)


@pytest.mark.parametrize(
    "fixture_name",
    ["included_result", "additional_result"],
)
def test_unknown_zero_staff_requirement_allowed(
    request,
    fixture_name,
):

    result = request.getfixturevalue(
        fixture_name
    )

    data = result.model_dump(mode="python")

    requirements = deepcopy(
        data["agent_input"]["context"][
            "resource_requirements"
        ]
    )

    requirements["staff_requirements"].append({
        "role": "unforecasted_synthetic_role",
        "required_staff": 0,
    })

    replace_resource_requirements(
        data,
        requirements,
    )

    restored = EmergencyAgentResult.model_validate(
        data
    )

    assert restored.outcome == result.outcome

    assert restored.reasoning == result.reasoning

    assert restored.assessment == result.assessment


def test_included_requirements_equal_baseline(
    included_result,
):

    data = included_result.model_dump(mode="python")

    requirements = deepcopy(
        data["agent_input"]["context"][
            "resource_requirements"
        ]
    )

    requirements["required_beds"] = (
        data["assessment"]["bed_assessment"][
            "baseline_demand"
        ]
    )

    baseline_roles = {
        item["role"]: item["baseline_required_staff"]
        for item in data["assessment"][
            "staff_assessments"
        ]
    }

    for item in requirements["staff_requirements"]:

        item["required_staff"] = baseline_roles[
            item["role"]
        ]

    replace_resource_requirements(
        data,
        requirements,
    )

    restored = EmergencyAgentResult.model_validate(
        data
    )

    assert restored.assessment == included_result.assessment

    assert restored.reasoning == included_result.reasoning



# =========================================================
# 13. Complete zero-shortage scenarios
# =========================================================

from agents.bed_agent import BedAgent
from agents.staff_agent import StaffAgent

from agents.core.models import (
    HospitalEvent,
    BedResource,
    utc_now,
)

from agents.core.staff_models import StaffResource

from agents.core.staff_agent_models import StaffAgentInput

from agents.core.emergency_models import (
    EmergencyAgentInput,
    EmergencyContext,
    EmergencyEvidence,
)

from agents.core.emergency_requirement_models import (
    EmergencyResourceRequirements,
)

from agents.tools.mock_provider import MockResourceProvider

from agents.tools.mock_staff_provider import MockStaffProvider

from agents.tools.mock_forecast_provider import (
    MockForecastProvider,
)

from agents.tools.mock_staff_forecast_provider import (
    MockStaffForecastProvider,
)

from agents.tools.mock_equipment_provider import (
    MockEquipmentProvider,
)

from agents.tools.resource_adapter import ResourceAdapter

from agents.tools.staff_resource_adapter import (
    StaffResourceAdapter,
)

from agents.tools.forecasting_adapter import (
    ForecastingAdapter,
)

from agents.tools.staff_forecasting_adapter import (
    StaffForecastingAdapter,
)

from agents.tools.equipment_resource_adapter import (
    EquipmentResourceAdapter,
)


class SufficientBedResourceProvider(MockResourceProvider):
    """Test-only provider with six available ICU beds."""

    def list_beds(self, department_code):

        if department_code != "ICU":
            raise ValueError(
                "Synthetic fixture supports ICU only."
            )

        observed_at = utc_now()

        return [
            BedResource(
                bed_number=f"TEST-ICU-BED-{index:03d}",
                department_code="ICU",
                ward_type="ICU",
                status="available",
                is_critical=True,
                updated_at=observed_at,
            )
            for index in range(1, 7)
        ]


class SufficientStaffResourceProvider(MockStaffProvider):
    """Test-only provider with sufficient assigned coverage."""

    def list_staff(self, department_code, shift):

        if department_code != "ICU" or shift != "day":
            raise ValueError(
                "Synthetic fixture supports ICU day shift only."
            )

        observed_at = utc_now()

        resources = []

        for role, count in (
            ("doctor", 4),
            ("nurse", 5),
        ):

            for index in range(1, count + 1):

                resources.append(
                    StaffResource(
                        employee_code=(
                            f"TEST-ICU-{role.upper()}-{index:03d}"
                        ),
                        department_code="ICU",
                        role=role,
                        shift="day",
                        availability_status="available",
                        workload_score=20.0,
                        updated_at=observed_at,
                    )
                )

        return resources


def make_zero_shortage_evidence(scope):
    """Run actual agents against sufficient synthetic capacity."""

    event = HospitalEvent(
        event_type="emergency_surge",
        department_code="ICU",
        description="Synthetic sufficient-capacity scenario.",
        forecast_hours=6,
    )

    requirements = EmergencyResourceRequirements(
        source_reference="SCENARIO-ZERO-SHORTAGE",
        required_beds=1,
        staff_requirements=[
            {
                "role": "doctor",
                "required_staff": 1,
            },
            {
                "role": "nurse",
                "required_staff": 1,
            },
        ],
        equipment_requirements=[
            {
                "category": "ventilator",
                "required_equipment": 1,
            },
        ],
    )

    context = EmergencyContext(
        expected_arrivals=1,
        demand_scope=scope,
        resource_requirements=requirements,
    )

    agent_input = EmergencyAgentInput(
        event=event,
        shift="day",
        context=context,
    )

    bed_agent = BedAgent(
        resources=ResourceAdapter(
            SufficientBedResourceProvider()
        ),
        forecasts=ForecastingAdapter(
            MockForecastProvider()
        ),
    )

    staff_agent = StaffAgent(
        resources=StaffResourceAdapter(
            SufficientStaffResourceProvider()
        ),
        forecasts=StaffForecastingAdapter(
            MockStaffForecastProvider()
        ),
    )

    bed_result = bed_agent.run(event)

    staff_result = staff_agent.run(
        StaffAgentInput(
            event=event,
            shift="day",
        )
    )

    assert bed_result.outcome == "no_shortage"

    assert staff_result.outcome == "no_shortage"

    assert bed_result.snapshot is not None

    assert bed_result.assessment is not None

    assert staff_result.snapshot is not None

    assert staff_result.assessment is not None

    equipment_snapshot = EquipmentResourceAdapter(
        MockEquipmentProvider()
    ).get_equipment_snapshot("ICU")

    return EmergencyEvidence(
        agent_input=agent_input,
        bed_result=bed_result,
        staff_result=staff_result,
        equipment_snapshot=equipment_snapshot,
    )


@pytest.fixture(
    scope="module",
    params=[
        "included_in_forecast",
        "additional_to_forecast",
    ],
)
def zero_shortage_result(request):

    evidence = make_zero_shortage_evidence(
        request.param
    )

    assessment = (
        EmergencyCapacityAssessor()
        .assess(evidence)
    )

    return build_result(
        evidence,
        assessment,
    )


def test_zero_shortage_complete_result(
    zero_shortage_result,
):

    result = zero_shortage_result

    assert result.outcome == "no_shortage"

    assert result.assessment is not None

    assert result.evidence is not None

    assert result.errors == []

    assert result.reasoning.recommendation == (
        "continue_monitoring"
    )

    assert result.finding.status == (
        FindingStatus.SUCCESS
    )

    assert result.finding.severity == "info"


def test_zero_shortage_bed_capacity(
    zero_shortage_result,
):

    assessment = (
        zero_shortage_result.assessment
        .bed_assessment
    )

    assert assessment.available_beds == 6

    assert assessment.baseline_demand == 3

    assert assessment.baseline_shortage == 0

    assert assessment.adjusted_shortage == 0

    if (
        zero_shortage_result.assessment.demand_scope
        == "included_in_forecast"
    ):

        assert assessment.incremental_demand == 0

        assert assessment.adjusted_demand == 3

    else:

        assert assessment.incremental_demand == 1

        assert assessment.adjusted_demand == 4


def test_zero_shortage_staff_capacity(
    zero_shortage_result,
):

    assessment = zero_shortage_result.assessment

    roles = {
        item.role: item
        for item in assessment.staff_assessments
    }

    assert roles["doctor"].assumed_coverage == 4

    assert roles["nurse"].assumed_coverage == 5

    assert roles["doctor"].baseline_required_staff == 2

    assert roles["nurse"].baseline_required_staff == 3

    assert assessment.total_baseline_staff_shortage == 0

    assert assessment.total_adjusted_staff_shortage == 0

    included = (
        assessment.demand_scope
        == "included_in_forecast"
    )

    assert roles["doctor"].adjusted_required_staff == (
        2 if included else 3
    )

    assert roles["nurse"].adjusted_required_staff == (
        3 if included else 4
    )


def test_zero_shortage_equipment_capacity(
    zero_shortage_result,
):

    equipment = (
        zero_shortage_result.assessment
        .equipment_assessments
    )

    assert len(equipment) == 1

    ventilator = equipment[0]

    assert ventilator.category == "ventilator"

    assert ventilator.required_equipment == 1

    assert ventilator.observed_total_equipment == 2

    assert ventilator.available_equipment == 1

    assert ventilator.projected_shortage == 0


def test_zero_shortage_reasoning(
    zero_shortage_result,
):

    reasoning = zero_shortage_result.reasoning

    assert reasoning.projected_bed_shortage == 0

    assert reasoning.projected_staff_shortage == 0

    assert reasoning.projected_equipment_shortage == 0

    assert reasoning.shortage_dimensions == []

    assert reasoning.recommendation == (
        "continue_monitoring"
    )

    assert (
        zero_shortage_result.assessment
        .optimization_required
        is False
    )


def test_zero_shortage_evidence_chain(
    zero_shortage_result,
):

    result = zero_shortage_result

    references = result.collect_evidence_refs()

    assert references

    assert len(references) == len(set(references))

    assert result.reasoning.evidence_refs == references

    assert result.finding.evidence_refs == references

    assert result.assessment.assessment_id in references

    assert result.evidence.evidence_id in references


def test_zero_shortage_safety(
    zero_shortage_result,
):

    result = zero_shortage_result

    assert result.synthetic_only is True

    assert result.executable is False

    assert result.execution_performed is False

    assert result.optimization_performed is False

    assert result.resource_change_requires_approval is True

    assert result.backend_revalidation_required is True


def test_zero_shortage_json_roundtrip(
    zero_shortage_result,
):

    restored = EmergencyAgentResult.model_validate_json(
        zero_shortage_result.model_dump_json()
    )

    assert restored == zero_shortage_result

    assert restored.outcome == "no_shortage"

    assert restored.validated_copy() == restored


def test_zero_shortage_rejects_false_shortage(
    zero_shortage_result,
):

    data = zero_shortage_result.model_dump(
        mode="python"
    )

    data["outcome"] = "shortage_detected"

    data["reasoning"].update({
        "outcome": "shortage_detected",
        "recommendation": "request_optimization",
        "projected_bed_shortage": 1,
        "shortage_dimensions": ["beds"],
    })

    reject(data)


def test_zero_shortage_rejects_missing_assessment(
    zero_shortage_result,
):

    data = zero_shortage_result.model_dump(
        mode="python"
    )

    data["assessment"] = None

    reject(data)


def test_zero_shortage_rejects_execution_claim(
    zero_shortage_result,
):

    data = zero_shortage_result.model_dump(
        mode="python"
    )

    data["execution_performed"] = True

    reject(data)
