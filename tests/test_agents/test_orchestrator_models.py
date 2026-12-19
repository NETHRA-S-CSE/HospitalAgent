"""Internal request and post-join validation, including model instances."""

from copy import deepcopy

import pytest
from pydantic import ValidationError

from agents.core.emergency_models import EmergencyContext
from agents.core.enums import StaffShift
from agents.core.hospital_state import create_initial_state
from agents.core.models import HospitalEvent
from agents.core.orchestrator_models import OrchestratorRequest, OrchestratorResult
from agents.demo_orchestrator import build_scenario
from agents.orchestrator import aggregate_results


def event(kind="resource_check", **changes):
    return {
        "event_type": kind, "department_code": " icu ", "event_id": "exercise",
        "forecast_hours": 7, "description": "Synthetic operational test", **changes,
    }


@pytest.mark.parametrize("value", [
    None, {}, "ICU", event("unknown"), event(description=" "), event(department_code=""),
    event(forecast_hours=0), event(forecast_hours=25), event(forecast_hours=6.1),
    event(forecast_hours=True), event(forecast_hours="6"), event(synthetic_only=False),
    event(synthetic_only=1), event(extra=True),
])
def test_invalid_event(value):
    with pytest.raises(ValidationError):
        OrchestratorRequest(event=value, shift="day")


@pytest.mark.parametrize("kind", ["staff_shortage", "resource_check", "emergency_surge"])
@pytest.mark.parametrize("shift", [None, "DAY", "morning", True])
def test_explicit_valid_shift_required(kind, shift):
    context = {"expected_arrivals": 1, "demand_scope": "unknown"}
    with pytest.raises(ValidationError):
        OrchestratorRequest(
            event=event(kind), shift=shift,
            emergency_context=context if kind == "emergency_surge" else None,
        )


@pytest.mark.parametrize("context", [
    None, {}, {"expected_arrivals": -1, "demand_scope": "included_in_forecast"},
    {"expected_arrivals": 3, "demand_scope": "invalid"},
    {"expected_arrivals": 3, "demand_scope": "unknown", "synthetic_only": 1},
])
def test_emergency_context_required_and_valid(context):
    with pytest.raises(ValidationError):
        OrchestratorRequest(event=event("emergency_surge"), shift="day", emergency_context=context)


@pytest.mark.parametrize("kind", ["resource_check", "staff_shortage", "bed_shortage", "inventory_alert"])
def test_unrelated_emergency_context_rejected(kind):
    with pytest.raises(ValidationError):
        OrchestratorRequest(
            event=event(kind), shift="night",
            emergency_context=EmergencyContext(expected_arrivals=4, demand_scope="unknown"),
        )


def test_model_and_dictionary_inputs_are_independent():
    original = HospitalEvent.model_validate(event("emergency_surge"))
    context = EmergencyContext(expected_arrivals=7, demand_scope="unknown")
    data = {"event": original, "shift": "night", "emergency_context": context}
    before = deepcopy(data)
    request = OrchestratorRequest.model_validate(data)
    assert data == before
    assert request.event.department_code == "ICU"
    assert request.event.forecast_hours == 7
    assert request.event.event_id == "exercise"
    assert request.shift == StaffShift.NIGHT
    original.department_code = "MED"
    context.expected_arrivals = 77
    assert request.event.department_code == "ICU"
    assert request.emergency_context.expected_arrivals == 7
    assert OrchestratorRequest.model_validate_json(request.model_dump_json()) == request


def test_mutated_request_rejected_before_execution():
    orchestrator, request = build_scenario("emergency_included")
    object.__setattr__(request.emergency_context.resource_requirements, "required_beds", -1)
    with pytest.raises(ValidationError):
        orchestrator.run(request)


@pytest.fixture(scope="module")
def combined():
    app, request = build_scenario("resource_check")
    return app.run(request)


@pytest.mark.parametrize("case", [
    "event_id", "event_type", "department_code", "forecast_hours", "shift",
    "missing", "duplicate", "duplicate_run", "unexpected", "wrong_finding", "wrong_completion",
    "wrong_selection", "refs", "snapshot", "assessment", "extra_snapshot", "extra_trace",
    "extra_error", "missing_run_id", "missing_safety", "unsafe_execution", "unsafe_approval",
    "unsafe_revalidation", "numeric_flag", "approval", "proposal", "iteration", "bad_status",
    "bad_counts", "bad_disposition", "bad_reasoning_flag",
])
def test_invalid_aggregation_or_summary_rejected(combined, case):
    data = combined.model_dump(mode="json")
    bed = next(r for r in data["agent_results"] if r["agent_name"] == "bed_agent")
    staff = next(r for r in data["agent_results"] if r["agent_name"] == "staff_agent")
    match case:
        case "event_id" | "event_type" | "department_code" | "forecast_hours":
            data["event"][case] = {
                "event_id": "other", "event_type": "bed_shortage",
                "department_code": "MED", "forecast_hours": 12,
            }[case]
        case "shift":
            data["shift"] = "night"
        case "missing":
            data["agent_results"].remove(bed)
        case "duplicate":
            data["agent_results"].append(bed)
        case "duplicate_run":
            staff["run_id"] = bed["run_id"]
        case "unexpected":
            bed["agent_name"] = "equipment_agent"
        case "wrong_finding":
            data["findings"][0]["agent_name"] = "emergency_agent"
        case "wrong_completion":
            data["completed_agents"] = ["bed_agent", "bed_agent"]
        case "wrong_selection":
            data["selected_agents"] = ["staff_agent"]
        case "refs":
            bed["finding"]["evidence_refs"].append(bed["finding"]["evidence_refs"][0])
            data["findings"] = [r["finding"] for r in data["agent_results"]]
        case "snapshot":
            data["bed_snapshots"][0]["snapshot_id"] = "other"
        case "assessment":
            staff["assessment"]["role_assessments"][0]["projected_shortage"] = 80
        case "extra_snapshot":
            data["bed_snapshots"] *= 2
        case "extra_trace":
            data["traces"].append(data["traces"][0])
        case "extra_error":
            data["errors"].append({"error_code": "extra", "message": "extra"})
        case "missing_run_id":
            del bed["run_id"]
        case "missing_safety":
            del staff["executable"]
        case "unsafe_execution":
            bed["simulation"]["execution_performed"] = True
        case "unsafe_approval":
            bed["resource_change_requires_approval"] = False
        case "unsafe_revalidation":
            staff["backend_revalidation_required"] = False
        case "numeric_flag":
            staff["execution_performed"] = 0
        case "approval":
            data["approval_status"] = "approved"
        case "proposal":
            data["proposals"] = [{"action": "allocate"}]
        case "iteration":
            data["iteration_count"] = 1
        case "bad_status":
            data["status"] = "completed"
        case "bad_counts":
            data["shortages"]["beds"] = 0
        case "bad_disposition":
            data["disposition"] = "no_action_needed"
        case "bad_reasoning_flag":
            data["optional_reasoning_failed"] = True
    with pytest.raises(ValidationError):
        OrchestratorResult.model_validate(data)


def test_order_independent_and_json_round_trip(combined):
    data = combined.model_dump(mode="json")
    data["agent_results"].reverse()
    data["findings"].reverse()
    data["completed_agents"].reverse()
    data["traces"].reverse()
    result = OrchestratorResult.model_validate(data)
    assert result.shortages == combined.shortages
    assert OrchestratorResult.model_validate_json(result.model_dump_json()) == result


def test_rejects_nested_model_tampering(combined):
    copy = combined.model_copy(deep=True)
    object.__setattr__(copy.agent_results[0], "executable", True)
    with pytest.raises(ValidationError):
        OrchestratorResult.model_validate(copy)


@pytest.mark.parametrize("case", ["context", "child_run", "child_event", "nested_flags", "refs"])
def test_emergency_provenance(case):
    app, request = build_scenario("emergency_additional")
    state = app.build_graph(request).invoke(create_initial_state(request.event))
    result = state["agent_results"][0]
    child = result["evidence"]["bed_result"]
    if case == "context":
        request.emergency_context.expected_arrivals += 1
    elif case == "child_run":
        child["run_id"] = result["run_id"]
    elif case == "child_event":
        child["event"]["description"] = "Different synthetic event"
    elif case == "nested_flags":
        child["execution_performed"] = True
    else:
        result["evidence"]["staff_result"]["reasoning"]["evidence_refs"] = []
    with pytest.raises(ValueError):
        aggregate_results(request, state)


def test_field_assignment_cannot_corrupt_validated_models(combined):
    request = OrchestratorRequest(event=event(), shift="day")
    with pytest.raises(ValidationError):
        request.shift = "night"
    with pytest.raises(ValidationError):
        combined.status = combined.status
    assert isinstance(request.event, HospitalEvent) and request.shift == "day"
    assert isinstance(combined.event, HospitalEvent)


@pytest.mark.parametrize("case", [
    "synthetic_only", "optimization_performed", "child_metadata", "backend_groq",
])
def test_emergency_safety_metadata_and_reasoning_provenance(case):
    app, request = build_scenario("emergency_included")
    state = app.build_graph(request).invoke(create_initial_state(request.event))
    result = state["agent_results"][0]
    if case == "backend_groq":
        result["reasoning_source"] = "groq"
        result["evidence"]["equipment_snapshot"]["data_source"] = "backend"
    elif case == "child_metadata":
        del result["evidence"]["staff_result"]["resource_change_requires_approval"]
    else:
        del result[case]
    with pytest.raises(ValueError):
        aggregate_results(request, state)


@pytest.mark.parametrize("name", ["bed_agent", "staff_agent"])
@pytest.mark.parametrize("generated", [None, "2000-01-01T00:00:00Z", "2100-01-01T00:00:00Z"])
def test_invalid_forecast_provenance_cannot_clear_workflow(name, generated):
    app, request = build_scenario("sufficient")
    state = app.build_graph(request).invoke(create_initial_state(request.event))
    agent = next(item for item in state["agent_results"] if item["agent_name"] == name)
    agent["assessment"]["forecast_generated_at"] = generated
    records = aggregate_results(request, state)
    assert records.classify() == "insufficient_evidence"
    counts = records.shortages_by_resource()
    assert counts.beds == (None if name == "bed_agent" else 0)
    assert counts.staff == (None if name == "staff_agent" else 0)


@pytest.mark.parametrize("case", ["bed_result", "staff_result", "equipment_snapshot"])
def test_serialized_emergency_cannot_claim_unverified_reasoning(case):
    app, request = build_scenario("emergency_additional")
    data = app.run(request).model_dump(mode="json")
    top = data["agent_results"][0]
    if case == "equipment_snapshot":
        top["reasoning_source"] = "groq"
        top["evidence"][case]["data_source"] = "backend"
    else:
        top["evidence"][case]["reasoning_source"] = "groq"
    with pytest.raises(ValidationError):
        OrchestratorResult.model_validate(data)


@pytest.mark.parametrize("scenario", ["bed_shortage", "staff_shortage"])
def test_external_source_requires_mock_forecast(scenario):
    app, request = build_scenario(scenario)
    data = app.run(request).model_dump(mode="json")
    agent = data["agent_results"][0]
    agent["reasoning_source"] = "groq"
    OrchestratorResult.model_validate(data)
    agent["assessment"]["forecast_data_source"] = "intelligence"
    with pytest.raises(ValidationError):
        OrchestratorResult.model_validate(data)
