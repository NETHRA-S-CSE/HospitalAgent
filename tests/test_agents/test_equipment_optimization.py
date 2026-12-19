"""Explicit synthetic offers and strict, non-executable plan boundaries."""

from datetime import timedelta
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from agents.core.equipment_agent_models import EquipmentAgentInput
from agents.core.equipment_result import EquipmentAgentResult
from agents.core.models import utc_now
from agents.demo_equipment_node import build_demo_equipment_agent, demo_input


@pytest.mark.parametrize("scenario", ["zero", "covered", "missing_requirements", "empty_requirements",
                                      "missing_inventory", "stale", "invalid", "icu"])
def test_no_planning_without_evidence(scenario):
    agent = build_demo_equipment_agent(scenario)
    agent.optimization = Mock()
    result = agent.run(demo_input(scenario))
    assert result.optimization is None
    agent.optimization.optimize.assert_not_called()


@pytest.mark.parametrize("case", ["ineligible", "reserved", "local_tag", "expired", "backend"])
def test_no_unsupported_transfer(case):
    request = demo_input("feasible").model_dump(mode="json")
    candidate = request["context"]["candidates"][0]
    agent = build_demo_equipment_agent("feasible")
    if case == "ineligible":
        candidate["transfer_eligible"] = False
    if case == "reserved":
        candidate["asset"]["status"] = "reserved"
    if case == "local_tag":
        candidate["asset"]["asset_tag"] = "EQ-VENT-001"
    if case == "expired":
        candidate["observed_at"] = candidate["asset"]["updated_at"] = utc_now() - timedelta(days=1)
    if case == "backend":
        rows = agent.resources.provider.list_equipment("ICU")
        agent.resources.provider = Mock(data_source="backend")
        agent.resources.provider.list_equipment.return_value = rows
    agent.optimization = Mock()
    result = agent.run(request)
    assert result.outcome == "shortage_detected"
    agent.optimization.optimize.assert_not_called()


@pytest.mark.parametrize("field", ["transfer_eligible", "eligibility_ref", "target_department",
                                    "observed_at", "asset", "data_source"])
def test_explicit_candidate_evidence(field):
    data = demo_input("feasible").model_dump(mode="json")
    del data["context"]["candidates"][0][field]
    with pytest.raises(ValidationError):
        EquipmentAgentInput.model_validate(data)


@pytest.mark.parametrize("scenario", ["feasible", "infeasible", "optimization_failure"])
def test_plan_and_original_shortage(scenario):
    result = build_demo_equipment_agent(scenario).run(demo_input(scenario))
    assert result.assessment.projected_shortage == 1
    assert result.reasoning.projected_equipment_shortage == 1
    assert EquipmentAgentResult.model_validate_json(result.model_dump_json()) == result
    if scenario == "optimization_failure":
        assert result.errors[0].retryable and not result.optimization_performed
    else:
        plan = result.optimization
        assert plan.hypothetical and not plan.executable and not plan.execution_performed
        assert (plan.covered, plan.remaining) == ((1, 0) if scenario == "feasible" else (0, 1))


@pytest.mark.parametrize("change", [
    {"run_id": "replay"}, {"snapshot_id": "foreign"}, {"requirements_id": "wrong"},
    {"department_code": "MED"}, {"covered": 2}, {"covered": True}, {"remaining": 1},
    {"requested": {"ventilator": 2}}, {"status": "partial"}, {"status": "infeasible"},
    {"allocations": []}, {"allocations": [{"asset_tag": "invented", "category": "ventilator"}]},
    {"allocations": [{"asset_tag": "EQ-VENT-003", "category": "patient_monitor"}]},
    {"allocations": [{"asset_tag": "EQ-VENT-003", "category": "ventilator"}] * 2},
    {"generated_at": utc_now() - timedelta(hours=1)}, {"generated_at": utc_now() + timedelta(hours=1)},
    {"synthetic_only": 1}, {"executable": True}, {"execution_performed": True},
    {"resource_change_requires_approval": False}, {"backend_revalidation_required": False},
    {"hypothetical": False}, {"data_source": "intelligence"}, {"transfer_approved": True},
])
def test_invalid_plan_sanitized(change):
    agent = build_demo_equipment_agent("feasible")
    provider = agent.optimization.provider
    original = provider.optimize_equipment
    provider.optimize_equipment = lambda req: original(req).model_copy(update=change)
    result = agent.run(demo_input("feasible"))
    assert result.optimization is None and result.outcome == "failed"
    assert result.errors[0].error_code == "invalid_optimization"
    assert result.assessment.projected_shortage == 1 and "invented" not in result.model_dump_json()


def test_partial_coverage_and_replay_are_rejected():
    agent = build_demo_equipment_agent("feasible")
    request = demo_input("feasible")
    plan = agent.run(request).optimization
    request.context.requirements[0].required_equipment = 3
    partial = agent.run(request)
    assert partial.optimization is None and partial.errors[0].error_code == "invalid_optimization"
    agent.optimization.provider.optimize_equipment = Mock(return_value=plan)
    replay = agent.run(demo_input("feasible"))
    assert replay.optimization is None and replay.errors[0].error_code == "invalid_optimization"


@pytest.mark.parametrize("case", ["ineligible", "mixed", "stale", "tamper", "identity"])
def test_nested_plan_provenance(case):
    result = build_demo_equipment_agent("feasible").run(demo_input("feasible"))
    data = result.model_dump(mode="json")
    if case == "ineligible":
        data["context"]["candidates"][0]["transfer_eligible"] = False
    elif case == "mixed":
        data["observation"]["snapshot"]["data_source"] = "backend"
    elif case == "stale":
        data["planning_request"]["captured_at"] = utc_now() - timedelta(days=1)
    elif case == "tamper":
        data["optimization"]["allocations"][0]["asset_tag"] = "other"
    elif case == "identity":
        data["planning_request"]["run_id"] = "other"
    with pytest.raises(ValidationError):
        EquipmentAgentResult.model_validate(data)


@pytest.mark.parametrize("field", ["snapshot_id", "requirements_id"])
def test_plan_cannot_reuse_evidence_id(field):
    agent = build_demo_equipment_agent("feasible")
    provider = agent.optimization.provider
    original = provider.optimize_equipment

    def collision(request):
        return original(request).model_copy(update={"plan_id": getattr(request.assessment, field)})

    provider.optimize_equipment = collision
    result = agent.run(demo_input("feasible"))
    assert result.errors[0].error_code == "invalid_optimization"
    assert result.optimization is None and result.assessment.projected_shortage == 1
