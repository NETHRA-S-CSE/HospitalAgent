"""Aggregate validation and provenance boundaries."""

from datetime import timedelta
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from agents.core.exceptions import InvalidResourceDataError, StaleResourceDataError
from agents.core.models import utc_now
from agents.core.patient_flow_models import FlowObservation, FlowPolicy
from agents.tools.mock_patient_flow_provider import DEMO_POLICY, MockPatientFlowProvider
from agents.tools.patient_flow_resource_adapter import PatientFlowResourceAdapter


@pytest.fixture
def data():
    return MockPatientFlowProvider().observe("ICU").model_dump()


def read(data, ids=()):
    provider = Mock(data_source="synthetic_mock")
    provider.observe.return_value = data
    return PatientFlowResourceAdapter(provider).read(" icu ", ids)


@pytest.mark.parametrize("field", [
    "queue_count", "transfer_delays", "waiting_for_admission", "observed_average_wait_minutes",
])
@pytest.mark.parametrize("bad", [True, False, -1, "1", float("nan"), float("inf")])
def test_strict_metrics(data, field, bad):
    data[field] = bad
    with pytest.raises(InvalidResourceDataError):
        read(data)


@pytest.mark.parametrize("change", [
    {"queue_count": 1}, {"queue_count": 1.5}, {"unit": "hours"}, {"observation_id": " "},
    {"department_code": "ER"}, {"data_source": "backend"}, {"data_source": "intelligence"},
    {"observed_at": "2026-12-01T10:00:00"}, {"observed_at": 1234}, {"extra": "PRIVATE"},
    {"observed_at": utc_now() + timedelta(days=1)},
])
def test_invalid_observation(data, change):
    with pytest.raises(InvalidResourceDataError):
        read({**data, **change})


@pytest.mark.parametrize("field", ["observed_at", "unit", "department_code", "data_source", "observation_id"])
def test_required_metadata(data, field):
    del data[field]
    with pytest.raises(InvalidResourceDataError):
        read(data)


@pytest.mark.parametrize("field", ["capacity", "clearance"])
def test_nested_evidence(data, field):
    for change in ({"department_code": "MED"}, {"evidence_id": data["observation_id"]},
                   {"observed_at": data["observed_at"] + timedelta(seconds=1)}):
        with pytest.raises(InvalidResourceDataError):
            read({**data, field: {**data[field], **change}})
    data[field]["observed_at"] -= timedelta(minutes=6)
    with pytest.raises(StaleResourceDataError):
        read(data)


def test_zero_null_overlap_and_aliases(data):
    data.update(queue_count=0, waiting_for_admission=0, observed_average_wait_minutes=0,
                transfer_delays=4, department_code=" icu ")
    data["clearance"]["delayed_count"] = 4
    obs = read(data)
    assert obs.department_code == "ICU" and obs.observed_average_wait_minutes == 0
    assert FlowObservation.model_validate_json(obs.model_dump_json()) == obs
    with pytest.raises(InvalidResourceDataError):
        read(obs, (obs.clearance.evidence_id,))
    assert read({**data, "queue_count": None}).queue_count is None
    assert read(None) is None


@pytest.mark.parametrize("bad", [False, 1, "true", None])
def test_no_assumed_clearance(data, bad):
    data["clearance"]["authorized_clearance_confirmed"] = bad
    with pytest.raises(InvalidResourceDataError):
        read(data)


@pytest.mark.parametrize("field,value", [
    ("version", ""), ("admission_limit", -1), ("queue_limit", True),
    ("wait_limit_minutes", float("nan")), ("capacity_review_at_or_below", False),
    ("synthetic_only", 1),
])
def test_revalidate_policy(field, value):
    with pytest.raises(ValidationError):
        FlowPolicy.model_validate(DEMO_POLICY.model_copy(update={field: value}))


def test_flow_scenarios_are_explicitly_separate_from_bed_seed():
    from agents.tools.mock_provider import DEPARTMENT_CODES, MockResourceProvider
    from agents.demo_patient_flow_node import run_scenario

    expected = {"ICU": (6, 1), "ER": (3, 1), "MED": (7, 2), "SURG": (5, 1), "PED": (4, 1)}
    assert expected.keys() == DEPARTMENT_CODES
    for department, pair in expected.items():
        flow = MockPatientFlowProvider().observe(department)
        beds = MockResourceProvider().list_beds(department)
        assert (flow.capacity.available_beds, sum(b["status"] == "available" for b in beds)) == pair
        assert flow.capacity.evidence_id.startswith("flow-scenario-")
    assert run_scenario("normal")["capacity_scope"] == "independent_flow_scenario"
