"""Independent flow scenarios, separate from the Bed Agent's seeded hospital.

The ER example exercises capacity review and the ICU example exercises normal
flow. Never combine these scenario capacities with the shared bed inventory.
"""

from types import MappingProxyType

from agents.core.enums import DataSource
from agents.core.exceptions import InvalidResourceDataError
from agents.core.models import new_id, utc_now
from agents.core.patient_flow_models import FlowObservation, FlowPolicy, WaitEstimate


DEMO_POLICY = FlowPolicy(
    version="synthetic-flow-v1", queue_limit=10, admission_limit=8,
    wait_limit_minutes=60, capacity_review_at_or_below=3, synthetic_only=True,
)
# Total queue, admission subset, historical mean minutes, delayed cleared logistics, available beds.
FIXTURES = MappingProxyType({
    "ER": (15, 12, 85, 4, 3), "ICU": (5, 2, 25, 0, 6),
    "MED": (4, 1, 20, 0, 7), "SURG": (6, 4, 30, 0, 5), "PED": (2, 1, 10, 0, 4),
})


class MockPatientFlowProvider:
    data_source = DataSource.SYNTHETIC_MOCK

    def observe(self, department_code):
        if department_code not in FIXTURES:
            raise InvalidResourceDataError("Unknown fixture department.")
        total, admission, average, delays, available = FIXTURES[department_code]
        base = dict(department_code=department_code, observed_at=utc_now(), data_source=self.data_source)
        return FlowObservation(
            **base, observation_id=new_id(), unit="minutes", queue_count=total,
            waiting_for_admission=admission, observed_average_wait_minutes=average,
            transfer_delays=0,
            clearance=dict(**base, evidence_id=new_id(), authorized_clearance_confirmed=True,
                           delayed_count=delays),
            capacity=dict(**base, evidence_id=f"flow-scenario-{new_id()}", available_beds=available),
        )


class MockWaitingTimeProvider:
    data_source = DataSource.SYNTHETIC_MOCK

    def __init__(self, minutes=30):
        self.minutes = minutes

    def estimate(self, request):
        return WaitEstimate(
            estimate_id=new_id(), request_id=request.request_id, observation_id=request.observation_id,
            department_code=request.department_code, window_hours=request.window_hours,
            unit="minutes", generated_at=utc_now(), data_source=self.data_source,
            estimated_average_wait_minutes=self.minutes,
        )
