"""Single-read aggregate observation and future waiting estimate ports."""

from typing import Protocol

from pydantic import ValidationError

from agents.core.enums import DataSource
from agents.core.exceptions import InvalidForecastError, InvalidResourceDataError, ProviderUnavailableError
from agents.core.models import utc_now
from agents.core.patient_flow_models import MAX_AGE, FlowObservation, WaitEstimate, WaitRequest


class PatientFlowProvider(Protocol):
    data_source: DataSource

    def observe(self, department_code: str) -> FlowObservation | dict | None: ...


class WaitingTimeProvider(Protocol):
    data_source: DataSource

    def estimate(self, request: WaitRequest) -> WaitEstimate | dict | None: ...


class PatientFlowResourceAdapter:
    def __init__(self, provider: PatientFlowProvider):
        self.provider = provider

    def read(self, department_code: str, reserved_ids: tuple[str, ...]) -> FlowObservation | None:
        department = department_code.strip().upper()
        try:
            source = self.provider.data_source
            raw = self.provider.observe(department)
        except (TimeoutError, ConnectionError, ProviderUnavailableError):
            raise ProviderUnavailableError("Flow observation unavailable.") from None
        except ValidationError:
            raise InvalidResourceDataError("Malformed flow observation.") from None
        if raw is None:
            return None
        try:
            obs = FlowObservation.model_validate(raw)
        except ValidationError:
            raise InvalidResourceDataError("Malformed flow observation.") from None
        now = utc_now()
        if (obs.department_code != department or obs.data_source != source
                or obs.observed_at > now or set(obs.references).intersection(reserved_ids)):
            raise InvalidResourceDataError("Flow observation provenance mismatch.")
        obs.require_fresh(now)
        return obs


class WaitingTimeAdapter:
    def __init__(self, provider: WaitingTimeProvider):
        self.provider = provider

    def estimate(self, request: WaitRequest, references: tuple[str, ...]) -> WaitEstimate | None:
        request = WaitRequest.model_validate(request)
        now = utc_now()
        if (request.requested_at > now or now - request.observed_at > MAX_AGE
                or request.request_id in references or request.observation_id not in references):
            raise InvalidForecastError("Invalid waiting estimate request.")
        try:
            source = self.provider.data_source
            raw = self.provider.estimate(request.model_copy(deep=True))
        except (TimeoutError, ConnectionError, ProviderUnavailableError):
            raise ProviderUnavailableError("Waiting estimate unavailable.") from None
        except ValidationError:
            raise InvalidForecastError("Malformed waiting estimate.") from None
        if raw is None:
            return None
        try:
            result = WaitEstimate.model_validate(raw)
            if result.data_source != source:
                raise ValueError("Unexpected estimate source.")
            result.verify(request, references, utc_now())
        except ValueError:
            raise InvalidForecastError("Invalid waiting estimate.") from None
        return result
