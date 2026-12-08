"""Internal provider interfaces for HospitalAgent.

These interfaces are provisional and do not define
the final shared integration contracts.
"""

from typing import Protocol

from agents.core.enums import DataSource

from agents.core.forecast_models import (
    BedForecastRequest,
)


class ResourceProvider(Protocol):
    """Read-only operational resource provider."""

    @property
    def data_source(self) -> DataSource:
        ...

    def list_beds(
        self,
        department_code: str,
    ) -> list[dict]:
        ...


class ForecastProvider(Protocol):
    """Read-only demand forecasting provider."""

    @property
    def data_source(self) -> DataSource:
        ...

    def predict_bed_demand(
        self,
        request: BedForecastRequest,
    ) -> dict:
        ...

from agents.core.planning_models import (
    OptimizationRequest,
    SimulationRequest,
)


class OptimizationProvider(Protocol):
    """Read-only optimization provider."""

    @property
    def data_source(self) -> DataSource:
        ...

    def optimize_beds(
        self,
        request: OptimizationRequest,
    ) -> dict:
        ...


class SimulationProvider(Protocol):
    """Read-only hypothetical simulation provider."""

    @property
    def data_source(self) -> DataSource:
        ...

    def simulate_bed_plan(
        self,
        request: SimulationRequest,
    ) -> dict:
        ...


class StaffResourceProvider(Protocol):
    """Read-only staff resource provider.

    Providers must validate department existence and return
    complete records for the requested department and shift.

    An empty list represents a confirmed empty shift.
    Unknown departments and incomplete responses must raise
    an appropriate AgentError.
    """

    @property
    def data_source(self) -> DataSource:
        ...

    def list_staff(
        self,
        department_code: str,
        shift: str,
    ) -> list[dict]:
        ...


from agents.core.staff_forecast_models import (
    StaffForecastRequest,
)


class StaffForecastProvider(Protocol):
    """Read-only staffing demand forecast provider."""

    @property
    def data_source(self) -> DataSource:
        ...

    def predict_staff_demand(
        self,
        request: StaffForecastRequest,
    ) -> dict:
        ...


from agents.core.staff_optimization_models import (
    StaffOptimizationRequest,
)


class StaffOptimizationProvider(Protocol):
    """Read-only staff optimization provider."""

    @property
    def data_source(self) -> DataSource:
        ...

    def optimize_staff(
        self,
        request: StaffOptimizationRequest,
    ) -> dict:
        ...


class EquipmentResourceProvider(Protocol):
    """Read-only equipment resource provider contract."""

    @property
    def data_source(self) -> DataSource:
        """Identify the resource data source."""
        ...

    def list_equipment(
        self,
        department_code: str,
    ) -> list[dict]:
        """Return equipment assigned to the department.

        An empty list represents a confirmed empty result,
        not a provider failure.
        """
        ...
