"""Offline optimization and simulation adapter tests."""

import pytest

from agents.core.enums import DataSource

from agents.core.exceptions import (
    ProviderUnavailableError,
)

from agents.tools.mock_provider import MockResourceProvider

from agents.tools.mock_forecast_provider import (
    MockForecastProvider,
)

from agents.tools.mock_planning_provider import (
    MockOptimizationProvider,
    MockSimulationProvider,
)

from agents.tools.resource_adapter import ResourceAdapter
from agents.tools.forecasting_adapter import ForecastingAdapter

from agents.tools.optimization_adapter import (
    OptimizationAdapter,
    InvalidOptimizationResponse,
)

from agents.tools.simulation_adapter import (
    SimulationAdapter,
    InvalidSimulationResponse,
)


def make_assessment(department="ICU"):

    snapshot = ResourceAdapter(
        MockResourceProvider()
    ).get_bed_snapshot(department)

    return ForecastingAdapter(
        MockForecastProvider()
    ).assess_bed_demand(snapshot, 6)


@pytest.fixture
def assessment():

    return make_assessment()


@pytest.fixture
def optimization(assessment):

    return OptimizationAdapter(
        MockOptimizationProvider("feasible")
    ).optimize(assessment)


class ModifiedOptimizer(MockOptimizationProvider):

    def __init__(self, **changes):

        super().__init__("feasible")
        self.changes = changes

    def optimize_beds(self, request):

        result = super().optimize_beds(request)
        result.update(self.changes)

        return result


class ModifiedSimulator(MockSimulationProvider):

    def __init__(self, **changes):

        self.changes = changes

    def simulate_bed_plan(self, request):

        result = super().simulate_bed_plan(request)
        result.update(self.changes)

        return result


class FailingOptimizer:

    data_source = DataSource.INTELLIGENCE

    def optimize_beds(self, request):

        raise TimeoutError("Synthetic timeout.")


class FailingSimulator:

    data_source = DataSource.INTELLIGENCE

    def simulate_bed_plan(self, request):

        raise TimeoutError("Synthetic timeout.")


@pytest.mark.parametrize(
    "status",
    [
        "feasible",
        "infeasible",
        "insufficient_data",
    ],
)
def test_optimization_statuses(assessment, status):

    result = OptimizationAdapter(
        MockOptimizationProvider(status)
    ).optimize(assessment)

    assert result.status == status

    assert result.covered_shortage == (
        2 if status == "feasible" else 0
    )

    assert result.executable is False


def test_default_insufficient_data(assessment):

    result = OptimizationAdapter(
        MockOptimizationProvider()
    ).optimize(assessment)

    assert result.status == "insufficient_data"


def test_no_shortage_rejected():

    assessment = make_assessment("MED")

    adapter = OptimizationAdapter(
        MockOptimizationProvider("feasible")
    )

    with pytest.raises(InvalidOptimizationResponse):

        adapter.optimize(assessment)


@pytest.mark.parametrize(
    "changes",
    [
        {"assessment_id": "wrong"},
        {"snapshot_id": "wrong"},
        {"department_code": "ER"},
        {"requested_shortage": 3},
        {"covered_shortage": 1},
        {"covered_shortage": 3},
        {"covered_shortage": -1},
        {"status": "infeasible"},
        {"status": "unknown"},
        {"constraints": []},
        {"constraints": ["   "]},
        {"data_source": "intelligence"},
        {"executable": True},
        {"unexpected_field": True},
    ],
)
def test_invalid_optimization_results(
    assessment,
    changes,
):

    adapter = OptimizationAdapter(
        ModifiedOptimizer(**changes)
    )

    with pytest.raises(InvalidOptimizationResponse):

        adapter.optimize(assessment)


def test_optimization_timeout(assessment):

    adapter = OptimizationAdapter(
        FailingOptimizer()
    )

    with pytest.raises(ProviderUnavailableError):

        adapter.optimize(assessment)


def test_valid_simulation(
    assessment,
    optimization,
):

    result = SimulationAdapter(
        MockSimulationProvider()
    ).simulate(assessment, optimization)

    assert result.baseline_shortage == 2
    assert result.simulated_shortage == 0
    assert result.shortage_reduction == 2
    assert result.hypothetical is True
    assert result.execution_performed is False


@pytest.mark.parametrize(
    "status",
    ["infeasible", "insufficient_data"],
)
def test_simulation_requires_feasible_result(
    assessment,
    status,
):

    optimization = OptimizationAdapter(
        MockOptimizationProvider(status)
    ).optimize(assessment)

    adapter = SimulationAdapter(
        MockSimulationProvider()
    )

    with pytest.raises(InvalidSimulationResponse):

        adapter.simulate(assessment, optimization)


def test_simulation_assessment_mismatch(
    optimization,
):

    other_assessment = make_assessment()

    adapter = SimulationAdapter(
        MockSimulationProvider()
    )

    with pytest.raises(InvalidSimulationResponse):

        adapter.simulate(
            other_assessment,
            optimization,
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"optimization_id": "wrong"},
        {"assessment_id": "wrong"},
        {"snapshot_id": "wrong"},
        {"department_code": "ER"},
        {"forecast_hours": 12},
        {"baseline_shortage": 3},
        {"simulated_shortage": -1},
        {"simulated_shortage": "0"},
        {"assumptions": []},
        {"assumptions": ["   "]},
        {"data_source": "intelligence"},
        {"hypothetical": False},
        {"execution_performed": True},
        {"unexpected_field": True},
    ],
)
def test_invalid_simulation_results(
    assessment,
    optimization,
    changes,
):

    adapter = SimulationAdapter(
        ModifiedSimulator(**changes)
    )

    with pytest.raises(InvalidSimulationResponse):

        adapter.simulate(
            assessment,
            optimization,
        )


def test_simulation_timeout(
    assessment,
    optimization,
):

    adapter = SimulationAdapter(
        FailingSimulator()
    )

    with pytest.raises(ProviderUnavailableError):

        adapter.simulate(
            assessment,
            optimization,
        )


def test_worse_simulation_outcome(
    assessment,
    optimization,
):

    adapter = SimulationAdapter(
        ModifiedSimulator(
            simulated_shortage=4
        )
    )

    result = adapter.simulate(
        assessment,
        optimization,
    )

    assert result.shortage_reduction == -2


def test_unique_optimization_ids(assessment):

    adapter = OptimizationAdapter(
        MockOptimizationProvider("feasible")
    )

    first = adapter.optimize(assessment)
    second = adapter.optimize(assessment)

    assert (
        first.optimization_id
        != second.optimization_id
    )


def test_unique_simulation_ids(
    assessment,
    optimization,
):

    adapter = SimulationAdapter(
        MockSimulationProvider()
    )

    first = adapter.simulate(
        assessment,
        optimization,
    )

    second = adapter.simulate(
        assessment,
        optimization,
    )

    assert first.simulation_id != second.simulation_id
