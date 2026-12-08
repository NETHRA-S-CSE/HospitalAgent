"""SimPy Hospital Digital Twin & What-If Scenario Simulation Package (STEP 11)."""

from intelligence.simulation.allocation_policies import build_pending_requests, run_allocation_strategy
from intelligence.simulation.digital_twin import run_hospital_simulation
from intelligence.simulation.event_generator import generate_exogenous_trace
from intelligence.simulation.hospital_environment import (
    SimulationClock,
    build_initial_hospital_state,
    load_raw_simulation_tables,
    state_from_caller_snapshot,
)
from intelligence.simulation.metrics_collector import SimulationMetricsCollector
from intelligence.simulation.resource_manager import HospitalResourceManager, build_simulation_policy
from intelligence.simulation.scenario_config import get_scenario_config, get_scenario_registry
from intelligence.simulation.scenarios import (
    compare_allocation_strategies,
    run_scenario,
    run_what_if_analysis,
)
from intelligence.simulation.schemas import (
    DepartmentSimulationMetrics,
    ExogenousEquipmentEvent,
    ExogenousEventTrace,
    ExogenousInventoryEvent,
    ExogenousPatientArrival,
    ExogenousStaffEvent,
    ExogenousSurgeWindow,
    HospitalState,
    InventoryConsumptionRule,
    InventorySkuMetrics,
    InventorySkuState,
    PatientJourney,
    ResourceEvent,
    ScenarioComparisonResult,
    ScenarioConfig,
    SimulatedPatient,
    SimulationConfig,
    SimulationMetrics,
    SimulationResult,
)

__all__ = [
    "DepartmentSimulationMetrics",
    "ExogenousEquipmentEvent",
    "ExogenousEventTrace",
    "ExogenousInventoryEvent",
    "ExogenousPatientArrival",
    "ExogenousStaffEvent",
    "ExogenousSurgeWindow",
    "HospitalResourceManager",
    "HospitalState",
    "InventoryConsumptionRule",
    "InventorySkuMetrics",
    "InventorySkuState",
    "PatientJourney",
    "ResourceEvent",
    "ScenarioComparisonResult",
    "ScenarioConfig",
    "SimulatedPatient",
    "SimulationClock",
    "SimulationConfig",
    "SimulationMetrics",
    "SimulationMetricsCollector",
    "SimulationResult",
    "build_initial_hospital_state",
    "build_pending_requests",
    "build_simulation_policy",
    "compare_allocation_strategies",
    "generate_exogenous_trace",
    "get_scenario_config",
    "get_scenario_registry",
    "load_raw_simulation_tables",
    "run_allocation_strategy",
    "run_hospital_simulation",
    "run_scenario",
    "run_what_if_analysis",
    "state_from_caller_snapshot",
]
