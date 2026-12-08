"""Parametric scenario configurations for the HospitalAgent Digital Twin (Scenarios 1-10)."""

from __future__ import annotations

from intelligence.optimization.schemas import (
    BedResource,
    EquipmentResource,
    StaffResource,
)
from intelligence.simulation.schemas import (
    ExogenousInventoryEvent,
    ExogenousPatientArrival,
    ExogenousSurgeWindow,
    ScenarioConfig,
)


def get_scenario_registry(duration_hours: float = 24.0) -> dict[str, ScenarioConfig]:
    """Return all 10 deterministic simulation scenario configs scaled cleanly to duration."""
    half_h = max(4.0, round(duration_hours * 0.5, 2))
    if duration_hours <= 1.5:
        surge_start = round(duration_hours * 0.2, 2)
        surge_end = max(surge_start + 0.1, round(duration_hours * 0.8, 2))
    else:
        surge_start = min(8.0, round(duration_hours * 0.3, 2))
        surge_end = min(duration_hours - 1.0, surge_start + min(12.0, half_h))

    return {
        "normal_operations": ScenarioConfig(
            scenario_id="SCEN-01",
            scenario_name="normal_operations",
            description="Standard diurnal Poisson arrival patterns with baseline synthetic hospital capacity.",
            duration_hours=duration_hours,
            emergency_bundle_share=0.15,
            policy_overrides={"fulfillment_mode": "partial"},
        ),
        "emergency_surge": ScenarioConfig(
            scenario_id="SCEN-02",
            scenario_name="emergency_surge",
            description="Temporary ER/ICU arrival surge with heightened coordinated emergency bundle share.",
            duration_hours=duration_hours,
            emergency_bundle_share=0.45,
            surge_windows=[
                ExogenousSurgeWindow(
                    window_id="SURGE-ER-01",
                    start_minute=surge_start * 60.0,
                    end_minute=surge_end * 60.0,
                    departments=["ER", "ICU"],
                    arrival_multiplier=2.25,
                    surge_level="critical",
                )
            ],
            policy_overrides={"fulfillment_mode": "partial"},
        ),
        "bed_shortage": ScenarioConfig(
            scenario_id="SCEN-03",
            scenario_name="bed_shortage",
            description="Elevated initial bed occupancy (92% across wards) with standard incoming arrivals and no fabricated capacity.",
            duration_hours=duration_hours,
            emergency_bundle_share=0.20,
            target_initial_bed_occupancy_pct={"ER": 0.90, "MED": 0.92, "ICU": 0.94, "SURG": 0.88, "PED": 0.85},
            policy_overrides={"fulfillment_mode": "partial"},
        ),
        "staff_absence": ScenarioConfig(
            scenario_id="SCEN-04",
            scenario_name="staff_absence",
            description="Confirmed staff absences reducing active shift workforce across ER and ICU (~30% absent windows).",
            duration_hours=duration_hours,
            emergency_bundle_share=0.25,
            staff_absence_probability=0.30,
            policy_overrides={"fulfillment_mode": "partial"},
        ),
        "equipment_failure": ScenarioConfig(
            scenario_id="SCEN-05",
            scenario_name="equipment_failure",
            description="Scheduled/stochastic ventilator and patient monitor outages with 4-8h repair intervals.",
            duration_hours=duration_hours,
            emergency_bundle_share=0.30,
            equipment_failure_probability=0.28,
            equipment_failure_contingency="request_portable_substitute",
            policy_overrides={"fulfillment_mode": "partial"},
        ),
        "inventory_shortage": ScenarioConfig(
            scenario_id="SCEN-06",
            scenario_name="inventory_shortage",
            description="Reduced initial centralized SKU stock (22% of baseline) and delayed replenishment deliveries causing synthetic stockouts.",
            duration_hours=duration_hours,
            inventory_initial_ratio=0.22,
            inventory_consumption_multiplier=1.40,
            explicit_replenishments=[
                ExogenousInventoryEvent(
                    event_id="REPL-IVF-DELAY",
                    sku="SUP-IVF-004",
                    unit="bags",
                    arrival_minute=min(duration_hours * 0.75, 18.0) * 60.0,
                    quantity=180,
                    reason="delayed_confirmed_replenishment",
                ),
                ExogenousInventoryEvent(
                    event_id="REPL-BCT-DELAY",
                    sku="SUP-BCT-008",
                    unit="tubes",
                    arrival_minute=min(duration_hours * 0.85, 20.0) * 60.0,
                    quantity=300,
                    reason="delayed_confirmed_replenishment",
                ),
            ],
            policy_overrides={"fulfillment_mode": "partial"},
        ),
        "combined_crisis": ScenarioConfig(
            scenario_id="SCEN-07",
            scenario_name="combined_crisis",
            description="Simultaneous emergency surge, staff absences, equipment failures, and elevated initial occupancy.",
            duration_hours=duration_hours,
            emergency_bundle_share=0.40,
            target_initial_bed_occupancy_pct={"ER": 0.85, "ICU": 0.88, "MED": 0.85},
            surge_windows=[
                ExogenousSurgeWindow(
                    window_id="CRISIS-SURGE-01",
                    start_minute=max(120.0, surge_start * 60.0 - 120.0),
                    end_minute=surge_end * 60.0,
                    departments=["ER", "ICU"],
                    arrival_multiplier=2.0,
                    surge_level="critical",
                )
            ],
            staff_absence_probability=0.22,
            equipment_failure_probability=0.20,
            equipment_failure_contingency="request_portable_substitute",
            inventory_initial_ratio=0.60,
            policy_overrides={"fulfillment_mode": "partial"},
        ),
        "capacity_expansion": ScenarioConfig(
            scenario_id="SCEN-08",
            scenario_name="capacity_expansion",
            description="Hypothetical what-if addition (+4 ICU beds, +4 ER beds, +2 ER/ICU ventilators, +2 ER/ICU nurses) under elevated surge.",
            duration_hours=duration_hours,
            is_hypothetical_what_if=True,
            emergency_bundle_share=0.40,
            surge_windows=[
                ExogenousSurgeWindow(
                    window_id="EXP-SURGE-01",
                    start_minute=surge_start * 60.0,
                    end_minute=surge_end * 60.0,
                    departments=["ER", "ICU"],
                    arrival_multiplier=2.25,
                    surge_level="critical",
                )
            ],
            additional_synthetic_beds=[
                BedResource(bed_number=f"ICU-3{16+i}", department_code="ICU", ward_type="icu", status="available", is_critical=True)
                for i in range(1, 5)
            ] + [
                BedResource(bed_number=f"ER-1{20+i}", department_code="ER", ward_type="emergency", status="available", is_critical=(i <= 2))
                for i in range(1, 5)
            ],
            additional_synthetic_staff=[
                StaffResource(
                    employee_code="NRS-SIM-901", role="nurse", department_code="ER", home_shift="day",
                    confirmed_available=True, qualifications=["triage_certified", "bls", "acls"], hours_worked_week_to_date=16.0,
                ),
                StaffResource(
                    employee_code="NRS-SIM-902", role="nurse", department_code="ICU", home_shift="day",
                    confirmed_available=True, qualifications=["icu_certified", "ventilator_care", "acls"], hours_worked_week_to_date=16.0,
                ),
            ],
            additional_synthetic_equipment=[
                EquipmentResource(asset_tag="EQ-VENT-SIM-901", name="Sim Extra Ventilator 1", equipment_type="ventilator", department_code="ICU", is_portable=True, status="available"),
                EquipmentResource(asset_tag="EQ-VENT-SIM-902", name="Sim Extra Ventilator 2", equipment_type="ventilator", department_code="ER", is_portable=True, status="available"),
            ],
            policy_overrides={"fulfillment_mode": "partial"},
        ),
        "prolonged_high_demand": ScenarioConfig(
            scenario_id="SCEN-09",
            scenario_name="prolonged_high_demand",
            description="Sustained 1.40x hospital-wide arrivals tested over 24h/72h/7-day horizons.",
            duration_hours=duration_hours,
            arrival_rate_multipliers={"ER": 1.45, "MED": 1.35, "ICU": 1.40, "SURG": 1.30, "PED": 1.35},
            emergency_bundle_share=0.22,
            policy_overrides={"fulfillment_mode": "partial"},
        ),
        "infeasible_resource_state": ScenarioConfig(
            scenario_id="SCEN-10",
            scenario_name="infeasible_resource_state",
            description="Strict fulfillment policy with saturated ICU beds (100% occupied) and mandatory critical requests -> proven INFEASIBLE.",
            duration_hours=min(duration_hours, 24.0),
            arrival_rate_multipliers={"ER": 0.4, "MED": 0.3, "ICU": 0.0, "SURG": 0.3, "PED": 0.3},
            target_initial_bed_occupancy_pct={"ICU": 1.00},
            injected_arrivals=[
                ExogenousPatientArrival(
                    request_id="INFEAS-ICU-CRIT-01",
                    patient_id="PAT-INFEAS-01",
                    department_code="ICU",
                    arrival_minute=30.0,
                    priority_level="critical",
                    external_priority_weight=10,
                    is_emergency=True,
                    is_emergency_bundle=True,
                    requires_bed=True,
                    requires_critical_bed=True,
                    required_ward_types=["icu"],
                    required_staff_roles={"doctor": 1, "nurse": 1},
                    required_qualifications=["acls"],
                    required_equipment_types={"ventilator": 1},
                    allow_partial_bundle=False,
                    allow_cross_dept_resources=False,
                    planned_los_mins=720.0,
                    source_tag="scenario_injection",
                )
            ],
            policy_overrides={"fulfillment_mode": "strict", "allow_cross_department_bed_transfer": False},
        ),
    }


def get_scenario_config(scenario_name: str, duration_hours: float | None = None) -> ScenarioConfig:
    """Resolve a named scenario configuration or raise ValueError if unknown."""
    reg = get_scenario_registry(duration_hours=duration_hours if duration_hours is not None else 24.0)
    key = scenario_name.strip().lower()
    if key not in reg:
        raise ValueError(f"Unknown scenario '{scenario_name}'. Available: {sorted(reg.keys())}")
    cfg = reg[key]
    if duration_hours is not None:
        cfg = cfg.model_copy(update={"duration_hours": float(duration_hours)})
    return cfg
