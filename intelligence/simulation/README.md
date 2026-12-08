# HospitalAgent — Hospital Digital Twin & What-If Simulation (STEP 11)

> **Synthetic Prototype Notice:** `intelligence/simulation/` is a **synthetic discrete-event simulation prototype** (`is_clinically_validated=False`, `synthetic_only=True`, `executable=False`). It operates strictly on virtual hospital state initialized from synthetic CSVs or caller-supplied snapshots, never modifies live PostgreSQL tables, never bypasses Member 1/Member 3 human approval workflows, and does not represent clinically validated outcomes.

---

## 1. Architecture & Responsibility Separation

Using **SimPy 4.1.2** with **minutes** as the internal simulation time unit (`virtual_timestamp = start_timestamp + timedelta(minutes=env.now)`), the package cleanly separates exogenous trace generation, authoritative state, optimization policies, patient lifecycles, and telemetry:

- [`schemas.py`](schemas.py) — Provisional computational Pydantic models (`SimulationConfig`, `ScenarioConfig`, `HospitalState`, `SimulatedPatient`, `PatientJourney`, `ResourceEvent`, `SimulationMetrics`, `SimulationResult`, `ScenarioComparisonResult`).
- [`hospital_environment.py`](hospital_environment.py) — Coherent single-timestamp dataset initializer (`build_initial_hospital_state`, `state_from_caller_snapshot`, `SimulationClock`) across all 12 CSVs (`130` beds: `ER=20, MED=50, ICU=16, SURG=24, PED=20`; `78` staff; `68` equipment items; `8` inventory SKUs).
- [`event_generator.py`](event_generator.py) — Seed-locked pre-generation (`generate_exogenous_trace`) of Poisson diurnal/weekend arrivals, Gamma LoS (hidden from allocation policies), surge windows, staff absences, equipment failures/repairs, confirmed replenishments, and historical replay (`use_historical_replay=True`, including `unmet_bed_demand=True` without emergency double-counting).
- [`resource_manager.py`](resource_manager.py) — Single authoritative virtual resource manager (`HospitalResourceManager`) enforcing bed conservation (`occupied + available + reserved + maintenance == total_capacity`), staff working-hour/rest/absence rules, equipment failure deferral while supporting a patient, centralized SKU stock conservation (`opening + replenishment - fulfilled_consumption == closing`), and atomic multi-resource bundle commits via independent `validate_optimization_result`.
- [`allocation_policies.py`](allocation_policies.py) — Fair strategy dispatcher (`run_allocation_strategy`) supporting `rule_based` (`run_rule_based_baseline`), `optimized` (OR-Tools CP-SAT optimizers), and causal `forecast_assisted` planning contexts.
- [`patient_process.py`](patient_process.py) — SimPy processes (`arrival_generator_process`, `patient_hold_and_discharge_process`, `staff_event_process`, `equipment_event_process`, `inventory_replenishment_process`, `surge_window_process`, `hourly_monitoring_process`).
- [`metrics_collector.py`](metrics_collector.py) — Continuous time-weighted integrals, separate admitted vs right-censored still-waiting timings, and SKU metrics.
- [`scenario_config.py`](scenario_config.py) & [`scenarios.py`](scenarios.py) — Scenarios 1–10 and public entrypoints (`run_scenario`, `compare_allocation_strategies`, `run_what_if_analysis`).
- [`digital_twin.py`](digital_twin.py) & [`run_simulation.py`](run_simulation.py) — `run_hospital_simulation`, debounced micro-step ordering (so simultaneous resource releases execute before allocations at identical virtual minutes), JSON/CSV event-log exports, and CLI runner.

---

## 2. SimPy Event Types & Discrete Lifecycles

Logged events (`ResourceEvent` with virtual timestamp, IDs, previous/updated states, and solver status):
- `patient_arrival`, `queue_entry`, `allocation_attempt`, `admission`, `resource_acquisition`, `discharge`, `resource_release`
- `staff_shift_start`, `staff_shift_end`, `staff_absence`, `staff_return`
- `equipment_failure`, `equipment_repair`
- `inventory_consumption`, `inventory_replenishment`
- `emergency_surge_start`, `emergency_surge_end`

### Allocation & Atomicity Guarantees
1. Patient journey follows `Arrival -> Waiting Queue -> Allocation Attempt -> Admission -> Hold (LoS) -> Discharge -> Resource Release`.
2. Every accepted proposal undergoes independent post-solve verification (`validate_optimization_result`) against live virtual state before modifying resources.
3. Emergency bundles (`requires_bed + staff_roles + equipment_types`) are committed atomically; missing mandatory categories roll back cleanly with zero orphan locks.
4. Equipment failing mid-use records an operational incident and defers maintenance downtime until patient release (never silently stripping active patient support).

---

## 3. Reproducibility & Waiting-Time Censoring

- **Shared Exogenous Trace:** Both `rule_based` and `optimized` runs receive independent deep copies of the identical initial `HospitalState` and `ExogenousEventTrace` (SHA-256 `trace_fingerprint` and `initial_snapshot_fingerprint` recorded). Allocation decisions never alter future arrivals, LoS, absences, failures, or replenishments.
- **Right-Censored Waiting Times:** Patients remaining in queues at simulation end are never assigned `0.0` wait; they record `censoring_status="right_censored_waiting"` with positive elapsed wait `simulation_end_minute - arrival_minute`, reported separately (`mean_waiting_censored_elapsed_mins`) from admitted patients (`mean_admitted_waiting_time_mins`).
- **Metric Denominators:** Bed & equipment utilization and queue length use continuous piecewise-constant integrals divided by total simulated minutes (`integral(state(t) dt) / (capacity * duration_minutes)`).

---

## 4. Execution & Test Commands

```powershell
# Run paired rule_based vs optimized comparison for a scenario (CLI)
.venv\Scripts\python.exe -m intelligence.simulation.run_simulation --scenario emergency_surge --duration-hours 24 --seed 42 --compare

# Run full 10-scenario (24h) + 72h + 7-day evaluation and generate 11 plots
.venv\Scripts\python.exe -m intelligence.evaluation.simulation_evaluation

# Run full Member 2 regression suite
.venv\Scripts\python.exe -m pytest tests/test_intelligence/ -v --durations=10
```

```python
from intelligence.simulation import compare_allocation_strategies, run_scenario, run_what_if_analysis

comp = compare_allocation_strategies("combined_crisis", duration_hours=24.0, random_seed=42, verify_reproducibility=True)
what_if = run_what_if_analysis(["emergency_surge", "capacity_expansion"], duration_hours=24.0, random_seed=42)
```

---

## 5. Actual Evaluation Results (Seed `42`)

Evaluation artifacts: [`simulation_report.md`](../evaluation/simulation_report.md), [`simulation_metrics.json`](../evaluation/simulation_metrics.json), [`simulation_scenario_comparison.csv`](../evaluation/simulation_scenario_comparison.csv), and 11 plots in `intelligence/evaluation/plots/simulation_*.png`.

| Scenario (24h unless noted) | Rule Admitted / Req (Wait m) | Opt Admitted / Req (Wait m) | Bed Util % (Opt) | Opt Avg Queue | Latency (Rule / Opt ms) | Hard Violations |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `normal_operations` | `47/58` (`19.13`) | `48/58` (`16.93`) | `82.29%` | `3.21` | `12.77 / 1.37` | `0 / 0` |
| `emergency_surge` | `44/95` (`40.73`) | `43/95` (`27.79`) | `83.92%` | `19.46` | `20.91 / 7.67` | `0 / 0` |
| `bed_shortage` | `19/58` (`123.68`) | `19/58` (`35.50`) | `97.21%` | `14.35` | `15.24 / 1.79` | `0 / 0` |
| `staff_absence` | `41/58` (`15.27`) | `41/58` (`15.27`) | `80.90%` | `5.95` | `14.92 / 2.49` | `0 / 0` |
| `equipment_failure` | `41/58` (`15.27`) | `41/58` (`15.27`) | `80.90%` | `5.95` | `14.60 / 3.94` | `0 / 0` |
| `inventory_shortage` | `46/58` (`19.55`) | `47/58` (`17.29`) | `82.08%` | `3.49` | `17.10 / 5.04` | `0 / 0` (`1` SKU stockout) |
| `combined_crisis` | `23/106` (`50.63`) | `28/106` (`125.35`) | `84.03%` | `32.53` | `32.62 / 6.65` | `0 / 0` |
| `capacity_expansion` | `54/95` (`22.75`) | `53/95` (`12.59`) | `81.82%` | `15.32` | `22.53 / 11.44` | `0 / 0` |
| `prolonged_high_demand` | `50/97` (`48.94`) | `51/97` (`56.95`) | `86.04%` | `16.64` | `33.15 / 5.74` | `0 / 0` |
| `infeasible_resource_state` | `19/21` (`9.10`) | `19/21` (`9.10`) | `75.85%` | `2.00` | `19.27 / 1.19` | `0 / 0` |
| `normal_operations_72h` (`72h`) | `94/205` (`470.09`) | `94/205` (`421.65`) | `89.23%` | `—` | `wall 12.8s / 18.7s` | `0 / 0` |
| `prolonged_high_demand_168h` (`7d`) | `111/649` (`2196.51`) | `116/649` (`2327.38`) | `83.85%` | `-1.28` diff | `wall 22.8s / 57.2s` | `0 / 0` |

- **Reproducibility Verified (`normal_operations` 24h repeated):** `True` (`exogenous_trace_fingerprint`, `metrics.without_timing()`, and `event_summary` match identically).
- **Department-Fair Candidate Selection (STEP 13):** `select_department_fair_batch(...)` prevents cross-department Head-of-Line starvation when saturated departments exceed `DEFAULT_MAX_ALLOCATION_BATCH = 25` waiters while preserving emergency -> priority -> FIFO order inside each department.
- **Exact Queue-Time Conservation & Symmetric E2E Latency (STEP 13):** Continuous unrounded timestamps + `queue_time_integral_mins` yield `0.0` min max conservation error across all 248 post-fix benchmark runs, alongside `mean_allocation_latency_ms`, `median_allocation_latency_ms`, `p95_allocation_latency_ms`, `mean_solver_only_latency_ms`, and `latency_breakdown_ms`.
- **Stock Conservation Verified:** All 8 SKUs preserve `opening_stock + replenished_quantity - fulfilled_consumption == closing_stock` (in `inventory_shortage`, `SUP-BCT-008` logs `1` stockout / `1` uncovered tube before `+300` replenishment arrives).

---

## 6. Teammate Integration & Known Limitations

- **Member 1 (`SimulationProvider`):** Wrap `run_scenario` / `compare_allocation_strategies` inside `agents/tools/` adapters mapping `unresolved_requests` count in `department_metrics[dept]` -> `simulated_shortage`, keeping `hypothetical=True, execution_performed=False`.
- **Member 3 (`DigitalTwinPage` / API):** `resource_metrics["dept_occupancy_series"]`, `queue_length_series`, and `inventory_series` directly match the hourly chart curves expected by the frontend Digital Twin view once `contracts/api_contracts.json` locks request/response shapes.
- **Known Limitations:** Synthetic Poisson/Gamma arrival & LoS calibration only; historical dataset contains `56h` weekly staff schedules (provisional `48h` cap enforced during simulation) and `0` observed stockouts; forecast models trained on the full 365-day dataset share the synthetic horizon unless evaluated against unseen future traces.
