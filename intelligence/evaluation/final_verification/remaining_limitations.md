# STEP 15D Remaining Limitations & Integration Notes (`remaining_limitations.md`)

1. **Synthetic Data & Clinical Validation Boundary:**
   - All forecasting models, optimization policy parameters (`policy_source="synthetic_test_policy"`), and discrete-event simulation runs rely solely on synthetic 365-day hospital data (`seed=42`, schema configs `ER=20, MED=50, ICU=16, SURG=24, PED=20`). None are clinically validated.
2. **Staff Forecast Mid-Shift Horizon Convention (`hours=8`):**
   - `predict_staff_demand` preserves its existing contract where mid-shift issuance (e.g., `08:00 UTC`) with `hours=8` estimates the ongoing `07:00–15:00` shift (`is_ongoing_shift=True`, strictly using pre-shift features `<= 07:00 UTC`), while `hours=16` forecasts the next unstarted shift (`15:00–23:00`). Cross-team contract sign-off is required before altering whether mid-shift `hours=8` should instead jump to `15:00–23:00`.
3. **Unconfigured Staffing Requirements:**
   - Because synthetic shift history lacks ground-truth clinical staffing ratios, `staffing_policy=None` returns `required_staff=None`, `predicted_staff_shortage=None`, and `staffing_policy_status="policy_not_configured"`. Minimum safe staffing levels must be supplied by approved caller/hospital configuration.
4. **Absence & Rare-Surge Forecasting Weaknesses (Preserved Unconcealed):**
   - Held-out `8h` staff XGBoost absence recall remains low (`1.28%` in STEP 12 evaluation; absence `R^2 < 0`), ICU `6h` admission `R^2` is negative due to low sparse count variance, and unannounced emergency surges remain underpredicted because surge events are exogenous rather than predictable from lagged features.
5. **High-Load Solver Scale (`N=200` Within `2.0s` Simulation Wall Budget):**
   - With `solver_time_limit_seconds=2.0` (`build_simulation_policy`), `N=200` concurrent staggered requests across `130` beds now solves Stage 1 to `OPTIMAL` (`120` fulfilled beds, `0` violations) after maximal-clique compression, whereas Stage 2 tie-breaking still exhausts remaining `~1.0s` (`solver_status="FEASIBLE"` rather than proven `"OPTIMAL"`). Identical unbooked bed symmetry (`50!` MED permutations) explains the Stage 2 proof tail.
6. **Simulation Strategy Parity Under Tight Capacity:**
   - Across `248` paired simulation runs (`24h` and multi-day `72h/168h`), OR-Tools CP-SAT and the corrected fair greedy baseline yield virtually indistinguishable admission fulfillment and waiting times (`-0.25 pp` to `+0.03%` wait diff) because both share fair multi-department candidate selection, identical exogenous arrivals, and hard compatibility constraints on tight capacity bottlenecks.
7. **Provisional Computational Schemas Pending Team Sign-Off:**
   - Member 2 contracts in `intelligence/integration/proposed_api_contracts.json` and `proposed_data_schema.json` remain provisional proposals pending cross-team approval with Members 1 and 3.
8. **Absent Standalone Waiting-Time ML Model:**
   - Wait-time outcomes remain SimPy discrete-event scenario estimates; no standalone ML waiting-time regression model is trained or exposed.
