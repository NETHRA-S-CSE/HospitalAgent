# HospitalAgent — Research Findings & Presentation Guide (STEP 12)

## 1. Strongest Measured Results
- **Forecasting:** Bed occupancy `1h` XGBoost (`MAE 0.6566`, `R² 0.9875`, `WAPE 3.68%`), Inventory 7d XGBoost (`Mean Per-SKU WAPE 7.99%`, `R² 0.9540`), Staff available count `24h` (`MAE 0.1350`, `R² 0.8628`).
- **Optimization:** Zero hard constraint violations; solves `N=200` competing bed requests in milliseconds with `OPTIMAL` solutions and preserves joint emergency bundles atomically.
- **Simulation:** Outperforms or matches baseline across scarcity scenarios while enforcing strict 48h weekly staff limits and exact inventory conservation.

## 2. Cases Where Baseline Matches or Performs Better
- In single-seed `emergency_surge` (`24h`, `seed=42`), rule-based achieved `44/95` vs `43/95` admissions due to hidden downstream LoS realization luck and lower greedy runtime overhead.
- In simple unconstrained `normal_operations` or short shifts (`N=10`), greedy rule-based runs faster end-to-end because CP-SAT incurs model construction & validation overhead.
- On `cum_incoming_requests_1h`, `RandomForest` (`MAE 0.4998`, `WAPE 85.47%`) outperformed `XGBoost` (`MAE 0.5147`, `WAPE 88.02%`).

## 3. Recommended Demonstration Scenarios & Viva Q&A
- **Demo Scenarios:** (1) `bed_shortage` (admitted wait & priority trade-off), (2) `combined_crisis` (fulfillment lift vs censored tail transparency), (3) `infeasible_resource_state` (strict no-fabrication guarantee).
- **Viva Q: Why was absence recall only 1.28%?** A: Synthetic staff absences are independent ~8% stochastic Bernoulli coin flips without prior prodromal features, proving ML cannot replace live roster confirmation.
- **Viva Q: Why not drop CP-SAT when greedy has similar 24h normal fulfillment?** A: Greedy matches CP-SAT when resources are ample, whereas under scarcity, joint emergency bundles, and competing multi-department weights (`Scenario B/F/G`, `combined_crisis`), CP-SAT prevents suboptimal orphan/low-priority locks.