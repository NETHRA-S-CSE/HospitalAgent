# HospitalAgent Member 2 — Corrected Post-Fix Evaluation Report (STEP 13)

> **Synthetic Prototype Notice:** All results are measured strictly from synthetic hospital operations data (`seed=42` data generation, `seeds 101–110` simulation traces, `is_clinically_validated=False`, `synthetic_only=True`). Pre-fix STEP 12 files in `intelligence/evaluation/` remain untouched for audit traceability.

---

## 1. Benchmark Execution Scope & Environment

- **Experiment Manifest ([`benchmark_run_manifest.json`](benchmark_run_manifest.json)):**
  - Planned & completed simulation pairs: **`124/124` pairs (`248/248` individual main + multi-day runs)**, `0` failed runs.
  - Forecast-assisted causal comparison probe: `6` pairs (`normal_operations`, `emergency_surge` × seeds `101, 102, 103`, testing `rule_based`, `optimized`, `forecast_assisted`).
  - Total full simulation benchmark wall runtime: **`1397.06s`** (including optimization scalability + regression probes).
  - Queue-time conservation error across all `248` post-fix runs: **`0.0` min max error** (previously `0.50` min in STEP 12).
  - Proposed hard constraint violations & independent validation failures across all `248` runs: **`0` / `0`**.

---

## 2. Before vs After Benchmark Comparison (`before_after_comparison.csv`)

Eliminating cross-department Head-of-Line queue starvation (`Defect A`) and reverse-aging FIFO inversion (`Defect B`) substantially increased admission fulfillment and reduced waiting times across both strategies whenever one department saturated while downstream wards remained open:

### 2.1 Main 24-Hour Suite (`n = 10` Seeds `101–110` per Scenario)

| Scenario | Pre-Fix Rule Fulfill | Post-Fix Rule Fulfill | Rule Delta (pp) | Pre-Fix Opt Fulfill | Post-Fix Opt Fulfill | Opt Delta (pp) | Opt Restricted Wait Delta (min) | Opt Admitted Wait (Pre -> Post min) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `emergency_surge` | 34.70% | **45.04%** | **+10.34 pp** | 35.97% | **45.04%** | **+9.07 pp** | **-36.299 m** | `80.32 -> 40.53` |
| `combined_crisis` | 27.43% | **37.08%** | **+9.65 pp** | 28.07% | **37.08%** | **+9.01 pp** | **-42.883 m** | `88.77 -> 53.56` |
| `capacity_expansion` | 46.56% | **54.79%** | **+8.23 pp** | 46.48% | **54.79%** | **+8.31 pp** | **-25.860 m** | `59.19 -> 36.01` |
| `prolonged_high_demand` | 47.42% | **51.89%** | **+4.47 pp** | 47.21% | **51.89%** | **+4.68 pp** | **-14.513 m** | `38.23 -> 29.80` |
| `equipment_failure` | 62.46% | **64.09%** | **+1.63 pp** | 61.97% | **64.09%** | **+2.12 pp** | **-8.830 m** | `32.84 -> 34.41` |
| `inventory_shortage` | 64.94% | **66.56%** | **+1.62 pp** | 64.86% | **66.31%** | **+1.45 pp** | **-5.622 m** | `26.04 -> 32.35` |
| `staff_absence` | 64.02% | **65.64%** | **+1.62 pp** | 63.95% | **65.64%** | **+1.69 pp** | **-7.585 m** | `30.33 -> 36.26` |
| `bed_shortage` | 26.74% | **28.17%** | **+1.43 pp** | 27.13% | **28.17%** | **+1.04 pp** | **-5.685 m** | `83.84 -> 76.38` |
| `normal_operations` | 65.86% | **67.12%** | **+1.26 pp** | 65.90% | **66.87%** | **+0.97 pp** | **-5.218 m** | `29.63 -> 34.26` |
| `infeasible_resource_state` | 81.23% | 81.23% | `0.00 pp` | 81.23% | 81.23% | `0.00 pp` | `0.000 m` | `1.45 -> 1.45` |

### 2.2 Multi-Day Stress Suite (`72h` & `168h`, `n = 3` Seeds `101–103`)

| Horizon | Scenario | Pre-Fix Opt Fulfill | Post-Fix Opt Fulfill | Opt Delta (pp) | Opt Restricted Wait Delta (min) | Opt Admitted Wait (Pre -> Post min) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **72h** | `emergency_surge` | 23.91% | **33.88%** | **+9.97 pp** | **-197.107 m** | `626.80 -> 294.03` |
| **72h** | `normal_operations` | 41.13% | **47.26%** | **+6.13 pp** | **-107.488 m** | `594.59 -> 311.31` |
| **72h** | `prolonged_high_demand` | 28.70% | **34.67%** | **+5.97 pp** | **-105.611 m** | `818.43 -> 335.60` |
| **72h** | `combined_crisis` | 25.06% | **28.65%** | **+3.59 pp** | **-164.119 m** | `1138.79 -> 295.15` |
| **168h** | `emergency_surge` | 11.36% | **23.38%** | **+12.02 pp** | **-612.147 m** | `626.80 -> 419.73` |
| **168h** | `combined_crisis` | 12.99% | **19.52%** | **+6.53 pp** | **-331.122 m** | `1393.97 -> 467.46` |
| **168h** | `prolonged_high_demand` | 21.63% | **23.03%** | **+1.40 pp** | **-156.040 m** | `2538.57 -> 631.35` |
| **168h** | `normal_operations` | 35.99% | 35.57% | `-0.42 pp` | **-174.691 m** | `2528.75 -> 719.50` |

---

## 3. Honest Rule-Based vs OR-Tools Post-Fix Comparison

A key scientific finding after remediating Defects A and B is that **removing cross-department starvation and using consistent priority/aging order largely equalizes dynamic greedy vs OR-Tools fulfillment in arrival-driven SimPy sweeps**:
- Across **`15` of `18`** post-fix `(experiment_group, scenario_name)` groups (`corrected_benchmark_summary.csv`), paired `opt_fulfill_mean - rule_fulfill_mean` is **`0.0 pp`** (`95% CI [0.0, 0.0]`).
- In the remaining `3` groups (`normal_operations` 24h & 72h, `inventory_shortage` 24h), paired difference is `-0.147 pp` to `-0.247 pp` (`95% CI` covers `0.0`), reflecting minor single-patient downstream tie-break variance when no concurrent cross-patient conflicts remain.
- Where concurrent multi-request contention *does* occur simultaneously inside a batch (`optimization_scalability.csv` static batch benchmarks):
  - At `N = 50` requests (`39` beds): OR-Tools achieves **`80.0%`** (`40/50`) vs rule-based **`78.0%`** (`39/50`), mean E2E latency **`153.10 ms`** vs **`2.11 ms`**.
  - At `N = 100` requests (`78` beds): both achieve **`78.0%`** (`78/100`), OR-Tools `OPTIMAL` (`0.0` optimality gap) in **`786.74 ms`** vs **`6.59 ms`**.
  - At `N = 200` requests (`156` beds): OR-Tools achieves **`86.0%`** (`172/200`, `FEASIBLE` within 5s budget) vs rule-based **`85.5%`** (`171/200`), mean E2E latency **`6108.35 ms`** vs **`22.09 ms`**.
- **Consistent End-to-End Decision Latency Across 248 Simulation Runs:**
  - `rule_based`: mean **`22.511 ms`** per allocation sweep (`P95 = 28.399 ms`, mean simulation wall time **`3288.76 ms`**).
  - `optimized` (two-stage CP-SAT): mean **`42.539 ms`** per allocation sweep (`P95 = 45.871 ms`, mean simulation wall time **`7161.80 ms`**).
  - Symmetric single-call Batch=15 audit: `rule_based = 6.323 ms` vs `optimized = 25.743 ms` (`22.746 ms` internal CP-SAT two-stage build+solve).

---

## 4. Artifacts & Visualizations Produced Under `intelligence/evaluation/post_fix/`

- Data & Statistical Outputs: [`regression_results.json`](regression_results.json), [`benchmark_run_manifest.json`](benchmark_run_manifest.json), [`corrected_benchmark_raw_results.csv`](corrected_benchmark_raw_results.csv), [`corrected_benchmark_summary.csv`](corrected_benchmark_summary.csv), [`corrected_statistical_results.json`](corrected_statistical_results.json), [`before_after_comparison.csv`](before_after_comparison.csv), [`optimization_scalability.csv`](optimization_scalability.csv).
- Comparison Plots (`plots/`): `before_after_fulfillment_comparison.png`, `before_after_waiting_time_comparison.png`, `before_after_multiday_comparison.png`, `post_fix_queue_fairness_department_breakdown.png`, `post_fix_allocation_latency_breakdown.png`, `post_fix_optimization_scalability.png`, `post_fix_combined_crisis_comparison.png`, `post_fix_queue_conservation_verification.png`, `post_fix_constraint_violations.png`.
