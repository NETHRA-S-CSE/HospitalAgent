# Hospital Digital Twin — SimPy Evaluation Report (STEP 11)

- **Random Seed:** `42` | **Reproducibility Verified (24h Normal):** `True`
- **Dataset Fingerprint:** `b088fc9cc274d83c0f8e353aa3268ca817319a31612eef08082d8fb6336f9274`

> **Synthetic Prototype Disclaimer:** All scenarios run against synthetic datasets and synthetic provisional policies (`is_clinically_validated=False`). Simulated outcomes are exploratory benchmarks and do not execute real hospital actions.

## 1. 24-Hour Paired Strategy Comparison Across All 10 Scenarios

| Scenario | Strategy | Admitted / Incoming | Fulfillment | Immediate Rate | Mean Adm Wait (m) | Censored Wait (m) | Avg Queue | Bed Util % | Transfers | Stockouts | Latency (ms) | Violations |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `normal_operations` | `rule_based` | 47 / 58 | 81.03% | 63.79% | 19.13 | 336.15 | 3.19 | 82.29% | 0 | 0 | 12.77 | 0 |
| `normal_operations` | `optimized` | 48 / 58 | 82.76% | 63.79% | 16.93 | 380.61 | 3.21 | 82.29% | 0 | 0 | 1.37 | 0 |
| `emergency_surge` | `rule_based` | 44 / 95 | 46.32% | 34.74% | 40.73 | 512.30 | 19.39 | 83.92% | 0 | 0 | 20.91 | 0 |
| `emergency_surge` | `optimized` | 43 / 95 | 45.26% | 34.74% | 27.79 | 515.87 | 19.46 | 83.92% | 0 | 0 | 7.67 | 0 |
| `bed_shortage` | `rule_based` | 19 / 58 | 32.76% | 22.41% | 123.68 | 486.50 | 14.81 | 97.21% | 0 | 0 | 15.24 | 0 |
| `bed_shortage` | `optimized` | 19 / 58 | 32.76% | 22.41% | 35.50 | 512.51 | 14.35 | 97.21% | 0 | 0 | 1.79 | 0 |
| `staff_absence` | `rule_based` | 41 / 58 | 70.69% | 63.79% | 15.27 | 466.91 | 5.95 | 80.90% | 0 | 0 | 14.92 | 0 |
| `staff_absence` | `optimized` | 41 / 58 | 70.69% | 63.79% | 15.27 | 466.91 | 5.95 | 80.90% | 0 | 0 | 2.49 | 0 |
| `equipment_failure` | `rule_based` | 41 / 58 | 70.69% | 63.79% | 15.27 | 466.91 | 5.95 | 80.90% | 0 | 0 | 14.60 | 0 |
| `equipment_failure` | `optimized` | 41 / 58 | 70.69% | 63.79% | 15.27 | 466.91 | 5.95 | 80.90% | 0 | 0 | 3.94 | 0 |
| `inventory_shortage` | `rule_based` | 46 / 58 | 79.31% | 62.07% | 19.55 | 341.78 | 3.47 | 82.08% | 0 | 1 | 17.10 | 0 |
| `inventory_shortage` | `optimized` | 47 / 58 | 81.03% | 62.07% | 17.29 | 382.72 | 3.49 | 82.08% | 0 | 1 | 5.04 | 0 |
| `combined_crisis` | `rule_based` | 23 / 106 | 21.70% | 16.98% | 50.63 | 562.50 | 33.23 | 83.97% | 0 | 0 | 32.62 | 0 |
| `combined_crisis` | `optimized` | 28 / 106 | 26.42% | 16.98% | 125.35 | 555.61 | 32.53 | 84.03% | 0 | 0 | 6.65 | 0 |
| `capacity_expansion` | `rule_based` | 54 / 95 | 56.84% | 50.53% | 22.75 | 506.13 | 15.26 | 81.82% | 0 | 0 | 22.53 | 0 |
| `capacity_expansion` | `optimized` | 53 / 95 | 55.79% | 50.53% | 12.59 | 509.45 | 15.32 | 81.82% | 0 | 0 | 11.44 | 0 |
| `prolonged_high_demand` | `rule_based` | 50 / 97 | 51.55% | 37.11% | 48.94 | 442.94 | 16.16 | 86.10% | 0 | 0 | 33.15 | 0 |
| `prolonged_high_demand` | `optimized` | 51 / 97 | 52.58% | 36.08% | 56.95 | 457.77 | 16.64 | 86.04% | 0 | 0 | 5.74 | 0 |
| `infeasible_resource_state` | `rule_based` | 19 / 21 | 90.48% | 80.95% | 9.10 | 1351.00 | 2.00 | 75.85% | 0 | 0 | 19.27 | 0 |
| `infeasible_resource_state` | `optimized` | 19 / 21 | 90.48% | 80.95% | 9.10 | 1351.00 | 2.00 | 75.85% | 0 | 0 | 1.19 | 0 |

## 2. Multi-Day (72h & 7-Day) Paired Benchmarks

| Benchmark | Strategy | Admitted / Incoming | Fulfillment | Mean Adm Wait (m) | Bed Util % | Transfers | Wall Time (ms) | Violations |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `normal_operations_72h` (72h) | `rule_based` | 94 / 205 | 45.85% | 470.09 | 89.18% | 0 | 12775.6 | 0 |
| `normal_operations_72h` (72h) | `optimized` | 94 / 205 | 45.85% | 421.65 | 89.23% | 0 | 18744.0 | 0 |
| `prolonged_high_demand_168h` (168h) | `rule_based` | 111 / 649 | 17.10% | 2196.51 | 83.49% | 0 | 22777.7 | 0 |
| `prolonged_high_demand_168h` (168h) | `optimized` | 116 / 649 | 17.87% | 2327.38 | 83.85% | 0 | 57195.1 | 0 |