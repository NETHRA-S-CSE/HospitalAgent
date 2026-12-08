# Resource Allocation Optimization — Deterministic Scenario Evaluation Report

> **Synthetic Prototype Disclaimer:** Evaluated strictly on deterministic synthetic hospital scenarios (`policy_source='synthetic_test_policy'`). Not clinically validated; all proposals require human approval and live backend revalidation.

## 1. OR-Tools CP-SAT vs Rule-Based Baseline Summary

| Scenario | Solver | Status / Fulfillment | Fulfilled / Eligible | Rate | Latency (ms) | Transfers | Hard Violations |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `Scenario_A_Normal_Operations` | OR-Tools CP-SAT | `OPTIMAL` / `COMPLETE` | 5 / 5 | 100.00% | 3.047 | 0 | 0 |
| `Scenario_A_Normal_Operations` | Rule Baseline | `FEASIBLE` / `COMPLETE` | 5 / 5 | 100.00% | 2.589 | 0 | 0 |
| `Scenario_B_Bed_Shortage` | OR-Tools CP-SAT | `OPTIMAL` / `PARTIAL` | 3 / 5 | 60.00% | 4.052 | 0 | 0 |
| `Scenario_B_Bed_Shortage` | Rule Baseline | `FEASIBLE` / `PARTIAL` | 3 / 5 | 60.00% | 0.918 | 1 | 0 |
| `Scenario_C_Staff_Shortage` | OR-Tools CP-SAT | `OPTIMAL` / `PARTIAL` | 1 / 3 | 33.33% | 0.799 | 0 | 0 |
| `Scenario_C_Staff_Shortage` | Rule Baseline | `FEASIBLE` / `PARTIAL` | 1 / 3 | 33.33% | 0.546 | 0 | 0 |
| `Scenario_D_Working_Hour_Constraints` | OR-Tools CP-SAT | `OPTIMAL` / `COMPLETE` | 2 / 2 | 100.00% | 0.940 | 2 | 0 |
| `Scenario_D_Working_Hour_Constraints` | Rule Baseline | `FEASIBLE` / `COMPLETE` | 2 / 2 | 100.00% | 0.729 | 1 | 0 |
| `Scenario_E_Equipment_Failure` | OR-Tools CP-SAT | `OPTIMAL` / `COMPLETE` | 2 / 2 | 100.00% | 0.837 | 1 | 0 |
| `Scenario_E_Equipment_Failure` | Rule Baseline | `FEASIBLE` / `COMPLETE` | 2 / 2 | 100.00% | 0.743 | 1 | 0 |
| `Scenario_F_Emergency_Surge` | OR-Tools CP-SAT | `OPTIMAL` / `PARTIAL` | 2 / 3 | 66.67% | 6.486 | 0 | 0 |
| `Scenario_F_Emergency_Surge` | Rule Baseline | `FEASIBLE` / `PARTIAL` | 2 / 3 | 66.67% | 1.593 | 3 | 0 |
| `Scenario_G_Conflicting_Resource_Requests` | OR-Tools CP-SAT | `OPTIMAL` / `PARTIAL` | 2 / 3 | 66.67% | 3.659 | 2 | 0 |
| `Scenario_G_Conflicting_Resource_Requests` | Rule Baseline | `FEASIBLE` / `PARTIAL` | 2 / 3 | 66.67% | 0.849 | 2 | 0 |
| `Scenario_H_Infeasible_Strict_State` | OR-Tools CP-SAT | `INFEASIBLE` / `INFEASIBLE` | 0 / 5 | 0.00% | 0.870 | 0 | 0 |
| `Scenario_H_Infeasible_Strict_State` | Rule Baseline | `INFEASIBLE` / `INFEASIBLE` | 0 / 5 | 0.00% | 0.954 | 0 | 0 |

## 2. Policy & Snapshot Safeguards (Scenarios I & J)
- **Scenario I (Missing Policy):** `expected_error_raised=True` (`MissingOptimizationPolicyError`: Bed allocation requires 'bed_compatibility_rules' and 'critical_bed_policy_configured=True' in policy.)
- **Scenario J (Stale Snapshot & Live State Change):** `stale_error_raised=True`, post-mutation independent revalidation violations=`1` (`['bed_occupied']`).
