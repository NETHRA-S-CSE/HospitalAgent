# Bed Demand Forecasting — Test Set Evaluation Report

- **Model Version:** `bed_xgb_v1.0.0`
- **Test Observations:** `6450`
- **Test Date Range (UTC):** `2026-10-14 06:00:00+00:00` to `2026-12-06 23:00:00+00:00`

> **Synthetic Evaluation Notice:** All metrics are measured strictly on held-out synthetic test observations (`seed=42`). Models are not clinically validated.

## 1. Occupied Beds (`target_occupied_beds_{h}h`)

| Horizon | Model | MAE | RMSE | WAPE | R² |
| :--- | :--- | ---: | ---: | ---: | ---: |
| 1h | Persistence | 0.6626 | 1.0697 | 0.0372 | 0.9869 |
| 1h | SeasonalNaive24h | 3.1598 | 4.1283 | 0.1773 | 0.8046 |
| 1h | RandomForest | 0.6622 | 1.0575 | 0.0372 | 0.9872 |
| 1h | XGBoost | 0.6566 | 1.0450 | 0.0368 | 0.9875 |
| 6h | Persistence | 2.0617 | 2.8384 | 0.1157 | 0.9075 |
| 6h | SeasonalNaive24h | 3.1499 | 4.1189 | 0.1768 | 0.8052 |
| 6h | RandomForest | 1.7715 | 2.3685 | 0.0994 | 0.9356 |
| 6h | XGBoost | 1.7118 | 2.2927 | 0.0961 | 0.9396 |
| 12h | Persistence | 2.7823 | 3.7471 | 0.1563 | 0.8384 |
| 12h | SeasonalNaive24h | 3.1411 | 4.1025 | 0.1765 | 0.8063 |
| 12h | RandomForest | 2.2288 | 2.9003 | 0.1252 | 0.9032 |
| 12h | XGBoost | 2.1595 | 2.8145 | 0.1213 | 0.9088 |
| 24h | Persistence | 3.1327 | 4.0865 | 0.1762 | 0.8065 |
| 24h | SeasonalNaive24h | 3.1327 | 4.0865 | 0.1762 | 0.8065 |
| 24h | RandomForest | 2.6546 | 3.4462 | 0.1493 | 0.8624 |
| 24h | XGBoost | 2.6149 | 3.3513 | 0.1471 | 0.8699 |

## 2. Unmet Bed Demand (`target_unmet_bed_demand_{h}h`)

| Horizon | Model | MAE | RMSE | WAPE | Pos Events | Precision | Recall | F1 | False Negatives |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1h | Persistence | 0.0242 | 0.2120 | 1.6082 | 68 | 0.2647 | 0.2647 | 0.2647 | 50 |
| 1h | SeasonalNaive24h | 0.0288 | 0.2303 | 1.9175 | 68 | 0.0588 | 0.0588 | 0.0588 | 64 |
| 1h | RandomForest | 0.0206 | 0.1774 | 1.3711 | 68 | 0.1921 | 0.5 | 0.2776 | 34 |
| 1h | XGBoost | 0.0166 | 0.1666 | 1.1031 | 68 | 0.2043 | 0.5588 | 0.2992 | 30 |
| 6h | Persistence | 0.0295 | 0.2356 | 1.9588 | 68 | 0.0294 | 0.0294 | 0.0294 | 66 |
| 6h | SeasonalNaive24h | 0.0288 | 0.2303 | 1.9175 | 68 | 0.0588 | 0.0588 | 0.0588 | 64 |
| 6h | RandomForest | 0.0175 | 0.1748 | 1.1649 | 68 | 0.0606 | 0.0588 | 0.0597 | 64 |
| 6h | XGBoost | 0.0150 | 0.1675 | 1.0 | 68 | 0.0815 | 0.2794 | 0.1262 | 49 |
| 12h | Persistence | 0.0290 | 0.2306 | 2.0326 | 66 | 0.0147 | 0.0152 | 0.0149 | 65 |
| 12h | SeasonalNaive24h | 0.0281 | 0.2245 | 1.9674 | 66 | 0.0588 | 0.0606 | 0.0597 | 62 |
| 12h | RandomForest | 0.0158 | 0.1633 | 1.1087 | 66 | 0.0526 | 0.0606 | 0.0563 | 62 |
| 12h | XGBoost | 0.0143 | 0.1595 | 1.0 | 66 | 0.0826 | 0.1515 | 0.107 | 56 |
| 24h | Persistence | 0.0281 | 0.2245 | 1.9674 | 66 | 0.0588 | 0.0606 | 0.0597 | 62 |
| 24h | SeasonalNaive24h | 0.0281 | 0.2245 | 1.9674 | 66 | 0.0588 | 0.0606 | 0.0597 | 62 |
| 24h | RandomForest | 0.0150 | 0.1619 | 1.0543 | 66 | 0.0345 | 0.0303 | 0.0323 | 64 |
| 24h | XGBoost | 0.0143 | 0.1595 | 1.0 | 66 | 0.0842 | 0.1212 | 0.0994 | 58 |

## 3. Limitations
- `MED` contains `0` positive overflow events in both validation and test partitions; per-department precision/recall/F1 for `MED` are reported as `undefined`.
- Sparse hourly overflow events (~1% positive rate) limit regression R² on `unmet_bed_demand`.
