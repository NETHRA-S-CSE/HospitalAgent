# Inventory Consumption Forecasting — Test Set Evaluation Report

- **Model Version:** `inventory_xgb_v1.0.0` (`pooled`)
- **Test Observations:** `1920` (8 SKUs x 5 departments)
- **Test Date Range (UTC):** `2026-10-14 00:00:00+00:00` to `2026-11-30 00:00:00+00:00`

> **Unit Preservation Notice:** Because the 8 SKUs use distinct incompatible units (`boxes`, `units`, `bags`, `packs`, `bottles`, `tubes`), cross-SKU summaries report scale-normalized WAPE and R², while raw MAE/RMSE are reported per SKU in native units.

## 1. Scale-Normalized Cross-SKU Summary

| Horizon | Model | Mean Per-SKU WAPE | Mean Per-SKU R² | Underprediction Rate |
| :--- | :--- | ---: | ---: | ---: |
| 1d | PrevDayPersistence | 0.2337 | 0.622 | 0.3297 |
| 1d | Historical7dAverage | 0.1905 | 0.7395 | 0.3036 |
| 1d | SeasonalNaive7d | 0.2467 | 0.5873 | 0.3563 |
| 1d | RandomForest | 0.1792 | 0.7631 | 0.2875 |
| 1d | XGBoost | 0.1786 | 0.7644 | 0.2797 |
| 3d | PrevDayPersistence | 0.2190 | 0.6621 | 0.4255 |
| 3d | Historical7dAverage | 0.1310 | 0.8753 | 0.3823 |
| 3d | SeasonalNaive7d | 0.1552 | 0.8312 | 0.4172 |
| 3d | RandomForest | 0.1191 | 0.8996 | 0.3870 |
| 3d | XGBoost | 0.1134 | 0.9075 | 0.3698 |
| 7d | PrevDayPersistence | 0.2023 | 0.7068 | 0.4885 |
| 7d | Historical7dAverage | 0.1016 | 0.9267 | 0.4443 |
| 7d | SeasonalNaive7d | 0.1016 | 0.9267 | 0.4443 |
| 7d | RandomForest | 0.0886 | 0.9444 | 0.4818 |
| 7d | XGBoost | 0.0799 | 0.954 | 0.4510 |

## 2. Per-SKU Performance (7-Day Horizon, Native Units)

| SKU | Unit | XGBoost MAE | XGBoost RMSE | XGBoost WAPE | Hist7dAvg WAPE | Mean Signed Error |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| SUP-BCT-008 | tubes | 6.1875 | 7.8419 | 0.0667 | 0.0958 | -0.9042 |
| SUP-GLV-001 | boxes | 4.3375 | 5.6785 | 0.0771 | 0.0940 | -0.8875 |
| SUP-IVF-004 | bags | 3.3083 | 4.6494 | 0.0794 | 0.1156 | -0.6667 |
| SUP-MSK-002 | boxes | 1.9042 | 2.4023 | 0.0790 | 0.1012 | +0.1542 |
| SUP-OXY-006 | units | 1.7208 | 2.1842 | 0.0769 | 0.0868 | -0.3208 |
| SUP-SAN-007 | bottles | 1.4750 | 1.9685 | 0.0972 | 0.1090 | +0.4167 |
| SUP-SUT-005 | packs | 1.3500 | 1.7272 | 0.0786 | 0.1084 | +0.5250 |
| SUP-SYR-003 | units | 11.1542 | 14.5068 | 0.0839 | 0.1018 | -4.0375 |
