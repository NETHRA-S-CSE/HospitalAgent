# Patient Admission Forecasting — Test Set Evaluation Report

- **Model Version:** `admission_xgb_v1.0.0` (`department_specific`)
- **Test Observations:** `6450`
- **Test Date Range (UTC):** `2026-10-14 06:00:00+00:00` to `2026-12-06 23:00:00+00:00`

> **Synthetic Evaluation Notice:** All metrics are measured strictly on held-out synthetic test observations (`seed=42`). Models are not clinically validated.

## 1. Cumulative Admitted Patients (`target_cum_admissions_{h}h`)

| Horizon | Model | MAE | RMSE | WAPE | R² | Mean Signed Error |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 1h | RatePersistence24h | 0.5279 | 0.8853 | 0.9265 | 0.019 | -0.1338 |
| 1h | SeasonalNaive24h | 0.6611 | 1.0744 | 1.1603 | -0.445 | +0.0003 |
| 1h | RandomForest | 0.4915 | 0.8242 | 0.8626 | 0.1496 | -0.0812 |
| 1h | XGBoost | 0.4828 | 0.8136 | 0.8473 | 0.1714 | -0.0865 |
| 6h | RatePersistence24h | 1.7226 | 2.3886 | 0.5049 | 0.4762 | -0.0153 |
| 6h | SeasonalNaive24h | 1.8330 | 2.5177 | 0.5372 | 0.418 | +0.0011 |
| 6h | RandomForest | 1.3533 | 1.8530 | 0.3966 | 0.6848 | +0.0231 |
| 6h | XGBoost | 1.3532 | 1.8430 | 0.3966 | 0.6882 | +0.0143 |
| 12h | RatePersistence24h | 2.5450 | 3.4773 | 0.3733 | 0.6362 | +0.0051 |
| 12h | SeasonalNaive24h | 2.5465 | 3.4288 | 0.3735 | 0.6463 | +0.0076 |
| 12h | RandomForest | 1.8650 | 2.5066 | 0.2736 | 0.811 | +0.0997 |
| 12h | XGBoost | 1.8434 | 2.4760 | 0.2704 | 0.8156 | +0.0710 |
| 24h | RatePersistence24h | 3.6764 | 4.8528 | 0.2693 | 0.7845 | +0.0017 |
| 24h | SeasonalNaive24h | 3.6764 | 4.8528 | 0.2693 | 0.7845 | +0.0017 |
| 24h | RandomForest | 2.7318 | 3.6114 | 0.2001 | 0.8806 | -0.0285 |
| 24h | XGBoost | 2.5160 | 3.3216 | 0.1843 | 0.899 | +0.0425 |

## 2. Cumulative Incoming Requests (`target_cum_incoming_requests_{h}h`)

| Horizon | Model | MAE | RMSE | WAPE | R² | Mean Signed Error |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 1h | RatePersistence24h | 0.5468 | 0.9025 | 0.935 | 0.0305 | -0.1208 |
| 1h | SeasonalNaive24h | 0.6757 | 1.0967 | 1.1554 | -0.4319 | +0.0003 |
| 1h | RandomForest | 0.4998 | 0.8386 | 0.8547 | 0.1628 | -0.0812 |
| 1h | XGBoost | 0.5147 | 0.8487 | 0.8802 | 0.1425 | -0.0707 |
| 6h | RatePersistence24h | 1.7847 | 2.4891 | 0.5096 | 0.4735 | -0.0132 |
| 6h | SeasonalNaive24h | 1.9102 | 2.6515 | 0.5454 | 0.4026 | +0.0011 |
| 6h | RandomForest | 1.4047 | 1.9372 | 0.4011 | 0.6811 | +0.0738 |
| 6h | XGBoost | 1.4051 | 1.9349 | 0.4012 | 0.6818 | +0.0510 |
| 12h | RatePersistence24h | 2.6674 | 3.6661 | 0.3813 | 0.6266 | +0.0098 |
| 12h | SeasonalNaive24h | 2.6902 | 3.6466 | 0.3845 | 0.6305 | +0.0090 |
| 12h | RandomForest | 1.9823 | 2.6844 | 0.2833 | 0.7998 | +0.1988 |
| 12h | XGBoost | 1.9414 | 2.6327 | 0.2775 | 0.8074 | +0.0949 |
| 24h | RatePersistence24h | 3.9222 | 5.2127 | 0.2801 | 0.7692 | +0.0124 |
| 24h | SeasonalNaive24h | 3.9222 | 5.2127 | 0.2801 | 0.7692 | +0.0124 |
| 24h | RandomForest | 2.9777 | 3.8998 | 0.2126 | 0.8708 | +0.0416 |
| 24h | XGBoost | 2.7629 | 3.6842 | 0.1973 | 0.8847 | +0.2129 |
