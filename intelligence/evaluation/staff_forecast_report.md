# Staff Workload & Availability Forecasting — Test Set Evaluation Report

- **Model Version:** `staff_xgb_v1.0.0` (`pooled`)
- **Test Observations:** `2430` (8-hour shifts across 5 departments x 3 roles)
- **Test Date Range (UTC):** `2026-10-14 07:00:00+00:00` to `2026-12-06 23:00:00+00:00`

> **Synthetic Evaluation Notice:** All metrics are measured strictly on held-out synthetic test observations (`seed=42`). Forecasts estimate observed staffing/workload rather than clinical staffing ratios.

## 1. Mean Staff Workload Score (`0-100`)

| Horizon | Model | MAE | RMSE | WAPE | R² | Mean Signed Error |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 8h | PrevShiftPersistence | 17.8820 | 29.8319 | 0.3006 | -0.6485 | +0.0322 |
| 8h | SeasonalNaive24h | 20.3667 | 30.7085 | 0.3424 | -0.7468 | +0.0240 |
| 8h | HistoricalShiftAverage | 15.6204 | 21.2917 | 0.2626 | 0.1603 | +0.0012 |
| 8h | RandomForest | 7.9949 | 13.9972 | 0.1344 | 0.6371 | -0.6460 |
| 8h | XGBoost | 7.8348 | 13.8582 | 0.1317 | 0.6443 | -0.2095 |
| 16h | PrevShiftPersistence | 19.2722 | 30.7254 | 0.3241 | -0.7536 | +0.0582 |
| 16h | SeasonalNaive24h | 21.4576 | 31.6699 | 0.3609 | -0.8631 | +0.0500 |
| 16h | HistoricalShiftAverage | 15.8133 | 21.4285 | 0.2659 | 0.147 | +0.0271 |
| 16h | RandomForest | 8.7770 | 14.7669 | 0.1476 | 0.5949 | -0.4565 |
| 16h | XGBoost | 8.7248 | 14.6029 | 0.1467 | 0.6039 | -0.2316 |
| 24h | PrevShiftPersistence | 13.3469 | 20.8960 | 0.2246 | 0.1888 | +0.1028 |
| 24h | SeasonalNaive24h | 15.1243 | 22.5090 | 0.2545 | 0.0588 | +0.0946 |
| 24h | HistoricalShiftAverage | 15.9804 | 21.5494 | 0.269 | 0.1373 | +0.0717 |
| 24h | RandomForest | 9.6299 | 15.3286 | 0.1621 | 0.5635 | -0.4893 |
| 24h | XGBoost | 9.6362 | 15.3029 | 0.1622 | 0.565 | -0.1119 |

## 2. Available Staff Count (`staff_count`)

| Horizon | Model | MAE | RMSE | WAPE | R² | Mean Signed Error |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 8h | PrevShiftPersistence | 0.3642 | 0.6488 | 0.228 | 0.6175 | -0.1872 |
| 8h | SeasonalNaive24h | 0.3646 | 0.6485 | 0.2283 | 0.6179 | -0.1885 |
| 8h | HistoricalShiftAverage | 0.2469 | 0.5108 | 0.1546 | 0.763 | -0.0296 |
| 8h | RandomForest | 0.1432 | 0.4016 | 0.0897 | 0.8534 | +0.1243 |
| 8h | XGBoost | 0.1407 | 0.3986 | 0.0881 | 0.8557 | +0.1300 |
| 16h | PrevShiftPersistence | 0.3621 | 0.6363 | 0.2267 | 0.6323 | -0.1901 |
| 16h | SeasonalNaive24h | 0.3675 | 0.6501 | 0.23 | 0.6163 | -0.1914 |
| 16h | HistoricalShiftAverage | 0.2494 | 0.5132 | 0.1561 | 0.7609 | -0.0305 |
| 16h | RandomForest | 0.1453 | 0.4022 | 0.0909 | 0.8532 | +0.1132 |
| 16h | XGBoost | 0.1407 | 0.3965 | 0.0881 | 0.8573 | +0.1243 |
| 24h | PrevShiftPersistence | 0.2313 | 0.5124 | 0.1447 | 0.7621 | +0.0000 |
| 24h | SeasonalNaive24h | 0.2300 | 0.5104 | 0.144 | 0.764 | -0.0021 |
| 24h | HistoricalShiftAverage | 0.2490 | 0.5128 | 0.1558 | 0.7618 | -0.0309 |
| 24h | RandomForest | 0.1387 | 0.3939 | 0.0868 | 0.8594 | +0.1272 |
| 24h | XGBoost | 0.1350 | 0.3892 | 0.0845 | 0.8628 | +0.1309 |

## 3. Absent Staff Count (`staff_count`)

| Horizon | Model | MAE | RMSE | WAPE | R² | Mean Signed Error |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 8h | PrevShiftPersistence | 0.2276 | 0.5088 | 1.6707 | -0.9066 | -0.0062 |
| 8h | SeasonalNaive24h | 0.2226 | 0.5055 | 1.6344 | -0.8823 | -0.0045 |
| 8h | HistoricalShiftAverage | 0.1366 | 0.3934 | 1.003 | -0.1397 | -0.1333 |
| 8h | RandomForest | 0.1399 | 0.3954 | 1.0272 | -0.1518 | -0.1292 |
| 8h | XGBoost | 0.1362 | 0.3928 | 1.0 | -0.1367 | -0.1362 |
| 16h | PrevShiftPersistence | 0.2239 | 0.4944 | 1.6485 | -0.8045 | -0.0058 |
| 16h | SeasonalNaive24h | 0.2305 | 0.5092 | 1.697 | -0.9138 | -0.0041 |
| 16h | HistoricalShiftAverage | 0.1370 | 0.3939 | 1.0091 | -0.1453 | -0.1329 |
| 16h | RandomForest | 0.1370 | 0.3918 | 1.0091 | -0.1331 | -0.1296 |
| 16h | XGBoost | 0.1358 | 0.3923 | 1.0 | -0.1361 | -0.1358 |
| 24h | PrevShiftPersistence | 0.2313 | 0.5124 | 1.7082 | -0.9424 | +0.0000 |
| 24h | SeasonalNaive24h | 0.2300 | 0.5104 | 1.6991 | -0.9272 | +0.0021 |
| 24h | HistoricalShiftAverage | 0.1358 | 0.3923 | 1.003 | -0.1387 | -0.1325 |
| 24h | RandomForest | 0.1366 | 0.3934 | 1.0091 | -0.1447 | -0.1309 |
| 24h | XGBoost | 0.1354 | 0.3918 | 1.0 | -0.1356 | -0.1354 |

## 4. Staff-Patient Assignment Slots (`staff_patient_assignment_slots`)

| Horizon | Model | MAE | RMSE | WAPE | R² | Mean Signed Error |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 8h | PrevShiftPersistence | 2.7070 | 4.4057 | 0.3532 | 0.6967 | +0.0000 |
| 8h | SeasonalNaive24h | 3.1111 | 4.6446 | 0.4059 | 0.6629 | -0.0173 |
| 8h | HistoricalShiftAverage | 2.2794 | 3.3280 | 0.2974 | 0.827 | -0.0333 |
| 8h | RandomForest | 1.1757 | 2.2162 | 0.1534 | 0.9233 | -0.0226 |
| 8h | XGBoost | 1.1872 | 2.2576 | 0.1549 | 0.9204 | -0.0243 |
| 16h | PrevShiftPersistence | 2.9428 | 4.4244 | 0.3844 | 0.6928 | +0.0086 |
| 16h | SeasonalNaive24h | 3.2300 | 4.7520 | 0.4219 | 0.6456 | -0.0086 |
| 16h | HistoricalShiftAverage | 2.3012 | 3.3608 | 0.3006 | 0.8228 | -0.0247 |
| 16h | RandomForest | 1.2971 | 2.3268 | 0.1694 | 0.915 | -0.0230 |
| 16h | XGBoost | 1.2819 | 2.3049 | 0.1674 | 0.9166 | -0.0317 |
| 24h | PrevShiftPersistence | 1.7955 | 3.2448 | 0.2346 | 0.8351 | +0.0111 |
| 24h | SeasonalNaive24h | 2.1066 | 3.6513 | 0.2752 | 0.7912 | -0.0062 |
| 24h | HistoricalShiftAverage | 2.3284 | 3.3953 | 0.3042 | 0.8195 | -0.0222 |
| 24h | RandomForest | 1.3658 | 2.4407 | 0.1785 | 0.9067 | -0.0169 |
| 24h | XGBoost | 1.3914 | 2.4496 | 0.1818 | 0.906 | -0.0407 |
