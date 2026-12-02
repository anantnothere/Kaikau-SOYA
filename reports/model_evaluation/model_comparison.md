# Kaikau SOYA — Price model evaluation

Model version **v20261202_1226**. Target: Indore plant soybean price (₹/qtl), log-return per horizon. Expanding-window walk-forward validation from 2023-01-02 (no look-ahead; features use only data up to the origin).

## Selected model per horizon

| Horizon | Model | Walk-forward MAE (₹/qtl) | Naive MAE | Skill vs naive |
|---|---|---|---|---|
| 1d | ARIMA(0, 1, 1) | 17.4 | 19.9 | 12.5% |
| 7d | ARIMA(0, 1, 1) | 89.4 | 90.4 | 1.0% |
| 15d | ARIMA(0, 1, 1) | 151.0 | 152.7 | 1.1% |
| 30d | Naive | 229.2 | 229.2 | 0.0% |

Selection rule: lowest MAE, but a non-naive model must beat the naive (random-walk) forecast by ≥1% — otherwise Naive is used. XGBoost and all other ML models were benchmarked and did **not** beat the naive forecast beyond 1 day.

## 15d — all models (out-of-sample)

| model | MAE | RMSE | MAPE | sMAPE | R2 | DirAcc | n | Cov80 | Cov95 | Width80 | MAE_vs_naive |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ARIMA(0, 1, 1) | 151.00 | 225.11 | 2.84 | 2.85 | 0.91 | 58.29 | 194 | 69.07 | 87.11 | 387.69 | 0.99 |
| Naive | 152.68 | 227.06 | 2.87 | 2.89 | 0.91 | 0.00 | 194 | 70.62 | 86.60 | 396.13 | 1.00 |
| Drift | 155.46 | 233.78 | 2.91 | 2.91 | 0.90 | 57.22 | 194 | 69.07 | 86.08 | 404.16 | 1.02 |
| CatBoost | 182.28 | 255.38 | 3.46 | 3.48 | 0.89 | 55.61 | 194 | 73.71 | 84.02 | 515.89 | 1.19 |
| RandomForest | 188.54 | 264.08 | 3.57 | 3.57 | 0.88 | 45.99 | 194 | 74.23 | 88.66 | 520.12 | 1.23 |
| Ensemble(XGB+LGBM+Cat) | 190.53 | 264.64 | 3.61 | 3.63 | 0.88 | 53.48 | 194 | 74.23 | 86.08 | 534.28 | 1.25 |
| GradientBoosting | 193.97 | 263.86 | 3.68 | 3.69 | 0.88 | 52.41 | 194 | 78.35 | 90.72 | 556.57 | 1.27 |
| SARIMAX(1,1,1)+Fourier | 194.36 | 259.99 | 3.71 | 3.71 | 0.88 | 44.92 | 194 | 77.32 | 93.30 | 560.30 | 1.27 |
| ExtraTrees | 195.23 | 274.23 | 3.67 | 3.71 | 0.87 | 54.55 | 194 | 77.84 | 90.21 | 629.06 | 1.28 |
| XGBoost | 195.69 | 267.01 | 3.72 | 3.74 | 0.87 | 52.41 | 194 | 76.80 | 88.14 | 552.09 | 1.28 |
| SeasonalNaive(252) | 196.49 | 273.78 | 3.77 | 3.79 | 0.87 | 56.68 | 194 | 76.80 | 92.78 | 586.48 | 1.29 |
| LightGBM | 199.35 | 281.04 | 3.77 | 3.79 | 0.86 | 50.80 | 194 | 77.84 | 87.63 | 549.64 | 1.31 |
| MovingAverage(21) | 205.96 | 317.47 | 3.85 | 3.89 | 0.82 | 46.52 | 194 | 70.10 | 84.54 | 483.83 | 1.35 |
| Ridge | 270.34 | 370.64 | 5.14 | 5.04 | 0.76 | 53.48 | 194 | 76.80 | 94.85 | 923.45 | 1.77 |

![actual vs predicted 15d](actual_vs_pred_15d.png)

## 1d — all models (out-of-sample)

| model | MAE | RMSE | MAPE | sMAPE | R2 | DirAcc | n | Cov80 | Cov95 | Width80 | MAE_vs_naive |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ARIMA(0, 1, 1) | 17.45 | 26.72 | 0.32 | 0.32 | 1.00 | 75.97 | 196 | 77.55 | 91.33 | 57.85 | 0.87 |
| SARIMAX(1,1,1)+Fourier | 17.96 | 27.31 | 0.33 | 0.33 | 1.00 | 75.97 | 196 | 79.08 | 90.82 | 59.11 | 0.90 |
| ExtraTrees | 18.12 | 27.63 | 0.34 | 0.34 | 1.00 | 70.78 | 196 | 77.55 | 91.84 | 59.90 | 0.91 |
| RandomForest | 18.92 | 28.40 | 0.36 | 0.36 | 1.00 | 72.73 | 196 | 76.02 | 91.33 | 60.21 | 0.95 |
| CatBoost | 19.31 | 29.06 | 0.36 | 0.36 | 1.00 | 72.08 | 196 | 76.53 | 90.31 | 62.87 | 0.97 |
| Ensemble(XGB+LGBM+Cat) | 19.37 | 29.53 | 0.36 | 0.36 | 1.00 | 70.78 | 196 | 77.04 | 91.33 | 61.46 | 0.97 |
| Drift | 19.88 | 30.62 | 0.37 | 0.37 | 1.00 | 57.79 | 196 | 76.53 | 91.33 | 65.65 | 1.00 |
| Naive | 19.95 | 30.21 | 0.37 | 0.37 | 1.00 | 0.00 | 196 | 78.06 | 90.82 | 64.93 | 1.00 |
| XGBoost | 20.33 | 32.69 | 0.38 | 0.38 | 1.00 | 71.43 | 196 | 76.53 | 91.84 | 63.13 | 1.02 |
| LightGBM | 20.65 | 30.25 | 0.38 | 0.38 | 1.00 | 67.53 | 196 | 80.10 | 90.82 | 67.20 | 1.04 |
| Ridge | 20.84 | 29.97 | 0.39 | 0.39 | 1.00 | 65.58 | 196 | 75.51 | 90.82 | 65.67 | 1.04 |
| GradientBoosting | 21.26 | 33.26 | 0.40 | 0.40 | 1.00 | 70.13 | 196 | 74.49 | 89.80 | 67.45 | 1.07 |
| SeasonalNaive(252) | 29.48 | 41.67 | 0.57 | 0.57 | 1.00 | 50.00 | 196 | 85.71 | 96.94 | 109.78 | 1.48 |
| MovingAverage(21) | 133.98 | 201.37 | 2.51 | 2.52 | 0.93 | 37.66 | 196 | 66.84 | 84.18 | 293.62 | 6.72 |

![actual vs predicted 1d](actual_vs_pred_1d.png)

## 30d — all models (out-of-sample)

| model | MAE | RMSE | MAPE | sMAPE | R2 | DirAcc | n | Cov80 | Cov95 | Width80 | MAE_vs_naive |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Naive | 229.23 | 345.79 | 4.29 | 4.33 | 0.79 | 0.00 | 192 | 69.79 | 84.38 | 593.40 | 1.00 |
| ARIMA(0, 1, 1) | 230.41 | 343.64 | 4.31 | 4.34 | 0.79 | 50.53 | 192 | 71.35 | 83.85 | 593.20 | 1.01 |
| Drift | 230.98 | 364.87 | 4.29 | 4.30 | 0.77 | 61.05 | 192 | 66.15 | 82.81 | 600.98 | 1.01 |
| MovingAverage(21) | 262.93 | 398.81 | 4.93 | 4.97 | 0.72 | 50.53 | 192 | 68.75 | 79.17 | 634.10 | 1.15 |
| ExtraTrees | 282.87 | 411.17 | 5.26 | 5.35 | 0.70 | 60.53 | 192 | 79.69 | 89.06 | 918.98 | 1.23 |
| RandomForest | 285.34 | 430.26 | 5.33 | 5.34 | 0.67 | 57.89 | 192 | 73.44 | 84.90 | 863.23 | 1.24 |
| CatBoost | 287.89 | 404.26 | 5.43 | 5.48 | 0.71 | 54.21 | 192 | 75.52 | 85.42 | 850.21 | 1.26 |
| Ensemble(XGB+LGBM+Cat) | 305.03 | 430.38 | 5.75 | 5.77 | 0.67 | 53.16 | 192 | 75.00 | 85.94 | 929.03 | 1.33 |
| SeasonalNaive(252) | 305.71 | 427.06 | 5.81 | 5.86 | 0.68 | 57.89 | 192 | 79.69 | 92.19 | 990.92 | 1.33 |
| GradientBoosting | 314.91 | 440.82 | 5.97 | 5.96 | 0.66 | 52.63 | 192 | 74.48 | 88.02 | 995.42 | 1.37 |
| XGBoost | 317.55 | 448.52 | 6.02 | 6.02 | 0.65 | 53.68 | 192 | 72.92 | 88.02 | 993.07 | 1.39 |
| LightGBM | 322.16 | 451.96 | 6.02 | 6.04 | 0.64 | 52.11 | 192 | 76.04 | 88.02 | 968.59 | 1.41 |
| SARIMAX(1,1,1)+Fourier | 338.36 | 432.65 | 6.51 | 6.51 | 0.67 | 39.47 | 192 | 77.08 | 92.71 | 1034.70 | 1.48 |
| Ridge | 481.35 | 682.62 | 9.20 | 8.85 | 0.18 | 54.21 | 192 | 79.69 | 94.79 | 1780.31 | 2.10 |

![actual vs predicted 30d](actual_vs_pred_30d.png)

## 7d — all models (out-of-sample)

| model | MAE | RMSE | MAPE | sMAPE | R2 | DirAcc | n | Cov80 | Cov95 | Width80 | MAE_vs_naive |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ARIMA(0, 1, 1) | 89.44 | 125.43 | 1.71 | 1.71 | 0.97 | 54.55 | 195 | 75.38 | 88.72 | 253.05 | 0.99 |
| Naive | 90.36 | 129.22 | 1.72 | 1.72 | 0.97 | 0.00 | 195 | 74.87 | 89.23 | 247.34 | 1.00 |
| Drift | 90.61 | 130.96 | 1.72 | 1.72 | 0.97 | 57.22 | 195 | 71.28 | 88.21 | 257.60 | 1.00 |
| CatBoost | 100.25 | 142.50 | 1.92 | 1.92 | 0.96 | 58.29 | 195 | 76.92 | 89.74 | 306.38 | 1.11 |
| SARIMAX(1,1,1)+Fourier | 100.84 | 137.71 | 1.93 | 1.93 | 0.97 | 54.01 | 195 | 77.95 | 93.85 | 307.61 | 1.12 |
| RandomForest | 102.32 | 144.91 | 1.96 | 1.96 | 0.96 | 54.01 | 195 | 75.90 | 91.28 | 297.24 | 1.13 |
| Ensemble(XGB+LGBM+Cat) | 103.44 | 147.07 | 1.98 | 1.99 | 0.96 | 55.61 | 195 | 75.38 | 89.23 | 304.67 | 1.14 |
| ExtraTrees | 104.47 | 146.52 | 1.99 | 2.00 | 0.96 | 50.80 | 195 | 76.41 | 92.82 | 330.24 | 1.16 |
| GradientBoosting | 106.68 | 149.72 | 2.04 | 2.03 | 0.96 | 54.55 | 195 | 75.38 | 91.79 | 319.57 | 1.18 |
| LightGBM | 106.96 | 152.43 | 2.05 | 2.05 | 0.96 | 56.15 | 195 | 75.90 | 90.26 | 301.95 | 1.18 |
| XGBoost | 107.32 | 151.66 | 2.06 | 2.06 | 0.96 | 54.01 | 195 | 77.44 | 91.79 | 327.50 | 1.19 |
| SeasonalNaive(252) | 128.12 | 170.93 | 2.49 | 2.49 | 0.95 | 48.13 | 195 | 78.97 | 94.87 | 409.13 | 1.42 |
| Ridge | 134.62 | 179.27 | 2.59 | 2.58 | 0.94 | 49.20 | 195 | 83.08 | 94.87 | 442.04 | 1.49 |
| MovingAverage(21) | 168.06 | 256.24 | 3.15 | 3.17 | 0.88 | 46.52 | 195 | 69.74 | 83.08 | 373.42 | 1.86 |

![actual vs predicted 7d](actual_vs_pred_7d.png)

## Error by year (selected models)

| horizon | year | MAE | n |
|---|---|---|---|
| 1d | 2023 | 17.30 | 52 |
| 1d | 2024 | 10.30 | 53 |
| 1d | 2025 | 9.70 | 52 |
| 1d | 2026 | 37.70 | 39 |
| 7d | 2023 | 78.70 | 51 |
| 7d | 2024 | 60.60 | 53 |
| 7d | 2025 | 64.00 | 52 |
| 7d | 2026 | 176.50 | 39 |
| 15d | 2023 | 117.90 | 50 |
| 15d | 2024 | 93.40 | 53 |
| 15d | 2025 | 105.60 | 52 |
| 15d | 2026 | 332.20 | 39 |
| 30d | 2023 | 163.10 | 48 |
| 30d | 2024 | 144.80 | 52 |
| 30d | 2025 | 151.80 | 53 |
| 30d | 2026 | 528.40 | 39 |

## Where the models perform poorly

- Largest errors occur in trending/shock regimes: 30d in 2026 (MAE ₹528); 15d in 2026 (MAE ₹332); 7d in 2026 (MAE ₹176).
- Detected structural breaks (PELT): 2021-09, 2022-07, 2023-12, 2026-01, 2026-04 — forecasts lag these turning points because no model sees policy/international news.
- Prediction intervals under-cover at 15–30 days (nominal 80% → ~70% realised), so treat long-horizon bands as optimistic.
- The data are digitised from report charts (±₹25–40) — differences below that level are noise.

## Feature importance (SHAP, diagnostic LightGBM)

![shap 1d](shap_1d.png)

![shap 7d](shap_7d.png)

![shap 15d](shap_15d.png)

![shap 30d](shap_30d.png)

SHAP values explain the feature-based model's behaviour, not causal market drivers.

## Not included

- Prophet: not installed in this environment; ARIMA/SARIMAX cover the classical baselines.
- LSTM/Temporal Fusion Transformer: ~1,360 daily observations are too few to justify deep sequence models; tree ensembles already overfit relative to naive.
- Mandi-level models: only Indore has a dense series; other centres have 17 snapshot dates.