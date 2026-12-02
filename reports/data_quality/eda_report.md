# Exploratory data analysis — Indore soybean plant price

Period 2021-05-31 → 2026-09-30 · 1393 business days · unit INR/quintal

![series](price_series.png)

## Descriptive statistics

| stat | value |
|---|---|
| count | 1,393.0 |
| mean | 5,531.6 |
| std | 1,176.0 |
| min | 4,106.4 |
| 25% | 4,625.7 |
| 50% | 5,170.7 |
| 75% | 6,095.4 |
| max | 10,216.3 |

## By calendar year

| year | mean | min | max | std |
|---|---|---|---|---|
| 2021 | 7,237 | 5,255 | 10,216 | 1,429 |
| 2022 | 6,330 | 4,860 | 7,943 | 909 |
| 2023 | 5,205 | 4,543 | 5,790 | 279 |
| 2024 | 4,615 | 4,246 | 4,911 | 156 |
| 2025 | 4,456 | 4,106 | 4,909 | 175 |
| 2026 | 6,219 | 4,923 | 7,529 | 730 |

## Seasonality

![seasonality](seasonality.png)

| month | mean dev % | std | n | avg MoM % |
|---|---|---|---|---|
| 1 | -0.53 | 4.72 | 5 | 2.85 |
| 2 | -0.14 | 5.87 | 5 | 0.43 |
| 3 | 1.58 | 9.86 | 5 | 1.59 |
| 4 | 5.34 | 7.92 | 5 | 3.87 |
| 5 | 3.9 | 11.45 | 6 | 1.71 |
| 6 | 1.3 | 10.01 | 6 | -2.36 |
| 7 | 2.01 | 11.15 | 6 | 0.86 |
| 8 | 2.36 | 11.24 | 6 | 0.57 |
| 9 | -4.11 | 8.83 | 6 | -5.9 |
| 10 | -7.5 | 11.95 | 5 | -7.95 |
| 11 | -2.56 | 11.45 | 5 | 5.58 |
| 12 | -2.75 | 9.99 | 5 | 0.01 |

Only ~5 marketing years are available, so seasonal estimates carry wide uncertainty (see std).

![stl](stl_monthly.png)

## Stationarity & autocorrelation

```
{
 "adf_log_price_p": 0.1873,
 "adf_logret_p": 0.0,
 "kpss_log_price_p": 0.01,
 "kpss_logret_p": 0.1,
 "interpretation": "Log price is non-stationary (unit root not rejected / KPSS rejects); daily log returns are stationary \u2192 model returns, not levels."
}
```

ACF(1..10) of daily log returns: [np.float64(0.329), np.float64(0.066), np.float64(0.003), np.float64(0.043), np.float64(0.149), np.float64(0.079), np.float64(0.071), np.float64(0.083), np.float64(0.05), np.float64(0.07)]

![acf](acf_pacf.png)

Positive lag-1 autocorrelation partly reflects chart digitisation smoothing (line thickness / pixel averaging).

## Volatility

Annualised volatility (full sample): 20.0% · latest 63-day: 17.8%

| year | ann. vol % |
|---|---|
| 2021 | 45.4 |
| 2022 | 19.9 |
| 2023 | 9.7 |
| 2024 | 8.9 |
| 2025 | 8.8 |
| 2026 | 19.1 |

![vol](volatility.png)

## Structural breaks (PELT on weekly log price)

2021-09-12, 2022-07-24, 2023-12-31, 2026-01-04, 2026-04-19

## Outlier days (|z|>4 daily return)

[('2021-07-19', 5.12), ('2021-07-26', 10.12), ('2021-08-09', -9.52), ('2021-09-06', -7.27), ('2021-09-20', -22.19), ('2021-11-22', 6.0), ('2022-09-26', -5.99), ('2026-05-11', 6.63)]

## Mandi spreads vs Indore Plant (exact annexure snapshots)

| centre | mean spread ₹ | std | n |
|---|---|---|---|
| Nagpur Plant | 71 | 402 | 17 |
| Indore Plant | 0 | 0 | 17 |
| Latur Mandi | -34 | 255 | 16 |
| Kota Plant | -73 | 181 | 16 |
| Bhawani Mandi/Jhalawar Plant | -112 | 186 | 14 |
| Baran Plant | -127 | 208 | 15 |
| Akola Mandi | -140 | 165 | 17 |
| Indore Mandi | -145 | 107 | 16 |
| Bhawani Mandi/Jhalawar Mandi | -149 | 121 | 5 |
| Kota Mandi | -178 | 180 | 15 |
| Nagpur Mandi | -204 | 254 | 16 |
| Bundi Plant | -212 | 197 | 17 |
| Baran Mandi | -223 | 237 | 13 |
| Bundi Mandi | -314 | 181 | 14 |

Spreads are from 17 snapshot dates only — indicative, not statistically robust.