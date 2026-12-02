"""Leakage-safe feature engineering for the Indore soybean plant price series.

Every feature for row t uses only information available at the close of day t
(lags/rolling windows are computed on the series up to and including t).
Targets are log returns from t to t+h (h in business days).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.core.paths import PROCESSED

# Calendar-day horizons the product exposes  ->  business-day steps used by the models
HORIZONS = {"1d": 1, "7d": 5, "15d": 11, "30d": 22}

# Soybean (yellow) Minimum Support Price, INR/qtl, by kharif marketing season (Oct–Sep).
# 2020-21..2024-25 are confirmed in the uploaded Agriwatch reports; 2025-26 from the
# Government of India CCEA kharif MSP announcement (May 2025). 2026-27 is NOT in the
# dataset — the latest known value is carried forward and flagged.
MSP = {2020: 3880, 2021: 3950, 2022: 4300, 2023: 4600, 2024: 4892, 2025: 5328}
MSP_SOURCE_NOTE = "MSP 2020-24 from uploaded reports; 2025-26 from GoI CCEA; 2026-27 carried forward (not verified)."

LAGS = [1, 2, 3, 5, 10, 21, 42, 63]
WINDOWS = [5, 10, 21, 42, 63]


def marketing_year(d: pd.Timestamp) -> int:
    return d.year if d.month >= 10 else d.year - 1


def msp_for(d: pd.Timestamp) -> float:
    my = marketing_year(d)
    if my in MSP:
        return MSP[my]
    return MSP[max(k for k in MSP if k <= my)] if my > max(MSP) else MSP[min(MSP)]


def load_series(with_bridge: bool = False) -> pd.DataFrame:
    df = pd.read_csv(PROCESSED / "indore_plant_daily.csv", parse_dates=["date"]).set_index("date")
    try:
        arr = pd.read_csv(PROCESSED / "mp_arrivals_daily.csv", parse_dates=["date"]).set_index("date")["arrivals_bags"]
        df["arrivals"] = arr.reindex(df.index)
    except FileNotFoundError:
        df["arrivals"] = np.nan
    if with_bridge:
        df = bridge_to_latest_exact(df)
    return df


def bridge_to_latest_exact(df: pd.DataFrame) -> pd.DataFrame:
    """Append exact annexure Indore-Plant prices that are newer than the chart series.

    Gaps between the last chart day and the newer exact quote are linearly interpolated and
    flagged source='bridged_interpolation' so the UI/LLM can disclose it.
    """
    ex = pd.read_csv(PROCESSED / "spot_prices_exact.csv", parse_dates=["date"])
    ind = ex[(ex.centre == "Indore") & (ex.market_type == "Plant")].set_index("date")["price_inr_qtl"]
    newer = ind[ind.index > df.index.max()]
    if newer.empty:
        return df
    # report dates can fall on a weekend (e.g. 31-Oct-2026 is a Saturday): keep them as observations
    idx = pd.bdate_range(df.index.min(), newer.index.max()).union(df.index).union(newer.index)
    out = df.reindex(idx)
    out.loc[newer.index, "price"] = newer.values
    out.loc[newer.index, "source"] = "annexure_exact"
    gap = out["price"].isna()
    out["price"] = out["price"].interpolate()
    out.loc[gap, "source"] = "bridged_interpolation"
    out["imputed"] = out["imputed"].fillna(True).astype(bool)
    out["arrivals"] = out["arrivals"].astype(float)
    out.index.name = "date"
    return out


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    p = df["price"].astype(float)
    lp = np.log(p)
    X = pd.DataFrame(index=df.index)
    for l in LAGS:
        X[f"ret_{l}"] = lp - lp.shift(l)               # log return over last l days
    for w in WINDOWS:
        X[f"ma_ratio_{w}"] = lp - np.log(p.rolling(w).mean())
        X[f"vol_{w}"] = lp.diff().rolling(w).std()
        X[f"min_ratio_{w}"] = lp - np.log(p.rolling(w).min())
        X[f"max_ratio_{w}"] = lp - np.log(p.rolling(w).max())
        X[f"med_ratio_{w}"] = lp - np.log(p.rolling(w).median())
    X["ma_cross_5_21"] = np.log(p.rolling(5).mean()) - np.log(p.rolling(21).mean())
    X["ma_cross_21_63"] = np.log(p.rolling(21).mean()) - np.log(p.rolling(63).mean())
    X["yoy_ret"] = lp - lp.shift(252)
    idx = df.index
    X["month"] = idx.month
    X["quarter"] = idx.quarter
    X["dow"] = idx.dayofweek
    X["doy_sin"] = np.sin(2 * np.pi * idx.dayofyear / 365.25)
    X["doy_cos"] = np.cos(2 * np.pi * idx.dayofyear / 365.25)
    X["harvest_season"] = idx.month.isin([10, 11, 12]).astype(int)   # kharif arrivals peak
    X["lean_season"] = idx.month.isin([6, 7, 8, 9]).astype(int)      # pre-harvest tight stocks
    msp = pd.Series([msp_for(d) for d in idx], index=idx)
    X["price_to_msp"] = lp - np.log(msp)
    if "arrivals" in df and df["arrivals"].notna().mean() > 0.5:
        a = df["arrivals"].astype(float).ffill()
        X["arr_log"] = np.log1p(a)
        X["arr_ma21"] = np.log1p(a.rolling(21).mean())
        X["arr_chg21"] = np.log1p(a.rolling(5).mean()) - np.log1p(a.rolling(21).mean())
    return X


def make_targets(df: pd.DataFrame) -> pd.DataFrame:
    lp = np.log(df["price"].astype(float))
    return pd.DataFrame({k: lp.shift(-h) - lp for k, h in HORIZONS.items()}, index=df.index)


FEATURE_DOC = {
    "ret_l": "log return over the last l business days (momentum)",
    "ma_ratio_w": "log distance of price from its w-day moving average",
    "vol_w": "rolling std of daily log returns (volatility)",
    "min/max/med_ratio_w": "position of price relative to rolling min/max/median",
    "ma_cross": "short vs long moving-average spread",
    "yoy_ret": "log change vs ~1 year ago",
    "doy_sin/cos, month, quarter": "seasonality",
    "harvest_season / lean_season": "Indian kharif calendar flags (Oct–Dec arrivals; Jun–Sep lean)",
    "price_to_msp": "log ratio of price to the season's MSP (support-level proximity)",
    "arr_*": "digitised MP arrivals level/trend (approximate)",
}
