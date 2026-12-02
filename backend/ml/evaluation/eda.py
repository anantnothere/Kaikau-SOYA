"""Phase 2 EDA: descriptive stats, seasonality, stationarity, ACF/PACF, change points,
volatility and mandi spreads. Writes reports/data_quality/eda_report.md + PNG charts and
data/processed/eda_summary.json (consumed by the chatbot's market tools).

Run: python -m ml.evaluation.eda   (from backend/)
"""
from __future__ import annotations

import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import ruptures as rpt
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller, kpss, acf, pacf

from app.core.paths import PROCESSED, REPORTS
from ml.feature_engineering.features import load_series

warnings.filterwarnings("ignore")
VIOLET = "#9b5de5"; INK = "#26222e"; GREY = "#b9b3c4"


def run() -> dict:
    out = REPORTS / "data_quality"; out.mkdir(parents=True, exist_ok=True)
    df = load_series()
    p = df["price"]
    lr = np.log(p).diff().dropna()
    res: dict = {}

    res["descriptive"] = {k: round(float(v), 1) for k, v in p.describe().items()}
    res["period"] = [str(p.index.min().date()), str(p.index.max().date())]
    res["n_business_days"] = int(len(p))
    res["daily_logret_std_pct"] = round(float(lr.std() * 100), 3)
    res["annualised_vol_pct"] = round(float(lr.std() * np.sqrt(252) * 100), 1)

    # yearly
    yr = p.groupby(p.index.year).agg(["mean", "min", "max", "std"]).round(0)
    res["yearly"] = {int(k): v for k, v in yr.to_dict(orient="index").items()}
    # monthly seasonality: average % deviation of month mean from its marketing-year mean
    m = p.resample("ME").mean()
    my = m.index.map(lambda d: d.year if d.month >= 10 else d.year - 1)
    dev = (m / m.groupby(my).transform("mean") - 1) * 100
    seas = dev.groupby(dev.index.month).agg(["mean", "std", "count"]).round(2)
    res["monthly_seasonality_pct"] = {int(k): v for k, v in seas.to_dict(orient="index").items()}
    mom = (m.pct_change() * 100).groupby(m.index.month).mean().round(2)
    res["avg_mom_change_pct"] = {int(k): float(v) for k, v in mom.items()}
    dow = lr.groupby(lr.index.dayofweek).mean().mul(100).round(4)
    res["weekday_mean_logret_pct"] = {int(k): float(v) for k, v in dow.items()}

    # stationarity
    adf_l = adfuller(np.log(p), autolag="AIC"); adf_r = adfuller(lr, autolag="AIC")
    kp_l = kpss(np.log(p), nlags="auto"); kp_r = kpss(lr, nlags="auto")
    res["stationarity"] = {
        "adf_log_price_p": round(adf_l[1], 4), "adf_logret_p": round(adf_r[1], 6),
        "kpss_log_price_p": round(kp_l[1], 4), "kpss_logret_p": round(kp_r[1], 4),
        "interpretation": "Log price is non-stationary (unit root not rejected / KPSS rejects); daily log returns are stationary → model returns, not levels."}
    res["acf_logret"] = [round(x, 3) for x in acf(lr, nlags=10)[1:]]
    res["pacf_logret"] = [round(x, 3) for x in pacf(lr, nlags=10)[1:]]

    # outliers: |z| > 4 daily return
    z = (lr - lr.mean()) / lr.std()
    res["outlier_days"] = [(str(d.date()), round(float(v) * 100, 2)) for d, v in lr[z.abs() > 4].items()]

    # change points on log price (PELT, weekly sampled to keep it robust)
    w = np.log(p.resample("W").last().dropna())
    algo = rpt.Pelt(model="l2", min_size=8).fit(w.values.reshape(-1, 1))
    bk = algo.predict(pen=0.25)
    res["change_points"] = [str(w.index[i - 1].date()) for i in bk[:-1]]

    # volatility regimes
    rv = lr.rolling(63).std() * np.sqrt(252) * 100
    res["rolling_vol_latest_pct"] = round(float(rv.dropna().iloc[-1]), 1)
    res["vol_by_year_pct"] = {int(k): round(float(v), 1) for k, v in (lr.groupby(lr.index.year).std() * np.sqrt(252) * 100).items()}

    # STL on monthly
    stl = STL(m.dropna(), period=12, robust=True).fit()

    # mandi spreads (exact snapshots)
    ex = pd.read_csv(PROCESSED / "spot_prices_exact.csv", parse_dates=["date"])
    ex["label"] = ex["centre"] + " " + ex["market_type"]
    pv = ex.pivot_table(index="date", columns="label", values="price_inr_qtl")
    if "Indore Plant" in pv:
        spread = pv.sub(pv["Indore Plant"], axis=0)
        sp = spread.agg(["mean", "std", "count"]).T.round(0).sort_values("mean", ascending=False)
        res["mandi_spread_vs_indore_plant"] = {k: v for k, v in sp.to_dict(orient="index").items()}
        corr = pv.dropna(axis=1, thresh=8).corr().round(3)
        res["mandi_corr_with_indore_plant"] = corr.get("Indore Plant", pd.Series(dtype=float)).dropna().to_dict()
    res["latest_snapshot"] = {
        "date": str(pv.index.max().date()),
        "prices": {k: float(v) for k, v in pv.loc[pv.index.max()].dropna().items()}}

    # -------- charts
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(p.index, p, color=VIOLET, lw=1.2)
    for cp in res["change_points"]:
        ax.axvline(pd.Timestamp(cp), color=GREY, lw=0.8, ls="--")
    ax.set_title("Indore soybean plant price (INR/qtl) with detected change points", color=INK)
    ax.spines[["top", "right"]].set_visible(False); fig.tight_layout(); fig.savefig(out / "price_series.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.5))
    s = seas["mean"]; ax.bar(s.index, s.values, color=[VIOLET if v >= 0 else GREY for v in s.values])
    ax.set_xticks(range(1, 13)); ax.set_title("Average month deviation from marketing-year mean (%)", color=INK)
    ax.spines[["top", "right"]].set_visible(False); fig.tight_layout(); fig.savefig(out / "seasonality.png", dpi=130); plt.close(fig)

    fig = stl.plot(); fig.set_size_inches(9, 6); fig.tight_layout(); fig.savefig(out / "stl_monthly.png", dpi=110); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3))
    ax[0].bar(range(1, 11), res["acf_logret"], color=VIOLET); ax[0].set_title("ACF daily log return")
    ax[1].bar(range(1, 11), res["pacf_logret"], color=VIOLET); ax[1].set_title("PACF daily log return")
    fig.tight_layout(); fig.savefig(out / "acf_pacf.png", dpi=120); plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 3))
    ax.plot(rv.index, rv, color=VIOLET); ax.set_title("63-day rolling annualised volatility (%)")
    ax.spines[["top", "right"]].set_visible(False); fig.tight_layout(); fig.savefig(out / "volatility.png", dpi=120); plt.close(fig)

    (PROCESSED / "eda_summary.json").write_text(json.dumps(res, indent=2, default=str))

    md = ["# Exploratory data analysis — Indore soybean plant price", "",
          f"Period {res['period'][0]} → {res['period'][1]} · {res['n_business_days']} business days · unit INR/quintal", "",
          "![series](price_series.png)", "",
          "## Descriptive statistics", "", "| stat | value |", "|---|---|"]
    md += [f"| {k} | {v:,.1f} |" for k, v in res["descriptive"].items()]
    md += ["", "## By calendar year", "", "| year | mean | min | max | std |", "|---|---|---|---|---|"]
    md += [f"| {y} | {v['mean']:,.0f} | {v['min']:,.0f} | {v['max']:,.0f} | {v['std']:,.0f} |" for y, v in res["yearly"].items()]
    md += ["", "## Seasonality", "", "![seasonality](seasonality.png)", "",
           "| month | mean dev % | std | n | avg MoM % |", "|---|---|---|---|---|"]
    md += [f"| {mo} | {v['mean']} | {v['std']} | {int(v['count'])} | {res['avg_mom_change_pct'].get(mo)} |" for mo, v in res["monthly_seasonality_pct"].items()]
    md += ["", "Only ~5 marketing years are available, so seasonal estimates carry wide uncertainty (see std).", "",
           "![stl](stl_monthly.png)", "",
           "## Stationarity & autocorrelation", "", "```", json.dumps(res["stationarity"], indent=1), "```", "",
           f"ACF(1..10) of daily log returns: {res['acf_logret']}", "", "![acf](acf_pacf.png)", "",
           "Positive lag-1 autocorrelation partly reflects chart digitisation smoothing (line thickness / pixel averaging).", "",
           "## Volatility", "", f"Annualised volatility (full sample): {res['annualised_vol_pct']}% · latest 63-day: {res['rolling_vol_latest_pct']}%", "",
           "| year | ann. vol % |", "|---|---|"] + [f"| {y} | {v} |" for y, v in res["vol_by_year_pct"].items()] + [
           "", "![vol](volatility.png)", "",
           "## Structural breaks (PELT on weekly log price)", "", ", ".join(res["change_points"]), "",
           "## Outlier days (|z|>4 daily return)", "", str(res["outlier_days"]), "",
           "## Mandi spreads vs Indore Plant (exact annexure snapshots)", "",
           "| centre | mean spread ₹ | std | n |", "|---|---|---|---|"]
    for k, v in res.get("mandi_spread_vs_indore_plant", {}).items():
        md.append(f"| {k} | {v['mean']:,.0f} | {v['std']:,.0f} | {int(v['count'])} |")
    md += ["", "Spreads are from 17 snapshot dates only — indicative, not statistically robust."]
    (out / "eda_report.md").write_text("\n".join(md), encoding="utf-8")
    return res


if __name__ == "__main__":
    r = run()
    print(json.dumps({k: r[k] for k in ["period", "annualised_vol_pct", "stationarity", "change_points", "latest_snapshot"]}, indent=1, default=str))
