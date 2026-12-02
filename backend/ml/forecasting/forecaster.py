"""Inference: multi-horizon soybean price forecast with prediction intervals and drivers.

* Origin = latest available price (exact annexure quote if newer than the chart series;
  the gap is bridged by interpolation and DISCLOSED).
* Direct models per anchor horizon (1, 5, 11, 22 business days); the daily path between
  anchors is interpolated in log space (disclosed in the response).
* Intervals = empirical walk-forward error quantiles of the chosen model (split conformal).
"""
from __future__ import annotations

import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from app.core.paths import FORECAST_MODELS, PROCESSED
from ml.feature_engineering.features import HORIZONS, load_series, make_features

CAL_TO_KEY = {1: "1d", 7: "7d", 15: "15d", 30: "30d"}


@lru_cache(maxsize=1)
def _load():
    latest = json.loads((FORECAST_MODELS / "latest.json").read_text())["version"]
    d = FORECAST_MODELS / latest
    cfg = json.loads((d / "config.json").read_text())
    models, explain = {}, {}
    for hz, info in cfg["chosen"].items():
        art = info.get("artifact")
        if isinstance(art, list):
            models[hz] = [joblib.load(d / a) for a in art]
        elif art and art.endswith(".joblib"):
            models[hz] = joblib.load(d / art)
        explain[hz] = joblib.load(d / f"explain_lgbm_{hz}.joblib")
    return cfg, models, explain, d


def _point(hz: str, info: dict, models: dict, cfg: dict, x: np.ndarray, series: pd.Series) -> float:
    m = info["model"]; h = HORIZONS[hz]; base = float(series.iloc[-1]); lp = np.log(series)
    if m == "Naive":
        return base
    if m == "Drift":
        n = min(252, len(lp) - 1)
        return base * float(np.exp((lp.iloc[-1] - lp.iloc[-1 - n]) / n * h))
    if m == "MovingAverage(21)":
        return float(series.iloc[-21:].mean())
    if m == "SeasonalNaive(252)":
        return base * float(np.exp(lp.iloc[-252 + h] - lp.iloc[-252]))
    if m.startswith("ARIMA"):
        from statsmodels.tsa.arima.model import ARIMA
        order = tuple(cfg.get("arima_order") or (1, 1, 1))
        return float(np.exp(ARIMA(lp.values, order=order).fit().forecast(h)[-1]))
    if m.startswith("SARIMAX"):
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        from ml.models.benchmark import fourier
        fut = pd.bdate_range(series.index[-1] + pd.offsets.BDay(1), periods=h)
        sm = SARIMAX(lp.values, exog=fourier(lp.index).values, order=(1, 1, 1)).fit(disp=False)
        return float(np.exp(sm.forecast(h, exog=fourier(fut).values)[-1]))
    mdl = models[hz]
    if isinstance(mdl, list):
        r = float(np.mean([mm.predict(x)[0] for mm in mdl]))
    else:
        r = float(mdl.predict(x)[0])
    return base * float(np.exp(r))


def drivers(hz: str, x: pd.DataFrame, top: int = 6) -> list[dict]:
    """SHAP contributions from the LightGBM explainer model for this horizon."""
    try:
        cfg, _, explain, _ = _load()
        # LightGBM's built-in TreeSHAP (pred_contrib) = same values as shap.TreeExplainer, no extra dependency
        sv = np.asarray(explain[hz].predict(x, pred_contrib=True))[0][:-1]
        order = np.argsort(-np.abs(sv))[:top]
        return [dict(feature=x.columns[i], value=round(float(x.iloc[0, i]), 4),
                     contribution_pct=round(float(sv[i]) * 100, 2)) for i in order]
    except Exception as e:
        return [dict(error=str(e))]


def forecast(horizon_days: int = 15, as_of_bridge: bool = True) -> dict:
    cfg, models, _, d = _load()
    df = load_series(with_bridge=as_of_bridge)
    series = df["price"].astype(float)
    X = make_features(df).drop(columns=["yoy_ret"])[cfg["features"]]
    x_last = X.iloc[[-1]]
    if x_last.isna().any(axis=1).iloc[0]:
        x_last = x_last.fillna(X.ffill().iloc[[-1]])
    base_date = series.index[-1]; base = float(series.iloc[-1])
    anchors = {}
    for hz, h in HORIZONS.items():
        info = cfg["chosen"][hz]
        p = _point(hz, info, models, cfg, x_last.values, series)
        q = cfg["residual_quantiles"][hz]
        anchors[h] = dict(key=hz, model=info["model"], point=p,
                          lo80=p * np.exp(q["0.1"]), hi80=p * np.exp(q["0.9"]),
                          lo95=p * np.exp(q["0.025"]), hi95=p * np.exp(q["0.975"]),
                          wf_MAE=info["MAE"], skill_vs_naive_pct=info["skill_vs_naive_pct"])
    # build business-day path up to requested horizon
    max_bd = {1: 1, 7: 5, 15: 11, 30: 22}.get(horizon_days, int(round(horizon_days * 5 / 7)))
    max_bd = max(1, min(max_bd, 22))
    hs = [0] + sorted(anchors)
    def interp(field, h):
        xs = hs; ys = [np.log(base)] + [np.log(anchors[a][field]) for a in sorted(anchors)]
        if field != "point":
            ys[0] = np.log(base)
        return float(np.exp(np.interp(h, xs, ys)))
    dates = pd.bdate_range(base_date + pd.offsets.BDay(1), periods=max_bd)
    path = [dict(date=str(dt.date()), h=i + 1, point=round(interp("point", i + 1)),
                 lo80=round(interp("lo80", i + 1)), hi80=round(interp("hi80", i + 1)),
                 lo95=round(interp("lo95", i + 1)), hi95=round(interp("hi95", i + 1)),
                 anchor=(i + 1) in anchors) for i, dt in enumerate(dates)]
    hist = series.iloc[-90:]
    src = df["source"].iloc[-30:].value_counts().to_dict()
    key = CAL_TO_KEY.get(horizon_days)
    if key is None:
        key = min(HORIZONS, key=lambda k: abs(HORIZONS[k] - max_bd))
    return dict(
        market="Indore (plant delivery), Madhya Pradesh", unit="INR/quintal",
        last_observation=dict(date=str(base_date.date()), price=round(base), source=str(df["source"].iloc[-1])),
        last_dense_chart_date=str(df[df["source"] == "digitized_chart"].index.max().date()),
        bridged_days=int((df["source"] == "bridged_interpolation").sum()),
        horizon_days=horizon_days,
        anchors={a["key"]: {k: (round(v) if isinstance(v, float) and k not in ("wf_MAE", "skill_vs_naive_pct") else v)
                            for k, v in a.items()} for a in anchors.values()},
        path=path,
        history=[dict(date=str(i.date()), price=round(float(v)), source=str(df["source"].get(i, ""))) for i, v in hist.items()],
        drivers=drivers(key, x_last),
        model_version=cfg["version"], dataset_end=cfg["dataset"]["end"],
        disclosures=[
            "Forecast is generated from historical data ending on the last observation date shown — not a live price.",
            "Daily history is digitised from Agriwatch report charts (±₹25–40 between overlapping charts; ~₹100 average gap to exact annexure quotes, which can differ in timing/definition). The forecast origin is the latest exact annexure quote.",
            "If the origin is newer than the chart series, intermediate days are linearly bridged (flagged).",
            "Path between anchor horizons (1/7/15/30 days) is interpolated; intervals are empirical walk-forward error quantiles (80% and 95%).",
            "No external drivers (CBOT, oil, rupee, weather) are in the model; major news can invalidate it.",
        "'Drivers' are SHAP attributions from a diagnostic LightGBM model; they describe what the feature-based model reacts to, not proof of cause, and that model did not beat the naive/ARIMA choice out of sample.",
        ],
        recent_sources=src,
    )
