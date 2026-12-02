"""Phase 3: walk-forward (expanding window, rolling origin) benchmark of forecasting models.

* Target: log return from t to t+h, h in business days {1, 5, 11, 22} (≈1, 7, 15, 30 calendar days).
* At origin t a model may only train on rows i with i + h <= t (target realised by t) → no leakage.
* ML models are refit every REFIT business days; statistical models are refit at every origin.
* Prediction intervals: online split-conformal — at origin t, the quantiles of the model's own
  past out-of-sample log errors whose target dates are <= t (fallback: training-window h-step
  return quantiles). Coverage is measured, not assumed.

Run: python -m ml.models.benchmark      (from backend/)
"""
from __future__ import annotations

import json
import time
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from xgboost import XGBRegressor

from app.core.paths import PROCESSED, REPORTS
from ml.feature_engineering.features import HORIZONS, load_series, make_features, make_targets

warnings.filterwarnings("ignore")

TEST_START = "2023-01-02"
STEP = 5          # evaluate every 5 business days
REFIT = 40        # refit ML models every 40 business days
SEED = 42


def ml_factories() -> dict:
    return {
        "Ridge": lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20))),
        "RandomForest": lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.5, n_jobs=-1, random_state=SEED),
        "ExtraTrees": lambda: ExtraTreesRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.5, n_jobs=-1, random_state=SEED),
        "GradientBoosting": lambda: GradientBoostingRegressor(n_estimators=250, max_depth=3, learning_rate=0.03, subsample=0.8, random_state=SEED),
        "XGBoost": lambda: XGBRegressor(n_estimators=400, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, min_child_weight=5, random_state=SEED, n_jobs=4),
        "LightGBM": lambda: LGBMRegressor(n_estimators=400, num_leaves=15, learning_rate=0.03, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, min_child_samples=20, random_state=SEED, verbose=-1),
        "CatBoost": lambda: CatBoostRegressor(iterations=500, depth=4, learning_rate=0.03, random_seed=SEED, verbose=0, allow_writing_files=False, thread_count=4),
    }


def fourier(idx: pd.DatetimeIndex, K: int = 2) -> pd.DataFrame:
    t = idx.dayofyear.values / 365.25
    return pd.DataFrame({f"{f}{k}": fn(2 * np.pi * k * t) for k in range(1, K + 1) for f, fn in (("s", np.sin), ("c", np.cos))}, index=idx)


def metrics(y_true: np.ndarray, y_pred: np.ndarray, base: np.ndarray, lo80=None, hi80=None, lo95=None, hi95=None) -> dict:
    e = y_pred - y_true
    mae = np.mean(np.abs(e)); rmse = np.sqrt(np.mean(e ** 2))
    mape = np.mean(np.abs(e) / np.maximum(np.abs(y_true), 1.0)) * 100
    smape = np.mean(2 * np.abs(e) / (np.abs(y_true) + np.abs(y_pred))) * 100
    ss_res = np.sum(e ** 2); ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    act_dir = np.sign(y_true - base); pred_dir = np.sign(y_pred - base)
    moved = np.abs(y_true - base) / base > 0.001
    out = dict(MAE=mae, RMSE=rmse, MAPE=mape, sMAPE=smape, R2=1 - ss_res / ss_tot,
               DirAcc=float(np.mean(act_dir[moved] == pred_dir[moved]) * 100) if moved.any() else np.nan, n=len(y_true))
    if lo80 is not None:
        out["Cov80"] = float(np.mean((y_true >= lo80) & (y_true <= hi80)) * 100)
        out["Cov95"] = float(np.mean((y_true >= lo95) & (y_true <= hi95)) * 100)
        out["Width80"] = float(np.mean(hi80 - lo80))
    return out


def run() -> dict:
    t0 = time.time()
    df = load_series()
    price = df["price"].astype(float)
    lp = np.log(price)
    X = make_features(df).drop(columns=["yoy_ret"])
    Y = make_targets(df)
    valid = X.notna().all(axis=1)
    dates = df.index
    pos = {d: i for i, d in enumerate(dates)}
    origins = [d for d in dates[dates >= TEST_START][::STEP]]
    facts = ml_factories()

    # pre-select ARIMA order on data before the test period (AIC)
    pre = lp[lp.index < TEST_START]
    best = None
    for p_ in range(3):
        for q_ in range(3):
            try:
                aic = ARIMA(pre.values, order=(p_, 1, q_)).fit().aic
                if best is None or aic < best[0]:
                    best = (aic, (p_, 1, q_))
            except Exception:
                pass
    arima_order = best[1]

    records = []          # one row per (model, horizon, origin)
    fitted: dict = {}
    last_fit: dict = {}
    for oi, t in enumerate(origins):
        it = pos[t]
        base = price.iloc[it]
        hist_lp = lp.iloc[: it + 1]
        # --- statistical models (multi-step from one fit)
        hmax = max(HORIZONS.values())
        stat_paths = {}
        try:
            fc = ARIMA(hist_lp.values, order=arima_order).fit().forecast(hmax)
            stat_paths["ARIMA" + str(arima_order)] = fc
        except Exception:
            pass
        try:
            fut_idx = pd.bdate_range(t + pd.offsets.BDay(1), periods=hmax)
            sm = SARIMAX(hist_lp.values, exog=fourier(hist_lp.index).values, order=(1, 1, 1), trend="n").fit(disp=False)
            stat_paths["SARIMAX(1,1,1)+Fourier"] = sm.forecast(hmax, exog=fourier(fut_idx).values)
        except Exception:
            pass
        for hname, h in HORIZONS.items():
            if it + h >= len(dates):
                continue
            actual = price.iloc[it + h]
            target_date = dates[it + h]
            preds = {}
            preds["Naive"] = base
            drift = (lp.iloc[it] - lp.iloc[max(0, it - 252)]) / min(252, it)
            preds["Drift"] = base * np.exp(drift * h)
            preds["MovingAverage(21)"] = price.iloc[max(0, it - 20): it + 1].mean()
            if it - 252 + h < it and it >= 252:
                sret = lp.iloc[it - 252 + h] - lp.iloc[it - 252]
                preds["SeasonalNaive(252)"] = base * np.exp(sret)
            for k, path in stat_paths.items():
                preds[k] = float(np.exp(path[h - 1]))
            # --- ML direct models
            train_mask = valid & Y[hname].notna()
            train_idx = [d for d in dates[: it - h + 1] if train_mask.get(d, False)]
            if len(train_idx) > 200 and valid.iloc[it]:
                for mname, fac in facts.items():
                    key = (mname, hname)
                    if key not in fitted or it - last_fit[key] >= REFIT:
                        mdl = fac(); mdl.fit(X.loc[train_idx].values, Y.loc[train_idx, hname].values)
                        fitted[key] = mdl; last_fit[key] = it
                    r = float(fitted[key].predict(X.iloc[[it]].values)[0])
                    preds[mname] = base * np.exp(r)
                gbm = [preds[m] for m in ("XGBoost", "LightGBM", "CatBoost") if m in preds]
                if gbm:
                    preds["Ensemble(XGB+LGBM+Cat)"] = float(np.exp(np.mean(np.log(gbm))))
            # training-window h-step return distribution for interval fallback
            hist_ret = (lp.shift(-h) - lp).iloc[: it - h + 1].dropna()
            for mname, pv in preds.items():
                records.append(dict(model=mname, horizon=hname, h=h, origin=t, target_date=target_date,
                                    base=base, actual=actual, pred=pv,
                                    fb_q10=hist_ret.quantile(0.10), fb_q90=hist_ret.quantile(0.90),
                                    fb_q025=hist_ret.quantile(0.025), fb_q975=hist_ret.quantile(0.975)))
        if oi % 20 == 0:
            print(f"origin {oi+1}/{len(origins)} {t.date()}  {time.time()-t0:.0f}s", flush=True)

    R = pd.DataFrame(records)
    R["logerr"] = np.log(R["actual"]) - np.log(R["pred"])
    # online conformal intervals
    lo80, hi80, lo95, hi95 = [], [], [], []
    for (m, hz), g in R.groupby(["model", "horizon"], sort=False):
        g = g.sort_values("origin")
        for i, row in g.iterrows():
            past = g[g["target_date"] <= row["origin"]]["logerr"]
            if len(past) >= 20:
                q = past.quantile([0.10, 0.90, 0.025, 0.975]).values
                c = np.log(row["pred"])
            else:  # fallback: unconditional return distribution centred on the base
                q = np.array([row.fb_q10, row.fb_q90, row.fb_q025, row.fb_q975])
                c = np.log(row["pred"])
            R.loc[i, ["lo80", "hi80", "lo95", "hi95"]] = np.exp(c + q[[0, 1, 2, 3]])
    rows = []
    for (m, hz), g in R.groupby(["model", "horizon"]):
        mm = metrics(g.actual.values, g.pred.values, g.base.values, g.lo80.values, g.hi80.values, g.lo95.values, g.hi95.values)
        rows.append(dict(model=m, horizon=hz, **mm))
    M = pd.DataFrame(rows)
    naive = M[M.model == "Naive"].set_index("horizon")["MAE"]
    M["MAE_vs_naive"] = M.apply(lambda r: r.MAE / naive[r.horizon], axis=1)
    # per-year breakdown for the chosen comparison
    R["year"] = R["target_date"].dt.year
    by_year = R.groupby(["model", "horizon", "year"]).apply(lambda g: np.mean(np.abs(g.pred - g.actual))).rename("MAE").reset_index()

    out = REPORTS / "model_evaluation"; out.mkdir(parents=True, exist_ok=True)
    R.to_csv(out / "walkforward_predictions.csv", index=False)
    M.to_csv(out / "model_comparison.csv", index=False)
    by_year.to_csv(out / "mae_by_year.csv", index=False)
    meta = dict(test_start=TEST_START, step=STEP, refit=REFIT, arima_order=arima_order, n_origins=len(origins),
                n_features=X.shape[1], features=list(X.columns), seconds=round(time.time() - t0))
    (out / "benchmark_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(f"done in {time.time()-t0:.0f}s")
    return dict(M=M, meta=meta)


if __name__ == "__main__":
    res = run()
    M = res["M"]
    pd.set_option("display.width", 200)
    for hz in HORIZONS:
        print("\n==", hz)
        print(M[M.horizon == hz].sort_values("MAE")[["model", "MAE", "RMSE", "MAPE", "DirAcc", "Cov80", "Cov95", "MAE_vs_naive"]].round(2).to_string(index=False))
