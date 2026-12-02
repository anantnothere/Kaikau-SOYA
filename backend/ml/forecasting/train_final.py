"""Train and save final forecasting models AFTER honest walk-forward evaluation.

Selection rule (per horizon): lowest walk-forward MAE among all candidates; if a learned
model does not beat the Naive baseline by ≥ 1% MAE, the simpler model is chosen.
Artefacts → models/forecasting/<version>/ ; `latest.json` points at the newest version.

Run: python -m ml.forecasting.train_final   (from backend/; requires ml.models.benchmark first)
"""
from __future__ import annotations

import json
import hashlib
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

from app.core.paths import FORECAST_MODELS, PROCESSED, REPORTS
from ml.feature_engineering.features import HORIZONS, MSP_SOURCE_NOTE, FEATURE_DOC, load_series, make_features, make_targets
from ml.models.benchmark import ml_factories

STAT = {"Naive", "Drift", "MovingAverage(21)", "SeasonalNaive(252)"}


def choose(M: pd.DataFrame) -> dict:
    chosen = {}
    for hz in HORIZONS:
        g = M[M.horizon == hz].sort_values("MAE")
        naive_mae = float(g[g.model == "Naive"].MAE.iloc[0])
        best = g.iloc[0]
        if best.model != "Naive" and best.MAE > 0.99 * naive_mae:
            best = g[g.model == "Naive"].iloc[0]
        chosen[hz] = dict(model=best.model, MAE=float(best.MAE), naive_MAE=naive_mae,
                          skill_vs_naive_pct=round((1 - best.MAE / naive_mae) * 100, 2))
    return chosen


def run() -> dict:
    ev = REPORTS / "model_evaluation"
    M = pd.read_csv(ev / "model_comparison.csv")
    R = pd.read_csv(ev / "walkforward_predictions.csv", parse_dates=["origin", "target_date"])
    meta = json.loads((ev / "benchmark_meta.json").read_text())
    chosen = choose(M)
    version = datetime.now().strftime("v%Y%m%d_%H%M")
    out = FORECAST_MODELS / version
    out.mkdir(parents=True, exist_ok=True)

    df = load_series()
    X = make_features(df).drop(columns=["yoy_ret"])
    Y = make_targets(df)
    valid = X.notna().all(axis=1)
    facts = ml_factories()
    residuals = {}
    for hz, info in chosen.items():
        m = info["model"]
        g = R[(R.model == m) & (R.horizon == hz)]
        le = (np.log(g.actual) - np.log(g.pred)).values
        residuals[hz] = {q: float(np.quantile(le, q)) for q in (0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975)}
        if m in facts:
            mask = valid & Y[hz].notna()
            mdl = facts[m](); mdl.fit(X[mask].values, Y.loc[mask, hz].values)
            joblib.dump(mdl, out / f"model_{hz}.joblib")
            info["artifact"] = f"model_{hz}.joblib"
            info["n_train"] = int(mask.sum())
        elif m.startswith("Ensemble"):
            for sub in ("XGBoost", "LightGBM", "CatBoost"):
                mask = valid & Y[hz].notna()
                mdl = facts[sub](); mdl.fit(X[mask].values, Y.loc[mask, hz].values)
                joblib.dump(mdl, out / f"model_{hz}_{sub}.joblib")
            info["artifact"] = [f"model_{hz}_{s}.joblib" for s in ("XGBoost", "LightGBM", "CatBoost")]
            info["n_train"] = int(mask.sum())
        else:
            info["artifact"] = "refit-at-inference" if m.startswith(("ARIMA", "SARIMAX")) else "rule"
    # explainability model: always save a LightGBM per horizon for SHAP/driver explanations
    for hz in HORIZONS:
        mask = valid & Y[hz].notna()
        mdl = facts["LightGBM"](); mdl.fit(X[mask].values, Y.loc[mask, hz].values)
        joblib.dump(mdl, out / f"explain_lgbm_{hz}.joblib")

    raw_hash = hashlib.sha256((PROCESSED / "indore_plant_daily.csv").read_bytes()).hexdigest()[:16]
    cfg = dict(version=version, trained_at=datetime.now().isoformat(timespec="seconds"),
               target="log return of Indore soybean plant price (INR/qtl) over h business days",
               horizons_business_days=HORIZONS, chosen=chosen, arima_order=meta.get("arima_order"),
               residual_quantiles=residuals, features=list(X.columns), feature_doc=FEATURE_DOC,
               dataset=dict(file="data/processed/indore_plant_daily.csv", sha256_16=raw_hash,
                            start=str(df.index.min().date()), end=str(df.index.max().date()), rows=len(df)),
               validation=dict(scheme="expanding-window walk-forward", test_start=meta["test_start"], step=meta["step"],
                               refit_every=meta["refit"], origins=meta["n_origins"]),
               msp_note=MSP_SOURCE_NOTE)
    (out / "config.json").write_text(json.dumps(cfg, indent=2, default=str))
    (out / "feature_schema.json").write_text(json.dumps({"features": list(X.columns), "dtype": "float64"}, indent=2))
    M.to_csv(out / "metrics.csv", index=False)
    (FORECAST_MODELS / "latest.json").write_text(json.dumps({"version": version}))
    return cfg


if __name__ == "__main__":
    c = run()
    print(json.dumps(c["chosen"], indent=2))
