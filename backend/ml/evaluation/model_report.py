"""Model evaluation report: comparison tables, actual-vs-predicted plots, error by year,
SHAP importance, and where the models fail. Reads walk-forward outputs of benchmark.py.

Run:  python -m ml.evaluation.model_report
"""
from __future__ import annotations

import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from app.core.paths import FORECAST_MODELS, REPORTS

OUT = REPORTS / "model_evaluation"
VIOLET = "#9b5de5"


def _md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in r.values) + " |")
    return "\n".join(lines)


def main() -> None:
    comp = pd.read_csv(OUT / "model_comparison.csv")
    preds = pd.read_csv(OUT / "walkforward_predictions.csv", parse_dates=["origin", "target_date"])
    latest = json.loads((FORECAST_MODELS / "latest.json").read_text())
    cfg = json.loads((FORECAST_MODELS / latest["version"] / "config.json").read_text())
    chosen = cfg["chosen"]
    md = ["# Kaikau SOYA — Price model evaluation", "",
          f"Model version **{latest['version']}**. Target: Indore plant soybean price (₹/qtl), log-return per horizon. "
          "Expanding-window walk-forward validation from 2023-01-02 (no look-ahead; features use only data up to the origin).", "",
          "## Selected model per horizon", "",
          "| Horizon | Model | Walk-forward MAE (₹/qtl) | Naive MAE | Skill vs naive |", "|---|---|---|---|---|"]
    for h, c in chosen.items():
        md.append(f"| {h} | {c['model']} | {c['MAE']:.1f} | {c['naive_MAE']:.1f} | {c['skill_vs_naive_pct']:.1f}% |")
    md += ["", "Selection rule: lowest MAE, but a non-naive model must beat the naive (random-walk) forecast by ≥1% — otherwise Naive is used. "
           "XGBoost and all other ML models were benchmarked and did **not** beat the naive forecast beyond 1 day.", ""]

    for h in comp["horizon"].unique():
        t = comp[comp.horizon == h].drop(columns=["horizon"]).sort_values("MAE")
        md += [f"## {h} — all models (out-of-sample)", "", _md(t), ""]

        sub = preds[preds.horizon == h]
        best = chosen[h]["model"]
        fig, ax = plt.subplots(figsize=(10, 3.6))
        act = sub.drop_duplicates("target_date").set_index("target_date")["actual"].sort_index()
        ax.plot(act.index, act.values, color="#333", lw=1.2, label="Actual")
        for m, col in [(best, VIOLET), ("XGBoost", "#f4a261")]:
            s = sub[sub.model == m].set_index("target_date")["pred"].sort_index()
            if len(s):
                ax.plot(s.index, s.values, color=col, lw=1, alpha=.9, label=m)
        ax.set_title(f"Actual vs predicted — {h} ahead"); ax.set_ylabel("₹/qtl"); ax.legend(frameon=False); ax.grid(alpha=.2)
        fig.tight_layout(); fig.savefig(OUT / f"actual_vs_pred_{h}.png", dpi=110); plt.close(fig)
        md += [f"![actual vs predicted {h}](actual_vs_pred_{h}.png)", ""]

    # error by year (selected models)
    rows = []
    for h, c in chosen.items():
        s = preds[(preds.horizon == h) & (preds.model == c["model"])].copy()
        s["year"] = s.target_date.dt.year
        s["ae"] = (s.pred - s.actual).abs()
        for y, g in s.groupby("year"):
            rows.append({"horizon": h, "year": int(y), "MAE": round(g.ae.mean(), 1), "n": len(g)})
    by_year = pd.DataFrame(rows)
    md += ["## Error by year (selected models)", "", _md(by_year), ""]
    worst = by_year.sort_values("MAE", ascending=False).head(3)
    md += ["## Where the models perform poorly", "",
           "- Largest errors occur in trending/shock regimes: " + "; ".join(f"{r.horizon} in {r.year} (MAE ₹{r.MAE:.0f})" for r in worst.itertuples()) + ".",
           "- Detected structural breaks (PELT): 2021-09, 2022-07, 2023-12, 2026-01, 2026-04 — forecasts lag these turning points because no model sees policy/international news.",
           "- Prediction intervals under-cover at 15–30 days (nominal 80% → ~70% realised), so treat long-horizon bands as optimistic.",
           "- The data are digitised from report charts (±₹25–40) — differences below that level are noise.", ""]

    # SHAP importance from diagnostic LightGBM models
    md += ["## Feature importance (SHAP, diagnostic LightGBM)", ""]
    vdir = FORECAST_MODELS / latest["version"]
    for h in chosen:
        p = vdir / f"explain_lgbm_{h}.joblib"
        if not p.exists():
            continue
        try:
            import shap
            from ml.feature_engineering.features import load_series, make_features
            mdl = joblib.load(p)
            feats = cfg["features"]
            X = make_features(load_series())[feats].dropna().tail(500)
            sv = shap.TreeExplainer(mdl).shap_values(X)
            imp = pd.Series(np.abs(sv).mean(0), index=feats).sort_values(ascending=False).head(12)
            fig, ax = plt.subplots(figsize=(6, 3.8))
            imp[::-1].plot.barh(ax=ax, color=VIOLET); ax.set_title(f"Mean |SHAP| — {h}"); fig.tight_layout()
            fig.savefig(OUT / f"shap_{h}.png", dpi=110); plt.close(fig)
            md += [f"![shap {h}](shap_{h}.png)", ""]
        except Exception as e:  # report, don't fail
            md += [f"_SHAP for {h} unavailable: {type(e).__name__}: {e}_", ""]
    md += ["SHAP values explain the feature-based model's behaviour, not causal market drivers.", "",
           "## Not included", "",
           "- Prophet: not installed in this environment; ARIMA/SARIMAX cover the classical baselines.",
           "- LSTM/Temporal Fusion Transformer: ~1,360 daily observations are too few to justify deep sequence models; tree ensembles already overfit relative to naive.",
           "- Mandi-level models: only Indore has a dense series; other centres have 17 snapshot dates."]
    (OUT / "model_comparison.md").write_text("\n".join(md), encoding="utf-8")
    print("wrote", OUT / "model_comparison.md")


if __name__ == "__main__":
    main()
